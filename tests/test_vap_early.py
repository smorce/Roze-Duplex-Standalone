"""VAP による早期 END（ATD の END を待たない確定）と、END の時点での即確定のテスト。"""
import time
import tomllib
from pathlib import Path

import pytest

import duplex_engine as OP
import vap_shadow
from tests.test_duplex_engine import FakeSession, FakeSynth, wav_bytes
from tests.test_empty_reply import REPLY, Server, build as reply_engine, settle
from tests.test_end_audit import ScriptedAtd, Step, probs
from tests.test_vap_grace import CHUNK, Vap as GraceVap
from tests.test_vap_shadow import record, table, tone, wait

FRAME = vap_shadow.FRAME
END = Step(OP.END, probs(end=0.8), raw=OP.END)
EAGER = Step(OP.EAGER, probs(eager=0.8), raw=OP.EAGER)
TAKEN = Step(OP.TAKEN, probs(taken=0.9))
SPEAK = Step(OP.BG_SPEAK, probs(speak=0.9), raw=OP.BG_SPEAK)     # 本物の ATD は、発話の途中でこれを返す
TALK = [TAKEN, SPEAK, SPEAK]


class Vap(GraceVap):
    settled = vap_shadow.VapShadow.settled
    before = None

    def predict(self, p, prior=None, *, back=0, step=FRAME, unknown=None, context=30.0, age=0.0,
                source=(None, 1), prior_source=(None, 1)):
        """受け取った音声の終わり（back サンプル手前）まで聞いた予測と、その 1 つ前の予測が届いた。"""
        pos, heard = self.received - back, time.monotonic() - age
        self.before = (pos - step, heard, unknown, context, [0.9, p if prior is None else prior, 0.9, 0.9],
                       prior_source)
        self.latest = (pos, heard, unknown, context, [0.9, p, 0.9, 0.9], source)


class Asr:
    def __init__(self):
        self.audio, self.turns = b'', []

    def begin_turn(self, cell):
        self.audio = b''

    def feed(self, pcm):
        self.audio += pcm

    def end_turn(self):
        self.turns.append(self.audio)

    def stats(self):
        return {}


def build(tail=(), tokens=1, **options):
    """3 chunk（960ms）話し終えた直後の engine。"""
    options = {'vap_grace_threshold': 0.3, 'vap_strong_p': 0.1, **options}
    vap, sent = Vap(), []
    engine = OP.DuplexEngine(ScriptedAtd(TALK + list(tail) + [Step()] * 20), FakeSession(tokens=tokens),
                             FakeSynth(), sent.append, grace_chunks=4, tick_samples=320, vap_shadow=vap,
                             **options)
    engine.feed_mic(tone(CHUNK * 3, 1000))
    assert engine.mode == 'user'
    return engine, vap


def quiet(engine, ms):
    engine.feed_mic(tone(ms * 16, 0))


def commits(engine):
    return engine.session.events.count('finalize_user')


def early(tail=(), **options):
    engine, vap = build(tail, **options)
    quiet(engine, 160)
    vap.predict(0.05)
    engine.pump()
    assert engine.mode != 'user' and engine.early_ends == 1
    return engine, vap


# ---- 早期に確定する ----

def test_quiet_and_two_strong_predictions_commit_before_the_atd():
    engine, vap = build()
    quiet(engine, 160)
    engine.pump()
    assert engine.mode == 'user'                # 予測がまだ無い
    vap.predict(0.05)
    engine.pump()                               # 次のマイク音声を待たない
    assert engine.mode != 'user' and commits(engine) == 1
    assert engine.chunk == 3                    # ATD は無音の chunk をまだ 1 つも判定していない


def test_prediction_that_is_already_there_commits_when_the_audio_arrives():
    engine, vap = build()
    quiet(engine, 160)
    vap.predict(0.05)
    quiet(engine, 20)
    assert engine.early_ends == 1


def test_early_end_waits_until_the_atd_has_judged_the_tail_of_the_utterance():
    """語尾が判定前の chunk にある間は待つ。判定が済めば、次のマイク音声を待たずに確定する。"""
    asr = Asr()
    engine, vap = build([SPEAK], asr_stream=asr)
    engine.feed_mic(tone(1600, 700) + tone(2560, 0))    # 語尾 100ms は、判定前の chunk に入っている
    vap.predict(0.05)
    engine.pump()
    assert engine.mode == 'user' and not engine.awaiting_early_end
    quiet(engine, 60)                           # chunk の残りが届いて、ATD が語尾を声と判定した
    assert engine.early_ends == 1 and engine.policy.barge_ins == 0
    assert engine.session._audio_pcm.count(tone(1600, 700)) == 1
    assert asr.turns == [tone(CHUNK * 3, 1000) + tone(1600, 700) + tone(3520, 0)]
    quiet(engine, 320 * 5)
    assert not engine.collecting and engine.policy.barge_ins == 0


def test_early_end_does_not_wait_for_the_atd_and_keeps_the_unjudged_audio():
    """無音だけの chunk は判定を待たない。確定のときに判定前だった音声も、続きの側に全部残す。"""
    engine, vap = build([Step()] * 2 + [SPEAK], tokens=50)
    quiet(engine, 150)
    vap.predict(0.05)
    judged, judge = [], engine.atd.step
    engine.atd.step = lambda *a, **k: (judged.append(engine.early_ends), judge(*a, **k))[1]
    quiet(engine, 256)
    assert judged == [1] and engine.session._audio_pcm.endswith(tone(406 * 16, 0))
    quiet(engine, 234)
    engine.feed_mic(tone(CHUNK, 800))
    assert engine.collecting and engine.correction_buf == tone(CHUNK * 2, 0) + tone(CHUNK, 800)


# ---- 早期に確定しない ----

@pytest.mark.parametrize('case', [
    dict(p=None), dict(p=0.2), dict(p=0.1), dict(p=0.05, prior=0.2), dict(p=0.05, prior=0.1),
    dict(p=0.05, age=0.7), dict(p=0.05, unknown=1.0), dict(p=0.05, context=3.9),
    dict(p=0.05, back=2560),                    # 声が止まる前までしか聞いていない
    dict(p=0.05, step=FRAME * 2),               # 続いたフレームではない
    dict(p=0.05, prior_source=(None, 2)),       # 前の流れの予測
    dict(p=0.05, source=('stopped', 1)),        # もう動いていない worker の予測
], ids=str)
def test_no_early_end_or_immediate_commit_without_usable_strong_predictions(case):
    """早期 END も、END での即確定もしない。従来と同じ 4 chunk で確定する。"""
    engine, vap = build([END], vap_grace_threshold=1e-9)    # 従来の短縮は起こさない
    def predict():
        if case['p'] is not None:
            vap.predict(**case)
    for ms in (160, 160):                       # ここで END（chunk 3）
        quiet(engine, ms)
        # 無音が伸びると声が止まった後まで聞いたことになるので、最初だけ試す。
        if 'back' not in case or ms == 160 and engine.chunk == 3:
            predict()
        engine.pump()
        assert engine.mode == 'user'
        if 'back' in case:
            vap.latest = None
    assert engine.policy.end_pending == 3
    for _ in range(3):
        quiet(engine, 320)
        if 'back' not in case:
            predict()
        engine.pump()
        assert engine.mode == 'user'
    quiet(engine, 320)
    assert engine.mode != 'user' and commits(engine) == 1
    assert engine.early_ends == engine.vap_commits == 0


def test_quiet_that_is_too_short_or_broken_by_sound_waits():
    engine, vap = build()
    quiet(engine, 140)
    vap.predict(0.05)
    engine.pump()
    assert engine.mode == 'user'
    engine.feed_mic(tone(320, 1000))            # 声が戻った
    quiet(engine, 80)
    vap.predict(0.05)
    engine.pump()
    assert engine.mode == 'user' and engine.early_ends == 0


def test_quiet_setting_is_followed():
    engine, vap = build(vap_quiet_ms=240)
    quiet(engine, 200)
    vap.predict(0.05)
    engine.pump()
    assert engine.mode == 'user'
    quiet(engine, 40)
    vap.predict(0.05)
    engine.pump()
    assert engine.early_ends == 1


def test_loud_background_is_not_quiet():
    engine, vap = build()
    engine.feed_mic(tone(CHUNK, 900))
    vap.predict(0.05)
    engine.pump()
    assert engine.mode == 'user' and engine.early_ends == 0


@pytest.mark.parametrize('options', [dict(vap_strong_p=None), dict(vap_grace_threshold=None)])
def test_disabled_setting_keeps_the_old_timing(options):
    engine, vap = build([END], **{'vap_grace_threshold': 0.3, **options})
    waited = 0
    while engine.mode == 'user':
        quiet(engine, 320)
        vap.predict(0.0)
        engine.pump()
        waited += 1
    # 短縮あり: END の 1 chunk 後 / 短縮も無効: 4 chunk 後
    assert waited == (2 if 'vap_strong_p' in options else 5)
    assert engine.early_ends == 0 and engine.early_state is None


def test_correction_is_never_ended_early():
    def run(strong):
        engine, vap = build([END] + [Step()] * 4 + [TAKEN, SPEAK, Step(), Step(), END], tokens=50,
                            vap_strong_p=strong, vap_grace_threshold=0.3)
        quiet(engine, 320 * 5)                  # 予測なしで、従来どおり確定
        engine.feed_mic(tone(CHUNK * 2, 1000))
        assert engine.collecting
        waited = 0
        while engine.collecting:
            quiet(engine, 320)
            vap.predict(0.0)
            engine.pump()
            waited += 1
        return waited, engine.early_ends, engine.vap_commits, engine.session.events
    assert run(0.1) == run(None)
    assert run(0.1)[1:3] == (0, 0)


# ---- END の時点での即確定 ----

def test_strong_prediction_commits_at_the_end_without_waiting_a_chunk():
    engine, vap = build([Step(), END])
    quiet(engine, 640)                          # END（chunk 4）。予測はまだ無い
    assert engine.policy.end_pending == 4
    vap.predict(0.05)
    engine.pump()
    assert engine.mode != 'user' and engine.vap_commits == 1 and engine.early_ends == 0
    quiet(engine, 320 * 5)
    assert commits(engine) == 1
    (end,) = [r for r in vap.rows if r['event'] == 'end']
    assert (end['outcome'], end['fast'], end['fast_p']) == ('committed', 0, 0.05)
    assert 640 <= end['voice_ms'] < 1000


def test_weak_prediction_still_waits_for_one_chunk():
    engine, vap = build([Step(), END])
    quiet(engine, 640)
    vap.predict(0.2)
    engine.pump()
    assert engine.mode == 'user'
    quiet(engine, 320)
    vap.predict(0.2)
    engine.pump()
    assert engine.mode != 'user' and engine.vap_commits == 1


# ---- 後から来る ATD の END ----

@pytest.mark.parametrize('late', [[END], [Step(), EAGER, Step(), END], [Step()] * 5 + [END],
                                  [Step()] * 11 + [EAGER, END]], ids=['now', 'eager', 'timeout', 'very_late'])
def test_late_end_neither_commits_again_nor_starts_a_turn(late):
    engine, vap = early(late)
    replies = engine.chat_reply
    quiet(engine, 320 * 18)
    assert commits(engine) == 1 and engine.session.events.count('start_user_turn') == 1
    assert (engine.chat_turn, engine.chat_reply) == (1, replies)
    assert engine.mode == 'idle' and engine.grace_until is None and engine.early_state is None
    assert [(r['event'], r['outcome']) for r in vap.rows] == [('early', 'committed')]


def test_reply_stays_open_until_the_original_grace_ends():
    engine, _ = early([Step(), END])
    quiet(engine, 320 * 5)                      # END は chunk 4。元の猶予は chunk 8 まで
    assert engine.close_held
    quiet(engine, 320)
    assert not engine.close_held


# ---- 早期確定の後の話し続け ----

@pytest.mark.parametrize('tail', [[Step(), SPEAK], [EAGER, Step(OP.RESUMED, probs(resumed=0.9))],
                                  [END, Step(), TAKEN]], ids=['in_turn', 'after_eager', 'after_end'])
@pytest.mark.parametrize('tokens', [1, 50])
def test_speech_after_an_early_end_becomes_a_correction(tail, tokens):
    """ATD がまだ発話の途中とみなしていて、TAKEN を出さなくても訂正に入る。"""
    engine, vap = early(tail, tokens=tokens)
    engine.pump()
    quiet(engine, 160 + 320 * (len(tail) - 2))
    assert not engine.collecting
    engine.feed_mic(tone(CHUNK, 800))
    assert engine.collecting and engine.policy.barge_ins == 1 and engine.chat_turn == 1
    assert engine.correction_buf.endswith(tone(CHUNK, 800))     # 捨てていない
    (row,) = [r for r in vap.rows if r['event'] == 'early']
    assert row['outcome'] == 'resumed' and row['fast'] == 0 and 160 <= row['voice_ms'] < 500


def test_speech_right_at_the_early_end_keeps_the_whole_chunk():
    engine, _ = early([SPEAK], tokens=50)
    engine.feed_mic(tone(2560, 800))            # chunk の後半から話し続けた
    assert engine.collecting and engine.correction_buf == tone(2560, 0) + tone(2560, 800)


VOICES = [OP.TAKEN, OP.BG_SPEAK, OP.RESUMED, OP.BACKCHANNEL]


@pytest.mark.parametrize('before', [[], [Step()], [EAGER], [Step(), EAGER, Step(), END],
                                    [END, Step(), Step(), Step()]],
                         ids=['now', 'silent', 'eager', 'end', 'last_chunk_of_the_grace'])
@pytest.mark.parametrize('voice', VOICES)
@pytest.mark.parametrize('level', [0, 30, 800])
@pytest.mark.parametrize('ack', [False, True])
@pytest.mark.parametrize('tokens', [1, 50])
def test_any_voice_the_atd_hears_after_an_early_end_is_kept_and_recorded(before, voice, level, ack, tokens):
    """再開かどうかは ATD だけで決まる。音量、声の印の種類、相づちの有無、返答の進み具合によらない。"""
    engine, vap = early(before + [Step(voice)] + [Step(v) for v in VOICES] + [END], tokens=tokens)
    engine.synth.ack_wavs = [('ん？', b'RIFF-ack')] if ack else []
    if before:
        quiet(engine, 160 + 320 * (len(before) - 1))
    assert not engine.collecting
    lead = b'' if before else tone(2560, 0)
    first = tone(CHUNK - len(lead) // 2, level)
    engine.feed_mic(first)
    assert engine.collecting and engine.chat_turn == 1 and engine.ack_playing == ack
    assert engine.correction_buf.endswith(lead + first)
    more = b''
    for index in range(len(VOICES)):            # 相づちの再生中に届いた続きも、全部残す
        engine.ack_playing = ack
        more += tone(CHUNK, level + index)
        engine.feed_mic(tone(CHUNK, level + index))
    assert engine.correction_buf.endswith(lead + first + more) and engine.ack_dropped == 0
    engine.ack_playing = ack
    quiet(engine, 320)                          # END は声ではない。相づちの再生中の分は、これまでどおり残さない
    assert engine.ack_dropped == (CHUNK * 2 if ack else 0)
    (row,) = [r for r in vap.rows if r['event'] == 'early']
    assert row['outcome'] == 'resumed' and row['resumed'] == len(before) + 1


@pytest.mark.parametrize('event', [OP.BG_SILENT, '<|background_third_party|>', None])
def test_what_the_atd_does_not_hear_as_the_user_is_not_a_resumption(event):
    """ATD が声としなければ、音が大きくても再開ではない。"""
    engine, vap = early([Step(event)] * 3 + [END], tokens=50)
    engine.feed_mic(tone(2560, 800) + tone(CHUNK * 2, 800))
    quiet(engine, 320 * 5)
    assert not engine.collecting and engine.policy.barge_ins == 0
    assert [(r['event'], r['outcome']) for r in vap.rows] == [('early', 'committed')]


def test_ordinary_correction_keeps_the_old_rule_for_the_ack():
    """早期 END を経ない訂正では、相づちの再生中に残す印は変わらない。前の早期 END も引きずらない。"""
    engine, _ = early([SPEAK, END] + [Step()] * 5 + [TAKEN, Step(OP.RESUMED)], tokens=400)
    engine.synth.ack_wavs = [('ん？', b'RIFF-ack')]
    engine.feed_mic(tone(2560, 800))
    assert engine.ack_keep == OP.VOICE_EVENTS
    engine.ack_playing = False
    quiet(engine, 320 * 6)
    assert not engine.collecting and engine.mode == 'model'
    engine.feed_mic(tone(CHUNK, 800))
    assert engine.collecting and engine.ack_keep == OP.ACK_KEEP
    engine.feed_mic(tone(CHUNK, 900))
    assert tone(CHUNK, 900) not in engine.correction_buf


# ---- 対象外のターン ----

def pre_acked(tail, **options):
    """先行相づちを鳴らした END の直後（chunk 4）の engine。"""
    engine, vap = build([SPEAK, END] + tail, pre_ack_enabled=True, pre_ack_min_chunks=1, **options)
    engine.synth.pre_ack_wavs = [('うん。', wav_bytes(0.4, 48000))]
    engine.feed_mic(tone(CHUNK, 1000))
    quiet(engine, 320)
    assert engine.pre_ack_sent and engine.policy.end_pending == 4
    engine.set_playing(True)
    engine.set_playing(False)
    return engine, vap


@pytest.mark.parametrize('resume', [TAKEN, Step(OP.RESUMED)])
def test_turn_with_a_pre_ack_is_never_committed_by_the_vap(resume):
    """END が取り消された後も、2 回目の END の後も、設定が無効のときと同じ時点で確定する。"""
    def run(**options):
        engine, vap = pre_acked([resume, Step(), Step(), END], **options)
        times = []
        def watch():
            vap.predict(0.05)
            engine.pump()
            times.append(engine.mode)
        watch()
        engine.feed_mic(tone(CHUNK, 1000))      # END の取消し
        assert engine.policy.end_pending is None
        for _ in range(16):
            quiet(engine, 160)
            watch()
        return times, engine.early_ends, engine.vap_commits, commits(engine)
    assert run() == run(vap_strong_p=None) == run(vap_grace_threshold=None)
    assert run()[1:] == (0, 0, 1)


def test_the_turn_after_a_pre_ack_can_end_early_again():
    engine, vap = pre_acked([Step()] * 6 + [TAKEN, SPEAK])
    quiet(engine, 320 * 6)
    assert engine.mode == 'idle'
    engine.feed_mic(tone(CHUNK * 2, 1000))
    quiet(engine, 160)
    vap.predict(0.05)
    engine.pump()
    assert engine.early_ends == 1


def test_speech_after_the_wait_is_over_is_a_new_turn_even_without_taken():
    engine, _ = early([Step()] * 11 + [SPEAK])
    quiet(engine, 160 + 320 * 10)
    assert engine.mode == 'idle' and engine.early_state is not None    # ATD は END を出していない
    engine.feed_mic(tone(CHUNK, 800))
    assert engine.mode == 'user' and engine.chat_turn == 2 and not engine.collecting


def test_finished_draft_is_used_and_corrected_with_the_real_session(tmp_path):
    """先行生成が済んだ状態の早期 END。下書きを返し、話し続けたら元の発話ごと答え直す。"""
    vap, server = Vap(), Server([REPLY, REPLY, REPLY])
    events = [OP.TAKEN, OP.BG_SPEAK, OP.EAGER, None, None, OP.BG_SPEAK] + [None] * 20
    engine, session, synth, sent = reply_engine(tmp_path, server, events, vap_shadow=vap,
                                                vap_grace_threshold=0.3, vap_strong_p=0.1)
    engine.feed_mic(tone(CHUNK * 2, 3000) + tone(CHUNK * 2, 0))
    wait(lambda: engine.pump() is not None and session._round_stopped)
    assert engine.turn_draft
    vap.predict(0.05)
    engine.pump()
    assert engine.early_ends == 1 and engine.turn_drafts_used == 1 and len(server.starts) == 1
    wait(lambda: engine.pump() is not None and not session.generating)
    quiet(engine, 320)
    engine.feed_mic(tone(CHUNK, 800))
    assert engine.collecting and engine.chat_turn == 1
    engine._finish_correction()
    settle(engine, session)
    assert len(server.starts[-1]['audio']) > len(server.starts[0]['audio'])
    assert [turn['assistant'] for turn in session.turns] == [REPLY]


def test_sound_after_the_draft_blocks_the_early_end():
    engine, vap = build()
    engine.turn_draft = True
    engine.session.user_audio = lambda: tone(CHUNK, 1000)
    engine.tick_buf = tone(320, 1000)
    quiet(engine, 160)
    vap.predict(0.05)
    engine.pump()
    assert engine.mode == 'user' and engine.early_ends == 0


def test_reset_forgets_the_early_end():
    engine, vap = early([END])
    engine.reset()
    assert engine.early_state is None
    assert [(r['event'], r['outcome']) for r in vap.rows] == [('early', 'unknown')]


@pytest.mark.parametrize('failure', ['latest', 'telling', 'stopping', 'child', 'dead'])
def test_failure_before_the_final_check_stops_the_commit(monkeypatch, failure):
    engine, vap = build()
    quiet(engine, 160)
    vap.predict(0.05)
    engine.turn_draft = True

    def has_speech(*args):                      # 1 回目の照合と、lock の中の照合の間
        setattr(vap, failure, {'latest': None, 'child': object(), 'dead': {(None, 1)}}.get(failure, True))
        return False
    monkeypatch.setattr(OP, 'has_speech', has_speech)
    engine.pump()
    assert engine.mode == 'user' and engine.early_ends == 0 and engine.early_state is None


# ---- 設定と記録 ----

def test_voice_ms_includes_the_time_the_engine_was_busy(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(OP.time, 'monotonic', lambda: now[0])
    voice = OP.VoiceEnd()
    for index, (level, late) in enumerate([(1000, 0), (1000, 0), (0, 0), (0, 0.1)], 1):
        now[0] = 100 + index * 0.064 + late     # 最後だけ、処理が詰まって 100ms 遅れて受け取った
        voice.feed(tone(1024, level), index * 1024)
    assert voice.at == 2240 and voice.ago_ms() == 216   # 0.356 秒 − 声の終わり 0.140 秒（20ms 単位）



def test_config_enables_it_with_the_agreed_values():
    with open(Path(OP.__file__).with_name('config.toml'), 'rb') as source:
        config = tomllib.load(source)['duplex']
    assert (config['vap_early_end_enabled'], config['vap_strong_p'], config['vap_quiet_ms']) == (True, 0.1, 160)


def test_table_counts_wrong_early_ends(tmp_path, capsys):
    one = {'event': 'early', 'fast': 0, 'fast_p': 0.05, 'fast_ms': 0, 'voice_ms': 240}
    out = table(tmp_path, capsys, [record('committed', 0.05, **one)] * 5
                + [record('resumed', 0.05, **one), record('unknown', 0.05, **one)]
                + [record('committed', 0.1, fast=0, fast_p=0.05, fast_ms=60, voice_ms=700)])
    assert '早期 END 7 件 / 誤った早期 END: 1/6（17%）、結果不明 1 件' in out
    assert '早期 END 中央値 240ms（7 件）' in out and 'END で即確定 中央値 700ms（1 件）' in out
    assert '通常ターンの END 1 件 / 短縮 1 件' in out      # ATD の END の集計には混ぜない
