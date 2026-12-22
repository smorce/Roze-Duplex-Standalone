"""duplex_engine の方針（猶予・割り込み・相づち・エコー）のテスト。

torch を使わない部分だけを、偽の音声モデルで動かす。
"""
import io
import json
import queue
import threading
import wave

import pytest

import duplex_engine


def wav_bytes(seconds=0.2, rate=16000):
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b'\x01\x00' * int(rate * seconds))
    return buf.getvalue()


def test_irodori_cpu_worker_command_keeps_speech_protocol_but_has_no_device():
    synth = OP.ClauseSynthesizer('irodori-cpu', 'irodori-tts-v5-mf', backend='irodori-cpu',
                                 threads=6, codec_decoder='fast-24k')
    child = type('Child', (), {})()
    # start の Popen だけを差し替え、実モデルなしでコマンドを確認する。
    import unittest.mock
    import io
    ready = json.dumps({'type': 'ready', 'model': {'sample_rate': 48000}}).encode() + b'\n'
    child.stdout = io.BytesIO(ready)
    child.stderr = io.BytesIO()
    with unittest.mock.patch('subprocess.Popen', return_value=child) as popen, \
            unittest.mock.patch.object(synth, '_synthesize', return_value=(wav_bytes(), {})):
        synth.start()
    command = popen.call_args.args[0]
    assert command[:3] == ['irodori-cpu', 'worker', 'irodori-tts-v5-mf']
    assert '--device' not in command
    assert command[command.index('--threads') + 1] == '6'
    assert command[command.index('--codec-decoder') + 1] == 'fast-24k'
    assert synth.backend == 'irodori-cpu'


def test_tts_text_combines_style_tags_and_wrap():
    synth = OP.ClauseSynthesizer(
        'irodori-cpu', 'irodori-tts-v5-mf', backend='irodori-cpu',
        instructions='ツンデレ少女が照れを隠して話している。',
        tag_prefix='[sulky, pouting, shy, flustered]', wrap_tag='forceful')
    assert synth._tts_text('別に。') == \
        '[sulky, pouting, shy, flustered] <forceful>別に。</forceful>'
    plain = OP.ClauseSynthesizer('irodori-cpu', 'irodori-tts-v5-mf',
                                 backend='irodori-cpu')
    assert plain._tts_text('別に。') == '別に。'
    assert plain.instructions is None


def pcm(samples):
    return b'\x01\x00' * samples


class FakeAtd:
    def __init__(self, events):
        self.events = list(events)
        self.playing = []
        self.resets = 0

    def available_samples(self, chunk):
        return (chunk + 1) * duplex_engine.ATD_CHUNK

    def step(self, pcm, playing):
        self.playing.append(playing)
        event = self.events.pop(0) if self.events else None
        return type('Step', (), {'decoded_token': event, 'step_ms': 1.0})()

    def reset(self):
        self.resets += 1


class FakeSynth:
    def __init__(self):
        self.cancelled = 0
        self.commits = []

    def cancel(self):
        self.cancelled += 1

    def commit(self, spoken, tagged):
        self.commits.append((spoken, tagged))


class FakeSession:
    """ターンごとの振る舞いだけを持つ差し替え。"""

    def __init__(self, tokens=1):
        self.tokens = tokens
        self.block_active = False
        self.generating = False
        self.finished = False
        self.events = []
        self.audio = []
        self.interjections = []
        self.spec_clauses = []
        self.speculative = False
        self.draft_base = 0
        self.correction = b''
        self._audio_pcm = b''
        self._pos = 0
        self._snapshot = 0
        self.on_user_text = []
        self.transcribed = []
        self.asr_submitted = True

    def reset(self):
        self.block_active = False
        self.generating = False
        self.finished = False
        self.speculative = False
        self.spec_clauses = []
        self.events.append('reset')
        self._audio_pcm = b''
        self._pos = 0

    def start_user_turn(self):
        self.block_active = True
        self.generating = False
        self.events.append('start_user_turn')

    def start_text_turn(self, text):
        self.block_active = False
        self.generating = True
        self.text_user = text
        self._snapshot = self._pos
        self.events.append(('start_text_turn', text))

    def append_audio(self, tick):
        self.audio.append(tick)
        self._audio_pcm += tick
        self.correction += tick
        self._pos += 12

    def finalize_user(self):
        self.block_active = False
        self.generating = True
        self._snapshot = self._pos
        self.events.append('finalize_user')

    def positions_since_snapshot(self):
        return self._pos - self._snapshot

    def rollback(self):
        self.events.append('rollback')
        self._pos = self._snapshot
        return True

    def abort_reply(self):
        self.events.append('abort_reply')
        self.generating = False
        self.finished = False

    def begin_correction(self):
        self.events.append('begin_correction')
        self.block_active = True
        self.generating = False
        self.finished = False
        self.speculative = True
        self.spec_clauses = []
        self.correction = b''

    def provisional_finalize(self):
        self.events.append('provisional_finalize')
        self.draft_base = self._pos
        self.block_active = False
        self.generating = True
        self.finished = False
        self.speculative = True

    def drop_draft(self, keep_spec=False):
        self.events.append('drop_draft')
        self._pos = self.draft_base
        self.block_active = True
        self.generating = False
        self.finished = False
        if not keep_spec:
            self.spec_clauses = []
        return True

    def finalize_correction(self):
        self.events.append('finalize_correction')
        self.block_active = False
        self.generating = True
        self.finished = False
        self.speculative = False

    def set_speculative(self, value):
        self.events.append(('set_speculative', value))
        self.speculative = value

    def take_speculative(self):
        self.events.append('take_speculative')
        clauses, self.spec_clauses = self.spec_clauses, []
        return clauses

    def keep_speculative(self, min_logprob=-0.9, limit=2):
        self.events.append('keep_speculative')
        kept, self.spec_clauses = self.spec_clauses[:limit], []
        return kept

    def restart_reply(self, after_barge, correction=None):
        self.events.append(('restart_reply', after_barge))
        self.correction = correction
        self.generating = True
        self.finished = False

    def feed_interjection(self, tick):
        self.interjections.append(tick)
        self._pos += 12

    def generate_one(self):
        if not self.generating:
            return False
        if self.speculative:
            self.spec_clauses.append({'text': 'ドラフト。', 'spoken': 'ドラフト。', 'ids': [1, 2, 3]})
        self.tokens -= 1
        if self.tokens <= 0:
            self.generating = False
            self.finished = True
            return False
        return True

    def finish_model_turn(self, on_user_text=None):
        self.events.append('finish_model_turn')
        if on_user_text is not None:
            self.on_user_text.append(on_user_text)
        self.generating = False
        self.finished = False
        return bool(on_user_text is not None and self.asr_submitted)

    def transcribe(self, pcm, callback):
        self.transcribed.append((pcm, callback))
        return True

    def user_audio(self):
        return self._audio_pcm

    def stats(self):
        return {}


def build(events, *, grace_chunks=4, mic_gate=False, tokens=1):
    sent = []
    atd = FakeAtd(events)
    session = FakeSession(tokens=tokens)
    synth = FakeSynth()
    engine = duplex_engine.DuplexEngine(atd, session, synth, sent.append,
                                        grace_chunks=grace_chunks, tick_samples=320,
                                        mic_gate_while_playing=mic_gate)
    return engine, atd, session, synth, sent


def chunk(n=1):
    return pcm(duplex_engine.ATD_CHUNK) * n


OP = duplex_engine


def test_split_clauses_keeps_punctuation_and_remainder():
    clauses, rest = OP.split_clauses('はい、そうですね。あと')
    assert clauses == ['はい、', 'そうですね。']
    assert rest == 'あと'


def test_split_clauses_flush_emits_tail():
    assert OP.split_clauses('まだ途中', flush=True) == (['まだ途中'], '')


def test_split_clauses_merges_consecutive_punctuation():
    clauses, rest = OP.split_clauses('変なこと聞かないでっ!!私のことはロゼって呼んでちょうだいっ!!')
    assert clauses == ['変なこと聞かないでっ!!', '私のことはロゼって呼んでちょうだいっ!!']
    assert rest == ''


def test_punctuation_only_clause_is_not_synthesized():
    synth = OP.ClauseSynthesizer('irodori-cpu', 'irodori-tts-v5-mf',
                                 backend='irodori-cpu')
    assert synth.commit('!', '!') is None
    assert synth.q.empty()


def test_strip_tags_removes_all_gesture_tags():
    text = '[deny]違うわよ。[alt_smile][unknown]そう'
    assert OP.strip_tags(text, ['deny', 'smile']) == '違うわよ。そう'
    # 登録外の英小文字タグも読み上げない（既存 GestureTagFilter と同じ扱い）。
    assert OP.strip_tags('[abc]', []) == ''
    # タグの形をしていない角括弧は本文として残す。
    assert OP.strip_tags('[ABC][1]', []) == '[ABC][1]'


def test_trim_partial_tag_only_drops_an_unclosed_trailing_tag():
    assert OP.trim_partial_tag('よかった。[thi') == 'よかった。'
    assert OP.trim_partial_tag('よかった。[think]') == 'よかった。[think]'
    assert OP.trim_partial_tag('配列は [1, 2]') == '配列は [1, 2]'


def test_tag_only_clause_is_not_synthesized():
    emitted = []

    class Dummy:
        gestures = []
        on_clause = staticmethod(emitted.append)
        _emit = OP.GemmaSession._emit

    Dummy()._emit('[deny]')
    Dummy()._emit('[deny]違うわよ。')
    assert emitted == ['[deny]違うわよ。']


def test_cancel_targets_only_the_clause_being_synthesized():
    class Stdin:
        def __init__(self):
            self.lines = []

        def write(self, data):
            self.lines.append(json.loads(data.decode()))

        def flush(self):
            pass

    class Worker:
        def __init__(self):
            self.stdin = Stdin()

        def poll(self):
            return None

    synth = object.__new__(OP.ClauseSynthesizer)
    synth.lock = threading.Lock()
    synth.delivery = threading.RLock()
    synth.q = queue.Queue()
    synth.epoch = 0
    synth.active_id = 'c1_0'
    synth.worker = Worker()
    synth.cancel()
    assert synth.epoch == 1
    assert synth.worker.stdin.lines == [{'type': 'cancel', 'id': 'c1_0'}]
    synth.active_id = None
    synth.cancel()
    assert len(synth.worker.stdin.lines) == 1   # 待機中は cancel を送らない


def test_turn_ends_only_after_grace():
    engine, atd, session, _, sent = build([OP.END], grace_chunks=4)
    engine.feed_mic(chunk(1))     # chunk 0: end
    assert 'finalize_user' not in session.events
    engine.feed_mic(chunk(2))     # chunk 1-2
    assert 'finalize_user' not in session.events
    engine.feed_mic(chunk(1))     # chunk 3
    assert 'finalize_user' not in session.events
    engine.feed_mic(chunk(1))     # chunk 4 → 4 chunk 経過
    assert 'finalize_user' in session.events


def test_taken_within_grace_cancels_the_end():
    engine, atd, session, _, sent = build([OP.END, OP.TAKEN], grace_chunks=4)
    engine.feed_mic(chunk(2))
    assert engine.policy.grace_cancelled == 1
    assert 'finalize_user' not in session.events


def test_backchannel_does_not_stop_or_finalize():
    engine, atd, session, synth, sent = build([None, None])
    engine.feed_mic(chunk(1))          # 発話開始（taken 相当の end は無し）
    engine.feed_mic(chunk(1))
    engine.set_playing(True)
    engine.mode = 'model'
    session.generating = True
    atd.events = [OP.BACKCHANNEL]
    engine.feed_mic(chunk(1))
    assert engine.policy.backchannels == 1
    assert engine.policy.barge_ins == 0
    assert synth.cancelled == 0
    assert session.interjections == []   # 相づちの音声は生成中の返答へ混ぜない
    assert not any(e == 'interrupt' for e in sent)


def test_barge_in_stops_playback_and_rolls_back():
    engine, atd, session, synth, sent = build([OP.END], tokens=50)
    engine.set_playing(True)
    engine.feed_mic(chunk(5))          # end → 1.28s の猶予 → 確定して生成中
    assert 'finalize_user' in session.events
    assert engine.mode == 'model'
    atd.events = [OP.TAKEN]
    engine.feed_mic(chunk(1))
    assert any(m.get('type') == 'interrupt' and m.get('reason') == 'barge_in' for m in sent)
    assert synth.cancelled == 1
    assert 'rollback' in session.events
    assert 'abort_reply' in session.events
    assert engine.collecting is True
    assert 'begin_correction' in session.events
    # 訂正発話の終わり（end）＋猶予が来たら、まとめて追記して答え直す。
    atd.events = [OP.END, None, None, None, None]
    engine.feed_mic(chunk(5))
    assert engine.collecting is False
    assert 'finalize_correction' in session.events
    assert session.correction


def test_barge_in_includes_audio_heard_during_the_reply():
    """割り込み後の訂正発話を、終わりまで溜めてから音声ブロックへ入れる。"""
    engine, atd, session, _, _ = build([OP.END], tokens=50)
    engine.set_playing(True)
    engine.feed_mic(chunk(5))
    assert engine.mode == 'model'
    atd.events = [OP.TAKEN, None]
    engine.feed_mic(chunk(2))
    assert engine.collecting is True
    atd.events = [OP.END, None, None, None, None]
    engine.feed_mic(chunk(5))
    # taken の chunk から end の猶予までを、480ms tick に切って追記している。
    assert len(session.correction) >= duplex_engine.ATD_CHUNK * 2 * 6


def test_live_kv_deferred_draft_finishes_correction_without_reset():
    """live_kv は eager では生成を始めず、確定時に訂正を閉じても例外にしない。"""
    class DeferredDraftSession(FakeSession):
        live_kv = True

        def provisional_finalize(self):
            self.events.append('provisional_finalize')
            # MagnitudeSession の live_kv は、訂正 span が伸びる間は model turn を閉じない。
            self.block_active = True
            self.generating = False

    sent = []
    atd = FakeAtd([OP.END])
    session = DeferredDraftSession(tokens=50)
    synth = FakeSynth()
    engine = duplex_engine.DuplexEngine(atd, session, synth, sent.append,
                                        grace_chunks=4, tick_samples=320)
    engine.set_playing(True)
    engine.feed_mic(chunk(5))
    atd.events = [OP.TAKEN, OP.EAGER]
    engine.feed_mic(chunk(2))
    assert engine.collecting is True
    assert 'abort_reply' not in session.events
    assert engine.provisional is False and engine.correction_frozen is False
    atd.events = [OP.END, None, None, None, None]
    engine.feed_mic(chunk(5))
    assert engine.collecting is False
    assert 'finalize_correction' in session.events
    assert engine.mode == 'model'


def test_end_while_playback_continues_starts_a_new_turn():
    """生成は終わったが音声が鳴っている間の発話でも、再生を止めて次のターンへ移る。"""
    engine, atd, session, synth, sent = build([OP.END], tokens=1)
    engine.set_playing(True)
    engine.feed_mic(chunk(5))          # end → 猶予 → 確定 → 1 token で生成終了
    assert engine.generation_done is True
    atd.events = [OP.END]
    engine.feed_mic(chunk(1))
    assert {'type': 'interrupt', 'reason': 'barge_in'} in sent
    assert synth.cancelled == 1
    assert engine.mode == 'user' and engine.generation_done is False
    engine.feed_mic(chunk(4))          # 新しい発話の end 猶予が満了
    assert session.events.count('finalize_user') == 2


def test_short_reply_accepts_barge_in_before_playback_starts():
    """生成完了が playing=True より先でも、再生待ちの返答を次のターンと混同しない。"""
    engine, atd, session, synth, sent = build([OP.END], tokens=50)
    engine.feed_mic(chunk(5))
    engine.note_reply_playback()         # 文節を再生キューへ渡した（まだ playing=False）
    session.tokens = 1
    engine._generate(10)                 # 短い返答が再生開始前に生成完了
    assert engine.mode == 'model'
    assert engine.generation_done is True
    assert engine.playback_pending is True

    engine.set_playing(False)            # 再生開始前の状態通知では待機を解消しない
    assert engine.mode == 'model' and engine.playback_pending is True
    atd.events = [OP.TAKEN]
    engine.feed_mic(chunk(1))
    assert {'type': 'interrupt', 'reason': 'barge_in'} in sent
    assert synth.cancelled == 1
    assert engine.mode == 'user' and engine.generation_done is False
    assert engine.playback_pending is False


def test_pending_playback_closes_only_after_playback_ends():
    engine, _, session, _, _ = build([OP.END], tokens=50)
    engine.feed_mic(chunk(5))
    engine.note_reply_playback()
    session.tokens = 1
    engine._generate(10)
    engine.set_playing(True)
    assert engine.playback_pending is False
    assert engine.mode == 'model' and engine.generation_done is True
    engine.set_playing(False)
    assert engine.mode == 'idle' and engine.generation_done is False


def test_empty_reply_does_not_wait_for_playback():
    engine, _, _, _, _ = build([OP.END], tokens=1)
    engine.feed_mic(chunk(5))
    assert engine.playback_pending is False
    assert engine.mode == 'idle' and engine.generation_done is False


def test_pump_continues_generation_after_the_mic_stops():
    """マイクの到着と切り離して生成する（発話直後にマイクが止まっても返答が続く）。"""
    import time

    engine, atd, session, _, _ = build([OP.END], tokens=20)
    engine.feed_mic(chunk(5))          # finalize + 最初の 10 token
    remaining = session.tokens
    assert remaining == 10
    engine.next_token_at = time.monotonic() - 1
    assert engine.pump() == 2          # 溜まった分は最大 2 token まで
    assert session.tokens == remaining - 2
    engine.next_token_at = time.monotonic() - 1
    engine.pump()
    assert session.tokens == remaining - 4


def test_echo_gate_drops_mic_while_playing():
    engine, atd, session, _, _ = build([None], mic_gate=True)
    engine.set_playing(True)
    engine.feed_mic(chunk(1))
    assert atd.playing == [] and engine.echo_dropped == len(chunk(1))
    engine.set_playing(False)
    engine.feed_mic(chunk(1))
    assert atd.playing == [False]


def test_mic_is_cut_into_320ms_chunks():
    engine, atd, session, _, _ = build([None, None, None])
    engine.feed_mic(chunk(3) + pcm(100))
    assert len(atd.playing) == 3
    assert engine.fed == 3 * duplex_engine.ATD_CHUNK
    assert len(engine.atd_buf) == 200


def test_mic_follows_the_atd_sample_clock_with_the_first_overhang():
    """最初の chunk だけ 15ms 長い。累積サンプル数で切るので端数が残らない。"""
    class OverhangAtd(FakeAtd):
        def available_samples(self, chunk):
            return (chunk + 1) * duplex_engine.ATD_CHUNK + (240 if chunk == 0 else 0)

    atd = OverhangAtd([None, None])
    engine = duplex_engine.DuplexEngine(atd, FakeSession(), FakeSynth(), lambda m: None,
                                        tick_samples=100000)
    engine.feed_mic(pcm(duplex_engine.ATD_CHUNK + 100))   # 5220 < 5360: まだ判定しない
    assert atd.playing == []
    engine.feed_mic(pcm(200))                             # 5420 → 1 chunk 目 5360
    assert len(atd.playing) == 1
    assert engine.fed == duplex_engine.ATD_CHUNK + 240
    assert len(engine.atd_buf) == 120


def test_playing_flag_reaches_atd():
    engine, atd, session, _, _ = build([None])
    engine.set_playing(True)
    engine.feed_mic(chunk(1))
    assert atd.playing == [True]


def test_reset_clears_state_and_atd():
    engine, atd, session, _, _ = build([None])
    engine.feed_mic(chunk(1))
    engine.reset()
    assert atd.resets == 1
    assert engine.mode == 'idle'
    assert engine.atd_buf == b'' and engine.tick_buf == b'' and engine.fed == 0


def test_ack_is_sent_first_and_its_echo_is_not_fed_back():
    """割り込み直後に相づちを返し、その再生中の声でない chunk は捨てる（自分の声を聞かせない）。"""
    engine, atd, session, synth, sent = build([OP.END], tokens=50)
    synth.ack_wavs = [('あら、どうしたの？', b'RIFF-ack')]
    engine.set_playing(True)
    engine.feed_mic(chunk(5))
    atd.events = [OP.TAKEN, None]
    engine.feed_mic(chunk(2))
    interrupt = next(m for m in sent if m.get('type') == 'interrupt'
                     and m.get('reason') == 'barge_in')
    assert interrupt['ack']['text'] == 'あら、どうしたの？'
    assert 'begin_correction' in session.events
    taken = list(session.audio)
    assert taken                        # taken の chunk は相づちが鳴る前のユーザーの声
    assert engine.ack_dropped == len(chunk(1))   # 判定なしの chunk は追記しない
    engine.set_playing(False)           # clear（ack がまだ始まっていない False）
    engine.set_playing(True)            # 相づちの再生開始
    engine.set_playing(False)           # 相づちの再生が終わった
    assert session.audio == taken       # 捨てた分を後から追記しない（回り込み対策）
    atd.events = [None]
    engine.feed_mic(chunk(1))           # 相づちが終わった後のマイクは訂正へ入る
    assert len(session.audio) > len(taken)


def test_user_speech_over_the_ack_is_kept_as_correction():
    """相づちに重なった訂正（「3本」など）も、ATD がユーザーの声と判定した chunk は残す。"""
    engine, atd, session, synth, sent = build([OP.END], tokens=50)
    synth.ack_wavs = [('ん？', b'RIFF-ack')]
    engine.set_playing(True)
    engine.feed_mic(chunk(5))
    atd.events = [OP.TAKEN, OP.USER_SPEAK, OP.USER_SPEAK]
    engine.feed_mic(chunk(3))
    assert engine.ack_playing is True   # 相づちは止めない（声の続きは taken を出さない）
    assert engine.ack_kept == len(chunk(3))
    assert engine.ack_dropped == 0
    assert len(engine.correction_buf) == len(chunk(3))
    assert engine.ack_trail == 'Tuu'


def test_silence_and_third_party_over_the_ack_are_dropped():
    """相づちだけが鳴っている chunk（無音・第三者・判定なし）は訂正音声に入れない。"""
    engine, atd, session, synth, sent = build([OP.END], tokens=50)
    synth.ack_wavs = [('ん？', b'RIFF-ack')]
    engine.set_playing(True)
    engine.feed_mic(chunk(5))
    atd.events = [OP.TAKEN, '<|background_user_silent|>', '<|background_third_party|>', None,
                  OP.USER_SPEAK]
    engine.feed_mic(chunk(5))
    assert engine.ack_dropped == len(chunk(3))
    assert len(engine.correction_buf) == len(chunk(2))
    assert engine.ack_trail == 'Tsx-u'
    assert engine.stats()['ack_kept_bytes'] == len(chunk(2))


@pytest.mark.parametrize('stop_event', [OP.RESUMED, OP.END, OP.EAGER])
def test_chunk_that_stops_the_ack_is_judged_as_during_the_ack(stop_event):
    """相づちを止めた chunk も相づち再生中の音。声の判定でなければ訂正音声に入れない。"""
    engine, atd, session, synth, sent = build([OP.END], tokens=50)
    synth.ack_wavs = [('ん？', b'RIFF-ack')]
    engine.set_playing(True)
    engine.feed_mic(chunk(5))
    atd.events = [OP.TAKEN, stop_event]
    engine.feed_mic(chunk(2))
    assert engine.ack_playing is False
    assert any(m.get('type') == 'interrupt' and m.get('reason') == 'ack_interrupt'
               for m in sent)
    assert len(engine.correction_buf) == len(chunk(1))   # taken の chunk だけ
    assert engine.ack_dropped == len(chunk(1))
    assert engine.ack_trail == 'T-'
    atd.events = [None]
    engine.feed_mic(chunk(1))           # 相づちを止めた後のマイクは訂正へ入る
    assert len(engine.correction_buf) == len(chunk(2))


def test_backchannel_over_the_ack_is_recorded_as_dropped():
    engine, atd, session, synth, sent = build([OP.END], tokens=50)
    synth.ack_wavs = [('ん？', b'RIFF-ack')]
    engine.set_playing(True)
    engine.feed_mic(chunk(5))
    atd.events = [OP.TAKEN, OP.BACKCHANNEL]
    engine.feed_mic(chunk(2))
    assert engine.ack_playing is True
    assert len(engine.correction_buf) == len(chunk(1))
    assert engine.ack_dropped == len(chunk(1))
    assert engine.ack_trail == 'Tb'


def test_ack_phrases_rotate():
    engine, _, _, synth, _ = build([None])
    synth.ack_wavs = [('ひとつ。', b'1'), ('ふたつ。', b'2')]
    assert engine._next_ack()[0] == 'ひとつ。'
    assert engine._next_ack()[0] == 'ふたつ。'
    assert engine._next_ack()[0] == 'ひとつ。'


def test_ack_is_interrupted_by_a_user_event():
    engine, atd, session, synth, sent = build([OP.END], tokens=50)
    synth.ack_wavs = [('あら、どうしたの？', b'RIFF-ack')]
    engine.set_playing(True)
    engine.feed_mic(chunk(5))
    atd.events = [OP.TAKEN, OP.RESUMED]
    engine.feed_mic(chunk(2))
    assert engine.ack_playing is False
    assert any(m.get('type') == 'interrupt' and m.get('reason') == 'ack_interrupt'
               for m in sent)
    assert session.audio                # taken の chunk は訂正音声として追記する


def test_eager_starts_a_draft_and_end_without_extra_audio_keeps_it():
    """eager end で裏のドラフトを作り始め、追加音声が無ければその文節をそのまま使う。"""
    engine, atd, session, synth, sent = build([OP.END], tokens=50)
    engine.set_playing(True)
    engine.feed_mic(chunk(5))
    atd.events = [OP.TAKEN, OP.EAGER]
    engine.feed_mic(chunk(2))
    assert 'provisional_finalize' in session.events
    assert engine.provisional is True and engine.draft_active is True
    engine.next_token_at = -1
    engine.pump()
    assert session.spec_clauses
    engine.spec_wavs['ドラフト。'] = b'RIFF-kept'
    engine._finish_correction()         # end がすぐ確定した想定
    assert 'take_speculative' in session.events
    assert any(m.get('kept') for m in sent)


def test_eager_then_more_audio_rolls_back_only_the_draft():
    """eager のあとに続きがあったとき、追記済みの音声は残し、生成分だけ捨てる。"""
    engine, atd, session, synth, sent = build([OP.END], tokens=50)
    engine.set_playing(True)
    engine.feed_mic(chunk(5))
    atd.events = [OP.TAKEN, OP.EAGER, None, OP.END]
    engine.feed_mic(chunk(4))
    assert 'provisional_finalize' in session.events
    before = len(session.audio)
    engine.next_token_at = -1
    engine.pump()
    engine.spec_wavs['ドラフト。'] = b'RIFF-kept'
    engine.feed_mic(chunk(5))           # end + grace
    assert 'drop_draft' in session.events
    assert len(session.audio) >= before  # 音声は捨てず、ドラフトだけ巻き戻す
    assert 'finalize_correction' in session.events
    assert 'keep_speculative' in session.events
    assert any(m.get('kept') for m in sent)


def test_partial_draft_starts_without_eager():
    """eager が来なくても、訂正発話の途中でドラフトを始める（後半と生成を重ねる）。"""
    engine, atd, session, synth, sent = build([OP.END], tokens=50)
    engine.partial_draft_after_s = 1.5
    engine.set_playing(True)
    engine.feed_mic(chunk(5))
    atd.events = [OP.TAKEN, None]
    engine.feed_mic(chunk(1))
    assert engine.provisional is False
    engine.partial_deadline = 0          # 1.5 秒経過した想定
    atd.events = [None]
    engine.feed_mic(chunk(1))
    assert engine.provisional is True
    assert 'provisional_finalize' in session.events


def test_old_turns_are_folded_into_a_short_summary():
    import threading

    class Dummy:
        lock = threading.Lock()
        history_turns = 2
        summary = ''
        summary_max_chars = 200
        turns = [
            {'user': 'りんごを3個', 'assistant': '三個ね。'},
            {'user': 'やっぱり5個', 'assistant': '五個に変えるわ。'},
            {'user': 'ありがとう', 'assistant': 'どういたしまして。'},
        ]
        _compact = duplex_engine.GemmaSession._compact

    dummy = Dummy()
    dummy._compact()
    assert len(dummy.turns) == 2
    assert 'りんごを3個' in dummy.summary


def test_summarize_turn_keeps_the_key_words():
    text = duplex_engine.summarize_turn({'user': 'りんごを3個お願いします', 'assistant': '三個ね。'})
    assert 'りんごを3個' in text and '三個' in text


def test_fillers_are_not_read_aloud_again():
    assert duplex_engine.is_substantive('りんごを五個でお願いできるかしら？')
    assert not duplex_engine.is_substantive('うーん、')
    assert not duplex_engine.is_substantive('そうね…。')
    assert not duplex_engine.is_substantive('じゃあ、')


def test_correction_answer_skips_filler_clauses():
    emitted = []

    class Dummy:
        gestures = []
        correction_mode = True
        speculative = False
        on_clause = staticmethod(emitted.append)
        _emit = duplex_engine.GemmaSession._emit

    dummy = Dummy()
    dummy._emit('うーん、')
    dummy._emit('三個じゃなくて五個でしょ。')
    assert emitted == ['三個じゃなくて五個でしょ。']


class _FakeLogits:
    def __getitem__(self, _key):
        return self

    def argmax(self):
        return 7


class _FakeTokenizer:
    @staticmethod
    def decode(_ids, skip_special_tokens=True):
        return 'x'


class _MtpSessionDummy:
    generate_one = OP.GemmaSession.generate_one
    _fill_mtp_buffer = OP.GemmaSession._fill_mtp_buffer
    _restore_mtp_checkpoint = OP.GemmaSession._restore_mtp_checkpoint
    _disable_mtp = OP.GemmaSession._disable_mtp
    _flush_mtp_tail = OP.GemmaSession._flush_mtp_tail
    _record_mtp_round = OP.GemmaSession._record_mtp_round

    def __init__(self):
        self.generating = True
        self.finished = False
        self.mtp_active = True
        self.assistant = object()
        self._mtp_hidden = object()
        self._mtp_shared_kv = object()
        self._mtp_last_token = 6
        self._mtp_pending = []
        self._mtp_checkpoint = None
        self._mtp_prev = False
        self._positions = 12
        self.last_logits = _FakeLogits()
        self.response_ids = []
        self.max_tokens = 48
        self.eos = 999
        self.turn_end = 998
        self.tok = _FakeTokenizer()
        self.clause_buf = ''
        self.emitted = ''
        self.clause_token_start = 0
        self.appended = []
        self.mtp_rounds = 0
        self.mtp_proposed = 0
        self.mtp_accepted = 0
        self.mtp_generated = 0
        self.mtp_draft_s = 0.0
        self.mtp_verify_s = 0.0
        self.mtp_fallbacks = 0
        self.mtp_fallback_reason = None
        self.mtp_window_rounds = 0
        self.mtp_window_proposed = 0
        self.mtp_window_accepted = 0
        self.crops = []
        self.cache = type('Cache', (), {'crop': lambda _self, n: self.crops.append(n)})()

    def _append_ids(self, ids, **_kwargs):
        self.appended.append(ids)

    def _crop_cache(self, n):
        self.crops.append(-n)


def test_mtp_runtime_failure_rolls_back_and_continues_with_normal_generation():
    session = _MtpSessionDummy()

    def fail_round():
        session._positions = 20       # target verify が cache を進めたあとの失敗を模倣
        session._mtp_pending = [31]  # 検証途中の token が通常生成へ紛れ込まないこと
        raise RuntimeError('injected MTP failure')

    session._mtp_round = fail_round
    assert session.generate_one() is True
    assert session.response_ids == [7]  # target の通常 greedy token をそのまま生成
    assert session.appended == [[7]]
    assert session.crops == [-8]
    assert session._positions == 12
    assert session._mtp_pending == []
    assert session.mtp_active is False
    assert session.mtp_fallbacks == 1
    assert 'injected MTP failure' in session.mtp_fallback_reason


def test_mtp_low_acceptance_waits_for_eight_rounds_before_switching_to_normal_generation():
    session = _MtpSessionDummy()
    for _ in range(7):
        session._record_mtp_round(8, 0, 1, 0.1, 0.1)
    # S5 は最初の 3 ラウンドが 0 でも、後半の受入で 27.5% まで回復した。
    assert session.mtp_rounds == 7
    assert session.mtp_active is True
    session._record_mtp_round(8, 0, 1, 0.1, 0.1)
    assert session.mtp_rounds == 8
    assert session.mtp_proposed == 64
    assert session.mtp_active is False
    assert session.mtp_fallback_reason == 'low acceptance: 0/64'


def test_mtp_s5_acceptance_pattern_does_not_trigger_fallback():
    session = _MtpSessionDummy()
    for accepted in (0, 0, 0, 2, 6, 1, 0, 8, 4, 1):
        session._record_mtp_round(8, accepted, accepted + 1, 0.1, 0.1)
    assert session.mtp_proposed == 80
    assert session.mtp_accepted == 22
    assert session.mtp_active is True


def test_mtp_prime_first_token_makes_the_first_token_a_pending_bonus():
    session = _MtpSessionDummy()
    session.assistant = object()
    session._mtp_last_token = 6
    session.mtp_window_rounds = 5
    session.mtp_window_proposed = 10
    session.mtp_window_accepted = 3
    OP.GemmaSession._prime_mtp_first_token(session)
    assert session._mtp_pending == [7]   # last_logits の greedy token
    assert session._mtp_prev is True
    assert session._mtp_last_token == 7
    # 次の応答に向けて受入ウィンドウをリセットする（累計 stats は別）。
    assert (session.mtp_window_rounds, session.mtp_window_proposed,
            session.mtp_window_accepted) == (0, 0, 0)


def test_mtp_prime_first_token_is_noop_without_an_assistant():
    session = _MtpSessionDummy()
    session.assistant = None
    session._mtp_pending = []
    OP.GemmaSession._prime_mtp_first_token(session)
    assert session._mtp_pending == []
    assert session._mtp_prev is False


def test_mtp_disable_flushes_the_pending_bonus_once_before_normal_generation():
    session = _MtpSessionDummy()
    session.mtp_active = False
    session._mtp_prev = True
    session._mtp_last_token = 9
    session._mtp_pending = []
    assert session.generate_one() is True
    # bonus 9 を cache に流してから、通常生成の 7 を 1 token ずつ進める。
    assert session.appended == [[9], [7]]
    assert session.response_ids == [7]
    assert session._mtp_prev is False
    assert session._mtp_last_token is None
    session._mtp_prev = False
    session._mtp_last_token = None
    session.generate_one()
    assert session.appended == [[9], [7], [7]]


def test_mtp_pending_tokens_are_not_flushed_when_they_are_still_being_consumed():
    session = _MtpSessionDummy()
    session.mtp_active = False
    session._mtp_prev = True
    session._mtp_last_token = 9
    session._mtp_pending = [11, 12]
    assert session.generate_one() is True
    assert session.response_ids == [11]
    assert session._mtp_pending == [12]
    # まだ pending を消費している間は bonus を cache に流さない。
    assert session.appended == []
    session.generate_one()
    assert session.response_ids == [11, 12]
    assert session._mtp_pending == []
    assert session.appended == []


def test_crop_cache_at_exact_sliding_window_keeps_lengths_consistent():
    class Layer:
        def __init__(self, sliding=False):
            self.sliding_window = 512 if sliding else None
            self.length = 512
            self.calls = []

        def get_seq_length(self):
            return self.length

        def crop(self, n):
            self.calls.append(n)
            self.length += n

    sliding = Layer(sliding=True)
    full = Layer()
    dummy_layer = object()  # shared KV の DummyLayer は get_seq_length を持たない
    dummy = type('CacheOwner', (), {'cache': type('Cache', (), {
        'layers': [sliding, dummy_layer, full]})()})()
    OP.GemmaSession._crop_cache(dummy, 11)
    assert sliding.calls == [-11]  # keys が無い層だけ transformers の crop を使う
    assert full.calls == [-11]
    assert sliding.length == full.length == 501


def test_crop_cache_uses_recorded_tokens_when_sliding_window_has_extra_history():
    class Keys:
        def __init__(self, length):
            self.shape = (1, 1, length, 1)

        def __getitem__(self, key):
            stop = key[-2].stop
            return Keys(stop if stop >= 0 else self.shape[-2] + stop)

    class Layer:
        sliding_window = 512
        cumulative_length = 512
        keys = values = Keys(526)

        def get_seq_length(self):
            return self.cumulative_length

        def crop(self, _n):
            raise AssertionError('全長が残る層は transformers の sliding crop を通さない')

    layer = Layer()
    dummy = type('CacheOwner', (), {'cache': type('Cache', (), {'layers': [layer]})()})()
    OP.GemmaSession._crop_cache(dummy, 15)
    assert layer.cumulative_length == 497
    assert layer.keys.shape[-2] == layer.values.shape[-2] == 497


def test_crop_cache_preserves_recorded_history_when_mtp_rejects_draft():
    class Keys:
        def __init__(self, length):
            self.shape = (1, 1, length, 1)

        def __getitem__(self, _key):
            return Keys(831)

    class Layer:
        sliding_window = 512
        cumulative_length = 1190
        keys = values = Keys(839)

        def get_seq_length(self):
            return self.cumulative_length

    layer = Layer()
    dummy = type('CacheOwner', (), {'cache': type('Cache', (), {'layers': [layer]})()})()
    OP.GemmaSession._crop_cache(dummy, 8)
    assert layer.cumulative_length == 1182
    assert layer.keys.shape[-2] == layer.values.shape[-2] == 831


def test_mtp_verified_buffer_is_emitted_one_token_at_a_time_without_extra_forward():
    session = _MtpSessionDummy()
    session.mtp_active = False
    session._mtp_pending = [11, 12]

    def unexpected_append(_ids):
        raise AssertionError('検証済み token を target cache に二重追記してはいけない')

    session._append_ids = unexpected_append
    assert session.generate_one() is True
    assert session.generate_one() is True
    assert session.response_ids == [11, 12]
    assert session._mtp_pending == []


def chat_messages(sent):
    return [m for m in sent if m.get('type') == 'chat']


def test_reply_clauses_are_shown_in_the_chat_with_turn_and_reply_numbers():
    """読み上げる文節を、ターン・返答の番号付きで操作画面へ出す。"""
    engine, atd, session, _, sent = build([OP.END], tokens=5)
    engine.feed_mic(chunk(5))              # end → 猶予 → 確定 → 生成
    assert (engine.chat_turn, engine.chat_reply) == (1, 1)
    # 発話の検出時点で「あなた」の行が確保され、返答の文節はその後に並ぶ。
    assert chat_messages(sent) == [
        {'type': 'chat', 'role': 'user', 'text': '', 'turn': 1, 'reply': 1,
         'kind': 'turn', 'id': 'turn-1', 'state': 'listening'}]
    engine.chat_reply_clause('うーん、')
    assert chat_messages(sent) == [
        {'type': 'chat', 'role': 'user', 'text': '', 'turn': 1, 'reply': 1,
         'kind': 'turn', 'id': 'turn-1', 'state': 'listening'},
        {'type': 'chat', 'role': 'assistant', 'text': 'うーん、', 'turn': 1, 'reply': 1,
         'kind': 'reply'}]
    # 空の文節は出さない（身ぶりタグだけの文節と同じ扱い）。
    engine.chat_reply_clause('   ')
    assert len(chat_messages(sent)) == 2


def test_user_transcript_fills_the_bubble_reserved_at_speech_detection():
    """ASR の文字起こしは、検出時に確保した同じ行（同じ id）の中身を更新する。"""
    engine, atd, session, _, sent = build([OP.END], tokens=1)
    engine.feed_mic(chunk(5))
    assert len(session.on_user_text) == 1      # finish_model_turn に表示先が渡る
    session.on_user_text[0]('もしもし、例えば。')
    assert chat_messages(sent) == [
        {'type': 'chat', 'role': 'user', 'text': '', 'turn': 1, 'reply': 1,
         'kind': 'turn', 'id': 'turn-1', 'state': 'listening'},
        {'type': 'chat', 'role': 'user', 'text': 'もしもし、例えば。', 'turn': 1, 'reply': 1,
         'kind': 'turn', 'id': 'turn-1', 'state': 'done'}]


def test_empty_transcript_keeps_the_bubble_and_says_it_was_unheard():
    """文字起こしが空でも行は消さない（後ろの返答が上へ詰まらない）。"""
    engine, atd, session, _, sent = build([OP.END], tokens=1)
    engine.feed_mic(chunk(5))
    session.on_user_text[0]('   ')
    assert chat_messages(sent)[-1] == {
        'type': 'chat', 'role': 'user', 'text': OP.CHAT_UNHEARD, 'turn': 1, 'reply': 1,
        'kind': 'turn', 'id': 'turn-1', 'state': 'done'}


def test_unsubmitted_asr_still_closes_the_reserved_bubble():
    """ASR に渡せなかった（空の返答など）ときも、吹き出しを残したまま閉じる。"""
    engine, atd, session, _, sent = build([OP.END], tokens=1)
    session.asr_submitted = False
    engine.feed_mic(chunk(5))
    assert session.on_user_text and engine._current_user_chat() is None
    assert chat_messages(sent)[-1] == {
        'type': 'chat', 'role': 'user', 'text': OP.CHAT_UNHEARD, 'turn': 1, 'reply': 1,
        'kind': 'turn', 'id': 'turn-1', 'state': 'done'}


def test_text_input_closes_a_speech_bubble_that_is_still_waiting():
    """話しかけの途中でテキストへ切り替えても、「聞き取り中」を残さない。"""
    engine, atd, session, _, sent = build([OP.RESUMED], tokens=20)
    engine.feed_mic(chunk(1))
    assert chat_messages(sent)[0]['state'] == 'listening'
    engine.submit_text('テキストで続ける。')
    shown = chat_messages(sent)
    assert [message['kind'] for message in shown] == ['turn', 'turn', 'text']
    assert shown[1]['id'] == 'turn-1' and shown[1]['state'] == 'done'
    assert shown[1]['text'] == OP.CHAT_UNHEARD
    assert shown[2]['text'] == 'テキストで続ける。'


def test_correction_speech_is_transcribed_and_shown_once():
    """訂正発話は「あなた（訂正）」として出し、同じ音声をターンの文字起こしで二重に出さない。"""
    engine, atd, session, _, sent = build([OP.RESUMED, None, None, OP.END], tokens=50)
    engine.set_playing(True)
    for _ in range(8):
        engine.feed_mic(chunk(1))          # 発話 → 確定 → 1 回目の返答
    atd.events = [OP.TAKEN]
    engine.feed_mic(chunk(1))              # 割り込み
    atd.events = [OP.END, None, None, None, None]
    engine.feed_mic(chunk(5))              # 訂正発話の終わり＋猶予
    assert engine.collecting is False
    # 1 件目は割り込まれた元の発話（履歴に残す）、2 件目が訂正発話。
    assert len(session.transcribed) == 2
    # 訂正の発話も検出時点で確保済み（返答より先の位置）。
    pending = [message for message in chat_messages(sent) if message.get('state')]
    assert pending[-1] == {'type': 'chat', 'role': 'user', 'text': '', 'turn': 1,
                           'reply': 2, 'kind': 'correction', 'id': 'correction-2',
                           'state': 'correcting'}
    pcm_bytes, callback = session.transcribed[1]
    assert pcm_bytes
    callback('ごめん、五個で。')
    shown = chat_messages(sent)
    assert shown[-1] == {'type': 'chat', 'role': 'user', 'text': 'ごめん、五個で。', 'turn': 1,
                         'reply': 2, 'kind': 'correction', 'id': 'correction-2',
                         'state': 'done'}
    # 答え直しの文節は reply=2 として並ぶ。
    engine.chat_reply_clause('五個に変えるわね。')
    assert chat_messages(sent)[-1]['reply'] == 2
    # ターン確定時の文字起こしは履歴用だけ（表示用の callback は渡さない）。
    engine._settle_generation()
    assert session.on_user_text == []


def test_interrupted_turn_is_shown_before_the_correction():
    """割り込まれた元の発話も、遅れて文字起こしが出て訂正の前の行になる。"""
    engine, atd, session, _, sent = build([OP.RESUMED, None, None, OP.END], tokens=50)
    engine.set_playing(True)
    for _ in range(8):
        engine.feed_mic(chunk(1))
    atd.events = [OP.TAKEN]
    engine.feed_mic(chunk(1))              # 割り込み
    assert len(session.transcribed) == 1
    pcm_bytes, callback = session.transcribed[0]
    assert pcm_bytes
    callback('りんごを三個お願いします。')
    shown = chat_messages(sent)
    # 元の発話の行（turn-1）は確保された位置のまま、中身だけ更新される。
    assert shown[0] == {'type': 'chat', 'role': 'user', 'text': '', 'turn': 1, 'reply': 1,
                        'kind': 'turn', 'id': 'turn-1', 'state': 'listening'}
    assert shown[1] == {'type': 'chat', 'role': 'user', 'text': '', 'turn': 1, 'reply': 2,
                        'kind': 'correction', 'id': 'correction-2', 'state': 'correcting'}
    assert shown[-1] == {'type': 'chat', 'role': 'user',
                         'text': 'りんごを三個お願いします。', 'turn': 1,
                         'reply': 1, 'kind': 'turn', 'id': 'turn-1', 'state': 'done'}


def test_kept_clause_is_shown_in_the_chat():
    """訂正で残した（合成済みの）文節も、表示は同じ 1 行として出す。"""
    engine, _, _, _, sent = build([OP.END], tokens=1)
    engine.chat_turn, engine.chat_reply = 2, 3
    engine._emit_kept({'text': '[smile]五個に変えるわね。', 'spoken': '五個に変えるわね。'})
    assert chat_messages(sent) == [
        {'type': 'chat', 'role': 'assistant', 'text': '五個に変えるわね。', 'turn': 2, 'reply': 3,
         'kind': 'reply'}]


def test_chat_message_has_the_shape_the_browser_expects():
    message = OP.chat_message('assistant', 'こんにちは。', turn=4, reply=7, kind='reply')
    assert message == {'type': 'chat', 'role': 'assistant', 'text': 'こんにちは。',
                       'turn': 4, 'reply': 7, 'kind': 'reply'}


def test_text_input_starts_a_normal_reply_and_is_shown_immediately():
    engine, _, session, _, sent = build([None], tokens=20)
    assert engine.submit_text('  今日はどんな一日だった？  ') is True
    assert session.events[-1] == ('start_text_turn', '今日はどんな一日だった？')
    assert session.text_user == '今日はどんな一日だった？'
    assert engine.mode == 'model'
    assert chat_messages(sent)[0] == {
        'type': 'chat', 'role': 'user', 'text': '今日はどんな一日だった？',
        'turn': 1, 'reply': 1, 'kind': 'text',
    }
    assert engine.submit_text('   ') is False


def test_text_input_interrupts_the_current_reply_without_clearing_chat_numbers():
    engine, _, session, synth, sent = build([OP.END], tokens=50)
    engine.set_playing(True)
    engine.feed_mic(chunk(5))
    assert engine.submit_text('別の話をしよう。') is True
    assert {'type': 'interrupt', 'reason': 'text_input'} in sent
    assert synth.cancelled
    assert (engine.chat_turn, engine.chat_reply) == (2, 2)
    assert session.events[-1] == ('start_text_turn', '別の話をしよう。')


def test_gemma_text_turn_uses_text_prompt_instead_of_audio_placeholder():
    import threading

    class Tokenizer:
        def __init__(self):
            self.messages = None

        def apply_chat_template(self, messages, **_kwargs):
            self.messages = messages
            return 'text prompt'

        @staticmethod
        def encode(text, add_special_tokens=False):
            assert text == 'text prompt' and add_special_tokens is False
            return [10, 11]

    class Dummy:
        start_text_turn = OP.GemmaSession.start_text_turn
        _messages = OP.GemmaSession._messages
        lock = threading.Lock()
        turns = []
        summary = ''
        system_prompt = 'ロゼとして話す'
        tok = Tokenizer()

        def reset(self):
            self._text_user = ''

        def _append_ids(self, ids, **_kwargs):
            self.appended = ids

        def _begin_model_reply(self):
            self.started = True

    dummy = Dummy()
    dummy.start_text_turn('テキストで話しかける。')
    assert dummy.tok.messages[-1] == {'role': 'user', 'content': 'テキストで話しかける。'}
    assert dummy.appended == [10, 11]
    assert dummy._text_user == 'テキストで話しかける。'
    assert dummy.started is True


def test_text_turn_is_kept_in_history_without_running_asr():
    import threading

    class Transcriber:
        @staticmethod
        def submit(_pcm, _callback):
            raise AssertionError('テキスト入力を ASR に戻してはいけない')

    class Dummy:
        finish_model_turn = OP.GemmaSession.finish_model_turn
        lock = threading.Lock()
        turns = []
        emitted = 'こんにちは。今日もよろしくね。'
        gestures = []
        _text_user = 'テキストでこんにちは。'
        _audio_pcm = b'not audio input'
        transcriber = Transcriber()
        torch = type('Torch', (), {'cuda': type('Cuda', (), {'empty_cache': staticmethod(lambda: None)})()})()

        def _compact(self):
            self.compacted = True

        def reset(self):
            self.was_reset = True

    dummy = Dummy()
    called = []
    dummy.finish_model_turn(on_user_text=called.append)
    assert dummy.turns == [{'user': 'テキストでこんにちは。', 'assistant': 'こんにちは。今日もよろしくね。'}]
    assert dummy.compacted is True and dummy.was_reset is True
    assert called == []
