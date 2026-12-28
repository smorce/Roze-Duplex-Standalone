"""VAP の予測による猶予の短縮のテスト。短縮する条件、待つ条件、確定後の話し続け、記録。"""
import io
import json
import os
import threading
import time

import pytest

import duplex_engine as OP
import vap_shadow
from tests.test_duplex_engine import FakeSession, FakeSynth
from tests.test_empty_reply import LOUD, REPLY, Server, build as reply_engine, settle
from tests.test_end_audit import ScriptedAtd, Step, probs, speech
from tests.test_vap_shadow import make, record, rows, table, talk, tone, wait  # noqa: F401

CHUNK = 5120


class Vap:
    """予測だけを差し替えられる代役。判定のしかたは本物の still_talking を使う。"""
    FRESH_S, HEARD_S = vap_shadow.VapShadow.FRESH_S, vap_shadow.VapShadow.HEARD_S
    stopping = False
    child = None
    dead = frozenset()
    telling = False
    still_talking = vap_shadow.VapShadow.still_talking

    def __init__(self):
        self.received = self.now = 0
        self.latest = None
        self.lock = threading.Lock()
        self.rows = []

    def mic(self, pcm):
        self.received += len(pcm) // 2

    def judging(self, buffered):
        self.now = self.received - buffered

    def playing(self, sounding, voice):
        pass

    def opened(self, rec):
        pass

    def closed(self, rec):
        self.rows.append(dict(rec))

    def stats(self):
        return {}

    def predict(self, p, chunk, *, unknown=None, context=30.0, age=0.0):
        """chunk の終わりまで聞いた予測が届いた。"""
        self.latest = ((chunk + 1) * CHUNK, time.monotonic() - age, unknown, context,
                       [0.9, p, 0.9, 0.9], (None, 1))


def build(steps, threshold=0.3, **options):
    vap, sent = Vap(), []
    engine = OP.DuplexEngine(ScriptedAtd(steps), FakeSession(tokens=1), FakeSynth(), sent.append,
                             grace_chunks=4, tick_samples=320, vap_shadow=vap,
                             vap_grace_threshold=threshold, **options)
    return engine, vap


def step(engine, count=1):
    for _ in range(count):
        engine.feed_mic(tone(CHUNK, 0))


END_AT_3 = [Step(OP.TAKEN, probs(taken=0.9)), speech(), speech(),
            Step(OP.END, probs(end=0.8), raw=OP.END)]


def ended(tail=(), **options):
    """chunk 3 で END が出た直後の engine。"""
    engine, vap = build(END_AT_3 + list(tail) + [Step()] * 12, **options)
    step(engine, 4)
    assert engine.mode == 'user' and engine.policy.end_pending == 3
    return engine, vap


def committed_after(engine, limit=8):
    """END から何 chunk 目の処理で確定したか。"""
    for n in range(1, limit):
        step(engine)
        if engine.mode != 'user':
            return n
    return None


# ---- 短縮する ----

def test_low_prediction_commits_as_soon_as_it_arrives():
    engine, vap = ended()
    step(engine)                                # END の 1 chunk 後。予測はまだ届いていない
    engine.pump()
    assert engine.mode == 'user'
    vap.predict(0.1, 4)
    engine.pump()                               # 次のマイク音声を待たない
    assert engine.mode != 'user' and engine.vap_commits == 1
    assert engine.session.events.count('finalize_user') == 1
    step(engine, 6)
    assert engine.session.events.count('finalize_user') == 1     # 猶予の満了で二重に確定しない


def test_prediction_that_falls_later_in_the_grace_still_shortens():
    engine, vap = ended()
    vap.predict(0.8, 4)
    step(engine)
    assert engine.mode == 'user'
    vap.predict(0.2, 5)
    step(engine)
    assert engine.mode != 'user' and engine.vap_commits == 1


def test_shortest_grace_follows_the_setting():
    engine, vap = ended(vap_grace_chunks=2)
    vap.predict(0.1, 4)
    step(engine)
    assert engine.mode == 'user'
    vap.predict(0.1, 5)
    step(engine)
    assert engine.mode != 'user'


def test_unfed_end_of_the_utterance_reaches_the_model():
    """下書きが無いまま短縮しても、tick に満たない残りの音声を捨てない。"""
    engine, vap = build(END_AT_3 + [Step()] * 8)
    engine.tick_samples = 7680                  # 本番と同じ 480ms
    heard = []
    append = engine.session.append_audio
    engine.session.append_audio = lambda pcm, *a, **k: (heard.append(pcm), append(pcm, *a, **k))[1]
    engine.feed_mic(tone(CHUNK * 5, 1000))      # 480ms ごとに渡すと、160ms 余る長さ
    vap.predict(0.1, 4)
    engine.pump()
    assert engine.mode != 'user'
    assert b''.join(heard).count(tone(1, 1000)) >= CHUNK * 5


# ---- 短縮しない（従来の猶予） ----

@pytest.mark.parametrize('case', ['none', 'high', 'edge', 'before', 'old', 'unknown', 'fresh_model'])
def test_without_a_usable_low_prediction_the_full_grace_is_kept(case):
    engine, vap = ended()
    predict = {
        'none': lambda chunk: None,
        'high': lambda chunk: vap.predict(0.8, chunk),
        'edge': lambda chunk: vap.predict(0.3, chunk),
        'before': lambda chunk: vap.predict(0.1, 3),            # END までしか聞いていない
        'old': lambda chunk: vap.predict(0.1, chunk, age=0.7),
        'unknown': lambda chunk: vap.predict(0.1, chunk, unknown=12.0),
        'fresh_model': lambda chunk: vap.predict(0.1, chunk, context=3.9),
    }[case]
    for n in range(1, 5):
        assert engine.mode == 'user'
        predict(3 + n)
        engine.pump()
        step(engine)
    assert engine.mode != 'user' and engine.vap_commits == 0
    (end,) = [r for r in vap.rows if r['event'] == 'end']
    assert (end['outcome'], end['waited'], end['fast']) == ('committed', 4, None)


def test_disabled_setting_never_shortens():
    engine, vap = ended(threshold=None)
    vap.predict(0.0, 7)
    assert not engine.awaiting_vap and committed_after(engine) == 4


def test_missing_vap_ignores_the_setting():
    engine = OP.DuplexEngine(ScriptedAtd(END_AT_3 + [Step()] * 8), FakeSession(tokens=1), FakeSynth(),
                             lambda message: None, grace_chunks=4, tick_samples=320,
                             vap_grace_threshold=0.3)
    step(engine, 4)
    assert committed_after(engine) == 4


def test_speech_that_resumes_first_cancels_the_end():
    engine, vap = ended([Step(OP.RESUMED, probs(resumed=0.9))])
    vap.predict(0.1, 4)
    step(engine)
    engine.pump()
    assert engine.mode == 'user' and engine.policy.end_pending is None and engine.vap_commits == 0


def test_turn_that_played_a_pre_ack_keeps_the_full_grace():
    engine, vap = ended()
    engine.pre_ack_sent = True
    vap.predict(0.1, 7)
    assert committed_after(engine) == 4


def test_sound_after_the_draft_waits_for_the_atd():
    """実機で、話し直した直後の低い予測で確定した。ATD が気づくまでの間は短縮しない。"""
    engine, vap = ended([Step(), Step(OP.TAKEN, probs(taken=0.9))])
    engine.turn_draft = True
    engine.session.user_audio = lambda: tone(CHUNK, 1000)
    engine.session.drop_turn_draft = lambda: None
    engine.feed_mic(tone(CHUNK, 1000))
    vap.predict(0.1, 4)
    engine.pump()
    assert engine.mode == 'user' and engine.vap_commits == 0
    engine.feed_mic(tone(CHUNK, 1000))          # 話し続けの合図で END が取り消される
    assert engine.policy.end_pending is None and engine.policy.grace_cancelled == 1


# ---- 確定した後の話し続け ----

def shortened(tail):
    engine, vap = ended(tail)
    vap.predict(0.1, 4)
    step(engine)
    assert engine.mode != 'user' and engine.vap_commits == 1
    return engine, vap


def test_speech_after_a_shortened_commit_becomes_a_correction():
    engine, vap = build(END_AT_3 + [Step(), speech(), Step(OP.TAKEN, probs(taken=0.9)), speech()]
                        + [Step()] * 8)
    engine.session.tokens = 50
    step(engine, 4)
    vap.predict(0.1, 4)
    step(engine)
    assert engine.mode == 'model' and engine.session.generating
    engine.feed_mic(tone(CHUNK, 700))           # ATD が気づく前の続き
    engine.feed_mic(tone(CHUNK, 800))
    assert engine.collecting and engine.policy.barge_ins == 1
    assert engine.correction_buf == tone(CHUNK, 700) + tone(CHUNK, 800)     # 捨てていない
    (end,) = [r for r in vap.rows if r['event'] == 'end']
    assert (end['outcome'], end['resumed'], end['fast']) == ('resumed', 3, 1)


def test_correction_keeps_its_own_grace():
    def run(threshold):
        steps = END_AT_3 + [Step()] * 4 + [Step(OP.TAKEN, probs(taken=0.9)), speech(),
                                          Step(OP.END, probs(end=0.8), raw=OP.END)] + [Step()] * 8
        engine, vap = build(steps, threshold=threshold)
        engine.session.tokens = 50
        step(engine, 10)                        # 確定（chunk 7）の後に割り込む
        assert engine.collecting
        step(engine)
        waited = 0
        while engine.collecting:
            vap.predict(0.0, engine.chunk)
            engine.pump()
            step(engine)
            waited += 1
        return waited, engine.vap_commits, engine.session.events
    assert run(0.3) == run(None)
    assert run(0.3)[1] == 0


def live(tmp_path, tail):
    """下書きの生成がすべて済んだ状態で短縮した engine（実セッション + 偽の Magnitude サーバー）。"""
    vap, server = Vap(), Server([REPLY, REPLY, REPLY])
    events = [OP.TAKEN, None, OP.EAGER, OP.END, None] + list(tail) + [None] * 20
    engine, session, synth, sent = reply_engine(tmp_path, server, events, vap_shadow=vap,
                                                vap_grace_threshold=0.3)
    engine.feed_mic(LOUD * 3)
    engine.feed_mic(tone(CHUNK, 0))
    wait(lambda: engine.pump() is not None and session._round_stopped)
    vap.predict(0.1, 4)
    engine.feed_mic(tone(CHUNK, 0))
    assert engine.vap_commits == 1 and engine.mode == 'model'
    wait(lambda: engine.pump() is not None and not session.generating)
    return engine, session, server, sent, vap


@pytest.mark.parametrize('event', [OP.TAKEN, OP.RESUMED])
@pytest.mark.parametrize('after', [2, 3, 4])
@pytest.mark.parametrize('playback', ['waiting', 'playing', 'heard'])
def test_speech_within_the_original_grace_corrects_a_finished_reply(tmp_path, event, after, playback):
    engine, session, server, sent, vap = live(tmp_path, [None] * (after - 2) + [event])
    assert session.finished and session.turns == []
    if playback != 'waiting':
        engine.set_playing(True)
    if playback == 'heard':
        engine.set_playing(False)
    quiet = after - 2
    for n in range(quiet):
        engine.feed_mic(tone(CHUNK, 700))       # ATD が気づく前の続き
        engine.pump()
    engine.feed_mic(tone(CHUNK, 800))
    assert engine.collecting and engine.chat_turn == 1 and engine.policy.barge_ins == 1
    assert engine.correction_buf == tone(CHUNK, 700) * quiet + tone(CHUNK, 800)
    (end,) = [r for r in vap.rows if r['event'] == 'end']
    assert (end['outcome'], end['resumed'], end['fast']) == ('resumed', after, 1)
    first = len(server.starts[0]['audio'])
    engine._finish_correction()
    settle(engine, session)                     # 元の発話も聞いたまま答え直し、履歴は 1 ターン
    assert len(server.starts[-1]['audio']) > first
    assert session.turns[0]['assistant'] == REPLY


def test_speech_after_the_original_grace_is_a_new_turn(tmp_path):
    engine, session, _, _, vap = live(tmp_path, [None] * 3 + [OP.TAKEN])
    engine.feed_mic(tone(CHUNK, 0) * 2)
    assert session.turns == []
    engine.feed_mic(tone(CHUNK, 0))             # 元の猶予の終わり
    assert [turn['assistant'] for turn in session.turns] == [REPLY]
    engine.feed_mic(tone(CHUNK, 800))
    assert engine.mode == 'user' and engine.chat_turn == 2 and not engine.collecting
    assert [r['outcome'] for r in vap.rows] == ['committed'] * 2


@pytest.mark.parametrize('how', ['text', 'reset', 'mic_stops'])
def test_a_finished_reply_stays_in_the_history_however_the_grace_ends(tmp_path, how):
    engine, session, _, _, _ = live(tmp_path, [])
    if how == 'text':
        assert engine.submit_text('次の話')
        assert engine.chat_turn == 2
    elif how == 'reset':
        engine.reset()
    else:
        engine.pump()
        assert session.turns == []
        engine.stepped_at -= OP.MIC_STALL_S + 0.1
        engine.pump()
    assert [turn['assistant'] for turn in session.turns][:1] == [REPLY]
    assert engine.grace_until is None and not engine.close_held


# ---- worker の停止・失敗 ----

@pytest.mark.parametrize('failure', ['exit', 'fatal', 'fatal_without_id', 'error', 'write', 'gap', 'close'])
def test_prediction_is_dropped_when_its_stream_ends(make, failure):  # noqa: F811
    shadow = make()
    shadow.HEARD_S = 0.0
    shadow.mic(tone(CHUNK, 0))
    wait(lambda: shadow.still_talking(0) == 0.0)
    child, stream = shadow.child, str(shadow.stream)

    def say(message):
        shadow.arrived.append((child, time.monotonic(), message))
        shadow._put('wake')
    if failure == 'exit':
        child.kill()
    elif failure == 'write':
        shadow._put('boom')                     # 専用スレッドの例外
    elif failure == 'gap':
        shadow.received += CHUNK                # 途切れて、流れを作り直す
        shadow.mic(tone(10, 0))
    elif failure == 'close':
        shadow.close()
    else:
        say({'type': failure.split('_')[0], 'error': {'message': 'x'},
             **({} if failure == 'fatal_without_id' else {'id': stream})})
    wait(lambda: shadow.latest is None or shadow.stopping, 0.5)
    assert shadow.still_talking(0) is None
    if failure in ('fatal', 'fatal_without_id', 'error'):
        # 失敗の後に届いた、同じ流れの予測も使わない。
        shadow.arrivals[(int(stream), 9)] = (CHUNK * 2, time.monotonic(), None)
        before = shadow.predictions
        say({'type': 'prediction', 'id': stream, 'seq': 9, 'frame': {'p_bins': [[0.0] * 4] * 2}})
        shadow.voice('barrier', '')
        wait(lambda: 'barrier' in shadow.wavs)
        assert shadow.predictions == before + (1 if failure == 'error' else 0)
        assert shadow.still_talking(0) is None


@pytest.mark.parametrize('failure', ['exit', 'fatal'])
def test_failed_worker_returns_to_the_full_grace(make, failure):  # noqa: F811
    """低い予測が届いた直後に worker が止まったら、その予測では確定しない。"""
    shadow = make()
    shadow.HEARD_S = 0.5
    engine = OP.DuplexEngine(ScriptedAtd(END_AT_3 + [Step()] * 8), FakeSession(tokens=1), FakeSynth(),
                             lambda message: None, grace_chunks=4, tick_samples=320,
                             vap_shadow=shadow)      # 予測が届くまでは短縮しない
    talk(engine, 4, 1000)
    talk(engine, 1)
    wait(lambda: shadow.still_talking(CHUNK * 5 - 1280) == 0.0)
    if failure == 'exit':
        shadow.child.kill()
    else:
        shadow.arrived.append((shadow.child, time.monotonic(),
                               {'type': 'fatal', 'error': {'message': 'x'}}))
        shadow._put('wake')
    wait(lambda: shadow.latest is None, 0.5)
    engine.vap_grace_threshold = 0.3
    engine.pump()
    assert engine.mode == 'user' and engine.vap_commits == 0
    talk(engine, 3)
    assert engine.mode != 'user' and engine.vap_commits == 0
    assert shadow.restarts == 0
    wait(lambda: shadow.restarts == 1)          # 次の発話を始めなくても worker は復旧する

    recovered = OP.DuplexEngine(ScriptedAtd(END_AT_3 + [Step()] * 8), FakeSession(tokens=1), FakeSynth(),
                                lambda message: None, grace_chunks=4, tick_samples=320,
                                vap_shadow=shadow, vap_grace_threshold=0.3)
    talk(recovered, 4, 1000)
    talk(recovered, 1)
    wait(lambda: recovered.pump() is not None and recovered.mode != 'user', 3)
    talk(recovered, 3)
    wait(lambda: shadow.written == 2)
    first, second = rows(shadow)
    assert first['waited'] == 4 and not first.get('fast')
    assert second['fast'] == 1 and second['worker_restarts'] == 1 and recovered.vap_commits == 1


class Pipe(io.RawIOBase):
    """読み方によらず、必ず os.read を通る出力（読んだ時点をテストが記録できる）。"""
    def __init__(self, fd):
        self.fd = fd

    def fileno(self):
        return self.fd

    def readable(self):
        return True

    def readinto(self, buffer):
        data = os.read(self.fd, len(buffer))
        buffer[:len(data)] = data
        return len(data)


class Worker:
    """出力をテストが決める worker の代役。出力は本物と同じくパイプで渡す。"""
    def __init__(self):
        self.stdin, self.killed = io.BytesIO(), False
        out, self.output = os.pipe()
        self.stdout = io.BufferedReader(Pipe(out))

    def say(self, *messages):
        os.write(self.output, b''.join(json.dumps(m).encode() + b'\n' for m in messages))

    def fail(self, failure, stream='1'):
        """failure を出力する。exit 以外では、worker はまだ終了していない。"""
        if failure == 'exit':
            os.close(self.output)
        elif failure == 'read_error':
            sink = os.open(os.devnull, os.O_WRONLY)  # 読める合図は来るが、読むと本物の OSError になる
            os.dup2(sink, self.stdout.fileno())
            os.close(sink)
        else:
            self.say({'type': failure.split('_')[0], 'error': {'message': 'x'},
                      **({'id': stream} if failure.endswith('_with_id') else {})})

    def kill(self):
        self.killed = True

    def wait(self, timeout=None):
        assert self.killed


FAILURES = ['exit', 'fatal', 'fatal_with_id', 'error', 'error_with_id', 'read_error']


@pytest.mark.parametrize(('failure', 'when', 'expected'), [
    ('error', 'before_gap', 0.1),
    ('error_with_id', 'before_gap', 0.1),
    ('error', 'after_end', 0.1),
    ('error', 'current', None),
])
def test_stream_error_scope_is_fixed_at_receive(tmp_path, failure, when, expected):
    shadow = vap_shadow.VapShadow(['unused'], tmp_path, 'run')
    shadow.child = child = Worker()
    frame = bytes(vap_shadow.FRAME * 2)
    pos = 0

    def mic(frames=1):
        nonlocal pos
        shadow._on_mic(pos, frame * frames, time.monotonic(), shadow.sound)
        pos += vap_shadow.FRAME * frames

    def receive():
        with shadow.lock:
            rest, messages = shadow._receive(child, b'')
        assert rest == b''
        shadow.arrived.extend((child, time.monotonic(), message) for message in messages)

    try:
        mic()
        if when == 'after_end':
            shadow._end_stream()
        child.fail(failure)
        receive()
        if when == 'current':
            assert (child, '1') in shadow.dead
        elif when == 'after_end':
            assert shadow.still_talking(0) is None
        if when != 'current':
            pos += vap_shadow.FRAME          # 1 フレーム抜けたため、次の入力から別の流れを開始する。
        frames = int(shadow.HEARD_S * vap_shadow.SR / vap_shadow.FRAME)
        mic(frames - (shadow.sent if when == 'current' else 0))
        assert shadow.stream == (1 if when == 'current' else 2)
        child.say({'type': 'prediction', 'id': str(shadow.stream), 'seq': shadow.sent - 1,
                   'frame': {'p_bins': [[0.1] * 4] * 2}})
        receive()
        assert shadow.predictions == 0
        shadow._drain()
        assert shadow.predictions == 1
        assert shadow.still_talking(0) == expected
        assert (shadow.base is None) == (expected is None)
    finally:
        os.close(child.output)
        os.close(child.stdout.fileno())
        child.stdout.close()


def reading(shadow, child=None):
    """読み取りスレッドを動かす。"""
    thread = threading.Thread(target=shadow._read, args=(child or shadow.child,), daemon=True)
    thread.start()
    return thread


@pytest.mark.parametrize('order', ['before', 'after'])
@pytest.mark.parametrize('failure', [None] + FAILURES)
def test_received_failure_beats_a_prediction_still_in_the_queue(tmp_path, failure, order):
    """失敗を受信した後は、専用スレッドが失敗まで処理していなくても、先に届いた予測で短縮しない。

    before: 予測の処理が受信より前 / after: 受信した後に予測を処理。専用スレッドは使わず、順に動かす。
    """
    shadow = vap_shadow.VapShadow(['unused'], tmp_path, 'run')
    shadow.HEARD_S, shadow.FRESH_S = 0.5, 60.0
    engine = OP.DuplexEngine(ScriptedAtd(END_AT_3 + [Step()] * 8), FakeSession(tokens=1), FakeSynth(),
                             lambda message: None, grace_chunks=4, tick_samples=320,
                             vap_shadow=shadow, vap_grace_threshold=0.3)
    shadow.child = child = Worker()
    talk(engine, 5)
    while not shadow.queue.empty():
        name, *args = shadow.queue.get()
        getattr(shadow, '_on_' + name)(*args)

    def process_predictions():
        held = [item for item in shadow.arrived
                if not isinstance(item[2], dict) or item[2].get('type') != 'prediction']
        for item in held:
            shadow.arrived.remove(item)         # 失敗の項目には、まだ達していない
        shadow._drain()
        assert shadow.latest is not None

    child.say(*({'type': 'prediction', 'id': '1', 'seq': seq, 'frame': {'p_bins': [[0.1] * 4] * 2}}
                for seq in range(shadow.sent)))
    if failure != 'read_error':
        reading(shadow)
        wait(lambda: len(shadow.arrived) == shadow.sent)
    else:                                       # 予測は、読めなくなる前に届いていた
        shadow.arrived.extend((child, time.monotonic(), message)
                              for message in shadow._receive(child, b'')[1])
    if order == 'before':
        process_predictions()
    if failure is not None:
        child.fail(failure)
        if failure == 'read_error':
            reading(shadow)
        wait(lambda: shadow.dead)
    if order == 'after':
        process_predictions()
    engine.pump()
    assert engine.vap_commits == (1 if failure is None else 0)
    if failure is not None:
        talk(engine, 2)
        assert engine.mode == 'user'
        talk(engine, 1)                         # 4 chunk の猶予で確定する
        assert engine.mode != 'user' and engine.vap_commits == 0


def deciding(tmp_path):
    """下書きがあり、END の 1 chunk 後に低い予測 0.1 が使える engine。worker の出力はテストが決める。"""
    shadow = vap_shadow.VapShadow(['unused'], tmp_path, 'run')
    shadow.HEARD_S, shadow.FRESH_S = 0.5, 60.0
    shadow.child = Worker()
    engine, session, synth, sent = reply_engine(
        tmp_path, Server([REPLY, REPLY]), [OP.TAKEN, None, OP.EAGER, OP.END] + [None] * 20,
        vap_shadow=shadow, vap_grace_threshold=0.3)
    engine.feed_mic(LOUD * 3)
    engine.feed_mic(tone(CHUNK, 0))
    wait(lambda: engine.pump() is not None and session._round_stopped)
    engine.feed_mic(tone(CHUNK, 0))
    while not shadow.queue.empty():
        name, *args = shadow.queue.get()
        getattr(shadow, '_on_' + name)(*args)
    predict(shadow, shadow.sent - 1, 0.1)
    assert engine.turn_draft and engine.policy.end_pending == 3 and engine.vap_commits == 0
    return engine, shadow


def predict(shadow, seq, p):
    shadow.arrived.append((shadow.child, time.monotonic(), {
        'type': 'prediction', 'id': str(shadow.stream), 'seq': seq, 'frame': {'p_bins': [[p] * 4] * 2}}))
    shadow._drain()


def receive(shadow, failure):
    """読み取りスレッドが失敗を受信した所まで進める（専用スレッドはまだ処理していない）。"""
    shadow.child.fail(failure, str(shadow.stream))
    reading(shadow)
    wait(lambda: shadow.dead)


@pytest.mark.parametrize('change', [None] + FAILURES + ['dropped', 'closing', 'high'])
def test_prediction_is_checked_again_right_before_the_commit(tmp_path, monkeypatch, change):
    """予測を取得した後、音の確認をしている間に使えなくなったら、その予測では確定しない。"""
    engine, shadow = deciding(tmp_path)
    judge, calls = OP.has_speech, []

    def has_speech(*args):
        if not calls and change is not None:
            if change == 'dropped':             # 書き込みの失敗や音声の途切れ
                shadow._drop_stream()
            elif change == 'closing':
                shadow.close()
            elif change == 'high':              # 新しい予測は「話し続ける」
                shadow.latest = shadow.latest[:4] + ([0.9] * 4,) + shadow.latest[5:]
            else:
                receive(shadow, change)
        calls.append(engine.vap_commits)
        return judge(*args)
    monkeypatch.setattr(OP, 'has_speech', has_speech)
    engine.pump()
    assert calls[0] == 0                        # 予測を取得し、まだ確定していない時点で変えた
    if change is None:
        assert engine.vap_commits == 1 and engine.mode == 'model'
        return
    assert engine.vap_commits == 0 and engine.policy.end_pending == 3
    engine.feed_mic(tone(CHUNK, 0) * 2)
    assert engine.mode == 'user'
    engine.feed_mic(tone(CHUNK, 0))             # 4 chunk の猶予で確定する
    assert engine.mode == 'model' and engine.vap_commits == 0


def full_grace(engine):
    assert engine.vap_commits == 0 and engine.mode == 'user' and engine.policy.end_pending == 3
    engine.feed_mic(tone(CHUNK, 0) * 2)
    assert engine.mode == 'user'
    engine.feed_mic(tone(CHUNK, 0))
    assert engine.mode == 'model' and engine.vap_commits == 0


@pytest.mark.parametrize('failure', FAILURES)
def test_failure_is_not_even_read_between_the_last_check_and_the_commit(tmp_path, monkeypatch, failure):
    """最後の照合中に worker が失敗しても、その出力を読むのは確定の後。読んだのに確定することはない。"""
    engine, shadow = deciding(tmp_path)
    check, calls, reads = shadow.still_talking, [], []
    real = os.read

    def read(*args):
        try:
            return real(*args)
        finally:
            reads.append(engine.policy.end_pending)     # 読み終えた（失敗した）時点で、確定前か
    monkeypatch.setattr(os, 'read', read)

    def still_talking(after):
        p = check(after)
        calls.append(p)
        if len(calls) == 2:
            shadow.child.fail(failure, str(shadow.stream))
            reading(shadow).join(0.1)
            assert reads == [] and not shadow.dead and engine.policy.end_pending == 3
        return p
    shadow.still_talking = still_talking
    engine.pump()
    wait(lambda: shadow.dead)
    assert calls == [0.1, 0.1] and engine.vap_commits == 1
    assert 3 not in reads                       # 読んだ時点では、もう確定していた
    assert check(0) is None


@pytest.mark.parametrize('failure', FAILURES)
def test_commit_waits_for_a_failure_that_is_being_read(tmp_path, failure):
    """失敗を読み取り始めてから無効にするまでの間、engine は確定できず、4 chunk の猶予に戻る。"""
    engine, shadow = deciding(tmp_path)
    entered, release = threading.Event(), threading.Event()

    class Slow(set):                            # 読み取った後、無効にする直前で止める
        def add(self, source):
            entered.set()
            assert release.wait(5)
            super().add(source)
    shadow.dead = Slow()
    shadow.child.fail(failure, str(shadow.stream))
    reading(shadow)
    assert entered.wait(5)
    pump = threading.Thread(target=engine.pump)
    pump.start()
    pump.join(0.1)
    early = engine.vap_commits
    release.set()
    pump.join(5)
    assert early == 0
    full_grace(engine)


def test_unreadable_output_cleans_up_the_worker(tmp_path):
    """読み取りが例外で終わっても、予測の無効化と worker の後始末が必ず走る。"""
    engine, shadow = deciding(tmp_path)
    child = shadow.child
    child.fail('read_error')
    reading(shadow).join(5)
    assert child in shadow.dead and child.killed
    full_grace(engine)
    shadow._drain()
    assert shadow.child is None and shadow.latest is None      # 次のマイクで起動し直せる


@pytest.mark.parametrize('failure', [None] + FAILURES)
@pytest.mark.parametrize('current', [False, True])
def test_failure_only_affects_the_worker_it_came_from(tmp_path, failure, current):
    """書き込みの失敗で worker を交代した後、前の worker の失敗を読んでも、いまの予測で短縮する。"""
    engine, shadow = deciding(tmp_path)
    old, new = shadow.child, Worker()

    class Broken(io.BytesIO):
        def write(self, data):
            raise BrokenPipeError
    old.stdin = Broken()
    with pytest.raises(BrokenPipeError):
        shadow._tell({})
    assert shadow.child is None and shadow.latest is None
    shadow.child = new
    shadow._begin_stream(engine.end_heard[0] - CHUNK * 3)
    end = engine.end_heard[0] + CHUNK
    shadow.arrivals[(shadow.stream, 11)] = (end, time.monotonic(), None)
    # 古い worker が現行の流れ番号を返しても、新しい予測の入力に対応づけない。
    shadow.arrived.append((old, time.monotonic(), {
        'type': 'prediction', 'id': str(shadow.stream), 'seq': 11, 'frame': {'p_bins': [[0.0] * 4] * 2}}))
    predict(shadow, 11, 0.1)
    assert shadow.stream == 2 and shadow.still_talking(0) == 0.1
    source = new if current else old
    if failure is not None:
        source.fail(failure, '2' if current else '1')
        reading(shadow, source)
        if failure == 'error' and not current:
            wait(lambda: shadow.arrived)      # 旧 worker の番号なし error には現行の流れを割り当てない。
        else:
            wait(lambda: shadow.dead)
        if failure in ('exit', 'read_error'):
            wait(lambda: shadow.arrived)
    if failure is None or not current:
        shadow._drain()                         # 専用スレッドの処理が済んでも変わらない
        assert shadow.still_talking(0) == 0.1 and shadow.child is new
        engine.pump()
        assert engine.vap_commits == 1
    else:                                       # 対照: いまの worker の失敗なら短縮しない
        assert shadow.still_talking(0) is None
        engine.pump()
        full_grace(engine)


@pytest.mark.parametrize('line', [b'[]', b'1', b'null', b'{', b'\xff'])
def test_odd_output_does_not_stop_the_reader(tmp_path, line):
    engine, shadow = deciding(tmp_path)
    os.write(shadow.child.output, line + b'\n{"type": "rea')
    reading(shadow)
    os.write(shadow.child.output, b'dy"}\n')       # 行の途中で分かれて届く
    wait(lambda: shadow.arrived)
    assert shadow.arrived[0][2] == {'type': 'ready'} and not shadow.dead
    engine.pump()
    assert engine.vap_commits == 1


@pytest.mark.parametrize('broken', [True, False])
def test_no_commit_while_a_write_may_be_failing(tmp_path, broken):
    """書き込みの失敗も、後始末が済む前に確定が割り込めない。成功なら、その後の pump で短縮する。"""
    engine, shadow = deciding(tmp_path)
    commits = []

    class Stdin(io.BytesIO):
        def flush(self):
            engine.pump()
            commits.append(engine.vap_commits)
            if broken:
                raise BrokenPipeError
    shadow.child.stdin = Stdin()
    if broken:
        with pytest.raises(BrokenPipeError):
            shadow._tell({})
    else:
        shadow._tell({})
    assert commits == [0]
    if broken:
        full_grace(engine)
    else:
        engine.pump()
        assert engine.vap_commits == 1


# ---- 記録と集計 ----

def test_shortened_commit_is_watched_to_the_end_of_the_original_grace():
    engine, vap = shortened([])
    assert vap.rows == []
    step(engine, 2)
    assert vap.rows == []
    step(engine)
    (end,) = vap.rows
    assert (end['outcome'], end['waited'], end['fast'], end['fast_p']) == ('committed', 4, 1, 0.1)
    assert end['fast_ms'] >= 0


def test_reset_after_a_shortened_commit_is_unknown():
    engine, vap = shortened([])
    engine.reset()
    assert [(r['outcome'], r['fast']) for r in vap.rows] == [('unknown', 1)]


def summary(tmp_path, capsys, vap):
    return table(tmp_path, capsys, [{**record('committed', 0.1), **row} for row in vap.rows])


@pytest.mark.parametrize('playback', ['waiting', 'playing', 'heard'])
@pytest.mark.parametrize('event', [OP.TAKEN, OP.RESUMED])
def test_microphone_stall_closes_the_shortening_as_unknown(tmp_path, capsys, playback, event):
    """観測を打ち切っても短縮 1 件は残り、その後の新しい発話は誤 END に入らない。"""
    engine, session, _, _, vap = live(tmp_path, [event])
    if playback != 'waiting':
        engine.set_playing(True)
    if playback == 'heard':
        engine.set_playing(False)
    engine.stepped_at -= 3.2
    engine.pump()
    assert [turn['assistant'] for turn in session.turns] == [REPLY]
    closed = [(r['event'], r['outcome'], r['resumed'], r['fast']) for r in vap.rows]
    assert closed == [('eager', 'unknown', None, None), ('end', 'unknown', None, 1)]
    assert '短縮 1 件' in summary(tmp_path, capsys, vap)     # 次の音声が無くても数える
    engine.feed_mic(tone(CHUNK, 800))
    assert engine.chat_turn == 2 and not engine.collecting
    assert len(vap.rows) == 2 and engine.end_audit.open == []
    out = summary(tmp_path, capsys, vap)
    assert '短縮 1 件' in out and '誤END: 0/0（件数不足）、結果不明 1 件' in out


def test_microphone_stall_while_the_reply_is_generated_is_unknown_too():
    engine, vap = build(END_AT_3 + [Step(), Step(OP.TAKEN, probs(taken=0.9))] + [Step()] * 8)
    engine.session.tokens = 50
    step(engine, 4)
    vap.predict(0.1, 4)
    step(engine)
    assert engine.session.generating
    engine.stepped_at -= 3.2
    engine.pump()
    step(engine)                                # 返答への割り込みだが、END の再開ではない
    assert engine.collecting
    assert [(r['outcome'], r['fast']) for r in vap.rows] == [('unknown', 1)]


def test_eager_before_a_shortened_end_is_closed_with_it():
    engine, vap = build([Step(OP.TAKEN, probs(taken=0.9)), Step(OP.EAGER, probs(eager=0.8)), Step(),
                         Step(OP.END, probs(end=0.8), raw=OP.END)] + [Step()] * 8)
    step(engine, 4)
    vap.predict(0.1, 4)
    step(engine, 4)
    assert [(r['event'], r['outcome'], r['waited'], r['fast']) for r in vap.rows] == [
        ('eager', 'committed', 6, None), ('end', 'committed', 4, 1)]


def test_one_shortening_is_one_record_even_when_the_grace_restarted(tmp_path, capsys):
    """END → 背景発話 → END で数え直した後に短縮し、話し続けた。"""
    end = Step(OP.END, probs(end=0.8), raw=OP.END)
    engine, vap = build(END_AT_3[:2] + [Step(OP.EAGER, probs(eager=0.8)), end, speech(), end, Step(),
                                        Step(OP.TAKEN, probs(taken=0.9))] + [Step()] * 8)
    step(engine, 6)
    vap.predict(0.1, 6)
    step(engine, 2)
    assert engine.vap_commits == 1
    assert [(r['event'], r['chunk'], r['outcome'], r['fast']) for r in vap.rows] == [
        ('eager', 2, 'resumed', None), ('end', 3, 'resumed', None), ('end', 5, 'resumed', 1)]
    out = table(tmp_path, capsys, [{**record('resumed', 0.1), **row} for row in vap.rows])
    assert '通常ターンの END 2 件 / 短縮 1 件' in out and '誤END: 1/1' in out


def test_table_skips_ends_that_were_recounted_before_the_commit(tmp_path, capsys):
    """数え直しになった END にも fast を付けていた頃の記録でも、短縮 1 回は 1 件。"""
    cut = {'fast_p': 0.1, 'fast_ms': 400}
    out = table(tmp_path, capsys, [record('resumed', 0.1, fast=3, next=2, **cut),
                                   record('resumed', 0.1, fast=1, next=None, **cut),
                                   record('committed', 0.1, fast=1, next=3, **cut)])
    assert '短縮 2 件' in out and '誤END: 1/2' in out


def test_real_worker_shortens_and_records_the_value(make):  # noqa: F811
    """本物の受け渡し（別スレッド・常駐 worker）でも、無音の予測で短縮し、記録に残る。"""
    shadow = make()
    shadow.HEARD_S = 0.5
    engine = OP.DuplexEngine(ScriptedAtd(END_AT_3 + [Step()] * 8), FakeSession(tokens=1), FakeSynth(),
                             lambda message: None, grace_chunks=4, tick_samples=320,
                             vap_shadow=shadow, vap_grace_threshold=0.3)
    talk(engine, 4, 1000)
    talk(engine, 1)
    wait(lambda: engine.pump() is not None and engine.mode != 'user', 3)
    talk(engine, 4)
    wait(lambda: shadow.written == 1)
    (row,) = rows(shadow)
    assert (row['outcome'], row['waited'], row['fast'], row['fast_p']) == ('committed', 4, 1, 0.0)
    assert row['frames'][-1]['ms'] == 1280      # 記録は元の猶予の終わりまで続く


def test_table_reports_what_shortening_did(tmp_path, capsys):
    cut = {'fast': 1, 'fast_p': 0.1, 'fast_ms': 400}
    out = table(tmp_path, capsys, [record('committed', 0.1, **cut)] * 9
                + [record('resumed', 0.1, waited=3, **cut), record('unknown', 0.1, **cut)]
                + [record('committed', 0.8, fast=None, fast_p=None, fast_ms=None)] * 2
                + [record('committed', 0.1)] * 5)               # 短縮を入れる前の記録
    assert '通常ターンの END 13 件 / 短縮 11 件' in out
    assert '誤END: 1/10（10%）、結果不明 1 件' in out
    assert 'END から確定まで: 中央値 400ms' in out
