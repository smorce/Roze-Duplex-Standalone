"""VAP のシャドー記録のテスト。会話を変えないこと、2 系統の位置合わせ、記録と集計。"""
import base64
import io
import json
import logging
import sys
import threading
import time
import wave

import numpy as np
import pytest

import duplex_engine as OP
import vap_shadow
from tests.test_end_audit import ScriptedAtd, Step, probs, speech
from tests.test_duplex_engine import FakeSession, FakeSynth
from tools import vap_table

# 本物と同じ手順で答える代役。予測の代わりに、受け取った A / B の平均の大きさを返す。
WORKER = r'''
import array, base64, json, sys
def say(o): sys.stdout.write(json.dumps(o) + "\n"); sys.stdout.flush()
say({"type": "ready"})
seen, buf, limit = {}, {}, int(sys.argv[1])
for line in sys.stdin:
    m = json.loads(line)
    if m["type"] == "turn_taking": seen[m["id"]] = 0; buf[m["id"]] = array.array("h")
    elif m["type"] == "chunk":
        x = buf[m["id"]]; x.frombytes(base64.b64decode(m["pcm"]))
        while len(x) >= 2560:
            a = sum(map(abs, x[0:2560:2])) / 1280 / 1000; b = sum(map(abs, x[1:2560:2])) / 1280 / 1000
            del x[:2560]
            say({"type": "prediction", "id": m["id"], "seq": seen[m["id"]], "frame": {
                "vad": [a, b], "p_now": [a, b], "p_future": [a, b], "p_bins": [[a] * 4, [b] * 4]}})
            seen[m["id"]] += 1
            limit -= 1
            if limit == 0: sys.exit(1)
'''


def tone(samples, level):
    return np.full(samples, level, dtype='<i2').tobytes()


def wav64(seconds, level, rate=16000):
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(tone(int(seconds * rate), level))
    return base64.b64encode(buf.getvalue()).decode()


def wait(condition, seconds=10):
    end = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < end, '時間内に終わらない'
        time.sleep(0.005)


@pytest.fixture
def make(tmp_path):
    made = []

    def build(limit=0, command=None, **options):
        shadow = vap_shadow.VapShadow(command or [sys.executable, '-c', WORKER, str(limit)],
                                      tmp_path / 'vap', 'run', **options)
        shadow.start()
        made.append(shadow)
        return shadow
    yield build
    for shadow in made:
        shadow.close()


def rows(shadow):
    return [json.loads(line) for line in shadow.path.read_text(encoding='utf-8').splitlines()]


def engine_with(shadow, steps):
    sent = []
    engine = OP.DuplexEngine(ScriptedAtd(steps), FakeSession(tokens=1), FakeSynth(), sent.append,
                             grace_chunks=4, tick_samples=320, vap_shadow=shadow)
    return engine, sent


def script(resume_after=None, tail=8):
    steps = [Step(OP.TAKEN, probs(taken=0.9)), speech(), speech(),
             Step(OP.END, probs(end=0.8), raw=OP.END)]
    if resume_after:
        steps += [Step()] * (resume_after - 1) + [Step(OP.RESUMED, probs(resumed=0.9))]
    return steps + [Step()] * tail


def talk(engine, count, level=0):
    for _ in range(count * 5):                  # 64ms ずつ届く
        engine.feed_mic(tone(1024, level))


# ---- 記録 ----

def test_end_is_written_with_predictions_through_the_grace(make):
    shadow = make()
    engine, _ = engine_with(shadow, script())
    talk(engine, 4, 1000)                       # END の chunk まで声あり
    talk(engine, 4)                             # 猶予は無音
    wait(lambda: shadow.written == 1)
    (row,) = rows(shadow)
    assert (row['kind'], row['event'], row['outcome'], row['waited']) == ('turn', 'end', 'committed', 4)
    assert [f['ms'] for f in row['frames']] == list(range(-560, 1281, 80))
    for frame in row['frames']:                 # 0ms までの音声だけが声
        assert frame['p_now'][0] == (1.0 if frame['ms'] <= 0 else 0.0)
    assert row['playback_ago_s'] is None
    assert {f['playback_unknown_ago_s'] for f in row['frames']} == {None}
    assert row['context_s'] == 1.28


def test_predictions_are_read_without_poll(make, monkeypatch):
    """select.poll の無い環境（Windows など）でも、予測を読み、worker の終了に気付く。"""
    monkeypatch.delattr(vap_shadow.select, 'poll', raising=False)
    shadow = make(limit=24)                     # 24 個答えたら終了する
    engine, _ = engine_with(shadow, script())
    talk(engine, 4, 1000)
    talk(engine, 2)
    wait(lambda: shadow.last_error == 'worker stopped')
    assert shadow.predictions == 24 and shadow.starts == 1


def test_resumed_speech_is_paired_with_the_same_judgement(make):
    shadow = make()
    engine, _ = engine_with(shadow, script(resume_after=2))
    talk(engine, 10)
    wait(lambda: shadow.written == 1)
    (row,) = rows(shadow)
    assert row['outcome'] == 'resumed' and row['resumed'] == 2
    assert row['frames'][-1]['ms'] == 640       # 再開した chunk まで


def test_reset_closes_as_unknown_and_next_turn_is_still_recorded(make):
    shadow = make()
    engine, _ = engine_with(shadow, script(tail=0)[:4] + script())
    talk(engine, 4)
    engine.reset()
    talk(engine, 8)
    wait(lambda: shadow.written == 2)
    assert [r['outcome'] for r in rows(shadow)] == ['unknown', 'committed']


# ---- 再生音声 ----

def heard(shadow, frames):
    wait(lambda: len(shadow.frames) >= frames)
    return [round(frame['p_now'][1], 2) for _, _, _, frame in shadow.frames]


def test_playback_is_placed_from_the_start_notice_to_its_end(make):
    shadow = make()
    shadow.voice('v1', wav64(0.24, 2000))
    shadow.mic(tone(1280 * 2, 0))
    shadow.playing(True, 'v1')
    shadow.playing(True, 'v1')                  # 同じ通知の繰り返しで頭に戻らない
    shadow.mic(tone(1280 * 6, 0))
    assert heard(shadow, 8) == [0, 0, 2, 2, 2, 0, 0, 0]


def test_playback_stops_at_the_stop_notice_and_the_next_voice_follows(make):
    shadow = make()
    shadow.voice('v1', wav64(5, 2000))
    shadow.voice('v2', wav64(5, 3000))
    shadow.playing(True, 'v1')
    shadow.mic(tone(1280 * 2, 0))
    shadow.playing(False, None)                 # 割り込みなどで止まった
    shadow.mic(tone(1280 * 2, 0))
    shadow.playing(True, 'v2')
    shadow.mic(tone(1280 * 2, 0))
    assert heard(shadow, 6) == [2, 2, 0, 0, 3, 3]


@pytest.mark.parametrize('rate', [24000, 48000, 8000])
def test_track_is_resampled_to_the_same_length_and_pitch(rate):
    t = np.arange(rate) / rate
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes((np.sin(2 * np.pi * 440 * t) * 8000).astype('<i2').tobytes())
    track = vap_shadow.to_track(buf.getvalue())
    assert len(track) == 16000
    want = np.sin(2 * np.pi * 440 * np.arange(16000) / 16000) * 8000
    assert np.abs(track[200:-200] - want[200:-200]).max() < 250


@pytest.mark.parametrize('voice, wav', [(None, None), ('lost', None), ('v1', 'AAAA')])
def test_playback_without_its_audio_is_marked_unknown(make, voice, wav):
    shadow = make()
    engine, _ = engine_with(shadow, script())
    if wav:
        shadow.voice(voice, wav)
    engine.set_playing(True, voice=voice)
    talk(engine, 1)
    engine.set_playing(False)
    talk(engine, 7)
    wait(lambda: shadow.written == 1)
    (row,) = rows(shadow)
    assert vap_table.frame_at(row, 0)['playback_unknown_ago_s'] is None      # 鳴り終わった所から聞かせ直した
    assert shadow.streams == 2 and row['context_s'] == 0.96
    assert [f[1] for f in list(shadow.frames)[:5]] == [0.0] * 4 + [None]


def test_unknown_playback_that_starts_in_the_grace_marks_only_later_predictions(make):
    shadow = make()
    engine, _ = engine_with(shadow, script())
    talk(engine, 4)                             # END の判定まで。何も鳴っていない
    engine.set_playing(True, voice='lost')      # WAV を取得できない再生
    talk(engine, 4)
    wait(lambda: shadow.written == 1)
    (row,) = rows(shadow)
    assert [f['playback_unknown_ago_s'] for f in row['frames']] == [
        None if f['ms'] <= 0 else 0.0 for f in row['frames']]
    assert vap_table.usable(row) is None and vap_table.known_at(row, 0)
    assert [vap_table.known_at(row, ms) for ms in (320, 640, 960)] == [None] * 3
    assert '| turn |' not in vap_table.shortening([row], 2, lambda f: f['p_now'][0])


def test_model_starts_over_when_unknown_playback_ends(make):
    """不明な音声を聞いた流れの予測は使わず、鳴り終わった所から新しい流れで聞かせる。"""
    shadow = make()
    told, tell = [], shadow._tell
    shadow._tell = lambda message: (told.append(message), tell(message))
    shadow.voice('v2', wav64(0.16, 3000))
    shadow.mic(tone(1280, 1000))
    shadow.playing(True, 'lost')
    shadow.mic(tone(1280 + 640, 1000))          # フレームの途中で鳴り終わる
    shadow.playing(True, 'v2')
    shadow.mic(tone(1280 * 3 + 640, 1000))
    assert heard(shadow, 6) == [0, 0, 1.5, 3, 1.5, 0]
    assert [f[0] for f in shadow.frames] == [1280 * n for n in range(1, 7)]     # 抜けも重なりもない
    assert [f[1] for f in shadow.frames] == [None, 0.0, 0.04, None, None, None]
    assert all(f[3]['p_now'][0] == 1.0 for f in shadow.frames)                  # マイクも落とさない
    assert [(m['type'], m['id'], m.get('seq')) for m in told] == [
        ('turn_taking', '1', None), ('chunk', '1', 0), ('chunk', '1', 1), ('chunk', '1', 2),
        ('hang_up', '1', None), ('turn_taking', '2', None),
        ('chunk', '2', 0), ('chunk', '2', 1), ('chunk', '2', 2)]


def test_time_alone_never_brings_predictions_back(make):
    """聞かせ直せなければ、30 秒を過ぎても不明のまま。"""
    shadow = make()
    shadow._unknown_in = lambda pos: True       # 聞かせ直しが起きない
    shadow.playing(True, 'lost')
    shadow.mic(tone(1280 * 2, 0))
    shadow.playing(False, None)
    for _ in range(40):
        shadow.mic(tone(1280 * 10, 0))
        wait(lambda: shadow.queue.empty() and shadow.sent == shadow.got)
    wait(lambda: shadow.predictions == 402)
    assert shadow.streams == 1 and shadow.frames[-1][1] == 32.0
    assert all(f[1] is not None for f in shadow.frames)


@pytest.mark.parametrize('failure', ['hang_up', 'turn_taking', 'refused', 'spawn'])
def test_failed_restart_never_returns_a_tainted_prediction(make, failure):
    shadow = make(restart_delay_s=0.05)
    shadow.playing(True, 'lost')
    shadow.mic(tone(1280 * 2, 0))
    wait(lambda: len(shadow.frames) == 2)
    tell, failed = shadow._tell, []

    def broken(message):
        kind = 'hang_up' if failure == 'spawn' else 'turn_taking' if failure == 'refused' else failure
        if message['type'] != kind or failed:
            return tell(message)
        failed.append(message)
        if failure == 'refused':                # worker が新しい流れを断った
            shadow.arrived.append((shadow.child, time.monotonic(), {
                'type': 'error', 'id': message['id'], 'error': {'message': 'refused'}}))
            return None
        if failure == 'spawn':
            shadow.command = ['/nonexistent/speech']
        shadow.child.kill()
        shadow._gone(shadow.child)
        raise OSError('broken pipe')
    shadow._tell = broken
    shadow.playing(False, None)
    for _ in range(5):
        shadow.mic(tone(1280 * 2, 0))
        wait(lambda: shadow.queue.empty())
        time.sleep(0.15)
    assert failed and shadow.errors >= 1 and shadow.thread.is_alive()
    if failure != 'spawn':
        wait(lambda: len(shadow.frames) > 2)
    frames = list(shadow.frames)
    assert [f[1] for f in frames[:2]] == [0.0, 0.0]
    # 戻った予測は、不明な音声を聞いていない新しい流れのものだけ。
    assert all(f[1] is None and f[0] > 1280 * 3 for f in frames[2:])
    assert shadow.base is None if failure == 'spawn' else shadow.base >= 1280 * 2


def test_restart_does_not_hold_up_the_microphone(make):
    """聞かせ直しが worker への書き込みで止まっていても、マイク処理は最後まで進む。"""
    shadow = make()
    release, reached, tell = threading.Event(), threading.Event(), shadow._tell

    def slow(message):
        if message['type'] == 'hang_up':
            reached.set()
            release.wait(20)
        tell(message)
    shadow._tell = slow
    want = outcome(None, script(3))
    try:
        got = []
        runner = threading.Thread(target=lambda: got.append(outcome(shadow, script(3))), daemon=True)
        shadow.playing(True, 'lost')
        shadow.mic(tone(1280, 0))
        shadow.playing(False, None)
        shadow.mic(tone(1280, 0))
        assert reached.wait(5)
        runner.start()
        runner.join(10)
        assert got == [want] and not release.is_set()
    finally:
        release.set()


def drop(shadow, action):
    """キューがあふれている間に action を行う。"""
    put, shadow._put = shadow._put, lambda *item: setattr(shadow, 'lost', shadow.lost + 1)
    action()
    shadow._put = put


def test_lost_microphone_does_not_make_silence_unknown(make):
    shadow = make()
    engine, _ = engine_with(shadow, script())
    drop(shadow, lambda: engine.feed_mic(tone(1024, 0)))
    talk(engine, 8)
    wait(lambda: shadow.written == 1)
    (row,) = rows(shadow)
    assert shadow.lost == 1 and vap_table.usable(row) is None
    assert all(vap_table.known_at(row, ms) for ms in (0, 320, 640, 960))


def test_playback_that_changed_while_items_were_lost_is_placed_correctly(make):
    shadow = make()
    shadow.voice('v1', wav64(5, 2000))
    shadow.voice('v2', wav64(0.4, 3000))
    shadow.playing(True, 'v1')
    shadow.mic(tone(1280, 0))

    def change():
        shadow.playing(False, None)
        shadow.mic(tone(1280, 0))
        shadow.playing(True, 'v2')
        shadow.mic(tone(1280 * 2, 0))           # v2 の頭 160ms は、落ちた間に鳴った
    drop(shadow, change)
    shadow.mic(tone(1280 * 5, 0))
    assert heard(shadow, 6) == [2, 3, 3, 3, 0, 0]
    assert {f[1] for f in shadow.frames} == {None}


def test_lost_audio_is_unknown_until_that_playback_ends(make):
    shadow = make()
    drop(shadow, lambda: shadow.voice('v1', wav64(1, 2000)))
    shadow.playing(True, 'v1')
    shadow.mic(tone(1280, 0))
    shadow.playing(False, None)
    shadow.mic(tone(1280 * 3, 0))
    wait(lambda: len(shadow.frames) == 4)
    assert [f[1] for f in shadow.frames] == [0.0, None, None, None]


def test_disconnect_during_unknown_playback_does_not_leave_it_open(make, monkeypatch):
    import socket
    shadow = make()
    monkeypatch.setattr(OP.VOICE_LOG, 'shadow', shadow)
    engine, _ = engine_with(shadow, script())
    with socket.socket() as free:
        free.bind(('127.0.0.1', 0))
        port = free.getsockname()[1]
    server = OP.EngineServer(engine, lambda: {'type': 'ready'}, port=port)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def connect():
        end = time.monotonic() + 10
        while True:
            try:
                return socket.create_connection(('127.0.0.1', port), timeout=5)
            except OSError:
                assert time.monotonic() < end
                time.sleep(0.02)
    with connect() as client:
        client.sendall(b'{"type": "playing", "playing": true, "voice": "lost"}\n')
        wait(lambda: shadow.sound[1])
    wait(lambda: not shadow.sound[1])           # 終わりの通知なしに切れた
    shadow.mic(tone(1280 * 2, 0))
    wait(lambda: len(shadow.frames) == 2)
    assert [f[1] for f in shadow.frames] == [None, None]


def test_sent_audio_reaches_the_shadow_under_its_voice_id(make, monkeypatch):
    import queue
    from types import SimpleNamespace
    shadow = make()
    monkeypatch.setattr(OP.VOICE_LOG, 'shadow', shadow)
    out = queue.Queue()
    OP.EngineServer.send(SimpleNamespace(out=out), {'type': 'clause', 'wav': wav64(1, 2000)})
    OP.EngineServer.send(SimpleNamespace(out=out), {'type': 'interrupt',
                                                    'ack': {'text': 'ん？', 'wav': wav64(1, 3000)}})
    OP.EngineServer.send(SimpleNamespace(out=out), {'type': 'turn'})
    for voice in (out.get()['voice'], out.get()['voice']):
        shadow.playing(True, voice)
        shadow.mic(tone(1280, 0))
    assert heard(shadow, 2) == [2, 3]


# ---- 会話を止めない・変えない ----

class Stuck(vap_shadow.VapShadow):
    def _loop(self):                            # 何も受け取らない
        pass


def outcome(shadow, steps):
    engine, sent = engine_with(shadow, steps)
    engine.set_playing(True, voice='x')
    engine.set_playing(False)
    talk(engine, 12)
    return sent, engine.session.events, engine.mode, engine.end_audit.records


@pytest.mark.parametrize('resume_after', [None, 1, 3])
def test_conversation_is_identical_whatever_happens_to_the_shadow(make, tmp_path, resume_after):
    want = outcome(None, script(resume_after))
    stuck = Stuck(['x'], tmp_path, 'stuck')
    stuck.queue.maxsize = 2                     # すぐにあふれる
    for shadow in (make(), make(limit=3), make(command=['/nonexistent/speech']), stuck):
        assert outcome(shadow, script(resume_after)) == want
    assert stuck.lost > 0


@pytest.mark.parametrize('failure', ['exit', 'spawn'])
def test_worker_retries_with_capped_backoff(make, monkeypatch, failure):
    attempts = []
    popen = vap_shadow.subprocess.Popen

    def failing(*args, **kwargs):
        attempts.append(time.monotonic())
        if len(attempts) <= 4 and failure == 'spawn':
            raise OSError('failed to start')
        return popen(*args, **kwargs)

    monkeypatch.setattr(vap_shadow.subprocess, 'Popen', failing)
    monkeypatch.setattr(vap_shadow.VapShadow, 'MAX_RESTART_DELAY_S', 0.15)
    # 最初の4回だけの終了を待ち、それ以降はマイク入力なしでも起動する。
    shadow = make(limit=1 if failure == 'exit' else 0, restart_delay_s=0.05)
    shadow.mic(tone(1280, 0))
    if failure == 'exit':
        for count in range(2, 5):
            wait(lambda: shadow.restarts == count - 1)
            shadow.mic(tone(1280, 0))
    wait(lambda: len(attempts) >= 5)
    assert all(b - a >= delay for a, b, delay in zip(attempts, attempts[1:], [0.05, 0.10, 0.15, 0.15]))
    assert shadow.retry_delay == 0.15
    wait(lambda: shadow.restarts == (4 if failure == 'exit' else 1))
    shadow.HEARD_S = 0.0
    shadow.mic(tone(1280, 0))
    wait(lambda: shadow.predictions >= (5 if failure == 'exit' else 1))
    if failure == 'spawn':
        assert shadow.still_talking(0) == 0.0 and shadow.retry_delay == 0.05


@pytest.mark.parametrize('failure', ['exit', 'spawn'])
def test_restart_can_be_disabled(make, failure):
    command = ['/nonexistent/speech'] if failure == 'spawn' else None
    shadow = make(limit=1, command=command, restart_enabled=False, restart_delay_s=0.01)
    shadow.mic(tone(1280, 0))
    wait(lambda: shadow.last_error)
    shadow.mic(tone(1280, 0))
    wait(lambda: shadow.mic_end == 2560)
    assert shadow.starts == 1 and shadow.restarts == 0 and shadow.child is None
    assert shadow.retry_at is None and shadow.still_talking(0) is None


@pytest.mark.parametrize('failure', ['fatal', 'read', 'write'])
def test_worker_is_replaced_after_io_failure(make, monkeypatch, failure):
    command = None
    if failure == 'fatal':
        # 終了しない worker の fatal でも回復する。本文は stats に残さない。
        fatal_worker = WORKER.replace('sys.exit(1)', 'say({"type": "fatal", "error": {"message": "secret"}})')
        command = [sys.executable, '-c', fatal_worker, '2']
    shadow = make(command=command, restart_delay_s=0.05)
    shadow.HEARD_S = 0.0
    shadow.mic(tone(1280, 0))
    wait(lambda: shadow.still_talking(0) == 0.0)
    old = shadow.child
    shadow.command = [sys.executable, '-c', WORKER, '0']
    if failure == 'read':
        receive = shadow._receive

        def failed_read(child, rest):
            if child is old:
                raise OSError('read failed')
            return receive(child, rest)

        monkeypatch.setattr(shadow, '_receive', failed_read)
    elif failure == 'write':
        def failed_flush():
            raise BrokenPipeError('write failed')

        monkeypatch.setattr(old.stdin, 'flush', failed_flush)
    shadow.mic(tone(1280, 0))
    wait(lambda: shadow.restarts == 1)         # 追加のマイク入力を待たない
    assert shadow.child is not old and old.poll() is not None
    assert shadow.still_talking(0) is None and 'secret' not in shadow.last_error
    shadow.mic(tone(1280, 100))
    wait(lambda: shadow.still_talking(0) == 0.1)


def test_dropped_microphone_restarts_the_stream(make):
    shadow = make()
    shadow.mic(tone(1280 * 2, 0))
    wait(lambda: len(shadow.frames) == 2)
    drop(shadow, lambda: shadow.mic(tone(5000, 0)))
    shadow.mic(tone(1280 * 2, 0))
    wait(lambda: len(shadow.frames) == 4)
    assert shadow.streams == 2
    assert [frame[0] for frame in shadow.frames] == [1280, 2560, 8840, 10120]


def test_microphone_pause_starts_a_new_stream(make):
    shadow = make()
    shadow.GAP_S = 0.05
    shadow.mic(tone(1280, 0))
    wait(lambda: len(shadow.frames) == 1)
    time.sleep(0.3)
    shadow.mic(tone(1280, 0))
    wait(lambda: len(shadow.frames) == 2)
    assert shadow.streams == 2


def test_unwritable_directory_only_counts_an_error(make, tmp_path):
    (tmp_path / 'vap').write_text('ここはファイル')
    shadow = make()
    engine, _ = engine_with(shadow, script())
    talk(engine, 8)
    wait(lambda: shadow.errors >= 1)
    assert engine.end_audit.errors == 0 and shadow.thread.is_alive()


@pytest.mark.parametrize('failure', ['write', 'worker', 'spawn'])
def test_shadow_failure_never_waits_on_the_shared_log_handler(make, tmp_path, failure):
    """ログの出力先が詰まっていても、記録側の失敗がハンドラーのロックを握ってマイク処理を止めない。"""
    release = threading.Event()

    class Blocked(logging.Handler):             # 記録側のスレッドが出したログだけ、書き込みが終わらない
        def emit(self, record):
            if record.threadName in ('vap-shadow', 'vap-read'):
                release.wait(20)

    handler = Blocked()
    level = OP.log.level
    OP.log.addHandler(handler)
    OP.log.setLevel(logging.INFO)
    try:
        if failure == 'write':
            (tmp_path / 'vap').write_text('ここはファイル')
        shadow = make(limit=3 if failure == 'worker' else 0,
                      command=['/nonexistent/speech'] if failure == 'spawn' else None)
        engine, _ = engine_with(shadow, script() + script())
        talk(engine, 8)
        wait(lambda: shadow.last_error)
        time.sleep(0.1)                         # 失敗を出力しに行く時間
        more = threading.Thread(target=talk, args=(engine, 8), daemon=True)
        more.start()
        more.join(2)
        assert not more.is_alive(), '記録の失敗がマイク処理を止めた'
        assert shadow.stats()['last_error']
    finally:
        release.set()
        OP.log.removeHandler(handler)
        OP.log.setLevel(level)


def test_disabled_or_missing_files_leave_the_engine_as_before(tmp_path):
    def resolve(value):
        return value
    assert vap_shadow.open_shadow({}, resolve, tmp_path, 't') is None
    config = {'vap_shadow_enabled': True, 'vap_binary': sys.executable,
              'vap_model': str(tmp_path / 'missing.gguf')}
    assert vap_shadow.open_shadow(config, resolve, tmp_path, 't') is None
    engine, _ = engine_with(None, script())
    assert 'vap_shadow' not in engine.stats()
    assert list(tmp_path.iterdir()) == []


# ---- 集計 ----

def record(outcome, value, waited=4, unknown=lambda ms: None, **extra):
    frames = [{'ms': ms, 'lag_ms': 20, 'vad': [value, 0], 'p_now': [value, 1 - value],
               'p_future': [value, 0], 'p_bins': [[value] * 4, [0] * 4],
               'playback_unknown_ago_s': unknown(ms)}
              for ms in range(-560, waited * 320 + 1, 80)]
    return {'format': vap_shadow.FORMAT, 'kind': 'turn', 'event': 'end',
            'outcome': outcome, 'waited': waited, 'next': None,
            'resumed': waited if outcome == 'resumed' else None, 'context_s': 30.0,
            'frames': frames, **extra}


def table(tmp_path, capsys, records, extra=''):
    path = tmp_path / 'log.jsonl'
    path.write_text(''.join(json.dumps(r) + '\n' for r in records) + extra, encoding='utf-8')
    assert vap_table.main([str(path)]) == 0
    return capsys.readouterr().out


def test_table_compares_predictions_with_what_happened(tmp_path, capsys):
    out = table(tmp_path, capsys, [record('resumed', 0.8, waited=3)] * 5
                + [record('committed', 0.05)] * 6)
    assert '| turn | end | p_now | 0.80 (5) | 0.05 (6) | 1.00 |' in out
    section = out.split('### 猶予 2 chunk で確定していた場合（p_now）')[1].split('###')[0]
    assert '| turn | 0.5未満 | 6 | 0 | 0% (0/6) | 5 |' in section
    assert '| turn | 予測を使わない | 11 | 5 | 45% (5/11) | 0 |' in section


def test_table_reports_shortage_and_exclusions_instead_of_guessing(tmp_path, capsys):
    out = table(tmp_path, capsys, [
        record('resumed', 0.8, waited=3), record('committed', 0.1), record('unknown', 0.1),
        record('expired', 0.1), record('committed', 0.1, unknown=lambda ms: 1.0),
        record('committed', 0.1, frames=[])], extra='{"broken\n')
    assert '記録 6 件 / 集計 2 件' in out
    assert '話し続けたか不明 2' in out and '再生音声が不明 1' in out and '判定時の予測なし 1' in out
    assert '読めない行 1' in out
    assert '| turn | end | p_now | 不足 (1) | 不足 (1) | 不足 |' in out


def test_table_leaves_out_each_prediction_made_with_unknown_playback(tmp_path, capsys):
    out = table(tmp_path, capsys, [record('committed', 0.1)] * 5 + [
        record('committed', 0.1, unknown=lambda ms: 0.0 if ms > 0 else None),      # 猶予中に始まった
        record('committed', 0.1, unknown=lambda ms: 29.9 if ms <= 0 else None)])   # 猶予中に復旧した
    assert '記録 7 件 / 集計 7 件' in out
    now, later = out.split('### 判定から ')[1:3]
    for part in (now, later):
        assert '再生音声が不明で外した予測 1 件' in part and '| 0.10 (6) |' in part
    section = out.split('### 猶予 2 chunk で確定していた場合（p_now）')[1].split('###')[0]
    assert '| turn | 予測を使わない | 6 | 0 | 0% (0/6) | 0 |' in section


def test_table_does_not_take_back_predictions_after_thirty_seconds(tmp_path, capsys):
    out = table(tmp_path, capsys, [record('committed', 0.1, unknown=lambda ms, ago=ago: ago)
                                   for ago in (29.9, 30.08, 32.0, 600.0)])
    assert '記録 4 件 / 集計 0 件' in out and '再生音声が不明 4' in out


def unversioned(row):
    return {name: value for name, value in row.items() if name != 'format'}


def test_recorded_rows_carry_the_format_the_table_reads(make):
    shadow = make()
    engine, _ = engine_with(shadow, script())
    talk(engine, 8)
    wait(lambda: shadow.written == 1)
    (row,) = rows(shadow)
    assert row['format'] == vap_shadow.FORMAT and vap_table.usable(row) is None
    assert vap_table.usable(unversioned(row)) == '旧形式・形式不明'


@pytest.mark.parametrize('old', [
    unversioned, *(lambda row, value=value: {**row, 'format': value}
                   for value in (None, 1, vap_shadow.FORMAT + 1, str(vap_shadow.FORMAT)))])
def test_table_leaves_out_rows_of_another_format(tmp_path, capsys, old):
    """前回版は、不明な再生から 30 秒を過ぎた予測を null（分かっている）と書いた。"""
    out = table(tmp_path, capsys, [old(record('resumed', 0.8, waited=3))] * 6)
    assert '記録 6 件 / 集計 0 件 / 対象外: 旧形式・形式不明 6' in out
    assert '| turn |' not in out and '予測が出るまで' not in out


def test_old_rows_do_not_change_the_results_of_the_current_format(tmp_path, capsys):
    current = [record('resumed', 0.8, waited=3)] * 5 + [record('committed', 0.05)] * 6
    old = [unversioned(record('committed', 0.9))] * 7
    alone, mixed = table(tmp_path, capsys, current), table(tmp_path, capsys, old + current)
    assert '記録 18 件 / 集計 11 件 / 対象外: 旧形式・形式不明 7' in mixed
    assert mixed.split('\n')[1:] == alone.split('\n')[1:]


def test_empty_log_is_reported(tmp_path, capsys):
    assert '記録 0 件 / 集計 0 件' in table(tmp_path, capsys, [])
