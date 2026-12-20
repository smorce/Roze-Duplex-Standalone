"""ストリーミング ASR（speech.cpp 0.20.0 の Haas-ja-v1.5）の途中経過と確定のテスト。

実プロセスは使わず、`speech asr ... --format json` が書く 1 行 1 JSON を
パイプへ流す偽の子で、ターンへの割り当て・途中経過・確定・期限切れ・異常終了を確かめる。
最後に、エンジンがマイク音声を流し、同じ吹き出しを partial → done で更新することを見る。
"""
import io
import json
import os
import threading
import time

import duplex_engine

OP = duplex_engine


class FakeChild:
    """`speech asr` の代わり。stdout へイベントを書き、stdin へ流れた PCM を数える。"""

    def __init__(self):
        self.stdin = io.BytesIO()
        self._r, self._w = os.pipe()
        self.stdout = os.fdopen(self._r, 'rb', buffering=0)
        self.stderr = io.BytesIO()
        self.returncode = None

    def emit(self, **event):
        data = (json.dumps(event, ensure_ascii=False) + '\n').encode('utf-8')
        os.write(self._w, data)

    def eof(self):
        try:
            os.close(self._w)
        except OSError:
            pass

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        return self.returncode

    def kill(self):
        self.returncode = -9

    def fed_bytes(self):
        return len(self.stdin.getvalue())


def build(settle_s=1.6, silence_s=0.05):
    child = FakeChild()
    partials = []
    asr = OP.StreamingTranscriber('speech', 'haas-ja-v1.5', child=child,
                                  settle_s=settle_s, silence_s=silence_s)
    asr.on_partial = lambda cell, text: partials.append((cell, text))
    return asr, child, partials


def wait_until(predicate, timeout=2.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


def started(item, at_ms):
    return {'type': 'input_audio_buffer.speech_started', 'item_id': item,
            'audio_start_ms': at_ms}


def delta(item, text):
    return {'type': 'conversation.item.input_audio_transcription.delta',
            'item_id': item, 'delta': text}


def completed(item, text):
    return {'type': 'conversation.item.input_audio_transcription.completed',
            'item_id': item, 'transcript': text}


def test_partial_then_final_replaces_the_same_row():
    asr, child, partials = build()
    cell = {'id': 'turn-1', 'turn': 1, 'reply': 1, 'kind': 'turn', 'done': False}
    asr.begin_turn(cell)
    asr.feed(b'\x01\x00' * 1600)
    child.emit(**started('it1', 0))
    child.emit(**delta('it1', 'りんごを'))
    assert wait_until(lambda: partials), '途中経過が出ない'
    child.emit(**delta('it1', '3個'))
    assert wait_until(lambda: partials[-1][1] == 'りんごを3個')
    assert partials[-1][0] is cell

    delivered = []
    asr.end_turn()
    asr.submit(b'', delivered.append)
    child.emit(**completed('it1', 'りんごを3個お願いします。'))
    assert wait_until(lambda: delivered), '確定が返らない'
    assert delivered == ['りんごを3個お願いします。']
    asr.close()


def test_two_regions_in_one_turn_join():
    """発話の途中の短い沈黙で VAD が区切っても、1 ターンの文としてつなぐ。"""
    asr, child, partials = build()
    asr.begin_turn({'id': 'turn-1', 'done': False})
    asr.feed(b'\x01\x00' * 1600)
    child.emit(**started('it1', 0))
    child.emit(**delta('it1', '五個'))
    child.emit(**completed('it1', '五個。'))
    child.emit(**started('it2', 900))
    child.emit(**delta('it2', 'だよ'))
    assert wait_until(lambda: partials and partials[-1][1] == '五個。だよ')
    delivered = []
    asr.end_turn()
    asr.submit(b'', delivered.append)
    child.emit(**completed('it2', 'だよ。'))
    assert wait_until(lambda: delivered)
    assert delivered == ['五個。だよ。']
    # 最後の region が閉じたときは確定（done）が本文を置き換えるので、partial は増えない。
    assert partials[-1][1] == '五個。だよ'
    asr.close()


def test_region_of_the_previous_turn_settles_the_previous_turn():
    """前のターンの region が、次のターンが始まった後に確定しても取り違えない。"""
    asr, child, partials = build()
    first = {'id': 'turn-1', 'done': False}
    asr.begin_turn(first)
    asr.feed(b'\x01\x00' * 16000)          # 1 秒
    child.emit(**started('it1', 0))
    asr.end_turn()
    first_out = []
    asr.submit(b'', first_out.append)

    second = {'id': 'turn-2', 'done': False}
    asr.begin_turn(second)
    asr.feed(b'\x01\x00' * 16000)
    second_out = []
    asr.submit(b'', second_out.append)

    # 前のターンの region が、いま確定した（start は second の開始より前）。
    child.emit(**completed('it1', '一個目。'))
    assert wait_until(lambda: first_out)
    assert first_out == ['一個目。']
    assert second_out == []

    child.emit(**started('it2', 2000))
    child.emit(**delta('it2', '二個目'))
    assert wait_until(lambda: partials and partials[-1][0] is second)
    asr.end_turn()
    child.emit(**completed('it2', '二個目。'))
    assert wait_until(lambda: second_out)
    assert second_out == ['二個目。']
    asr.close()


def test_settle_timeout_returns_the_partial_text():
    """completed が来なくても、期限で途中経過を確定として返す（会話を止めない）。"""
    asr, child, partials = build(settle_s=0.2)
    asr.begin_turn({'id': 'turn-1', 'done': False})
    asr.feed(b'\x01\x00' * 1600)
    child.emit(**started('it1', 0))
    child.emit(**delta('it1', '途中まで'))
    assert wait_until(lambda: partials)
    delivered = []
    asr.end_turn()
    asr.submit(b'', delivered.append)
    assert wait_until(lambda: delivered, timeout=2.0)
    assert delivered == ['途中まで']
    asr.close()


def test_dead_worker_delivers_what_it_heard_and_stops():
    asr, child, partials = build(settle_s=5.0)
    asr.begin_turn({'id': 'turn-1', 'done': False})
    asr.feed(b'\x01\x00' * 1600)
    child.emit(**started('it1', 0))
    child.emit(**delta('it1', '聞こえた分'))
    wait_until(lambda: partials)
    delivered = []
    asr.submit(b'', delivered.append)
    child.eof()                            # speech が落ちた
    assert wait_until(lambda: delivered)
    assert delivered == ['聞こえた分']
    assert asr.alive is False
    # 落ちた後は何も流さず、確定は空で返る（会話は続く）。
    asr.begin_turn({'id': 'turn-2', 'done': False})
    asr.feed(b'\x01\x00' * 1600)
    empty = []
    assert asr.submit(b'', empty.append) is True
    assert empty == ['']
    asr.close()


def test_end_turn_adds_silence_and_ignores_later_audio():
    asr, child, _ = build(silence_s=0.1)
    asr.begin_turn({'id': 'turn-1', 'done': False})
    asr.feed(b'\x01\x00' * 1600)
    assert wait_until(lambda: child.fed_bytes() == 1600 * 2)
    asr.end_turn()
    asr.feed(b'\x02\x00' * 1600)          # 発話の外の音は流さない
    assert wait_until(lambda: child.fed_bytes() == 1600 * 2 + 1600 * 2)
    time.sleep(0.2)
    assert child.fed_bytes() == 1600 * 2 + 1600 * 2
    # 0.1 秒（1600 サンプル）ぶんの無音が足されている。
    asr.close()


def test_deltas_after_completed_do_not_double_the_text():
    asr, child, partials = build()
    asr.begin_turn({'id': 'turn-1', 'done': False})
    child.emit(**started('it1', 0))
    child.emit(**delta('it1', 'はい'))
    child.emit(**completed('it1', 'はい。'))
    child.emit(**delta('it1', 'はい'))      # completed の後に遅れて届いた分
    assert wait_until(lambda: partials and partials[-1][1] == 'はい。')
    delivered = []
    asr.end_turn()
    asr.submit(b'', delivered.append)
    assert wait_until(lambda: delivered)
    assert delivered == ['はい。']
    assert partials[-1][1] == 'はい。'
    asr.close()


class FakeStream:
    """DuplexEngine から見たストリーミング ASR（呼ばれ方を記録する）。"""

    def __init__(self):
        self.begun = []
        self.feeds = []
        self.ended = 0
        self.dropped = 0
        self.pending = []

    def begin_turn(self, cell=None):
        self.begun.append(cell)

    def feed(self, pcm):
        self.feeds.append(pcm)

    def end_turn(self):
        self.ended += 1

    def submit(self, pcm, callback):
        self.pending.append(callback)
        return True

    def drop_turns(self):
        self.dropped += 1

    def stats(self):
        return {'asr_stream': True}


def test_engine_feeds_only_the_user_turn_and_updates_the_same_row():
    from test_duplex_engine import FakeAtd, FakeSession, FakeSynth

    sent = []
    asr = FakeStream()
    atd = FakeAtd([OP.TAKEN, OP.END])
    session = FakeSession(tokens=1)
    engine = OP.DuplexEngine(atd, session, FakeSynth(), sent.append,
                             grace_chunks=1, tick_samples=320, asr_stream=asr)
    engine.feed_mic(b'\x01\x00' * (OP.ATD_CHUNK * 4))
    # 発話の検出で行を確保し、頭出し（tail）を流す。
    assert len(asr.begun) == 1 and asr.begun[0] is engine.user_chat
    assert asr.feeds, '発話中の音声が流れていない'
    assert all(f == b'\x01\x00' * OP.ATD_CHUNK for f in asr.feeds), '流したのは発話中の chunk だけ'

    # 途中経過は、確保した同じ行（同じ id）を partial で更新する。
    engine.on_asr_partial(engine.user_chat, 'りんごを')
    partial = [m for m in sent if m.get('type') == 'chat' and m.get('state') == 'partial']
    assert len(partial) == 1
    assert partial[0]['id'] == engine.user_chat['id']
    assert partial[0]['text'] == 'りんごを'

    # 確定は同じ行を done で置き換える。
    engine._update_chat(engine.user_chat, 'りんごを3個お願いします。')
    last = [m for m in sent if m.get('type') == 'chat'][-1]
    assert last['id'] == partial[0]['id']
    assert last['state'] == 'done'
    assert last['text'] == 'りんごを3個お願いします。'
    assert asr.ended == 1


def test_engine_does_not_feed_the_asr_while_the_model_speaks():
    from test_duplex_engine import FakeAtd, FakeSession, FakeSynth

    sent = []
    asr = FakeStream()
    atd = FakeAtd([OP.TAKEN, None, None])
    session = FakeSession(tokens=1)
    engine = OP.DuplexEngine(atd, session, FakeSynth(), sent.append,
                             grace_chunks=1, tick_samples=320, asr_stream=asr)
    engine.feed_mic(b'\x01\x00' * (OP.ATD_CHUNK * 3))
    fed_before = list(asr.feeds)
    engine._finalize_user()               # 返答の生成へ
    engine.feed_mic(b'\x01\x00' * (OP.ATD_CHUNK * 3))
    assert asr.feeds == fed_before, '返答中に ASR へ流している'
    assert asr.ended == 1


def test_correction_preroll_is_not_duplicated_and_old_turn_is_not_reused():
    from test_duplex_engine import FakeAtd, FakeSession, FakeSynth

    sent = []
    asr = FakeStream()
    atd = FakeAtd([OP.TAKEN, OP.END])
    session = FakeSession(tokens=50)
    engine = OP.DuplexEngine(atd, session, FakeSynth(), sent.append,
                             grace_chunks=1, tick_samples=320, asr_stream=asr)
    engine.feed_mic(b'\x01\x00' * (OP.ATD_CHUNK * 2))
    engine._finalize_user()
    engine.set_playing(True)

    # 返答中の 2 chunk は訂正用の interjection_buf と通常ターン用 tail に入る。
    atd.events = [None, None]
    engine.feed_mic(b'\x02\x00' * (OP.ATD_CHUNK * 2))
    assert engine.asr_tail
    preroll = engine.interjection_buf
    before = len(asr.feeds)
    atd.events = [OP.TAKEN]
    engine.feed_mic(b'\x03\x00' * OP.ATD_CHUNK)

    # correction_buf と検出 chunk を 1 回ずつだけ流し、通常ターン用 tail は空にする。
    assert engine.asr_tail == b''
    assert asr.feeds[before:] == [preroll, b'\x03\x00' * OP.ATD_CHUNK]
    assert preroll.endswith(b'\x02\x00' * (OP.ATD_CHUNK * 2))
    assert b'\x01\x00' * OP.ATD_CHUNK not in preroll

    # 訂正の行も通常発話と同じく、partial → done を同じ id で更新する。
    cell = engine.correction_chat
    engine.on_asr_partial(cell, 'ごめん、五個')
    partial = [m for m in sent if m.get('state') == 'partial'][-1]
    assert partial['kind'] == 'correction' and partial['id'] == cell['id']
    engine._update_chat(cell, 'ごめん、五個に変更で。')
    final = [m for m in sent if m.get('state') == 'done'][-1]
    assert final['kind'] == 'correction' and final['id'] == partial['id']
    assert final['text'] == 'ごめん、五個に変更で。'
