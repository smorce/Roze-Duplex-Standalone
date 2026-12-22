"""duplex_runtime（本体サーバー側のクライアント）のテスト。

本物の engine は使わず、同じプロトコルの偽サーバーを asyncio で立てて確かめる。
"""
import asyncio
import base64
import io
import json
import wave

import pytest

import duplex_runtime


def wav_bytes(seconds=0.1, rate=48000):
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b'\x01\x00' * int(rate * seconds))
    return buf.getvalue()


class FakeEngine:
    """1 接続だけ受ける偽 engine。受け取った行を messages に溜める。"""

    def __init__(self):
        self.messages = []
        self.writer = None
        self.writers = set()
        self.connected = asyncio.Event()
        self.server = None
        self.port = None

    async def start(self):
        self.server = await asyncio.start_server(self._handle, '127.0.0.1', 0)
        self.port = self.server.sockets[0].getsockname()[1]

    async def _handle(self, reader, writer):
        self.writer = writer
        self.writers.add(writer)
        writer.write((json.dumps({'type': 'ready', 'vram_gb': 16.5}) + '\n').encode())
        await writer.drain()
        self.connected.set()
        try:
            while True:
                line = await reader.readline()
                if not line:
                    return
                self.messages.append(json.loads(line.decode()))
        finally:
            self.writers.discard(writer)
            writer.close()

    def send(self, message):
        self.writer.write((json.dumps(message, ensure_ascii=False) + '\n').encode())
        return self.writer.drain()

    async def close(self):
        for writer in list(self.writers):
            writer.close()
        if self.server is not None:
            self.server.close()
            await self.server.wait_closed()


def run(coro):
    return asyncio.run(coro)


async def wait_for(predicate, timeout=2.0):
    end = asyncio.get_event_loop().time() + timeout
    while asyncio.get_event_loop().time() < end:
        if predicate():
            return True
        await asyncio.sleep(0.01)
    return False


def make_runtime(port, *, session=None):
    clauses, interrupts = [], []
    config = {'engine_host': '127.0.0.1', 'engine_port': port}
    runtime = duplex_runtime.DuplexRuntime(
        config, clauses.append, lambda message: interrupts.append(message),
        session_provider=(lambda: session) if session else None)
    return runtime, clauses, interrupts


def make_chat_runtime(port):
    chats = []
    config = {'engine_host': '127.0.0.1', 'engine_port': port}
    runtime = duplex_runtime.DuplexRuntime(
        config, lambda clause: None, lambda message: None, on_chat=chats.append)
    return runtime, chats


def test_connect_sends_session_and_status():
    async def main():
        engine = FakeEngine()
        await engine.start()
        runtime, _, _ = make_runtime(engine.port, session={'system_prompt': 'あなたはロゼ', 'gestures': ['deny']})
        runtime.start()
        assert await wait_for(lambda: engine.connected.is_set())
        assert await wait_for(lambda: any(m['type'] == 'session' for m in engine.messages))
        session = next(m for m in engine.messages if m['type'] == 'session')
        assert session['system_prompt'] == 'あなたはロゼ' and session['gestures'] == ['deny']
        status = runtime.status()
        assert status['connected'] is True and status['ready']['vram_gb'] == 16.5
        await runtime.stop()
        await engine.close()
    run(main())


def test_clause_is_decoded_and_forwarded():
    async def main():
        engine = FakeEngine()
        await engine.start()
        runtime, clauses, _ = make_runtime(engine.port)
        runtime.start()
        assert await wait_for(lambda: engine.connected.is_set())
        wav = wav_bytes()
        await engine.send({'type': 'clause', 'seq': 1, 'text': '[deny]違うわよ。',
                           'spoken': '違うわよ。', 'wav': base64.b64encode(wav).decode()})
        assert await wait_for(lambda: clauses)
        assert clauses[0]['text'] == '[deny]違うわよ。'
        assert clauses[0]['wav_bytes'] == wav
        assert runtime.status()['clauses'] == 1
        await runtime.stop()
        await engine.close()
    run(main())


def test_large_clause_line_is_read():
    """文節の WAV は base64 で 100KB を超える。readline の既定の上限で落ちないこと。"""
    async def main():
        engine = FakeEngine()
        await engine.start()
        runtime, clauses, _ = make_runtime(engine.port)
        runtime.start()
        assert await wait_for(lambda: engine.connected.is_set())
        wav = wav_bytes(seconds=3.0)          # 48kHz mono 16bit ≈ 288KB → base64 ≈ 384KB
        assert len(wav) > 200_000          # asyncio の既定 (64KB) を確実に超える
        await engine.send({'type': 'clause', 'seq': 2, 'text': '長い文節。', 'wav': base64.b64encode(wav).decode()})
        assert await wait_for(lambda: clauses)
        assert clauses[0]['wav_bytes'] == wav
        await runtime.stop()
        await engine.close()
    run(main())


def test_interrupt_is_forwarded():
    async def main():
        engine = FakeEngine()
        await engine.start()
        runtime, _, interrupts = make_runtime(engine.port)
        runtime.start()
        assert await wait_for(lambda: engine.connected.is_set())
        await engine.send({'type': 'interrupt', 'reason': 'barge_in'})
        assert await wait_for(lambda: interrupts)
        assert interrupts[0]['type'] == 'interrupt'
        assert runtime.status()['interrupts'] == 1
        await runtime.stop()
        await engine.close()
    run(main())


def test_interrupt_ack_wav_is_decoded():
    async def main():
        engine = FakeEngine()
        await engine.start()
        runtime, _, interrupts = make_runtime(engine.port)
        runtime.start()
        assert await wait_for(lambda: engine.connected.is_set())
        wav = wav_bytes()
        await engine.send({'type': 'interrupt', 'reason': 'barge_in',
                           'ack': {'text': 'ん？どうしたの。',
                                   'wav': base64.b64encode(wav).decode()}})
        assert await wait_for(lambda: interrupts)
        ack = interrupts[0]['ack']
        assert ack['text'] == 'ん？どうしたの。'
        assert ack['wav_bytes'] == wav
        await runtime.stop()
        await engine.close()
    run(main())


def test_mic_and_playing_are_sent():
    async def main():
        engine = FakeEngine()
        await engine.start()
        runtime, _, _ = make_runtime(engine.port)
        runtime.start()
        assert await wait_for(lambda: engine.connected.is_set())
        pcm = b'\x01\x00' * 16000
        assert runtime.send_mic(pcm)
        runtime.set_playing(True)
        runtime.set_playing(True)      # 同じ値は送らない
        assert await wait_for(lambda: len(engine.messages) >= 2)
        mic = next(m for m in engine.messages if m['type'] == 'mic')
        assert base64.b64decode(mic['pcm']) == pcm
        play = [m for m in engine.messages if m['type'] == 'playing']
        assert len(play) == 1 and play[0]['playing'] is True
        assert runtime.status()['mic_bytes'] == len(pcm)
        await runtime.stop()
        await engine.close()
    run(main())


def test_mic_is_dropped_when_not_connected():
    runtime, _, _ = make_runtime(1)
    assert runtime.send_mic(b'\x00\x00' * 100) is False
    assert runtime.status()['connected'] is False


def test_text_waits_for_session_and_is_sent_without_audio():
    async def main():
        engine = FakeEngine()
        await engine.start()
        runtime, _, _ = make_runtime(engine.port, session={'system_prompt': 'test'})
        runtime.start()
        assert await wait_for(lambda: any(m['type'] == 'session' for m in engine.messages))
        assert runtime.send_text('準備前です') is False
        await engine.send({'type': 'session_ok'})
        assert await wait_for(lambda: runtime.session_sent)
        assert runtime.send_text('  テキストでこんにちは。  ') is True
        assert await wait_for(lambda: any(m['type'] == 'text' for m in engine.messages))
        message = next(m for m in engine.messages if m['type'] == 'text')
        assert message == {'type': 'text', 'text': 'テキストでこんにちは。'}
        assert runtime.send_text(' ') is False
        assert runtime.send_text('x' * 4001) is False
        await runtime.stop()
        await engine.close()
    run(main())


def test_mic_waits_for_session_acknowledgement(caplog):
    """ready だけでは session 未確定。PCM を流さず、ack 後に再開する。"""
    async def main():
        engine = FakeEngine()
        await engine.start()
        runtime, _, _ = make_runtime(engine.port, session={'system_prompt': 'test'})
        runtime.start()
        assert await wait_for(lambda: any(m['type'] == 'session' for m in engine.messages))
        pcm = b'\x01\x00' * 1600
        assert runtime.send_mic(pcm) is False
        await asyncio.sleep(0.05)
        assert not any(m['type'] == 'mic' for m in engine.messages)
        assert runtime.status()['session_pending'] is True
        assert runtime.status()['mic_before_session'] == 1
        assert 'mic blocked until session_ok' in caplog.text

        await engine.send({'type': 'session_ok'})
        assert await wait_for(lambda: runtime.session_sent)
        assert runtime.send_mic(pcm) is True
        assert await wait_for(lambda: any(m['type'] == 'mic' for m in engine.messages))
        assert runtime.status()['session_pending'] is False
        await runtime.stop()
        await engine.close()
    run(main())


def test_session_ack_timeout_closes_the_connection(monkeypatch, caplog):
    """session_ok が来ない接続を放置せず、状態とログに残して再接続する。"""
    monkeypatch.setattr(duplex_runtime, 'SESSION_TIMEOUT_SECONDS', 0.05)

    async def main():
        engine = FakeEngine()
        await engine.start()
        runtime, _, _ = make_runtime(engine.port, session={'system_prompt': 'test'})
        runtime.start()
        assert await wait_for(lambda: runtime.status()['session_timeouts'] == 1)
        assert runtime.status()['connected'] is False
        assert 'session' in runtime.status()['error']
        assert 'session was not acknowledged' in caplog.text
        await runtime.stop()
        await engine.close()
    run(main())


def test_receive_exception_reconnects_instead_of_leaving_a_live_writer(monkeypatch):
    """session 作成などの受信側例外で、connected だけが残る状態にしない。"""
    monkeypatch.setattr(duplex_runtime, 'RETRY_SECONDS', 0.01)

    async def main():
        engine = FakeEngine()
        await engine.start()
        calls = 0

        def session():
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError('test session failure')
            return {'system_prompt': 'test'}

        config = {'engine_host': '127.0.0.1', 'engine_port': engine.port}
        runtime = duplex_runtime.DuplexRuntime(config, lambda clause: None,
                                               lambda message: None, session_provider=session)
        runtime.start()
        assert await wait_for(lambda: calls >= 2)
        assert await wait_for(lambda: any(m['type'] == 'session' for m in engine.messages))
        assert runtime._task is not None and not runtime._task.done()
        await runtime.stop()
        await engine.close()
    run(main())


def test_chat_messages_are_forwarded():
    """engine の文字起こし・返答文節は、そのまま on_chat へ渡す（WAV の復号はしない）。"""
    async def main():
        engine = FakeEngine()
        await engine.start()
        runtime, chats = make_chat_runtime(engine.port)
        runtime.start()
        assert await wait_for(lambda: engine.connected.is_set())
        await engine.send({'type': 'chat', 'role': 'user', 'text': 'もしもし。',
                           'turn': 1, 'reply': 1, 'kind': 'turn'})
        await engine.send({'type': 'chat', 'role': 'assistant', 'text': 'うーん、',
                           'turn': 1, 'reply': 1, 'kind': 'reply'})
        assert await wait_for(lambda: len(chats) == 2)
        assert chats[0]['text'] == 'もしもし。' and chats[0]['role'] == 'user'
        assert chats[1]['text'] == 'うーん、' and chats[1]['reply'] == 1
        assert runtime.status()['chat_messages'] == 2
        await runtime.stop()
        await engine.close()
    run(main())


def test_reconnect_resends_the_playing_state():
    """engine は再接続で false から始まる。再生中に繋ぎ直したら true を送り直す。"""
    async def main():
        runtime, _, _ = make_runtime(1)
        runtime.connected = True
        runtime._playing = True
        runtime._out = asyncio.Queue()
        runtime._send_session()
        assert runtime._out.get_nowait() == {'type': 'playing', 'playing': True}
    run(main())


def test_pause_flag_is_sent_only_while_playing():
    runtime = duplex_runtime.DuplexRuntime({}, lambda clause: None, lambda message: None)
    sent = []
    runtime._put = sent.append
    runtime.set_playing(True)
    runtime.set_playing(True, pause=True)
    runtime.set_playing(True)
    runtime.set_playing(False, pause=True)
    assert sent == [{'type': 'playing', 'playing': True},
                    {'type': 'playing', 'playing': True, 'pause': True},
                    {'type': 'playing', 'playing': True}, {'type': 'playing', 'playing': False}]


def test_messages_sent_before_the_engine_reset_are_dropped():
    """クリアの後、engine が受け取るまでに届いた前の会話のものは使わない。"""
    async def main():
        got = []
        runtime = duplex_runtime.DuplexRuntime(
            {}, lambda clause: got.append('clause'), lambda message: got.append('interrupt'))
        runtime.connected, runtime._out = True, asyncio.Queue()
        clause = {'type': 'clause', 'text': 'はい。', 'spoken': 'はい。', 'wav': ''}
        runtime._handle({'type': 'ready', 'reset_ack': True})
        runtime.reset()
        runtime.reset()                             # 続けて 2 回押した
        runtime._handle(dict(clause))
        runtime._handle({'type': 'reset_ok'})
        runtime._handle({'type': 'interrupt', 'reason': 'barge_in'})
        assert got == []
        runtime._handle({'type': 'reset_ok'})
        runtime._handle(dict(clause))
        assert got == ['clause']

        runtime._handle({'type': 'ready'})          # 受領を返さない engine では待たない
        runtime.reset()
        runtime._handle(dict(clause))
        assert got == ['clause', 'clause']
    run(main())


@pytest.mark.parametrize('fails', [False, True])
def test_engine_acknowledges_a_reset_after_everything_it_sent_before(fails):
    import duplex_engine as OP
    engine = type('Engine', (), {'bursting': False, 'reset': lambda self: 1 // (not fails)})()
    server = object.__new__(OP.EngineServer)
    server.engine, sent = engine, [{'type': 'clause'}]
    server.send = sent.append
    if fails:
        with pytest.raises(ZeroDivisionError):
            server._dispatch({'type': 'reset'})
    else:
        server._dispatch({'type': 'reset'})
    assert [m['type'] for m in sent] == ['clause', 'reset_ok']
