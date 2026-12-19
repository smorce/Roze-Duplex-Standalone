"""スタンドアロンの再生キューと割り込みのテスト。GPU・配信プラットフォームは使わない。"""
import asyncio

import duplex_runtime
from server import StandaloneHub, duplex_session


class FakeRuntime:
    def __init__(self):
        self.playing = []
        self.resets = 0

    def set_playing(self, value):
        self.playing.append(bool(value))

    def reset(self):
        self.resets += 1


class FakeSocket:
    def __init__(self):
        self.messages = []

    async def send_json(self, message):
        self.messages.append(message)


def make_hub():
    hub = StandaloneHub({'duplex': {'enabled': True}, 'server': {'queue_limit': 10}})
    hub.runtime = FakeRuntime()
    return hub


def wav():
    return b'RIFF-test-wave'


def test_clause_waits_for_a_ready_browser_then_releases_audio_after_ended():
    async def main():
        hub = make_hub()
        await hub.enqueue({'spoken': 'こんにちは。', 'wav_bytes': wav()})
        assert len(hub.audio) == 1 and hub.current is None

        ws = FakeSocket()
        hub.clients.add(ws)
        hub.player = ws
        hub.ready = True
        await hub.dispatch()
        utterance = next(message for message in ws.messages if message['type'] == 'utterance')
        ident = utterance['id']
        assert utterance['url'] == '/api/audio/' + ident
        assert hub.runtime.playing == [True]

        await hub.player_event(ws, {'type': 'started', 'id': ident, 'generation': 0})
        await hub.player_event(ws, {'type': 'ended', 'id': ident, 'generation': 0})
        assert hub.current is None and hub.audio == {}
        assert hub.runtime.playing == [True, False]
    asyncio.run(main())


def test_interrupt_clears_old_audio_and_plays_ack_in_the_new_generation():
    async def main():
        hub = make_hub()
        ws = FakeSocket()
        hub.clients.add(ws)
        hub.player = ws
        hub.ready = True
        await hub.enqueue({'spoken': '長い返答。', 'wav_bytes': wav()})
        old_id = hub.current

        await hub.interrupt({'text': 'ん？', 'wav_bytes': b'RIFF-ack'})
        assert hub.generation == 1
        assert old_id not in hub.audio and len(hub.audio) == 1
        kinds = [message['type'] for message in ws.messages]
        assert kinds.index('clear') < kinds.index('speech_snapshot') < len(kinds) - 1
        snapshot = next(message for message in ws.messages if message['type'] == 'speech_snapshot')
        assert snapshot['reset_chat'] is False
        ack = next(message for message in reversed(ws.messages) if message['type'] == 'utterance')
        assert ack['generation'] == 1
        assert hub.current == ack['id']
        assert hub.runtime.playing[-2:] == [False, True]

        # 古い世代の ended が相づちを止めない。
        await hub.player_event(ws, {'type': 'ended', 'id': old_id, 'generation': 0})
        assert hub.current == ack['id']
    asyncio.run(main())


def test_user_clear_resets_engine_and_chat_but_interrupt_does_not_reset_chat():
    async def main():
        hub = make_hub()
        ws = FakeSocket()
        hub.clients.add(ws)
        await hub.user_clear()
        assert hub.runtime.resets == 1
        snapshot = next(message for message in ws.messages if message['type'] == 'speech_snapshot')
        assert snapshot['reset_chat'] is True
    asyncio.run(main())


def test_queue_limit_drops_new_clause_without_losing_queued_audio():
    async def main():
        hub = StandaloneHub({'duplex': {}, 'server': {'queue_limit': 1}})
        hub.runtime = FakeRuntime()
        await hub.enqueue({'spoken': '一文目。', 'wav_bytes': wav()})
        await hub.enqueue({'spoken': '二文目。', 'wav_bytes': wav()})
        assert len(hub.audio) == 1 and len(hub.pending) == 1
    asyncio.run(main())


def test_standalone_session_has_no_platform_gesture_dependency():
    session = duplex_session({'duplex': {'persona': 'ロゼとして返答する。'}})
    assert session['gestures'] == []
    assert 'ロゼとして返答する。' in session['system_prompt']
    assert '声に出して読む' in session['system_prompt']


def test_runtime_reset_uses_the_public_protocol_message():
    async def main():
        runtime = duplex_runtime.DuplexRuntime(
            {'engine_port': 17965}, lambda clause: None, lambda message: None)
        runtime.connected = True
        runtime._out = asyncio.Queue()
        assert runtime.reset() is None
        assert runtime._out.get_nowait() == {'type': 'reset'}
    asyncio.run(main())
