"""スタンドアロンの再生キューと割り込みのテスト。GPU・配信プラットフォームは使わない。"""
import asyncio
import threading
from contextlib import suppress

import pytest

import duplex_runtime
from server import StandaloneHub, duplex_session


class FakeRuntime:
    def __init__(self):
        self.playing = []
        self.resets = 0

    def set_playing(self, value, pause=False):
        if bool(value) != (self.playing[-1] if self.playing else False):  # DuplexRuntime と同じく変化だけ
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


def test_chat_relay_keeps_the_reserved_bubble_id_and_state():
    """発話検出時に確保した行の id と状態を、そのままブラウザへ渡す。"""
    async def main():
        hub = make_hub()
        ws = FakeSocket()
        hub.clients.add(ws)
        task = asyncio.create_task(hub._event_loop())
        try:
            hub.on_chat({'type': 'chat', 'role': 'user', 'text': '', 'turn': 2,
                         'reply': 3, 'kind': 'correction', 'id': 'correction-4',
                         'state': 'correcting'})
            for _ in range(100):
                if ws.messages:
                    break
                await asyncio.sleep(0.01)
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
        assert ws.messages == [{
            'type': 'duplex_chat', 'role': 'user', 'text': '', 'turn': 2, 'reply': 3,
            'kind': 'correction', 'id': 'correction-4', 'state': 'correcting'}]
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


# ---- 文節の後に足した無音 ----

class PlaybackLog(FakeRuntime):
    def set_playing(self, value, pause=False):
        state = 'pause' if value and pause else bool(value)
        if not self.playing or self.playing[-1] != state:       # DuplexRuntime と同じく変化だけ
            self.playing.append(state)


def tone(seconds):
    import io
    import wave
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(8000)
        out.writeframes(bytes(round(seconds * 8000) * 2))
    return buf.getvalue()


def play_with_pause(steps):
    """末尾に無音を足した文節を再生し、steps(hub, 送る関数) の間の再生状態を返す。"""
    async def main():
        hub = make_hub()
        hub.runtime = PlaybackLog()
        ws = FakeSocket()
        hub.clients.add(ws)
        hub.player, hub.ready = ws, True

        async def clause():
            await hub.enqueue({'spoken': 'そうよ。', 'wav_bytes': tone(0.25), 'pause_s': 0.2})

        async def event(kind):
            await hub.player_event(ws, {'type': kind, 'id': hub.current, 'generation': hub.generation})

        await clause()
        await event('started')
        await steps(hub, clause, event)
        return hub.runtime.playing
    return asyncio.run(main())


def test_playback_is_over_when_the_voice_of_the_last_clause_ends():
    async def steps(hub, clause, event):
        await event('voice_ended')                  # 声は終わり、無音の再生中
        assert hub.runtime.playing == ['pause', True, False] and hub.current is not None
        await event('ended')
    assert play_with_pause(steps) == ['pause', True, False]


def test_waiting_clause_keeps_playback_on_but_marks_the_pause():
    async def steps(hub, clause, event):
        await clause()
        await event('voice_ended')
        assert hub.runtime.playing == ['pause', True, False, 'pause']
        await event('ended')                        # 次の文節の準備中。声はまだ出ない
        assert hub.runtime.playing == ['pause', True, False, 'pause']
        await event('started')
    assert play_with_pause(steps) == ['pause', True, False, 'pause', True]


def test_clause_arriving_during_the_pause_is_interruptible():
    async def steps(hub, clause, event):
        await event('voice_ended')
        await clause()
        assert hub.runtime.playing == ['pause', True, False, 'pause']
        await hub.interrupt()
        assert hub.pending == __import__('collections').deque()
    assert play_with_pause(steps) == ['pause', True, False, 'pause', False]


def test_late_voice_end_of_an_interrupted_clause_is_ignored():
    async def steps(hub, clause, event):
        old = {'type': 'voice_ended', 'id': hub.current, 'generation': hub.generation}
        await hub.interrupt({'text': 'ん？', 'wav_bytes': wav()})
        await hub.player_event(hub.player, old)
    assert play_with_pause(steps) == ['pause', True, False, 'pause']


class EngineLink(FakeRuntime):
    """hub の再生状態を、そのまま engine へ渡す。"""

    def __init__(self, engine):
        self.engine = engine

    def set_playing(self, value, pause=False):
        self.engine.set_playing(value, pause=pause)


class Browser:
    """/ws の代わり。started などを送り、画面への状態通知（blocked の phase）を詰まらせられる。"""

    def __init__(self, blocked=()):
        self.events, self.messages = asyncio.Queue(), []
        self.blocked, self.open = blocked, asyncio.Event()

    async def receive_json(self):
        return await self.events.get()

    async def send_json(self, message):
        self.messages.append(message)
        if message.get('phase') in self.blocked:
            await self.open.wait()


async def settle():
    for _ in range(20):
        await asyncio.sleep(0)


async def talk_when_silent(pause, *, gate, clauses, blocked, moment):
    """声が鳴っていない moment に 320ms 話しかけ、（破棄バイト数, 割り込み通知数）を返す。"""
    import duplex_engine as OP
    from test_duplex_engine import FakeAtd, FakeSession, FakeSynth, chunk

    sent = []
    engine = OP.DuplexEngine(FakeAtd([OP.TAKEN]), FakeSession(), FakeSynth(), sent.append,
                             mic_gate_while_playing=gate, ack_enabled=False)
    engine.mode, engine.generation_done = 'model', True     # 返答は作り終え、鳴らしている
    hub = make_hub()
    hub.runtime = EngineLink(engine)
    ws = Browser(blocked)
    hub.clients.add(ws)
    hub.player, hub.ready = ws, True
    clause = {'spoken': 'そうよ。', 'wav_bytes': tone(0.05 + pause), 'pause_s': pause}
    tasks = [asyncio.create_task(hub.listen(ws)),
             asyncio.create_task(hub._event_loop())]
    try:
        for _ in range(clauses):
            hub.on_clause(clause)
        await settle()
        first = {'id': hub.current, 'generation': hub.generation}
        if moment != 'preparing':
            ws.events.put_nowait({'type': 'started', **first})
            await settle()
            assert engine.playing and not engine.playing_pause      # 声が鳴っている間は変わらない
            ws.events.put_nowait({'type': 'voice_ended' if pause else 'ended', **first})
            await settle()
            if pause and moment == 'pause over':
                ws.events.put_nowait({'type': 'ended', **first})
                await settle()
        engine.feed_mic(chunk(1))
        return engine.echo_dropped, [m['type'] for m in sent].count('interrupt')
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.parametrize('gate', [True, False])
@pytest.mark.parametrize('clauses', [1, 2])
@pytest.mark.parametrize('blocked', [(), ('playing',), ('completed',)])
@pytest.mark.parametrize('moment', ['preparing', 'voice over', 'pause over'])
@pytest.mark.parametrize('pause', [0.0, 0.35])
def test_silence_is_treated_alike_with_or_without_the_pause(gate, clauses, blocked, moment, pause):
    """声が鳴っていない間の発話は、無音の有無・通知の詰まり・次の文節の準備によらず同じ扱い。

    破棄せず、まだ鳴る文節が残っているときだけ割り込みになる。
    """
    remains = moment == 'preparing' or clauses == 2
    assert asyncio.run(talk_when_silent(
        pause, gate=gate, clauses=clauses, blocked=blocked, moment=moment)) == (0, int(remains))


@pytest.mark.parametrize('pause', [0.0, 0.35])
def test_mic_gate_still_blocks_while_the_voice_sounds(pause):
    from test_duplex_engine import chunk

    async def main():
        import duplex_engine as OP
        from test_duplex_engine import FakeAtd, FakeSession, FakeSynth
        engine = OP.DuplexEngine(FakeAtd([OP.TAKEN]), FakeSession(), FakeSynth(), lambda _m: None,
                                 mic_gate_while_playing=True)
        hub, ws = make_hub(), FakeSocket()
        hub.runtime = EngineLink(engine)
        hub.clients.add(ws)
        hub.player, hub.ready = ws, True
        await hub.enqueue({'spoken': 'そうよ。', 'wav_bytes': wav(), 'pause_s': pause})
        await hub.player_event(ws, {'type': 'started', 'id': hub.current, 'generation': 0})
        engine.feed_mic(chunk(1))
        assert engine.echo_dropped == len(chunk(1))
    asyncio.run(main())


# ---- 「クリア」の後に、前の会話の音声を鳴らさない ----

def clear_while_delivering(spoken, bank):
    """送出の直前で合成を止め、画面のクリアから engine のリセットまで通して再開する。"""
    import duplex_engine as OP
    from test_duplex_engine import FakeAtd, FakeSession, wav_bytes

    reached, resume, pad = threading.Event(), threading.Event(), OP.pad_wav

    def slow_pad(clip, seconds):
        reached.set()
        assert resume.wait(5)
        return pad(clip, seconds)

    async def main():
        hub = make_hub()
        runtime = hub.runtime = duplex_runtime.DuplexRuntime({}, hub.on_clause, hub.on_interrupt)
        runtime.connected, runtime._out, runtime.ready = True, asyncio.Queue(), {'reset_ack': True}
        ws = FakeSocket()
        hub.clients.add(ws)
        hub.player, hub.ready = ws, True
        to_server = []
        synth = OP.ClauseSynthesizer('x', 'y', backend='irodori-cpu', interjections=bank)
        synth._synthesize = lambda *_a, **_k: (wav_bytes(0.2, 48000), {'ttfa_ms': 1.0})
        engine = OP.DuplexEngine(FakeAtd([]), FakeSession(), synth, to_server.append)
        synth.on_message = lambda message: engine.on_synth_message(message, to_server.append)
        synth.thread.start()
        synth.commit(spoken, spoken)
        assert await asyncio.to_thread(reached.wait, 5)
        await hub.user_clear()
        while not runtime._out.empty():
            if runtime._out.get_nowait()['type'] == 'reset':
                engine.reset()
        resume.set()
        await asyncio.to_thread(synth.q.join)
        synth.stop = True
        synth.thread.join(timeout=2)
        return [m for m in to_server if m['type'] == 'clause']

    OP.pad_wav, original = slow_pad, OP.pad_wav
    try:
        return asyncio.run(main())
    finally:
        OP.pad_wav = original


@pytest.mark.parametrize('spoken', ['ふふっ！', 'そうよ。'])
def test_clear_cancels_audio_that_is_ready_to_be_sent(spoken):
    from interjections import Entry, InterjectionBank
    from test_duplex_engine import wav_bytes
    bank = InterjectionBank([Entry({'name': 'ふふっ', 'words': ['ふふっ'], 'text': 'ふふっ。',
                                    'tag': '[giggle]', 'kinds': ['exclaim'], 'use': ['n1']})])
    bank.add(bank.entries[0], 'n1', wav_bytes(0.2, 48000))
    assert clear_while_delivering(spoken, bank) == []


def test_clear_drops_what_was_received_but_not_handled_yet():
    async def main():
        hub = make_hub()
        hub.on_clause({'spoken': '前の話。', 'wav_bytes': wav()})
        hub.on_interrupt({'ack': {'text': 'ん？', 'wav_bytes': wav()}})
        await hub.user_clear()
        assert hub.events.empty() and not hub.audio
        hub.on_clause({'spoken': '新しい話。', 'wav_bytes': wav()})
        assert hub.events.qsize() == 1
    asyncio.run(main())


def test_clear_during_an_interrupt_does_not_play_the_old_ack():
    async def main():
        hub = make_hub()
        ws = FakeSocket()
        hub.clients.add(ws)
        hub.player, hub.ready = ws, True
        notify, cleared = hub.notify, []

        async def clear_meanwhile(message):
            await notify(message)
            if not cleared:
                cleared.append(True)
                await hub.user_clear()

        hub.notify = clear_meanwhile
        await hub.interrupt({'text': 'ん？', 'wav_bytes': wav()})
        assert not hub.audio and hub.current is None
    asyncio.run(main())
