"""Roze Duplex Standalone の Web / WebSocket サーバー。

配信プラットフォームの発話キューや TV 再生経路には依存しない。engine から届いた
文節 WAV をこのプロセスが保持し、接続したブラウザへ 1 文節ずつ再生させる。
"""
from __future__ import annotations

import argparse
import asyncio
from collections import deque
from contextlib import asynccontextmanager, suppress
import logging
import os
from pathlib import Path
import time
import tomllib
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles

from duplex_runtime import DuplexRuntime

ROOT = Path(__file__).resolve().parent
log = logging.getLogger('roze-standalone')

DUPLEX_STYLE = (
    '声に出して読む返答を書いてください。1文は短く（20〜40文字程度）し、'
    '句点で区切って2〜4文にします。'
    '割り込みで訂正されたときは、変更点を最初に短く言い、'
    '「うーん」「そうね」などの前置きを付けません。'
)


def load_config(path=None):
    config_path = Path(path or os.environ.get('ROZE_CONFIG', ROOT / 'config.toml'))
    return tomllib.loads(config_path.read_text(encoding='utf-8'))


def duplex_session(config):
    persona = config.get('duplex', {}).get('persona', '').strip()
    return {'system_prompt': persona + '\n\n' + DUPLEX_STYLE, 'gestures': []}


class StandaloneHub:
    """engine のイベント順序と、1 台のブラウザの再生権を管理する。"""

    def __init__(self, config):
        self.config = config
        self.duplex_config = config.get('duplex', {})
        self.enabled = bool(self.duplex_config.get('enabled', True))
        self.queue_limit = int(config.get('server', {}).get('queue_limit', 10))
        self.runtime = DuplexRuntime(
            self.duplex_config,
            self.on_clause,
            self.on_interrupt,
            session_provider=lambda: duplex_session(config),
            on_chat=self.on_chat,
        )
        self.events = asyncio.Queue()
        self.event_task = None
        self.clients = set()
        self.player = None
        self.ready = False
        self.pending = deque()
        self.audio = {}
        self.pauses = {}            # ident → 末尾に足した無音の秒数（無音があるものだけ）
        self.voice_ids = {}         # ident → engine が付けた音声の id
        self.voice = 'waiting'      # いまの文節の声: waiting（準備中）/ sounding / over（足した無音）
        self.current = None
        self.current_generation = 0
        self.generation = 0
        self.speech_states = {}

    async def start(self):
        self.event_task = asyncio.create_task(self._event_loop())
        if self.enabled:
            self.runtime.start()

    async def stop(self):
        await self.runtime.stop()
        if self.event_task is not None:
            self.event_task.cancel()
            with suppress(asyncio.CancelledError):
                await self.event_task
            self.event_task = None

    # DuplexRuntime の同期 callback。受信順を保ったまま 1 本のタスクで処理する。
    def on_clause(self, clause):
        self.events.put_nowait(('clause', clause))

    def on_interrupt(self, message):
        self.events.put_nowait(('interrupt', message))

    def on_chat(self, message):
        self.events.put_nowait(('chat', message))

    async def _event_loop(self):
        while True:
            kind, message = await self.events.get()
            try:
                if kind == 'clause':
                    await self.enqueue(message)
                elif kind == 'interrupt':
                    await self.interrupt(message.get('ack'))
                else:
                    payload = {
                        'type': 'duplex_chat',
                        'role': message.get('role') or '',
                        'text': str(message.get('text') or ''),
                        'turn': int(message.get('turn') or 0),
                        'reply': int(message.get('reply') or 0),
                        'kind': message.get('kind') or '',
                    }
                    # 発話検出時に確保した吹き出しの id と状態は、そのままブラウザへ渡す。
                    if message.get('id'):
                        payload['id'] = str(message['id'])
                    if message.get('state'):
                        payload['state'] = str(message['state'])
                    await self.notify(payload)
            except Exception:  # noqa: BLE001  文節 1 件の失敗で受信を止めない
                log.exception('Standalone event failed: %s', kind)

    async def notify(self, message):
        for ws in list(self.clients):
            try:
                await ws.send_json(message)
            except (OSError, RuntimeError, WebSocketDisconnect):
                self.clients.discard(ws)

    async def set_speech_status(self, ident, phase, generation, **details):
        if generation != self.generation:
            return
        previous = self.speech_states.get(ident, {})
        now = time.time()
        state = {
            **previous,
            'type': 'speech_status',
            'id': ident,
            'generation': generation,
            'phase': phase,
            'created_at': previous.get('created_at', now),
            'phase_started_at': previous.get('phase_started_at', now)
            if previous.get('phase') == phase else now,
            **details,
        }
        self.speech_states[ident] = state
        if len(self.speech_states) > 40:
            for old_id, old in list(self.speech_states.items()):
                if old['phase'] in ('completed', 'failed', 'cancelled'):
                    self.speech_states.pop(old_id, None)
                    if len(self.speech_states) <= 40:
                        break
        await self.notify(state)

    async def enqueue(self, clause):
        text = clause.get('spoken') or clause.get('text') or ''
        wav = clause.get('wav_bytes')
        if not text.strip() or not wav:
            return
        if len(self.audio) >= self.queue_limit:
            log.warning('Standalone playback queue is full; clause dropped')
            return
        ident = uuid4().hex
        generation = self.generation
        self.audio[ident] = wav
        if clause.get('pause_s'):
            self.pauses[ident] = clause['pause_s']
        if clause.get('voice'):
            self.voice_ids[ident] = clause['voice']
        self.pending.append(ident)
        self._update_playing()
        await self.set_speech_status(ident, 'waiting', generation, text=text)
        await self.dispatch()

    def _update_playing(self):
        """engine へ伝える再生状態を、声が鳴っているかと、残りの文節があるかだけで決める。

        足した無音の間も、次の文節の準備中も、声が鳴っていない点は同じ（pause）。
        画面への通知や音声の準備を待たず、状態が変わったその場で呼ぶ。
        """
        remains = bool(self.pending) or (self.current is not None and self.voice == 'waiting')
        if self.voice == 'sounding':
            voice = self.voice_ids.get(self.current)
            self.runtime.set_playing(True, **({'voice': voice} if voice else {}))
        elif remains and self.player is not None and self.ready:
            self.runtime.set_playing(True, pause=True)
        else:
            self.runtime.set_playing(False)

    def _voice_over(self, ended=None):
        """いまの文節の声が終わった。残りがあっても、engine には文節の区切りとして一度 False を送る。

        ended は、ブラウザから終わりの通知が届いた音声の id。切断やクリアなど、通知なしに
        止まったときは付けない。engine は id が付いたときだけ、声の終わりの時刻を記録する。
        """
        if self.voice != 'over':
            self.voice = 'over'
            self.runtime.set_playing(False, **({'voice': ended} if ended else {}))
        self._update_playing()

    async def clear_playback(self, *, reset_chat):
        self.generation += 1
        generation = self.generation
        self.pending.clear()
        self.audio.clear()
        self.pauses.clear()
        self.voice_ids.clear()
        self.voice = 'waiting'
        self.speech_states.clear()
        self.current = None
        self.current_generation = generation
        self.runtime.set_playing(False)
        if self.player is not None:
            try:
                await self.player.send_json({'type': 'clear', 'generation': generation})
            except (OSError, RuntimeError, WebSocketDisconnect):
                self.ready = False
        await self.notify({
            'type': 'speech_snapshot',
            'generation': generation,
            'states': [],
            'reset_chat': reset_chat,
        })
        return generation

    async def interrupt(self, ack=None):
        generation = await self.clear_playback(reset_chat=False)
        if generation != self.generation:
            return      # 通知の間に「クリア」された。この相づちも古い世代のもの。
        if ack and ack.get('text') and ack.get('wav_bytes'):
            await self.enqueue({'spoken': ack['text'], 'wav_bytes': ack['wav_bytes'],
                                'voice': ack.get('voice')})
        log.info('Standalone interrupt: generation %d', self.generation)

    async def user_clear(self):
        # 先に engine へ伝える。ここから受領の応答までに届くものは、runtime が捨てる。
        self.runtime.reset()
        while not self.events.empty():
            self.events.get_nowait()    # 受信済みで、まだ処理していない古い世代のもの
        await self.clear_playback(reset_chat=True)

    async def dispatch(self):
        if self.player is None or not self.ready or self.current is not None or not self.pending:
            return
        ident = self.pending.popleft()
        generation = self.generation
        player = self.player
        self.current = ident
        self.current_generation = generation
        self.voice = 'waiting'
        self._update_playing()
        try:
            await player.send_json({
                'type': 'utterance',
                'id': ident,
                'generation': generation,
                'url': '/api/audio/' + ident,
                'pause_s': self.pauses.get(ident, 0.0),
            })
        except (OSError, RuntimeError, WebSocketDisconnect):
            if self.current == ident:
                self.current = None
                self.pending.appendleft(ident)
            self.ready = False
            self._update_playing()
            return
        await self.set_speech_status(ident, 'preparing_playback', generation)

    def apply_player_event(self, ws, event):
        """再生状態だけを、受信したその場で更新する。残りの処理（通知と次の文節）を返す。"""
        kind = event.get('type')
        if kind == 'ping':
            return lambda: ws.send_json({'type': 'pong'})
        if ws is not self.player:
            return None
        if kind == 'ready':
            self.ready = bool(event.get('ready'))
            self._update_playing()
            return self.dispatch
        ident, generation = self.current, self.generation
        if ident is None or event.get('id') != ident or event.get('generation') != generation:
            return None
        if kind == 'voice_ended':
            self._voice_over(self.voice_ids.get(ident))
            return None
        phases = {
            'started': 'playing',
            'audio_ended': 'finishing',
            'ended': 'completed',
            'failed': 'failed',
            'cancelled': 'cancelled',
        }
        if kind not in phases:
            return None
        finished = kind in ('ended', 'failed', 'cancelled')
        if kind == 'started':
            self.voice = 'sounding'
            self._update_playing()
        elif finished:
            self.audio.pop(ident, None)
            self.pauses.pop(ident, None)
            voice = self.voice_ids.pop(ident, None)
            self.current = None
            self._voice_over(voice if kind == 'ended' else None)

        async def follow_up():
            details = {'message': event.get('message') or 'Speech playback failed'} if kind == 'failed' else {}
            await self.set_speech_status(ident, phases[kind], generation, **details)
            if finished:
                self.speech_states.pop(ident, None)
                await self.dispatch()
        return follow_up

    async def player_event(self, ws, event):
        follow_up = self.apply_player_event(ws, event)
        if follow_up is not None:
            await follow_up()

    async def listen(self, ws):
        """ブラウザの通知を読み続ける。画面への送信が詰まっても、再生状態の更新は遅らせない。"""
        follow_ups = asyncio.Queue()

        async def run():
            while True:
                follow_up = await follow_ups.get()
                try:
                    await follow_up()
                except (OSError, RuntimeError, WebSocketDisconnect):
                    pass    # 切断は受信側で分かる
                except Exception:  # noqa: BLE001  通知 1 件の失敗で再生を止めない
                    log.exception('Standalone player event failed')

        task = asyncio.create_task(run())
        try:
            while True:
                follow_up = self.apply_player_event(ws, await ws.receive_json())
                if follow_up is not None:
                    follow_ups.put_nowait(follow_up)
        finally:
            task.cancel()

    async def connect(self, ws):
        await ws.accept()
        self.clients.add(ws)
        owner = self.player is None
        if owner:
            self.player = ws
            self.ready = False
        await ws.send_json({
            'type': 'hello',
            'owner': owner,
            'generation': self.generation,
            'sample_rate': 16000,
        })
        await ws.send_json({
            'type': 'speech_snapshot',
            'generation': self.generation,
            'states': list(self.speech_states.values()),
            'reset_chat': False,
        })

    async def disconnect(self, ws):
        self.clients.discard(ws)
        if ws is not self.player:
            return
        self.player = None
        self.ready = False
        if self.current is not None:
            ident = self.current
            self.current = None
            self.audio.pop(ident, None)
            self.pauses.pop(ident, None)
            self.voice_ids.pop(ident, None)
            self.speech_states.pop(ident, None)
        self.voice = 'waiting'
        self.runtime.set_playing(False)
        # 別のページが開いていれば、次の ready から再生権を引き継ぐ。
        if self.clients:
            self.player = next(iter(self.clients))
            await self.player.send_json({
                'type': 'role', 'owner': True, 'generation': self.generation,
            })


def _origin_allowed(ws):
    origin = ws.headers.get('origin')
    if not origin:
        return True  # ローカルのファイル入力ツール
    scheme = 'https' if ws.url.scheme == 'wss' else 'http'
    return origin == f'{scheme}://{ws.headers.get("host", "")}'


def create_app(config_path=None):
    config = load_config(config_path)

    @asynccontextmanager
    async def lifespan(app):
        app.state.hub = StandaloneHub(config)
        await app.state.hub.start()
        try:
            yield
        finally:
            await app.state.hub.stop()

    app = FastAPI(title='Roze Duplex Standalone', lifespan=lifespan)

    @app.get('/api/duplex/status')
    async def duplex_status(request: Request):
        hub = request.app.state.hub
        return {'enabled': hub.enabled, **hub.runtime.status()}

    @app.get('/api/audio/{ident}')
    async def audio(ident: str, request: Request):
        wav = request.app.state.hub.audio.get(ident)
        if wav is None:
            return Response(status_code=404)
        return Response(wav, media_type='audio/wav', headers={'Cache-Control': 'no-store'})

    @app.post('/api/clear')
    async def clear(request: Request):
        await request.app.state.hub.user_clear()
        return {'ok': True}

    @app.post('/api/chat')
    async def chat(request: Request):
        try:
            payload = await request.json()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail='JSON 形式で送信してください') from exc
        text = str(payload.get('text') or '').strip() if isinstance(payload, dict) else ''
        if not text:
            raise HTTPException(status_code=400, detail='メッセージを入力してください')
        if len(text) > 4000:
            raise HTTPException(status_code=400, detail='メッセージは 4000 文字以内にしてください')
        hub = request.app.state.hub
        if not hub.enabled or not hub.runtime.send_text(text):
            raise HTTPException(status_code=503, detail='engine のセッション準備が完了していません')
        return {'ok': True}

    @app.websocket('/ws/mic')
    async def microphone(ws: WebSocket):
        if not _origin_allowed(ws):
            await ws.close(code=1008)
            return
        hub = ws.app.state.hub
        if not hub.enabled or not hub.runtime.connected:
            await ws.accept()
            await ws.close(code=1008)
            return
        await ws.accept()
        try:
            while True:
                hub.runtime.send_mic(await ws.receive_bytes())
        except (WebSocketDisconnect, RuntimeError):
            pass

    @app.websocket('/ws')
    async def browser(ws: WebSocket):
        if not _origin_allowed(ws):
            await ws.close(code=1008)
            return
        hub = ws.app.state.hub
        await hub.connect(ws)
        try:
            await hub.listen(ws)
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            await hub.disconnect(ws)

    app.mount('/', StaticFiles(directory=ROOT / 'web', html=True), name='web')
    return app


app = create_app()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default=os.environ.get('ROZE_CONFIG', str(ROOT / 'config.toml')))
    parser.add_argument('--host', default=None)
    parser.add_argument('--port', type=int, default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    os.environ['ROZE_CONFIG'] = str(Path(args.config).resolve())
    import uvicorn
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    uvicorn.run(
        create_app(args.config),
        host=args.host or config.get('server', {}).get('host', '127.0.0.1'),
        port=args.port or int(config.get('server', {}).get('port', 17963)),
        log_level='info',
    )


if __name__ == '__main__':
    main()
