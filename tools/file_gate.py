"""実 engine + 実サーバーへ、音声ファイルを疑似マイクとして入力する。

ブラウザの代わりに /ws の再生クライアントも持ち、WAV を実時間で消費する。
口パク画像そのものを確認する場合は npm run test:browser を使う。
"""
from __future__ import annotations

import argparse
import asyncio
import io
import json
from pathlib import Path
import subprocess
import time
import urllib.request
import wave

import websockets

SR = 16000
FRAME = 4096


def load_pcm(path):
    return subprocess.run(
        ['ffmpeg', '-v', 'error', '-i', str(path), '-f', 's16le', '-ac', '1', '-ar', str(SR), '-'],
        check=True, capture_output=True,
    ).stdout


def http_json(base, path):
    with urllib.request.urlopen(base + path, timeout=10) as response:
        return json.loads(response.read().decode())


def http_bytes(base, path):
    with urllib.request.urlopen(base + path, timeout=10) as response:
        return response.read()


class Recorder:
    def __init__(self):
        self.events = []
        self.audio = {}
        self.started = time.perf_counter()

    def add(self, event_kind, **details):
        # 記録イベントの kind と chat メッセージの kind（turn/reply）を分ける。
        message_kind = details.pop('kind', None)
        event = {'t': round(time.perf_counter() - self.started, 3), 'kind': event_kind}
        if message_kind is not None:
            event['event_kind'] = message_kind
        event.update(details)
        self.events.append(event)
        print(json.dumps(event, ensure_ascii=False), flush=True)


async def wait_for_session(base, timeout=20):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = await asyncio.to_thread(http_json, base, '/api/duplex/status')
        if status.get('connected') and status.get('session_sent'):
            return status
        await asyncio.sleep(0.1)
    raise TimeoutError('engine session was not acknowledged')


async def player(base, recorder, stop, speed):
    uri = base.replace('http', 'ws') + '/ws'
    playing = None

    async def play(ws, message):
        ident = message['id']
        audio = await asyncio.to_thread(http_bytes, base, message['url'])
        with wave.open(io.BytesIO(audio)) as wav:
            duration = wav.getnframes() / wav.getframerate()
        recorder.audio[ident] = {'bytes': len(audio), 'seconds': round(duration, 3)}
        recorder.add('utterance', id=ident, audio_s=round(duration, 3))
        await ws.send(json.dumps({'type': 'started', 'id': ident, 'generation': message['generation']}))
        await asyncio.sleep(duration / speed)
        await ws.send(json.dumps({'type': 'ended', 'id': ident, 'generation': message['generation']}))
        recorder.add('ended', id=ident)

    async with websockets.connect(uri, origin=base) as ws:
        hello = json.loads(await ws.recv())
        recorder.add('hello', owner=hello.get('owner'))
        await ws.send(json.dumps({'type': 'ready', 'ready': True}))
        while not stop.is_set():
            try:
                message = json.loads(await asyncio.wait_for(ws.recv(), timeout=0.2))
            except asyncio.TimeoutError:
                continue
            kind = message.get('type')
            if kind == 'duplex_chat':
                recorder.add('chat', role=message.get('role'), kind=message.get('kind'),
                             turn=message.get('turn'), reply=message.get('reply'), text=message.get('text'))
            elif kind == 'role':
                # 直前の接続が閉じ切る前に繋ぐと、後から再生権を受け取る（ブラウザと同じ）。
                if message.get('owner'):
                    recorder.add('role', owner=True)
                    await ws.send(json.dumps({'type': 'ready', 'ready': True}))
            elif kind == 'clear':
                if playing is not None:
                    playing.cancel()        # ブラウザと同じく、鳴っている音声をその場で止める
                recorder.add('clear', generation=message.get('generation'))
            elif kind == 'utterance':
                playing = asyncio.create_task(play(ws, message))


async def stream_mic(base, pcm, recorder, speed):
    uri = base.replace('http', 'ws') + '/ws/mic'
    async with websockets.connect(uri, origin=base) as ws:
        step = FRAME * 2
        for offset in range(0, len(pcm), step):
            frame = pcm[offset:offset + step]
            await ws.send(frame)
            await asyncio.sleep(len(frame) / 2 / SR / speed)
        recorder.add('mic_done', seconds=round(len(pcm) / 2 / SR, 3))


async def run(args):
    pcm = load_pcm(args.input) + b'\x00\x00' * int(SR * args.post_silence)
    status_before = await wait_for_session(args.base)
    recorder = Recorder()
    recorder.add('status', connected=status_before.get('connected'), session_sent=status_before.get('session_sent'))
    stop = asyncio.Event()
    task = None
    if not args.mic_only:
        task = asyncio.create_task(player(args.base, recorder, stop, args.speed))
        await asyncio.sleep(0.3)
    await stream_mic(args.base, pcm, recorder, args.speed)
    await asyncio.sleep(args.tail)
    if task is not None and task.done():
        await task  # 再生クライアントの例外をゲート失敗として報告する
    stop.set()
    if task is not None:
        task.cancel()
    status_after = await asyncio.to_thread(http_json, args.base, '/api/duplex/status')
    return {'input': str(args.input), 'status_before': status_before, 'status_after': status_after,
            'events': recorder.events, 'audio': recorder.audio}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True, help='入力音声（ffmpeg が読める WAV / MP3 等）')
    parser.add_argument('--base', default='http://127.0.0.1:17963')
    parser.add_argument('--speed', type=float, default=1.0)
    parser.add_argument('--mic-only', action='store_true',
                        help='再生クライアントを持たず、開いたブラウザに口パク付きで再生させる')
    parser.add_argument('--post-silence', type=float, default=6.0)
    parser.add_argument('--tail', type=float, default=8.0)
    parser.add_argument('--out')
    args = parser.parse_args()
    result = asyncio.run(run(args))
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
        print('wrote', path)


if __name__ == '__main__':
    main()
