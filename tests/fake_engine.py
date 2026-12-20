"""Web 結合テスト用の疑似 engine。ASR / Gemma / TTS の推論は行わない。"""
import argparse
import asyncio
import base64
import json
from pathlib import Path


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=0)
    parser.add_argument('--ready-file', required=True)
    parser.add_argument('--wav', required=True)
    args = parser.parse_args()
    wav = Path(args.wav).read_bytes()
    connections = set()

    async def handle(reader, writer):
        connections.add(writer)
        replied = False
        sequence = 0

        async def send(message):
            writer.write((json.dumps(message, ensure_ascii=False) + '\n').encode())
            await writer.drain()

        await send({'type': 'ready', 'sample_rate': 16000, 'mtp_enabled': True, 'mtp_active': True, 'mtp_k': 2})
        try:
            while line := await reader.readline():
                message = json.loads(line)
                if message['type'] == 'session':
                    await send({'type': 'session_ok'})
                elif message['type'] == 'mic' and not replied:
                    replied = True
                    # 実 engine と同じ順序: 発話検出で「あなた」の行を確保 → partial →
                    # 返答の文節 → 少し遅れて確定文が同じ行を更新する。
                    await send({'type': 'chat', 'role': 'user', 'text': '',
                                'turn': 1, 'reply': 1, 'kind': 'turn',
                                'id': 'turn-1', 'state': 'listening'})
                    await asyncio.sleep(0.15)
                    await send({'type': 'chat', 'role': 'user', 'text': 'りんごを3個',
                                'turn': 1, 'reply': 1, 'kind': 'turn',
                                'id': 'turn-1', 'state': 'partial'})
                    await asyncio.sleep(0.15)
                    await send({'type': 'chat', 'role': 'assistant', 'text': '3個ですね。',
                                'turn': 1, 'reply': 1, 'kind': 'reply'})
                    await send({'type': 'clause', 'seq': 1, 'text': '3個ですね。', 'spoken': '3個ですね。',
                                'wav': base64.b64encode(wav).decode()})
                    await asyncio.sleep(0.9)
                    await send({'type': 'chat', 'role': 'user', 'text': 'りんごを3個お願いします。',
                                'turn': 1, 'reply': 1, 'kind': 'turn',
                                'id': 'turn-1', 'state': 'done'})
                elif message['type'] == 'text':
                    sequence += 1
                    text = message['text']
                    await send({'type': 'chat', 'role': 'user', 'text': text,
                                'turn': 2, 'reply': 2, 'kind': 'text'})
                    await send({'type': 'chat', 'role': 'assistant', 'text': 'テキストで受け取りました。',
                                'turn': 2, 'reply': 2, 'kind': 'reply'})
                    await send({'type': 'clause', 'seq': 10 + sequence,
                                'text': 'テキストで受け取りました。', 'spoken': 'テキストで受け取りました。',
                                'wav': base64.b64encode(wav).decode()})
        finally:
            connections.discard(writer)
            writer.close()

    server = await asyncio.start_server(handle, '127.0.0.1', args.port)
    port = server.sockets[0].getsockname()[1]
    Path(args.ready_file).write_text(json.dumps({'port': port}), encoding='utf-8')
    async with server:
        await server.serve_forever()


if __name__ == '__main__':
    asyncio.run(main())
