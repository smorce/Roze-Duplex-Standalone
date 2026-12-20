"""ファイル入力ゲート（4 シナリオ）を、実サーバー＋実 engine に対して流す。

ブラウザの代わりに /ws/mic へ WAV を実時間で送り、/ws で返答と再生を観察する。
既定は `config.toml` の engine（`[duplex] llm = "magnitude"` なら Magnitude 経路）。

シナリオ:
  normal       通常応答。A を流し、返答が 1 件以上あること。
  correction   割り込み訂正。A の再生中に B を流し、最後の返答が `--expect` の数字を含むこと。
  backchannel  相づち。A の再生中に相づち音声を流し、割り込み（clear）が起きないこと。
  silence      沈黙。無音だけを流し、返答が出ないこと。

usage:
  python -m tools.magnitude_gate --scenario normal --a ~/.../waves/s1/s01_a.wav
  python -m tools.magnitude_gate --scenario all --dir ~/.../waves/s1 --out out/gate.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
import unicodedata
import urllib.request
from pathlib import Path

import websockets

try:
    from tools.file_gate import (Recorder, http_json, load_pcm, player, stream_mic,
                                 wait_for_session)
except ImportError:  # `python tools/magnitude_gate.py` で直接実行したとき
    from file_gate import (Recorder, http_json, load_pcm, player, stream_mic,
                           wait_for_session)

SR = 16000
KANJI = {'2': '二', '3': '三', '4': '四', '5': '五', '6': '六', '7': '七', '8': '八', '9': '九',
         '10': '十', '12': '十二', '15': '十五', '20': '二十', '30': '三十'}


def num_regex(num_str):
    """「5個」を `5|五` ＋「個」の正規表現にする（S1/S1.5 と同じ判定）。"""
    match = re.match(r'(\d+)(.*)', num_str)
    if match is None:
        return re.escape(num_str)
    digit, counter = match.group(1), match.group(2)
    alternatives = [digit] + ([KANJI[digit]] if digit in KANJI else [])
    return r'(?:' + '|'.join(alternatives) + r')\s*' + re.escape(counter)


class GateRecorder(Recorder):
    """`Recorder` に、シナリオが待ち合わせるためのイベントを足す。"""

    def __init__(self):
        super().__init__()
        self.utterance = asyncio.Event()
        self.cleared = 0

    def add(self, event_kind, **details):
        super().add(event_kind, **details)
        if event_kind == 'utterance':
            self.utterance.set()
        elif event_kind == 'clear':
            self.cleared += 1


async def wait_utterance(recorder, timeout):
    try:
        await asyncio.wait_for(recorder.utterance.wait(), timeout)
        return True
    except asyncio.TimeoutError:
        return False


FRAME = 4096


def clear_session(base):
    request = urllib.request.Request(base + '/api/clear', data=b'', method='POST')
    with urllib.request.urlopen(request, timeout=10) as response:
        return json.loads(response.read().decode())


async def stream_overlay(base, first, second, recorder, speed, delay=1.2, post_s=6.0,
                         playback_wait=12.0):
    """A を送り、返答の再生が始まってから B を重ねる（再生中の割り込み）。

    以前は A のあと固定 `delay` 秒の無音を置いていた。返答の生成が速いと
    再生開始より先に B が届き、割り込みではなく同じ user ターンの続きとして
    扱われる（S18 で実測）。再生開始（`utterance`）を待ち、始まらないときだけ
    従来の固定 `delay` に落とす。
    """
    uri = base.replace('http', 'ws') + '/ws/mic'

    async def send(ws, pcm):
        step = FRAME * 2
        for offset in range(0, len(pcm), step):
            frame = pcm[offset:offset + step]
            await ws.send(frame)
            await asyncio.sleep(len(frame) / 2 / SR / speed)

    silence = b'\x00\x00' * FRAME
    async with websockets.connect(uri, origin=base) as ws:
        await send(ws, first)
        # 再生開始を待つ間も無音を送り続ける。送らないと ATD がターンの終わりを
        # 検出できず、返答が始まらないまま待ち続ける（S18 で実測）。
        played = False
        deadline = time.monotonic() + playback_wait
        while time.monotonic() < deadline:
            if recorder.utterance.is_set():
                played = True
                break
            await ws.send(silence)
            await asyncio.sleep(FRAME / SR / speed)
        if played:
            # 最初の文節の再生が始まったら、その文節が終わる前に B を重ねる。
            # 0.2 秒待つと、短い第一文節（約 1 秒）の終わり際に ATD の TAKEN が
            # 間に合わず、訂正ではなく次の user ターンになる run があった。
            await asyncio.sleep(0.05)
        else:
            for _ in range(int(delay * SR / FRAME)):
                await ws.send(silence)
                await asyncio.sleep(FRAME / SR / speed)
        recorder.add('overlay', started=played, delay=delay)
        await send(ws, second)
        for _ in range(int(post_s * SR / FRAME)):
            await ws.send(silence)
            await asyncio.sleep(FRAME / SR / speed)
        recorder.add('mic_done', seconds=round((len(first) + len(second)) / 2 / SR, 2))


async def run(base, pcm_a, *, scenario, pcm_b=None, speed=1.0, tail=8.0, delay=1.8):
    # 各シナリオを独立させる。前の返答履歴・再生待ちが次の ATD 判定へ漏れないようにする。
    await asyncio.to_thread(clear_session, base)
    await asyncio.sleep(0.2)
    status_before = await wait_for_session(base)
    recorder = GateRecorder()
    stop = asyncio.Event()
    task = asyncio.create_task(player(base, recorder, stop, speed))
    await asyncio.sleep(0.3)
    if scenario in ('correction', 'backchannel') and pcm_b:
        await stream_overlay(base, pcm_a, pcm_b, recorder, speed, delay=delay)
    else:
        await stream_mic(base, pcm_a, recorder, speed)
    await asyncio.sleep(tail)
    stop.set()
    task.cancel()
    status_after = await asyncio.to_thread(http_json, base, '/api/duplex/status')
    replies = [event['text'] for event in recorder.events
               if event['kind'] == 'chat' and event.get('role') == 'assistant'
               and event.get('text')]
    utterances = [event for event in recorder.events if event['kind'] == 'utterance']
    return {'scenario': scenario, 'status_before': status_before, 'status_after': status_after,
            'replies': replies, 'utterances': len(utterances), 'clears': recorder.cleared,
            'events': recorder.events}


def judge(scenario, result, expect=None):
    # 全角数字（５個）も数える。
    text = unicodedata.normalize('NFKC', ''.join(result['replies']))
    if scenario == 'normal':
        ok = bool(result['replies']) and result['utterances'] > 0
        detail = {'replies': len(result['replies']), 'utterances': result['utterances']}
    elif scenario == 'correction':
        # 訂正音声を返答の再生中に重ね、最終応答に新しい数が出ることを合格にする。
        # 短い返答でも再生待ちの間は割り込めるため、clear も合格条件にする。
        pattern = num_regex(expect) if expect else None
        found = bool(pattern and re.search(pattern, text))
        ok = bool(found and result['replies'] and result['clears'] >= 1)
        detail = {'expect': expect, 'found': found, 'clears': result['clears'],
                  'reply': text}
    elif scenario == 'backchannel':
        ok = bool(result['replies']) and result['clears'] == 0
        detail = {'replies': len(result['replies']), 'clears': result['clears']}
    elif scenario == 'silence':
        ok = not result['replies'] and result['utterances'] == 0
        detail = {'replies': len(result['replies']), 'utterances': result['utterances']}
    else:
        raise SystemExit('unknown scenario: %s' % scenario)
    return ok, detail


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--scenario', default='all',
                        choices=['normal', 'correction', 'backchannel', 'silence', 'all'])
    parser.add_argument('--base', default='http://127.0.0.1:17963')
    parser.add_argument('--dir', help='waves/s1 のディレクトリ（scenarios.json がある）')
    parser.add_argument('--a', help='通常応答・訂正の最初の音声')
    parser.add_argument('--b', help='訂正の音声')
    parser.add_argument('--expect', default='5個', help='訂正後に含まれるべき数字')
    parser.add_argument('--backchannel', dest='backchannel')
    parser.add_argument('--speed', type=float, default=1.0)
    parser.add_argument('--tail', type=float, default=8.0)
    parser.add_argument('--post-silence', type=float, default=6.0)
    parser.add_argument('--overlay-delay', type=float, default=1.8,
                        help='再生開始を待てないとき、割り込み音声 B を重ねるまでの無音（秒）')
    parser.add_argument('--backchannel-delay', type=float, default=3.0,
                        help='再生開始を待てないとき、相づちを重ねるまでの無音（秒）')
    parser.add_argument('--out')
    args = parser.parse_args(argv)

    if args.dir:
        root = Path(args.dir).expanduser()
        scenarios = json.loads((root / 'scenarios.json').read_text(encoding='utf-8'))
        first = scenarios[0]
        a = root / first['audio_a']
        b = root / first['audio_b']
        expect = first['n2']
        backchannel = root / 'backchannel.wav'
    else:
        if not args.a:
            raise SystemExit('--a か --dir を指定してください')
        a = Path(args.a).expanduser()
        b = Path(args.b).expanduser() if args.b else None
        expect = args.expect
        backchannel = Path(args.backchannel).expanduser() if args.backchannel else None

    wanted = (['normal', 'correction', 'backchannel', 'silence']
              if args.scenario == 'all' else [args.scenario])
    results, passed = {}, True
    for scenario in wanted:
        if scenario == 'silence':
            pcm_a, pcm_b = b'\x00\x00' * int(SR * args.post_silence), None
        else:
            # ATD が発話の終わり（END）を出せるよう、後ろに無音を足す。
            # 割り込み系は stream_overlay が無音を挟んで B を重ねる。
            pcm_a = load_pcm(a)
            if scenario not in ('correction', 'backchannel'):
                pcm_a += b'\x00\x00' * int(SR * args.post_silence)
            pcm_b = load_pcm(b) if scenario == 'correction' and b else None
            if scenario == 'backchannel':
                if backchannel is None:
                    raise SystemExit('backchannel の wav がありません（--backchannel か --dir）')
                pcm_b = load_pcm(backchannel)
        print('=== %s ===' % scenario, flush=True)
        delay = args.backchannel_delay if scenario == 'backchannel' else args.overlay_delay
        result = asyncio.run(run(args.base, pcm_a, scenario=scenario, pcm_b=pcm_b,
                                 speed=args.speed, tail=args.tail, delay=delay))
        ok, detail = judge(scenario, result, expect)
        passed = passed and ok
        results[scenario] = {'ok': ok, 'detail': detail, 'replies': result['replies'],
                             'utterances': result['utterances'], 'clears': result['clears']}
        print(json.dumps({'scenario': scenario, 'ok': ok, **detail,
                          'replies': result['replies']}, ensure_ascii=False), flush=True)
        if args.out:
            path = Path(args.out)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({'passed': results, 'events': result['events']},
                                       ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps({'passed': passed, 'results': results}, ensure_ascii=False, indent=1))
    return 0 if passed else 1


if __name__ == '__main__':
    sys.exit(main())
