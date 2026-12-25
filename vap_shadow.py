"""MaAI VAP v3 のシャドー記録。END / EAGER の前後の発話予測を残すだけで、会話の判断には使わない。

speech.cpp 0.20.1 の `speech worker` を常駐させ、A=マイク、B=ロゼの再生音声を 80ms ずつ渡す。
engine から呼ばれる関数は、待たないキューへ積むだけで例外も返さない。位置合わせ・worker との
やり取り・ファイルへの書き込みは、すべて専用スレッドで行う。専用スレッドは logging を使わない。
出力先が詰まると、同じ handler を使う音声処理のログまで待つため。失敗は stats に残す。

時刻の基準は、受け取ったマイクのサンプル数（以下「位置」）。再生音声は、ブラウザの再生通知が
届いた時点の位置から、送った WAV を並べて作る。使い方と制約は docs/vap-shadow.md。
"""
from __future__ import annotations

import base64
import collections
import io
import json
import logging
import queue
import shutil
import subprocess
import threading
import time
import wave
from datetime import datetime
from pathlib import Path

log = logging.getLogger('duplex-engine')

SR = 16000
FRAME = 1280                # 80ms。モデルが 1 回の予測に使う長さ
# 記録の形式。項目の意味を変えたら進める（tools/vap_table.py は同じ番号の記録だけを集計する）。
# 番号の無い記録は、再生音声が不明だった影響の残る予測を「分かっている」と書いていることがある。
FORMAT = 2


def to_track(wav):
    """16-bit mono WAV を 16kHz の int16 配列にする。読めない形式は ValueError など。"""
    import numpy as np
    with wave.open(io.BytesIO(wav)) as source:
        if source.getnchannels() != 1 or source.getsampwidth() != 2:
            raise ValueError('16-bit mono ではない')
        rate = source.getframerate()
        audio = np.frombuffer(source.readframes(source.getnframes()), dtype='<i2')
    if rate == SR or not len(audio):
        return audio
    signal = audio.astype(np.float32)
    if rate > SR:               # 折り返しを防ぐ低域通過（窓付き sinc）
        taps = np.arange(-24, 25)
        cutoff = 0.92 * SR / rate
        kernel = np.sinc(taps * cutoff) * np.hanning(len(taps) + 2)[1:-1]
        signal = np.convolve(signal, kernel / kernel.sum())[24:-24]
    at = np.arange(len(audio) * SR // rate) * (rate / SR)
    signal = np.interp(at, np.arange(len(signal)), signal)
    return np.clip(np.rint(signal), -32768, 32767).astype('<i2')


class VapShadow:
    QUEUE = 1000                # engine からの受け渡し。あふれた分は捨てる
    MAX_BEHIND = 37             # worker がこのフレーム数（約 3 秒）遅れたら、流れを作り直す
    GAP_S = 3.0                 # マイクが止まっていたとみなす時間（高負荷で engine が詰まる分より長く）
    BEFORE_S = 0.64             # 判定の前から残す長さ
    CONTEXT_S = 30.0            # モデルが見る過去の長さ
    WAIT_S = 3.0                # 記録を閉じてから、残りの予測を待つ上限
    VOICES = 32                 # 再生を待つ WAV の保持数
    MAX_RESTARTS = 3

    def __init__(self, command, directory, token):
        self.command = list(command)
        self.path = Path(directory) / (token + '.jsonl')
        self.queue = queue.Queue(maxsize=self.QUEUE)
        # engine 側（音声処理のロックの中）だけが書く。
        self.received = 0           # 受け取ったマイクのサンプル数
        self.now = 0                # いま ATD が判定している chunk の終わりの位置
        self.lost = 0
        self.sound = (0, False, None)   # 再生状態 (変わった位置, 鳴っているか, id)
        # 以下は専用スレッドだけが触る。
        self.arrived = collections.deque()      # 読み取りスレッド → 専用スレッド
        self.seen_sound = self.sound
        self.child = None
        self.stream = 0             # 流れの番号。途切れるたびに進む
        self.base = None            # 流れの先頭の位置（None なら次のマイクで始める）
        self.sent = 0
        self.got = 0
        self.arrivals = {}          # (流れ, 番号) → (フレームの終わりの位置, 届いた時刻, 再生音声の不明)
        self.mic_end = None         # 次に来るはずの位置
        self.mic_at = 0.0
        self.mic_buf = b''
        self.wavs = collections.OrderedDict()
        self.segments = []          # 再生の区間 [開始位置, 終了位置か None, 16kHz 音声か None, id]
        self.voiced_at = None       # 最後に再生音声を渡した位置
        self.unknown_at = None      # 最後に「鳴っているが音声が分からなかった」位置
        # (フレームの終わりの位置, 何秒前まで再生音声が不明だったか, 遅れ, 予測)
        self.frames = collections.deque(maxlen=int(40 * SR / FRAME))
        self.pending = collections.OrderedDict()
        self.starts = 0
        self.written = 0
        self.predictions = 0
        self.streams = 0
        self.errors = 0
        self.last_error = None
        self.stopping = False
        self.thread = threading.Thread(target=self._loop, name='vap-shadow', daemon=True)

    def start(self):
        self.thread.start()

    # ---- engine から呼ぶ（待たない・例外を返さない） ----

    def _put(self, *item):
        try:
            self.queue.put_nowait(item)
        except queue.Full:
            self.lost += 1

    def mic(self, pcm):
        start, self.received = self.received, self.received + len(pcm) // 2
        # 再生状態も一緒に渡す。どれかがあふれて落ちても、次のマイクで正しい状態に戻る。
        self._put('mic', start, pcm, time.monotonic(), self.sound)

    def voice(self, voice, wav):
        """送る音声（base64 の WAV）。鳴り始めの通知が来るまで持っておく。"""
        self._put('voice', voice, wav)

    def playing(self, sounding, voice):
        self.sound = (self.received, bool(sounding), voice)

    def judging(self, buffered):
        """ATD が chunk を判定した。buffered は、受け取ったがまだ判定していないサンプル数。"""
        self.now = self.received - buffered

    def opened(self, rec):
        self._put('opened', id(rec), self.now)

    def closed(self, rec):
        self._put('closed', id(rec), self.now, dict(rec), time.monotonic())

    def stats(self):
        return {'written': self.written, 'predictions': self.predictions, 'streams': self.streams,
                'starts': self.starts, 'lost': self.lost, 'errors': self.errors,
                'last_error': self.last_error}

    def close(self):
        self.stopping = True
        self._put('stop')
        if self.thread.is_alive():
            self.thread.join(timeout=3)
        child = self.child
        if child is None:
            return
        try:
            child.kill()            # 記録だけなので、処理中の予測は待たない
            child.wait(timeout=3)
        except Exception:  # noqa: BLE001
            pass

    # ---- 専用スレッド ----

    def _loop(self):
        while not self.stopping:
            try:
                item = self.queue.get(timeout=0.1)
            except queue.Empty:
                item = None
            try:
                self._drain()
                if item is not None:
                    getattr(self, '_on_' + item[0])(*item[1:])
                self._write_ready()
            except Exception as exc:  # noqa: BLE001  記録の失敗で会話を止めない
                self.errors += 1
                self.last_error = '%s: %s' % (type(exc).__name__, exc)
                self.base = None

    def _on_stop(self):
        pass

    def _on_voice(self, voice, wav):
        self.wavs[voice] = wav
        while len(self.wavs) > self.VOICES:
            self.wavs.popitem(last=False)

    def _sound(self, pos, sounding, voice):
        active = self.segments[-1] if self.segments and self.segments[-1][1] is None else None
        if active is not None:
            if sounding and voice is not None and voice == active[3]:
                return                  # 同じ音声の通知の繰り返し
            active[1] = pos
        if not sounding:
            return
        track = None                    # None は「鳴っているが中身が分からない」
        wav = self.wavs.pop(voice, None)
        if wav is not None:
            try:
                track = to_track(base64.b64decode(wav))
            except Exception:  # noqa: BLE001  どんな壊れ方でも「不明」にする
                pass
        self.segments.append([pos, None, track, voice])

    def _on_mic(self, start, pcm, at, sound):
        if sound is not self.seen_sound:
            self.seen_sound = sound
            self._sound(*sound)
        stalled = self.mic_end is not None and at - self.mic_at > len(pcm) / 2 / SR + self.GAP_S
        if stalled:
            # 位置と実時間がずれた。鳴っている途中の音声は、どこまで進んだか分からない。
            for segment in self.segments:
                if segment[1] is None:
                    segment[2] = None
        if stalled or start != self.mic_end:
            self._end_stream()
        self.mic_end, self.mic_at = start + len(pcm) // 2, at
        if self.sent - self.got > self.MAX_BEHIND:
            self._end_stream('cancel')
        if self.base is None and not self._begin_stream(start):
            return
        self.mic_buf += pcm
        while len(self.mic_buf) >= FRAME * 2:
            frame, self.mic_buf = self.mic_buf[:FRAME * 2], self.mic_buf[FRAME * 2:]
            pos = self.base + self.sent * FRAME
            if self._tainted() and not self._unknown_in(pos):
                # 不明な音声の影響はモデルに残り、時間では消えない。初期状態から聞かせ直す。
                rest = self.mic_buf
                self._end_stream()
                if not self._begin_stream(pos):
                    return
                self.mic_buf = rest
            pair = self._interleave(frame, pos)
            self.arrivals[(self.stream, self.sent)] = (pos + FRAME, at, self._unknown_ago(pos + FRAME))
            self._tell({'type': 'chunk', 'id': str(self.stream), 'seq': self.sent,
                        'pcm': base64.b64encode(pair).decode('ascii')})
            self.sent += 1

    def _interleave(self, frame, pos):
        import numpy as np
        pair = np.zeros((FRAME, 2), dtype='<i2')
        pair[:, 0] = np.frombuffer(frame, dtype='<i2')
        for start, end, track, _ in self.segments:
            left = max(start, pos)
            right = min(pos + FRAME, end if end is not None else pos + FRAME)
            if track is None:
                if left < right:
                    self.unknown_at = right
                continue
            right = min(right, start + len(track))
            if left < right:
                pair[left - pos:right - pos, 1] = track[left - start:right - start]
                self.voiced_at = right
        self.segments = [s for s in self.segments if s[1] is None or s[1] > pos + FRAME]
        return pair.tobytes()

    def _tainted(self):
        """いまの流れに、再生音声が不明なフレームを渡したか。"""
        return self.unknown_at is not None and self.unknown_at > self.base

    def _unknown_in(self, pos):
        """pos からの 1 フレームに、不明な再生が重なるか。"""
        return any(track is None and start < pos + FRAME and (end is None or end > pos)
                   for start, end, track, _ in self.segments)

    def _unknown_ago(self, end):
        """end までを聞いた予測で、何秒前まで再生音声が不明だったか。いまの流れになければ None。"""
        return round(max(0, end - self.unknown_at) / SR, 2) if self._tainted() else None

    def _begin_stream(self, pos):
        if self.child is None and not self._spawn():
            return False
        self.stream += 1
        self.streams += 1
        self.base, self.sent, self.got, self.mic_buf = pos, 0, 0, b''
        self._tell({'type': 'turn_taking', 'id': str(self.stream), 'sample_rate': SR})
        return True

    def _end_stream(self, how='hang_up'):
        if self.base is not None and self.child is not None:
            self._tell({'type': how, 'id': str(self.stream)})
        self.base = None
        self.sent = self.got = 0

    def _spawn(self):
        """常駐 worker を起こす。落ちたら 3 回まで起こし直し、以後は記録なしで続ける。"""
        if self.stopping or self.starts > self.MAX_RESTARTS:
            return False
        self.starts += 1
        self.child = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      stderr=subprocess.DEVNULL)
        try:                            # 遅れの上限までの音声を、書き込みで待たずに渡せる大きさ
            import fcntl
            fcntl.fcntl(self.child.stdin, 1031, 1 << 20)        # F_SETPIPE_SZ
        except (ImportError, OSError):
            pass
        threading.Thread(target=self._read, args=(self.child,), name='vap-read',
                         daemon=True).start()
        return True

    def _tell(self, message):
        try:
            self.child.stdin.write(json.dumps(message).encode('ascii') + b'\n')
            self.child.stdin.flush()
        except (OSError, ValueError):
            self._gone(self.child)
            raise

    def _read(self, child):
        for line in child.stdout:
            try:
                self.arrived.append((child, time.monotonic(), json.loads(line)))
            except ValueError:
                continue
        self.arrived.append((child, time.monotonic(), None))

    def _gone(self, child):
        if child is self.child:
            self.child = None
            self.base = None
            self.sent = self.got = 0
            self.arrivals.clear()
            self.last_error = 'worker stopped'

    def _drain(self):
        while self.arrived:
            child, at, message = self.arrived.popleft()
            if message is None:
                self._gone(child)
            elif message.get('type') == 'prediction':
                key = (int(message['id']), message['seq'])
                pos, heard, unknown = self.arrivals.pop(key, (None, None, None))
                if pos is None:
                    continue
                if key[0] == self.stream:
                    self.got = key[1] + 1
                self.predictions += 1
                self.frames.append((pos, unknown, round((at - heard) * 1000), message['frame']))
            elif message.get('type') in ('error', 'fatal'):
                self.errors += 1
                self.last_error = str((message.get('error') or {}).get('message'))[:200]
                if message.get('id') == str(self.stream):
                    self.base = None

    # ---- 記録 ----

    def _on_opened(self, key, pos):
        def ago(at):
            seconds = None if at is None else max(0.0, (pos - at) / SR)
            return None if seconds is None or seconds > self.CONTEXT_S else round(seconds, 2)
        self.pending[key] = {
            'pos': pos, 'time': datetime.now().isoformat(' ', 'milliseconds'),
            'playback_ago_s': ago(self.voiced_at),
            'context_s': (0.0 if self.base is None
                          else round(min(self.CONTEXT_S, (pos - self.base) / SR), 2)),
            'closed': None}
        while len(self.pending) > 64:
            self.pending.popitem(last=False)

    def _on_closed(self, key, pos, rec, at):
        if key in self.pending:
            self.pending[key]['closed'] = (pos, rec, at)

    def _write_ready(self):
        newest = self.frames[-1][0] if self.frames else -1
        for key, item in list(self.pending.items()):
            if item['closed'] is None:
                continue
            end, rec, at = item['closed']
            if newest <= end - FRAME and time.monotonic() - at < self.WAIT_S:
                continue
            del self.pending[key]
            self._write(item, end, rec)

    def _write(self, item, end, rec):
        pos = item['pos']
        frames = [{'ms': round((at - pos) * 1000 / SR), 'lag_ms': lag,
                   'playback_unknown_ago_s': unknown,
                   **{name: frame[name] for name in ('vad', 'p_now', 'p_future', 'p_bins')}}
                  for at, unknown, lag, frame in self.frames
                  if pos - self.BEFORE_S * SR < at <= end]
        row = {'time': item['time'], **rec, 'format': FORMAT,
               **{name: item[name] for name in ('playback_ago_s', 'context_s')},
               'frames': frames}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, 'a', encoding='utf-8') as out:
            out.write(json.dumps(row, ensure_ascii=False) + '\n')
        self.written += 1


def open_shadow(config, resolve, directory, token):
    """設定から作って始める。無効、または実行ファイル・モデルが無ければ None（従来どおり動く）。"""
    if not config.get('vap_shadow_enabled', False):
        return None
    binary, model = resolve(config.get('vap_binary')), resolve(config.get('vap_model'))
    for path in (binary, model):
        if not path or not Path(path).is_file():
            log.warning('VAP のシャドー記録を使いません（ファイルがありません: %s）', path)
            return None
    command = [binary, 'worker', model, '--device', 'cpu',
               '--threads', str(int(config.get('vap_threads', 2)))]
    if shutil.which('nice'):            # 音声の合成・認識より後に回す
        command = ['nice', '-n', '10'] + command
    shadow = VapShadow(command, directory, token)
    shadow.start()
    log.info('VAP shadow recording to %s', shadow.path)
    return shadow
