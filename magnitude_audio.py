"""Magnitude 経路の音声 sidecar（Gemma 4 の音声塔だけを常駐させる）。

duplex_engine.py の `MagnitudeSession` から、480ms tick ごとに
「5.76s 窓の音声」と「今回の tick の音声」を渡され、
今回ぶんの音声 soft token 行（`[rows, 2560]` F32）を返す。
計算内容は現行 engine の `GemmaSession.append_audio` と同じ
（mel → 音声塔 → `embed_audio` 射影 → 末尾 rows 行）。

標準入出力のフレームで話す（1 プロセス 1 接続、常駐）。

  request  = u32 json_len | json {"window": N, "tail": M} | int16 window | int16 tail
  response = u32 json_len | json {"rows": R, "hidden": H, "ms": t} | f32 R*H
  起動時   = u32 json_len | json {"ready": true, "hidden": H, "device": "cuda"}

`--wav` を付けると、1 回だけ wav 全体の行をファイルへ書いて終わる（数値一致の確認用）。

usage:
  python magnitude_audio.py --model DIR [--device cuda]
  python magnitude_audio.py --model DIR --wav FILE --out FILE [--window 5.76]
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time
import wave

SR = 16000
WINDOW_S = 5.76
WINDOW_BYTES = int(WINDOW_S * SR) * 2


def read_wav_pcm(path):
    """16bit PCM の wav を 16kHz mono float32 で返す（リサンプルは線形）。"""
    import numpy as np

    with wave.open(str(path), 'rb') as handle:
        channels = handle.getnchannels()
        width = handle.getsampwidth()
        rate = handle.getframerate()
        frames = handle.readframes(handle.getnframes())
    if width != 2:
        raise SystemExit('%s: 16bit PCM だけに対応しています（%d bit）' % (path, width * 8))
    pcm = np.frombuffer(frames, dtype='<i2').astype('float32') / 32768.0
    if channels > 1:
        pcm = pcm.reshape(-1, channels).mean(axis=1)
    if rate != SR:
        count = int(round(len(pcm) * SR / rate))
        source = np.linspace(0.0, len(pcm) - 1.0, count)
        pcm = np.interp(source, np.arange(len(pcm)), pcm).astype('float32')
    return pcm


def stream_start(rows_total, base, chunk=12, hop=160):
    """チャンクキャッシュの計算開始点を決める。

    戻り値は `(start_frame, mel_frame, frame_base)`。`mel_frame` は 4 の倍数
    （mel のフレーム f がチャンクフレーム f/4 に当たる）で、`frame_base` は
    そこから作ったサブサンプル列の先頭が当たるチャンクフレーム。
    `base` は窓の先頭サンプル（窓の先頭起点）。窓より前の音声は読めない。
    """
    start_frame = max(0, rows_total - 4 * chunk)
    base_frame = base // (4 * hop)
    if start_frame == 0:
        return 0, 0, 0
    mel_frame = 4 * start_frame - 12
    if mel_frame < 4 * base_frame:
        mel_frame = 4 * base_frame
    return start_frame, mel_frame, mel_frame // 4


def rows_for_mask(mask_row):
    """mel のマスクから soft token 行数を出す（現行 engine の `_n_soft` と同じ）。"""
    m = [int(v) for v in mask_row]
    for _ in range(2):
        m = m[::2][:(len(m) + 2 - 3) // 2 + 1]
    return sum(m)


class AudioTower:
    """Gemma 4 の音声塔＋`embed_audio` 射影。"""

    def __init__(self, model_dir, device='cuda'):
        import torch
        from transformers import AutoConfig, AutoProcessor
        from transformers.models.gemma4.modeling_gemma4 import (
            Gemma4AudioModel,
            Gemma4MultimodalEmbedder,
        )

        self.torch = torch
        self.device = device
        self.config = AutoConfig.from_pretrained(model_dir, local_files_only=True)
        self.hidden = int(self.config.text_config.hidden_size)
        self.processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
        self.extractor = self.processor.feature_extractor
        self.tower = Gemma4AudioModel.from_pretrained(
            model_dir, local_files_only=True, dtype=torch.float32).eval().to(device)
        self.embedder = Gemma4MultimodalEmbedder(
            self.config.audio_config, self.config.text_config).eval().to(device)
        self._load_embedder(model_dir)

    def _load_embedder(self, model_dir):
        from safetensors import safe_open

        prefix = 'model.embed_audio.'
        state = {}
        path = os.path.join(model_dir, 'model.safetensors')
        with safe_open(path, framework='pt', device='cpu') as handle:
            for key in handle.keys():
                if key.startswith(prefix):
                    state[key[len(prefix):]] = handle.get_tensor(key)
        self.embedder.load_state_dict(state)
        self.embedder.to(self.device)

    def _layer_stack(self, x, prefix, mask, position):
        """全層を 1 回ずつ通し、最後の層の出力と各層のキャッシュを返す。

        `prefix` は前 tick の各層の出力（1 チャンク）で、層 `l` の入力の先頭
        12 フレームに差し込む。これで全層の入力窓を同じ 4 チャンクに保てる。
        `prefix` が None のとき（ターン先頭で助走が取れないとき）は差し込まない。
        """
        import torch

        cache = []
        for index, layer in enumerate(self.tower.layers):
            if index and prefix is not None:
                x = torch.cat([prefix[index - 1][None], x[:, self.CHUNK:]], dim=1)
            x = layer(x, attention_mask=mask, position_embeddings=position)
            cache.append(x[0, self.CHUNK:2 * self.CHUNK].clone())
        return x, tuple(cache)

    def _stack(self, x, prefix, mask, position):
        import torch

        # grad の有無も torch.compile のガードなので、常に no_grad で通す。
        compiled = getattr(self, '_compiled_stack', None)
        with torch.no_grad():
            if compiled is not None and prefix is not None and x.shape[1] == 4 * self.CHUNK:
                return compiled(x, prefix, mask, position)
            return self._layer_stack(x, prefix, mask, position)

    def _compile_stack(self):
        """定常形（4 チャンク＝48 フレーム）の層を通しで焼く。

        1 tick の層は小さいので、eager ではカーネル起動だけで 20ms 超かかる。
        形を固定して 1 グラフにすると 5ms 前後になる。焼けない環境では
        eager のまま動く（速くないだけ）。
        """
        import torch

        os.environ.setdefault('TORCHINDUCTOR_CACHE_DIR',
                              os.path.expanduser('~/.cache/roze-duplex-inductor'))
        try:
            self._compiled_stack = torch.compile(self._layer_stack, dynamic=False)
            x = torch.zeros(1, 4 * self.CHUNK, int(self.tower.config.hidden_size),
                            device=self.device)
            prefix = torch.zeros(len(self.tower.layers), self.CHUNK,
                                 int(self.tower.config.hidden_size), device=self.device)
            mask = self._blocked_mask(4 * self.CHUNK)
            with torch.no_grad():
                self._compiled_stack(x, prefix, mask, self.tower.rel_pos_enc(x))
            return True
        except Exception:  # noqa: BLE001  焼けなくても常駐は続ける
            self._compiled_stack = None
            return False

    def warmup(self, tail_samples):
        """最初の 1 tick は graph 構築で数秒かかる。常駐開始時に払っておく。

        窓を作り直す経路とチャンクキャッシュ経路の両方を通す（入力の長さごとに
        グラフが違うので、窓の長さを 1 tick から 5.76s まで順に作る）。
        窓の長さを飛ばすと、ターン開始（または訂正）でその長さの最初の 1 回に
        0.5〜1.0 秒かかり、mic のフレームが落ちる（S18 のゲートで実測）。
        """
        import numpy as np
        started = time.perf_counter()
        tick = int(0.48 * SR)
        for step in range(1, int(round(WINDOW_S * SR / tick)) + 1):
            self.rows(np.zeros(step * tick, dtype='float32'), tail_samples)
        silence = np.zeros(tick, dtype='<i2').tobytes()
        self.stream_reset()
        window = b''
        # 窓が 5.76s まで育つまでの 12 tick を通す（mel の長さが tick ごとに
        # 変わるので、5 tick だけでは 3.36s〜5.76s の形が冷えたままになる）。
        for _ in range(int(round(WINDOW_S * SR / tick))):
            window = (window + silence)[-WINDOW_BYTES:]
            self.stream_rows(window, tick)
        self.stream_reset()
        self._compile_stack()
        return time.perf_counter() - started

    def rows(self, window, tail_samples):
        """窓の音声から、末尾 `tail_samples` ぶんの行を返す（`[rows, hidden]` F32）。"""
        import numpy as np

        torch = self.torch
        features = self.extractor([window], sampling_rate=SR, return_tensors='pt')
        tail_features = self.extractor([window[-tail_samples:]], sampling_rate=SR,
                                       return_tensors='pt')
        n = rows_for_mask(tail_features['input_features_mask'][0])
        if n <= 0:
            return np.zeros((0, self.hidden), dtype='float32')
        with torch.no_grad():
            out = self.tower(features['input_features'].to(self.device),
                             features['input_features_mask'].to(self.device),
                             return_dict=True)
            soft = self.embedder(inputs_embeds=out.last_hidden_state)
            mask = out.attention_mask
        soft = soft[mask][-n:]
        return soft.float().contiguous().cpu().numpy()

    # ---- チャンクキャッシュ（`rows` と同じ行を、計算量 1/3 で） ----
    #
    # 音声塔は 12 フレーム（0.48s）チャンクの局所注意で、各クエリは直前 12
    # フレームまでを読む。新しいチャンクは、各層で 1 チャンク前の出力があれば
    # 計算できる。ただし直前チャンクの末尾 1 フレームは、その時点で次の音声が
    # まだ無いため短縮された値なので、毎 tick 直前チャンクごと作り直す
    # （4 チャンク＝48 フレームを入力し、最後の 1 チャンクの行だけ返す）。
    # 5.76s 窓を作り直す代わりに 48 フレームを計算する。

    CHUNK = 12           # 1 チャンク = 12 行 = 480ms
    HOP = 160            # mel のフレーム長（10ms）
    TICK = 7680          # 480ms = 12 チャンクフレーム

    def stream_reset(self):
        """ターンが変わった（音声履歴が切れた）。キャッシュを捨てる。"""
        self._stream_cache = None
        self._stream_rows = 0        # 符号化済みのチャンクフレーム数
        self._stream_base = 0        # 窓の先頭サンプル（窓の先頭起点）
        self._stream_window = b''

    def _blocked_mask(self, length):
        """長さ `length` の入力に対する、モデルと同じ 5 次元ブロックマスク。"""
        cache = self.__dict__.setdefault('_masks', {})
        if length not in cache:
            import torch
            from transformers.masking_utils import create_bidirectional_mask
            from transformers.models.gemma4.modeling_gemma4 import (
                sliding_window_mask_function,
            )

            config = self.tower.config
            probe = torch.zeros(1, length, int(config.hidden_size), device=self.device)
            mask = create_bidirectional_mask(
                config=config, inputs_embeds=probe, attention_mask=None,
                and_mask_function=sliding_window_mask_function(
                    (int(config.attention_context_left) - 1,
                     int(config.attention_context_right))),
                allow_is_bidirectional_skip=False)
            cache[length] = self.tower._convert_4d_mask_to_blocked_5d(mask)
        return cache[length]

    def _mel_from(self, start_sample):
        """`start_sample`（`_stream_pcm` の先頭起点）以降の mel と有効フレーム。"""
        import numpy as np

        segment = np.ascontiguousarray(self._stream_pcm[start_sample:])
        valid = np.ones(len(segment), dtype=np.int32)
        mel, mask = self.extractor._extract_spectrogram(segment, valid)
        return mel.astype('float32'), mask.astype('float32')

    def _subsample(self, mel, valid):
        import torch

        feats = torch.from_numpy(mel).unsqueeze(0).to(self.device)
        mask = torch.from_numpy(valid).bool().unsqueeze(0).to(self.device)
        with torch.no_grad():
            return self.tower.subsample_conv_projection(feats, mask)

    def stream_rows(self, window, tail_samples):
        """直前の窓の続きを 1 tick 受け取り、その tick ぶんの行だけを計算する。

        窓が前回の続きでない（ターンが変わった）ときは状態を捨て、受け取った
        窓だけで計算し直す。戻り値は `rows` と同じ（末尾 `tail` の行）。
        """
        import numpy as np
        import torch

        window = bytes(window)
        tail_bytes = int(tail_samples) * 2
        expected = (self._stream_window + window[-tail_bytes:])[-WINDOW_BYTES:]
        continuous = bool(self._stream_window) and window == expected
        if not continuous:
            self.stream_reset()
            total = len(window) // 2
            base = 0
        else:
            total = self._stream_base + len(self._stream_window) // 2 + int(tail_samples)
            base = total - len(window) // 2
        self._stream_window = window
        self._stream_base = base
        self._stream_pcm = (np.frombuffer(window, dtype='<i2').astype('float32') / 32768.0)

        tail = np.ascontiguousarray(self._stream_pcm[-int(tail_samples):])
        tail_features = self.extractor([tail], sampling_rate=SR, return_tensors='pt')
        want = rows_for_mask(tail_features['input_features_mask'][0])
        if want <= 0:
            return np.zeros((0, self.hidden), dtype='float32')

        rows_total = total // self.TICK * self.CHUNK
        new_frames = rows_total - self._stream_rows
        if new_frames <= 0 or (self._stream_rows and new_frames != self.CHUNK):
            # 480ms 以外の tick（製品経路では起きない）は窓から作り直す。
            self.stream_reset()
            return self.rows(self._stream_pcm, int(tail_samples))

        start_frame, mel_frame, frame_base = stream_start(rows_total, base, self.CHUNK,
                                                          self.HOP)
        mel, valid = self._mel_from(mel_frame * self.HOP - base)
        feats, _ = self._subsample(mel, valid)
        begin = start_frame - frame_base
        if begin < 0 or (start_frame > 0 and begin < 2):
            self.stream_reset()
            return self.rows(self._stream_pcm, int(tail_samples))
        # 切り出しは先頭次元の stride が元のまま残る（大きさ 1 なので
        # contiguous 扱い）。焼いたグラフの stride ガードを外さないよう、
        # 標準の stride を持つテンソルへ写してから渡す。
        take = feats[:, begin:begin + rows_total - start_frame]
        if take.stride(0) != take.shape[1] * take.shape[2]:
            take = torch.empty(take.shape, device=take.device,
                               dtype=take.dtype).copy_(take)

        # 前 tick の各層の出力（1 チャンク）を、層ごとの入力の先頭に差し込む。
        prefix = None
        if start_frame > 0 and self._stream_cache:
            cached = list(self._stream_cache)
            if len(cached) == len(self.tower.layers) and all(
                    entry.shape[0] == self.CHUNK for entry in cached):
                prefix = torch.stack(cached)
        y, cache = self._stack(take, prefix, self._blocked_mask(take.shape[1]),
                               self.tower.rel_pos_enc(take))

        self._stream_cache = cache
        self._stream_rows = rows_total
        with torch.no_grad():
            projected = self.tower.output_proj(y[:, -self.CHUNK:])
            soft = self.embedder(inputs_embeds=projected)
        return soft[0, -want:].float().contiguous().cpu().numpy()


def serve(model_dir, device, cached=True):
    import numpy as np

    tower = AudioTower(model_dir, device)
    tower.stream_reset()
    warm_s = tower.warmup(int(0.48 * SR))
    out = sys.stdout.buffer
    out.write(frame({"ready": True, "hidden": tower.hidden, "device": device,
                     "sample_rate": SR, "warmup_s": round(warm_s, 2), "cached": cached,
                     "compiled": getattr(tower, '_compiled_stack', None) is not None}))
    out.flush()
    while True:
        header = _read_exact(sys.stdin.buffer, 4)
        if header is None:
            return 0
        (length,) = struct.unpack('<I', header)
        request = json.loads(_read_exact(sys.stdin.buffer, length).decode('utf-8'))
        window_samples = int(request['window'])
        tail_samples = int(request['tail'])
        pcm = _read_exact(sys.stdin.buffer, (window_samples + tail_samples) * 2)
        if pcm is None:
            return 0
        window_bytes = pcm[:window_samples * 2]
        started = time.perf_counter()
        try:
            if cached:
                rows = tower.stream_rows(window_bytes, tail_samples)
            else:
                samples = np.frombuffer(window_bytes, dtype='<i2').astype('float32') / 32768.0
                rows = tower.rows(samples, tail_samples)
        except Exception as exc:  # noqa: BLE001  1 回の失敗で常駐を止めない
            out.write(frame({"error": '%s: %s' % (type(exc).__name__, exc)}))
            out.flush()
            continue
        payload = rows.astype('<f4').tobytes()
        out.write(frame({"rows": int(rows.shape[0]), "hidden": int(rows.shape[1]),
                         "ms": round((time.perf_counter() - started) * 1000, 2)}))
        out.write(payload)
        out.flush()


def frame(payload):
    data = json.dumps(payload, ensure_ascii=False).encode('utf-8')
    return struct.pack('<I', len(data)) + data


def _read_exact(stream, count):
    buf = b''
    while len(buf) < count:
        chunk = stream.read(count - len(buf))
        if not chunk:
            return None
        buf += chunk
    return buf


def one_shot(model_dir, wav, out_path, window_s, device):
    import numpy as np

    tower = AudioTower(model_dir, device)
    pcm = read_wav_pcm(wav)
    keep = int(round(window_s * SR))
    if len(pcm) > keep:
        pcm = pcm[-keep:]
    rows = tower.rows(pcm, len(pcm))
    rows.astype('<f4').tofile(out_path)
    print(json.dumps({"wav": str(wav), "seconds": len(pcm) / SR, "rows": int(rows.shape[0]),
                      "hidden": int(rows.shape[1]), "bytes": int(rows.size * 4),
                      "finite": bool(np.isfinite(rows).all())}, ensure_ascii=False))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--wav')
    ap.add_argument('--out')
    ap.add_argument('--window', type=float, default=WINDOW_S)
    ap.add_argument('--full-window', action='store_true',
                    help='tick ごとに 5.76s 窓を全部計算し直す（S16 までと同じ経路）')
    args = ap.parse_args(argv)
    model_dir = os.path.expanduser(args.model)
    if args.wav:
        if not args.out:
            raise SystemExit('--wav には --out が必要です')
        return one_shot(model_dir, args.wav, args.out, args.window, args.device)
    cached = not (args.full_window or os.environ.get('MAGNITUDE_AUDIO_FULL_WINDOW') == '1')
    return serve(model_dir, args.device, cached=cached)


if __name__ == '__main__':
    sys.exit(main())
