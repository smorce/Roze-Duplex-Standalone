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

    def warmup(self, tail_samples):
        """最初の 1 tick は graph 構築で数秒かかる。常駐開始時に払っておく。"""
        import numpy as np
        started = time.perf_counter()
        self.rows(np.zeros(int(WINDOW_S * SR), dtype='float32'), tail_samples)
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


def serve(model_dir, device):
    import numpy as np

    tower = AudioTower(model_dir, device)
    warm_s = tower.warmup(int(0.48 * SR))
    out = sys.stdout.buffer
    out.write(frame({"ready": True, "hidden": tower.hidden, "device": device,
                     "sample_rate": SR, "warmup_s": round(warm_s, 2)}))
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
        samples = np.frombuffer(pcm, dtype='<i2').astype('float32') / 32768.0
        window = samples[:window_samples]
        started = time.perf_counter()
        try:
            rows = tower.rows(window, tail_samples)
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
    args = ap.parse_args(argv)
    model_dir = os.path.expanduser(args.model)
    if args.wav:
        if not args.out:
            raise SystemExit('--wav には --out が必要です')
        return one_shot(model_dir, args.wav, args.out, args.window, args.device)
    return serve(model_dir, args.device)


if __name__ == '__main__':
    sys.exit(main())
