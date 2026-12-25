"""VAP のシャドー記録から、END / EAGER の後に話し続けたかと予測を突き合わせた表を出す。

    python tools/vap_table.py .runtime/vap-log/*.jsonl

見方は docs/vap-shadow.md。会話の文面は記録にも出力にも含まれない。
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from duplex_engine import CHUNK_S, shadow_result  # noqa: E402
from vap_shadow import FORMAT  # noqa: E402

MIN_TRIALS = 5          # これ未満は値を出さず「不足」と書く
FRAME_MS = 80
CHUNK_MS = round(CHUNK_S * 1000)
SPOTS = tuple(n * CHUNK_MS for n in range(4))       # 予測を見る時点（判定から、猶予 1〜3 chunk まで）
THRESHOLDS = (0.1, 0.2, 0.3, 0.5)
# ユーザー（A）の値。どれも大きいほど「話し続ける」側。
MEASURES = (
    ('p_now', lambda f: f['p_now'][0]),
    ('p_future', lambda f: f['p_future'][0]),
    ('0〜240ms', lambda f: f['p_bins'][0][0]),
    ('240〜720ms', lambda f: f['p_bins'][0][1]),
    ('720〜1440ms', lambda f: f['p_bins'][0][2]),
    ('1440〜2400ms', lambda f: f['p_bins'][0][3]),
)


def load(paths):
    rows, broken = [], 0
    for path in paths:
        with open(path, encoding='utf-8', errors='replace') as lines:
            for line in lines:
                try:
                    row = json.loads(line)
                    row['frames'], row['outcome'], row['event'], row['kind']  # 欠けた行は使わない
                    rows.append(row)
                except (ValueError, KeyError, TypeError):
                    broken += 1
    return rows, broken


def frame_at(row, ms):
    """判定から ms 後までに聞いた音声での、最後の予測。その 80ms に予測が無ければ None。"""
    found = [f for f in row['frames'] if ms - FRAME_MS < f['ms'] <= ms]
    return found[-1] if found else None


def known_at(row, ms):
    """frame_at のうち、モデルが聞き始めてからの再生音声が、すべて分かっているものだけ。"""
    frame = frame_at(row, ms)
    return frame if frame and frame.get('playback_unknown_ago_s', 0) is None else None


def usable(row):
    """表に使えるか。使えなければ理由を返す。"""
    if row.get('format') != FORMAT:
        return '旧形式・形式不明'
    if row['outcome'] not in ('resumed', 'committed'):
        return '話し続けたか不明'
    if frame_at(row, 0) is None:
        return '判定時の予測なし'
    if not any(known_at(row, ms) for ms in SPOTS):
        return '再生音声が不明'
    return None


def auc(high, low):
    """high の値が low の値より大きい割合（同じ値は半分）。0.5 は区別できない、1.0 は完全に区別。"""
    wins = sum((a > b) + (a == b) / 2 for a in high for b in low)
    return wins / (len(high) * len(low))


def separation(rows, ms):
    out = ['| 種別 | イベント | 予測 | 話し続けた 中央値 | 終わっていた 中央値 | AUC |',
           '|---|---|---|---:|---:|---:|']
    groups = defaultdict(list)
    for row in rows:
        frame = known_at(row, ms)
        # ms より前に再開・確定した記録では、もう予測する必要がない。
        if frame is not None and row['waited'] * CHUNK_MS > ms:
            groups[(row['kind'], row['event'])].append((row['outcome'] == 'resumed', frame))
    for (kind, event), items in sorted(groups.items()):
        for name, value in MEASURES:
            on = [value(f) for resumed, f in items if resumed]
            off = [value(f) for resumed, f in items if not resumed]
            cell = ['%.2f (%d)' % (median(v), len(v)) if len(v) >= MIN_TRIALS
                    else '不足 (%d)' % len(v) for v in (on, off)]
            score = '%.2f' % auc(on, off) if min(len(on), len(off)) >= MIN_TRIALS else '不足'
            out.append('| %s | %s | %s | %s | %s | %s |' % (kind, event, name, *cell, score))
    return '\n'.join(out) + '\n'


def shortening(rows, grace, value):
    """grace chunk の時点で予測がしきい値未満なら確定していた場合。実際の猶予は変えていない。"""
    out = ['| 種別 | しきい値 | 短縮する件数 | うち誤END | 短縮時の誤END率 | 見送って待つ件数 |',
           '|---|---:|---:|---:|---:|---:|']
    kinds = defaultdict(list)
    for row in rows:
        frame = known_at(row, grace * CHUNK_MS)
        result, _ = shadow_result(row, grace)
        if row['event'] == 'end' and frame is not None and result in ('early', 'false_end'):
            kinds[row['kind']].append((value(frame), result == 'false_end'))
    for kind, items in sorted(kinds.items()):
        for threshold in (*THRESHOLDS, None):
            cut = [wrong for p, wrong in items if threshold is None or p < threshold]
            rate = ('不足' if len(cut) < MIN_TRIALS
                    else '%.0f%% (%d/%d)' % (100 * sum(cut) / len(cut), sum(cut), len(cut)))
            out.append('| %s | %s | %d | %d | %s | %d |' % (
                kind, '予測を使わない' if threshold is None else '%.1f未満' % threshold,
                len(cut), sum(cut), rate, len(items) - len(cut)))
    return '\n'.join(out) + '\n'


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('logs', nargs='+')
    args = parser.parse_args(argv)
    rows, broken = load(args.logs)
    left = defaultdict(int)
    good = []
    for row in rows:
        reason = usable(row)
        if reason:
            left[reason] += 1
        else:
            good.append(row)
    print('記録 %d 件 / 集計 %d 件 / 対象外: %s%s' % (
        len(rows), len(good), ', '.join('%s %d' % kv for kv in sorted(left.items())) or 'なし',
        ' / 読めない行 %d' % broken if broken else ''))
    short = sum(row.get('context_s', 0) < 5 for row in good)
    if short:
        print('うち、記録開始から 5 秒未満の判定 %d 件（モデルの文脈が短い）' % short)
    lags = sorted(f['lag_ms'] for row in rows if row.get('format') == FORMAT
                  for f in row['frames'])
    if lags:
        print('音声が届いてから予測が出るまで: 中央値 %dms / p95 %dms / 最大 %dms（%d フレーム）' % (
            median(lags), lags[int(len(lags) * 0.95)], lags[-1], len(lags)))
    for ms in (0, CHUNK_MS, 2 * CHUNK_MS):
        print('\n### 判定から %dms 後の予測（ユーザー側）\n' % ms)
        unknown = sum(frame_at(row, ms) is not None and known_at(row, ms) is None for row in good)
        if unknown:
            print('この時点の再生音声が不明で外した予測 %d 件\n' % unknown)
        print(separation(good, ms))
    for grace in (1, 2, 3):
        for name, value in (MEASURES[0], MEASURES[3]):
            print('\n### 猶予 %d chunk で確定していた場合（%s）\n' % (grace, name))
            print(shortening(good, grace, value))
    return 0


if __name__ == '__main__':
    sys.exit(main())
