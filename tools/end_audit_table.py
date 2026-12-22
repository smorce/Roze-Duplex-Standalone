"""engine ログから、EAGER / END の誤判定率（grace 内の発話再開）を区間ごとの表にする。

`end audit` 行（確信度つき）があればそれを使う。無い古いログは `atd <event> chunk=N mode=M`
行から、イベント種別・発話長・直前 EAGER の有無だけで集計する（確信度・音量は「不足」）。

確信度つきの行にシャドー項目（waited / next）があれば、仮 grace を 1〜3 chunk とした場合と
エンジンの規則（shadow_grace）の場合の、短縮時の誤END率と短縮できた時間も出す。p2 が無い行は「不足」。

    python tools/end_audit_table.py /tmp/roze-bench/*engine*.log
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from duplex_engine import CHUNK_S, shadow_grace, shadow_result  # noqa: E402

ATD = re.compile(r'INFO atd <\|(\w+)\|> chunk=(\d+) mode=(\w+)')
AUDIT = re.compile(r'INFO end audit (.*)$')
# 旧ログの区切り。接続・セッション・テキスト入力・例外ではエンジンがリセットされる。
# 旧ログには無音 chunk の atd 行が出ないので、chunk 番号が戻ったように見えないリセットもある。
BOUNDARY = ('INFO server connected', 'INFO session received', 'INFO text turn committed',
            'generation pump failed; resetting the turn',
            'message handling failed; resetting the turn')
COLLECT_START = 'INFO barge-in: '
COLLECT_END = 'INFO correction collected '
TURN_COMMIT = 'INFO turn committed '
SHORT = {'user_turn_end': 'end', 'user_turn_end_eager': 'eager'}
RESUME = ('user_turn_taken', 'user_turn_resumed')
DECIDED = ('resumed', 'expired', 'committed')   # 再開の有無が確定した記録だけ誤END率の分母に入れる
MIN_TRIALS = 5      # これ未満の区間は率を出さず「不足」と書く


def legacy_items(lines):
    """旧ログを (種類, 値) の列にする。atd 行・収集の開始 / 終了・確定・境界だけを残す。"""
    items = []
    for line in lines:
        match = ATD.search(line)
        if match:
            items.append(('atd', (match.group(1), int(match.group(2)), match.group(3))))
        elif any(mark in line for mark in BOUNDARY):
            items.append(('boundary', None))
        elif COLLECT_START in line:
            items.append(('collect', None))
        elif COLLECT_END in line:
            items.append(('collected', None))
        elif TURN_COMMIT in line:
            items.append(('committed', None))
    return items


def legacy_records(lines, window):
    """古いログの atd 行から、EAGER / END ごとの記録を作る（エンジンの EndAudit と同じ閉じ方）。

    種別: mode=user は turn、訂正の収集中（barge-in から correction collected まで）は
    correction、それ以外の model モードは outside（grace の適用外。再開は見ない）。
    窓は起点から window chunk。窓内に後続の END が来たら、その END の grace（window）が
    終わるまで延ばす（エンジンが確定を待っている間の再開を数える）。
    outcome: 窓内の TAKEN / RESUMED で resumed、窓の満了を後続の atd 行で確認できれば expired、
    確定（turn committed / correction collected）が先なら committed、境界やログ末尾が先なら unknown。
    """
    items = legacy_items(lines)
    records = []
    speech_start = last_eager = None
    collecting = False
    prev_chunk = None
    for i, (what, value) in enumerate(items):
        if what == 'boundary' or (what == 'atd' and prev_chunk is not None
                                  and value[1] < prev_chunk):
            speech_start = last_eager = None
            collecting = False
            prev_chunk = None
        if what == 'collect':
            collecting = True
            continue
        if what in ('collected', 'boundary'):
            collecting = False
            continue
        if what != 'atd':
            continue
        name, chunk, mode = value
        prev_chunk = chunk
        if name in RESUME:
            speech_start = chunk
            last_eager = None
            continue
        if name not in SHORT:
            continue
        kind = 'turn' if mode == 'user' else 'correction' if collecting else 'outside'
        resumed, outcome = None, 'outside' if kind == 'outside' else 'unknown'
        deadline = chunk + window
        for later, later_value in items[i + 1:] if kind != 'outside' else ():
            if later == 'boundary':
                break
            if later in ('collected', 'committed'):
                outcome = 'committed'
                break
            if later != 'atd':
                continue
            later_name, later_chunk, _ = later_value
            if later_chunk < chunk:
                break
            if later_chunk > deadline:
                outcome = 'expired'
                break
            if later_name in RESUME:
                resumed, outcome = later_chunk - chunk, 'resumed'
                break
            if later_name == 'user_turn_end':
                deadline = max(deadline, later_chunk + window)
            if later_chunk >= deadline:
                outcome = 'expired'
                break
        records.append({
            'kind': kind, 'event': SHORT[name],
            'speech': None if speech_start is None else chunk - speech_start,
            'after_eager': (last_eager is not None and chunk - last_eager <= 4)
            if name == 'user_turn_end' else None,
            'resumed': resumed, 'outcome': outcome})
        if name == 'user_turn_end_eager':
            last_eager = chunk
    return records


def decided(records):
    """再開の有無が確定した記録（unknown / outside を除く）。"""
    return [r for r in records if r.get('outcome', 'expired') in DECIDED]


def audit_records(lines):
    records = []
    for line in lines:
        match = AUDIT.search(line)
        if not match:
            continue
        rec = dict(item.split('=', 1) for item in match.group(1).split())
        for key in ('p', 'p2', 'rms', 'prev_rms'):
            rec[key] = None if rec.get(key, '-') == '-' else float(rec[key])
        rec['quiet'] = int(rec['quiet']) if rec.get('quiet', '-') != '-' else None
        rec['resumed'] = None if rec.get('resumed', '-') == '-' else int(rec['resumed'])
        rec['has_shadow'] = 'waited' in rec
        for key in ('waited', 'next'):
            rec[key] = int(rec[key]) if rec.get(key, '-') != '-' else None
        rec.setdefault('outcome', 'resumed' if rec['resumed'] is not None else 'expired')
        records.append(rec)
    return records


def band(value, edges, unit=''):
    if value is None:
        return '不明'
    lower = None
    for edge in edges:
        if value < edge:
            return ('<%s%s' % (edge, unit)) if lower is None else '%s–%s%s' % (lower, edge, unit)
        lower = edge
    return '≥%s%s' % (lower, unit)


def table(records, title, key):
    groups = defaultdict(list)
    for rec in records:
        groups[(rec['kind'], rec['event'], key(rec))].append(rec)
    out = ['### ' + title, '',
           '| 種別 | イベント | 区間 | 試行数 | 再開（猶予内） | 誤END率 |',
           '|---|---|---|---:|---:|---:|']
    for (kind, event, label), rows in sorted(groups.items(), key=lambda kv: tuple(map(str, kv[0]))):
        hits = sum(r['outcome'] == 'resumed' for r in rows)
        rate = ('不足' if len(rows) < MIN_TRIALS
                else '%.0f%% (%d/%d)' % (100 * hits / len(rows), hits, len(rows)))
        out.append('| %s | %s | %s | %d | %d | %s |' % (kind, event, label, len(rows), hits, rate))
    return '\n'.join(out) + '\n'


def shadow_table(records, title, grace_of):
    """仮 grace で確定していた場合の表。誤END率の分母は、短縮が起きた件数（early + false_end）。

    短縮時間は early だけで測る（誤ENDの分は短縮に数えない）。実際の確定まで追えなかった
    記録（expired の EAGER など）は「結果不明」とし、分母に入れない。
    """
    groups = defaultdict(list)
    for rec in records:
        grace = grace_of(rec)
        groups[(rec['kind'], rec['event'], band(rec['p2'], [0.6, 0.8, 1.0]), grace)].append(
            shadow_result(rec, grace))
    out = ['### ' + title, '',
           '| 種別 | イベント | p2 | 仮grace | 試行数 | 結果不明 | 数え直し | 取消し可 | 短縮なし | 短縮 '
           '| 短縮時の誤END率 | 短縮時間 中央値 | 短縮時間 合計 |',
           '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for (kind, event, label, grace), rows in sorted(groups.items()):
        count = defaultdict(int)
        for result, _ in rows:
            count[result] += 1
        cut = count['early'] + count['false_end']
        saved = [chunks * CHUNK_S for result, chunks in rows
                 if result == 'early']
        rate = ('不足' if cut < MIN_TRIALS else '%.0f%% (%d/%d)'
                % (100 * count['false_end'] / cut, count['false_end'], cut))
        out.append('| %s | %s | %s | %d | %d | %d | %d | %d | %d | %d | %s | %s | %s |' % (
            kind, event, label, grace, len(rows), count[None], count['superseded'],
            count['cancelled'], count['same'], cut, rate,
            '%.2fs (n=%d)' % (median(saved), len(saved)) if len(saved) >= MIN_TRIALS else '不足',
            '%.2fs' % sum(saved) if saved else '-'))
    return '\n'.join(out) + '\n'


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('logs', nargs='+')
    parser.add_argument('--window', type=int, default=4, help='grace の chunk 数（320ms 単位）')
    args = parser.parse_args(argv)
    audited, legacy = [], []
    for path in args.logs:
        with open(path, encoding='utf-8', errors='replace') as f:
            lines = f.readlines()
        found = audit_records(lines)
        if found:
            audited += found
        else:
            legacy += legacy_records(lines, args.window)
    print('ログ %d 本（確信度つき %d 件 / 旧形式 %d 件）' % (len(args.logs), len(audited), len(legacy)))
    for name, recs in (('確信度つき', audited), ('旧形式', legacy)):
        if recs:
            left = defaultdict(int)
            for rec in recs:
                if rec['outcome'] not in DECIDED:
                    left['%s/%s %s' % (rec['kind'], rec['event'], rec['outcome'])] += 1
            print('%s の分母外: %s' % (name, ', '.join('%s %d件' % kv for kv in sorted(left.items()))
                                      or 'なし'))
    print()
    audited, legacy = decided(audited), decided(legacy)
    if audited:
        print(table(audited, '確信度 p（その chunk の確率）', lambda r: band(r['p'], [0.2, 0.4, 0.6, 0.8])))
        print(table(audited, '2 chunk 合算 p2', lambda r: band(r['p2'], [0.6, 0.9, 1.2, 1.5])))
        print(table(audited, '直前の無音 chunk 数', lambda r: band(r['quiet'], [1, 2, 4, 8])))
        print(table(audited, '直前 chunk の音量', lambda r: band(r['prev_rms'], [-60, -50, -40], 'dB')))
    with_fields = [r for r in audited if r['has_shadow']]
    shadowed = [r for r in with_fields if r['p2'] is not None]
    print('シャドー: 集計 %d 件 / 不足 %d 件（シャドー項目なし %d、確信度なし %d、'
          '確信度の記録がない旧形式 %d）\n' % (
              len(shadowed), len(audited) - len(shadowed) + len(legacy),
              len(audited) - len(with_fields), len(with_fields) - len(shadowed), len(legacy)))
    if shadowed:
        print(shadow_table(shadowed, 'シャドー: エンジンの規則（p2 から決めた仮 grace）',
                           lambda r: shadow_grace(r['p2'])))
        for grace in (1, 2, 3):
            print(shadow_table(shadowed, 'シャドー: 全区間を %d chunk とした場合' % grace,
                               lambda r: grace))
    if legacy:
        print(table(legacy, '旧形式: 種別のみ', lambda r: '全体'))
        print(table(legacy, '旧形式: 発話長（直前 TAKEN/RESUMED からの chunk）',
                    lambda r: band(r['speech'], [4, 8, 16, 32])))
        print(table([r for r in legacy if r['event'] == 'end'], '旧形式: END の直前 4 chunk に EAGER',
                    lambda r: 'あり' if r['after_eager'] else 'なし'))
    return 0


if __name__ == '__main__':
    sys.exit(main())
