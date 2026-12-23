"""engine ログから、ターン間の間と割り込みの結果を集計する（読むだけ。会話の文面は出さない）。

    python tools/turn_gaps.py ~/roze-logs/*.log

見方と用語は docs/turn-gaps.md。測れなかった分は理由ごとの件数で出し、推定で埋めない。
"""
from __future__ import annotations

import argparse
import heapq
import math
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import median

LINE = re.compile(r'(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3}) [A-Z]+ (.*)')
ATD = re.compile(r'atd <\|(\w+)\|> chunk=(\d+) mode=(\w+)')
LATENCY = re.compile(r'latency (\w+) \(ms from (\w+)\): .*\baudio_sent=([+-]\d+)')
AUDIO_SENT = re.compile(r'send (clause|interrupt) \(\d+ bytes of wav\) voice=(\w+)-(\d+)$')
# 再生の記録は、engine の起動ごとに別のファイル（<起動の id>.log）へ書かれる。
VOICE_DIR = Path(__file__).resolve().parent.parent / '.runtime' / 'voice-log'
VOICE = re.compile(r'(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3}) (voice (?:on|off) (?:\w+-\d+|\?))\n')
VOICE_MSG = re.compile(r'voice (on|off) (?:(\w+)-(\d+)|\?)$')
LISTENING = 'duplex engine listening'
COLLECTED = re.compile(r'correction collected ([\d.]+)s; answer again \(kept (\d+) clauses')
# ここで engine の会話状態が初期化される。途中のターンや割り込みは、この理由で打ち切る。
BOUNDARY = (('server connected', '接続し直し'), ('server disconnected', '切断'),
            ('session received', '接続し直し'), ('send reset_ok', 'クリア'),
            ('generation pump failed; resetting', '例外'),
            ('message handling failed; resetting', '例外'))
SPEAK = ('user_turn_taken', 'user_turn_resumed')
END = 'user_turn_end'
LOG_END = 'ログ末尾'
# 記録は書き込み失敗などでも欠けるので、「鳴らなかった」とは書かない。
NO_PLAYBACK = '再生の記録なし（鳴ったかは不明）'
UNSURE = '文節との対応を確認できない'
REPLIES = (('voice', '通常の発話'), ('pre_ack', '通常の発話（先行相づちあり）'),
           ('correction', '訂正'), ('text', 'テキスト入力'))
PATHS = (('correction', '返答の生成中（訂正として取り込む）'),
         ('next_turn', '生成後の再生中・再生待ち（次の発話として取り込む）'),
         ('text', 'テキスト入力による停止'))
MIN_MEDIAN, MIN_P90 = 5, 10     # これ未満の試行数では値を出さず「不足」と書く


class LogReader:
    """1 本のログを上から読み、返答・ユーザーの話し始め・割り込みの記録を作る。"""

    def __init__(self):
        self.replies, self.starts, self.interrupts = [], [], []
        self.playback_logged = False
        self.from_start = False     # engine の起動から記録がある（音声の番号は 1 から）
        self.token = None           # engine の起動の id
        # どの起動の記録か。記録ごとに持たせ、id は最初の音声を送った行で分かる。
        self.run = {'token': None, 'listen': None}
        self.sent_n = self.voiced = 0   # 送った音声・鳴った音声の、最後の番号
        self.on, self.off = {}, {}  # 音声の番号 → 鳴り始め・終わりの時刻
        self.last_start = None      # 最後の音声を送った後の、ユーザーの話し始め
        self._clear()

    def _clear(self):
        self.reply = None           # 確定した返答（次の話し始めまで）
        self.speaking = False       # 通常ターンの発話中（確定前）
        self.barge = None           # 結果待ちの割り込み
        self.stopped = False        # send interrupt の直後で、まだ相手の行が来ていない
        self.end = None             # 最後の END 判定。話し続けたら消す
        self.pre_ack = None         # 取り消されていない先行相づち
        self.early_sent = None      # 確定の行より先に届いた latency
        self.chunk = None
        self._expect_reply()

    # ---- 送った音声と、鳴った声の対応 ----
    # engine は送る音声に連番の id を付け、ブラウザで鳴った音声の id が再生の記録に残る。
    # 返答の最初・最後に送った音声の id と一致する記録だけを、その返答の時刻として使う。

    def _expect_reply(self):
        self.first = self.last = None   # 返答の最初と最後の音声の番号
        self.sure = True                # 送った音声の行に欠けが見つかっていない

    def _audio_sent(self, token, n, clause):
        if token != self.token:
            if self.run['token']:       # 起動の行が欠けたまま、別の起動に変わった
                self.run = {'token': None, 'listen': None}
            self.run['token'] = token
            self.token, self.on, self.off, self.voiced = token, {}, {}, 0
            self.sent_n = 0 if self.from_start else n - 1
        if n != self.sent_n + 1:
            # 送った行が欠けている。どの返答の音声だったか分からない。
            self.sure = False
            if self.last_start and self.last_start['gap'] is not None:
                self.last_start.update(gap=None, gap_why=UNSURE)
        self.sent_n = max(self.sent_n, n)
        self.last_start = None
        if clause:
            self.first = self.first or n
            self.last = n

    def _voice(self, now, on, token, n):
        self.playback_logged = True
        if token is None or token != self.token:
            return                      # id の無い声、別の起動で作った声
        if n > self.sent_n:
            self.sure = False
        self.voiced = max(self.voiced, n)
        if on:
            self.on.setdefault(n, now)
            self._voiced()
        else:
            self.off[n] = now

    def _boundary(self, reason):
        self._close_reply(reason)
        if self.barge:
            self._settle(None if reason == LOG_END else False, reason)
        self._clear()

    def _close_reply(self, reason):
        if self.reply is None:
            return
        reply, self.reply = self.reply, None
        if reply['sent'] is None:
            reply.setdefault('sent_why', '最初の音声の前に' + reason)
        if reply['on'] is None:
            reply.setdefault('on_why', NO_PLAYBACK if not self.playback_logged
                             else UNSURE if self.first and self.voiced >= self.first
                             else '鳴り始めの記録がないまま' + reason)

    def _settle(self, ok, reason=None):
        self.barge.update(ok=ok, why=reason)
        self.barge = None

    def _interrupt(self, now, path):
        self.barge = {'at': now, 'path': path, 'ok': None, 'why': LOG_END, 'answered': False,
                      'run': self.run}
        self.interrupts.append(self.barge)

    def _commit(self, now, kind, kept=0):
        reply = {'at': now, 'kind': kind, 'sent': None, 'on': None, 'end': self.end,
                 'run': self.run}
        if self.end is None:
            reply['sent_why'] = reply['on_why'] = 'END 判定なしで確定'
        elif kept:
            # 残した文節は LatencyTrace を通らずに送られるので、latency は最初の音声ではない。
            reply['sent_why'] = '残した文節から再生'
        self.replies.append(reply)
        self.reply = reply
        self._voiced()
        if self.early_sent:
            self._sent(*self.early_sent)
        self.speaking = False
        self.early_sent = None

    def _voiced(self):
        """返答の最初の音声（先行相づちがあればそれ）が鳴っていれば、その時刻を採る。"""
        first = self.pre_ack or self.first
        if (self.reply and self.reply['on'] is None and self.reply['end'] and self.sure
                and first in self.on):
            self.reply['on'] = (self.on[first] - self.reply['end']).total_seconds()

    def _sent(self, base, ms):
        wanted = 'commit' if self.reply['kind'] == 'text' else 'end'
        if self.reply['sent'] is None and 'sent_why' not in self.reply and base == wanted:
            self.reply['sent'] = ms / 1000

    def _user_start(self, now, onset):
        """通常ターンの話し始め。直前の返答が鳴り終わってからの間を測る。"""
        gap = why = None
        if self.stopped:
            why = '割り込み'
            self._interrupt(now, 'next_turn')
        elif self.reply is None:
            why = '直前に返答なし'
        elif not self.playback_logged:
            why = NO_PLAYBACK
        elif not onset:
            why = '話し始めの判定なし'
        elif self.first is None:
            why = '返答の音声なし'
        elif not self.sure or self.last not in self.off:
            why = UNSURE            # 最後に送った文節の終わりだと確かめられない
        else:
            gap = (now - self.off[self.last]).total_seconds()
        self.last_start = {'at': now, 'gap': gap, 'gap_why': why, 'run': self.run}
        self.starts.append(self.last_start)
        self._close_reply('割り込み' if self.stopped else '次の発話')
        self.stopped = False
        self.speaking = True
        self.end = self.pre_ack = None
        self._expect_reply()

    def _atd(self, now, event, chunk, mode):
        if self.chunk is not None and chunk < self.chunk:
            # reset_ok の行が無い古いログでは、chunk 番号の戻りだけがクリアの跡。
            stopped = self.stopped
            self._boundary('クリア')
            self.stopped = stopped
        self.chunk = chunk
        if event not in SPEAK and not event.startswith(END):
            return
        if mode == 'user' and not self.speaking:
            self._user_start(now, event in SPEAK)
        if event in SPEAK:
            # END が取り消された。その END で鳴らした相づちも、返答の最初の声ではなくなる。
            self.end = self.pre_ack = None
        elif event == END:
            self.end = now

    def feed(self, now, msg):
        for prefix, reason in BOUNDARY:
            if msg.startswith(prefix):
                self._boundary(reason)
                return
        if found := AUDIO_SENT.match(msg):
            # interrupt の音声は、割り込み直後の相づち。返答の文節ではない。
            self._audio_sent(found[2], int(found[3]), found[1] == 'clause')
        if found := ATD.match(msg):
            self._atd(now, found[1], int(found[2]), found[3])
        elif msg.startswith(LISTENING):
            self._boundary('再起動')
            self.playback_logged = False
            self.from_start, self.token = True, None
            self.run = {'token': None, 'listen': now}
        elif msg.startswith('send interrupt'):
            # 訂正の収集中は、相づちを止めただけ。
            self.stopped = not (self.barge and self.barge['path'] == 'correction')
        elif msg.startswith('barge-in:'):
            self._close_reply('割り込み')
            self._interrupt(now, 'correction')
            self.end = self.pre_ack = None
            self._expect_reply()
        elif found := COLLECTED.match(msg):
            barge = self.barge
            if barge:
                heard = float(found[1]) > 0
                self._settle(heard, None if heard else '音声なし')
            self._commit(now, 'correction', int(found[2]))
            self.reply['barge'] = barge
            if barge and (int(found[2]) or self.reply['sent'] is not None):
                barge['answered'] = True
        elif msg.startswith('turn committed'):
            if self.barge:
                self._settle(True)
            self._commit(now, 'pre_ack' if self.pre_ack else 'voice')
        elif msg.startswith('text turn committed'):
            stopped = self.stopped
            self._boundary('テキスト入力')
            if stopped:
                self._interrupt(now, 'text')
                self._settle(True)
            self.end = now
            self._commit(now, 'text')
        elif msg.startswith('pre-ack sent'):
            # 直前の send clause が、この相づち。
            self.pre_ack, self.first = self.first or -1, None    # -1 は id の無い古いログ
        elif found := LATENCY.match(msg):
            sent = found[2], int(found[3])
            if self.reply is None:
                self.early_sent = sent
            else:
                self._sent(*sent)
                if self.reply.get('barge') and found[1] == 'correction':
                    self.reply['barge']['answered'] = True
        elif found := VOICE_MSG.match(msg):
            self._voice(now, found[1] == 'on', found[2], int(found[3] or 0))

    def close(self):
        self._boundary(LOG_END)
        return self


def parse_time(text):
    return datetime.strptime(text, '%Y-%m-%d %H:%M:%S,%f')


def read_rows(path, voice_dir):
    """(時刻, 本文) の列。ログに出てくる engine の起動の、再生の記録を時刻順に差し込む。"""
    rows, voices = [], []
    with open(path, encoding='utf-8', errors='replace') as lines:
        for line in lines:
            if match := LINE.match(line):
                rows.append((parse_time(match[1]), match[2]))
    for token in {found[2] for _, msg in rows if (found := AUDIO_SENT.match(msg))}:
        voice_path = Path(voice_dir) / (token + '.log')
        if voice_path.is_file():
            with open(voice_path, encoding='utf-8', errors='replace') as lines:
                # 書きかけで途切れた行は、番号も途切れているおそれがあるので使わない。
                voices += [(parse_time(match[1]), match[2]) for line in lines
                           if (match := VOICE.fullmatch(line))]
    voices.sort(key=lambda row: row[0])
    return heapq.merge(rows, voices, key=lambda row: row[0])


def link_runs(runs):
    """起動の行と id の片方しか無い記録に、ほかのログから分かるもう片方を補う。"""
    pairs = {(run['token'], run['listen']) for run in runs if run['token'] and run['listen']}
    for run in runs:
        found = {pair for pair in pairs if run['token'] == pair[0] or run['listen'] == pair[1]}
        if len(found) == 1:
            run['token'], run['listen'] = found.pop()


def same_run(a, b):
    """別の起動だと確認できなければ、同じ起動とみなす。"""
    for name in ('token', 'listen'):
        if a[name] and b[name]:
            return a[name] == b[name]
    return True


def run_order(rec):
    """起動がはっきり分かる記録から先に分ける。"""
    run = rec['run']
    return run['token'] is None, run['listen'] is None, str(run['token']), str(run['listen'])


def copy_order(rec):
    """写しのうち残す順。途中で切れていないもの、測れた値の多いもの。"""
    return (any(LOG_END in str(value) for value in rec.values()),
            sum(value is None or value is False for name, value in rec.items()
                if not name.endswith('why')), repr(rec))


def read_logs(paths, voice_dir=VOICE_DIR):
    """全ログの記録をまとめる。同じログの写しは、時刻と種類が同じ記録を 1 件に数える。

    engine の起動が違うと分かる記録は、時刻と種類が同じでも別に数える。同じ起動でも、1 本の
    ログの中で重なった記録は別の出来事なので、何件目かで区別する。結果はログの順によらない。
    """
    groups = {'replies': {}, 'starts': {}, 'interrupts': {}}
    for path in paths:
        reader = LogReader()
        for now, msg in read_rows(path, voice_dir):
            reader.feed(now, msg)
        reader.close()
        for name, found in groups.items():
            seen = Counter()
            for rec in getattr(reader, name):
                key = rec['at'], rec.get('kind') or rec.get('path')
                seen[key, id(rec['run'])] += 1
                found.setdefault(key + (seen[key, id(rec['run'])],), []).append(rec)
    link_runs([rec['run'] for found in groups.values() for recs in found.values() for rec in recs])
    merged = {}
    for name, found in groups.items():
        merged[name] = []
        for _, recs in sorted(found.items(), key=lambda item: item[0]):
            events = []         # 出来事ごとの写し
            for rec in sorted(recs, key=run_order):
                for copies in events:
                    if same_run(rec['run'], copies[0]['run']):
                        copies.append(rec)
                        break
                else:
                    events.append([rec])
            merged[name] += [min(copies, key=copy_order) for copies in events]
    return merged


def spread(label, records, field):
    """1 行分: 中央値・p90（順位で取る実測値）・試行数・測れなかった理由。"""
    values = sorted(r[field] for r in records if r[field] is not None and r[field] >= 0)
    why = Counter(r.get(field + '_why') or '時刻が逆転' for r in records
                  if r[field] is None or r[field] < 0)
    n = len(values)
    return '| %s | %s | %s | %d | %s |' % (
        label, '%.2f秒' % median(values) if n >= MIN_MEDIAN else '不足',
        '%.2f秒' % values[math.ceil(0.9 * n) - 1] if n >= MIN_P90 else '不足', n,
        '、'.join('%s %d' % item for item in why.most_common()) or 'なし')


def report(data):
    head = ['', '| 対象 | 中央値 | p90 | 試行数 | 測れなかった・対象外の件数 |', '|---|---:|---:|---:|---|']
    out = []
    for title, field in (('ユーザーの発話終了 → ロゼの声の鳴り始め', 'on'),
                         ('ユーザーの発話終了 → 最初の音声の送信（鳴り始めではない）', 'sent')):
        out += ['## ' + title] + head
        for kind, label in REPLIES:
            rows = [r for r in data['replies'] if r['kind'] == kind]
            if rows or kind == 'voice':
                out.append(spread(label, rows, field))
        out.append('')
    out += ['## ロゼの声の終わり → 次のユーザーの話し始め'] + head
    out += [spread('通常の発話', data['starts'], 'gap'), '']
    out += ['## 割り込み', '',
            '| 種類 | 回数 | 成功 | 失敗 | 結果不明 | 成功率 | 失敗の理由 |',
            '|---|---:|---:|---:|---:|---:|---|']
    for path, label in PATHS:
        rows = [r for r in data['interrupts'] if r['path'] == path]
        good = sum(r['ok'] is True for r in rows)
        bad = [r['why'] for r in rows if r['ok'] is False]
        known = good + len(bad)
        out.append('| %s | %d | %d | %d | %d | %s | %s |' % (
            label, len(rows), good, len(bad), len(rows) - known,
            '%.0f%%' % (100 * good / known) if known >= MIN_MEDIAN else '不足',
            '、'.join('%s %d' % item for item in Counter(bad).most_common()) or '-'))
    taken = [r for r in data['interrupts'] if r['path'] == 'correction' and r['ok']]
    out += ['', '訂正の成功 %d 件のうち、答え直しの音声の送信まで記録があるもの: %d 件'
            % (len(taken), sum(r['answered'] for r in taken))]
    return '\n'.join(out)


def main(argv=None):
    parser = argparse.ArgumentParser(description='ターン間の間と割り込みの集計')
    parser.add_argument('logs', nargs='+')
    parser.add_argument('--voice-dir', default=VOICE_DIR, help='再生の記録の置き場所')
    args = parser.parse_args(argv)
    data = read_logs(args.logs, args.voice_dir)
    times = [r['at'] for found in data.values() for r in found]
    print('ログ %d 本 / %s\n' % (len(args.logs), '会話の記録なし' if not times else '%s 〜 %s' % (
        min(times).strftime('%Y-%m-%d %H:%M'), max(times).strftime('%Y-%m-%d %H:%M'))))
    print(report(data))
    return 0


if __name__ == '__main__':
    sys.exit(main())
