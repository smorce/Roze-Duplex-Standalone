"""Full-duplex の常駐エンジン（WSL2 側）。

マイク音声（16kHz mono Int16）を受け取り、ATD で発話の区切り・割り込み・相づちを判定し、
Gemma 4 E4B の KV キャッシュへ 480ms tick で音声を追記しながら返答を生成する。
文節ごとに speech.cpp の常駐 worker（GPU）で合成し、WAV をスタンドアロンサーバーへ送る。

サーバーとは 127.0.0.1:17965 の TCP に 1 行 1 JSON で繋ぐ。
torch は使う場所でだけ import するので、
このファイルは標準ライブラリだけで読み込める（方針の単体テスト用）。

usage:
  ~/env2/work/aituber-fullduplex/.venv/bin/python duplex_engine.py --config config.toml
"""
from __future__ import annotations

import argparse
import array
import base64
import collections
import functools
import io
import itertools
import json
import logging
import math
import os
import queue
import re
import socket
import subprocess
import sys
import threading
import time
import wave
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from interjections import ClipCache, InterjectionBank
from vap_shadow import FRAME as VAP_FRAME, open_shadow

log = logging.getLogger('duplex-engine')

SR = 16000                 # マイクのサンプルレート（ブラウザ側でこのレートに変換して送る）
ATD_CHUNK = 5120           # 320ms
GEMMA_TICK = 7680          # 480ms = 12 audio soft token
GEMMA_WINDOW = int(5.76 * SR)

# ATD のイベント名（fishaudio/realtime1-mini-atd の 8 クラス）
TAKEN = '<|user_turn_taken|>'
RESUMED = '<|user_turn_resumed|>'
END = '<|user_turn_end|>'
EAGER = '<|user_turn_end_eager|>'
BACKCHANNEL = '<|user_backchannel|>'
BACKGROUND = ('<|background_user_silent|>', '<|background_user_speak|>', '<|background_third_party|>')
USER_SPEAK = '<|background_user_speak|>'
BG_SILENT = '<|background_user_silent|>'
BG_SPEAK = USER_SPEAK
# ATD の probs の列順（decode_chain.TURN_TOKEN_ORDER と同じ）。
ATD_TURN_ORDER = (BG_SILENT, BG_SPEAK, '<|background_third_party|>', TAKEN, BACKCHANNEL,
                  EAGER, RESUMED, END)
# 相づちの再生中でも訂正音声として残す chunk。ATD がユーザーの声と判定したものだけ。
ACK_KEEP = (TAKEN, USER_SPEAK)
# ATD がユーザーの声と判定した印（decode_chain.VOICE_TOKENS と同じ）。
VOICE_EVENTS = (TAKEN, USER_SPEAK, RESUMED, BACKCHANNEL)
ACK_LABELS = {TAKEN: 'T', USER_SPEAK: 'u', '<|background_user_silent|>': 's',
              '<|background_third_party|>': 'x', BACKCHANNEL: 'b'}

CLAUSE_END = re.compile(r'[。、！？!?\n]')
TAG = re.compile(r'\[([a-z_]{1,20})\]')
PARTIAL_TAG = re.compile(r'\[[a-z_]{0,20}$')

# 確定前（END の猶予中）に先に鳴らす短い相づち。本文より前に鳴り終わる長さのものだけ使う。
DEFAULT_PRE_ACK_PHRASES = (
    'うん。',
    'ええ。',
    'うんうん。',
    'そうね。',
)

# 割り込み直後に返す短い相づち。毎回同じにならないよう、起動時に全部合成して順番に使う。
DEFAULT_ACK_PHRASES = (
    'ん？',
    'あら？',
    'なあに？',
    'どうしたの？',
    'ん、なあに？',
    'こぶたちゃん？',
)

# 割り込み後の答え直しで、訂正音声のあとに置く短い cue。
# 4bit モデルは前置きを並べがちなので、変更点を最初に言わせる。
CORRECTION_CUE = ('\n（割り込まれた訂正を踏まえて、変更された内容を最初に短く言い、'
                  'それから1文で答え直します。前置きは不要）')


def strip_tags(text, gestures):
    """読み上げ用に身ぶりタグを除く（既存 GestureTagFilter と同じく登録外も捨てる）。

    gestures は呼び出し側との互換のために受け取るだけで、判定には使わない。
    """
    return TAG.sub('', text)


def trim_partial_tag(text):
    """生成が max_tokens で切れたときの、閉じていない身ぶりタグを落とす。"""
    return PARTIAL_TAG.sub('', text)


PUNCT_ONLY = re.compile(r'^[。、！？!?…\s]+$')


def pause_after(spoken, sentence_s, comma_s):
    """文節の後に置く無音の秒数。文末記号と読点だけを対象にする。"""
    last = (spoken or '').rstrip()[-1:]
    if last and last in '。！？!?':
        return sentence_s
    return comma_s if last == '、' else 0.0


def pad_wav(wav, seconds):
    """16bit mono WAV の末尾に無音を足す。"""
    if seconds <= 0:
        return wav
    with wave.open(io.BytesIO(wav), 'rb') as source:
        params, pcm = source.getparams(), source.readframes(source.getnframes())
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as out:
        out.setparams(params)
        out.writeframes(pcm + bytes(round(seconds * params.framerate)
                                    * params.sampwidth * params.nchannels))
    return buf.getvalue()


def split_clauses(text, flush=False, hold=None):
    """生成中の文を読み上げの単位に分ける。戻りは (確定した文節のリスト, 残り)。

    「!!」のように句読点が連続する場合は前の文節へ付ける。句読点だけの文節を
    合成すると、テキストに無い吐息のような音が入るため。

    hold(文節) が真の文節は、後ろに記号以外の文字が届くまで残りに置く。「はぁ！！」と「？」が
    別の token で届いても、まとめて届いたときと同じ文節になる（生成の終わりでは残りを出す）。
    """
    clauses, start, last = [], 0, 0
    for match in CLAUSE_END.finditer(text):
        end = match.end()
        piece = text[start:end].strip()
        if piece:
            if clauses and PUNCT_ONLY.match(piece):
                clauses[-1] += piece
            else:
                clauses.append(piece)
                last = start
        start = end
    rest = text[start:]
    if (hold is not None and not flush and clauses
            and (not rest.strip() or PUNCT_ONLY.match(rest)) and hold(clauses[-1])):
        return clauses[:-1], text[last:]
    if flush and rest.strip():
        piece = rest.strip()
        if clauses and PUNCT_ONLY.match(piece):
            clauses[-1] += piece
        else:
            clauses.append(piece)
        rest = ''
    return clauses, rest


def join_clauses(clauses):
    """文節をつないで 1 回の合成にする。改行で区切れた文節は、句点で区切りを残す。"""
    return ''.join(text if text[-1:] in '。、！？!?…' else text + '。' for text in clauses[:-1]) \
        + ''.join(clauses[-1:])


# 文節の切れ目がない長文を分ける位置。(直前の文字, 直後の文字) の並びで、上ほど自然。
SPLIT_POINTS = (
    re.compile(r'(?<=[。、！？!?…，；：;」』）)\n])|(?<=[,.:] )'),
    re.compile(r'(?<=[\s・])|(?<=[はがをにでともてへ])(?=[^ぁ-ゖー])'),
    re.compile(r'(?<=[ぁ-ゖ])(?=[^ぁ-ゖー])'),
)
NO_SPLIT_BEFORE = re.compile(r'[\s。、！？!?…，；：;」』）),.:・ーぁぃぅぇぉっゃゅょァィゥェォッャュョ]')


def unspoken_reply(session):
    """声になる文節が 1 つも出なかった返答で、代わりに話す文節。

    訂正で読み飛ばした前置きだけの返答なら、その前置き。本文が空なら定型文で、履歴（emitted）にも足す。
    """
    clauses = [clause for clause in split_clauses(session.emitted, flush=True)[0]
               if not PUNCT_ONLY.match(strip_tags(clause, session.gestures).strip() or '。')]
    if clauses:
        return clauses
    session.emitted += ''.join(EMPTY_REPLY)
    return list(EMPTY_REPLY)


def split_long(text, limit):
    """limit 文字を超える文を、どれも limit 以内になるよう分ける。つなぐと元の文に戻る。

    ほぼ等分になる位置の近くで、語の途中を避けて切る。切れ目がまったくなければ等分する。
    """
    pieces = []
    while len(text) > limit:
        # 切る位置を選べるよう、1 つあたり 15% の余裕を残した数に分ける。
        count = math.ceil(len(text) / max(1, limit * 0.85))
        target = len(text) / count
        low = max(1, len(text) - (count - 1) * limit, target / 2)
        near = [[m.start() for m in point.finditer(text)
                 if low <= m.start() <= limit and m.start() < len(text)
                 and not NO_SPLIT_BEFORE.match(text, m.start())]
                for point in SPLIT_POINTS]
        near = [[i for i in found if abs(i - target) <= limit / 4] for found in near] + near
        cuts = next((found for found in near if found), [max(1, int(target))])
        cut = min(cuts, key=lambda i: abs(i - target))
        pieces.append(text[:cut])
        text = text[cut:]
    return pieces + [text]


def summarize_turn(turn, width=40):
    """古いターンを、キャッシュに載せられる短いテキストへ畳む（抽出要約）。"""
    user = (turn.get('user') or '（音声）').replace('\n', ' ')[:width]
    assistant = (turn.get('assistant') or '').replace('\n', ' ')[:width]
    return 'ユーザー『%s』→ロゼ『%s』' % (user, assistant)


FILLER_PREFIXES = ('うーん', 'うん', 'そうね', 'そうか', 'ええと', 'えっと', 'あの', 'その',
                   'じゃあ', 'それで', 'はい', 'ふふ', 'まあ', 'なるほど')

# ATD の chunk（320ms ごと）がこの秒数来なければ、マイクが止まったとみなす。
MIC_STALL_S = 1.0

# ATD は、無音が続けば遅くともこの chunk 数で END を出す（TurnStateMachine の max_silent_chunks）。
ATD_END_CHUNKS = 6

# 作り直しても返答が空だったときに話す文節。
EMPTY_REPLY = ('ごめん、うまく答えられなかったわ。', 'もう一回言って？')

# 文字起こしが空・失敗したときに、確保した吹き出しへ入れる文（行は消さない＝順序を崩さない）。
CHAT_UNHEARD = '（聞き取れませんでした）'


def is_substantive(text):
    """相づち・つなぎ言葉だけの文節かどうか（残しても読み上げを先延ばしするだけのもの）。"""
    core = text.strip('。、！？!?… \n「」')
    if len(core) >= 10:
        return True
    return not any(core.startswith(prefix) for prefix in FILLER_PREFIXES)


def chat_message(role, text, *, turn=0, reply=0, kind='', chat_id=None, state=''):
    """操作画面のチャット欄へ出す 1 行（engine → server → ブラウザで同じ形を使う）。

    chat_id は、発話の検出時に確保した吹き出しを文字起こしで更新するための鍵。
    state は 'listening'（聞き取り中）/ 'correcting'（訂正の聞き取り中）/ 'done'。
    古い経路（テキスト入力・文節）は今までどおり鍵を付けない。
    """
    message = {'type': 'chat', 'role': role, 'text': text, 'turn': turn, 'reply': reply,
               'kind': kind}
    if chat_id:
        message['id'] = chat_id
    if state:
        message['state'] = state
    return message


def _levels(data):
    """20ms ごとの音の大きさ（RMS）。"""
    samples = array.array('h', data[:len(data) // 2 * 2])
    size = SR // 50
    return [math.sqrt(sum(x * x for x in samples[i:i + size]) / size)
            for i in range(0, len(samples) - size + 1, size)]


def has_speech(pcm, reference, floor=40.0):
    """pcm に、背景より明らかに大きい音が 20ms でもあるか。

    下書きをそのまま使ってよいか（聞いていない音声が無いか）の判定なので、短い語尾や
    小さい声も拾う側へ倒す。雑音を拾っても、下書きを捨てて作り直すだけで済む。
    背景は、pcm と reference の静かな所と、声の大きさの 5% のうち、最も小さいものとみなす。
    """
    fresh = _levels(pcm)
    if not fresh:
        return False
    heard = sorted(_levels(reference[-5 * SR * 2:]))
    background = [sorted(fresh)[len(fresh) // 5]]
    if heard:
        background += [heard[len(heard) // 10], heard[int(len(heard) * 0.9)] * 0.05]
    return max(fresh) >= max(floor, min(background) * 2.5)


class VoiceEnd:
    """マイクの声が最後にあった位置（VapShadow.received と同じ、受け取ったサンプル数）を追う。

    背景の決め方は has_speech と同じ。背景の雑音が大きい間は「声あり」に倒れ、早期確定をしない側になる。
    """
    FLOOR = 40.0

    def __init__(self):
        self.levels = collections.deque(maxlen=250)     # 直近 5 秒
        self.rest = b''
        self.received = 0
        self.starts = collections.deque(maxlen=8)       # 届いた時刻 − 位置。処理が詰まると大きくなる
        self.at = None              # 声があった最後の 20ms の終わり。まだ声が無ければ None

    def feed(self, pcm, received):
        size = SR // 50
        data = self.rest + pcm
        start = received - len(data) // 2
        fresh = _levels(data)
        self.rest = data[len(fresh) * size * 2:]
        self.received = received
        self.starts.append(time.monotonic() - received / SR)
        self.levels.extend(fresh)
        if not fresh:
            return
        heard = sorted(self.levels)
        background = min(heard[len(heard) // 10], heard[int(len(heard) * 0.9)] * 0.05)
        limit = max(self.FLOOR, background * 2.5)
        for index in range(len(fresh) - 1, -1, -1):
            if fresh[index] >= limit:
                self.at = start + (index + 1) * size
                break

    def ago_ms(self):
        """声が止まってからの実時間。直近で最も早く届いたマイク音声を基準にし、転送の遅れは含まない。"""
        if self.at is None:
            return None
        return round((time.monotonic() - min(self.starts) - self.at / SR) * 1000)


class LatencyTrace:
    """1 ターンの「発話の終わり → 最初の音声」を 1 行のログで追う。"""

    ORDER = ('eager', 'end', 'ack_sent', 'draft', 'commit', 'clause', 'tts_start', 'tts_done', 'audio_sent')
    DRAFT = ('draft', 'clause', 'tts_start', 'tts_done')

    def __init__(self):
        self.lock = threading.Lock()
        self.kind = None
        self.marks = {}
        self.last = None
        self.job = 0                # 合成の予約に付ける番号。返答か下書きが変わるたびに進む。

    def start(self, kind):
        with self.lock:
            self.job += 1
            self.kind = kind
            self.marks = {}

    def mark(self, name, *, latest=False, job=None):
        """latest=False なら最初の 1 回だけ記録する。前の返答の合成（job 違い）は無視する。"""
        with self.lock:
            if job is not None and job != self.job:
                return
            if self.kind is None or (name in self.marks and not latest):
                return
            self.marks[name] = time.monotonic()
            if name != 'audio_sent' or 'commit' not in self.marks:
                return
            base = self.marks.get('end', self.marks['commit'])
            self.last = {'kind': self.kind, 'drafted': 'draft' in self.marks,
                         **{key: round((self.marks[key] - base) * 1000)
                            for key in self.ORDER if key in self.marks}}
            self.kind = None
            line = ' '.join('%s=%+d' % (key, self.last[key])
                            for key in self.ORDER if key in self.last)
        log.info('latency %s (ms from %s): %s', self.last['kind'],
                 'end' if 'end' in self.last else 'commit', line)

    def forget(self, *names):
        with self.lock:
            for name in names:
                self.marks.pop(name, None)

    def forget_draft(self):
        with self.lock:
            self.job += 1
            for name in self.DRAFT:
                self.marks.pop(name, None)


CHUNK_S = 0.32               # ATD の 1 chunk


def _wav_seconds(wav):
    """16-bit mono WAV（44 byte ヘッダ）の長さ。サンプルレートはヘッダから読む。"""
    rate = int.from_bytes(wav[24:28], 'little') if len(wav) >= 44 else 0
    return (len(wav) - 44) / 2 / rate if rate > 0 else 0.0


def _rms_dbfs(pcm):
    samples = array.array('h', pcm[:len(pcm) // 2 * 2])
    if not samples:
        return None
    rms = math.sqrt(sum(x * x for x in samples) / len(samples))
    return round(20 * math.log10(max(rms, 1.0) / 32768.0), 1)


# シャドーの仮 grace。(p2 の下限, chunk 数) を上から見て最初に当てはまるものを使う。
# p2 は aggregator が 0.6 と比べる値なので、0.6 未満（無音タイムアウトなど確率以外の規則で
# 出た END）と確信度なしは短縮しない。0.6 からの余裕 0.2 ごとに 1 chunk ずつ短くする。
SHADOW_GRACE = ((1.0, 1), (0.8, 2), (0.6, 3))
SHADOW_GRACE_MAX = 4


def shadow_grace(p2):
    """確信度 p2 から決める仮の grace（chunk 数）。記録用で、実際の確定には使わない。"""
    if p2 is not None:
        p2 = round(p2, 3)       # ログの桁に合わせ、集計ツールの再計算と境界で食い違わせない
        for lower, chunks in SHADOW_GRACE:
            if p2 >= lower:
                return chunks
    return SHADOW_GRACE_MAX


def shadow_result(rec, grace):
    """grace chunk で確定していたらどうなったか。戻りは (結果, 短縮できた chunk 数か None)。

    early: 実際より早く確定し、実際の確定まで再開なし / false_end: 確定した後に再開が来た /
    cancelled: 仮 grace の内に再開し、短縮しても取り消せた / superseded: 仮 grace の内に次の
    END（EAGER は次の EAGER も）が来て数え直し / same: 実際の確定も仮 grace 以内 /
    None: 結果不明。確定せずに満了した記録（expired）は、満了から実際の確定までの再開を
    追えていないので、ここに含める。grace ちょうどの chunk のイベントは、エンジンと同じく
    確定より先に見る。
    """
    if rec['outcome'] not in ('resumed', 'expired', 'committed'):
        return None, None
    if rec['next'] is not None and rec['next'] <= grace:
        return 'superseded', None
    if rec['outcome'] == 'expired':
        return None, None
    if rec['outcome'] == 'resumed':
        return ('false_end' if rec['resumed'] > grace else 'cancelled'), None
    if rec['waited'] <= grace:
        return 'same', 0
    return 'early', rec['waited'] - grace


def _audit_only(method):
    """計測の例外で音声処理を止めない。途中の記録は捨て、件数だけ残す（traceback は初回だけ）。"""
    @functools.wraps(method)
    def guarded(self, *args):
        try:
            method(self, *args)
        except Exception:
            self.errors += 1
            self.open = []
            self.until = None
            self._forget_previous()
            self.gap = True
            if self.errors == 1:
                log.exception('end audit failed; audio continues')
    return guarded


class VoiceLog:
    """どの音声がいつ鳴ったかの記録を、専用のファイルへ別スレッドで書く（計測だけ）。

    送る音声に id を付け、再生状態と一緒に返ってきた id を記録する。put は音声処理のロックの中で
    呼ばれるので、待たず、例外も返さない。logging を通すと、出力先が詰まったときに同じ handler を使う
    ほかのログまで待つため、使わない。directory を決めて start するまでは何も書かない。
    """

    def __init__(self):
        self.token = uuid4().hex[:8]    # engine の起動ごとに変わる。別の起動の音声と混同しない
        self.serial = itertools.count(1)
        self.directory = None
        self.queue = queue.Queue(maxsize=1000)
        self.thread = None
        self.shadow = None              # 送った音声を渡す VAP のシャドー記録。None なら無効

    def next_id(self):
        return '%s-%d' % (self.token, next(self.serial))

    def start(self):
        if self.thread is None:
            self.thread = threading.Thread(target=self._loop, name='voice-log', daemon=True)
            self.thread.start()

    def put(self, state, voice):
        if self.directory is None:
            return
        try:
            now = datetime.now().isoformat(' ', 'milliseconds').replace('.', ',')
            self.queue.put_nowait('%s voice %s %s\n' % (now, state, voice or '?'))
        except Exception:  # noqa: BLE001  あふれた分は捨てる。集計では「確認できない」になる
            pass

    def _loop(self):
        while True:
            line = self.queue.get()
            try:
                self.directory.mkdir(parents=True, exist_ok=True)
                with open(self.directory / (self.token + '.log'), 'a', encoding='utf-8') as out:
                    out.write(line)
            except Exception:  # noqa: BLE001  書けなかった分も、集計では「確認できない」になる
                pass
            finally:
                self.queue.task_done()


VOICE_LOG = VoiceLog()


class EndAudit:
    """EAGER / END ごとに確信度を残し、grace 内に発話が再開したか（誤 END）を記録する。

    計測だけで、確定・取消しの判断には使わない。確信度は ATD の 8 クラス probs から取る
    （p はその chunk、p2 は前の chunk との合算で、aggregator が閾値 0.6 と比べる値）。
    resumed は END / EAGER から何 chunk 後に TAKEN / RESUMED が来たか（窓内に無ければ None）。
    窓は「エンジンが実際に確定を待っている間」: 通常ターンは END の grace、訂正は END の grace
    （先行生成中は provisional_grace_chunks）と EAGER の確認窓。待ちが無い間は、起点から
    window chunk（EAGER の確認窓と同じ 4）で満了とする。後続の END が待ちを始めれば、先の
    EAGER の窓もその待ちが終わるまで延びる。
    outcome は観測の閉じ方: resumed（誤 END）/ expired（待ちの無いまま窓を満了）/
    committed（ターン・訂正が確定。END の grace 満了による確定を含む）/ unknown（リセットや、短縮した後のマイクの停止で打ち切り。誤 END 率の分母に入れない）/
    outside（grace の適用外の model モード。確信度だけ残し、再開は観測しない）。
    waited は閉じるまでの chunk 数、next は数え直しになる次の END / EAGER までの chunk 数。
    fast は、VAP の予測で猶予を短縮して確定したときの、起点から確定までの chunk 数（短縮しなければ
    None）。fast_p は使った予測値、fast_ms は END の判定から確定までの実時間。短縮した記録は確定では
    閉じず、元の猶予の終わりまで観測する。fast があって resumed なら、短縮したための誤 END。
    1 回の短縮で fast が付くのは、確定に使った END の 1 件だけ（先行する EAGER や、数え直しになった
    END は、同じ所まで観測するが付かない）。
    event が early の記録は、ATD の END を待たずに確定した早期 END。ATD の判定ではないので確信度は無い。
    voice_ms は、通常ターンの確定に使った END / 早期 END で、声が止まってから確定までの実時間。
    shadow は確信度から決めた仮 grace、sh_result / sh_saved はそれで確定していた場合の結果。
    """

    def __init__(self, window=4, keep=200):
        self.window = window
        self.keep = keep
        self.open = []
        self.records = []
        self.counts = {}
        self._forget_previous()
        self.errors = 0
        self.until = None       # 短縮して確定した記録を、どの chunk まで観測するか
        self.shadow = None      # VAP のシャドー記録（vap_shadow.py）。None なら何もしない

    def _forget_previous(self):
        self.prev_probs = None
        self.prev_pcm = b''
        self.quiet = 0
        self.gap = False        # 直前の chunk の計測が例外で抜けたか

    @_audit_only
    def observe(self, chunk, event, result, pcm, kind):
        if event in (TAKEN, RESUMED):
            for rec in self.open:
                rec['resumed'] = chunk - rec['chunk']
                rec['by'] = 'taken' if event == TAKEN else 'resumed'
            self.until = None
            self._close(lambda rec: True, 'resumed', chunk)
        probs = getattr(result, 'probs', None)
        if probs is not None and len(probs) != len(ATD_TURN_ORDER):
            probs = None
        if event in (EAGER, END):
            for rec in self.open:
                if rec['next'] is None and (event == END or rec['event'] == 'eager'):
                    rec['next'] = chunk - rec['chunk']
            rec = self._record(chunk, event, result, probs, pcm, kind or 'outside')
            if kind is None:
                self._close_now(rec, 'outside', chunk)
            else:
                self.open.append(rec)
                if self.shadow is not None:
                    self.shadow.opened(rec)
        raw = getattr(result, 'raw_token', None)
        if raw != BG_SILENT:
            self.quiet = 0
        elif self.gap or self.quiet is None:
            self.quiet = None   # 抜けた chunk から続く無音は、長さが分からない
        else:
            self.quiet += 1
        self.prev_probs = probs
        self.prev_pcm = pcm
        self.gap = False

    def _record(self, chunk, event, result, probs, pcm, kind):
        column = ATD_TURN_ORDER.index(event)
        p = p2 = p_end = p_eager = None
        if probs is not None:
            p = probs[column]
            if not self.gap:    # 直前の chunk が抜けていれば、合算は作れない（確信度なし）
                p2 = p + (self.prev_probs[column] if self.prev_probs is not None else 0.0)
            p_end = probs[ATD_TURN_ORDER.index(END)]
            p_eager = probs[ATD_TURN_ORDER.index(EAGER)]
        raw = getattr(result, 'raw_token', None)
        return {'kind': kind, 'event': 'end' if event == END else 'eager', 'chunk': chunk,
                'p': p, 'p2': p2, 'p_end': p_end, 'p_eager': p_eager,
                'raw': raw.strip('<|>') if raw else None,
                'rule': (getattr(result, 'state_machine_rule', None)
                         or getattr(result, 'aggregator_rule', None)),
                'rms': _rms_dbfs(pcm), 'prev_rms': _rms_dbfs(self.prev_pcm),
                'quiet': None if self.gap else self.quiet, 'resumed': None, 'by': None, 'outcome': None,
                'waited': None, 'next': None, 'shadow': shadow_grace(p2),
                'sh_result': None, 'sh_saved': None,
                'fast': None, 'fast_p': None, 'fast_ms': None, 'voice_ms': None}

    @_audit_only
    def expire(self, chunk, waiting):
        """chunk の処理の終わりに呼ぶ。エンジンが確定を待っていなければ、窓を過ぎた記録を閉じる。"""
        if self.until is not None:
            if chunk >= self.until:
                self.settle(chunk)
        elif not waiting:
            self._close(lambda rec: chunk - rec['chunk'] >= self.window, 'expired', chunk)

    @_audit_only
    def shorten(self, end, chunk, until, p, ms, voice_ms=None):
        """end の END を、VAP の予測で短縮して確定した。元の猶予が終わる until まで、再開を見続ける。"""
        self.until = until
        for rec in self.open:
            if (rec['event'], rec['chunk']) == ('end', end):
                rec['fast'], rec['fast_p'], rec['fast_ms'] = chunk - end, round(p, 3), ms
                rec['voice_ms'] = voice_ms

    @_audit_only
    def early(self, chunk, until, p, voice_ms):
        """ATD の END を待たずに確定した。chunk は最後に判定した chunk。until まで再開を見続ける。"""
        self.until = until
        rec = {**self._record(chunk, END, None, None, b'', 'turn'), 'event': 'early', 'quiet': None,
               'rms': None, 'prev_rms': None, 'shadow': None,
               'fast': 0, 'fast_p': round(p, 3), 'fast_ms': 0, 'voice_ms': voice_ms}
        self.open.append(rec)
        if self.shadow is not None:
            self.shadow.opened(rec)

    @_audit_only
    def extend(self, until):
        """早期 END の後に ATD の END が来た。元の猶予の終わりが until に決まった。"""
        if self.until is not None:
            self.until = until

    @_audit_only
    def full(self, end, voice_ms):
        """end の END を、猶予の満了で確定した。"""
        for rec in self.open:
            if (rec['event'], rec['chunk']) == ('end', end):
                rec['voice_ms'] = voice_ms

    @_audit_only
    def settle(self, chunk):
        """ターン・訂正が確定した。窓の途中でも、その後の発話は再開ではないので閉じる。"""
        self.until = None
        self._close(lambda rec: True, 'committed', chunk)

    @_audit_only
    def abandon(self, chunk):
        """元の猶予の終わりを待たずに観測をやめた。再開したかは結果不明とし、以後の発話は数えない。"""
        self.until = None
        self._close(lambda rec: True, 'unknown', chunk)

    @_audit_only
    def reset(self):
        """エンジンのリセット（chunk 番号と ATD も初期化される）。窓の途中の記録は結果不明。"""
        self._forget_previous()
        self.until = None
        self._close(lambda rec: True, 'unknown')

    def _close(self, done, outcome, chunk=None):
        still = []
        for rec in self.open:
            if done(rec):
                self._close_now(rec, outcome, chunk)
            else:
                still.append(rec)
        self.open = still

    def _close_now(self, rec, outcome, chunk):
        rec['outcome'] = outcome
        rec['waited'] = None if chunk is None else chunk - rec['chunk']
        if rec['shadow'] is not None:
            rec['sh_result'], rec['sh_saved'] = shadow_result(rec, rec['shadow'])
        self.records = (self.records + [rec])[-self.keep:]
        if self.shadow is not None:
            self.shadow.closed(rec)
        count = self.counts.setdefault('%s/%s' % (rec['kind'], rec['event']),
                                       {'n': 0, 'resumed': 0})
        if outcome in ('unknown', 'outside'):
            # 再開を観測できていない。誤 END 率の分母（n）には入れない。
            count[outcome] = count.get(outcome, 0) + 1
        else:
            count['n'] += 1
            count['resumed'] += outcome == 'resumed'
        log.info('end audit %s', ' '.join(
            '%s=%s' % (key, _audit_value(rec[key]))
            for key in ('kind', 'event', 'chunk', 'p', 'p2', 'p_end', 'p_eager', 'raw',
                        'rule', 'rms', 'prev_rms', 'quiet', 'resumed', 'by', 'outcome',
                        'waited', 'next', 'shadow', 'sh_result', 'sh_saved',
                        'fast', 'fast_p', 'fast_ms', 'voice_ms')))

    def summary(self):
        counts = {key: dict(value) for key, value in self.counts.items()}
        return {**counts, 'errors': self.errors} if self.errors else counts


def _audit_value(value):
    if value is None:
        return '-'
    if isinstance(value, float):
        return '%.3f' % value
    return str(value)


class TurnPolicy:
    """ATD のイベントから「いつ確定するか・いつ止めるか」だけを決める（音声モデルに依存しない）。"""

    def __init__(self, grace_chunks=4):
        self.grace_chunks = grace_chunks
        self.end_pending = None   # 誤 end の猶予中なら、その chunk 番号
        self.grace_cancelled = 0
        self.barge_ins = 0
        self.backchannels = 0

    def reset(self):
        self.end_pending = None

    def on_event(self, event, *, chunk, mode, playing):
        """戻り値は 'finalize' / 'barge_in' / 'backchannel' / None。

        mode は ATD が見る状態（'user' か 'model'）。誤 end の取消しは user の間だけ行う。
        """
        if event == END:
            if mode == 'user':
                self.end_pending = chunk
            return None
        if event in (TAKEN, RESUMED):
            if mode == 'user':
                if self.end_pending is not None:
                    # 途中の沈黙で出た end を、話し続けた合図で取り消す（S2 の 1.28s grace）。
                    log.info('end cancelled by %s (chunk %d)', event, chunk)
                    self.end_pending = None
                    self.grace_cancelled += 1
                return None
            if mode == 'model':
                self.barge_ins += 1
                return 'barge_in'
            return None
        if event == BACKCHANNEL:
            # 相づちでは止めない・確定もしない（生成を続ける）。
            self.backchannels += 1
            return 'backchannel'
        return None

    def due(self, chunk):
        """猶予が満了して確定してよければ True（呼ぶと待ち状態を消す）。"""
        if self.end_pending is None:
            return False
        if chunk - self.end_pending >= self.grace_chunks:
            self.end_pending = None
            return True
        return False


class ClauseSynthesizer:
    """speech.cpp / irodori-cpu の常駐 worker で文節を合成する（送るのは WAV だけ）。"""

    def __init__(self, binary, model, device='gpu', steps=24, reference=None, seed=42,
                 threads=14, on_message=None, ack_phrases=None, backend='speech',
                 codec_decoder=None, instructions=None, tag_prefix=None, wrap_tag=None,
                 pre_ack_phrases=None, pause_sentence_s=0.0, pause_comma_s=0.0,
                 interjections=None, clip_cache=None):
        self.binary = os.path.expanduser(binary)
        self.model = model
        self.backend = backend
        self.device = device
        self.steps = steps
        self.codec_decoder = codec_decoder
        # Irodori-TTS v5 の合わせ技: Style caption（instructions）＋文頭の [] 演技タグ
        # ＋ <> 囲みタグ。感情タグ単体だと棒読みになりやすいため3点セットで固定する。
        self.instructions = instructions or None
        self.tag_prefix = tag_prefix or None
        self.wrap_tag = wrap_tag or None
        self.reference = os.path.expanduser(reference) if reference else None
        self.seed = seed
        self.threads = threads
        self.q = queue.Queue()
        self.lock = threading.Lock()
        # 送出と取消しの順序を決めるロック。cancel から戻った後に、取り消した音声は出ない。
        # 送出先が draft_lock を取るので、draft_lock を持ったまま取らないこと。
        self.delivery = threading.RLock()
        self.epoch = 0
        self.serial = 0
        self.stop = False
        self.errors = []
        self.timings = []
        self.active_id = None
        self.on_message = on_message
        self.on_start = None        # 文節の合成を始めたとき（遅延の計測用）
        self.trace_job = lambda: None   # 予約した時点の返答の番号（遅延の計測用）
        self.jobs = set()           # 有効な合成の id。取り消すと外れ、合成も配送もしない。
        self.worker = None
        self.sample_rate = 48000
        self.startup_s = None
        self.ack_phrases = list(ack_phrases or DEFAULT_ACK_PHRASES)
        self.ack_wavs = []          # [(text, wav)]。起動時に合成して、割り込みで即返す。
        self.ack_startup_s = None
        self.pre_ack_phrases = list(pre_ack_phrases or ())    # 空なら起動時に合成しない
        self.pre_ack_wavs = []      # [(text, wav)]。END の猶予中に先に鳴らす相づち。
        self.pause_sentence_s = pause_sentence_s    # 返答の文節の後に置く無音（0 で無効）
        self.pause_comma_s = pause_comma_s
        self.interjections = interjections          # 感嘆語の事前生成（None で無効）
        self.clip_cache = clip_cache                # 事前生成のディスクキャッシュ（None で無効）
        self.clip_queue = collections.deque()       # まだ用意していない (req_id, entry, 候補)
        self.clip_stats = {'cached': 0, 'made': 0, 'failed': 0}
        self.clip_started = None
        self.clip_worker = None             # 感嘆語を作っている間だけ動く、別の worker
        self.may_prepare = lambda: True     # 会話の合間だけ生成するための条件（main で設定）
        self.clip_thread = threading.Thread(target=self._clip_loop, daemon=True)
        self.thread = threading.Thread(target=self._synth_loop, daemon=True)

    def _launch(self):
        cmd = [self.binary, 'worker', self.model,
               '--seed', str(self.seed), '--steps', str(self.steps)]
        if self.backend == 'speech':
            cmd += ['--device', self.device]
        elif self.backend != 'irodori-cpu':
            raise ValueError('unknown TTS backend: %r' % self.backend)
        if self.reference:
            cmd += ['--add-voice', 'reference=' + self.reference, '--voice', 'reference']
        else:
            cmd += ['--voice', 'none']
        if self.backend == 'irodori-cpu' or self.device == 'cpu':
            cmd += ['--threads', str(self.threads)]
        if self.codec_decoder:
            cmd += ['--codec-decoder', self.codec_decoder]
        self.worker = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                       stderr=subprocess.PIPE)

    def _wait_ready(self):
        line = self.worker.stdout.readline()
        if not line:
            err = self.worker.stderr.read().decode('utf-8', 'replace')[-800:]
            raise RuntimeError('speech worker did not start: ' + err)
        ready = json.loads(line.decode('utf-8'))
        if ready.get('type') != 'ready':
            raise RuntimeError('unexpected speech worker ready line: %r' % (ready,))
        self.sample_rate = int(ready.get('model', {}).get('sample_rate', 48000))

    def start(self):
        t0 = time.perf_counter()
        self._launch()
        self._wait_ready()
        self.startup_s = round(time.perf_counter() - t0, 3)
        # 相づちは待ち時間を稼ぐためのものなので、起動時に合成しておく（再生時は送るだけ）。
        t_ack = time.perf_counter()
        for index, text in enumerate(self.ack_phrases):
            wav, _timing = self._synthesize('ack_%d' % index, text, self.epoch)
            if wav is not None:
                self.ack_wavs.append((text, wav))
        for index, text in enumerate(self.pre_ack_phrases):
            wav, _timing = self._synthesize('pre_ack_%d' % index, text, self.epoch)
            if wav is not None:
                self.pre_ack_wavs.append((text, wav))
        self.ack_startup_s = round(time.perf_counter() - t_ack, 3)
        self._queue_interjections()
        self.thread.start()
        if self.clip_queue:
            self.clip_thread.start()

    def _queue_interjections(self):
        """感嘆語の用意を予約する。起動も返答の合成も待たせず、別のスレッドで進める。"""
        if self.interjections is None:
            return
        self.clip_started = time.perf_counter()
        self.clip_queue.extend(
            ('bank_%d_%s' % (index, candidate), entry, candidate)
            for index, entry in enumerate(self.interjections.entries) for candidate in entry.use)

    def _clip_loop(self):
        try:
            self._load_cached_clips()
            while self.clip_queue and not self.stop:
                if self._clips_must_yield():
                    time.sleep(0.05)
                else:
                    self._make_clips()
        except Exception:  # noqa: BLE001  感嘆語が作れなくても、その場の合成で続ける
            log.exception('interjection preparation stopped')
            self.clip_queue.clear()
            return
        if not self.stop:
            log.info('interjection bank ready: %d cached, %d made, %d failed in %.1fs',
                     self.clip_stats['cached'], self.clip_stats['made'], self.clip_stats['failed'],
                     time.perf_counter() - self.clip_started)

    def _load_cached_clips(self):
        for item in list(self.clip_queue) if self.clip_cache is not None else ():
            _req_id, entry, candidate = item
            wav = self.clip_cache.load(self._clip_key(entry, candidate), self.sample_rate)
            if wav is not None:
                self.clip_queue.remove(item)
                self._add_clip(entry, candidate, wav, 'cached')

    def _add_clip(self, entry, candidate, wav, source):
        self.clip_stats[source] += 1
        self.interjections.add(entry, candidate, wav)

    def _clips_must_yield(self):
        """会話が始まった（または終了する）ので、感嘆語を作ってはいけないか。"""
        return self.stop or bool(self.jobs) or not self.may_prepare()

    def _make_clips(self):
        """残りの感嘆語を、返答とは別の worker で作る。会話が始まったら worker ごと止める。

        worker は 1 件の合成を途中で打ち切れない。返答と同じ worker で作ると、返答が
        その終わりを待つことになる。止めた分は clip_queue に残り、会話の合間に作り直す。
        """
        maker = ClauseSynthesizer(
            self.binary, self.model, device=self.device, steps=self.steps,
            reference=self.reference, seed=self.seed, threads=self.threads, backend=self.backend,
            codec_decoder=self.codec_decoder, instructions=self.instructions,
            tag_prefix=self.tag_prefix, wrap_tag=self.wrap_tag)
        maker._launch()
        try:
            with self.lock:
                self.clip_worker = maker.worker
                if self._clips_must_yield():
                    self._stop_clips()
            try:
                maker._wait_ready()
            except (RuntimeError, ValueError):
                if self.clip_worker is None:
                    return      # 起動中に会話が始まって止めた
                raise
            while self.clip_queue:
                req_id, entry, candidate = self.clip_queue[0]
                wav = maker.synthesize_candidate(req_id, entry, candidate)
                if wav is None and self.clip_worker is None:
                    return
                self.clip_queue.popleft()
                if wav is None:
                    self.clip_stats['failed'] += 1
                    log.warning('interjection %s/%s was not prepared', entry.name, candidate)
                    continue
                if self.clip_cache is not None:
                    self.clip_cache.save(self._clip_key(entry, candidate), wav)
                self._add_clip(entry, candidate, wav, 'made')
        finally:
            with self.lock:
                self._stop_clips()
            maker.worker.kill()
            maker.worker.wait()

    def _stop_clips(self):
        """感嘆語の worker をすぐ止める（self.lock の中で呼ぶ）。"""
        worker, self.clip_worker = self.clip_worker, None
        if worker is not None:
            worker.kill()

    def _clip_key(self, entry, candidate):
        """音を決める設定のハッシュ。どれかが変わった候補だけ作り直しになる。"""
        seed, tag = entry.spec(candidate, self.seed)
        return self.clip_cache.key(
            files=(self.binary, self.reference), backend=self.backend, model=self.model,
            device=self.device, codec_decoder=self.codec_decoder, steps=self.steps, seed=seed,
            instructions=self.instructions, text=self._tts_text(entry.text, tag))

    def synthesize_candidate(self, req_id, entry, candidate):
        """感嘆語の候補を 1 つ合成する（試聴用の書き出しと engine で同じ音になる）。"""
        seed, tag = entry.spec(candidate, self.seed)
        wav, _timing = self._synthesize(req_id, entry.text, self.epoch, seed=seed, tag=tag)
        return wav

    def commit(self, spoken, tagged, *, speculative=False):
        """合成を予約する。spoken は読み上げる文（タグ除去済み）、tagged は身ぶりタグ付きの文。"""
        if PUNCT_ONLY.match(spoken or ''):
            # 「!」だけの文節（文節分割をまたいだ連続句読点）は合成しない。
            # 演技タグ付きで合成するとテキストに無い音が入る。
            return None
        with self.lock:
            self.serial += 1
            item = (self.serial, self.epoch, spoken, tagged, speculative, self.trace_job())
            self.jobs.add('c%d_%d' % item[:2])
            self._stop_clips()      # 返答の合成と CPU を取り合わせない
        self.q.put(item)
        return item[0]

    def cancel(self):
        """全部取り消す。戻った後に、取り消した音声は送出されない。"""
        with self.delivery, self.lock:
            self.epoch += 1
            self.jobs = set()
            active = self.active_id
        while True:
            try:
                self.q.get_nowait()
                self.q.task_done()
            except queue.Empty:
                break
        # 合成中の id だけを取り消す（worker が待機中なら cancel は送らない）。
        if active is not None:
            self._send({'type': 'cancel', 'id': active})

    def has_clip(self, spoken):
        """事前生成した感嘆語をそのまま使う文節か。"""
        return self.interjections is not None and self.interjections.ready(spoken)

    @property
    def busy(self):
        """合成中・合成待ちの文節があるか。"""
        with self.lock:
            return bool(self.jobs)

    def waiting(self, serials):
        """指定した番号のうち、まだ送り出していない（取り消しも失敗もしていない）ものがあるか。"""
        with self.lock:
            return any('c%d_%d' % (serial, self.epoch) in self.jobs for serial in serials)

    def cancel_jobs(self, serials):
        """指定した番号の合成だけを取り消す（ほかの文節は残す）。"""
        with self.delivery, self.lock:
            ids = {'c%d_%d' % (serial, self.epoch) for serial in serials}
            self.jobs -= ids
            active = self.active_id
        if active in ids:
            self._send({'type': 'cancel', 'id': active})

    def _send(self, obj):
        proc = self.worker
        if proc is None or proc.poll() is not None:
            return
        try:
            proc.stdin.write((json.dumps(obj, ensure_ascii=False) + '\n').encode('utf-8'))
            proc.stdin.flush()
        except (BrokenPipeError, ValueError):
            pass

    def _synth_loop(self):
        while not self.stop:
            try:
                serial, epoch, spoken, tagged, speculative, trace_job = self.q.get(timeout=0.05)
            except queue.Empty:
                with self.lock:
                    if self._clips_must_yield():
                        self._stop_clips()      # 話しかけられた。返答の合成より前に空けておく。
                continue
            req_id = 'c%d_%d' % (serial, epoch)
            try:
                with self.lock:
                    if req_id not in self.jobs:
                        continue
                if self.on_start is not None:
                    self.on_start(trace_job)
                # 感嘆語も同じ列を通す（前の文節を追い越さず、取消しも同じに効く）。
                clip = self.interjections.take(spoken) if self.interjections else None
                if clip is not None:
                    wav, timing = clip[2], dict(ttfa_ms=0.0, synth_ms=0.0)
                    log.info('interjection %r from bank (%s/%s)', spoken[:40], *clip[:2])
                else:
                    wav, timing = self._synthesize(req_id, spoken, epoch)
                with self.lock:
                    if req_id not in self.jobs:
                        continue        # 合成中に取り消された。できていても配らない。
                if wav is None:
                    log.warning('synthesis failed: %r (%s)', spoken[:40], self.errors[-1:] or '')
                    continue
                pause = max(0.0, pause_after(spoken, self.pause_sentence_s, self.pause_comma_s))
                wav = pad_wav(wav, pause)
                timing['audio_s'] = round(_wav_seconds(wav), 2)
                self.timings.append(timing)
                log.info('synthesized %r audio=%ss ttfa=%sms', spoken[:40], timing['audio_s'],
                         timing['ttfa_ms'])
                # pause_s は末尾に足した無音。再生側は、声の終わりを再生の終わりとして扱う。
                message = {'type': 'clause', 'seq': serial, 'text': tagged,
                           'spoken': spoken, 'speculative': speculative,
                           'trace_job': trace_job, 'pause_s': pause,
                           'wav': base64.b64encode(wav).decode('ascii'), **timing}
                with self.delivery:
                    with self.lock:
                        if req_id not in self.jobs:
                            continue    # 送る直前に取り消された
                    self._emit(message)
            except Exception:  # noqa: BLE001  1 文節の失敗で常駐を止めない
                log.exception('synthesis loop failed')
            finally:
                with self.lock:
                    self.jobs.discard(req_id)
                self.q.task_done()

    def _tts_text(self, text, tag=None):
        """worker へ渡す合成用テキスト。表示・履歴の文は変えない。

        tag を渡すと、普段の演技タグと囲みタグの代わりにそれだけを付ける。
        """
        if tag:
            return tag + ' ' + text
        if self.wrap_tag:
            text = '<%s>%s</%s>' % (self.wrap_tag, text, self.wrap_tag)
        if self.tag_prefix:
            text = self.tag_prefix + ' ' + text
        return text

    def _synthesize(self, req_id, text, epoch, seed=None, tag=None):
        t0 = time.perf_counter()
        ttfa = None
        parts = []
        with self.lock:
            # 取り出してから送るまでの間に取り消された文節は、worker へ送らない。
            if epoch != self.epoch or (req_id.startswith('c') and req_id not in self.jobs):
                return None, None
            self.active_id = req_id
            # cancel と同じロックの中で送る（cancel が先なら epoch 不一致で送らない）。
            request = {'type': 'synthesize', 'id': req_id, 'text': self._tts_text(text, tag),
                       'seed': self.seed if seed is None else seed, 'steps': self.steps}
            if self.instructions:
                request['instructions'] = self.instructions
            self._send(request)
        try:
            while True:
                line = self.worker.stdout.readline()
                if not line:
                    self.errors.append('speech worker closed the connection')
                    return None, None
                try:
                    msg = json.loads(line.decode('utf-8'))
                except ValueError:
                    continue
                if msg.get('id') != req_id:
                    continue
                kind = msg.get('type')
                if kind == 'chunk':
                    if ttfa is None:
                        ttfa = round((time.perf_counter() - t0) * 1000, 1)
                    parts.append(base64.b64decode(msg['pcm']))
                elif kind in ('end', 'error', 'cancelled'):
                    if kind != 'end':
                        if kind == 'error':
                            self.errors.append(str(msg.get('error')))
                        return None, None
                    break
        finally:
            with self.lock:
                if self.active_id == req_id:
                    self.active_id = None
        wav = self._wav(b''.join(parts))
        return wav, dict(ttfa_ms=ttfa, synth_ms=round((time.perf_counter() - t0) * 1000, 1),
                         audio_s=round((len(wav) - 44) / 2 / self.sample_rate, 2))

    def _wav(self, pcm):
        buf = io.BytesIO()
        with wave.open(buf, 'wb') as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(self.sample_rate)
            w.writeframes(pcm)
        return buf.getvalue()

    def _emit(self, message):
        if self.on_message is not None:
            self.on_message(message)

    def close(self):
        self.stop = True
        with self.lock:
            self._stop_clips()
        self.thread.join(timeout=2)
        proc = self.worker
        if proc is not None:
            try:
                proc.stdin.close()
            except Exception:  # noqa: BLE001
                pass
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


class TranscriptWorker:
    """確定したユーザー音声を、次のターンのテキスト履歴にする（音声トークンを畳む）。

    speech.cpp の parakeet を 1 ターンごとに呼ぶ。応答の生成とは別スレッドなので、
    返答の待ち時間には影響しない。ASR が失敗しても履歴に音声を残さないだけ。
    """

    def __init__(self, binary, model, device='cpu', threads=4, timeout=30):
        self.binary = os.path.expanduser(binary)
        self.model = model
        self.device = device
        self.threads = threads
        self.timeout = timeout
        self.q = queue.Queue(maxsize=4)
        self.stop = False
        self.errors = []
        self.results = 0
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def submit(self, pcm, callback):
        if not self.model or not pcm:
            return False
        try:
            self.q.put_nowait((pcm, callback))
            return True
        except queue.Full:
            return False

    def _loop(self):
        import tempfile
        while not self.stop:
            try:
                pcm, callback = self.q.get(timeout=0.1)
            except queue.Empty:
                continue
            path = None

            def finish(text):
                # 失敗しても表示側の「聞き取り中」を残さない（空文字で閉じる）。
                try:
                    callback(text)
                except Exception:  # noqa: BLE001
                    log.exception('transcript callback failed')

            try:
                with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as handle:
                    path = handle.name
                with wave.open(path, 'wb') as w:
                    w.setnchannels(1)
                    w.setsampwidth(2)
                    w.setframerate(SR)
                    w.writeframes(pcm)
                cmd = [self.binary, 'asr', self.model, '--format', 'text',
                       '--device', self.device]
                if self.device == 'cpu':
                    cmd += ['--threads', str(self.threads)]
                cmd.append(path)
                env = dict(os.environ, HF_HUB_DISABLE_IMPLICIT_TOKEN='1')
                out = subprocess.run(cmd, capture_output=True, timeout=self.timeout, env=env)
                if out.returncode not in (0, 3):
                    self.errors.append(out.stderr.decode('utf-8', 'replace')[-200:])
                    finish('')
                    continue
                lines = out.stdout.decode('utf-8', 'replace').strip().splitlines()
                text = lines[0].strip() if lines else ''
                self.results += 1
                log.info('transcript: %r', text[:80])
                finish(text)
            except Exception as exc:  # noqa: BLE001  ASR の失敗で会話を止めない
                self.errors.append('%s: %s' % (type(exc).__name__, exc))
                log.warning('transcript failed: %s', exc)
                finish('')
            finally:
                if path is not None:
                    try:
                        os.unlink(path)
                    except OSError:
                        pass
                self.q.task_done()

    def close(self):
        self.stop = True
        self.thread.join(timeout=2)


class StreamingTranscriber:
    """発話の途中経過（partial）を出しながら、確定文を返す ASR（speech.cpp 0.20.0 の Haas-ja-v1.5）。

    `speech asr MODEL - --vad silero-vad --format json` を常駐させ、stdin へ 16kHz PCM を流す。
    OpenAI Realtime 形式のイベント（speech_started / transcription.delta / transcription.completed）
    を読み、発話中のテキストを `on_partial(cell, text)` で逐次知らせる。確定文は、従来の
    `TranscriptWorker` と同じ `submit(pcm, callback)` で返す（セッション側の呼び方は変えない）。

    音声は「ユーザーの発話中」だけ流す。ATD のターン確定時に 0.6 秒の無音を足して VAD の
    region を閉じるので、region は ATD のターン（訂正を含む）と 1 対 1 以上で対応する。
    返答中は何も流さないため、CPU は生成・tick と競合しない。ASR が落ちても会話は止めず、
    確定文は空（画面は「聞き取れませんでした」）になる。
    """

    TAIL_SILENCE_S = 0.6       # ターン終端で流す無音（VAD の min_silence 100ms + 余裕）
    SETTLE_S = 1.6             # 確定文を待つ上限。過ぎたら途中経過のまま返す。
    QUIET_S = 0.15             # 閉じた直後は、届いている途中のイベントを先に処理させる。
    MAX_BACKLOG_S = 10.0       # 書き込み待ちの音声。溢れたら新しい分を捨てる。
    MAX_TURNS = 8              # 未返却のターン保持数（取りこぼしの保険）

    def __init__(self, binary, model, *, vad='silero-vad', device='cpu', threads=4,
                 chunk_ms=160, right_context_ms=640, transcript_mode='intended',
                 settle_s=SETTLE_S, silence_s=TAIL_SILENCE_S, child=None):
        self.binary = os.path.expanduser(binary)
        self.model = model
        self.vad = vad
        self.device = device
        self.threads = threads
        self.chunk_ms = chunk_ms
        self.right_context_ms = right_context_ms
        self.transcript_mode = transcript_mode
        self.settle_s = settle_s
        self.silence_s = silence_s
        self.on_partial = None       # (cell, text) -> None
        self.lock = threading.Lock()
        self.write_q = queue.Queue()
        self.backlog = 0
        self.turns = []
        self.done_items = set()
        self.turn_seq = 0
        self.active = None
        self.position = 0            # stdin へ流した PCM のサンプル数
        self.alive = child is not None
        self.stop = False
        self.errors = []
        self.partials = 0
        self.finals = 0
        self.dropped = 0
        self.restarts = 0
        self.child = child
        self.reader = None
        self.writer = None
        if child is None:
            self._spawn()
        else:
            self._start_threads()

    # ---- 起動・停止 ----

    def _command(self):
        cmd = [self.binary, 'asr', self.model, '-', '--vad', self.vad, '--format', 'json',
               '--rate', str(SR), '--chunk-size-ms', str(self.chunk_ms),
               '--right-context-ms', str(self.right_context_ms),
               '--transcript-mode', self.transcript_mode, '--device', self.device]
        if self.device == 'cpu':
            cmd += ['--threads', str(self.threads)]
        return cmd

    def _spawn(self):
        env = dict(os.environ, HF_HUB_DISABLE_IMPLICIT_TOKEN='1')
        t0 = time.perf_counter()
        self.child = subprocess.Popen(self._command(), stdin=subprocess.PIPE,
                                      stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
        self.alive = True
        self.started_at = time.perf_counter()
        if self.reader is None:
            self._start_threads()
        else:
            # writer / timer は既存のものを再利用する。再起動のたびに stdin へ書く
            # スレッドが増えると、同じ PCM を二重に書く可能性がある。
            self.reader = threading.Thread(target=self._read_loop, daemon=True)
            self.reader.start()
        log.info('streaming ASR started in %.2fs (%s, %s, %d ms chunks)',
                 self.started_at - t0, self.model, self.device, self.chunk_ms)

    def _start_threads(self):
        self.reader = threading.Thread(target=self._read_loop, daemon=True)
        self.writer = threading.Thread(target=self._write_loop, daemon=True)
        self.timer = threading.Thread(target=self._timer_loop, daemon=True)
        self.reader.start()
        self.writer.start()
        self.timer.start()

    def _restart(self):
        """落ちた常駐を 1 回だけ起こし直す（3 回で諦め、以後は ASR 無しで会話を続ける）。"""
        if self.restarts >= 3 or self.stop:
            return False
        self.restarts += 1
        try:
            self._spawn()
        except Exception as exc:  # noqa: BLE001
            self.errors.append('%s: %s' % (type(exc).__name__, exc))
            self.alive = False
            return False
        log.warning('streaming ASR restarted (%d)', self.restarts)
        return True

    def close(self):
        self.stop = True
        proc = self.child
        if proc is not None:
            try:
                proc.stdin.close()
            except Exception:  # noqa: BLE001
                pass
            try:
                proc.wait(timeout=5)
            except Exception:  # noqa: BLE001
                try:
                    proc.kill()
                except Exception:  # noqa: BLE001
                    pass
        with self.lock:
            turns = self.turns
            self.turns = []
        for turn in turns:
            if turn['callback'] is not None:
                self._deliver(turn)

    # ---- 入力 ----

    def begin_turn(self, cell=None):
        """ユーザーの発話が始まった。途中経過の行き先（cell）を決めて区間を開く。"""
        with self.lock:
            if not self.alive and not self._restart():
                return
            if self.active is not None and not self.active['closed']:
                self._close_turn(self.active)
            self.turn_seq += 1
            turn = {'id': self.turn_seq,
                    'start_ms': self.position * 1000 // SR, 'text': '', 'final': '',
                    'closed': False, 'closed_at': None, 'callback': None,
                    'submitted_at': None, 'delivered': False, 'cell': cell, 'items': set()}
            self.turns.append(turn)
            self.active = turn
            while len(self.turns) > self.MAX_TURNS:
                old = self.turns.pop(0)
                if old['callback'] is not None and not old['delivered']:
                    self._deliver(old)

    def feed(self, pcm):
        """発話中の PCM を流す（16kHz mono Int16LE）。発話の外では何もしない。"""
        if not pcm:
            return
        with self.lock:
            turn = self.active
            if not self.alive or turn is None or turn['closed']:
                return
            self.position += len(pcm) // 2
        self._enqueue(pcm)

    def end_turn(self):
        """発話が終わった。無音を足して VAD の region を閉じ、確定を待つ。"""
        with self.lock:
            if self.active is None:
                return
            turn = self.active
            self._close_turn(turn)
        self._enqueue(b'\x00\x00' * int(SR * self.silence_s))

    def _close_turn(self, turn):
        if turn['closed']:
            return
        turn['closed'] = True
        turn['closed_at'] = time.monotonic()
        if self.active is turn:
            self.active = None
        self.position += int(SR * self.silence_s)

    def _enqueue(self, pcm):
        with self.lock:
            if self.backlog + len(pcm) > int(self.MAX_BACKLOG_S * SR) * 2:
                self.dropped += len(pcm)
                return
            self.backlog += len(pcm)
        self.write_q.put(pcm)

    def _write_loop(self):
        while not self.stop:
            try:
                pcm = self.write_q.get(timeout=0.1)
            except queue.Empty:
                continue
            proc = self.child
            try:
                if proc is not None and proc.poll() is None:
                    proc.stdin.write(pcm)
                    proc.stdin.flush()
            except Exception as exc:  # noqa: BLE001  ASR の失敗で会話を止めない
                self.errors.append('%s: %s' % (type(exc).__name__, exc))
            finally:
                with self.lock:
                    self.backlog -= len(pcm)
                self.write_q.task_done()

    # ---- イベント ----

    def _read_loop(self):
        proc = self.child
        stream = proc.stdout
        for line in stream:
            line = line.strip()
            if not line:
                continue
            try:
                message = json.loads(line.decode('utf-8', 'replace'))
            except ValueError:
                continue
            try:
                self._on_event(message)
            except Exception:  # noqa: BLE001
                log.exception('streaming ASR event failed')
        if not self.stop:
            self.alive = False
            log.warning('streaming ASR stopped; conversation continues without partials')
            self._fail_pending()

    def _fail_pending(self):
        with self.lock:
            turns = list(self.turns)
            self.turns = []
            self.active = None
        for turn in turns:
            if turn['callback'] is not None and not turn['delivered']:
                self._deliver(turn)

    def _on_event(self, message):
        kind = message.get('type')
        item = message.get('item_id')
        if kind == 'input_audio_buffer.speech_started':
            self._on_started(item, int(message.get('audio_start_ms') or 0))
        elif kind == 'conversation.item.input_audio_transcription.delta':
            self._on_delta(item, str(message.get('delta') or ''))
        elif kind == 'conversation.item.input_audio_transcription.completed':
            self._on_completed(item, str(message.get('transcript') or ''))
        elif kind == 'conversation.item.input_audio_transcription.failed':
            self._on_completed(item, '')

    def _turn_for_start(self, start_ms):
        """その region が始まった時点で開いていたターンへ割り当てる。"""
        with self.lock:
            best = None
            for turn in self.turns:
                if turn['start_ms'] <= start_ms:
                    best = turn
            return best or self.active or (self.turns[-1] if self.turns else None)

    def _on_started(self, item, start_ms):
        turn = self._turn_for_start(start_ms)
        if turn is None:
            return
        with self.lock:
            turn['items'].add(item)

    def _on_delta(self, item, delta):
        if not delta:
            return
        with self.lock:
            if item in self.done_items:
                return
            turn = self._find_item(item)
            if turn is None or turn['delivered']:
                return
            turn['text'] += delta
            text = turn['text']
            cell = turn['cell']
            self.partials += 1
        if self.on_partial is not None and text:
            try:
                self.on_partial(cell, text)
            except Exception:  # noqa: BLE001
                log.exception('partial callback failed')

    def _on_completed(self, item, transcript):
        with self.lock:
            turn = self._find_item(item)
            if turn is None:
                return
            turn['items'].discard(item)
            self.done_items.add(item)
            if len(self.done_items) > 256:
                self.done_items.clear()
            if transcript:
                turn['final'] += transcript
                turn['text'] = turn['final']
            self.finals += 1
            ready = turn['closed'] and not turn['items']
            text = turn['text']
            cell = turn['cell']
            show = bool(text) and not turn['delivered']
        if ready:
            self._settle(turn)
        elif show and self.on_partial is not None:
            # 区切れた文は句読点まで確定した文で見せる（次の region の途中経過へ続く）。
            try:
                self.on_partial(cell, text)
            except Exception:  # noqa: BLE001
                log.exception('partial callback failed')

    def _find_item(self, item):
        for turn in reversed(self.turns):
            if item in turn['items']:
                return turn
        # speech_started を取り逃した（または別の region）ときは、開いているターンへ入れる。
        if self.active is not None:
            self.active['items'].add(item)
            return self.active
        if self.turns:
            self.turns[-1]['items'].add(item)
            return self.turns[-1]
        return None

    # ---- 確定 ----

    def submit(self, pcm, callback):
        """確定文を 1 ターンぶん受け取る（TranscriptWorker と同じ呼び方）。"""
        with self.lock:
            turn = next((t for t in self.turns if t['callback'] is None), None)
            if turn is None:
                turn = self.active or (self.turns[-1] if self.turns else None)
            if turn is None:
                self._call(callback, '')
                return True
            if turn['callback'] is None:
                turn['callback'] = callback
                turn['submitted_at'] = time.monotonic()
            # region が閉じていれば確定済み。まだなら、閉じたときかタイマーの期限で返す。
            quiet = turn['closed_at'] is not None and (time.monotonic() - turn['closed_at']
                                                       >= self.QUIET_S)
            ready = turn['closed'] and not turn['items'] and quiet
        if ready:
            self._settle(turn)
        return True

    def _settle(self, turn):
        with self.lock:
            if turn['delivered'] or turn['callback'] is None:
                return
            turn['delivered'] = True
            if turn in self.turns:
                self.turns.remove(turn)
        self._deliver(turn)

    def _deliver(self, turn):
        text = (turn['final'] or turn['text'] or '').strip()
        turn['delivered'] = True
        log.info('transcript (stream, %s): %r',
                 'final' if turn['final'] else 'partial', text[:80])
        self._call(turn['callback'], text)

    def _call(self, callback, text):
        if callback is None:
            return
        try:
            callback(text)
        except Exception:  # noqa: BLE001
            log.exception('transcript callback failed')

    def _timer_loop(self):
        while not self.stop:
            time.sleep(0.1)
            now = time.monotonic()
            expired = []
            with self.lock:
                for turn in list(self.turns):
                    if turn['callback'] is None or turn['delivered']:
                        continue
                    since = turn['closed_at'] if turn['closed'] else turn['submitted_at']
                    if since is not None and now - since >= self.settle_s:
                        expired.append(turn)
            for turn in expired:
                self._settle(turn)

    def drop_turns(self):
        """画面をクリアした／別のターンへ切り替えた。未返却のターンを捨てる。"""
        with self.lock:
            self.turns = []
            self.active = None

    def stats(self):
        with self.lock:
            return {'asr_stream': True, 'partials': self.partials, 'finals': self.finals,
                    'asr_dropped_bytes': self.dropped, 'asr_restarts': self.restarts,
                    'asr_open_turns': len(self.turns), 'asr_alive': self.alive}


class DuplexEngine:
    """ATD の判定と Gemma の追記・生成をつなぐ。音声モデルは差し替えられる（単体テスト用）。"""

    def __init__(self, atd, session, synth, send, *, grace_chunks=4, tick_samples=GEMMA_TICK,
                 tokens_per_second=6.25, draft_tokens_per_second=16.0,
                 mic_gate_while_playing=False, rollback_limit=320, ack_enabled=True,
                 keep_clause_min_logprob=-0.9, keep_clauses=4,
                 provisional_grace_chunks=2, partial_draft_after_s=1.5, asr_stream=None,
                 first_clause_max_tokens=10, turn_draft_enabled=True,
                 pre_ack_enabled=False, pre_ack_min_chunks=4, pre_ack_every=2,
                 pre_ack_margin_s=0.35, reply_batch_chars=0, reply_whole_chars=0,
                 vap_shadow=None, vap_grace_threshold=None, vap_grace_chunks=1,
                 vap_strong_p=None, vap_quiet_ms=160):
        self.atd = atd
        self.session = session
        self.synth = synth
        self.send = send
        # 発話中の途中経過を出す ASR（None なら従来どおり確定時に一括で文字起こし）。
        self.asr_stream = asr_stream
        self.policy = TurnPolicy(grace_chunks)
        self.end_audit = EndAudit()
        # VAP の予測と記録。None なら無効。
        self.vap_shadow = self.end_audit.shadow = vap_shadow
        # 通常ターンの猶予の短縮。END から vap_grace_chunks 後までを聞いた予測が、この値より低ければ
        # 残りの猶予を待たない。None なら短縮しない。
        self.vap_grace_threshold = vap_grace_threshold if vap_shadow is not None else None
        self.vap_grace_chunks = max(1, vap_grace_chunks)
        self.end_heard = (0, 0.0)       # 最後の END の (マイクの位置, 判定した時刻)
        self.vap_commits = 0
        # 早期 END と即確定。声が止まって vap_quiet_ms 以上たち、予測が 2 フレーム続けて
        # vap_strong_p 未満なら、ATD の END も猶予も待たない。None なら使わない。
        self.vap_strong_p = vap_strong_p if self.vap_grace_threshold is not None else None
        self.vap_quiet = max(1, round(vap_quiet_ms * SR / 1000))
        self.voice_end = VoiceEnd()
        self.early_ends = 0
        # 早期 END の後、ATD の合図をどう読み替えるか（_after_early_end）。'talking': ATD はまだ同じ発話の
        # 途中とみなしている / 'ended': 遅れて END が出て、元の猶予の終わりを待っている / None: 読み替えない。
        self.early_state = None
        self.resumed_early = False      # いまの合図は、早期 END の後の再開か（続く _barge_in が使う）
        self.ack_keep = ACK_KEEP        # いまの訂正で、相づちの再生中も残す chunk の印
        # 短縮して確定したターンで、元の猶予が終わる chunk。それまでの話し続けは、返答の生成や再生が
        # どこまで進んでいても訂正として扱う。過ぎたか、短縮していなければ None。
        self.grace_until = None
        self.close_held = False         # 生成は終わったが、元の猶予が残っていて返答を閉じていない
        self.stepped_at = 0.0           # 最後に ATD が chunk を判定した時刻
        self.tick_samples = tick_samples
        # 生成の速さ。日本語の音声は 4〜7 token/s 程度なので、それに合わせる。
        # マイクの到着とは切り離し、pump() を定期実行して進める（発話後にマイクが
        # 止まっても返答が途中で止まらない）。
        self.token_interval = 1.0 / tokens_per_second
        # 投機生成（聞きながらのドラフト）は表に出ないので、素の decode 速度で進める。
        self.draft_interval = 1.0 / max(0.1, draft_tokens_per_second)
        self.next_token_at = None
        # 最初の文節が出るまでは、この token 数を上限に実時間ペースを外して生成する。
        self.first_clause_max_tokens = first_clause_max_tokens
        self.burst_used = 0
        self.burst_min = 0
        self.burst_max = 0
        # 通常ターンの確定前ドラフト。wait は、合図の chunk までを音声行にし終える残り byte 数。
        self.turn_draft_enabled = turn_draft_enabled
        self.turn_draft = False
        self.turn_draft_wait = None
        self.draft_lock = threading.Lock()
        self.draft_jobs = {}        # 合成番号 → None（合成中）/ message（完成）/ 'released'（確定済み）
        self.turn_drafts = 0
        self.turn_drafts_used = 0
        self.trace = LatencyTrace()
        # 返答の 2 つ目以降の文節は、この文字数までまとめて合成する（0 なら文節ごと）。
        self.reply_batch_chars = reply_batch_chars
        # 返答まるごとを 1 回で合成する。これを超える返答だけ分ける（0 なら上の方式）。
        self.reply_whole_chars = reply_whole_chars
        self.audio_lock = threading.Lock()
        self._clear_reply_audio()
        self._clear_reply_batch()
        self.idle_after_reply = False
        self.mic_gate = mic_gate_while_playing
        self.rollback_limit = rollback_limit
        self.ack_enabled = ack_enabled
        self.keep_clause_min_logprob = keep_clause_min_logprob
        self.keep_clauses = keep_clauses
        self.provisional_grace_chunks = provisional_grace_chunks
        self.partial_draft_after_s = partial_draft_after_s
        self.mode = 'idle'          # idle / user / model
        self.playing = False
        self.playing_pause = False  # 再生中のうち、声が出ていない間
        self.voice_logged = False   # 最後に記録した声の状態（計測だけ。判断には使わない）
        self.voice_id = None        # その声の id
        self.playback_pending = False
        self.generation_done = False
        self.chunk = 0
        self.atd_buf = b''
        self.fed = 0
        self.tick_buf = b''
        self.mic_tail = b''
        # ターンが終わってから次が始まるまでのマイク。発話の先頭を取りこぼさないよう、
        # 次のターンの ASR へ頭出しとして流す（前のターンの音は含めない）。
        self.asr_tail = b''
        self.interjection_buf = b''
        self.collecting = False
        self.correction_buf = b''
        self.correction_pending = b''
        self.correction_frozen = False
        self.correction_end = None
        self.eager_chunk = None
        self.correction_rolled = False
        self.correction_started = 0.0
        self.partial_deadline = None
        self.provisional = False
        self.draft_active = False
        self.draft_base = 0
        self.ack_playing = False
        self.ack_started = False
        self.ack_since = 0.0
        self.ack_text = ''
        self.ack_dropped = 0
        self.ack_kept = 0
        self.ack_trail = ''
        self.ack_index = 0
        # 確定前の相づち。発話頭の誤 EAGER を避けて END だけで出し、毎ターンにはしない。
        self.pre_ack_enabled = pre_ack_enabled
        self.pre_ack_min_chunks = pre_ack_min_chunks
        self.pre_ack_every = max(1, pre_ack_every)
        self.pre_ack_margin_s = pre_ack_margin_s
        self.pre_ack_index = 0
        self.pre_ack_sent = False       # このターンで出したか
        self.pre_ack_skip = 0           # 次に出せるまでに飛ばすターン数
        self.pre_acks = 0
        self.pre_ack_seq = 0
        self.turn_start_chunk = 0
        self.spec_wavs = {}
        self.spec_pauses = {}       # spec_wavs の各 WAV の末尾に足した無音の秒数
        self.direct_seq = 0
        self.kept_clauses = 0
        self.dropped_clauses = 0
        self.next_token_at = None
        self.echo_dropped = 0
        # 操作画面のチャット欄に出す番号。ターン（ユーザーの発話）と返答（答え直しごと）で、
        # 遅れて届く文字起こしを正しい位置へ挿し込めるようにする。接続し直しても巻き戻さない。
        self.chat_turn = 0
        self.chat_reply = 0
        self.chat_corrected = False
        self.reply_spoken = False   # 今の返答で、声になる文節を出したか
        # 発話の検出時点で確保した「あなた」の吹き出し。文字起こしが届いたら同じ id の中身を
        # 更新する（後から挿し込まないので、返答より先に並び、吹き出しが跳ばない）。
        self.chat_seq = 0
        self.user_chat = None
        self.correction_chat = None
        self.open_chats = []

    # ---- 状態 ----

    def reset(self):
        # 送出待ちの音声を先に取り消す。合成済みでも、この後に古い会話の音声は送らない。
        self.synth.cancel()
        self.grace_until = None
        self.early_state = None
        self.resumed_early = False
        if self.close_held:
            self.close_held = False
            self.session.finish_model_turn()    # 返答は終わっている。履歴には残す
        # 未確定の吹き出しは、遅れて届く文字起こしで復活させない（画面もクリアされる）。
        for cell in self.open_chats:
            cell['done'] = True
        self.open_chats = []
        self.user_chat = None
        self.correction_chat = None
        self.mode = 'idle'
        self.playing = False
        self.playing_pause = False
        self.playback_pending = False
        self.generation_done = False
        self.chunk = 0
        self.atd_buf = b''
        self.fed = 0
        self.tick_buf = b''
        self.mic_tail = b''
        self.asr_tail = b''
        self.interjection_buf = b''
        self.collecting = False
        self.correction_buf = b''
        self.correction_pending = b''
        self.correction_frozen = False
        self.correction_end = None
        self.eager_chunk = None
        self.correction_rolled = False
        self.correction_started = 0.0
        self.partial_deadline = None
        self.provisional = False
        self.draft_active = False
        self.draft_base = 0
        self.ack_playing = False
        self.ack_started = False
        self.ack_since = 0.0
        self.ack_text = ''
        self.ack_dropped = 0
        self.ack_kept = 0
        self.ack_trail = ''
        self.spec_wavs = {}
        self.spec_pauses = {}
        self.next_token_at = None
        self._clear_turn_draft()
        self._clear_reply_audio()
        self.idle_after_reply = False
        self.policy.reset()
        self.end_audit.reset()
        self.session.reset()
        self.atd.reset()
        if self.asr_stream is not None:
            # 画面もクリアされるので、未返却の途中経過は捨てる（次のターンへ持ち越さない）。
            self.asr_stream.drop_turns()

    def set_playing(self, playing, pause=False, voice=None):
        """再生状態。pause は、文節が残っているが声は出ていない間（足した無音、次の文節の準備中）。

        voice は鳴っている音声の id。False のときは、ブラウザから終わりの通知が届いた音声の id で、
        切断やクリアで止まったときは付かない。記録だけに使う。
        """
        playing = bool(playing)
        was_playing = self.playing
        was_voice = was_playing and not self.playing_pause
        was_preparing = was_playing and self.playing_pause
        self.playing = playing
        self.playing_pause = playing and bool(pause)
        sounding = playing and not self.playing_pause
        if self.vap_shadow is not None:
            self.vap_shadow.playing(sounding, voice)
        # 声の途中で reset されると off が届かないことがある。その次の声も新しい声として数える。
        if sounding != self.voice_logged or (sounding and not was_voice):
            # tools/turn_gaps.py が、声の鳴り始めと終わりの時刻として読む。
            self.voice_logged = sounding
            if sounding:
                self.voice_id = voice
                VOICE_LOG.put('on', voice)
            elif voice and voice == self.voice_id:
                VOICE_LOG.put('off', voice)     # 終わりの通知がない停止は、声の終わりとして残さない
        if playing:
            # 生成完了より再生開始が遅れても、ここまで generation_done を保持する。
            self.playback_pending = False
        if sounding and not was_voice:
            with self.audio_lock:
                self.audio_unheard = max(0, self.audio_unheard - 1)
        elif was_preparing and not playing and not self._ack_clearing():
            with self.audio_lock:       # 鳴り始める前に、再生が失敗するか取り消された
                self.audio_unheard = max(0, self.audio_unheard - 1)
        if playing and self.ack_playing and not self.ack_started:
            self.ack_started = True
        if was_playing and not playing and self.ack_playing:
            # 相づちの再生が終わった。ただし clear(False)→ack(True) の False では止めない。
            if not self._ack_clearing():
                self.ack_playing = False
        if not self.playing and self.generation_done and (was_playing or not self.playback_pending):
            self._close_reply()
        if was_playing and not playing:
            self._finish_heard_reply()

    def _ack_clearing(self):
        """相づちを送った直後の、割り込みの clear による停止を待っている間か。"""
        return (self.ack_playing and not self.ack_started
                and time.monotonic() - self.ack_since <= 0.35)

    def _close_reply(self):
        """生成も再生も終わった。次の発話を通常のターンとして待つ。"""
        self.generation_done = False
        self.mode = 'idle'
        self.idle_after_reply = True
        self.tick_buf = b''
        self.interjection_buf = b''
        self.collecting = False
        self.correction_buf = b''
        self.correction_pending = b''
        self.provisional = False
        self.draft_active = False
        self.next_token_at = None

    def _reply_remains(self):
        """生成が先に終わって文節の切れ目で idle になったが、まだ鳴る文節があるか。"""
        return self.idle_after_reply and (self.playing or getattr(self.synth, 'busy', False))

    def note_reply_playback(self):
        """返答文節を再生キューへ渡した。playing=True が来るまで割り込み可能に保つ。"""
        self.playback_pending = True
        self._first_clause_ready()

    # ---- 入力 ----

    def feed_mic(self, pcm):
        """マイクの PCM（16kHz mono Int16LE）を 320ms chunk と 480ms tick に流す。"""
        if not pcm:
            return
        if self.vap_shadow is not None:
            self.vap_shadow.mic(pcm)
            self.voice_end.feed(pcm, self.vap_shadow.received)
        if self.mic_gate and self.playing and not self.playing_pause:
            # 回り込み対策の逃げ道（既定 off）。切っている間は ATD に届けない。
            self.echo_dropped += len(pcm)
            return
        self.atd_buf += pcm
        self._commit_before_end()       # ATD の判定（1 回 100ms 前後）を待たせないよう、先に見る
        while True:
            # ATD の chunk 境界は一定ではない（先頭だけ 15ms の overhang を含む）。
            take = self.atd.available_samples(self.chunk) - self.fed
            if take <= 0 or len(self.atd_buf) < take * 2:
                break
            step, self.atd_buf = self.atd_buf[:take * 2], self.atd_buf[take * 2:]
            self.fed += take
            self._step_atd(step)
            self._commit_before_end()   # 語尾の入った chunk の判定を待っていたとき
        self._keep_tail(pcm)
        self._feed_gemma()

    def submit_text(self, text):
        """テキスト発話を新しいターンとして Gemma・TTS・通常の会話履歴へ流す。"""
        text = str(text or '').strip()
        if not text or len(text) > 4000:
            return False
        self._end_shortened_grace()
        self._finish_heard_reply()
        if self.playing or self.mode != 'idle' or self._reply_remains():
            self.synth.cancel()     # 通知より先。取り消す音声が通知の後ろへ回らない。
            self.send({'type': 'interrupt', 'reason': 'text_input'})
        # 話しかけの途中でテキストへ切り替えたときも、待っている吹き出しは閉じる
        # （そのまま残すと「聞き取り中」が消えない）。
        self._fail_open_chats()
        # reset はモデルのテキスト履歴を保持し、進行中の音声 / KV cache だけを破棄する。
        self.reset()
        self.chat_turn += 1
        self.chat_reply += 1
        self.reply_spoken = False
        self.chat_corrected = False
        self.chat_user(text, 'text')
        self.trace.start('text')
        self.trace.mark('commit')
        self.session.start_text_turn(text)
        self.mode = 'model'
        self.generation_done = False
        log.info('text turn committed (%d chars)', len(text))
        self._generate_first(10)
        self.next_token_at = time.monotonic() + self.token_interval
        return True

    def _keep_tail(self, pcm):
        # 発話の始まりを取りこぼさないよう、直近 1.28s を保持しておく。
        self.mic_tail = (self.mic_tail + pcm)[-int(1.28 * SR) * 2:]

    def _keep_asr_tail(self, step):
        # ASR へ流さなかった chunk だけを次の発話の頭出しに使う。feed_mic 全体を
        # ここへ足すと、確定した発話の末尾や、ASR へ流し済みの音を重複させる。
        self.asr_tail = (self.asr_tail + step)[-int(1.28 * SR) * 2:]

    def _step_atd(self, step):
        result = self.atd.step(step, playing=self.playing)
        event = getattr(result, 'decoded_token', None)
        self.stepped_at = time.monotonic()
        if self.early_state is not None:
            event = self._after_early_end(event)
        # 終端の到着や再生の終わりを pump より先に知ることがある。発話の扱いを決める前に確かめる。
        self._finish_heard_reply()
        if self.generation_done and event in (TAKEN, RESUMED, END, EAGER):
            # 返答は出し終えたが、音声が鳴っている／再生待ちの間の発話。
            # 短い返答では playing=True より生成完了が先になるため、両方を同じ割り込みとして扱う。
            if self.playing or self.playback_pending:
                self.synth.cancel()
                self.send({'type': 'interrupt', 'reason': 'barge_in'})
            self.playback_pending = False
            self.generation_done = False
            self._start_user_turn()
            mode = 'user'
        elif self.mode == 'idle' and event in (TAKEN, RESUMED, END, EAGER):
            if self._reply_remains():
                # 返答の文節がまだ残っている。割り込みとして止めてから次のターンへ移る。
                self.synth.cancel()
                self.send({'type': 'interrupt', 'reason': 'barge_in'})
            self._start_user_turn()
            mode = 'user'
        else:
            mode = 'model' if (self.mode == 'model' and not self.generation_done) else 'user'
        decision = self.policy.on_event(event, chunk=self.chunk, mode=mode, playing=self.playing)
        if event and event not in BACKGROUND:
            log.info('atd %s chunk=%d mode=%s', event, self.chunk, self.mode)
            self.send({'type': 'turn', 'event': event, 'chunk': self.chunk,
                       'playing': self.playing, 'mode': self.mode,
                       'step_ms': round(getattr(result, 'step_ms', 0.0), 2)})
        if self.vap_shadow is not None:
            self.vap_shadow.judging(len(self.atd_buf) // 2)
            if event == END:
                self.end_heard = (self.vap_shadow.now, time.monotonic())
        self.end_audit.observe(self.chunk, event, result, step,
                               'correction' if self.collecting
                               else 'turn' if self.mode == 'user' else None)
        if self.collecting or self.mode == 'user':
            if event in (EAGER, END):
                self.trace.mark('eager' if event == EAGER else 'end', latest=True)
            elif event in (TAKEN, RESUMED):
                self.trace.forget('eager', 'end')
        if self.collecting:
            self._collect_correction(event, step)
            self.end_audit.expire(self.chunk, self.collecting and (
                self.correction_end is not None
                or (self.provisional and self.eager_chunk is not None)))
            self.chunk += 1
            return
        if decision == 'barge_in':
            self._barge_in()
        elif decision == 'backchannel':
            # 相づちは生成・再生を続け、Gemma の音声ブロックにも混ぜない。
            # 下書き中の tick_buf は、外れたときに追記し直す発話の続きなので残す。
            if not self.turn_draft:
                self.tick_buf = b''
            self.interjection_buf = b''
        if event == END and self.mode == 'user' and decision is None:
            self._maybe_pre_ack()
        if self.collecting:
            # 割り込み直後の音声（taken の判定に使った chunk を含む）を訂正として溜める。
            self._add_correction_audio(step, event)
        elif self.mode == 'user':
            self.tick_buf += step
            self._update_turn_draft(event)
            if self.asr_stream is not None:
                # ATD と同じ音声を、そのままストリーミング ASR へ流す（途中経過のため）。
                self.asr_stream.feed(step)
        elif (self.mode == 'model' and not self.generation_done
              and (self.session.generating or self.close_held) and event != BACKCHANNEL):
            # 返答中のマイクは、割り込み（taken）が来たときの訂正の先頭として
            # 直近 2 秒だけ保持する。生成中の音声ブロックには入れない。
            self.interjection_buf = (self.interjection_buf + step)[-int(2.0 * SR) * 2:]
            self._keep_asr_tail(step)
        else:
            self.tick_buf = b''
            self._keep_asr_tail(step)
        end = self.policy.end_pending
        if self.mode == 'user' and self.policy.due(self.chunk):
            if self.vap_shadow is not None:
                self.end_audit.full(end, self.voice_end.ago_ms())
            self._finalize_user()
        else:
            self._commit_early(self.chunk)
        if self.grace_until is not None and self.chunk >= self.grace_until:
            self.end_audit.settle(self.chunk)
            self._end_shortened_grace()
        self.end_audit.expire(self.chunk, self.policy.end_pending is not None)
        self.chunk += 1

    def _add_correction_audio(self, step, event=None, during_ack=None):
        """訂正音声を溜める。相づちの再生中は、ATD がユーザーの声と判定した chunk だけ残す。

        相づちの再生中を全部溜めると、スピーカーから回った相づち自身を訂正音声として
        モデルに聞かせてしまう（実測で確認）。一方で全部捨てると、相づちに重なった
        訂正の数字（「3本」など）が抜け、訂正が失敗する（破棄 0.9 秒以上で 3/20）。
        早期 END の後の再開では、ATD は発話の途中とみなしたままなので、声の印の種類を問わず残す。
        """
        if self.ack_playing if during_ack is None else during_ack:
            keep = event in self.ack_keep
            self.ack_trail += ACK_LABELS.get(event, '+' if keep else '-')
            if not keep:
                self.ack_dropped += len(step)
                return
            self.ack_kept += len(step)
        self.correction_buf += step
        self.correction_pending += step
        if self.asr_stream is not None:
            self.asr_stream.feed(step)
        if not self.correction_frozen:
            self._pipe_correction()

    def _pipe_correction(self, force=False):
        """480ms tick 単位で、訂正音声を Gemma のキャッシュへ追記する（訂正発話と重ねる）。"""
        if self.correction_frozen and not force:
            return
        tick_bytes = self.tick_samples * 2
        while len(self.correction_pending) >= tick_bytes:
            tick, self.correction_pending = (self.correction_pending[:tick_bytes],
                                             self.correction_pending[tick_bytes:])
            if not self.session.block_active:
                break
            self.session.append_audio(tick)

    def _stop_ack(self):
        """相づち自体を割り込んで止める（本体の答え直しは裏で続ける）。"""
        if not self.ack_playing:
            return
        self.ack_playing = False
        self.send({'type': 'interrupt', 'reason': 'ack_interrupt'})
        with self.audio_lock:
            self.audio_unheard = 0      # ブラウザは再生待ちをすべて捨てる。準備中の相づちも鳴らない。

    def _feed_gemma(self):
        tick_bytes = self.tick_samples * 2
        # 下書き中の音声は tick_buf に残す。外れたら続きとして追記する。
        while len(self.tick_buf) >= tick_bytes and not self.turn_draft:
            tick, self.tick_buf = self.tick_buf[:tick_bytes], self.tick_buf[tick_bytes:]
            if self.mode == 'user' and self.session.block_active:
                self.session.append_audio(tick)
                if self.turn_draft_wait is not None:
                    self.turn_draft_wait -= tick_bytes
                    if self.turn_draft_wait <= 0:
                        self._start_turn_draft()
            else:
                continue

    # ---- 通常ターンの確定前ドラフト ----

    def _update_turn_draft(self, event):
        if event in (TAKEN, RESUMED):
            self.turn_draft_wait = None
            self._cancel_turn_draft('speech resumed')
        elif (event in (EAGER, END) and self.turn_draft_enabled and not self.turn_draft
              and self.turn_draft_wait is None
              and getattr(self.session, 'supports_turn_draft', False)):
            # 語尾を欠かさないよう、この chunk までが音声行になってから始める（最大 480ms）。
            self.turn_draft_wait = len(self.tick_buf)

    def _start_turn_draft(self):
        self.turn_draft_wait = None
        self.turn_draft = True
        self.turn_drafts += 1
        self.trace.mark('draft')
        self.session.start_turn_draft()
        self._begin_burst(10)
        self.next_token_at = time.monotonic()
        self._run_burst()               # Magnitude は request を出すだけ。token は pump が拾う。
        log.info('turn draft started')

    def _cancel_turn_draft(self, reason):
        """下書きだけ捨てる。確定もせず、溜めた音声は _feed_gemma が続きとして追記する。"""
        if not self.turn_draft:
            return
        self._clear_turn_draft()
        self.session.drop_turn_draft()
        self.next_token_at = None
        self.trace.forget_draft()
        log.info('turn draft dropped (%s); audio kept', reason)

    def _clear_turn_draft(self):
        self._clear_reply_batch()
        self.turn_draft = False
        self.turn_draft_wait = None
        self.burst_max = 0
        with self.draft_lock:
            serials = list(self.draft_jobs)
            self.draft_jobs.clear()
        if serials:
            self.synth.cancel_jobs(serials)

    def synthesize_draft(self, item):
        """下書きの文節を先に合成しておく（確定するまで送らない）。"""
        self._first_clause_ready()
        if self._take_ahead(item['spoken'], item['text']) \
                or self._hold_clause(item['spoken'], item['text']):
            item['serial'], item['held'] = None, True
            return
        with self.draft_lock:
            item['serial'] = self.synth.commit(item['spoken'], item['text'], speculative='draft')
            if item['serial'] is not None:
                self.draft_jobs[item['serial']] = None

    def on_synth_message(self, message, deliver):
        """合成スレッドから届いた WAV を、種類ごとの行き先へ渡す（deliver はブラウザへ送る口）。"""
        speculative = message.pop('speculative', False)
        trace_job = message.pop('trace_job', None)
        if speculative == 'draft':
            self.take_draft_audio(message)      # 捨てた下書きの WAV は、ここで消える
        elif speculative:
            self.spec_wavs[message.get('text', '')] = base64.b64decode(message['wav'])
            self.spec_pauses[message.get('text', '')] = message.get('pause_s', 0.0)
        else:
            self.trace.mark('tts_done', job=trace_job)
            self._note_audio(message.get('audio_s', 0.0))
            self.playback_pending = True
            deliver(message)
            self.trace.mark('audio_sent', job=trace_job)

    def take_draft_audio(self, message):
        """合成スレッドから届いた下書きの WAV。確定済みならすぐ送る。"""
        serial = message.get('seq')
        with self.draft_lock:
            if serial not in self.draft_jobs:
                return False
            self.trace.mark('tts_done')
            if self.draft_jobs[serial] == 'released':
                del self.draft_jobs[serial]
                self._send_draft_audio(message)
            else:
                self.draft_jobs[serial] = message
        return True

    def _release_draft(self, serial):
        with self.draft_lock:
            if serial not in self.draft_jobs:
                return
            message = self.draft_jobs[serial]
            if message is None:
                self.draft_jobs[serial] = 'released'
            else:
                del self.draft_jobs[serial]
                self._send_draft_audio(message)

    def _send_draft_audio(self, message):
        self._note_audio(message.get('audio_s', 0.0))
        self.playback_pending = True
        self.send(message)
        self.trace.mark('audio_sent')

    def _settle_turn_draft(self):
        """確定時に下書きを使えるか決める。使えないときは残りの音声を足して作り直す。"""
        if not self.turn_draft:
            return False
        if has_speech(self.tick_buf, self.session.user_audio()):
            reason = 'speech after the draft'
        elif self.session.finished and all(PUNCT_ONLY.match(clause['spoken'])
                                           for clause in self.session.spec_clauses):
            reason = 'empty draft'
        else:
            return True
        self._cancel_turn_draft(reason)
        self._feed_rest()
        return False

    def _feed_rest(self):
        """tick に満たない残りの音声も、無音を足して音声行に入れる。"""
        tick_bytes = self.tick_samples * 2
        self.tick_buf += b'\x00' * (-len(self.tick_buf) % tick_bytes)
        self._feed_gemma()

    # ---- 2 つ目以降の文節をまとめて合成する ----

    def _clear_reply_batch(self):
        """返答が変わる、または打ち切られた。まだ合成していない文節を捨てる。"""
        self.reply_started = False  # 最初の文節を合成へ渡したか
        self.batch_held = []        # 表示済みで、まだ合成していない文節 [(spoken, tagged)]
        self.batch_ahead = collections.deque()  # 先読みで合成へ渡した、まだ表示していない文節
        self.batch_drafts = []      # 確定前に、まとめて合成へ渡した番号
        self.audio_until = 0.0      # 送った音声が鳴り終わる見込みの時刻

    def _clear_reply_audio(self, unheard=0):
        self.reply_jobs = []        # この返答のために合成へ渡した番号
        with self.audio_lock:
            self.audio_unheard = unheard    # 送ったが、まだ鳴り始めていない音声の数

    def _note_audio(self, seconds):
        self.audio_until = max(self.audio_until, time.monotonic()) + seconds
        with self.audio_lock:
            self.audio_unheard += 1

    @property
    def whole_reply(self):
        """返答まるごとを 1 回で合成するか。続きが先に届く Magnitude live_kv だけで使う。

        ほかの経路は続きが実時間のペースでしか届かず、終わりを待つと初音が数秒遅れる。
        """
        return self.reply_whole_chars > 0 and bool(getattr(self.session, 'live_kv', False))

    @property
    def awaiting_reply(self):
        """返答の終わりが届くのを待っていて、まだ何も合成へ渡していないか。"""
        return (self.whole_reply and self.session.generating and not self.collecting
                and (self.turn_draft or self.mode == 'model')
                and not self.batch_drafts and not self.reply_jobs)

    def _commit_reply(self, spoken, tagged):
        """返答の音声を合成へ渡す。再生待ちになるのは、表示ではなくここ。"""
        if self.turn_draft:
            with self.draft_lock:       # 確定するまで送らない
                serial = self.synth.commit(spoken, tagged, speculative='draft')
                if serial is not None:
                    self.draft_jobs[serial] = None
                    self.batch_drafts.append(serial)
            return
        if PUNCT_ONLY.match(spoken):
            self._first_clause_ready()      # 記号だけの文節は合成しない。鳴る音声も増えない。
            return
        self.note_reply_playback()
        self.reply_jobs.append(self.synth.commit(spoken, tagged))

    def _reply_synthesizing(self):
        waiting = getattr(self.synth, 'waiting', None)
        return waiting is not None and waiting([job for job in self.reply_jobs if job is not None])

    def _audio_remains(self):
        """この返答で、これから鳴る音声か、鳴っている音声があるか。"""
        # 送り出しは「数えてから、合成中を外す」順なので、合成中を先に見る（逆だと見落とす）。
        if self.playing or self._reply_synthesizing() or self.audio_unheard:
            return True
        if self.playback_pending and hasattr(self.synth, 'waiting'):
            self.playback_pending = False   # 合成に失敗したなど、待っていた音声はもう鳴らない
        return self.playback_pending

    def _finish_heard_reply(self):
        """生成の終端が届き、鳴る音声がすべて終わっていたら、返答を閉じる。

        表示のペースや次の pump を待つと、聞き終えた後の発話が返答への割り込みになってしまう。
        文節の表示・再生の終わり・終端の到着は、どの順でもよい。
        """
        if self.mode != 'model' or self.collecting or self.turn_draft or self._audio_remains():
            return
        if self.generation_done:
            self._close_reply()
            return
        upcoming = getattr(self.session, 'upcoming', None)
        if upcoming is None or not self.session.generating or self.batch_held:
            return
        ahead, ended = upcoming()
        spoken = [clause for clause in ahead if not PUNCT_ONLY.match(clause[0])]
        if not ended or len(spoken) > len(self.batch_ahead):
            return      # まだ合成していない続きがある
        while self.session.generate_one():
            pass
        self._generate(0)

    def on_reply_clause(self, spoken, tagged):
        """返答の文節が確定した。表示はその場で行い、合成は方式に応じて溜める。"""
        if not self._take_ahead(spoken, tagged) and not self._hold_clause(spoken, tagged):
            self._commit_reply(spoken, tagged)
        self.chat_reply_clause(spoken)

    def _take_ahead(self, spoken, tagged):
        """先読みで合成へ渡し済みの文節なら True。"""
        if not self.batch_ahead or self.batch_ahead[0] != (spoken, tagged):
            return False
        self.batch_ahead.popleft()
        return True

    def _hold_clause(self, spoken, tagged):
        """まとめる対象なら溜めて True。最初の文節と、記号だけの文節（合成しない）は False。"""
        if PUNCT_ONLY.match(spoken):
            return False
        if self.whole_reply:
            self._first_clause_ready()          # 表示のペースは、まとめない方式と同じにする
            self.batch_held.append((spoken, tagged))
            return True
        if self.reply_batch_chars <= 0:
            return False
        if not self.reply_started:
            self.reply_started = True
            return False
        self.batch_held.append((spoken, tagged))
        return True

    def _batch_reply(self, final=False):
        """溜めた文節と、届いている続きから、合成する単位を作って渡す。

        生成（表示・割り込みの判定）は実時間のペースのまま、合成だけ先の文まで見る。
        final は返答の終わり。残りを必ず渡す。
        """
        whole = self.whole_reply
        if not whole and (not self.reply_started or self.turn_draft):
            return
        ahead, ended = [], final
        upcoming = getattr(self.session, 'upcoming', None)
        if upcoming is not None and not final:
            ahead, ended = upcoming()
            ahead = [clause for clause in ahead if not PUNCT_ONLY.match(clause[0])]
            ahead = ahead[len(self.batch_ahead):]
        while self.batch_held or ahead:
            clauses = self.batch_held + ahead
            count = (self._whole_size if whole else self._batch_size)(clauses, ended)
            if not count:
                return
            taken = max(0, count - len(self.batch_held))
            self.batch_held = self.batch_held[count:]
            self.batch_ahead.extend(ahead[:taken])
            ahead = ahead[taken:]
            spoken = join_clauses([clause[0] for clause in clauses[:count]])
            tagged = ''.join(clause[1] for clause in clauses[:count])
            pieces = split_long(spoken, self.reply_whole_chars) if whole else [spoken]
            for piece in pieces:
                self._commit_reply(piece, tagged if len(pieces) == 1 else piece)
            log.info('reply batch: %d clauses, chars %s', count, [len(piece) for piece in pieces])

    def _whole_size(self, clauses, ended):
        """返答まるごとを渡せるなら文節の数、終わりがまだ届いていなければ 0。

        上限を超える文節を含む分は、渡すときに split_long が文節の途中で分ける。
        """
        has_clip = getattr(self.synth, 'has_clip', lambda spoken: False)
        for index, (spoken, _) in enumerate(clauses):
            if has_clip(spoken):        # 事前生成の感嘆語は、前後とまとめない
                if index == 0:
                    return 1
                clauses, ended = clauses[:index], True
                break
        limit, tail = self.reply_whole_chars, 15
        ends = [len(join_clauses([spoken for spoken, _ in clauses[:i + 1]]))
                for i in range(len(clauses))]
        if ended and ends[-1] <= limit:
            return len(clauses)
        if not ended and ends[-1] < limit + tail:
            return 0
        # 長すぎる。上限までで、後ろに短い切れ端を残さない切れ目のうち、文末を優先して最も後ろ。
        fits = [i for i, end in enumerate(ends) if end <= min(limit, ends[-1] - tail)]
        full = [i for i in fits if ends[i] >= limit / 2 and clauses[i][0][-1:] in '。！？!?']
        cut = (full or fits or [0])[-1]
        if ends[cut] < tail and cut + 1 < len(clauses):
            cut += 1        # 長い文節の前の短い文節は、単独にせず一緒に分ける
        if ends[cut] > limit and ended and ends[-1] - ends[cut] < tail:
            cut = len(clauses) - 1      # どのみち途中で分ける。後ろの切れ端も含める
        return cut + 1

    def _batch_size(self, clauses, ended):
        """先頭からいくつの文節を 1 回で合成するか。まだ待つなら 0。"""
        has_clip = getattr(self.synth, 'has_clip', lambda spoken: False)
        total = sum(len(spoken) for spoken, _ in clauses)
        chars = 0
        for index, (spoken, _) in enumerate(clauses):
            if has_clip(spoken):
                return index or 1       # 事前生成の感嘆語は、前後とまとめない
            chars += len(spoken)
            # 後ろに短い切れ端だけを残さないよう、続きも十分に見えてから切る。
            if chars >= self.reply_batch_chars and total - chars >= self.reply_batch_chars / 2:
                return index + 1
        if ended:
            return len(clauses)
        # 続きを待つと声が途切れるなら、短くても渡す（合成の見込み + 余裕）。
        lead = 0.45 + 0.005 * chars
        dry = (not getattr(self.synth, 'busy', False)
               and time.monotonic() >= self.audio_until - lead)
        return len(clauses) if dry else 0

    # ---- 最初の文節までの生成 ----

    def _begin_burst(self, minimum):
        self.burst_used = 0
        self.burst_min = minimum
        self.burst_max = max(minimum, self.first_clause_max_tokens)

    def _first_clause_ready(self):
        self.trace.mark('clause')
        self.burst_max = min(self.burst_max, self.burst_min)

    @property
    def bursting(self):
        return self.burst_used < self.burst_max

    def _generate_first(self, minimum):
        self._begin_burst(minimum)
        self._run_burst()

    def _run_burst(self):
        """最初の文節が確定するまで、届いている token をペース制限なしで処理する。"""
        count = 0
        while self.bursting and self.session.generate_one():
            self.burst_used += 1
            count += 1
        self._generate(0)               # 生成が終わっていればターンを閉じる
        return count

    # ---- ターン ----

    def _maybe_pre_ack(self):
        """通常ターンの END（猶予の開始）で、本文より前に鳴り終わる相づちを 1 回だけ送る。"""
        if not self.pre_ack_enabled or self.pre_ack_sent:
            return
        if self.chunk - self.turn_start_chunk < self.pre_ack_min_chunks:
            return      # 短い発話（誤 EAGER が集中する発話頭）には出さない
        if self.pre_ack_skip > 0:
            return
        wavs = getattr(self.synth, 'pre_ack_wavs', None) or []
        # 最初の本文は早くても猶予の満了（grace_chunks × 320ms）後に届く。それより前に鳴り終わる
        # 長さのものだけ使い、本文を遅らせたり重ねたりしない。
        budget = self.policy.grace_chunks * CHUNK_S - self.pre_ack_margin_s
        usable = [item for item in wavs if _wav_seconds(item[1]) <= budget]
        if not usable:
            return
        text, wav = usable[self.pre_ack_index % len(usable)]
        self.pre_ack_index += 1
        self.pre_ack_sent = True
        self.pre_ack_skip = self.pre_ack_every - 1
        self.pre_acks += 1
        self.pre_ack_seq += 1
        self.trace.mark('ack_sent')
        with self.audio_lock:
            self.audio_unheard += 1
        self.send({'type': 'clause', 'seq': 'pre_ack_%d' % self.pre_ack_seq, 'text': text,
                   'spoken': text, 'pre_ack': True,
                   'wav': base64.b64encode(wav).decode('ascii')})
        log.info('pre-ack sent at end (%r, %.2fs, chunk %d)', text, _wav_seconds(wav), self.chunk)

    def _start_user_turn(self):
        if not self.pre_ack_sent and self.pre_ack_skip > 0:
            self.pre_ack_skip -= 1
        self.pre_ack_sent = False
        self.resumed_early = False
        self.turn_start_chunk = self.chunk
        self.chat_turn += 1
        self.chat_corrected = False
        # 返答の生成より先に「あなた」の行を確保する。文字起こしは後から同じ行を更新する。
        self.user_chat = self._open_chat('turn', self.chat_turn, self.chat_reply + 1)
        self._start_asr_turn(self.user_chat)
        self._clear_turn_draft()
        self._clear_reply_audio()
        self.trace.start('voice')
        self.idle_after_reply = False
        self.correction_chat = None
        self.session.start_user_turn()
        # ATD が発話の始まりに気づく前の数百 ms も、マイクの tail から拾って先頭に入れる。
        self.tick_buf = self.mic_tail
        self.interjection_buf = b''
        self.collecting = False
        self.correction_buf = b''
        self.correction_pending = b''
        self.correction_frozen = False
        self.provisional = False
        self.draft_active = False
        self.ack_playing = False
        self.ack_started = False
        self.ack_text = ''
        self.next_token_at = None
        self.mode = 'user'
        self.playback_pending = False
        self.generation_done = False

    @property
    def _vap_may_commit(self):
        """VAP の予測で確定を早めてよいターンか。早期 END・即確定・猶予の短縮のすべてが、ここを通る。

        訂正の収集中は対象外。先行相づちは猶予いっぱいを使って鳴り終わる長さなので、出したターンも対象外
        （END が取り消されても、相づちはもう鳴っている）。
        """
        return self.mode == 'user' and not self.collecting and not self.pre_ack_sent

    @property
    def awaiting_vap(self):
        """猶予の途中で、短縮できる予測が届くのを待っているか。"""
        return (self.vap_grace_threshold is not None and self._vap_may_commit
                and self.policy.end_pending is not None)

    @property
    def awaiting_early_end(self):
        """声が止まっていて、早期 END にできる予測が届くのを待っているか。

        語尾が ATD の判定前の chunk に入っている間は、その判定を先に待つ。待たずに確定すると、後から
        出る「声」が語尾のことか、話の再開かを区別できない。
        """
        voice = self.voice_end
        return (self.vap_strong_p is not None and self._vap_may_commit
                and self.policy.end_pending is None and voice.at is not None
                and voice.received - voice.at >= max(self.vap_quiet, len(self.atd_buf) // 2))

    def _strong_prediction(self):
        """声が止まって vap_quiet 以上たち、VAP が「話し終えた」と強く示しているなら、その予測。無ければ None。"""
        voice = self.voice_end
        if self.vap_strong_p is None or voice.at is None or voice.received - voice.at < self.vap_quiet:
            return None
        return self.vap_shadow.settled(voice.at, self.vap_strong_p)

    def _low_prediction(self):
        """END から vap_grace_chunks 後までを聞いた、猶予を短縮できる予測。無ければ None。"""
        # tools/vap_table.py の「判定から N chunk 後の予測」と同じフレームから使う。
        after = self.end_heard[0] + round(self.vap_grace_chunks * CHUNK_S * SR) - VAP_FRAME
        p = self.vap_shadow.still_talking(after)
        return p if p is not None and p < self.vap_grace_threshold else None

    def _commit_before_end(self):
        """早期 END。声が止まり、VAP が「話し終えた」と強く示したら、ATD の END を待たずに確定する。"""
        if not self.awaiting_early_end or self._strong_prediction() is None:
            return
        if self.turn_draft and has_speech(self.tick_buf + self.atd_buf, self.session.user_audio()):
            return
        with self.vap_shadow.lock:          # _commit_early と同じく、確定の直前に取り直す
            p = self._strong_prediction()
            if p is None:
                return
            self.early_state = 'talking'
        chunk, voice_ms = self.chunk - 1, self.voice_end.ago_ms()
        self.early_ends += 1
        log.info('early end by vap (p=%.3f, %dms after the voice)', p, voice_ms)
        self.grace_until = chunk + ATD_END_CHUNKS + self.policy.grace_chunks
        self.vap_shadow.judging(0)          # 記録の 0ms は、ここまでに届いた音声の終わり
        self.end_audit.early(chunk, self.grace_until, p, voice_ms)
        # ATD がまだ判定していない音声は、声と判定されたら丸ごと訂正に入れる。発話には同じ長さの無音を足す。
        rest = bytes(len(self.atd_buf))
        self.tick_buf += rest
        if self.asr_stream is not None:
            self.asr_stream.feed(rest)
        if not self.turn_draft:
            self.turn_draft_wait = None
            self._feed_rest()
        self._finalize_user(0)

    def _after_early_end(self, event):
        """早期 END の後の ATD の合図を、確定済みのターンに合わせて読み替える。

        遅れて来た EAGER / END は、確定済みの発話のもの。もう一度確定したり、新しいターンを始めたりしない。
        ATD がユーザーの声と判定したら、印の種類や音量によらず話の再開とする。発話の途中とみなしている間は
        BG_SPEAK としか出ず、END の後も TAKEN より先に BG_SPEAK が出る。END の後は、元の猶予の終わりまで見る。
        """
        if event in VOICE_EVENTS:
            self.early_state = None
            self.resumed_early = True
            return TAKEN if event == TAKEN else RESUMED
        if event in (EAGER, END):
            log.info('atd %s chunk=%d after the early end', event, self.chunk)
            if event == END and self.early_state == 'talking':
                self.early_state = None
                if self.grace_until is not None:
                    self.early_state = 'ended'
                    self.grace_until = self.chunk + self.policy.grace_chunks
                    self.end_audit.extend(self.grace_until)
            return None
        return event

    def _commit_early(self, chunk):
        """VAP が「話し終えている」と示したら、猶予の残りを待たずに確定する。

        「話し終えた」と強く示していれば END の時点で、そうでなければ vap_grace_chunks 後から確定できる。
        chunk は ATD が最後に判定した chunk。予測は音声より数十 ms 遅れて届くので、pump からも見る。
        使える予測が無い間は何もせず、従来どおり猶予の満了で確定する。
        """
        if not self.awaiting_vap:
            return
        end = self.policy.end_pending
        read = self._strong_prediction
        if read() is None:
            read = self._low_prediction
            if not self.vap_grace_chunks <= chunk - end < self.policy.grace_chunks or read() is None:
                return
        if self.turn_draft and has_speech(self.tick_buf, self.session.user_audio()):
            return      # 下書きの後に声らしい音がある。話し続けかどうかは ATD の判定を待つ
        # ここまでの間に VAP が停止・失敗したかもしれない。その読み取りが割り込めない所で取り直して確定する。
        with self.vap_shadow.lock:
            p = read()
            if p is None:
                return
            self.policy.end_pending = None
        ms = round((time.monotonic() - self.end_heard[1]) * 1000)
        self.vap_commits += 1
        log.info('grace shortened by vap (p=%.3f, %d chunks, %dms after end)', p, chunk - end, ms)
        self.grace_until = end + self.policy.grace_chunks
        self.end_audit.shorten(end, chunk, self.grace_until, p, ms, self.voice_end.ago_ms())
        if not self.turn_draft:
            # 満了まで待てば無音だけになる残りに、まだ語尾が入っていることがある。
            self.turn_draft_wait = None
            self._feed_rest()
        self._finalize_user(chunk - end)

    def _end_shortened_grace(self):
        """短縮したターンの、元の猶予が終わったか、待つのをやめた。待たせていた返答を閉じる。

        満了なら、呼ぶ側が先に観測を確定で閉じる。まだ開いていれば途中でやめたので、結果不明にする。
        """
        if self.grace_until is not None:
            self.grace_until = None
            if self.early_state == 'ended':
                self.early_state = None
            self.end_audit.abandon(self.chunk - 1)
        if self.close_held:
            self.close_held = False
            self._close_generation()

    def _finalize_user(self, shortened=None):
        self._end_asr_turn()
        self.chat_reply += 1
        self.reply_spoken = False
        self.trace.mark('commit')
        if shortened is None:
            self.end_audit.settle(self.chunk)
        drafted = self._settle_turn_draft()
        if drafted:
            size = self.tick_samples * 2
            clauses = self.session.commit_turn_draft(
                [self.tick_buf[i:i + size] for i in range(0, len(self.tick_buf) - size + 1, size)])
        else:
            self.session.finalize_user()
        self.turn_draft = False
        self.turn_draft_wait = None
        self.mode = 'model'
        self.tick_buf = b''
        self.interjection_buf = b''
        self.collecting = False
        self.correction_buf = b''
        self.correction_pending = b''
        self.correction_frozen = False
        log.info('turn committed (grace %d chunks)',
                 self.policy.grace_chunks if shortened is None else shortened)
        if drafted:
            self.turn_drafts_used += 1
            log.info('turn draft committed (%d clauses ready)', len(clauses))
            for clause in clauses:
                if clause['serial'] is None and not clause.get('held'):
                    continue
                self.playback_pending = True
                self.chat_reply_clause(clause['spoken'])
                if clause['serial'] is not None:
                    self.reply_jobs.append(clause['serial'])
                    self._release_draft(clause['serial'])
            for serial in self.batch_drafts:
                self.playback_pending = True
                self.reply_jobs.append(serial)
                self._release_draft(serial)
            self._run_burst()
        else:
            # 最初の文節は待ち時間になるので、区切りが出るまで続けて生成する。
            self._generate_first(10)
        self.next_token_at = time.monotonic() + self.token_interval

    def _barge_in(self):
        log.info('barge-in: draft %.0f positions, rollback limit %d',
                 self.session.positions_since_snapshot(), self.rollback_limit)
        ack = self._next_ack()
        message = {'type': 'interrupt', 'reason': 'barge_in',
                   't_ms': round(time.monotonic() * 1000)}
        if ack is not None:
            message['ack'] = {'text': ack[0], 'wav': base64.b64encode(ack[1]).decode('ascii')}
            self.ack_text = ack[0]
        self.grace_until = None
        self.close_held = False
        self.synth.cancel()
        self.send(message)
        self._clear_turn_draft()
        self._clear_reply_audio(unheard=int(ack is not None))
        self.trace.start('correction')
        self.playback_pending = False
        self.spec_wavs.clear()
        rollback = self.session.positions_since_snapshot() <= self.rollback_limit
        rolled = self.session.rollback() if rollback else False
        if not getattr(self.session, 'live_kv', False):
            self.session.abort_reply()
        # Magnitude live_kv は begin_correction が同じ request を保ったまま収集へ移る。
        # ここで abort すると live が閉じ、provisional の状態遷移が投げ直しと混ざる。
        self.mode = 'model'
        self.generation_done = False
        self.tick_buf = b''
        # 訂正発話が終わるまで溜め、終わってから音声ブロックとして追記して答え直す。
        # すぐ再生成すると「5個」の手前までしか聞こえていないことがある（実測）。
        self.collecting = True
        # taken より前の直近 2 秒（訂正の先頭）も合わせて使う。
        self.correction_buf = self.interjection_buf
        self.interjection_buf = b''
        self.correction_pending = self.correction_buf
        self.correction_frozen = False
        self.provisional = False
        self.draft_active = False
        self.correction_end = None
        self.correction_rolled = rolled
        self.correction_started = time.monotonic()
        self.partial_deadline = (self.correction_started + self.partial_draft_after_s
                                 if self.partial_draft_after_s > 0 else None)
        self.ack_playing = ack is not None
        self.ack_keep = VOICE_EVENTS if self.resumed_early else ACK_KEEP
        self.resumed_early = False
        self.ack_started = False
        self.ack_since = time.monotonic()
        self.ack_trail = ''
        # 割り込まれた元の発話も、遅れて文字起こしを出して履歴に残す（訂正の前の行）。
        # 訂正の音声ブロックを開くとこの音声は消えるので、開く前に渡す。
        turn, reply = self.chat_turn, self.chat_reply
        interrupted = self.session.user_audio()
        # 同じターンの確保済みの行に必ず戻す（二重の行を作らない）。
        cell = (self.user_chat if self.user_chat is not None
                and self.user_chat['turn'] == turn else None)
        if interrupted:
            callback = ((lambda text: self._update_chat(cell, text)) if cell is not None
                        else (lambda text: self.chat_user(text, 'turn', turn, reply)))
            if not self.session.transcribe(interrupted, callback) and cell is not None:
                self._update_chat(cell, '')
        elif cell is not None:
            self._update_chat(cell, '')
        # 訂正の発話も検出時点で「あなた（訂正）」の行を確保する（返答より先に並ぶ）。
        if self.correction_chat is None or self.correction_chat['done']:
            self.correction_chat = self._open_chat('correction', turn, self.chat_reply + 1)
        # 割り込みの先頭（taken より前の 2 秒）も同じ発話として ASR へ流す。
        # 訂正は correction_buf が自分のプリロールを持つ。通常ターン用の tail を
        # 足すと、直前の発話と同じ chunk が二重に入る。
        self._start_asr_turn(self.correction_chat, preroll=False)
        if self.asr_stream is not None and self.correction_buf:
            self.asr_stream.feed(self.correction_buf)
        # 訂正の音声ブロックを先に開き、取っておいた先頭 2 秒をすぐ追記する。
        self.session.begin_correction()
        self._pipe_correction(force=True)
        if ack is not None:
            log.info('ack sent immediately (%r, %.1fs)', ack[0],
                     (len(ack[1]) - 44) / 2 / 48000)
        self.next_token_at = None

    def _next_ack(self):
        if not self.ack_enabled:
            return None
        ack_wavs = getattr(self.synth, 'ack_wavs', None) or []
        if not ack_wavs:
            return None
        item = ack_wavs[self.ack_index % len(ack_wavs)]
        self.ack_index += 1
        return item

    def _collect_correction(self, event, step):
        # 相づちを止めた chunk も、ATD が聞いた時点では相づちの再生中の音。
        during_ack = self.ack_playing
        if during_ack and event in (TAKEN, RESUMED, END, EAGER):
            # 相づちの再生中でも、ユーザーが話し始めたら相づちだけ止める。
            self._stop_ack()
        self._add_correction_audio(step, event, during_ack)
        if (not self.provisional and self.session.block_active
                and self.partial_deadline is not None
                and time.monotonic() >= self.partial_deadline):
            # eager が来なくても、訂正の途中でドラフトを作り始める（後半と生成を重ねる）。
            self._start_provisional()
        if event == END:
            self.correction_end = self.chunk
        elif event == EAGER:
            # eager end 自体は end ではない。確定（END）を待つ間だけドラフトを走らせる。
            self.eager_chunk = self.chunk
            if not self.provisional:
                self._start_provisional()
        elif event in (TAKEN, RESUMED):
            self.correction_end = None
            self.eager_chunk = None
            if self.provisional:
                # eager が外れた。生成したドラフトだけ捨て、追記済みの音声は残す。
                self._cancel_provisional()
        too_long = len(self.correction_buf) >= int(12 * SR) * 2
        grace = (self.provisional_grace_chunks if self.provisional
                 else self.policy.grace_chunks)
        grace_done = (self.correction_end is not None
                      and self.chunk - self.correction_end >= grace)
        # END が来ないまま eager だけだった場合の保険（eager の確認窓 3 chunk + 1）。
        eager_timeout = (self.provisional and self.correction_end is None
                         and self.eager_chunk is not None
                         and self.chunk - self.eager_chunk >= 4)
        if too_long or grace_done or eager_timeout:
            self._finish_correction()

    def _start_provisional(self):
        """訂正発話の残りを待ちながら、返答ドラフトを裏で作り始める。"""
        if not self.session.block_active:
            return
        self.correction_frozen = True
        self.partial_deadline = None
        self.session.provisional_finalize()
        if not self.session.generating:
            # live_kv は訂正 span が伸びる間、model ターンを閉じず生成も始めない。
            # engine だけ provisional にすると、確定時の finalize_correction が抜ける。
            self.correction_frozen = False
            self.draft_active = False
            self.next_token_at = None
            log.info('provisional draft deferred until correction is final')
            return
        self.draft_base = self.session.draft_base
        self.provisional = True
        self.draft_active = True
        self.next_token_at = time.monotonic()
        log.info('provisional draft started at eager (base %d, pending %.2fs)',
                 self.draft_base, len(self.correction_pending) / 2 / SR)

    def _cancel_provisional(self):
        if not self.provisional:
            return
        self.session.drop_draft()
        self.provisional = False
        self.draft_active = False
        self.correction_frozen = False
        self.partial_deadline = None
        self.eager_chunk = None
        self.next_token_at = None
        # frozen 中に溜まった音声を、巻き戻したキャッシュへ改めて追記する。
        self._pipe_correction()
        log.info('provisional draft cancelled (resumed); audio kept')

    def _finish_correction(self):
        self._end_asr_turn()
        self.trace.mark('commit')
        self.end_audit.settle(self.chunk)
        correction = self.correction_buf
        pending = self.correction_pending
        self.correction_pending = b''
        self.collecting = False
        self.draft_active = False
        self.correction_end = None
        self.eager_chunk = None
        self.correction_frozen = False
        self.partial_deadline = None
        self.ack_playing = False
        kept = []
        draft_finished = bool(getattr(self.session, 'finished', False))
        if self.provisional:
            if pending:
                # eager のあとに続いた音声がある。生成したドラフトだけ捨てて音声を残す。
                self.session.drop_draft(keep_spec=True)
                self._append_correction_ticks(pending)
                self.session.finalize_correction()
                kept = self.session.keep_speculative(self.keep_clause_min_logprob,
                                                     self.keep_clauses)
                draft_finished = False
            else:
                # eager が正しかった。ドラフトをそのまま確定し、影響の無い文節を残す。
                self.session.set_speculative(False)
                kept = self.session.take_speculative()
            self.provisional = False
        else:
            if pending:
                self._append_correction_ticks(pending)
            self.session.finalize_correction()
        self.mode = 'model'
        self.generation_done = False
        self.tick_buf = b''
        self.interjection_buf = b''
        # 訂正発話は新しい返答の前の「あなた（訂正）」として出す。文字起こしは ASR の
        # 戻りを待つので、番号は今の値を渡して遅れて届いても正しい位置へ入るようにする。
        self.chat_reply += 1
        self.reply_spoken = False
        self.chat_corrected = True
        cell = self.correction_chat
        self.correction_chat = None
        if correction:
            turn, reply = self.chat_turn, self.chat_reply
            callback = ((lambda text: self._update_chat(cell, text)) if cell is not None
                        else (lambda text: self.chat_user(text, 'correction', turn, reply)))
            if not self.session.transcribe(correction, callback) and cell is not None:
                self._update_chat(cell, '')
        elif cell is not None:
            self._update_chat(cell, '')
        for clause in kept:
            self._emit_kept(clause)
        self.spec_wavs.clear()
        self.kept_clauses += len(kept)
        log.info('correction collected %.2fs; answer again (kept %d clauses, ack chunks %s)',
                 len(correction) / 2 / SR, len(kept), self.ack_trail or '-')
        if draft_finished:
            # eager 後のドラフトだけで最後まで話し終えていた。文節を送ってターンを閉じる。
            self._settle_generation()
            if kept:
                # 文節は送ったが、TV の playing=true が届く前。再生中の割り込みを受け付ける。
                self.generation_done = True
                self.mode = 'model'
            self.correction_buf = b''
            return
        # 残した文節があるときは、その続きを少しだけ先読みする。
        # 無いときは、前置きを飛ばして変更点に届くまで多めに進める（訂正経路の初回音声）。
        if kept:
            self._generate(10)
        else:
            self._generate_first(20)
        self.next_token_at = time.monotonic() + self.token_interval
        self.correction_buf = b''

    def _append_correction_ticks(self, pcm):
        tick_bytes = self.tick_samples * 2
        for offset in range(0, len(pcm) - tick_bytes + 1, tick_bytes):
            self.session.append_audio(pcm[offset:offset + tick_bytes])

    def _emit_kept(self, clause):
        """影響が無いと判定した文節を、合成済みの WAV ごと再利用する。"""
        self.note_reply_playback()
        self.reply_started = True
        self.chat_reply_clause(clause['spoken'])
        wav = self.spec_wavs.pop(clause['text'], None)
        if wav is not None:
            self.direct_seq += 1
            self._note_audio(_wav_seconds(wav))
            self.send({'type': 'clause', 'seq': self.direct_seq, 'text': clause['text'],
                       'spoken': clause['spoken'], 'kept': True,
                       'pause_s': self.spec_pauses.pop(clause['text'], 0.0),
                       'wav': base64.b64encode(wav).decode('ascii')})
        else:
            self.reply_jobs.append(self.synth.commit(clause['spoken'], clause['text']))

    def _generate(self, budget):
        for _ in range(max(0, budget)):
            if not self.session.generate_one():
                break
        if getattr(self.session, 'finished', False):
            if self.turn_draft:
                self._batch_reply(final=True)
                self.next_token_at = None   # 確定を待つ
            elif self.provisional:
                # 確定前のドラフトが先に終わった。ここでは履歴を確定せず、end を待つ。
                self.draft_active = False
                self.next_token_at = None
            else:
                self._settle_generation()
        elif self.mode == 'model' and not self.collecting:
            self._batch_reply()

    def pump(self):
        """マイクの到着と切り離して、返答の生成を実時間で進める（EngineServer が定期実行）。"""
        self._commit_early(self.chunk - 1)
        self._commit_before_end()
        if self.grace_until is not None and time.monotonic() - self.stepped_at > MIC_STALL_S:
            self._end_shortened_grace()     # マイクが止まり、元の猶予の終わりが来ない
        if (self.mode != 'model' and not self.turn_draft) or self.generation_done \
                or not self.session.generating:
            self.next_token_at = None
            return 0
        if self.collecting and not self.draft_active:
            self.next_token_at = None
            return 0
        now = time.monotonic()
        interval = self.draft_interval if self.draft_active else self.token_interval
        if self.bursting:
            count = self._run_burst()
            self.next_token_at = now + interval if self.session.generating else None
            return count
        if self.turn_draft:
            # 続きは確定後に実時間ペースで作る。先に作り切ると、返答中の割り込みを
            # 訂正として扱えず、外れたときに捨てる合成も増える。
            if self.whole_reply:
                self._batch_reply()     # 届いた続きを、表に出さないまま合成だけ始める
            return 0
        if not self.collecting:
            self._batch_reply()
            self._finish_heard_reply()
            if not self.session.generating:
                return 0
        if self.next_token_at is None:
            self.next_token_at = now + interval
            return 0
        count = 0
        while now >= self.next_token_at and count < 2:
            self._generate(1)
            count += 1
            if self.next_token_at is None or not self.session.generating:
                break
            self.next_token_at += interval
        if self.next_token_at is not None and self.next_token_at < now - 0.5:
            # 長く止まっていた分をまとめて吐き出さない（音声より先に走りすぎない）。
            self.next_token_at = now
        return count

    # ---- 操作画面のチャット欄 ----

    def _chat(self, role, text, kind, turn, reply):
        text = (text or '').strip()
        if not text:
            return False
        self.send(chat_message(role, text, turn=turn, reply=reply, kind=kind))
        return True

    def _open_chat(self, kind, turn, reply):
        """発話の検出時点で「あなた」の吹き出しを 1 つ確保する（中身は文字起こしで埋める）。"""
        self.chat_seq += 1
        cell = {'id': f'{kind}-{self.chat_seq}', 'kind': kind, 'turn': turn, 'reply': reply,
                'done': False}
        self.open_chats.append(cell)
        self.send(chat_message('user', '', turn=turn, reply=reply, kind=kind,
                               chat_id=cell['id'],
                               state='correcting' if kind == 'correction' else 'listening'))
        return cell

    def _update_chat(self, cell, text):
        """確保済みの吹き出しを、同じ位置（同じ id）のまま文字起こしで更新する。"""
        if cell is None or cell['done']:
            return False
        cell['done'] = True
        if cell in self.open_chats:
            self.open_chats.remove(cell)
        text = (text or '').strip() or CHAT_UNHEARD
        self.send(chat_message('user', text, turn=cell['turn'], reply=cell['reply'],
                               kind=cell['kind'], chat_id=cell['id'], state='done'))
        return True

    def _chat_partial(self, cell, text):
        """発話の途中経過を、確保済みの同じ行へ入れる（行は閉じない＝確定で置き換わる）。"""
        if cell is None or cell['done']:
            return False
        text = (text or '').strip()
        if not text:
            return False
        self.send(chat_message('user', text, turn=cell['turn'], reply=cell['reply'],
                               kind=cell['kind'], chat_id=cell['id'], state='partial'))
        return True

    def on_asr_partial(self, cell, text):
        """StreamingTranscriber から届く途中経過（別スレッド）。"""
        self._chat_partial(cell, text)

    def _start_asr_turn(self, cell, preroll=True):
        if self.asr_stream is None:
            return
        self.asr_stream.begin_turn(cell)
        tail, self.asr_tail = self.asr_tail, b''
        if preroll and tail:
            # ATD が発話の始まりに気づく前の分を、頭出しとして流す。
            self.asr_stream.feed(tail)

    def _end_asr_turn(self):
        if self.asr_stream is None:
            return
        self.asr_stream.end_turn()
        self.asr_tail = b''

    def _current_user_chat(self):
        """今のターンで、まだ文字起こしを待っている「あなた」の吹き出し。"""
        cell = self.user_chat
        if cell is None or cell['done'] or cell['turn'] != self.chat_turn:
            return None
        return cell

    def _fail_open_chats(self):
        """待っている吹き出しを「聞き取れませんでした」で閉じる（順序はそのまま）。"""
        for cell in list(self.open_chats):
            self._update_chat(cell, '')
        self.open_chats = []
        self.user_chat = None
        self.correction_chat = None

    def chat_user(self, text, kind='turn', turn=None, reply=None):
        """ユーザーの発話（文字起こし）。確定したターン・返答の番号を付けて送る。"""
        return self._chat('user', text, kind,
                          self.chat_turn if turn is None else turn,
                          self.chat_reply if reply is None else reply)

    def chat_reply_clause(self, spoken):
        """返答の文節（身ぶりタグを除いた読み上げ文）。文節ごとに 1 行として送る。"""
        if not PUNCT_ONLY.match(spoken):
            self.reply_spoken = True
        return self._chat('assistant', spoken, 'reply', self.chat_turn, self.chat_reply)

    def _settle_generation(self):
        """生成が終わった。残りの音声を渡して返答を閉じる。

        短縮したターンの元の猶予が残っている間は、音声だけ渡して、閉じるのを待つ。閉じると発話の音声が
        消え、その後の話し続けを訂正にできない。
        """
        if not self.reply_spoken and hasattr(self.session, 'unspoken_reply'):
            clauses = self.session.unspoken_reply()     # 無言で終えない
            log.info('reply had nothing to say; speaking %d fallback clauses', len(clauses))
            for clause in clauses:
                self.on_reply_clause(strip_tags(clause, self.session.gestures), clause)
        self._batch_reply(final=True)
        self.next_token_at = None
        self.burst_max = 0
        if self.grace_until is not None:
            self.close_held = True
            return
        self._close_generation()

    def _close_generation(self):
        """返答を履歴に入れ、発話の音声を手放す。以後の発話は新しいターンになる。"""
        if self._reply_synthesizing():
            # 先読みの合成中に前の文節が鳴ると、再生待ちは一度解ける。まだ鳴る音声があるので戻す。
            self.playback_pending = True
        turn, reply = self.chat_turn, self.chat_reply
        cell = self._current_user_chat()
        # 訂正発話は先に「あなた（訂正）」として出している。同じ音声を二重に出さない。
        if self.chat_corrected:
            on_user_text = None
            fallback = None
        elif cell is not None:
            on_user_text = lambda text: self._update_chat(cell, text)
            fallback = cell
        else:
            on_user_text = lambda text: self.chat_user(text, 'turn', turn, reply)
            fallback = None
        self.chat_corrected = False
        submitted = self.session.finish_model_turn(on_user_text=on_user_text)
        if fallback is not None and not submitted:
            # ASR に渡せなかった（応答が空・音声が無い・待ち行列が満杯）。行は残して閉じる。
            self._update_chat(fallback, '')
        self.generation_done = True
        self.tick_buf = b''
        self.interjection_buf = b''
        self.collecting = False
        self.correction_buf = b''
        self.correction_pending = b''
        self.provisional = False
        self.draft_active = False
        self.ack_playing = False
        self.ack_started = False
        if not self.playing and not self.playback_pending:
            self.generation_done = False
            self.mode = 'idle'

    def stats(self):
        return {'mode': self.mode, 'playing': self.playing, 'chunk': self.chunk,
                'playback_pending': self.playback_pending,
                'grace_cancelled': self.policy.grace_cancelled, 'vap_commits': self.vap_commits,
                'early_ends': self.early_ends,
                'barge_ins': self.policy.barge_ins,
                'backchannels': self.policy.backchannels, 'echo_dropped_bytes': self.echo_dropped,
                'ack_playing': self.ack_playing, 'ack_dropped_bytes': self.ack_dropped,
                'ack_kept_bytes': self.ack_kept, 'pre_acks': self.pre_acks,
                'provisional': self.provisional,
                'turn_drafts': self.turn_drafts, 'turn_drafts_used': self.turn_drafts_used,
                'latency_last': self.trace.last,
                'end_audit': self.end_audit.summary(),
                **({'vap_shadow': self.vap_shadow.stats()} if self.vap_shadow is not None else {}),
                'kept_clauses': self.kept_clauses,
                **(self.asr_stream.stats() if self.asr_stream is not None else {}),
                **getattr(self.session, 'stats', lambda: {})()}


class GemmaSession:
    """Gemma 4 E4B の KV キャッシュと文節 commit（torch を使う部分）。"""

    def __init__(self, model_dir, max_tokens=48, on_clause=None, history_turns=4,
                 transcriber=None, summary_max_chars=400, on_spec_clause=None,
                 mtp_enabled=True, mtp_assistant_dir=None, mtp_k=2):
        import numpy as np
        import torch
        from transformers import (AutoProcessor, BitsAndBytesConfig, DynamicCache,
                                  Gemma4ForConditionalGeneration)

        self.np = np
        self.torch = torch
        self.proc = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
        self.tok = self.proc.tokenizer
        self.model = Gemma4ForConditionalGeneration.from_pretrained(
            model_dir, dtype=torch.bfloat16, device_map={'': 'cuda'}, use_kernels=False,
            local_files_only=True,
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                llm_int8_skip_modules=['model.audio_tower', 'model.embed_audio', 'lm_head'],
            )).eval()
        self.dev = 'cuda'
        self.max_tokens = max_tokens
        self.on_clause = on_clause
        self.on_spec_clause = on_spec_clause
        self.transcriber = transcriber
        self.history_turns = history_turns
        self.summary_max_chars = summary_max_chars
        self.mtp_enabled = bool(mtp_enabled)
        self.mtp_active = self.mtp_enabled
        self.mtp_k = max(1, int(mtp_k))
        self.assistant = None
        self.mtp_rounds = 0
        self.mtp_proposed = 0
        self.mtp_accepted = 0
        self.mtp_generated = 0
        self.mtp_draft_s = 0.0
        self.mtp_verify_s = 0.0
        self.mtp_fallbacks = 0
        self.mtp_fallback_reason = None
        # 1 応答ごとの受入ウィンドウ（フォールバック判定用）。累計 stats とは別に持つ。
        self.mtp_window_rounds = 0
        self.mtp_window_proposed = 0
        self.mtp_window_accepted = 0
        self._mtp_prev = False
        if self.mtp_active:
            try:
                from transformers import Gemma4AssistantForCausalLM
                assistant_dir = mtp_assistant_dir or str(model_dir) + '-assistant'
                self.assistant = Gemma4AssistantForCausalLM.from_pretrained(
                    assistant_dir, dtype=torch.bfloat16, device_map={'': 'cuda'},
                    local_files_only=True).eval()
            except Exception as exc:  # noqa: BLE001  assistant が無くても通常生成を継続する
                self._disable_mtp('assistant load: %s' % exc)
        self.boa = self.tok.convert_tokens_to_ids(self.tok.boa_token)
        self.eoa = self.tok.convert_tokens_to_ids(self.tok.eoa_token)
        self.audio_token = self.tok.convert_tokens_to_ids(self.tok.audio_token)
        self.turn_end = self.tok.convert_tokens_to_ids('<turn|>')
        self.eos = self.tok.eos_token_id
        self.system_prompt = ''
        self.gestures = []
        self.turns = []          # [{'user': 文字起こし, 'assistant': 返答}]（音声は残さない）
        self.summary = ''        # history_turns より古いターンの抽出要約
        self.lock = threading.Lock()
        self.user_suffix = ''
        self.mode = 'idle'
        self.block_active = False
        self.generating = False
        self.finished = False
        self.response_ids = []
        self.clause_buf = ''
        self.emitted = ''
        self.clause_token_start = 0
        self.speculative = False
        self.spec_clauses = []
        self.correction_mode = False
        self.draft_base = 0
        self.tick_ms = []
        self.snapshot = {'positions': 0}
        self.cache = None
        self.reset()

    # ---- プロンプト ----

    def set_prompt(self, system_prompt='', gestures=()):
        self.system_prompt = system_prompt or ''
        self.gestures = list(gestures or ())
        with self.lock:
            self.turns = []
            self.summary = ''
        self.reset()

    def _messages(self, current_user=None):
        messages = []
        system = self.system_prompt
        if self.summary:
            system = (system + '\n\nこれまでの会話の要約: ' + self.summary).strip()
        if system:
            messages.append({'role': 'system', 'content': system})
        with self.lock:
            turns = list(self.turns)
        for turn in turns:
            if turn.get('user'):
                messages.append({'role': 'user', 'content': turn['user']})
            if turn.get('assistant'):
                messages.append({'role': 'assistant', 'content': turn['assistant']})
        messages.append({'role': 'user', 'content': (
            [{'type': 'audio'}] if current_user is None else current_user)})
        return messages

    def reset(self):
        from transformers import DynamicCache
        self.mode = 'idle'
        self.block_active = False
        self.generating = False
        self.finished = False
        self.response_ids = []
        self.clause_buf = ''
        self.emitted = ''
        self.clause_token_start = 0
        self.speculative = False
        self.spec_clauses = []
        self.correction_mode = False
        self.draft_base = 0
        self._positions = 0
        self._audio_pcm = b''
        self._pcm_history = b''
        self._text_user = ''
        self.tick_ms = []
        self.snapshot = {'positions': 0}
        self._mtp_pending = []
        self._mtp_hidden = None
        self._mtp_shared_kv = None
        self._mtp_last_token = None
        self._mtp_checkpoint = None
        self._mtp_prev = False
        self.mtp_window_rounds = 0
        self.mtp_window_proposed = 0
        self.mtp_window_accepted = 0
        self.cache = DynamicCache(config=self.model.config.get_text_config())
        self.cache.activate_past_recording()

    def start_user_turn(self):
        """履歴（テキスト）＋今回の音声の前置きを作り直す。ターンごとに 1 回だけ払う。"""
        self.reset()
        with self.lock:
            turns = len(self.turns)
            summary = len(self.summary)
        log.info('new turn from %d text turns + %d chars of summary (audio cache dropped)',
                 turns, summary)
        template = self.tok.apply_chat_template(self._messages(), add_generation_prompt=True, tokenize=False)
        prefix, suffix = template.split(self.tok.audio_token)
        self.user_suffix = suffix
        self._append_ids(self.tok.encode(prefix, add_special_tokens=False) + [self.boa])
        self.mode = 'user'
        self.block_active = True

    def start_text_turn(self, text):
        """音声ブロックを挟まず、テキストの user ターンから返答生成を始める。"""
        text = str(text or '').strip()
        if not text:
            raise ValueError('text turn must not be empty')
        self.reset()
        self._text_user = text
        template = self.tok.apply_chat_template(
            self._messages(text), add_generation_prompt=True, tokenize=False)
        self._append_ids(self.tok.encode(template, add_special_tokens=False), capture_mtp=True)
        self._begin_model_reply()

    def _begin_model_reply(self):
        self.block_active = False
        self.mode = 'model'
        self.generating = True
        self.finished = False
        self.response_ids = []
        self.clause_buf = ''
        self.emitted = ''
        self.clause_token_start = 0
        self.speculative = False
        self.spec_clauses = []
        self.correction_mode = False
        self._prime_mtp_first_token()
        self.snapshot = {'positions': self._positions}

    # ---- キャッシュ操作 ----

    def _append_ids(self, ids, logits_to_keep=1, capture_mtp=False):
        if not ids:
            return None
        torch = self.torch
        tensor = torch.tensor([ids], dtype=torch.long, device=self.dev)
        capture = bool(capture_mtp and self.mtp_active)
        kwargs = {}
        if capture:
            kwargs = {'output_hidden_states': True, 'return_shared_kv_states': True}
        with torch.no_grad():
            out = self.model(input_ids=tensor, cache=self.cache, use_cache=True,
                             logits_to_keep=logits_to_keep, **kwargs)
        self.last_logits = out.logits[:, -1:]
        if capture:
            self._mtp_hidden = out.hidden_states[-1][:, -1:]
            self._mtp_shared_kv = out.shared_kv_states
            self._mtp_last_token = int(ids[-1])
            # cache には最後の token が入っている。次の round は同じ token の
            # hidden + embedding から下書きする（最初の 1 round と同じ向き）。
            self._mtp_prev = False
        self._positions += tensor.shape[1]
        self._trim_sliding()
        return out.logits

    @staticmethod
    def _trim_shared_kv(shared, length):
        return {key: (value[0][:, :, :length, :], value[1][:, :, :length, :])
                for key, value in shared.items()}

    def _crop_cache(self, n):
        """末尾 n token を、sliding 層の過去記録を保ったまま捨てる。"""
        if n <= 0:
            return
        for layer in self.cache.layers:
            if not hasattr(layer, 'get_seq_length'):
                continue  # shared KV を使う DummyLayer は cache を持たない
            current = layer.get_seq_length()
            window = getattr(layer, 'sliding_window', None)
            keys = getattr(layer, 'keys', None)
            values = getattr(layer, 'values', None)
            if window is not None and keys is not None and keys.shape[-2] >= n:
                # DynamicSlidingWindowLayer.crop は過去記録を window-1 まで縮める。
                # MTP の検証でこれを繰り返すと rollback に必要な記録まで失うため、
                # 保持している最近傍の KV から末尾 n 個だけを除き、位置も戻す。
                layer.keys = keys[..., :-n, :]
                layer.values = values[..., :-n, :]
                target = current - n
                if target < window and layer.keys.shape[-2] > target:
                    # 窓未満へ戻るときは attention mask と同じ長さにする。
                    layer.keys = layer.keys[..., :target, :]
                    layer.values = layer.values[..., :target, :]
                layer.cumulative_length = target
                continue
            layer.crop(-n)

    def _disable_mtp(self, reason):
        if self.mtp_active:
            self.mtp_fallbacks += 1
        self.mtp_active = False
        self.mtp_fallback_reason = str(reason)
        self._mtp_hidden = None
        self._mtp_shared_kv = None
        # prev 状態のときは、cache に入っていない最後の token（bonus）を通常生成の
        # 直前に流し込む必要がある。ここでは消さず、generate_one の _flush_mtp_tail に任せる。
        if not getattr(self, '_mtp_prev', False):
            self._mtp_last_token = None
        log.warning('MTP disabled; continuing with normal generation (%s)', reason)

    def _flush_mtp_tail(self):
        """prev 状態で cache に入っていない最後の token を、通常生成の前に 1 回だけ追記する。"""
        if not getattr(self, '_mtp_prev', False):
            return
        token = self._mtp_last_token
        self._mtp_prev = False
        self._mtp_last_token = None
        if token is None:
            return
        try:
            self._append_ids([int(token)], capture_mtp=bool(self.mtp_active))
        except (RuntimeError, ValueError) as exc:
            log.warning('MTP tail flush failed: %s', exc)
            self._disable_mtp('tail flush: %s' % exc)

    def _prime_mtp_first_token(self):
        """prefill の logits から最初の返答 token を確定し、bonus 待ちの prev 状態にする。

        transformers の MTP は、直前 round の bonus token を cache に入れずに次の検証へ
        まとめて流す。最初の返答 token も同じ扱いにすると、最初の 1 round を同じ token の
        hidden/embedding で無駄に消費せず、受入率も上がる（S7 実測）。
        """
        if not (self.mtp_active and self.assistant is not None and self.last_logits is not None):
            return
        token = int(self.last_logits[0, -1].argmax())
        self._mtp_pending = [token]
        self._mtp_prev = True
        self._mtp_last_token = token
        self.mtp_window_rounds = 0
        self.mtp_window_proposed = 0
        self.mtp_window_accepted = 0
        # hidden/shared は prefill 最後の token（= 最初の返答 token の 1 つ前）のもの。
        # _append_ids(capture_mtp=True) が設定済み。prev の意味に合わせてそのまま使う。

    def _restore_mtp_checkpoint(self):
        checkpoint = self._mtp_checkpoint
        self._mtp_checkpoint = None
        if checkpoint is None:
            return
        # 失敗したラウンドで追加した token は検証済みとは限らないため、通常生成へ
        # 戻す前に必ず捨てる。cache も checkpoint の位置へ巻き戻す。
        self._mtp_pending = []
        positions, logits, hidden, shared, last_token, prev = checkpoint
        n = self._positions - positions
        if n > 0:
            try:
                self._crop_cache(n)
            except (RuntimeError, ValueError) as exc:
                log.warning('MTP rollback failed: %s', exc)
        self._positions = positions
        self.last_logits = logits
        self._mtp_hidden = hidden
        self._mtp_shared_kv = shared
        self._mtp_last_token = last_token
        self._mtp_prev = prev

    def _record_mtp_round(self, proposed, accepted, produced, draft_s, verify_s):
        self.mtp_rounds += 1
        self.mtp_proposed += proposed
        self.mtp_accepted += accepted
        self.mtp_generated += produced
        self.mtp_draft_s += draft_s
        self.mtp_verify_s += verify_s
        self.mtp_window_rounds += 1
        self.mtp_window_proposed += proposed
        self.mtp_window_accepted += accepted
        # S5 の実測では最初の 3 ラウンドは受入 0 でも、後半に 27.5% まで回復した。
        # 序盤だけで切らず、1 応答内で 8 ラウンド（k=2 で 16 提案 token）進めても
        # 利得が無い場合だけ、そのセッションを通常生成に固定する。S7 の最良構成
        # （k=2, 最初の token を prime）は受入率 74% なので、通常は達しない。
        rate = self.mtp_window_accepted / max(1, self.mtp_window_proposed)
        if self.mtp_window_rounds >= 8 and rate < 0.10:
            self._disable_mtp('low acceptance: %d/%d'
                              % (self.mtp_window_accepted, self.mtp_window_proposed))

    def _fill_mtp_buffer(self):
        """assistant の下書きを target で検証し、確定した token だけ内部バッファへ入れる。"""
        if self._mtp_hidden is None or self._mtp_shared_kv is None or self.assistant is None:
            self._disable_mtp('target state unavailable')
            return
        self._mtp_checkpoint = (self._positions, self.last_logits, self._mtp_hidden,
                                self._mtp_shared_kv, self._mtp_last_token,
                                getattr(self, '_mtp_prev', False))
        try:
            self._mtp_round()
        except Exception as exc:  # noqa: BLE001  投機生成の失敗で返答自体を止めない
            self._restore_mtp_checkpoint()
            self._disable_mtp('runtime: %s' % exc)
        else:
            self._mtp_checkpoint = None

    def _mtp_round(self):
        torch = self.torch
        k = self.mtp_k
        prev = bool(getattr(self, '_mtp_prev', False))
        length = self.cache.get_seq_length()
        # prev のときは最後の token（bonus）が cache に入っていないので、その位置は length。
        position = torch.tensor([[length if prev else length - 1]], dtype=torch.long, device=self.dev)
        hidden = self._mtp_hidden
        token = self._mtp_last_token
        draft = []
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(k):
            emb = self.model.get_input_embeddings()(
                torch.tensor([[token]], dtype=torch.long, device=self.dev))
            with torch.no_grad():
                out = self.assistant(
                    inputs_embeds=torch.cat([emb, hidden], dim=-1),
                    position_ids=position,
                    shared_kv_states=self._trim_shared_kv(self._mtp_shared_kv, length),
                    use_cache=False)
            token = int(out.logits[:, -1].argmax())
            hidden = out.last_hidden_state[:, -1:]
            draft.append(token)
        torch.cuda.synchronize()
        draft_s = time.perf_counter() - t0

        # prev のときは、cache に入っていない bonus を先頭に足して 1 forward で検証する。
        feed = ([self._mtp_last_token] + draft) if prev else draft
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = self.model(input_ids=torch.tensor([feed], dtype=torch.long, device=self.dev),
                             cache=self.cache, use_cache=True, logits_to_keep=len(feed),
                             output_hidden_states=True, return_shared_kv_states=True)
        self._positions += len(feed)
        verified_logits = out.logits
        verified_hidden = out.hidden_states[-1]
        verified_kv = out.shared_kv_states

        if prev:
            # feed[0] は前 round の bonus。draft[i] は verify logits[i] と比較する。
            match = 0
            for i in range(k):
                if int(verified_logits[0, i].argmax()) == draft[i]:
                    match += 1
                else:
                    break
            drop = k - match
            if drop:
                self._crop_cache(drop)
                self._positions -= drop
            # cache の末尾は feed[match]（match=0 なら bonus 自身、match>0 なら受理した draft）。
            self._mtp_hidden = verified_hidden[:, match:match + 1]
        else:
            match = 0
            if int(self.last_logits[0, -1].argmax()) == draft[0]:
                match = 1
                for i in range(1, k):
                    if int(verified_logits[0, i - 1].argmax()) == draft[i]:
                        match += 1
                    else:
                        break
            drop = k - match
            if drop:
                self._crop_cache(drop)
                self._positions -= drop
            self._mtp_hidden = (verified_hidden[:, match - 1:match] if match else hidden)

        self._mtp_shared_kv = self._trim_shared_kv(
            verified_kv, self.cache.get_seq_length())
        # 不一致位置の target greedy token（または全一致なら最後の次）が次の bonus。
        if prev:
            next_token = int(verified_logits[0, match].argmax())
            self.last_logits = verified_logits[:, match:match + 1]
        elif match:
            next_token = int(verified_logits[0, match - 1].argmax())
            self.last_logits = verified_logits[:, match - 1:match]
        else:
            next_token = int(self.last_logits[0, -1].argmax())
        self._mtp_last_token = next_token
        self._mtp_prev = True
        self._mtp_pending.extend(draft[:match])
        self._mtp_pending.append(next_token)
        self._trim_sliding()
        torch.cuda.synchronize()
        verify_s = time.perf_counter() - t0
        self._record_mtp_round(k, match, len(self._mtp_pending), draft_s, verify_s)

    def _trim_sliding(self, k_max=320):
        for layer in self.cache.layers:
            if getattr(layer, 'is_sliding', False) and getattr(layer, 'record_past', False):
                keep = layer.sliding_window - 1 + k_max
                if layer.keys is not None and layer.keys.shape[-2] > keep:
                    layer.keys = layer.keys[..., -keep:, :]
                    layer.values = layer.values[..., -keep:, :]

    def _lm_with_soft(self, ids_1xL, soft_tokens):
        m = self.model.model
        tcfg = self.model.config.get_text_config()
        audio_mask = ids_1xL == self.model.config.audio_token_id
        llm_ids = ids_1xL.clone()
        llm_ids[audio_mask] = tcfg.pad_token_id
        inputs_embeds = m.get_input_embeddings()(llm_ids)
        per_layer_inputs = m.language_model.get_per_layer_inputs(llm_ids, None)
        per_layer_inputs = m.language_model.project_per_layer_inputs(inputs_embeds, per_layer_inputs)
        emb = inputs_embeds.masked_scatter(audio_mask.unsqueeze(-1), soft_tokens.to(inputs_embeds.dtype))
        out = m.language_model(inputs_embeds=emb, per_layer_inputs=per_layer_inputs, cache=self.cache,
                               use_cache=True, logits_to_keep=1)
        return out.last_hidden_state

    def _n_soft(self, mask_row):
        m = mask_row.tolist() if self.torch.is_tensor(mask_row) else list(mask_row)
        for _ in range(2):
            m = m[::2][:(len(m) + 2 - 3) // 2 + 1]
        return sum(m)

    def append_audio(self, tick):
        """480ms（12 soft token）を 1 回の forward で追記する。5.76s 窓は毎回作り直す。"""
        np, torch = self.np, self.torch
        samples = np.frombuffer(tick, dtype=np.int16).astype(np.float32) / 32768.0
        self._audio_pcm += tick
        self._pcm_history = (self._pcm_history + tick)[-GEMMA_WINDOW * 2:]
        window = np.frombuffer(self._pcm_history, dtype=np.int16).astype(np.float32) / 32768.0
        fe = self.proc.feature_extractor([window], sampling_rate=SR, return_tensors='pt')
        fe_tail = self.proc.feature_extractor([samples], sampling_rate=SR, return_tensors='pt')
        n = self._n_soft(fe_tail['input_features_mask'][0])
        if n <= 0:
            return
        ids = torch.tensor([[self.audio_token] * n], dtype=torch.long, device=self.dev)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = self.model.model.get_audio_features(
                fe['input_features'].to(self.dev), fe['input_features_mask'].to(self.dev),
                return_dict=True)
            soft = out.pooler_output[out.attention_mask][-n:]
            hidden = self._lm_with_soft(ids, soft)
            if self.generating:
                self.last_logits = self.model.lm_head(hidden[:, -1:])
        torch.cuda.synchronize()
        self._positions += n
        self.tick_ms.append(round((time.perf_counter() - t0) * 1000, 2))
        self.tick_ms = self.tick_ms[-100:]
        self._trim_sliding()

    # ---- ターンの区切り ----

    def finalize_user(self):
        self._append_ids([self.eoa] + self.tok.encode(self.user_suffix, add_special_tokens=False),
                         capture_mtp=True)
        self._begin_model_reply()

    # ---- 割り込み・投機生成 ----

    def begin_correction(self):
        """割り込み後、訂正音声を受け取るための新しい音声ブロックを開く。"""
        self._mtp_pending = []
        self._mtp_hidden = None
        self._mtp_shared_kv = None
        self._mtp_last_token = None
        self._mtp_prev = False
        self.generating = False
        self.finished = False
        self.response_ids = []
        self.clause_buf = ''
        self.emitted = ''
        self.clause_token_start = 0
        self.speculative = True
        self.spec_clauses = []
        self.correction_mode = True
        if not self.block_active:
            self._append_ids([self.boa])
        self.block_active = True
        self._pcm_history = b''
        self._audio_pcm = b''

    def provisional_finalize(self):
        """eager end で、確定を待たずに返答ドラフトを始められる状態にする。"""
        self.draft_base = self._positions
        self._append_ids([self.eoa])
        self.block_active = False
        self._append_ids(self.tok.encode(CORRECTION_CUE, add_special_tokens=False),
                         capture_mtp=True)
        self.mode = 'model'
        self.generating = True
        self.finished = False
        self.response_ids = []
        self.clause_buf = ''
        self.emitted = ''
        self.clause_token_start = 0
        self.speculative = True
        self.spec_clauses = []
        self.correction_mode = True
        self._prime_mtp_first_token()
        self.snapshot = {'positions': self._positions}

    def drop_draft(self, keep_spec=False):
        """eager 後に続きがあったとき、生成したドラフト（eoa＋cue＋token）だけ捨てる。"""
        self._mtp_pending = []
        self._mtp_hidden = None
        self._mtp_shared_kv = None
        self._mtp_last_token = None
        self._mtp_prev = False
        n = self._positions - self.draft_base
        if n > 0:
            try:
                self._crop_cache(n)
                self._positions = self.draft_base
            except (RuntimeError, ValueError) as exc:
                log.warning('drop_draft failed: %s', exc)
                return False
        self.block_active = True
        self.generating = False
        self.finished = False
        self.response_ids = []
        self.clause_buf = ''
        self.emitted = ''
        self.clause_token_start = 0
        self.speculative = True
        self.correction_mode = True
        if not keep_spec:
            self.spec_clauses = []
        return True

    def finalize_correction(self):
        """訂正音声を追記し終えたら、答え直しの生成を開始する。"""
        if not self.block_active:
            self._append_ids([self.boa])
            self.block_active = True
        self._append_ids([self.eoa])
        self.block_active = False
        self._append_ids(self.tok.encode(CORRECTION_CUE, add_special_tokens=False),
                         capture_mtp=True)
        self.mode = 'model'
        self.generating = True
        self.finished = False
        self.response_ids = []
        self.clause_buf = ''
        self.emitted = ''
        self.clause_token_start = 0
        self.speculative = False
        self.correction_mode = True
        self._prime_mtp_first_token()
        self.snapshot = {'positions': self._positions}

    def set_speculative(self, value):
        self.speculative = bool(value)

    def take_speculative(self):
        clauses, self.spec_clauses = self.spec_clauses, []
        return clauses

    def keep_speculative(self, min_logprob=-0.9, limit=2):
        """訂正の影響を受けない文節を、モデルへの探り（probe）で選んで残す。"""
        kept = []
        for clause in self.spec_clauses[:limit]:
            if self.probe_keep(clause['ids'], clause['text'], min_logprob)[0]:
                # つなぎ言葉はキャッシュには残すが、読み上げは後ろの実質的な文節から始める。
                if is_substantive(clause['spoken']):
                    kept.append(clause)
            else:
                break
        self.spec_clauses = []
        return kept

    def probe_keep(self, ids, text, min_logprob=-0.9):
        """候補文節の token 列を新しい文脈へ 1 回で流し、確率が高ければ残す。

        受け入れたときは、その forward の最後の logits をそのまま次の生成に使う。
        棄却したときは crop で元に戻す（音声キャッシュには触れない）。
        """
        if not ids or self.last_logits is None:
            return False, None
        torch = self.torch
        # 候補文節は「cache に入っていない最後の token」の後ろに続く。probe の前に
        # その token を cache へ流し、候補と同じ文脈で 1 forward にする。
        if getattr(self, '_mtp_prev', False):
            self._flush_mtp_tail()
        saved_logits = self.last_logits
        saved_pos = self._positions
        saved_ids = list(self.response_ids)
        saved_text = self.emitted
        saved_start = self.clause_token_start
        saved_mtp = (self._mtp_hidden, self._mtp_shared_kv, self._mtp_last_token,
                     getattr(self, '_mtp_prev', False))
        avg = None
        try:
            scores = [torch.log_softmax(saved_logits[0, -1].float(), dim=-1)[int(ids[0])].item()]
            logits = self._append_ids(list(ids), logits_to_keep=len(ids), capture_mtp=True)
            for i in range(len(ids) - 1):
                scores.append(
                    torch.log_softmax(logits[0, i].float(), dim=-1)[int(ids[i + 1])].item())
            avg = sum(scores) / len(scores)
            if avg >= min_logprob:
                self.response_ids.extend(int(token) for token in ids)
                self.emitted += text
                self.clause_token_start = len(self.response_ids)
                log.info('kept clause after probe %r (avg logp %.2f)', text[:40], avg)
                return True, avg
        except Exception as exc:  # noqa: BLE001  探りの失敗は「残さない」に倒す
            log.warning('probe failed: %s', exc)
        n = self._positions - saved_pos
        if n > 0:
            try:
                self._crop_cache(n)
                self._positions = saved_pos
            except (RuntimeError, ValueError) as exc:
                log.warning('probe rollback failed: %s', exc)
        self.last_logits = saved_logits
        self.response_ids = saved_ids
        self.emitted = saved_text
        self.clause_token_start = saved_start
        (self._mtp_hidden, self._mtp_shared_kv, self._mtp_last_token,
         self._mtp_prev) = saved_mtp
        return False, avg
    def positions_since_snapshot(self):
        return self._positions - self.snapshot['positions']

    def rollback(self):
        """スナップショット（user ターン確定直後）まで cache を巻き戻す。"""
        self._mtp_pending = []
        self._mtp_hidden = None
        self._mtp_shared_kv = None
        self._mtp_last_token = None
        self._mtp_prev = False
        n = self.positions_since_snapshot()
        if n <= 0:
            return False
        try:
            self._crop_cache(n)
        except (RuntimeError, ValueError) as exc:
            log.warning('rollback failed: %s', exc)
            return False
        self._positions -= n
        self.block_active = False
        return True

    def abort_reply(self):
        """割り込みで打ち切った draft を捨て、訂正の収集が終わるまで生成を止める。"""
        self._mtp_pending = []
        self._mtp_hidden = None
        self._mtp_shared_kv = None
        self._mtp_last_token = None
        self._mtp_prev = False
        self.generating = False
        self.finished = False
        self.response_ids = []
        self.clause_buf = ''
        self.emitted = ''

    def restart_reply(self, after_barge, correction=None):
        """割り込み後の再生成。訂正音声を音声ブロックとして追記してから作り直す。"""
        if correction is None:
            correction = self._audio_pcm
        self.generating = True
        self.finished = False
        self.response_ids = []
        self.clause_buf = ''
        self.emitted = ''
        if correction:
            if not self.block_active:
                self._append_ids([self.boa])
                self.block_active = True
            self._pcm_history = b''
            self._audio_pcm = b''
            step = GEMMA_TICK * 2
            for i in range(0, len(correction) - step + 1, step):
                self.append_audio(correction[i:i + step])
            self._append_ids([self.eoa])
            self.block_active = False
        else:
            if self.block_active:
                self.block_active = False
            self._append_ids([self.eoa])
        log.info('answer again (rolled=%s, correction=%.2fs)', after_barge, len(correction) / 2 / SR)
        # 訂正を踏まえて答え直すための短い cue（S1 で効いた cue を一般化したもの）。
        self._append_ids(self.tok.encode('\n（今の言葉を踏まえて、答え直します）', add_special_tokens=False),
                         capture_mtp=True)
        self._prime_mtp_first_token()
        self._audio_pcm = b''
        self._pcm_history = b''

    def generate_one(self):
        """1 token 文節処理へ渡す。MTP の検証済み token は内部バッファから取り出す。"""
        if not self.generating:
            return False
        if self.mtp_active and not self._mtp_pending:
            self._fill_mtp_buffer()
        from_mtp = bool(self._mtp_pending)
        # prev 状態の最後の token（bonus）は cache に入っていない。検証済みバッファを
        # 出し切ったあと、通常生成へ切り替わる直前に 1 回だけ追記する。
        if not from_mtp and getattr(self, '_mtp_prev', False):
            self._flush_mtp_tail()
        token = (self._mtp_pending.pop(0) if from_mtp
                 else int(self.last_logits[0, -1].argmax()))
        if not self.response_ids:
            log.info('first token %s (%r)', token, self.tok.decode([token]))
        if token in (self.eos, self.turn_end) or len(self.response_ids) >= self.max_tokens:
            if len(self.response_ids) >= self.max_tokens:
                # 打ち切りで閉じていないタグを読み上げ・履歴へ残さない。
                self.clause_buf = trim_partial_tag(self.clause_buf)
                self.emitted = trim_partial_tag(self.emitted)
            log.info('generation stop: token=%s len=%d text=%r', token, len(self.response_ids),
                     self.tok.decode(self.response_ids, skip_special_tokens=True)[:160])
            self._commit_rest()
            self.generating = False
            self.finished = True
            return False
        if not from_mtp:
            self._append_ids([token])
        self.response_ids.append(token)
        text = self.tok.decode([token], skip_special_tokens=True)
        self.emitted += text
        held = self.clause_buf.strip()
        self.clause_buf += text
        clauses, rest = split_clauses(self.clause_buf, hold=getattr(self, 'hold_clause', None))
        for clause in clauses:
            # 続きの記号を待っていた文節なら、いまの token は次の文節のもの。
            end = len(self.response_ids) - (clause == held)
            self._emit(clause, self.response_ids[self.clause_token_start:end])
        self.clause_buf = rest
        return True

    def unspoken_reply(self):
        return unspoken_reply(self)

    def _commit_rest(self):
        if self.clause_buf.strip():
            self._emit(self.clause_buf.strip(),
                       self.response_ids[self.clause_token_start:])
            self.clause_buf = ''

    def _emit(self, clause, ids=None):
        # 「〜なの!!」は語尾アクセントが不自然なため、表示・音声とも
        # 「〜よ!!」に寄せる（2026-12-25 耳判定）。
        clause = re.sub(r"なの(?=[!！])", "よ", clause)
        if not strip_tags(clause, self.gestures).strip():
            return  # 身ぶりタグだけの文節は合成しない
        log.info('clause: %s', clause[:80])
        if getattr(self, 'speculative', False):
            # まだ表に出さないドラフト。合成だけ先に済ませ、確定時に使う。
            if ids is None:
                ids = self.response_ids[self.clause_token_start:]
            item = {'text': clause, 'spoken': strip_tags(clause, self.gestures),
                    'ids': list(ids)}
            self.spec_clauses.append(item)
            self.clause_token_start += len(ids)
            if self.on_spec_clause is not None:
                self.on_spec_clause(item)
            return
        if getattr(self, 'correction_mode', False) and not is_substantive(
                strip_tags(clause, self.gestures)):
            # 訂正への答え直しでは、前置き（うーん、そうね…）を読み上げず、
            # 変更点を含む実質的な文節から鳴らす。文脈（cache/history）には残す。
            log.info('skip filler clause: %s', clause[:40])
            return
        if self.on_clause is not None:
            self.on_clause(clause)

    def transcribe(self, pcm, callback):
        """文字起こしを 1 件予約する（ASR の待ち行列が満杯なら False）。"""
        if self.transcriber is None or not pcm:
            return False
        return self.transcriber.submit(pcm, callback)

    def user_audio(self):
        """確定したターンの音声（訂正の音声ブロックを開くと消える）。"""
        return self._audio_pcm

    def finish_model_turn(self, on_user_text=None):
        text = strip_tags(self.emitted, self.gestures).strip()
        submitted = False
        if text:
            turn = {'user': self._text_user or None, 'assistant': text}
            with self.lock:
                self.turns.append(turn)
            audio = self._audio_pcm
            if not turn['user'] and self.transcriber is not None and audio:
                submitted = bool(self.transcriber.submit(
                    audio, lambda transcript: self._set_user_text(turn, transcript, on_user_text)))
        self._compact()
        # このターンの音声トークンは文字起こし（history）へ畳んだ。KV キャッシュを解放して
        # 次のターンへ持ち越さない（長時間でも cache が伸びない）。
        self.reset()
        try:
            self.torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass
        return submitted

    def _set_user_text(self, turn, transcript, on_user_text=None):
        with self.lock:
            turn['user'] = transcript
        self._compact()
        if on_user_text is not None:
            on_user_text(transcript)   # 操作画面のチャット欄へ出す（履歴の更新とは別）

    def _compact(self):
        """古いターンをテキスト要約へ畳む（音声トークンはターン終了時に捨てている）。"""
        with self.lock:
            while len(self.turns) > max(1, self.history_turns):
                old = self.turns.pop(0)
                piece = summarize_turn(old)
                self.summary = (self.summary + ' / ' + piece).strip(' /')
                if len(self.summary) > self.summary_max_chars:
                    self.summary = self.summary[-self.summary_max_chars:]

    def stats(self):
        mtp_seconds = self.mtp_draft_s + self.mtp_verify_s
        return {'gemma_mode': self.mode, 'generating': self.generating,
                'turns': len(self.turns), 'summary_chars': len(self.summary),
                'speculative': self.speculative,
                'tick_ms_last': self.tick_ms[-1] if self.tick_ms else None,
                'mtp_enabled': self.mtp_enabled, 'mtp_active': self.mtp_active,
                'mtp_k': self.mtp_k, 'mtp_rounds': self.mtp_rounds,
                'mtp_proposed': self.mtp_proposed, 'mtp_accepted': self.mtp_accepted,
                'mtp_accept_rate': (round(self.mtp_accepted / self.mtp_proposed, 4)
                                    if self.mtp_proposed else None),
                'mtp_tok_s': (round(self.mtp_generated / mtp_seconds, 2)
                              if mtp_seconds > 0 else None),
                'mtp_fallbacks': self.mtp_fallbacks,
                'mtp_fallback_reason': self.mtp_fallback_reason}


class AtdSession:
    """fishaudio/realtime1-mini-atd の 320ms ストリーミング判定。"""

    def __init__(self, model_dir, device='cuda', quant='4bit', preroll=4):
        import numpy as np
        import torch
        model_dir = str(Path(model_dir).expanduser())
        sys.path.insert(0, model_dir)
        import audio_mel
        import streaming_engine as se
        if quant == '4bit':
            from transformers import BitsAndBytesConfig
            bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                                     bnb_4bit_compute_dtype=torch.bfloat16,
                                     bnb_4bit_use_double_quant=True)
            real = se.AutoModel

            class _AM:
                @staticmethod
                def from_pretrained(*a, **k):
                    k['quantization_config'] = bnb
                    k.pop('dtype', None)
                    k['dtype'] = torch.bfloat16
                    k['local_files_only'] = True
                    return real.from_pretrained(*a, **k)

            se.AutoModel = _AM
        self.np = np
        self.layout = audio_mel
        self.engine = se.AtdStreamingEngine(model_dir, device=device, preroll_chunks=preroll)
        self.engine.warmup(3)

    def available_samples(self, chunk):
        """chunk 番号の判定に必要な、累積のサンプル数（320ms ではない）。"""
        return self.layout.chunk_available_at_samples(chunk)

    def step(self, pcm, playing):
        samples = self.np.frombuffer(pcm, dtype=self.np.int16).astype(self.np.float32) / 32768.0
        return self.engine.step(samples, playing=bool(playing))

    def reset(self):
        self.engine.reset()


class EngineServer:
    """1 本の TCP 接続で本体と話す。接続が切れてもモデルは常駐したまま待つ。"""

    def __init__(self, engine, hello, host='127.0.0.1', port=17965):
        self.engine = engine
        self.hello = hello
        self.host = host
        self.port = port
        self.out = queue.Queue()
        self.client = None
        self.mic_frames = 0
        self.mic_bytes = 0
        self.state = threading.Lock()
        self.writing = threading.Lock()
        self.sending = threading.Thread(target=self._write_loop, daemon=True)
        self.sending.start()
        self.pumping = threading.Thread(target=self._pump_loop, daemon=True)
        self.pumping.start()

    def send(self, message):
        voice = VOICE_LOG.next_id() if message.get('wav') or message.get('ack') else None
        log.info('send %s (%s bytes of wav)%s', message.get('type'), len(message.get('wav') or ''),
                 ' voice=' + voice if voice else '')
        if voice and VOICE_LOG.shadow is not None:
            VOICE_LOG.shadow.voice(voice, message.get('wav') or message['ack'].get('wav'))
        self.out.put({**message, 'voice': voice} if voice else message)

    def _write_loop(self):
        while True:
            message = self.out.get()
            if message is None:
                return
            with self.writing:
                sock = self.client
                if sock is None:
                    continue
                try:
                    sock.sendall((json.dumps(message, ensure_ascii=False) + '\n').encode('utf-8'))
                except Exception as exc:  # noqa: BLE001
                    log.warning('send failed (%s): %s', message.get('type'), exc)
                    self.client = None

    def _pump_loop(self):
        while True:
            # 最初の音声を合成へ渡すまでの間だけ細かく見る（token が届き次第、合成へ渡す）。
            # 猶予の短縮や早期 END にできる予測を待つ間も同じ。
            time.sleep(0.01 if self.engine.bursting or self.engine.awaiting_reply
                       or self.engine.awaiting_vap or self.engine.awaiting_early_end else 0.05)
            if self.client is None:
                continue
            with self.state:
                try:
                    self.engine.pump()
                except Exception:  # noqa: BLE001  1 回の失敗で常駐を止めない
                    log.exception('generation pump failed; resetting the turn')
                    self.engine.reset()

    def serve_forever(self):
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((self.host, self.port))
        server.listen(1)
        log.info('duplex engine listening on %s:%s', self.host, self.port)
        while True:
            conn, _ = server.accept()
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            with self.writing:
                self.client = conn
            log.info('server connected')
            self.send(dict(self.hello()))
            try:
                self._handle(conn)
            finally:
                with self.writing:
                    if self.client is conn:
                        self.client = None
                try:
                    conn.close()
                except OSError:
                    pass
                with self.state:
                    self.engine.reset()
                    if VOICE_LOG.shadow is not None:
                        # 終わりの通知はもう届かない。まだ鳴っていれば、再接続の直後に届き直す。
                        VOICE_LOG.shadow.playing(False, None)
                log.info('server disconnected')

    def _handle(self, conn):
        buf = b''
        while True:
            try:
                data = conn.recv(65536)
            except OSError:
                return
            if not data:
                return
            buf += data
            while b'\n' in buf:
                line, buf = buf.split(b'\n', 1)
                if line.strip():
                    try:
                        message = json.loads(line.decode('utf-8'))
                        with self.state:
                            self._dispatch(message)
                    except (ValueError, KeyError) as exc:
                        log.warning('bad message: %s', exc)
                    except Exception:  # noqa: BLE001  1 ターンの失敗で接続を落とさない
                        log.exception('message handling failed; resetting the turn')
                        with self.state:
                            self.engine.reset()

    def _dispatch(self, message):
        kind = message.get('type')
        if kind == 'mic':
            pcm = base64.b64decode(message['pcm'])
            self.mic_frames += 1
            self.mic_bytes += len(pcm)
            if self.mic_frames == 1 or self.mic_frames % 50 == 0:
                log.info('mic received frames=%d bytes=%d', self.mic_frames, self.mic_bytes)
            self.engine.feed_mic(pcm)
        elif kind == 'playing':
            self.engine.set_playing(bool(message.get('playing')), pause=bool(message.get('pause')),
                                    voice=message.get('voice'))
        elif kind == 'text':
            self.engine.submit_text(message.get('text', ''))
        elif kind == 'session':
            log.info('session received')
            self.engine.session.set_prompt(message.get('system_prompt', ''),
                                           message.get('gestures') or ())
            self.engine.reset()
            self.send({'type': 'session_ok'})
        elif kind == 'reset':
            try:
                self.engine.reset()
            finally:
                # 送信は 1 本の列なので、これより後に古い会話のものは届かない。
                self.send({'type': 'reset_ok'})
        elif kind == 'stats':
            self.send({'type': 'stats', **self.engine.stats()})
        else:
            log.warning('unknown message type: %r', kind)


def check_free_vram(min_gib):
    try:
        out = subprocess.check_output(
            ['/usr/lib/wsl/lib/nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
            stderr=subprocess.DEVNULL, text=True)
        free = int(out.splitlines()[0])
    except Exception:  # noqa: BLE001
        return None
    if free < min_gib * 1024:
        raise SystemExit('GPU の空きが %d MiB しかありません（%d GiB 必要）。他の GPU 利用者を止めてください。'
                         % (free, min_gib))
    return free


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='config.toml')
    ap.add_argument('--host', default=None)
    ap.add_argument('--port', type=int, default=None)
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args()

    import tomllib
    # 重みはダウンロード済みのローカルディレクトリだけを使う。直接実行時も Hub を参照しない。
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['HF_DATASETS_OFFLINE'] = '1'
    os.environ['HF_HUB_DISABLE_IMPLICIT_TOKEN'] = '1'
    config_path = Path(args.config)
    root = config_path.resolve().parent
    full = tomllib.loads(config_path.read_text(encoding='utf-8'))
    config = full.get('duplex', {})
    magnitude_config = full.get('magnitude', {})
    llm = str(config.get('llm', 'transformers')).strip().lower()
    if llm not in ('transformers', 'magnitude'):
        raise SystemExit('[duplex] llm は "transformers" か "magnitude" を指定してください: %r' % llm)

    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    magnitude_base_url = str(magnitude_config.get('base_url', 'http://127.0.0.1:10101'))
    if llm == 'magnitude':
        from magnitude_session import check_magnitude_ready
        try:
            check_magnitude_ready(magnitude_base_url)
        except RuntimeError as exc:
            raise SystemExit(str(exc)) from None
    # Magnitude 経路は engine 側が 6GB ほどなので、必要な空きも小さくてよい。
    default_free = 10 if llm == 'magnitude' else 20
    check_free_vram(float(config.get('min_free_vram_gib', default_free)))

    host = args.host or config.get('engine_host', '127.0.0.1')
    port = args.port or int(config.get('engine_port', 17965))

    def resolve(value):
        if not value:
            return value
        expanded = os.path.expanduser(value)
        return expanded if os.path.isabs(expanded) else str((root / expanded).resolve())

    atd_dir = resolve(config.get('atd_dir', 'models/realtime1-mini-atd'))
    gemma_dir = resolve(config.get('gemma_dir', 'models/gemma-4-E4B-it'))
    assistant_dir = resolve(config.get('mtp_assistant_dir', 'models/gemma-4-E4B-it-assistant'))
    speech_binary = resolve(config.get('speech_binary', '~/GPU/EvenHub-app/speech.cpp/build/speech'))
    tts_backend = str(config.get('tts_backend', 'speech')).strip().lower()
    if tts_backend not in ('speech', 'irodori-cpu'):
        raise SystemExit('[duplex] tts_backend は "speech" か "irodori-cpu" を指定してください。')
    tts_binary = resolve(config.get('tts_binary') or speech_binary)
    for label, path in [('ATD', atd_dir), ('Gemma', gemma_dir)]:
        if not Path(path).is_dir():
            raise SystemExit(f'{label} のローカルモデルがありません: {path}\n'
                             '自動ダウンロードは行いません。config.toml のパスを確認してください。')
    if config.get('mtp_enabled', True) and not Path(assistant_dir).is_dir():
        log.warning('MTP assistant のローカルモデルがありません: %s（通常生成へ切り替えます）', assistant_dir)
    if not Path(tts_binary).is_file():
        raise SystemExit(f'TTS worker の実行ファイルがありません: {tts_binary}')
    asr_binary = resolve(config.get('asr_binary') or speech_binary)
    if config.get('asr_model', 'parakeet-tdt_ctc-0.6b-ja:q4_k') and not Path(asr_binary).is_file():
        raise SystemExit(f'ASR の実行ファイルがありません: {asr_binary}')

    t0 = time.time()
    atd = AtdSession(atd_dir, device=args.device, quant=config.get('atd_quant', '4bit'))
    log.info('ATD loaded in %.1fs', time.time() - t0)

    speech_reference = resolve(config.get('speech_reference')) \
        if config.get('speech_reference') else None
    if speech_reference and not Path(speech_reference).is_file():
        # 参照音声は配布しないため、無い環境では参照なしで起動する。
        log.warning('参照音声がありません（参照なしで起動します）: %s', speech_reference)
        speech_reference = None
    # 確定前の相づちは、使うときだけ起動時に合成する（off なら従来の起動と同じ）。
    pre_ack_enabled = bool(config.get('pre_ack_enabled', False))
    pre_ack_phrases = (config.get('pre_ack_phrases') or DEFAULT_PRE_ACK_PHRASES) \
        if pre_ack_enabled else ()
    interjections = None
    bank_path = resolve(config.get('interjection_bank'))
    if bank_path:
        try:
            interjections = InterjectionBank.load(bank_path)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            log.warning('感嘆語の表を読めません（その場の合成で続けます）: %s', exc)
    synth = ClauseSynthesizer(
        tts_binary,
        config.get('speech_model', 'irodori-tts:q8_0'),
        device=config.get('speech_device', 'gpu'),
        steps=int(config.get('speech_steps', 24)),
        reference=speech_reference,
        seed=int(config.get('speech_seed', 42)),
        threads=int(config.get('speech_threads', 14)),
        ack_phrases=config.get('ack_phrases'), backend=tts_backend,
        pre_ack_phrases=pre_ack_phrases,
        pause_sentence_s=float(config.get('pause_sentence_s', 0.35)),
        pause_comma_s=float(config.get('pause_comma_s', 0.15)),
        interjections=interjections,
        clip_cache=ClipCache(root / '.runtime' / 'interjection-cache') if interjections else None,
        codec_decoder=config.get('speech_codec_decoder'),
        instructions=config.get('speech_instructions'),
        tag_prefix=config.get('speech_tag_prefix'),
        wrap_tag=config.get('speech_wrap_tag'))

    def on_clause(text):
        spoken = strip_tags(text, session.gestures)
        log.info('reply clause committed: %r', spoken[:80])
        # 操作画面のチャット欄へは、合成の単位と関係なく文節をそのまま 1 行ずつ出す。
        engine.on_reply_clause(spoken, text)

    def on_spec_clause(item):
        # ドラフトの文節は、合成だけ先に済ませて WAV を保持する（まだ表に出さない）。
        if engine.turn_draft:
            engine.synthesize_draft(item)
        else:
            synth.commit(item['spoken'], item['text'], speculative=True)

    transcriber = None
    asr_model = config.get('asr_model', 'parakeet-tdt_ctc-0.6b-ja:q4_k')
    asr_streaming = bool(config.get('asr_streaming', False))
    # 途中経過を出す経路は speech.cpp 0.20.0 の Haas-ja-v1.5（`speech asr - --vad`）を使う。
    # 既定の音声経路（parakeet + 一括）へ戻すときは asr_streaming = false。
    if asr_model:
        if asr_streaming:
            transcriber = StreamingTranscriber(
                asr_binary, asr_model,
                vad=str(config.get('asr_vad', 'silero-vad')),
                device=config.get('asr_device', 'cpu'),
                threads=int(config.get('asr_threads', 6)),
                chunk_ms=int(config.get('asr_chunk_ms', 160)),
                right_context_ms=int(config.get('asr_right_context_ms', 640)),
                transcript_mode=str(config.get('asr_transcript_mode', 'intended')),
                settle_s=float(config.get('asr_settle_s', StreamingTranscriber.SETTLE_S)))
        else:
            transcriber = TranscriptWorker(
                speech_binary,
                asr_model, device=config.get('asr_device', 'cpu'),
                threads=int(config.get('asr_threads', 4)))

    sidecar = None
    if llm == 'magnitude':
        from magnitude_session import MagnitudeAudio, MagnitudeSession
        sidecar = MagnitudeAudio(
            resolve(magnitude_config.get('sidecar_python') or sys.executable),
            str(Path(__file__).resolve().parent / 'magnitude_audio.py'),
            resolve(magnitude_config.get('model_dir') or gemma_dir),
            device=str(magnitude_config.get('device', args.device)))
        session = MagnitudeSession(
            resolve(magnitude_config.get('tokenizer_dir') or gemma_dir), sidecar,
            base_url=magnitude_base_url,
            max_tokens=int(config.get('max_tokens', 48)), on_clause=on_clause,
            on_spec_clause=on_spec_clause,
            history_turns=int(config.get('history_turns', 4)), transcriber=transcriber,
            summary_max_chars=int(config.get('summary_max_chars', 400)),
            round_tokens=int(magnitude_config.get('round_tokens', 12)),
            temperature=float(magnitude_config.get('temperature', 0.0)),
            seed=int(magnitude_config.get('seed', 42)),
            request_timeout=float(magnitude_config.get('request_timeout', 180.0)),
            context_tokens=int(magnitude_config.get('context_tokens', 8192)),
            live_kv=bool(magnitude_config.get('live_kv', True)))
        log.info('Magnitude session ready in %.1fs (%s, live_kv=%s)',
                 time.time() - t0, session.base_url, session.live_kv)
    else:
        session = GemmaSession(gemma_dir,
                               max_tokens=int(config.get('max_tokens', 48)), on_clause=on_clause,
                               history_turns=int(config.get('history_turns', 4)),
                               transcriber=transcriber, on_spec_clause=on_spec_clause,
                               summary_max_chars=int(config.get('summary_max_chars', 400)),
                               mtp_enabled=bool(config.get('mtp_enabled', True)),
                               mtp_assistant_dir=assistant_dir,
                               mtp_k=int(config.get('mtp_k', 2)))
        log.info('Gemma loaded in %.1fs', time.time() - t0)

    vap_shadow = open_shadow(config, resolve, root / '.runtime' / 'vap-log', VOICE_LOG.token)
    engine = DuplexEngine(atd, session, synth, lambda message: server.send(message),
                          grace_chunks=int(config.get('grace_chunks', 4)),
                          tokens_per_second=float(config.get('tokens_per_second', 6.25)),
                          draft_tokens_per_second=float(config.get('draft_tokens_per_second', 16.0)),
                          mic_gate_while_playing=bool(config.get('mic_gate_while_playing', False)),
                          ack_enabled=bool(config.get('ack_enabled', True)),
                          keep_clause_min_logprob=float(config.get('keep_clause_min_logprob', -0.9)),
                          keep_clauses=int(config.get('keep_clauses', 4)),
                          provisional_grace_chunks=int(config.get('provisional_grace_chunks', 2)),
                          partial_draft_after_s=float(config.get('partial_draft_after_s', 1.5)),
                          asr_stream=transcriber if asr_streaming else None,
                          first_clause_max_tokens=int(config.get('first_clause_max_tokens', 32)),
                          turn_draft_enabled=bool(config.get('turn_draft_enabled', True)),
                          pre_ack_enabled=pre_ack_enabled,
                          pre_ack_min_chunks=int(config.get('pre_ack_min_chunks', 4)),
                          pre_ack_every=int(config.get('pre_ack_every', 2)),
                          reply_batch_chars=int(config.get('reply_batch_chars', 30)),
                          reply_whole_chars=int(config.get('reply_whole_chars', 100)),
                          vap_shadow=vap_shadow,
                          vap_grace_threshold=(float(config.get('vap_grace_threshold', 0.3))
                                               if config.get('vap_grace_enabled', True) else None),
                          vap_grace_chunks=int(config.get('vap_grace_chunks', 1)),
                          vap_strong_p=(float(config.get('vap_strong_p', 0.1))
                                        if config.get('vap_early_end_enabled', True) else None),
                          vap_quiet_ms=int(config.get('vap_quiet_ms', 160)))
    if asr_streaming and transcriber is not None:
        transcriber.on_partial = engine.on_asr_partial

    synth.on_message = lambda message: engine.on_synth_message(message, server.send)
    synth.on_start = lambda job: engine.trace.mark('tts_start', job=job)
    synth.trace_job = lambda: engine.trace.job
    synth.may_prepare = lambda: engine.mode == 'idle' and not engine.playing
    if interjections is not None:
        session.hold_clause = lambda clause: interjections.has_word(strip_tags(clause, ()))
    synth.start()
    log.info('speech worker ready in %.1fs (ack %d phrases in %.1fs)',
             synth.startup_s, len(synth.ack_wavs), synth.ack_startup_s or 0.0)
    if pre_ack_enabled:
        log.info('pre-ack phrases: %s', ', '.join('%s %.2fs' % (text, _wav_seconds(wav))
                                                  for text, wav in synth.pre_ack_wavs))

    torch = getattr(session, 'torch', None)
    hello = lambda: {'type': 'ready', 'speech_startup_s': synth.startup_s,
                     'ack_phrases': len(synth.ack_wavs),
                     'backend': 'magnitude' if llm == 'magnitude' else 'transformers',
                     'reset_ack': True,
                     'asr_stream': asr_streaming,
                     'asr_alive': getattr(transcriber, 'alive', None),
                     'tts_backend': synth.backend,
                     'vram_gb': (round(torch.cuda.memory_allocated() / 1e9, 3)
                                 if torch is not None else None),
                     'mtp_enabled': getattr(session, 'mtp_enabled', False),
                     'mtp_active': getattr(session, 'mtp_active', False),
                     'mtp_k': getattr(session, 'mtp_k', None),
                     'mtp_fallback_reason': getattr(session, 'mtp_fallback_reason', None),
                     'sample_rate': SR}
    VOICE_LOG.directory = root / '.runtime' / 'voice-log'
    VOICE_LOG.start()
    VOICE_LOG.shadow = vap_shadow
    server = EngineServer(engine, hello, host, port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        synth.close()
        if transcriber is not None:
            transcriber.close()
        if vap_shadow is not None:
            vap_shadow.close()
        if sidecar is not None:
            sidecar.close()


if __name__ == '__main__':
    sys.exit(main())
