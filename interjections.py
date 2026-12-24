"""感嘆語だけの文節（ふふっ / えっ など）を判定し、事前生成の候補を管理する。

短い感嘆語はその場の合成だと発音が安定しないため、interjections.toml で採用した候補を
engine の空き時間に合成しておき、該当する文節ではその WAV を使う（ClipCache に残し、次から読むだけ）。
候補の書き出しと試聴は tools/interjection_candidates.py。
"""
from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import tomllib
import unicodedata
import wave
from pathlib import Path

CANDIDATES_PER_MODE = 3         # n1〜n3（通常方式）と t1〜t3（タグ方式）
EDGE = '。、!?…‥・~〜.,♪「」 \t\r\n'
KINDS = ('question', 'exclaim', 'plain')     # 疑問 / 感嘆 / 平叙（ため息・つぶやきなど）

log = logging.getLogger('duplex-engine')


def normalize(spoken):
    """(前後の記号を除いた語, 語尾の種類)。全角・半角の違いは無視する。

    種類は末尾の記号全体で決める。？ があれば疑問、なくて ！ があれば感嘆、どちらも無ければ平叙。
    """
    text = unicodedata.normalize('NFKC', spoken or '')
    word = text.strip(EDGE)
    marks = text[len(text.rstrip(EDGE)):]
    return word, 'question' if '?' in marks else 'exclaim' if '!' in marks else 'plain'


class Entry:
    def __init__(self, data):
        self.name = data['name']
        self.words = {normalize(word)[0] for word in data['words']}
        self.kinds = list(data['kinds'])
        if not self.kinds or not set(self.kinds) <= set(KINDS):
            raise ValueError('%s: kinds は %s から選ぶ: %r' % (self.name, ' / '.join(KINDS), self.kinds))
        self.text = data['text']
        # 疑問形の音声を疑問でない文節に使う（またはその逆の）表は、読み込まない。
        if ('question' in self.kinds) != (normalize(self.text)[1] == 'question') or (
                'question' in self.kinds and len(self.kinds) > 1):
            raise ValueError('%s: 疑問形は、text と kinds をそろえて別の項目にする' % self.name)
        self.tag = data['tag']
        self.use = list(data.get('use', ()))
        for candidate in self.use:
            self.spec(candidate)        # 書き間違いは起動時に分かるようにする

    @staticmethod
    def candidates():
        return [mode + str(n) for mode in 'nt' for n in range(1, CANDIDATES_PER_MODE + 1)]

    def spec(self, candidate, base_seed=42):
        """候補の id → (seed, タグ)。タグが None なら普段の返答と同じ話し方。"""
        mode, number = candidate[:1], candidate[1:]
        if mode not in ('n', 't') or not number.isdecimal() or int(number) < 1:
            raise ValueError('%s: 候補は n1 / t1 の形で指定: %r' % (self.name, candidate))
        return base_seed + int(number) - 1, self.tag if mode == 't' else None

    def matches(self, word, kind):
        return word in self.words and kind in self.kinds


class InterjectionBank:
    def __init__(self, entries):
        self.entries = entries
        self.wavs = {}          # name -> [(候補 id, wav)]
        self.turns = {}

    @classmethod
    def load(cls, path):
        data = tomllib.loads(Path(path).read_text(encoding='utf-8'))
        return cls([Entry(item) for item in data.get('entry', ())])

    def find(self, spoken):
        word, kind = normalize(spoken)
        return next((e for e in self.entries if e.matches(word, kind)), None)

    def has_word(self, spoken):
        """表にある語だけの文節か（語尾の記号は問わない）。"""
        word = normalize(spoken)[0]
        return any(word in e.words for e in self.entries)

    def add(self, entry, candidate, wav):
        self.wavs.setdefault(entry.name, []).append((candidate, wav))

    def ready(self, spoken):
        """take で返せる音声があるか。"""
        entry = self.find(spoken)
        return bool(entry and self.wavs.get(entry.name))

    def take(self, spoken):
        """該当する感嘆語の (名前, 候補 id, wav)。順番に使い、無ければ None。"""
        entry = self.find(spoken)
        wavs = self.wavs.get(entry.name) if entry else None
        if not wavs:
            return None
        turn = self.turns.get(entry.name, 0)
        self.turns[entry.name] = turn + 1
        return (entry.name, *wavs[turn % len(wavs)])


class ClipCache:
    """事前生成した WAV を、音を決める設定のハッシュを名前にして残す。壊れていれば作り直す。"""

    def __init__(self, directory):
        self.directory = Path(directory)
        self.files = {}

    def _file_id(self, path):
        """合成に使うファイルの中身。差し替えたら別の音とみなす。"""
        if path and path not in self.files:
            try:
                self.files[path] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
            except OSError:
                self.files[path] = None
        return self.files.get(path)

    def key(self, files=(), **settings):
        settings['files'] = [self._file_id(path) for path in files]
        text = json.dumps(settings, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(text.encode('utf-8')).hexdigest()[:32]

    def load(self, key, sample_rate):
        try:
            wav = (self.directory / (key + '.wav')).read_bytes()
            with wave.open(io.BytesIO(wav), 'rb') as source:
                size = source.getnframes() * source.getsampwidth() * source.getnchannels()
                if (source.getframerate() == sample_rate and size
                        and len(source.readframes(source.getnframes())) == size):
                    return wav
        except (OSError, EOFError, wave.Error):
            pass
        return None

    def save(self, key, wav):
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            partial = self.directory / (key + '.part')
            partial.write_bytes(wav)
            os.replace(partial, self.directory / (key + '.wav'))
        except OSError as exc:
            log.warning('感嘆語のキャッシュを保存できません（次の起動で作り直します）: %s', exc)
