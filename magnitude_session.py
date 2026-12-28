"""Magnitude 経路の会話セッション（fork した magnitude-engine を HTTP で使う）。

`GemmaSession`（transformers の KV 追記）と同じ役割を、**毎回ステートレスに投げ直す**
方式で満たす。音声は Python sidecar（`magnitude_audio.py`）で soft token 行にし、
fork の `POST /v1/spike/audio` へ `<|audio|>` プレースホルダとして渡す。

現行経路との違い（重要）:
- 生成中の KV 追記はできない。tick で増えた音声は **次の生成リクエストのプロンプト**に
  入れて投げ直す。プレフィックスキャッシュが効くので、増えた音声行だけ prefill される。
- 巻き戻しは「下書き（assistant の続き）を捨てて投げ直す」で代替する。
- 訂正音声は、同じ user ターンへ 2 つ目の音声ブロックとして置く。fork の実測では
  model ターン内へ音声を追記する形（現行 engine の形）は EOS になり、訂正 cue の文も
  一部シナリオで EOS を招いたため、cue は置かない（指示は system prompt 側にある）。
- 文節の先読み再利用（keep_speculative）は行わない（捨てるだけ）。残課題。

usage: `duplex_engine.py` が `[duplex] llm = "magnitude"` のときに生成する。
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

log = logging.getLogger('duplex-engine')

SR = 16000
GEMMA_WINDOW = int(5.76 * SR)
# 1 つの音声ブロックの 1 span は「<|audio>（開始）＋ <|audio|>（行のプレースホルダ）＋ <audio|>（終了）」。
AUDIO_SPAN = '<|audio><|audio|><audio|>'

# 空だった返答を作り直すときの温度。
RETRY_TEMPERATURE = 0.7


def check_magnitude_ready(base_url, timeout=5.0):
    """起動前に fork の health を確認する。未起動時に transformers へは落とさない。"""
    url = base_url.rstrip('/') + '/health'
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            if response.status != 200:
                raise RuntimeError('Magnitude engine の /health が HTTP %d を返しました: %s'
                                   % (response.status, url))
    except (urllib.error.URLError, OSError) as exc:
        reason = getattr(exc, 'reason', exc)
        raise RuntimeError(
            'Magnitude engine に接続できません: %s（%s）。'
            '`./start-magnitude.sh` を先に起動するか、`./start.sh` でまとめて起動してください。'
            'transformers 経路へは自動で切り替えません。' % (url, reason)) from None


def _shared():
    """duplex_engine.py の文節処理をそのまま使う（単体実行時は __main__ 側）。"""
    module = sys.modules.get('__main__')
    if module is not None and hasattr(module, 'split_clauses'):
        return module
    import duplex_engine  # noqa: PLC0415  実行ファイルと同じディレクトリのモジュール
    return duplex_engine


class MagnitudeAudio:
    """音声塔の常駐 sidecar。int16 の PCM を渡すと F32 の行を返す。"""

    def __init__(self, python, script, model_dir, device='cuda', timeout=120.0):
        self.timeout = timeout
        self.proc = subprocess.Popen(
            [python, script, '--model', model_dir, '--device', device],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        ready = self._read_frame()
        if not ready.get('ready'):
            raise RuntimeError('音声 sidecar が ready を返しませんでした: %r' % (ready,))
        self.hidden = int(ready.get('hidden', 0))
        self.ready = ready
        log.info('audio sidecar ready (hidden %d, device %s, cached %s, compiled %s, warmup %.1fs)',
                 self.hidden, ready.get('device'), ready.get('cached'), ready.get('compiled'),
                 float(ready.get('warmup_s') or 0.0))

    # ---- フレーム ----

    def _read_frame(self):
        header = self._read_exact(4)
        if header is None:
            raise RuntimeError('音声 sidecar が終了しました')
        (length,) = struct.unpack('<I', header)
        return json.loads(self._read_exact(length).decode('utf-8'))

    def _read_exact(self, count):
        buf = b''
        while len(buf) < count:
            chunk = self.proc.stdout.read(count - len(buf))
            if not chunk:
                return None
            buf += chunk
        return buf

    def _write(self, payload):
        self.proc.stdin.write(payload)
        self.proc.stdin.flush()

    def rows(self, window, tail):
        """`window`（5.76s 窓）と `tail`（今回の tick）から、tick ぶんの行を返す。"""
        if self.proc.poll() is not None:
            raise RuntimeError('音声 sidecar が停止しています（exit %s）' % self.proc.returncode)
        header = json.dumps({'window': len(window) // 2, 'tail': len(tail) // 2}).encode()
        self._write(struct.pack('<I', len(header)) + header + window + tail)
        reply = self._read_frame()
        if reply.get('error'):
            raise RuntimeError('音声 sidecar: %s' % reply['error'])
        rows, hidden = int(reply['rows']), int(reply['hidden'])
        data = self._read_exact(rows * hidden * 4) if rows else b''
        return rows, hidden, (data or b''), float(reply.get('ms', 0.0))

    def close(self):
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()


class MagnitudeSession:
    """fork した magnitude-engine を、`GemmaSession` と同じ口で使う。"""

    @property
    def supports_turn_draft(self):
        """通常ターンの確定前ドラフトを使えるか（互換経路の投げ直しは従来どおりにする）。"""
        return self.live_kv

    def __init__(self, model_dir, audio, base_url='http://127.0.0.1:10101', *,
                 max_tokens=48, round_tokens=12, on_clause=None, history_turns=4,
                 transcriber=None, summary_max_chars=400, temperature=0.0, seed=42,
                 request_timeout=180.0, context_tokens=8192, prefetch_at=2, tokenizer=None,
                 live_kv=True, on_spec_clause=None):
        if tokenizer is None:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)

        self.model_dir = str(model_dir)
        self.tok = tokenizer
        self.audio = audio
        self.base_url = base_url.rstrip('/')
        self.max_tokens = int(max_tokens)
        self.round_tokens = max(1, int(round_tokens))
        self.on_clause = on_clause
        self.on_spec_clause = on_spec_clause
        self.hold_clause = None     # 続きの記号を待つ文節の判定（感嘆語だけの文節）
        self.history_turns = int(history_turns)
        self.transcriber = transcriber
        self.summary_max_chars = int(summary_max_chars)
        self.temperature = float(temperature)
        self.seed = int(seed)
        self.request_timeout = float(request_timeout)
        self.context_tokens = int(context_tokens)
        self.prefetch_at = int(prefetch_at)
        self.live_kv = bool(live_kv)
        self.system_prompt = ''
        self.gestures = []
        self.turns = []          # [{'user': 文字起こし, 'assistant': 返答}]（音声は残さない）
        self.summary = ''
        self.lock = threading.Lock()
        self._state = threading.RLock()
        # 統計
        self.rounds = 0
        self.prefill_ms = []
        self.decode_ms = []
        self.first_ms = []
        self.wall_ms = []
        self.cached_tokens = []
        self.tick_ms = []
        self.round_log = []
        self.errors = 0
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
        """現行 engine の `GemmaSession._messages` と同じ並び（履歴＋今回の入力）。"""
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

    def _build(self, current_user=None):
        """プロンプト文字列と、`<|audio|>` 1 個ぶんの行ファイル列を返す。"""
        if current_user is None and self._text_user:
            current_user = self._text_user
        text = self.tok.apply_chat_template(
            self._messages(current_user), add_generation_prompt=True, tokenize=False)
        with self._state:
            spans = list(self.spans)
            draft = self.emitted
            # 次の round は、まだ文節になっていない確定済み token も下書きに含める。
            draft += ''.join(self.tok.decode([token], skip_special_tokens=True)
                             for token in self._queue)
        head, _sep, tail = text.partition('<|audio|>')
        blocks = ''.join(AUDIO_SPAN for _ in spans)
        prompt = head + blocks + tail + draft
        audio = [{'rows': span['rows'], 'file': span['path']} for span in spans]
        return prompt, audio

    # ---- 状態 ----

    def reset(self):
        self._close_live()
        self.mode = 'idle'
        self.block_active = False
        self.generating = False
        self.finished = False
        self.response_ids = []
        self.clause_buf = ''
        self.emitted = ''
        self.speculative = False
        self.turn_draft = False
        self.spec_clauses = []
        self._draft_tail = []
        self.correction_mode = False
        self._generated = 0
        self._snapshot = 0
        self.draft_base = 0
        self._queue = []
        self._round_active = False
        self._round_stopped = False
        self._live_id = None
        self._live_next = 0
        self._live_sent = 0
        self._live_epoch = 0
        self._live_done = False
        self._retried = False
        self._resumed_live = False
        self._epoch = getattr(self, '_epoch', 0) + 1
        self._audio_pcm = b''
        self._pcm_history = b''
        self._text_user = ''
        with self._state:
            self.spans = []
        self._discard_dir()
        self._dir = None

    def _discard_dir(self):
        path = getattr(self, '_dir', None)
        if path:
            shutil.rmtree(path, ignore_errors=True)
            self._dir = None

    # ---- 音声の追記 ----

    def append_audio(self, tick):
        """480ms の PCM を 1 tick として音声行へ。行はファイルに置き、span に積む。"""
        if not tick:
            return
        self._audio_pcm += tick
        self._pcm_history = (self._pcm_history + tick)[-GEMMA_WINDOW * 2:]
        started = time.perf_counter()
        rows, hidden, data, side_ms = self.audio.rows(self._pcm_history, tick)
        if rows <= 0:
            return
        if self._dir is None:
            self._dir = tempfile.mkdtemp(prefix='magnitude-turn-')
        path = os.path.join(self._dir, 'span-%04d.f32' % len(self.spans))
        with open(path, 'wb') as handle:
            handle.write(data)
        with self._state:
            self.spans.append({'rows': rows, 'path': path})
        if self.live_kv and not (self.correction_mode and self.block_active):
            self._send_live_spans()
        tick_ms = round((time.perf_counter() - started) * 1000, 2)
        self.tick_ms.append(tick_ms)
        self.tick_ms = self.tick_ms[-100:]
        if tick_ms > 250 or len(self.tick_ms) % 10 == 0:
            log.info('audio tick %.0f ms (rows %d, window %.2fs, sidecar %.0f ms)',
                     tick_ms, rows, len(self._pcm_history) / 2 / SR, float(side_ms))

    # ---- ターンの区切り ----

    def start_user_turn(self):
        self.reset()
        self.mode = 'user'
        self.block_active = True

    def start_text_turn(self, text):
        text = str(text or '').strip()
        if not text:
            raise ValueError('text turn must not be empty')
        self.reset()
        self._text_user = text
        self._begin_reply()

    def finalize_user(self):
        self.block_active = False
        self._begin_reply()

    # ---- 通常ターンの確定前ドラフト ----

    def start_turn_draft(self):
        """ターンの確定を待たずに、ここまでの音声で返答を別 request として作り始める。

        ユーザーの発話中は live request がまだ無い。model ターンを閉じ直す必要は無く、
        外れたら request ごと捨てて、同じ音声 span から投げ直せばよい。
        """
        self.block_active = False
        self._begin_reply()
        self.turn_draft = True
        self.speculative = True
        self.spec_clauses = []

    def drop_turn_draft(self):
        """発話が続いた。下書きの request だけ捨て、音声 span は残して追記を続ける。"""
        self.abort_reply()
        self.turn_draft = False
        self.speculative = False
        self.spec_clauses = []
        self._generated = 0
        self.mode = 'user'
        self.block_active = True

    def commit_turn_draft(self, tail=()):
        """下書きをそのまま本番の返答にする。戻りは、確定前にできていた文節。

        tail は下書きの後に届いた無音の tick。いまの返答には使わず、訂正で音声を
        送り直すときに戻す（無いと、元の発話と訂正が間を置かずにつながる）。
        """
        clauses, self.spec_clauses = self.spec_clauses, []
        self._draft_tail = list(tail)
        self.turn_draft = False
        self.speculative = False
        return clauses

    def _begin_reply(self):
        # 終わった request は続きを作れない。引き継ぐのは、まだ生きているものだけ。
        keep_live = (self.live_kv and self.correction_mode and self._live_id is not None
                     and not self._live_done)
        if not keep_live:
            self._close_live()
        self.mode = 'model'
        self.generating = True
        self.finished = False
        self.response_ids = []
        self.clause_buf = ''
        self.emitted = ''
        self._generated = 0
        self._snapshot = 0
        self.speculative = False
        if not keep_live:
            self._epoch += 1
        self._queue = []
        self._round_stopped = False
        self._retried = False       # 空だったので作り直したか
        self._resumed_live = keep_live
        if not keep_live:
            self._round_active = False

    # ---- 割り込み・投機生成 ----

    def positions_since_snapshot(self):
        return self._generated - self._snapshot

    def rollback(self):
        """下書きを捨てる（投げ直し方式なので、捨てるだけで元に戻る）。"""
        if self.live_kv and self._live_id is not None and not self._live_done:
            self._live_epoch += 1
            self._command({'crop': True})
        with self._state:
            had = bool(self.emitted) or self._generated > 0
            self.emitted = ''
            self.response_ids = []
            self.clause_buf = ''
        if not self.live_kv or self._live_id is None:
            self._close_live()
        self._queue = []
        self._generated = 0
        self._round_stopped = False
        return had

    def abort_reply(self):
        self._close_live()
        self._queue = []
        self._epoch += 1
        self._round_active = False
        self._round_stopped = False
        self.generating = False
        self.finished = False
        self.response_ids = []
        self.clause_buf = ''
        self.emitted = ''

    def begin_correction(self):
        """割り込み後、訂正音声を受け取る（プロンプトの 2 つ目の音声ブロック）。"""
        if self.live_kv and self._live_id is not None and not self._live_done:
            self.rollback()
            self.generating = False
            self.finished = False
        else:
            self.abort_reply()
        self.speculative = True
        self.correction_mode = True
        self.block_active = True
        tail, self._draft_tail = self._draft_tail, []
        for tick in tail:
            self.append_audio(tick)
        self._pcm_history = b''
        self._audio_pcm = b''

    def provisional_finalize(self):
        """eager end で確定を待たずにドラフトを始める（捨てる前提の下書き）。"""
        if self.live_kv:
            # live 中は model ターンを閉じられない。投げ直しへ落ちた場合も、
            # 訂正の後半を聞く前に空の下書きを確定しないよう、最終確定まで待つ。
            return
        self.draft_base = self._generated
        self._start_correction_reply(speculative=True)

    def finalize_correction(self):
        self._start_correction_reply(speculative=False)

    def _start_correction_reply(self, speculative):
        if self.live_kv and self._live_id is not None and not self._live_done:
            self._send_live_spans(before='<turn|>\n<|turn>user\n',
                                  after='<turn|>\n<|turn>model\n')
        self._begin_reply()
        self.speculative = bool(speculative)
        self.correction_mode = True
        self.block_active = False

    def drop_draft(self, keep_spec=False):
        """eager 後に続きがあった。下書きだけ捨てて、訂正音声の追記を続ける。"""
        with self._state:
            self.emitted = ''
            self.response_ids = []
            self.clause_buf = ''
        if not self.live_kv or self._live_id is None:
            self._close_live()
        self._queue = []
        self._generated = 0
        self._round_stopped = False
        self.block_active = True
        self.generating = False
        self.finished = False
        self.speculative = True
        self.correction_mode = True
        return True

    def set_speculative(self, value):
        self.speculative = bool(value)

    def take_speculative(self):
        return []

    def keep_speculative(self, min_logprob=-0.9, limit=2):
        # 投げ直し方式では先読み文節の再利用をしない（捨てる）。残課題。
        return []

    # ---- 生成 ----

    def generate_one(self):
        """1 token を文節処理へ渡す。次の round は裏で走らせ、mic の処理を止めない。"""
        if not self.generating:
            return False
        if self._queue:
            return self._accept(self._queue.pop(0))
        if self._round_stopped:
            self._finish()
            return False
        self._maybe_start_round()
        if self._generated == 0 and not self.turn_draft:
            # 確定前の下書きは待たない（mic の処理を止めず、pump が拾う）。
            # ターン確定直後の 1 回だけは round の完了を待つ。現行 engine の
            # `_finalize_user` → `_generate(10)` が最初の文節をすぐ作るのと同じ役割。
            self._wait_first_round()
            if self._queue:
                return self._accept(self._queue.pop(0))
        return False

    def _wait_first_round(self, timeout=10.0):
        deadline = time.monotonic() + timeout
        epoch = self._epoch
        while (self._round_active and self._epoch == epoch
               and not (self.live_kv and (self._queue or self._round_stopped))
               and time.monotonic() < deadline):
            time.sleep(0.005)

    def _maybe_start_round(self):
        if self._round_active or self._round_stopped or not self.generating:
            return
        if self._generated + len(self._queue) >= self.max_tokens:
            self._round_stopped = True
            return
        self._round_active = True
        epoch = self._epoch
        threading.Thread(target=self._round, args=(epoch,), daemon=True).start()

    def _round(self, epoch):
        if self.live_kv:
            self._live_round(epoch)
            return
        started = time.perf_counter()
        try:
            prompt, audio = self._build()
            built = time.perf_counter()
            budget = min(self.round_tokens, self.max_tokens - self._generated)
            if budget <= 0:
                self._round_stopped = True
                return
            result = self._post({'prompt': prompt, 'audio': audio, 'max_tokens': budget,
                                 'temperature': self._round_temperature(), 'seed': self.seed,
                                 'cache': True})
            posted = time.perf_counter()
        except Exception as exc:  # noqa: BLE001  1 回の失敗で常駐を止めない
            log.warning('magnitude round failed: %s', exc)
            self.errors += 1
            if epoch == self._epoch:
                self._round_active = False
                self._round_stopped = True
            return
        tokens = [int(t) for t in (result.get('tokens') or [])]
        finish = result.get('finish')
        self.rounds += 1
        self.prefill_ms.append(round(float(result.get('prefill_ms') or 0.0), 2))
        self.decode_ms.append(round(float(result.get('decode_ms') or 0.0), 2))
        self.first_ms.append(round(float(result.get('first_token_ms') or 0.0), 2))
        self.wall_ms.append(round(float(result.get('wall_ms') or 0.0), 2))
        self.cached_tokens.append(int(result.get('cached_tokens') or 0))
        for name in ('prefill_ms', 'decode_ms', 'first_ms', 'wall_ms', 'cached_tokens'):
            values = getattr(self, name)
            setattr(self, name, values[-50:])
        self.round_log.append({'prompt_tokens': int(result.get('prompt_tokens') or 0),
                               'cached_tokens': int(result.get('cached_tokens') or 0),
                               'prefill_ms': round(float(result.get('prefill_ms') or 0.0), 2),
                               'decode_ms': round(float(result.get('decode_ms') or 0.0), 2),
                               'first_token_ms': round(float(result.get('first_token_ms') or 0.0), 2),
                               'wall_ms': round(float(result.get('wall_ms') or 0.0), 2),
                               'tokens': len(tokens)})
        self.round_log = self.round_log[-400:]
        with self._state:
            if epoch != self._epoch:
                return                  # 次の round が使っている状態には触らない
            self._round_active = False
            if not self.generating:
                return
            self._queue.extend(tokens)
            if finish == 'stop' or not tokens or len(tokens) < budget:
                self._round_stopped = True
        log.info('magnitude round: %d tok (prompt %s cached %s) prefill %s ms decode %s ms '
                 'build %.0f ms post %.0f ms wall %s ms', len(tokens),
                 result.get('prompt_tokens'), result.get('cached_tokens'),
                 result.get('prefill_ms'), result.get('decode_ms'), (built - started) * 1000,
                 (posted - built) * 1000, result.get('wall_ms'))

    # ---- 同一 request の KV append / crop ----

    def _command(self, payload):
        live_id = self._live_id
        if live_id is None:
            return None
        body = {'id': live_id, **payload}
        try:
            return self._post_path('/v1/spike/duplex/command', body)
        except Exception as exc:  # noqa: BLE001  追記の失敗で常駐を止めない
            log.warning('magnitude command %s failed: %s', sorted(payload), exc)
            return None

    def _close_live(self):
        """走っている round を無効にし、live request を閉じる。

        世代の更新と id の取り外しは 1 つのロックで行う。開始の応答や poll の反映も
        同じロックで世代を確かめるので、捨てた request の id や token は後から入らない。
        """
        with self._state:
            live_id, self._live_id = getattr(self, '_live_id', None), None
            self._epoch = getattr(self, '_epoch', 0) + 1
            self._round_active = False
            if live_id is not None:
                self._live_done = True
        if live_id is not None:
            self._discard_live(live_id)

    def _discard_live(self, live_id):
        for action in ('cancel', 'close'):
            try:
                self._post_path('/v1/spike/duplex/command', {'id': live_id, action: True})
            except Exception as exc:  # noqa: BLE001  終了処理で常駐を止めない
                log.debug('magnitude stale session %s: %s', action, exc)

    def _send_live_spans(self, before='', after=''):
        """未送信の音声 span だけを、現在の KV の末尾へ追加する。"""
        with self._state:
            live_id = self._live_id
            if live_id is None or self._live_done:
                return
            new = self.spans[self._live_sent:]
            if not new:
                return
            self._live_sent = len(self.spans)
            self._live_epoch += 1
            epoch = self._live_epoch
        audio = [{'rows': span['rows'], 'file': span['path']} for span in new]
        self._command({'id': live_id, 'before': before, 'audio': audio, 'after': after})
        log.info('magnitude KV append: %d spans, epoch %d', len(audio), epoch)

    def _live_round(self, epoch):
        started = time.perf_counter()
        live_id = None
        try:
            prompt, audio = self._build()
            with self._state:
                if epoch != self._epoch:
                    return
                self._live_sent = len(audio)
                self._live_next = 0
                self._live_epoch = 0        # 番号は request ごと。前の割り込みの分を持ち越さない
                self._live_done = False
            result = self._post_path('/v1/spike/duplex/start', {
                'prompt': prompt, 'audio': audio, 'max_tokens': self.max_tokens,
                'temperature': self._round_temperature(), 'seed': self.seed, 'cache': False})
            live_id = int(result['id'])
            with self._state:
                current = epoch == self._epoch
                if current:
                    self._live_id = live_id
                    self.rounds += 1
            if not current:
                # 開始の応答を待つ間に捨てられた。id を知るのはここだけなので、ここで閉じる。
                self._discard_live(live_id)
                return
            self._send_live_spans()
            while (epoch == self._epoch and not self._live_done
                   and self._live_id == live_id):
                result = self._post_path('/v1/spike/duplex/poll', {
                    'id': live_id, 'since': self._live_next, 'wait_ms': 100})
                if not self._apply_poll(epoch, live_id, result):
                    return
        except Exception as exc:  # noqa: BLE001  1 回の失敗で常駐を止めない
            # A session closed on purpose (reset / abort) must not count as an
            # engine error: the poll after `close` is expected to fail.
            if live_id is None or self._live_id == live_id:
                log.warning('magnitude live round failed: %s', exc)
                self.errors += 1
            else:
                log.debug('magnitude live round closed: %s', exc)
            with self._state:
                if epoch == self._epoch:
                    self._round_stopped = True
        finally:
            with self._state:
                if epoch == self._epoch:
                    self._round_active = False
            log.info('magnitude live round stopped after %.0f ms',
                     (time.perf_counter() - started) * 1000)

    def _apply_poll(self, epoch, live_id, result):
        """poll の応答を反映する。待つ間に捨てられた request の応答なら、何も触らず False。"""
        with self._state:
            if epoch != self._epoch or self._live_id != live_id:
                return False
            self._live_next = int(result.get('next') or self._live_next)
            for event in result.get('events') or []:
                if event.get('error'):
                    raise RuntimeError(event['error'])
                tokens = event.get('tokens') or []
                epochs = event.get('epochs') or [0] * len(tokens)
                self._queue.extend(int(token) for token, token_epoch in zip(tokens, epochs)
                                   if int(token_epoch) == self._live_epoch)
                if event.get('completed'):
                    usage = event.get('usage') or {}
                    prompt_ms = float(event.get('prompt_ns') or 0) / 1e6
                    decode_ms = float(event.get('predicted_ns') or 0) / 1e6
                    self.prefill_ms.append(round(prompt_ms, 2))
                    self.decode_ms.append(round(decode_ms, 2))
                    self.wall_ms.append(round(float(event.get('wall_ms') or 0), 2))
                    self.cached_tokens.append(int(usage.get('cached_tokens') or 0))
                    self.round_log.append({
                        'prompt_tokens': int(usage.get('prompt_tokens') or 0),
                        'cached_tokens': int(usage.get('cached_tokens') or 0),
                        'prefill_ms': round(prompt_ms, 2),
                        'decode_ms': round(decode_ms, 2),
                        'wall_ms': round(float(event.get('wall_ms') or 0), 2),
                        'tokens': int(usage.get('completion_tokens') or 0)})
                    self._live_done = True
                    self._round_stopped = True
            if not (result.get('events') or []) and result.get('done'):
                self._live_done = True
                self._round_stopped = True
            return True

    def _post(self, payload):
        return self._post_path('/v1/spike/audio', payload)

    def _post_path(self, path, payload):
        request = urllib.request.Request(
            self.base_url + path, data=json.dumps(payload).encode('utf-8'),
            headers={'Content-Type': 'application/json'}, method='POST')
        try:
            with urllib.request.urlopen(request, timeout=self.request_timeout) as response:
                return json.loads(response.read().decode('utf-8'))
        except urllib.error.HTTPError as error:
            body = error.read().decode('utf-8', 'replace')[:300]
            raise RuntimeError('magnitude HTTP %d: %s' % (error.code, body)) from None

    def _accept(self, token):
        self.response_ids.append(token)
        text = self.tok.decode([token], skip_special_tokens=True)
        with self._state:
            self.emitted += text
            self.clause_buf += text
            clauses, rest = _shared().split_clauses(self.clause_buf, hold=self.hold_clause)
            self.clause_buf = rest
        self._generated += 1
        for clause in clauses:
            self._emit(clause)
        if len(self._queue) <= self.prefetch_at:
            # 文節の切れ目で生成が止まらないよう、次の round を先に走らせる。
            self._maybe_start_round()
        if self._generated >= self.max_tokens:
            self._finish()
            return False
        return True

    def _round_temperature(self):
        """空だった返答の作り直しだけ、温度を上げる（同じ入力の貪欲生成は、また空になる）。"""
        if self._retried and not self._resumed_live:
            return max(self.temperature, RETRY_TEMPERATURE)
        return self.temperature

    def _retry_empty(self):
        """何も言わないまま終わった返答を、1 回だけ新しい request で作り直す。"""
        # 確定前の下書きは、空なら確定時に作り直す。ここでは表に出る返答だけを見る。
        if (self._retried or self.turn_draft or self.speculative
                or _shared().strip_tags(self.emitted, self.gestures).strip()):
            return False
        log.info('magnitude empty reply (%d tok); generating once more', self._generated)
        self._close_live()
        with self._state:
            self.emitted = ''
            self.clause_buf = ''
            self.response_ids = []
            self._queue = []
            self._generated = 0
            self._round_stopped = False
        self._retried = True
        return True

    def unspoken_reply(self):
        return _shared().unspoken_reply(self)

    def _finish(self):
        if not self.generating:
            return
        with self._state:
            rest = self.clause_buf.strip()
            self.clause_buf = ''
        if rest:
            self._emit(rest)
        if self._retry_empty():
            return
        log.info('magnitude reply stop: %d tok %r', self._generated, self.emitted[:160])
        self.generating = False
        self.finished = True
        self._round_stopped = True
        self._queue = []

    def upcoming(self):
        """届いているが、まだ文節処理へ渡していない続き。状態は変えない。

        戻りは ([(spoken, tagged)], 返答の終わりまで届いているか)。文節の切れ目は、
        token を 1 つずつ渡す _accept と必ず同じになるよう、同じ順に同じ規則で分ける。
        """
        helper = _shared()
        with self._state:
            limit = max(0, self.max_tokens - self._generated)
            tokens, buf = self._queue[:limit], self.clause_buf
            ended = self._round_stopped or len(self._queue) >= limit
        clauses = []
        for token in tokens:
            found, buf = helper.split_clauses(
                buf + self.tok.decode([token], skip_special_tokens=True), hold=self.hold_clause)
            clauses += found
        if ended and buf.strip():
            clauses.append(buf.strip())
        spoken = [(helper.strip_tags(clause, self.gestures), clause) for clause in clauses]
        return [item for item in spoken if item[0].strip() and not (
            self.correction_mode and not helper.is_substantive(item[0]))], ended

    def _emit(self, clause):
        helper = _shared()
        if not helper.strip_tags(clause, self.gestures).strip():
            return  # 身ぶりタグだけの文節は合成しない
        log.info('clause: %s', clause[:80])
        if self.turn_draft:
            # まだ表に出さない。合成だけ先に始め、確定時に使う。
            item = {'text': clause, 'spoken': helper.strip_tags(clause, self.gestures)}
            self.spec_clauses.append(item)
            if self.on_spec_clause is not None:
                self.on_spec_clause(item)
            return
        if self.speculative:
            # 捨てる前提の下書き。ここでは合成しない（keep_speculative が空のため）。
            return
        if self.correction_mode and not helper.is_substantive(
                helper.strip_tags(clause, self.gestures)):
            log.info('skip filler clause: %s', clause[:40])
            return
        if self.on_clause is not None:
            self.on_clause(clause)

    # ---- 履歴 ----

    def transcribe(self, pcm, callback):
        if self.transcriber is None or not pcm:
            return False
        return self.transcriber.submit(pcm, callback)

    def user_audio(self):
        return self._audio_pcm

    def finish_model_turn(self, on_user_text=None):
        helper = _shared()
        text = helper.strip_tags(self.emitted, self.gestures).strip()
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
        self.reset()
        return submitted

    def _set_user_text(self, turn, transcript, on_user_text=None):
        with self.lock:
            turn['user'] = transcript
        self._compact()
        if on_user_text is not None:
            on_user_text(transcript)

    def _compact(self):
        helper = _shared()
        with self.lock:
            while len(self.turns) > max(1, self.history_turns):
                old = self.turns.pop(0)
                piece = helper.summarize_turn(old)
                self.summary = (self.summary + ' / ' + piece).strip(' /')
                if len(self.summary) > self.summary_max_chars:
                    self.summary = self.summary[-self.summary_max_chars:]

    def stats(self):
        def mean(values):
            return round(sum(values) / len(values), 2) if values else None
        return {'backend': 'magnitude', 'gemma_mode': self.mode, 'generating': self.generating,
                'turns': len(self.turns), 'summary_chars': len(self.summary),
                'speculative': self.speculative, 'rounds': self.rounds,
                'spans': len(self.spans),
                'prefill_ms_avg': mean(self.prefill_ms), 'decode_ms_avg': mean(self.decode_ms),
                'first_token_ms_avg': mean(self.first_ms), 'wall_ms_avg': mean(self.wall_ms),
                'cached_tokens_last': self.cached_tokens[-1] if self.cached_tokens else None,
                'tick_ms_last': self.tick_ms[-1] if self.tick_ms else None,
                'round_errors': self.errors}
