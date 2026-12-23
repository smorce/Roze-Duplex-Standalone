"""Full-duplex 経路のクライアント（スタンドアロンサーバー側）。

WSL2 の `duplex_engine.py`（127.0.0.1:17965）と TCP の 1 行 1 JSON で話し、
- マイクの PCM を engine へ流す
- engine が合成した文節（WAV）をスタンドアロンの再生キューへ渡す
- 割り込み（barge_in）でブラウザの再生停止を伝える
- ブラウザが再生中かどうかを engine（ATD）へ伝える

配信プラットフォームのサーバー・TV・発話キューには接続しない。
"""
import asyncio
import base64
import json
import logging
import time

log = logging.getLogger('aituber.duplex')

RETRY_SECONDS = 5
SESSION_TIMEOUT_SECONDS = 10
OUT_QUEUE_FRAMES = 40      # 送信待ちが溜まったら古いマイク音声を捨てる（遅延を増やさない）
MAX_LINE_BYTES = 8 * 1024 * 1024   # 文節 1 行の上限（WAV を base64 で載せる）
MIC_BLOCK_LOG_SECONDS = 5


class DuplexRuntime:
    def __init__(self, config, on_clause, on_interrupt, session_provider=None, on_chat=None):
        """on_clause(clause dict) と on_interrupt(message dict) は同期関数。

        interrupt には、割り込み直後に返す相づち（`ack`: text + wav_bytes）が入ることがある。
        on_chat(message dict) は、操作画面のチャット欄へ出すユーザー／ロボットの発話。
        """
        self.config = config
        self.on_clause = on_clause
        self.on_interrupt = on_interrupt
        self.on_chat = on_chat
        self.session_provider = session_provider
        self.host = config.get('engine_host', '127.0.0.1')
        self.port = int(config.get('engine_port', 17965))
        self.connected = False
        self.error = None
        self.session_sent = False
        self.session_attempts = 0
        self.session_timeouts = 0
        self.mic_bytes = 0
        self.mic_frames = 0
        self.mic_dropped = 0
        self.mic_before_session = 0
        self._last_mic_block_log = 0.0
        self.clauses = 0
        self.interrupts = 0
        self.chat_messages = 0
        self.ready = None
        self._reader = None
        self._writer = None
        self._out = None
        self._playing = False
        self._pause = False
        self._resets = 0        # engine の受領待ちの reset の数
        self._task = None
        self._stopping = False

    # ---- ライフサイクル ----

    def start(self):
        if self._task is None:
            self._task = asyncio.create_task(self._run())

    async def stop(self):
        self._stopping = True
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
            self._task = None
        self._close_writer()

    def _close_writer(self):
        writer, self._writer = self._writer, None
        if writer is not None:
            try:
                writer.close()
            except (OSError, RuntimeError):
                pass
        self.connected = False

    async def _run(self):
        while not self._stopping:
            try:
                # 文節の WAV は base64 で 100〜400KB の 1 行になる。既定の 64KB 制限だと readline が落ちる。
                reader, writer = await asyncio.open_connection(self.host, self.port, limit=MAX_LINE_BYTES)
            except (OSError, asyncio.TimeoutError) as exc:
                self.error = f'{type(exc).__name__}: {exc}'
                await asyncio.sleep(RETRY_SECONDS)
                continue
            self._reader, self._writer = reader, writer
            self._out = asyncio.Queue()
            self.connected = True
            self.error = None
            self.session_sent = False
            self._resets = 0
            log.info('duplex engine connected (%s:%s)', self.host, self.port)
            writer_task = asyncio.create_task(self._write_loop(writer))
            session_task = asyncio.create_task(self._session_watchdog(writer))
            try:
                await self._read_loop(reader)
            except (ConnectionError, asyncio.IncompleteReadError, OSError) as exc:
                self.error = f'{type(exc).__name__}: {exc}'
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001  コールバック失敗を接続断として回復する
                self.error = f'{type(exc).__name__}: {exc}'
                log.exception('duplex receive loop failed; reconnecting')
            finally:
                writer_task.cancel()
                session_task.cancel()
                self._close_writer()
                log.info('duplex engine disconnected')
            if not self._stopping:
                await asyncio.sleep(RETRY_SECONDS)

    async def _read_loop(self, reader):
        while True:
            line = await reader.readline()
            if not line:
                return
            try:
                message = json.loads(line.decode('utf-8'))
            except ValueError:
                continue
            self._handle(message)

    async def _write_loop(self, writer):
        while True:
            message = await self._out.get()
            try:
                writer.write((json.dumps(message, ensure_ascii=False) + '\n').encode('utf-8'))
                await writer.drain()
            except asyncio.CancelledError:
                raise
            except (ConnectionError, OSError, RuntimeError) as exc:
                self.error = f'{type(exc).__name__}: {exc}'
                log.warning('duplex send failed; closing the connection: %s', exc)
                writer.close()
                return
            except Exception as exc:  # noqa: BLE001  JSON 化の失敗も writer だけ残さない
                self.error = f'{type(exc).__name__}: {exc}'
                log.exception('duplex message encoding failed; closing the connection')
                writer.close()
                return

    async def _session_watchdog(self, writer):
        """ready/session_ok が来ない接続を、マイクだけが生きる状態のまま放置しない。"""
        if self.session_provider is None:
            return
        await asyncio.sleep(SESSION_TIMEOUT_SECONDS)
        if self._writer is not writer or not self.connected or self.session_sent:
            return
        self.session_timeouts += 1
        self.error = f'session acknowledgement timeout ({SESSION_TIMEOUT_SECONDS}s)'
        log.warning('duplex session was not acknowledged; reconnecting '
                    '(mic_frames=%d, mic_before_session=%d)',
                    self.mic_frames, self.mic_before_session)
        self._close_writer()

    def _handle(self, message):
        kind = message.get('type')
        if kind == 'reset_ok':
            self._resets = max(0, self._resets - 1)
        elif self._resets and kind in ('clause', 'interrupt', 'chat'):
            # engine がリセットする前に送った、クリア済みの会話のもの。
            log.info('duplex %s from before the reset dropped', kind)
        elif kind == 'ready':
            self.ready = {k: v for k, v in message.items() if k != 'type'}
            self.error = None
            self._send_session()
        elif kind == 'session_ok':
            if not self.session_sent:
                log.info('duplex session acknowledged')
            self.session_sent = True
        elif kind == 'clause':
            try:
                message['wav_bytes'] = base64.b64decode(message['wav'])
            except (KeyError, ValueError):
                log.warning('duplex clause without wav')
                return
            self.clauses += 1
            self.on_clause(message)
        elif kind == 'interrupt':
            self.interrupts += 1
            ack = message.get('ack')
            if ack:
                try:
                    ack['wav_bytes'] = base64.b64decode(ack['wav'])
                except (KeyError, ValueError):
                    ack = None
            if ack:
                message['ack'] = {**ack, 'voice': message.get('voice')}
            self.on_interrupt(message)
        elif kind == 'turn':
            log.debug('duplex turn %s', message)
        elif kind == 'chat':
            self.chat_messages += 1
            if self.on_chat is not None:
                self.on_chat(message)
        elif kind == 'stats':
            self.ready = {**(self.ready or {}), **{k: v for k, v in message.items() if k != 'type'}}

    # ---- 送信 ----

    def _send_session(self):
        if self.session_provider is not None:
            payload = self.session_provider()
            if not payload:
                raise RuntimeError('duplex session provider returned no payload')
            self.session_attempts += 1
            self._put({'type': 'session', **payload})
            log.info('duplex session queued (attempt %d)', self.session_attempts)
        # 新しい engine は再生状態を false から始める。再生中に再接続した場合だけ送り直す。
        if self._playing:
            self._out.put_nowait({'type': 'playing', 'playing': True,
                                  **({'pause': True} if self._pause else {})})

    def _put(self, message):
        if not self.connected or self._out is None:
            return False
        if self._out.qsize() >= OUT_QUEUE_FRAMES:
            # 再生待ちのマイク音声は古いものから捨てる（送り遅れで会話がずれるのを防ぐ）。
            while self._out.qsize() >= OUT_QUEUE_FRAMES:
                try:
                    dropped = self._out.get_nowait()
                except asyncio.QueueEmpty:
                    break
                if dropped.get('type') == 'mic':
                    self.mic_dropped += 1
                else:
                    self._put_back(dropped)
            return self._put(message)
        self._out.put_nowait(message)
        return True

    def _put_back(self, dropped):
        try:
            self._out.put_nowait(dropped)
        except asyncio.QueueFull:
            pass

    def send_mic(self, pcm):
        """マイクの PCM（16kHz mono Int16LE）。接続前は捨てる。"""
        if not pcm:
            return False
        self.mic_bytes += len(pcm)
        self.mic_frames += 1
        if self.connected and self.session_provider is not None and not self.session_sent:
            # session 前の音声を engine に流すと、接続だけが生きたまま ATD が始まらない
            # 状態を隠してしまう。音声は捨て、件数とログで明示する。
            self.mic_before_session += 1
            now = time.monotonic()
            if now - self._last_mic_block_log >= MIC_BLOCK_LOG_SECONDS:
                self._last_mic_block_log = now
                log.warning('duplex mic blocked until session_ok '
                            '(frames=%d, mic_before_session=%d)',
                            self.mic_frames, self.mic_before_session)
            return False
        return self._put({'type': 'mic', 'pcm': base64.b64encode(pcm).decode('ascii')})

    def send_text(self, text):
        """ブラウザからのテキストを、session 確定後に engine の会話ターンへ送る。"""
        text = str(text or '').strip()
        if not text or len(text) > 4000:
            return False
        if not self.connected or (self.session_provider is not None and not self.session_sent):
            return False
        return self._put({'type': 'text', 'text': text})

    def set_playing(self, playing, pause=False, voice=None):
        """pause は、文節が残っているが声は出ていない間（足した無音、次の文節の準備中）。

        voice は鳴っている音声（False のときは、終わりの通知が届いた音声）の、engine が付けた id。
        engine の記録用にそのまま返す。
        """
        playing, pause = bool(playing), bool(playing and pause)
        if (playing, pause) == (self._playing, self._pause):
            return
        self._playing, self._pause = playing, pause
        self._put({'type': 'playing', 'playing': playing, **({'pause': True} if pause else {}),
                   **({'voice': voice} if voice else {})})

    def reset(self):
        """会話をクリアする。engine が reset_ok を返すまでに届く音声などは捨てる。"""
        # 応答しない古い engine を待つと、音声を捨て続けてしまう。
        if self._put({'type': 'reset'}) and (self.ready or {}).get('reset_ack'):
            self._resets += 1

    def status(self):
        return {
            'connected': self.connected,
            'error': self.error,
            'engine': f'{self.host}:{self.port}',
            'ready': self.ready,
            'session_sent': self.session_sent,
            'session_pending': (self.connected and self.session_provider is not None
                                and not self.session_sent),
            'session_attempts': self.session_attempts,
            'session_timeouts': self.session_timeouts,
            'playing': self._playing,
            'mic_frames': self.mic_frames,
            'mic_bytes': self.mic_bytes,
            'mic_dropped': self.mic_dropped,
            'mic_before_session': self.mic_before_session,
            'clauses': self.clauses,
            'interrupts': self.interrupts,
            'chat_messages': self.chat_messages,
        }
