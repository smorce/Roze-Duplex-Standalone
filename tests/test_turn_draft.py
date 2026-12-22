"""通常ターンの確定前ドラフト、最初の文節までの連続生成、遅延ログのテスト。"""
import json
import threading
import time

import duplex_engine as OP
from tests.test_duplex_engine import FakeAtd, FakeSession, FakeSynth, chunk
from tests.test_magnitude_session import build as build_magnitude

LOUD = (3000).to_bytes(2, 'little', signed=True) * OP.ATD_CHUNK
QUIET = b'\x01\x00' * OP.ATD_CHUNK


class DraftSession(FakeSession):
    supports_turn_draft = True
    on_spec_clause = None
    on_clause = None

    def __init__(self, tokens=50, clause_at=3):
        super().__init__(tokens=tokens)
        self.turn_draft = False
        self.clause_at = clause_at
        self.produced = 0

    def finalize_user(self):
        super().finalize_user()
        self.produced = 0

    def start_turn_draft(self):
        self.events.append('start_turn_draft')
        self.drafted_audio = len(self._audio_pcm)
        self.block_active = False
        self.generating = True
        self.turn_draft = True
        self.produced = 0
        self.spec_clauses = []

    def drop_turn_draft(self):
        self.events.append('drop_turn_draft')
        self.turn_draft = self.generating = self.finished = False
        self.spec_clauses = []
        self.block_active = True

    def commit_turn_draft(self, tail=()):
        self.events.append('commit_turn_draft')
        self.tail = list(tail)
        clauses, self.spec_clauses = self.spec_clauses, []
        self.turn_draft = False
        return clauses

    def generate_one(self):
        if not self.generating:
            return False
        self.produced += 1
        if self.produced == self.clause_at:
            item = {'text': '別に。', 'spoken': '別に。'}
            if self.turn_draft:
                self.spec_clauses.append(item)
                self.on_spec_clause(item)
            elif self.on_clause is not None:
                self.on_clause(item)
        self.tokens -= 1
        if self.tokens <= 0:
            self.generating = False
            self.finished = True
            return False
        return True


class DraftSynth(FakeSynth):
    def __init__(self):
        super().__init__()
        self.serial = 0
        self.dropped = []

    def commit(self, spoken, tagged, *, speculative=False):
        self.serial += 1
        self.commits.append((spoken, speculative))
        return self.serial

    def cancel_jobs(self, serials):
        self.dropped += serials


def build(events, *, tokens=50, clause_at=3, tick_samples=OP.GEMMA_TICK, **kwargs):
    sent = []
    atd, session, synth = FakeAtd(events), DraftSession(tokens, clause_at), DraftSynth()
    engine = OP.DuplexEngine(atd, session, synth, sent.append, tick_samples=tick_samples,
                             first_clause_max_tokens=32, **kwargs)
    session.on_spec_clause = engine.synthesize_draft
    session.on_clause = lambda item: engine.note_reply_playback()
    return engine, session, synth, sent


def clauses(sent):
    return [message for message in sent if message['type'] == 'clause']


def audio(serial=1):
    return {'type': 'clause', 'seq': serial, 'spoken': '別に。', 'text': '別に。', 'wav': 'AA=='}


def test_draft_is_prepared_before_the_commit_and_sent_only_after_it():
    engine, session, synth, sent = build([OP.TAKEN, None, OP.EAGER, None, OP.END])
    engine.feed_mic(LOUD * 3 + QUIET * 2)
    assert 'start_turn_draft' in session.events
    # EAGER の chunk までの音声が、すべて音声行になってから始める。
    assert session.drafted_audio >= OP.ATD_CHUNK * 2 * 3
    engine.pump()
    assert synth.commits == [('別に。', 'draft')]
    assert engine.take_draft_audio(audio()) is True
    assert clauses(sent) == [] and engine.mode == 'user'   # 確定までは表に出さない
    engine.feed_mic(QUIET * 3)
    assert engine.mode == 'user'                           # 猶予は短くならない
    engine.feed_mic(QUIET)
    assert 'commit_turn_draft' in session.events and 'finalize_user' not in session.events
    assert len(clauses(sent)) == 1 and engine.playback_pending
    assert [m['text'] for m in sent if m['type'] == 'chat' and m['role'] == 'assistant'] \
        == ['別に。']
    assert synth.commits == [('別に。', 'draft')]              # 合成し直さない


def test_audio_still_being_synthesized_at_the_commit_is_sent_when_ready():
    engine, session, _, sent = build([OP.TAKEN, OP.END])
    engine.feed_mic(LOUD * 2 + QUIET)
    engine.pump()
    engine.feed_mic(QUIET * 3)
    assert 'commit_turn_draft' in session.events and clauses(sent) == []
    engine.take_draft_audio(audio())
    assert len(clauses(sent)) == 1


def test_resumed_speech_drops_only_the_draft_and_keeps_every_sample():
    engine, session, synth, sent = build([OP.TAKEN, OP.EAGER, None, None, OP.RESUMED])
    engine.feed_mic(LOUD * 4)
    engine.pump()
    assert engine.turn_draft
    engine.feed_mic(LOUD * 2)
    assert 'drop_turn_draft' in session.events and not engine.turn_draft
    assert synth.dropped == [1]
    assert engine.take_draft_audio(audio()) is False and clauses(sent) == []
    assert engine.mode == 'user' and session.block_active
    assert session._audio_pcm + engine.tick_buf == LOUD * 6


def test_speech_without_a_resumed_event_is_answered_from_the_full_audio():
    engine, session, _, sent = build([OP.TAKEN, OP.END])
    engine.feed_mic(LOUD * 3)
    engine.pump()
    assert engine.turn_draft
    engine.feed_mic(LOUD * 3)
    assert 'drop_turn_draft' in session.events and 'finalize_user' in session.events
    assert session._audio_pcm.startswith(LOUD * 6)          # 下書き後の声も入れて答える


def test_backchannel_label_does_not_lose_audio_held_during_the_draft():
    engine, session, _, _ = build([OP.TAKEN, OP.EAGER, None, OP.BACKCHANNEL, OP.RESUMED])
    for _ in range(5):
        engine.feed_mic(LOUD)
    assert 'drop_turn_draft' in session.events
    assert session._audio_pcm + engine.tick_buf == LOUD * 5


def test_failed_draft_is_regenerated_at_the_commit():
    engine, session, _, _ = build([OP.TAKEN, OP.END], tokens=1, clause_at=99)
    engine.feed_mic(LOUD * 2 + QUIET)
    assert session.finished and engine.turn_draft
    session.tokens = 50
    engine.feed_mic(QUIET * 3)
    assert 'drop_turn_draft' in session.events and 'finalize_user' in session.events


def test_draft_stops_after_the_first_clause_until_the_commit():
    engine, session, _, _ = build([OP.TAKEN, OP.END])
    engine.feed_mic(LOUD * 2 + QUIET)
    for _ in range(5):
        engine.next_token_at = time.monotonic() - 1
        engine.pump()
    assert session.produced == 10
    engine.feed_mic(QUIET * 3)
    assert engine.mode == 'model' and session.generating
    engine.next_token_at = time.monotonic() - 0.1
    assert engine.pump() >= 1


def test_speech_between_clauses_of_a_finished_reply_stops_the_rest():
    for playing, busy, expected in ((True, False, 1), (False, True, 1), (False, False, 0)):
        engine, _, synth, sent = build([OP.TAKEN])
        engine.mode, engine.generation_done, engine.playing = 'model', True, True
        engine.set_playing(False)                          # 1 文節目が終わって idle になった
        assert engine.mode == 'idle'
        engine.playing, synth.busy = playing, busy         # まだ文節が残っている / いない
        engine.feed_mic(LOUD)
        assert sum(m['type'] == 'interrupt' for m in sent) == expected
        assert synth.cancelled == expected and engine.mode == 'user'


def test_finished_draft_closes_the_turn_and_waits_for_playback():
    engine, session, _, sent = build([OP.TAKEN, OP.END], tokens=5)
    engine.feed_mic(LOUD * 2 + QUIET)
    engine.pump()
    assert session.finished and 'finish_model_turn' not in session.events
    engine.take_draft_audio(audio())
    engine.feed_mic(QUIET * 3)
    assert 'finish_model_turn' in session.events and len(clauses(sent)) == 1
    assert engine.mode == 'model' and engine.generation_done
    engine.set_playing(True)
    engine.set_playing(False)
    assert engine.mode == 'idle'


def test_barge_in_after_a_drafted_reply_discards_late_audio():
    engine, session, synth, sent = build([OP.TAKEN, OP.END])
    engine.feed_mic(LOUD * 2 + QUIET)
    engine.pump()
    engine.feed_mic(QUIET * 3)
    engine.atd.events = [OP.TAKEN]
    engine.feed_mic(LOUD)
    assert engine.collecting and synth.cancelled == 1
    assert engine.take_draft_audio(audio()) is False and clauses(sent) == []


def test_reset_and_text_input_discard_the_draft():
    for action in (lambda e: e.reset(), lambda e: e.submit_text('こんにちは')):
        engine, _, synth, sent = build([OP.TAKEN, OP.EAGER])
        engine.feed_mic(LOUD * 3)
        engine.pump()
        action(engine)
        assert not engine.turn_draft and synth.dropped == [1]
        assert engine.take_draft_audio(audio()) is False and clauses(sent) == []


def test_disabled_or_unsupported_sessions_keep_the_old_path():
    engine, session, _, _ = build([OP.TAKEN, OP.EAGER, OP.END], turn_draft_enabled=False)
    engine.feed_mic(LOUD * 3 + QUIET * 4)
    assert 'start_turn_draft' not in session.events and 'finalize_user' in session.events
    assert getattr(OP.GemmaSession, 'supports_turn_draft', False) is False


def test_burst_runs_past_ten_tokens_only_until_the_first_clause():
    for clause_at, expected in ((3, 10), (18, 18), (99, 32)):
        engine, session, _, _ = build([], clause_at=clause_at)
        engine.submit_text('こんにちは')
        assert session.produced == expected
        engine.next_token_at = time.monotonic() + 1
        assert engine.pump() == 0                          # 以後は実時間ペース


def test_pump_continues_the_burst_when_tokens_arrive_late():
    engine, session, _, _ = build([], clause_at=20)
    ready = [4]
    original = session.generate_one

    def generate_one():
        if ready[0] <= 0:
            return False
        ready[0] -= 1
        return original()

    session.generate_one = generate_one
    engine.submit_text('こんにちは')
    assert session.produced == 4 and engine.bursting
    ready[0] = 40
    engine.pump()
    assert session.produced == 20 and not engine.bursting


def test_correction_without_kept_clauses_bursts_to_the_first_clause():
    engine, session, _, _ = build([OP.END], clause_at=5, tokens=200, turn_draft_enabled=False)
    engine.set_playing(True)
    engine.feed_mic(chunk(5))
    engine.atd.events = [OP.TAKEN]
    engine.feed_mic(chunk(1))
    session.clause_at, session.produced = 27, 0
    engine.atd.events = [OP.END]
    engine.feed_mic(chunk(5))
    assert 'finalize_correction' in session.events and session.produced == 27


def test_latency_trace_reports_the_order_of_events(caplog):
    engine, _, _, _ = build([OP.TAKEN, OP.EAGER, OP.END])
    caplog.set_level('INFO', logger='duplex-engine')
    engine.feed_mic(LOUD * 2 + QUIET * 2)
    engine.pump()
    engine.trace.mark('tts_start')
    engine.take_draft_audio(audio())
    engine.feed_mic(QUIET * 3)
    last = engine.stats()['latency_last']
    assert last['kind'] == 'voice' and last['drafted'] is True and last['end'] == 0
    assert set(OP.LatencyTrace.ORDER) - {'ack_sent'} <= set(last)   # ack_sent は確定前の相づちを出したときだけ
    assert last['clause'] <= last['tts_start'] <= last['tts_done'] <= last['audio_sent']
    assert any(r.message.startswith('latency voice') for r in caplog.records)


def test_has_speech_ignores_background_but_hears_a_voice():
    assert not OP.has_speech(b'', LOUD)
    assert not OP.has_speech((300).to_bytes(2, 'little') * 16000, LOUD)
    assert OP.has_speech(QUIET + LOUD, LOUD)


def test_cancel_jobs_drops_only_the_named_clause():
    synth = OP.ClauseSynthesizer('x', 'y', backend='irodori-cpu')
    done, made = threading.Event(), []

    def fake(req_id, text, epoch):
        made.append(text)
        done.set()
        return b'\x00' * 44, {'audio_s': 0, 'ttfa_ms': 1}

    synth._synthesize = fake
    first = synth.commit('捨てる。', '捨てる。', speculative=True)
    synth.commit('残す。', '残す。')
    synth.cancel_jobs([first])
    synth.thread.start()
    assert done.wait(2)
    synth.stop = True
    synth.thread.join(2)
    assert made == ['残す。'] and synth.jobs == set()


def live(tmp_path):
    session = build_magnitude(tmp_path, max_tokens=8, live_kv=True)
    session.start_user_turn()
    session.append_audio(b'\x00\x01' * 7680)
    return session


def test_magnitude_draft_holds_clauses_and_restarts_with_all_audio(tmp_path):
    session = live(tmp_path)
    starts, commands, spoken, held = [], [], [], []
    session.on_clause, session.on_spec_clause = spoken.append, held.append

    def fake_post(path, payload):
        if path.endswith('/start'):
            starts.append(payload)
            return {'id': len(starts)}
        if path.endswith('/poll'):
            return {'next': 1, 'done': True, 'events': [
                {'tokens': [1, 2, 3, 4], 'epochs': [0] * 4}, {'completed': True}]}
        commands.append(payload)
        return {}

    def drain():
        for _ in range(200):
            session.generate_one()
            if session.finished:
                return
            time.sleep(0.005)
        raise AssertionError('generation did not finish')

    session._post_path = fake_post
    session.start_turn_draft()
    drain()
    assert spoken == [] and [item['spoken'] for item in held] == ['あいう。']
    session.drop_turn_draft()
    assert session.mode == 'user' and session.block_active and session.emitted == ''
    assert {'id': 1, 'close': True} in commands
    session.append_audio(b'\x00\x01' * 7680)
    session.start_turn_draft()
    drain()
    assert [len(start['audio']) for start in starts] == [1, 2]
    assert [item['text'] for item in session.commit_turn_draft()] == ['あいう。']
    assert session.emitted == 'あいう。' and session.speculative is False
    session.finish_model_turn()
    assert session.turns[-1]['assistant'] == 'あいう。'


def test_magnitude_closes_a_request_dropped_while_it_was_starting(tmp_path):
    session = live(tmp_path)
    entered, release, closed = threading.Event(), threading.Event(), threading.Event()
    commands = []

    def fake_post(path, payload):
        if path.endswith('/start'):
            entered.set()
            release.wait(2)
            return {'id': 5}
        commands.append(json.loads(json.dumps(payload)))
        if payload.get('close'):
            closed.set()
        return {}

    session._post_path = fake_post
    session.start_turn_draft()
    session.generate_one()
    assert entered.wait(2)
    session.drop_turn_draft()
    release.set()
    assert closed.wait(2)
    assert commands == [{'id': 5, 'cancel': True}, {'id': 5, 'close': True}]
    assert session._live_id is None


def test_magnitude_offers_turn_drafts_only_with_live_kv(tmp_path):
    assert build_magnitude(tmp_path, live_kv=True).supports_turn_draft
    assert not build_magnitude(tmp_path, live_kv=False).supports_turn_draft


# ---- レビュー指摘の回帰（破棄と応答の競合、短い語尾、計測の取り違え） ----

def test_magnitude_ignores_a_poll_reply_that_arrives_after_the_draft_was_dropped(tmp_path):
    session = live(tmp_path)
    polled, release, stale = threading.Event(), threading.Event(), threading.Event()
    starts = []

    def fake_post(path, payload):
        if path.endswith('/start'):
            starts.append(payload)
            return {'id': len(starts)}
        if path.endswith('/poll'):
            if payload['id'] == 1:
                polled.set()
                release.wait(2)
                return {'next': 7, 'done': True, 'events': [
                    {'tokens': [1, 2, 3], 'epochs': [0] * 3}, {'completed': True}]}
            stale.wait(2)
            return {'next': 0, 'events': []}
        return {}

    session._post_path = fake_post
    session.start_turn_draft()
    session.generate_one()
    old = [t for t in threading.enumerate() if getattr(t, '_target', None) == session._round]
    assert polled.wait(2)
    session.drop_turn_draft()
    session.start_turn_draft()
    session.generate_one()
    for _ in range(200):
        if session._live_id == 2:
            break
        time.sleep(0.005)
    assert session._live_id == 2
    release.set()                       # 旧 request の応答が、新しい request の最中に届く
    for thread in old:
        thread.join(2)
    assert session._queue == [] and session._live_next == 0
    assert not session._round_stopped and not session._live_done and session._round_active
    session.reset()
    stale.set()


def test_magnitude_closes_a_request_dropped_while_its_id_is_being_registered(tmp_path):
    session = live(tmp_path)
    registering, commands = threading.Event(), []

    class Racing(type(session)):
        @property
        def _live_id(self):
            return self.__dict__.get('live')

        @_live_id.setter
        def _live_id(self, value):
            if value == 5:
                registering.set()
                time.sleep(0.1)         # 世代の確認と代入の間に、破棄を割り込ませる
            self.__dict__['live'] = value

    session.__dict__.pop('_live_id', None)
    session.__class__ = Racing

    def fake_post(path, payload):
        if path.endswith('/start'):
            return {'id': 5}
        if path.endswith('/command'):
            commands.append(payload)
        return {'events': []}

    session._post_path = fake_post
    session.start_turn_draft()
    session.generate_one()
    assert registering.wait(2)
    session.drop_turn_draft()
    time.sleep(0.2)
    assert session._live_id is None
    assert commands == [{'id': 5, 'cancel': True}, {'id': 5, 'close': True}]


def tone(level, ms):
    return level.to_bytes(2, 'little', signed=True) * (OP.SR * ms // 1000)


def test_short_or_quiet_speech_after_the_draft_is_not_lost():
    for tail in (tone(3000, 80), tone(150, 60), tone(3000, 20)):
        engine, session, _, _ = build([OP.TAKEN, OP.END])
        engine.feed_mic(LOUD * 2 + QUIET)
        engine.pump()
        assert engine.turn_draft
        after = QUIET[:6400] + tail
        after += QUIET * 3
        engine.feed_mic(after[:len(QUIET) * 3])
        assert 'drop_turn_draft' in session.events and 'finalize_user' in session.events
        assert tail in session._audio_pcm


def test_steady_background_noise_does_not_reject_the_draft():
    assert not OP.has_speech(tone(120, 1000), tone(120, 500) + tone(3000, 1000))
    assert OP.has_speech(tone(300, 1000), tone(5, 500) + tone(3000, 1000))


def synth_with_worker():
    synth, sent, out = OP.ClauseSynthesizer('x', 'y', backend='irodori-cpu'), [], []

    class Stdout:
        def readline(self):
            return (json.dumps({'type': 'end', 'id': sent[-1]['id']}) + '\n').encode()

    synth.worker = type('Worker', (), {'stdout': Stdout()})()
    synth._send = sent.append
    synth.on_message = out.append
    return synth, sent, out


def run_synth(synth):
    synth.thread.start()
    synth.q.join()
    synth.stop = True
    synth.thread.join(2)


def test_cancel_between_dequeue_and_synthesis_start_sends_nothing():
    synth, sent, out = synth_with_worker()
    serial = synth.commit('捨てる。', '捨てる。', speculative='draft')
    synth.on_start = lambda job: synth.cancel_jobs([serial])
    run_synth(synth)
    assert sent == [] and out == [] and synth.jobs == set()


def test_cancel_during_synthesis_does_not_deliver_the_result():
    synth, sent, out = synth_with_worker()
    serial = synth.commit('捨てる。', '捨てる。', speculative='draft')
    original = synth._send

    def send(obj):
        original(obj)
        if obj['type'] == 'synthesize':
            synth.jobs.discard(obj['id'])   # 合成が終わるのと同時に取り消された
    synth._send = send
    run_synth(synth)
    assert [obj['type'] for obj in sent] == ['synthesize'] and out == []
    synth.cancel_jobs([serial])             # 終わった番号を取り消しても何も残らない
    synth.commit('次。', '次。')
    synth.cancel()
    assert synth.jobs == set()


def test_dropped_draft_audio_never_becomes_a_correction_draft():
    engine, _, _, sent = build([])
    engine.on_synth_message({**audio(), 'speculative': 'draft', 'trace_job': 1}, sent.append)
    assert engine.spec_wavs == {} and clauses(sent) == []


def test_latency_trace_ignores_synthesis_of_an_older_reply():
    engine, _, _, sent = build([])
    trace = engine.trace
    trace.start('voice')
    old = trace.job
    trace.forget_draft()                    # 下書きを捨てた
    trace.mark('tts_start', job=old)
    assert trace.marks == {}
    stale = trace.job
    trace.start('text')
    trace.mark('commit')
    engine.on_synth_message({**audio(), 'speculative': False, 'trace_job': stale}, sent.append)
    assert trace.last is None and set(trace.marks) == {'commit'}
    engine.on_synth_message({**audio(2), 'speculative': False, 'trace_job': trace.job}, sent.append)
    assert trace.last['kind'] == 'text' and 'audio_sent' in trace.last
    assert len(clauses(sent)) == 2 and 'trace_job' not in sent[-1]


def test_audio_after_the_draft_is_handed_over_at_the_commit():
    engine, session, _, _ = build([OP.TAKEN, None, OP.EAGER, None, OP.END])
    for part in [LOUD] * 3 + [QUIET] * 6:
        engine.feed_mic(part)
    assert 'commit_turn_draft' in session.events
    tick = OP.GEMMA_TICK * 2
    assert session.tail and all(len(part) == tick for part in session.tail)
    heard = len(session.user_audio()) + sum(map(len, session.tail))
    # 従来経路と同じく、欠けてよいのは tick に満たない端数だけ。
    assert 0 <= OP.ATD_CHUNK * 2 * 9 - heard < tick


def test_correction_restores_the_silence_after_a_drafted_turn(tmp_path):
    def spans(drafted):
        session = live(tmp_path)
        session._post_path = lambda path, payload: {}
        silence = b'\x00\x00' * 7680
        if drafted:
            session.start_turn_draft()
            session.commit_turn_draft([silence, silence])
            assert len(session.spans) == 1          # 返答中は追記しない
        else:
            session.append_audio(silence)
            session.append_audio(silence)
            session.finalize_user()
        session.begin_correction()
        assert session.user_audio() == b''           # 訂正の文字起こしには混ぜない
        session.append_audio(b'\x00\x01' * 7680)
        return len(session.spans)

    assert spans(True) == spans(False) == 4
