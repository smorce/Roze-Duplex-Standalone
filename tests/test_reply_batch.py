"""返答の 2 つ目以降の文節を、まとめて合成するテスト。"""
import threading
import time

import pytest

import duplex_engine as OP
from tests.test_duplex_engine import FakeAtd, FakeSession
from tests.test_magnitude_session import build as build_magnitude

FIRST = 'え、'
A = 'もう聞いたでしょっ!!'                    # 11 文字
B = 'さっき言ったじゃないっ!!'                 # 13 文字
C = '私の名前はロゼよっ!!'                     # 11 文字
D = '覚えてよね、'                             # 6 文字
QUIET = b'\x01\x00' * OP.ATD_CHUNK
LOUD = (3000).to_bytes(2, 'little', signed=True) * OP.ATD_CHUNK


class Synth:
    ack_wavs = ()

    def __init__(self, clips=()):
        self.commits, self.draft, self.dropped = [], [], []
        self.busy = False
        self.cancelled = self.serial = 0
        self.clips = clips

    def has_clip(self, spoken):
        return spoken in self.clips

    def commit(self, spoken, tagged, *, speculative=False):
        if OP.PUNCT_ONLY.match(spoken):
            return None
        self.serial += 1
        (self.draft if speculative else self.commits).append(spoken)
        return self.serial

    def cancel(self):
        self.cancelled += 1

    def cancel_jobs(self, serials):
        self.dropped += serials


class Session(FakeSession):
    """1 回の generate_one で文節を 1 つ出す。lookahead なら、残りを upcoming で見せる。"""
    supports_turn_draft = True

    def __init__(self, script, lookahead=False):
        super().__init__(tokens=len(script))
        self.script, self.lookahead = list(script), lookahead
        self.turn_draft = False
        self.engine = None

    def start_text_turn(self, text):
        self.generating = True

    def start_turn_draft(self):
        self.generating = self.turn_draft = True
        self.block_active = False

    def drop_turn_draft(self):
        self.turn_draft = self.generating = False
        self.spec_clauses, self.block_active = [], True

    def commit_turn_draft(self, tail=()):
        self.turn_draft = False
        clauses, self.spec_clauses = self.spec_clauses, []
        return clauses

    def upcoming(self):
        return ([(text, text) for text in self.script], True) if self.lookahead else ([], False)

    def generate_one(self):
        if not self.generating:
            return False
        if not self.script:
            self.generating, self.finished = False, True
            return False
        text = self.script.pop(0)
        if self.turn_draft:
            item = {'text': text, 'spoken': text}
            self.spec_clauses.append(item)
            self.engine.synthesize_draft(item)
        else:
            self.engine.on_reply_clause(text, text)
        return True


def build(script, *, lookahead=False, chars=30, clips=(), events=(), burst=1):
    sent = []
    session, synth = Session(script, lookahead), Synth(clips)
    engine = OP.DuplexEngine(FakeAtd(events), session, synth, sent.append, reply_batch_chars=chars,
                             first_clause_max_tokens=burst)
    session.engine = engine
    return engine, session, synth, sent


def start(engine, audio_left=60.0):
    """最初の文節だけを出したところ。audio_left は、送った音声の残り時間。"""
    engine.mode = 'model'
    engine.session.generating = True
    engine._note_audio(audio_left)
    engine._generate(1)


def spoken_rows(sent):
    return [m['text'] for m in sent if m['type'] == 'chat' and m['role'] == 'assistant']


def test_first_clause_is_synthesized_at_once_and_the_rest_waits_for_the_length():
    engine, _, synth, sent = build([FIRST, A, B, C, A, D])
    start(engine)
    assert synth.commits == [FIRST]
    engine._generate(4)
    assert synth.commits == [FIRST]                         # 35 + 11 文字。続きが短いので待つ
    engine._generate(1)
    assert synth.commits == [FIRST, A + B + C]              # 続きが 15 文字以上になってから切る
    assert spoken_rows(sent) == [FIRST, A, B, C, A, D]      # 表示は文節ごとのまま


@pytest.mark.parametrize('chars, first', [(24, A + B), (25, A + B + C)])
def test_the_length_boundary(chars, first):
    engine, _, synth, _ = build([FIRST, A, B, C, A, B], chars=chars, lookahead=True)
    start(engine)
    assert len(A + B) == 24
    assert synth.commits[1] == first


@pytest.mark.parametrize('audio_left, flushed', [(5.0, False), (0.2, True)])
def test_a_short_tail_is_not_split_off_while_the_voice_has_time(audio_left, flushed):
    engine, session, synth, _ = build([FIRST, A, B, C])
    session.upcoming = lambda: ([(A, A), (B, B), (C, C)], False)    # 続きがまだ届いていない
    start(engine, audio_left)
    assert synth.commits == [FIRST] + ([A + B + C] if flushed else [])


@pytest.mark.parametrize('lookahead', [False, True])
def test_the_rest_is_always_spoken_when_the_reply_ends(lookahead):
    script = [FIRST, A, B, C, D]
    engine, session, synth, sent = build(script, lookahead=lookahead)
    start(engine)
    engine._generate(10)
    assert not session.generating and ''.join(synth.commits) == ''.join(script)
    assert spoken_rows(sent) == script
    assert engine.generation_done and engine.playback_pending       # 割り込みは再生中として扱う
    assert engine.batch_held == [] and not engine.batch_ahead


def test_lookahead_synthesizes_the_known_rest_without_changing_the_pace():
    engine, session, synth, sent = build([FIRST, A, B, C, D], lookahead=True)
    start(engine)
    # 最後に短い切れ端（6 文字）だけを残さない。
    assert synth.commits == [FIRST, A + B + C + D]
    assert spoken_rows(sent) == [FIRST] and len(session.script) == 4 and session.generating


def test_lookahead_splits_a_long_rest():
    engine, _, synth, _ = build([FIRST, A, B, C, A, B, C], lookahead=True)
    start(engine)
    assert synth.commits == [FIRST, A + B + C, A + B + C]


def test_held_text_is_released_before_the_voice_runs_out():
    engine, _, synth, _ = build([FIRST, A, B, C])
    start(engine, audio_left=5.0)
    engine._generate(1)
    assert synth.commits == [FIRST]
    engine.audio_until = time.monotonic() + 0.3
    synth.busy = True
    engine._batch_reply()
    assert synth.commits == [FIRST]                         # 前の文節を合成中なら待つ
    synth.busy = False
    engine.pump()
    assert synth.commits == [FIRST, A]


def test_prepared_interjections_are_not_merged():
    engine, _, synth, _ = build([FIRST, A, 'ふふっ!!', B, C], lookahead=True, clips=('ふふっ!!',))
    start(engine)
    assert synth.commits == [FIRST, A, 'ふふっ!!', B + C]


def test_punctuation_only_clauses_do_not_shift_the_lookahead():
    engine, _, synth, _ = build(['！', FIRST, A, '！', B, C], lookahead=True)
    start(engine)
    assert synth.commits == []                              # 記号だけは最初の文節に数えない
    engine._generate(10)
    assert synth.commits == [FIRST, A + B + C]


def test_zero_keeps_clause_by_clause_synthesis():
    engine, _, synth, _ = build([FIRST, A, B], chars=0, lookahead=True)
    start(engine)
    engine._generate(5)
    assert synth.commits == [FIRST, A, B]


@pytest.mark.parametrize('stop', ['reset', 'barge_in', 'text'])
@pytest.mark.parametrize('lookahead', [False, True])
def test_held_text_is_dropped_when_the_reply_is_stopped(stop, lookahead):
    engine, session, synth, _ = build([FIRST, A, B, C], lookahead=lookahead)
    start(engine)
    engine._generate(1)
    before = list(synth.commits)
    if stop == 'reset':
        engine.reset()
    elif stop == 'barge_in':
        engine._barge_in()
    else:
        session.script = ['次の話。']
        engine.submit_text('別の話')
    assert synth.cancelled and engine.batch_held == [] and not engine.batch_ahead
    engine.pump()
    assert synth.commits == before + (['次の話。'] if stop == 'text' else [])


def test_draft_prepares_only_the_first_clause_and_batches_the_rest_after_the_commit():
    engine, _, synth, sent = build([FIRST, A, B, C], events=[OP.TAKEN, OP.END], burst=3)
    engine.feed_mic(LOUD * 2 + QUIET)
    engine.pump()
    assert synth.draft == [FIRST] and synth.commits == []
    assert spoken_rows(sent) == []
    engine.feed_mic(QUIET * 4)
    engine._generate(5)
    assert ''.join(synth.draft + synth.commits) == FIRST + A + B + C
    assert spoken_rows(sent) == [FIRST, A, B, C]


def test_dropped_draft_does_not_leak_into_the_next_reply():
    engine, _, synth, sent = build([FIRST, A], events=[OP.TAKEN, OP.END, None, OP.RESUMED], burst=3)
    engine.feed_mic(LOUD * 2 + QUIET)
    engine.pump()
    assert engine.batch_held or engine.session.finished
    engine.feed_mic(LOUD * 2)
    assert engine.batch_held == [] and not engine.reply_started and synth.commits == []
    assert spoken_rows(sent) == []


def test_text_without_end_marks_keeps_a_boundary():
    assert OP.join_clauses(['うれしい', 'でも、', '別に']) == 'うれしい。でも、別に'


@pytest.mark.parametrize('correction', [False, True])
@pytest.mark.parametrize('max_tokens', [48, 9])
def test_upcoming_matches_what_is_emitted_later(tmp_path, correction, max_tokens):
    text = 'え、うん。はぁ!!?そうよ…っ。\n別に、いいわよっ!!ね'
    emitted = []
    session = build_magnitude(tmp_path, max_tokens=max_tokens, on_clause=emitted.append)
    session.tok.decode = lambda ids, **_: ''.join(map(chr, ids))
    session.hold_clause = lambda clause: clause.startswith('はぁ')
    session.generating, session.correction_mode = True, correction
    session._queue, session._round_stopped = [ord(c) for c in text], True
    while session.generating:
        done = len(emitted)
        ahead, ended = session.upcoming()
        assert ended
        snapshot = [tagged for _, tagged in ahead]
        while session.generating and len(emitted) == done:
            session.generate_one()
        # 1 token で文節が増えるたびに、残りの見込みと実際が一致する。
        assert snapshot[:len(emitted) - done] == emitted[done:]
        if not session.generating:
            assert snapshot == emitted[done:]
    assert emitted


# ---- 先読みした音声と、再生待ち・割り込みの判定 ----

SHOWN = [text.replace('!!', '。') for text in (FIRST, A, B, C)]    # 1 文字ずつ届いても切れ目が同じ文


class LiveSynth(Synth):
    """合成の完了を deliver で起こす。waiting は本物と同じく、送り出すまで True。"""

    def __init__(self):
        super().__init__()
        self.jobs = []

    def commit(self, spoken, tagged, *, speculative=False):
        serial = super().commit(spoken, tagged, speculative=speculative)
        if serial is not None:
            self.jobs.append(serial)
        return serial

    def cancel(self):
        super().cancel()
        self.jobs = []

    def waiting(self, serials):
        return any(serial in self.jobs for serial in serials)


def live(tmp_path, chars=30, text=''.join(SHOWN)):
    """Magnitude の文節処理とつないだ engine。返答はすべて届いていて、最初の文節まで出ている。"""
    sent, synth = [], LiveSynth()
    session = build_magnitude(tmp_path, max_tokens=99)
    session.tok.decode = lambda ids, **_: ''.join(map(chr, ids))
    engine = OP.DuplexEngine(FakeAtd([OP.TAKEN]), session, synth, sent.append,
                             reply_batch_chars=chars)
    session.on_clause = lambda clause: engine.on_reply_clause(clause, clause)
    session.generating = True
    session._queue, session._round_stopped = [ord(c) for c in text], True
    engine.mode = 'model'
    while not synth.commits:
        engine._generate(1)
    engine._batch_reply()
    return engine, session, synth, sent


def deliver(engine, synth):
    """合成が 1 つ終わり、ブラウザへ送った。"""
    engine.on_synth_message({'type': 'clause', 'seq': synth.jobs[0], 'audio_s': 1.0}, lambda _: None)
    synth.jobs.pop(0)


def finish_display(engine, session):
    while session.generating:
        engine._generate(1)


def interrupts(sent):
    return [m for m in sent if m['type'] == 'interrupt']


@pytest.mark.parametrize('chars, clips', [(30, 2), (0, 4)])
@pytest.mark.parametrize('display_first', [False, True])
def test_the_next_turn_after_all_audio_ended_is_not_a_barge_in(tmp_path, chars, clips, display_first):
    engine, session, synth, sent = live(tmp_path, chars)
    if display_first or not chars:
        finish_display(engine, session)
    while synth.jobs:
        deliver(engine, synth)
        engine.set_playing(True, voice='v')
        engine.set_playing(False, voice='v')
    finish_display(engine, session)
    assert len(synth.commits) == clips and spoken_rows(sent) == SHOWN
    assert engine.mode == 'idle' and not engine.playback_pending
    engine.feed_mic(LOUD)
    assert engine.mode == 'user' and interrupts(sent) == [] and engine.policy.barge_ins == 0


def test_the_next_turn_before_the_display_catches_up_is_not_a_barge_in(tmp_path):
    """声は最後まで鳴ったが、表示のペースがまだ追いついていない間の発話。"""
    engine, session, synth, sent = live(tmp_path)
    for _ in range(2):
        deliver(engine, synth)
        engine.set_playing(True, voice='v')
        engine.set_playing(False, voice='v')
    engine.feed_mic(LOUD)
    assert interrupts(sent) == [] and engine.policy.barge_ins == 0 and engine.mode == 'user'
    assert spoken_rows(sent) == SHOWN


def test_trailing_punctuation_does_not_wait_for_playback(tmp_path):
    engine, session, synth, sent = live(tmp_path, chars=0, text=FIRST)
    deliver(engine, synth)
    engine.set_playing(True)
    engine.set_playing(False)
    engine.on_reply_clause('！', '！')
    finish_display(engine, session)
    engine.feed_mic(LOUD)
    assert interrupts(sent) == []


@pytest.mark.parametrize('state', ['synthesizing', 'sent', 'sent_early', 'playing'])
def test_speech_over_remaining_audio_is_still_a_barge_in(tmp_path, state):
    engine, session, synth, sent = live(tmp_path)
    deliver(engine, synth)
    if state == 'sent_early':
        deliver(engine, synth)              # 1 つ目が鳴る前に、2 つ目も届いている
    engine.set_playing(True, voice='1')     # ここで再生待ちは一度解ける
    engine.set_playing(False, voice='1')
    assert session.generating               # 残りの音声があるうちは、表示を急がない
    if state == 'sent_early':
        engine.set_playing(True, pause=True)
    elif state != 'synthesizing':
        deliver(engine, synth)
    if state == 'playing':
        engine.set_playing(True, voice='2')
    finish_display(engine, session)
    assert engine.mode == 'model' and engine.generation_done
    engine.feed_mic(LOUD)
    assert len(interrupts(sent)) == 1 and synth.cancelled == 1


def test_speech_while_the_voice_is_reading_ahead_is_still_a_correction(tmp_path):
    engine, session, synth, sent = live(tmp_path)
    deliver(engine, synth)
    engine.set_playing(True, voice='1')
    engine.feed_mic(LOUD)
    assert len(interrupts(sent)) == 1 and engine.collecting


def test_waiting_ignores_sent_cancelled_and_failed_jobs():
    synth = object.__new__(OP.ClauseSynthesizer)
    synth.lock, synth.epoch, synth.jobs = threading.Lock(), 1, {'c3_1'}
    assert synth.waiting([2, 3])
    assert not synth.waiting([2]) and not synth.waiting([])
    synth.epoch = 2
    assert not synth.waiting([3])


# ---- 返答の終わり: 表示・再生の終了・生成の終端が、どの順に届いても閉じる ----

def play(engine, voice='v'):
    """サーバーと同じ順の通知。準備中 → 声 → 声の終わり。"""
    engine.set_playing(True, pause=True)
    engine.set_playing(True, voice=voice)
    engine.set_playing(False, voice=voice)


def play_all(engine, synth):
    while synth.jobs:
        deliver(engine, synth)
        play(engine)


def show_all(engine, session):
    """最後の文節まで表示し、生成の終了処理だけが残った状態。"""
    while session._queue:
        session.generate_one()
    assert session.generating and engine.mode == 'model'


def assert_next_turn_is_normal(engine, session, sent, before=0):
    engine.feed_mic(LOUD)
    assert len(interrupts(sent)) == before
    assert engine.mode == 'user' and not engine.collecting
    assert [turn['assistant'] for turn in session.turns] == [''.join(SHOWN)]


@pytest.mark.parametrize('chars', [30, 0])
@pytest.mark.parametrize('order', ['shown_then_ended', 'ended_then_shown', 'terminal_last'])
def test_the_reply_closes_in_any_order_of_display_audio_and_terminal(tmp_path, chars, order):
    engine, session, synth, sent = live(tmp_path, chars)
    if order == 'terminal_last':
        session._round_stopped, session._round_active = False, True     # 終端がまだ届いていない
    if order != 'ended_then_shown' or not chars:
        show_all(engine, session)
    play_all(engine, synth)
    if order == 'terminal_last':
        assert engine.mode == 'model'
        session._round_stopped, session._round_active = True, False     # pump より先に次の発話
    assert spoken_rows(sent) == SHOWN and not engine.playback_pending
    assert_next_turn_is_normal(engine, session, sent)


def test_text_after_all_audio_ended_keeps_the_history(tmp_path):
    engine, session, synth, sent = live(tmp_path)
    show_all(engine, session)
    session._round_stopped, session._round_active = False, True
    play_all(engine, synth)
    session._round_stopped, session._round_active = True, False
    session.start_text_turn = lambda text: None
    engine.submit_text('次の話')
    assert interrupts(sent) == []
    assert [turn['assistant'] for turn in session.turns] == [''.join(SHOWN)]


@pytest.mark.parametrize('ack', ['before_prepare', 'preparing', 'failed', 'playing', 'finished'])
def test_the_turn_after_a_corrected_reply_is_normal_whatever_happened_to_the_ack(tmp_path, ack):
    engine, session, synth, sent = live(tmp_path)
    synth.ack_wavs = [('ん？', b'RIFF' + b'\0' * 60)]
    deliver(engine, synth)
    engine.set_playing(True, voice='1')
    engine.feed_mic(LOUD)
    assert engine.collecting and engine.ack_playing and len(interrupts(sent)) == 1
    engine.set_playing(False)                       # 割り込みによる clear
    if ack != 'before_prepare':
        engine.set_playing(True, pause=True)
    if ack in ('playing', 'finished'):
        engine.set_playing(True, voice='ack')
    if ack in ('failed', 'finished'):
        engine.set_playing(False)
    engine._collect_correction(OP.END, QUIET)
    engine.set_playing(False)
    before = len(interrupts(sent))
    assert before == (1 if ack in ('failed', 'finished') else 2)

    def answer_again():                             # 訂正が確定し、答え直しがすべて届いている
        session.generating, session.block_active, session.speculative = True, False, False
        session._queue, session._round_stopped = [ord(c) for c in ''.join(SHOWN)], True

    session.finalize_correction = answer_again
    engine._finish_correction()
    engine._batch_reply()
    assert engine.mode == 'model' and session.generating
    play_all(engine, synth)
    engine.atd.events = [OP.TAKEN]
    assert_next_turn_is_normal(engine, session, sent, before)


@pytest.mark.parametrize('lost', ['synthesis', 'playback'])
@pytest.mark.parametrize('shown', [False, True])
def test_audio_that_never_sounds_does_not_keep_the_reply_open(tmp_path, lost, shown):
    engine, session, synth, sent = live(tmp_path)
    deliver(engine, synth)
    play(engine)
    if shown:
        finish_display(engine, session)
    if lost == 'synthesis':
        synth.jobs.pop(0)                           # 合成に失敗した。何も届かない
    else:
        deliver(engine, synth)
        engine.set_playing(True, pause=True)
        engine.set_playing(False)                   # 鳴り始める前に再生が失敗した
    assert_next_turn_is_normal(engine, session, sent)


def test_a_failed_clause_does_not_hide_the_one_after_it(tmp_path):
    engine, session, synth, sent = live(tmp_path)
    deliver(engine, synth)
    deliver(engine, synth)
    engine.set_playing(True, pause=True)
    engine.set_playing(False)                       # 1 つ目だけ失敗。2 つ目はこれから鳴る
    assert session.generating
    engine.set_playing(True, pause=True)
    engine.feed_mic(LOUD)
    assert len(interrupts(sent)) == 1
