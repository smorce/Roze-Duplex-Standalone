"""返答まるごとを 1 回で合成するテスト。"""
import pytest

import duplex_engine as OP
from tests import test_reply_batch as batch
from tests.test_reply_batch import A, B, C, D, FIRST, LOUD, QUIET, SHOWN, spoken_rows

ALL = FIRST + A + B + C


def build(script, *, whole=100, ended=True, live_kv=True, **options):
    engine, session, synth, sent = batch.build(script, lookahead=True, **options)
    engine.reply_whole_chars = whole
    session.live_kv = live_kv
    session.ended = ended
    session.upcoming = lambda: ([(text, text) for text in session.script], session.ended)
    return engine, session, synth, sent


def start(engine):
    engine.mode = 'model'
    engine.session.generating = True
    engine._generate(1)


def test_the_whole_reply_is_one_synthesis_and_the_display_keeps_its_pace():
    engine, session, synth, sent = build([FIRST, A, B, C])
    start(engine)
    assert synth.commits == [ALL]
    assert spoken_rows(sent) == [FIRST] and session.generating
    engine._generate(9)
    assert synth.commits == [ALL] and spoken_rows(sent) == [FIRST, A, B, C]


def test_nothing_is_synthesized_until_the_end_of_the_reply_is_known():
    engine, session, synth, _ = build([FIRST, A, B, C], ended=False)
    start(engine)
    engine.pump()
    assert synth.commits == [] and engine.awaiting_reply
    session.ended = True
    engine.pump()
    assert synth.commits == [ALL] and not engine.awaiting_reply


@pytest.mark.parametrize('whole, live_kv', [(0, True), (100, False)])
def test_the_previous_method_is_used_when_disabled_or_without_live_kv(whole, live_kv):
    engine, _, synth, _ = build([FIRST, A, B, C], whole=whole, live_kv=live_kv)
    start(engine)
    assert synth.commits == [FIRST, A + B + C] and not engine.awaiting_reply


@pytest.mark.parametrize('ended', [False, True])
def test_a_long_reply_is_split_at_a_sentence_end_within_the_limit(ended):
    engine, session, synth, _ = build([A, B, D, C, B, A, B], whole=40, ended=ended)
    start(engine)
    # 読点の D ではなく文末で切る。終わりが未着でも、上限を超えた分は待たない。
    assert synth.commits[0] == A + B
    assert all(len(text) <= 40 for text in synth.commits)
    session.ended = True
    engine._generate(20)
    assert ''.join(synth.commits) == A + B + D + C + B + A + B


@pytest.mark.parametrize('total, units', [(40, 1), (41, 2)])
def test_the_length_boundary_leaves_no_short_tail(total, units):
    script = ['あ' * 19 + '。', 'い' * 14 + '。', 'う' * (total - 36) + '。']
    engine, _, synth, _ = build(script, whole=40)
    start(engine)
    assert len(synth.commits) == units and ''.join(synth.commits) == ''.join(script)
    assert units == 1 or len(synth.commits[-1]) >= 15


JA = ('パソコンをインターネットへつなぐには最初にルーターの電源を入れて青いランプが点灯したことを確かめてから'
      '付属のケーブルを本体の裏側にある差し込み口へ奥まで差し込んで設定画面で接続の状態を確認してから使い始めてねっ!!')
EN = ('To connect your computer to the internet you should first turn on the router and wait until the '
      'blue light is on and then plug the cable into the port on the back side.')


@pytest.mark.parametrize('text, limit', [
    (JA, 100), (EN, 100), (JA * 3, 100), (JA, 40), ('あ' * 101, 100), ('あ' * 200, 100),
    ('あ' * 99 + '!!', 100), ('ア' * 100 + 'ー。', 100), ('abc', 1)])
def test_a_text_without_breaks_is_split_within_the_limit_and_nothing_is_lost(text, limit):
    pieces = OP.split_long(text, limit)
    assert ''.join(pieces) == text and len(pieces) > 1
    assert all(0 < len(piece) <= limit for piece in pieces)
    assert not any(OP.PUNCT_ONLY.match(piece) for piece in pieces)
    assert min(map(len, pieces)) >= max(map(len, pieces)) / 3      # 短い切れ端を作らない


def test_a_text_within_the_limit_is_not_split():
    assert OP.split_long('あ' * 100, 100) == ['あ' * 100]


def test_words_are_not_cut_in_the_middle():
    assert all(piece.endswith(' ') for piece in OP.split_long(EN, 100)[:-1])
    head, tail = OP.split_long('あした' * 14 + 'は' + 'コンピューター' * 2 + 'を' + 'つかう' * 14, 60)
    assert not (head[-1] in 'コンピュータ' and tail[0] in 'ンピューター')


@pytest.mark.parametrize('script', [
    ['あ' * 60 + '。'], ['あ' * 60 + '。', A], ['え、', 'あ' * 60 + '。', A], [A, B, 'あ' * 90 + '。', C]])
@pytest.mark.parametrize('ended', [False, True])
def test_a_clause_over_the_limit_is_split_but_displayed_as_one(script, ended):
    engine, session, synth, sent = build(list(script), whole=40, ended=ended)
    start(engine)
    session.ended = True
    engine._generate(20)
    assert ''.join(synth.commits) == ''.join(script)
    assert len(synth.commits) > 1 and all(len(text) <= 40 for text in synth.commits)
    assert 'え、' not in synth.commits
    assert spoken_rows(sent) == script


def test_prepared_interjections_stay_separate_and_do_not_wait_for_the_end():
    engine, session, synth, _ = build(['えっ、', A, 'ふふっ!!', B, C], ended=False,
                                      clips=('えっ、', 'ふふっ!!'))
    start(engine)
    assert synth.commits == ['えっ、', A, 'ふふっ!!']
    session.ended = True
    engine.pump()
    assert synth.commits == ['えっ、', A, 'ふふっ!!', B + C]


@pytest.mark.parametrize('ended', [False, True])
@pytest.mark.parametrize('stop', ['reset', 'barge_in'])
def test_a_stopped_reply_is_never_synthesized_later(stop, ended):
    engine, _, synth, _ = build([FIRST, A, B], ended=ended)
    start(engine)
    before = list(synth.commits)
    getattr(engine, {'reset': 'reset', 'barge_in': '_barge_in'}[stop])()
    engine.pump()
    assert synth.cancelled and synth.commits == before
    assert engine.batch_held == [] and not engine.batch_ahead and not engine.batch_drafts


LONG = [FIRST] + [A, B, C, D] * 3      # 確定前に処理する 10 個より長い


def draft(events, script=LONG, **options):
    engine, session, synth, sent = build(script, whole=999, events=events, **options)
    engine.feed_mic(LOUD * 2 + QUIET)
    engine.pump()
    return engine, session, synth, sent


@pytest.mark.parametrize('script', [[FIRST, A, B, C], LONG])   # 短い方は、確定前に処理し終える
def test_the_draft_prepares_the_whole_reply_and_sends_it_only_after_the_commit(script):
    engine, _, synth, sent = draft([OP.TAKEN, OP.END], list(script))
    assert synth.draft == [''.join(script)] and synth.commits == []
    serial, = engine.batch_drafts
    engine.on_synth_message({'type': 'clause', 'seq': serial, 'speculative': 'draft',
                             'audio_s': 3.0, 'wav': 'x'}, sent.append)
    assert spoken_rows(sent) == [] and not [m for m in sent if m['type'] == 'clause']
    engine.feed_mic(QUIET * 4)
    assert [m['seq'] for m in sent if m['type'] == 'clause'] == [serial]
    assert engine.playback_pending
    engine._generate(9)
    assert len(synth.draft) == 1 and synth.commits == []
    assert spoken_rows(sent) == script


def test_a_draft_committed_before_the_end_arrives_is_synthesized_after_the_commit():
    engine, session, synth, sent = draft([OP.TAKEN, OP.END], ended=False)
    engine.feed_mic(QUIET * 4)
    assert synth.draft == synth.commits == [] and engine.mode == 'model'
    session.ended = True
    engine.pump()
    assert synth.commits == [''.join(LONG)]


def test_a_dropped_draft_cancels_the_whole_reply():
    engine, _, synth, sent = draft([OP.TAKEN, OP.END, None, OP.RESUMED])
    serials = list(engine.batch_drafts)
    assert serials
    engine.feed_mic(LOUD * 2)
    assert synth.dropped == serials and not engine.batch_drafts and not engine.batch_ahead
    assert spoken_rows(sent) == [] and engine.mode == 'user'


# ---- Magnitude の文節処理とつなぎ、次の発話まで確かめる ----

def live(tmp_path, text=''.join(SHOWN), correction=False, max_tokens=99):
    sent, synth = [], batch.LiveSynth()
    session = batch.build_magnitude(tmp_path, max_tokens=max_tokens)
    session.tok.decode = lambda ids, **_: ''.join(map(chr, ids))
    engine = OP.DuplexEngine(batch.FakeAtd([OP.TAKEN]), session, synth, sent.append,
                             reply_batch_chars=30, reply_whole_chars=100)
    session.on_clause = lambda clause: engine.on_reply_clause(clause, clause)
    session.live_kv = session.generating = True
    session.correction_mode = correction
    session._queue, session._round_stopped = [ord(c) for c in text], True
    engine.mode = 'model'
    engine.pump()
    return engine, session, synth, sent


@pytest.mark.parametrize('display_first', [False, True])
def test_the_next_turn_after_the_reply_was_heard_is_normal(tmp_path, display_first):
    engine, session, synth, sent = live(tmp_path)
    assert synth.commits == [''.join(SHOWN)]
    if display_first:
        batch.finish_display(engine, session)
    batch.deliver(engine, synth)
    engine.set_playing(True, voice='v')
    engine.set_playing(False, voice='v')
    assert engine.mode == 'idle' and spoken_rows(sent) == SHOWN
    assert session.turns[-1]['assistant'] == ''.join(SHOWN)
    engine.feed_mic(LOUD)
    assert engine.mode == 'user' and batch.interrupts(sent) == []


@pytest.mark.parametrize('state', ['synthesizing', 'sent', 'playing', 'displayed'])
def test_speech_before_the_reply_was_heard_is_a_barge_in(tmp_path, state):
    engine, session, synth, sent = live(tmp_path)
    if state != 'synthesizing':
        batch.deliver(engine, synth)
    if state in ('playing', 'displayed'):
        engine.set_playing(True, voice='v')
    if state == 'displayed':
        batch.finish_display(engine, session)
    engine.feed_mic(LOUD)
    assert len(batch.interrupts(sent)) == 1


def test_a_corrected_reply_skips_the_filler_in_the_synthesis_too(tmp_path):
    engine, session, synth, sent = live(tmp_path, 'うん。' + SHOWN[1] + SHOWN[2], correction=True)
    batch.finish_display(engine, session)
    assert synth.commits == [SHOWN[1] + SHOWN[2]] and spoken_rows(sent) == SHOWN[1:3]


@pytest.mark.parametrize('text', [JA.replace('!!', '!'), EN])      # 1 文字 = 1 token なので「!」は 1 つ
def test_a_long_sentence_is_heard_in_parts_and_kept_whole_in_the_history(tmp_path, text):
    engine, session, synth, sent = live(tmp_path, text, max_tokens=999)
    assert len(text) > 100 and not engine.batch_held
    batch.finish_display(engine, session)
    assert ''.join(synth.commits) == text and len(synth.commits) == 2
    assert all(len(part) <= 100 for part in synth.commits)
    for _ in synth.commits:
        batch.deliver(engine, synth)
        engine.set_playing(True, voice='v')
        engine.set_playing(False, voice='v')
    assert engine.mode == 'idle' and spoken_rows(sent) == [text]
    assert session.turns[-1]['assistant'] == text
    engine.feed_mic(LOUD)
    assert engine.mode == 'user' and batch.interrupts(sent) == []


def test_a_long_sentence_prepared_before_the_commit_is_sent_in_order_after_it():
    engine, _, synth, sent = build([JA], events=[OP.TAKEN, OP.END])
    engine.feed_mic(LOUD * 2 + QUIET)
    engine.pump()
    assert ''.join(synth.draft) == JA and len(synth.draft) == 2
    serials = list(engine.batch_drafts)
    for serial in serials:
        engine.on_synth_message({'type': 'clause', 'seq': serial, 'speculative': 'draft',
                                 'audio_s': 3.0, 'wav': 'x'}, sent.append)
    assert not [m for m in sent if m['type'] == 'clause']
    engine.feed_mic(QUIET * 4)
    engine._generate(9)
    assert [m['seq'] for m in sent if m['type'] == 'clause'] == serials
    assert synth.commits == [] and spoken_rows(sent) == [JA]
