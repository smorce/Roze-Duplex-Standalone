"""EAGER / END の確信度と誤 END（grace 内の発話再開）の計測のテスト（挙動は変えない）。"""
import logging

import duplex_engine as OP
from tests.test_duplex_engine import FakeSession, FakeSynth, build as build_engine, chunk

ORDER = OP.ATD_TURN_ORDER


def probs(**values):
    """TURN_TOKEN_ORDER 順の 8 値。指定しない列は 0。"""
    names = {'silent': OP.BG_SILENT, 'speak': OP.BG_SPEAK, 'taken': OP.TAKEN,
             'eager': OP.EAGER, 'resumed': OP.RESUMED, 'end': OP.END}
    out = [0.0] * len(ORDER)
    for key, value in values.items():
        out[ORDER.index(names[key])] = value
    return tuple(out)


class Step:
    def __init__(self, event=None, p=None, raw=None, rule=None):
        self.decoded_token = event
        self.step_ms = 1.0
        self.probs = p if p is not None else probs(silent=1.0)
        self.raw_token = raw if raw is not None else (event or OP.BG_SILENT)
        self.state_machine_rule = rule
        self.aggregator_rule = None


class ScriptedAtd:
    def __init__(self, steps):
        self.steps = list(steps)

    def available_samples(self, chunk):
        return (chunk + 1) * OP.ATD_CHUNK

    def step(self, pcm, playing):
        return self.steps.pop(0) if self.steps else Step()

    def reset(self):
        pass


def build(steps, grace_chunks=4):
    sent = []
    session = FakeSession(tokens=1)
    engine = OP.DuplexEngine(ScriptedAtd(steps), session, FakeSynth(), sent.append,
                             grace_chunks=grace_chunks, tick_samples=320)
    return engine, session, sent


def speech():
    return Step(None, probs(speak=0.9, silent=0.1), raw=OP.BG_SPEAK)


def test_end_records_confidence_and_closes_without_resume():
    steps = [Step(OP.TAKEN, probs(taken=0.9)), speech(), speech(),
             Step(None, probs(end=0.3, silent=0.7)),
             Step(OP.END, probs(end=0.8, silent=0.2), raw=OP.END)]
    engine, session, _ = build(steps)
    engine.feed_mic(chunk(5))
    assert engine.end_audit.records == []          # まだ grace 内
    engine.feed_mic(chunk(4))                      # 4 chunk 経過で確定・記録を閉じる
    assert 'finalize_user' in session.events
    (rec,) = engine.end_audit.records
    assert rec['kind'] == 'turn' and rec['event'] == 'end' and rec['chunk'] == 4
    assert rec['p'] == 0.8
    assert abs(rec['p2'] - 1.1) < 1e-9             # この chunk と前の chunk の合算（aggregator と同じ）
    assert rec['p_end'] == 0.8 and rec['p_eager'] == 0.0
    assert rec['raw'] == 'user_turn_end'
    assert rec['quiet'] == 1                       # 直前の無音判定 chunk の連続数
    assert rec['resumed'] is None


def test_taken_within_grace_marks_false_end_with_offset():
    steps = [Step(OP.TAKEN, probs(taken=0.9)), speech(),
             Step(OP.END, probs(end=0.4, eager=0.3)), Step(), Step(OP.RESUMED, probs(resumed=0.7))]
    engine, session, _ = build(steps)
    engine.feed_mic(chunk(5))
    assert engine.policy.grace_cancelled == 1      # 挙動は従来どおり（取り消し）
    engine.feed_mic(chunk(4))
    (rec,) = [r for r in engine.end_audit.records if r['event'] == 'end']
    assert rec['resumed'] == 2 and rec['by'] == 'resumed'
    assert engine.end_audit.summary()['turn/end'] == {'n': 1, 'resumed': 1}


def test_eager_is_recorded_separately_and_rule_is_kept():
    steps = [Step(OP.TAKEN, probs(taken=0.9)), speech(),
             Step(OP.EAGER, probs(eager=0.5, silent=0.5)), Step(), Step(),
             Step(OP.END, probs(end=0.1, silent=0.9), raw=OP.BG_SILENT,
                  rule='eager_confirm_turn_end')]
    engine, _, _ = build(steps)
    engine.feed_mic(chunk(12))
    kinds = [(r['event'], r['rule']) for r in engine.end_audit.records]
    assert ('eager', None) in kinds
    assert ('end', 'eager_confirm_turn_end') in kinds
    summary = engine.end_audit.summary()
    assert summary['turn/eager'] == {'n': 1, 'resumed': 0}
    assert summary['turn/end'] == {'n': 1, 'resumed': 0}


def test_audit_logs_one_line_per_event(caplog):
    steps = [Step(OP.TAKEN, probs(taken=0.9)), Step(OP.END, probs(end=0.8))]
    engine, _, _ = build(steps)
    with caplog.at_level(logging.INFO, logger=OP.log.name):
        engine.feed_mic(chunk(8))
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith('end audit ')]
    assert len(lines) == 1
    assert 'kind=turn event=end' in lines[0] and 'p=0.800' in lines[0]
    assert 'resumed=-' in lines[0]


def test_missing_probs_are_recorded_as_unknown():
    # 偽の ATD や古い ATD では probs が無い。計測で落ちず、確信度は「不明」で残す。
    class Bare:
        decoded_token = OP.END
        step_ms = 1.0

    class BareAtd(ScriptedAtd):
        def step(self, pcm, playing):
            return Bare() if not self.steps else self.steps.pop(0)

    engine = OP.DuplexEngine(BareAtd([]), FakeSession(tokens=1), FakeSynth(), lambda m: None,
                             grace_chunks=4, tick_samples=320)
    engine.feed_mic(chunk(1))
    rec = engine.end_audit.open[0]
    assert rec['p'] is None and rec['p2'] is None and rec['raw'] is None


def test_audit_does_not_change_turn_behavior():
    # 同じイベント列で、計測ありの engine が従来と同じ chunk で確定する。
    steps = [Step(OP.TAKEN, probs(taken=0.9)), Step(OP.END, probs(end=0.8))]
    engine, session, sent = build(steps)
    for _ in range(5):                 # END は chunk 1。grace 4 なら chunk 5 で確定する
        engine.feed_mic(chunk(1))
        assert 'finalize_user' not in session.events
    engine.feed_mic(chunk(1))
    assert 'finalize_user' in session.events
    assert engine.policy.grace_cancelled == 0


def test_table_tool_counts_resume_within_window():
    from tools import end_audit_table as T
    lines = ['x INFO atd <|user_turn_taken|> chunk=2 mode=user',
             'x INFO atd <|user_turn_end_eager|> chunk=4 mode=user',
             'x INFO atd <|user_turn_resumed|> chunk=5 mode=user',
             'x INFO atd <|user_turn_end|> chunk=12 mode=user',
             'x INFO atd <|user_turn_taken|> chunk=1 mode=user',     # 次の接続（chunk が戻る）
             'x INFO atd <|user_turn_end|> chunk=9 mode=user']
    recs = T.legacy_records(lines, window=4)
    assert [(r['event'], r['speech'], r['resumed'], r['outcome']) for r in recs] == \
        [('eager', 2, 1, 'resumed'), ('end', 7, None, 'unknown'), ('end', 8, None, 'unknown')]
    audit = T.audit_records(['x INFO end audit kind=turn event=end chunk=4 p=0.800 p2=1.100 '
                             'p_end=0.800 p_eager=0.000 raw=user_turn_end rule=- rms=-50.0 '
                             'prev_rms=-60.0 quiet=1 resumed=2 by=resumed'])
    assert audit[0]['p'] == 0.8 and audit[0]['resumed'] == 2 and audit[0]['quiet'] == 1


def in_correction():
    """返答の生成中に TAKEN で割り込み、訂正の収集に入った engine（相づちなし）。"""
    engine, atd, session, synth, sent = build_engine([OP.END], tokens=50)
    engine.feed_mic(chunk(5))               # 通常ターンが確定して返答の生成中
    atd.events = [OP.TAKEN]
    engine.feed_mic(chunk(1))
    assert engine.collecting
    return engine, atd, session


def test_speech_after_correction_commit_is_not_a_resume():
    """先行ドラフト中の訂正は END から 2 chunk で確定する。その後の発話は誤 END ではない。"""
    engine, atd, session = in_correction()
    atd.events = [OP.EAGER]
    engine.feed_mic(chunk(1))
    assert engine.provisional
    atd.events = [OP.END, None, None]
    engine.feed_mic(chunk(3))               # END の 2 chunk 後に訂正が確定
    assert not engine.collecting
    atd.events = [OP.TAKEN]
    engine.feed_mic(chunk(1))               # 確定後の発話（次の割り込み）
    recs = {r['event']: r for r in engine.end_audit.records if r['kind'] == 'correction'}
    assert recs['end']['resumed'] is None and recs['end']['outcome'] == 'committed'
    assert recs['eager']['resumed'] is None and recs['eager']['outcome'] == 'committed'
    assert engine.end_audit.summary()['correction/end'] == {'n': 1, 'resumed': 0}


def test_turn_commit_closes_open_records_and_keeps_fourth_chunk():
    """通常ターンは満了 chunk のイベントを確定より先に見る。確定後の発話は再開に数えない。"""
    steps = [Step(OP.TAKEN, probs(taken=0.9)), Step(OP.END, probs(end=0.8)),
             Step(), Step(OP.EAGER, probs(eager=0.7))]
    engine, session, _ = build(steps)
    engine.feed_mic(chunk(6))               # END は chunk 1、chunk 5 で確定
    assert 'finalize_user' in session.events
    assert engine.end_audit.open == []
    outcomes = {r['event']: r['outcome'] for r in engine.end_audit.records}
    assert outcomes == {'end': 'committed', 'eager': 'committed'}


def test_reset_closes_open_records_as_unknown_and_clears_prev_metrics():
    steps = [Step(OP.TAKEN, probs(taken=0.9)), Step(None, probs(end=0.5), raw=OP.BG_SILENT),
             Step(), Step(OP.END, probs(end=0.6))]
    engine, _, _ = build(steps)
    engine.feed_mic(chunk(4))               # END は chunk 3、窓の途中
    engine.reset()
    (rec,) = engine.end_audit.records
    assert rec['outcome'] == 'unknown' and rec['resumed'] is None
    assert engine.end_audit.summary()['turn/end'] == {'n': 0, 'resumed': 0, 'unknown': 1}
    assert engine.end_audit.prev_probs is None and engine.end_audit.quiet == 0
    engine.atd.steps = [Step(OP.TAKEN, probs(taken=0.9)), Step(OP.END, probs(end=0.7))]
    engine.feed_mic(chunk(2))               # リセット後の新しいターン（chunk 0 から）
    assert all(r['resumed'] is None or r['resumed'] >= 0 for r in engine.end_audit.records)
    new_end = engine.end_audit.open[0]
    assert abs(new_end['p2'] - 0.7) < 1e-9  # 前のターンの probs を足さない
    assert new_end['quiet'] == 0


def test_model_mode_event_outside_grace_is_recorded_without_resume():
    """収集外の model モード（返答の生成中）の EAGER / END も、確率と「適用外」を残す。"""
    engine, atd, session, synth, sent = build_engine([OP.END], tokens=50)
    engine.feed_mic(chunk(5))
    assert engine.mode == 'model' and not engine.collecting
    atd.events = [OP.EAGER, OP.END]
    engine.feed_mic(chunk(2))
    outside = [r for r in engine.end_audit.records if r['outcome'] == 'outside']
    assert [(r['kind'], r['event']) for r in outside] == [('outside', 'eager'), ('outside', 'end')]
    assert engine.end_audit.summary()['outside/end'] == {'n': 0, 'resumed': 0, 'outside': 1}


def test_legacy_correction_only_inside_collection_and_unconfirmed_excluded():
    from tools import end_audit_table as T
    lines = ['x INFO atd <|user_turn_end|> chunk=10 mode=model',          # 収集外（生成中）
             'x INFO atd <|user_turn_taken|> chunk=12 mode=model',
             'x INFO barge-in: draft 15 positions, rollback limit 320',
             'x INFO atd <|user_turn_end_eager|> chunk=13 mode=model',
             'x INFO atd <|user_turn_end|> chunk=14 mode=model',
             "x INFO correction collected 1.00s; answer again (kept 0 clauses, ack chunks T)",
             'x INFO atd <|user_turn_taken|> chunk=17 mode=model',          # 確定後の割り込み
             'x INFO barge-in: draft 15 positions, rollback limit 320',
             'x INFO atd <|user_turn_end|> chunk=19 mode=model',
             'x INFO server connected',                                     # 満了前に接続の境界
             'x INFO atd <|user_turn_taken|> chunk=20 mode=user']
    recs = T.legacy_records(lines, window=4)
    got = [(r['kind'], r['event'], r['resumed'], r['outcome']) for r in recs]
    assert got == [('outside', 'end', None, 'outside'),
                   ('correction', 'eager', None, 'committed'),
                   ('correction', 'end', None, 'committed'),
                   ('correction', 'end', None, 'unknown')]
    counted = T.decided(recs)
    assert [(r['kind'], r['event']) for r in counted] == [('correction', 'eager'),
                                                         ('correction', 'end')]


def test_eager_window_extends_while_later_end_waits():
    """EAGER(1) → END(4) → TAKEN(6): 実際の確定待ち（END の grace）中の再開は、先の EAGER にも数える。"""
    steps = [Step(OP.TAKEN, probs(taken=0.9)), Step(OP.EAGER, probs(eager=0.6)), Step(), Step(),
             Step(OP.END, probs(end=0.8)), Step(), Step(OP.RESUMED, probs(resumed=0.7))]
    engine, session, _ = build(steps)
    engine.feed_mic(chunk(7))
    assert engine.policy.grace_cancelled == 1 and 'finalize_user' not in session.events
    recs = {r['event']: r for r in engine.end_audit.records}
    assert recs['end']['resumed'] == 2 and recs['end']['outcome'] == 'resumed'
    assert recs['eager']['resumed'] == 5 and recs['eager']['outcome'] == 'resumed'


def test_lone_eager_expires_after_window_when_nothing_waits():
    """通常ターンで END が来ない EAGER は、確定待ちが無いので起点から 4 chunk で満了する。"""
    steps = [Step(OP.TAKEN, probs(taken=0.9)), Step(OP.EAGER, probs(eager=0.6)),
             Step(), Step(), Step(), Step(), Step(OP.RESUMED, probs(resumed=0.7))]
    engine, _, _ = build(steps)
    engine.feed_mic(chunk(7))
    (rec,) = engine.end_audit.records
    assert rec['outcome'] == 'expired' and rec['resumed'] is None


def test_correction_eager_counts_resume_during_end_grace():
    """訂正 EAGER(+1) → END(+4) → TAKEN(+6): 先行ドラフトの grace（2）中の再開で、EAGER も再開。"""
    engine, atd, session = in_correction()
    atd.events = [OP.EAGER, None, None, OP.END, None, OP.TAKEN]
    engine.feed_mic(chunk(6))
    assert engine.collecting                # 訂正の確定待ちは取り消された
    recs = {r['event']: r for r in engine.end_audit.records if r['kind'] == 'correction'}
    assert recs['end']['resumed'] == 2
    assert recs['eager']['resumed'] == 5 and recs['eager']['outcome'] == 'resumed'


def test_correction_end_follows_provisional_grace_setting():
    """provisional_grace_chunks=6 なら END の 5 chunk 後の再開も grace 内（訂正は収集を続ける）。"""
    engine, atd, session = in_correction()
    engine.provisional_grace_chunks = 6
    atd.events = [OP.EAGER, OP.END, None, None, None, None, OP.TAKEN]
    engine.feed_mic(chunk(7))
    assert engine.collecting
    recs = {r['event']: r for r in engine.end_audit.records if r['kind'] == 'correction'}
    assert recs['end']['resumed'] == 5 and recs['end']['outcome'] == 'resumed'


def test_legacy_extends_eager_window_by_later_end():
    from tools import end_audit_table as T
    lines = ['x INFO atd <|user_turn_taken|> chunk=0 mode=user',
             'x INFO atd <|user_turn_end_eager|> chunk=1 mode=user',
             'x INFO atd <|user_turn_end|> chunk=4 mode=user',
             'x INFO atd <|user_turn_taken|> chunk=6 mode=user',
             'x INFO atd <|user_turn_end_eager|> chunk=8 mode=user',
             'x INFO atd <|user_turn_taken|> chunk=13 mode=user']     # 窓（4）の外
    recs = T.legacy_records(lines, window=4)
    assert [(r['event'], r['resumed'], r['outcome']) for r in recs] == \
        [('eager', 5, 'resumed'), ('end', 2, 'resumed'), ('eager', None, 'expired')]


def test_legacy_exception_reset_is_a_boundary():
    """例外によるリセットの行で観測を打ち切る（旧ログは無音行が無く、chunk が戻って見えない）。"""
    from tools import end_audit_table as T
    for reset in ('ERROR message handling failed; resetting the turn',
                  'ERROR generation pump failed; resetting the turn'):
        lines = ['x INFO atd <|user_turn_end|> chunk=2 mode=user', 'x ' + reset,
                 'x INFO atd <|user_turn_taken|> chunk=3 mode=user',
                 'x INFO barge-in: draft 15 positions, rollback limit 320',
                 'x INFO atd <|user_turn_end|> chunk=5 mode=model', 'x ' + reset,
                 'x INFO atd <|user_turn_taken|> chunk=6 mode=user']
        recs = T.legacy_records(lines, window=4)
        assert [(r['kind'], r['resumed'], r['outcome']) for r in recs] == \
            [('turn', None, 'unknown'), ('correction', None, 'unknown')]
        assert T.decided(recs) == []
