"""確信度可変 grace のシャドー記録のテスト（記録だけで、確定・送信は変えない）。"""
import logging

import pytest

import duplex_engine as OP
from tests.test_duplex_engine import chunk
from tests.test_end_audit import Step, build, in_correction, probs


def user_turn(*after_end, p=0.9, grace_chunks=4):
    """TAKEN(0) → END(1、確信度 p) → after_end の順に流す。"""
    steps = [Step(OP.TAKEN, probs(taken=0.9)), Step(OP.END, probs(end=p)), *after_end]
    engine, session, sent = build(steps, grace_chunks=grace_chunks)
    engine.feed_mic(chunk(10))
    return engine, session, sent


def ends(engine):
    return [r for r in engine.end_audit.records if r['event'] == 'end']


@pytest.mark.parametrize('p2,grace', [
    (None, 4), (0.0, 4), (0.59, 4), (0.6, 3), (0.79, 3), (0.7998, 2), (0.8, 2), (0.99, 2), (1.0, 1), (1.7, 1)])
def test_shadow_grace_by_confidence(p2, grace):
    assert OP.shadow_grace(p2) == grace


def test_early_commit_records_saved_chunks():
    engine, session, _ = user_turn()
    (rec,) = ends(engine)
    assert 'finalize_user' in session.events
    assert (rec['shadow'], rec['waited'], rec['sh_result'], rec['sh_saved']) == (2, 4, 'early', 2)


@pytest.mark.parametrize('offset,result', [(1, 'cancelled'), (2, 'cancelled'), (3, 'false_end'),
                                           (4, 'false_end')])
def test_resume_after_shadow_grace_is_a_false_end(offset, result):
    """仮 grace（2）ちょうどの再開は、エンジンと同じく確定より先に見るので取り消せる。"""
    engine, _, _ = user_turn(*[Step()] * (offset - 1), Step(OP.RESUMED, probs(resumed=0.8)))
    (rec,) = ends(engine)
    assert engine.policy.grace_cancelled == 1
    assert (rec['resumed'], rec['sh_result'], rec['sh_saved']) == (offset, result, None)


def test_low_confidence_keeps_full_grace():
    engine, _, _ = user_turn(p=0.3)
    (rec,) = ends(engine)
    assert (rec['shadow'], rec['sh_result'], rec['sh_saved']) == (4, 'same', 0)


def test_later_end_restarts_shadow_grace():
    """仮 grace の内に END が出直したら数え直し。過ぎた後なら、先の END で確定していた。"""
    engine, _, _ = user_turn(Step(OP.END, probs(end=0.1)))
    first, second = ends(engine)
    assert (first['next'], first['sh_result']) == (1, 'superseded')
    assert (second['waited'], second['sh_result']) == (4, 'early')
    engine, _, _ = user_turn(Step(), Step(), Step(OP.END, probs(end=0.9)))
    first, _ = ends(engine)
    assert (first['next'], first['waited'], first['sh_saved']) == (3, 7, 5)


def test_eager_is_shadowed_and_superseded_by_end():
    steps = [Step(OP.TAKEN, probs(taken=0.9)), Step(OP.EAGER, probs(eager=0.9)), Step(),
             Step(OP.END, probs(end=0.9))]
    engine, _, _ = build(steps)
    engine.feed_mic(chunk(9))
    (eager,) = [r for r in engine.end_audit.records if r['event'] == 'eager']
    assert (eager['shadow'], eager['next'], eager['waited']) == (2, 2, 6)
    assert eager['sh_result'] == 'superseded'
    assert OP.shadow_result(eager, 1) == ('early', 5)      # 1 chunk なら END より先に確定


def test_correction_uses_actual_wait():
    """先行ドラフト中の訂正は実際の grace が 2。仮 grace 2 では短縮にならない。"""
    engine, atd, _ = in_correction()
    atd.events = [OP.EAGER, OP.END, None, None]
    engine.feed_mic(chunk(4))
    (rec,) = [r for r in ends(engine) if r['kind'] == 'correction']
    assert rec['waited'] == 2
    assert OP.shadow_result(rec, 2) == ('same', 0) and OP.shadow_result(rec, 1) == ('early', 1)


def test_reset_leaves_shadow_result_unknown():
    engine, _, _ = build([Step(OP.TAKEN, probs(taken=0.9)), Step(OP.END, probs(end=0.9))])
    engine.feed_mic(chunk(3))
    engine.reset()
    (rec,) = ends(engine)
    assert rec['outcome'] == 'unknown' and rec['sh_result'] is None and rec['waited'] is None


class NoAudit:
    """計測なしのエンジンを作るための空の実装。"""

    def observe(self, *args):
        pass

    expire = settle = reset = observe

    def summary(self):
        return {}


def scenarios():
    taken, end = Step(OP.TAKEN, probs(taken=0.9)), Step(OP.END, probs(end=0.9, eager=0.3))
    eager, resumed = Step(OP.EAGER, probs(eager=0.9)), Step(OP.RESUMED, probs(resumed=0.9))
    quiet = Step()
    return {
        'commit': [taken, eager, quiet, end],
        'resume_after_shadow': [taken, end, quiet, quiet, resumed, quiet, end],
        'end_again': [taken, end, quiet, quiet, end],
        'barge_in': [taken, end, quiet, quiet, quiet, quiet, taken, eager, end, quiet, taken, end],
    }


def play(steps, audit=None):
    """1 chunk ずつ流し、chunk ごとの (送信, モデル操作, mode, 猶予) を返す。"""
    engine, session, sent = build(steps)
    if audit is not None:
        engine.end_audit = audit
    trace = []
    for _ in range(20):
        engine.feed_mic(chunk(1))
        trace.append((list(sent), list(session.events), engine.mode, engine.collecting,
                      engine.policy.end_pending, engine.policy.grace_cancelled))
    return trace, engine


@pytest.mark.parametrize('name', sorted(scenarios()))
def test_shadow_does_not_change_commit_messages_or_model_calls(name):
    with_audit, engine = play(scenarios()[name])
    without, _ = play(scenarios()[name], NoAudit())
    assert with_audit == without
    assert any(r['shadow'] < 4 for r in engine.end_audit.records)


@pytest.mark.parametrize('name', sorted(scenarios()))
@pytest.mark.parametrize('broken', ['_record', '_close', 'shadow_grace', 'shadow_result'])
def test_audit_failure_does_not_stop_audio(name, broken, monkeypatch, caplog):
    without, _ = play(scenarios()[name], NoAudit())

    def boom(*args, **kwargs):
        raise RuntimeError('broken audit')

    monkeypatch.setattr(OP.EndAudit if broken.startswith('_') else OP, broken, boom)
    with caplog.at_level(logging.ERROR, logger=OP.log.name):
        got, engine = play(scenarios()[name])
    assert got == without
    assert engine.end_audit.summary()['errors'] >= 1
    assert sum('end audit failed' in r.getMessage() for r in caplog.records) == 1


def test_unexpected_probs_do_not_stop_audio():
    steps = [Step(OP.TAKEN, probs(taken=0.9)), Step(OP.END, ('x',) * len(OP.ATD_TURN_ORDER))]
    engine, session, _ = build(steps)
    engine.feed_mic(chunk(8))
    assert 'finalize_user' in session.events and engine.end_audit.errors >= 1


def test_table_reports_shadow_rate_saved_time_and_missing(caplog, tmp_path, capsys):
    from tools import end_audit_table as T
    with caplog.at_level(logging.INFO, logger=OP.log.name):
        for _ in range(4):
            user_turn()
        user_turn(Step(), Step(), Step(OP.RESUMED, probs(resumed=0.8)))
    lines = ['x INFO ' + r.getMessage() for r in caplog.records
             if r.getMessage().startswith('end audit ')]
    new, old, bare = (tmp_path / name for name in ('new.log', 'old.log', 'bare.log'))
    new.write_text('\n'.join(lines), encoding='utf-8')
    old.write_text('x INFO end audit kind=turn event=end chunk=4 p=0.900 p2=0.900 quiet=1 '
                   'resumed=3 by=resumed outcome=resumed', encoding='utf-8')
    bare.write_text('x INFO atd <|user_turn_end|> chunk=2 mode=user\nx INFO turn committed (grace 4)',
                    encoding='utf-8')
    T.main([str(new), str(old), str(bare)])
    out = capsys.readouterr().out
    assert 'シャドー: 集計 5 件 / 不足 2 件（シャドー項目なし 1、確信度なし 0、確信度の記録がない旧形式 1）' in out
    # 仮 grace 2: 短縮 5 件のうち 1 件が誤END。短縮時間は誤ENDを除く 4 件（5 件未満は不足）。
    assert '| turn | end | 0.8–1.0 | 2 | 5 | 0 | 0 | 0 | 0 | 5 | 20% (1/5) | 不足 | 2.56s |' in out


def audit_lines(caplog):
    return ['x INFO ' + r.getMessage() for r in caplog.records
            if r.getMessage().startswith('end audit ')]


def test_eager_expired_before_commit_is_not_counted_as_early(caplog, tmp_path, capsys):
    """EAGER の窓（4 chunk）が閉じた次の chunk で再開。実際の確定まで追えていないので結果不明。"""
    from tools import end_audit_table as T
    steps = [Step(OP.TAKEN, probs(taken=0.9)), Step(OP.EAGER, probs(eager=0.9)), *[Step()] * 4,
             Step(OP.RESUMED, probs(resumed=0.9)), Step(OP.END, probs(end=0.9))]
    with caplog.at_level(logging.INFO, logger=OP.log.name):
        for _ in range(5):
            engine, session, _ = build(steps)
            engine.feed_mic(chunk(13))
            assert 'finalize_user' in session.events
            (eager,) = [r for r in engine.end_audit.records if r['event'] == 'eager']
            assert (eager['outcome'], eager['shadow']) == ('expired', 2)
            assert (eager['sh_result'], eager['sh_saved']) == (None, None)
    path = tmp_path / 'engine.log'
    path.write_text('\n'.join(audit_lines(caplog)), encoding='utf-8')
    T.main([str(path)])
    out = capsys.readouterr().out
    # 試行数 5 は全て結果不明。誤END率の分母（短縮）は 0。
    assert '| turn | eager | 0.8–1.0 | 2 | 5 | 5 | 0 | 0 | 0 | 0 | 不足 | 不足 | - |' in out


def test_shadow_row_without_confidence_is_missing(caplog, tmp_path, capsys):
    from tools import end_audit_table as T
    with caplog.at_level(logging.INFO, logger=OP.log.name):
        for _ in range(5):
            engine, _, _ = build([Step(OP.TAKEN), Step(OP.END, ())])     # probs が取れない END
            engine.feed_mic(chunk(8))
    lines = audit_lines(caplog)
    assert len(lines) == 5 and all(' p2=- ' in line and ' waited=4 ' in line for line in lines)
    path = tmp_path / 'engine.log'
    path.write_text('\n'.join(lines), encoding='utf-8')
    T.main([str(path)])
    out = capsys.readouterr().out
    assert ('シャドー: 集計 0 件 / 不足 5 件（シャドー項目なし 0、確信度なし 5、'
            '確信度の記録がない旧形式 0）') in out
    assert '仮grace' not in out                     # 短縮率の表は出さない


def test_audit_failure_breaks_two_chunk_confidence(monkeypatch):
    """計測が抜けた chunk の次は p2 を作れない。古い確率・音量・無音長も使わない。"""
    original, calls = OP.shadow_grace, []

    def fail_second(p2):
        calls.append(p2)
        if len(calls) == 2:
            raise RuntimeError('broken audit')
        return original(p2)

    monkeypatch.setattr(OP, 'shadow_grace', fail_second)
    engine, session, _ = user_turn(Step(OP.END, probs(end=0.1)), Step(OP.END, probs(end=0.5)),
                                   Step(OP.END, probs(end=0.3)), p=0.4)
    assert engine.end_audit.errors == 1 and 'finalize_user' in session.events
    after, later = ends(engine)
    assert (after['p'], after['p2'], after['shadow']) == (0.5, None, 4)
    assert (after['prev_rms'], after['quiet']) == (None, None)
    assert later['p2'] == pytest.approx(0.8)        # 次の chunk からは元どおり
    assert later['prev_rms'] is not None and later['quiet'] is not None


def test_reset_after_audit_failure_starts_clean(monkeypatch):
    audit = OP.EndAudit()
    step = Step(OP.END, probs(end=0.7))
    with monkeypatch.context() as patch:
        patch.setattr(OP, 'shadow_grace', lambda p2: 1 / 0)
        audit.observe(1, OP.END, step, b'', 'turn')
    audit.reset()
    audit.observe(1, OP.END, step, b'', 'turn')
    assert audit.errors == 1 and audit.open[0]['p2'] == pytest.approx(0.7)
