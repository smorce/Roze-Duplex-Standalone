"""ターン間の間と割り込みの集計（tools/turn_gaps.py）と、その元になる再生ログのテスト。"""
import asyncio
import itertools
import json
import logging
import os
import queue
import random
import socket
import threading
import time
from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest

import duplex_engine as OP
from tests.test_end_audit import Step, build
from tests.test_duplex_engine import chunk
from tests.test_server import FakeSocket
from server import StandaloneHub
from tools.turn_gaps import NO_PLAYBACK, main, read_logs

START = datetime(2026, 12, 23, 10, 0, 0)
TAKEN = 'atd <|user_turn_taken|> chunk=%d mode=%s'
RESUMED = 'atd <|user_turn_resumed|> chunk=%d mode=%s'
END = 'atd <|user_turn_end|> chunk=%d mode=%s'
COMMIT = 'turn committed (grace 4 chunks)'
SENT = 'latency voice (ms from end): eager=-500 end=+0 commit=+1200 audio_sent=+1250'
BARGE = 'barge-in: draft 16 positions, rollback limit 320'
COLLECTED = 'correction collected %s; answer again (kept 0 clauses, ack chunks Tu)'
INTERRUPT = 'send interrupt (0 bytes of wav)'
INTERRUPT_ACK = INTERRUPT + ' voice='        # 相づちつき。write が番号を付ける
CLAUSE = 'send clause (1000 bytes of wav) voice='
PRE_ACK = "pre-ack sent at end ('うん。', 0.68s, chunk 4)"


def turn(at, first_chunk=1, on=1.5, off=4.0, n=1):
    """at 秒に話し始め、1 秒後に END、その on / off 秒後に n 番の声が鳴る通常ターン。"""
    rows = [(at, TAKEN % (first_chunk, 'user')), (at + 1, END % (first_chunk + 3, 'user')),
            (at + 2.2, COMMIT), (at + 2.2, CLAUSE), (at + 2.2, SENT)]
    if on is not None:
        rows += [(at + 1 + on, 'voice on %d' % n), (at + 1 + off, 'voice off %d' % n)]
    return rows


def stamp(at):
    return (START + timedelta(seconds=at)).strftime('%Y-%m-%d %H:%M:%S,%f')[:-3]


def write(path, rows, token='tok'):
    """engine のログと、隣に再生の記録を書く。送った音声には、送った順に 1 からの番号を付ける。"""
    main_rows, voices, n = [], [], 0
    for at, msg in rows:
        if msg.startswith('voice o'):
            state, serial = msg.rsplit(' ', 1)
            voices.append('%s %s %s-%s\n' % (stamp(at), state, token, serial))
            continue
        if msg.endswith(' voice='):
            n += 1
            msg += '%s-%d' % (token, n)
        main_rows.append('%s INFO %s\n' % (stamp(at), msg))
    path.write_text(''.join(main_rows), encoding='utf-8')
    (path.parent / (token + '.log')).write_text(''.join(voices), encoding='utf-8')
    return path


def read(tmp_path, rows):
    return read_logs([write(tmp_path / 'engine.log', rows)], tmp_path)


def run(path):
    return main([str(path), '--voice-dir', str(path.parent)])


def test_empty_log_reports_shortage(tmp_path, capsys):
    path = tmp_path / 'empty.log'
    path.write_text('', encoding='utf-8')
    assert run(path) == 0
    out = capsys.readouterr().out
    assert '会話の記録なし' in out
    assert '| 通常の発話 | 不足 | 不足 | 0 | なし |' in out
    assert '| 0 | 0 | 0 | 0 | 不足 | - |' in out


def test_gaps_are_measured_from_end_and_from_voice_off(tmp_path):
    data = read(tmp_path, turn(0) + turn(8, 20, n=2))
    assert [r['on'] for r in data['replies']] == [1.5, 1.5]
    assert [r['sent'] for r in data['replies']] == [1.25, 1.25]
    assert [r['gap'] for r in data['starts']] == [None, 3.0]       # 5.0 秒に鳴り終わり、8 秒に話し始め
    assert data['starts'][0]['gap_why'] == '直前に返答なし'


def test_gap_uses_last_voice_off_and_last_end(tmp_path):
    rows = [(0, TAKEN % (1, 'user')), (1, END % (4, 'user')), (1.5, TAKEN % (5, 'user')),
            (3, END % (10, 'user')), (4.2, COMMIT), (4.2, CLAUSE), (4.4, CLAUSE),
            (4.5, 'voice on 1'), (5, 'voice off 1'), (5.4, 'voice on 2'), (7, 'voice off 2'), (9, TAKEN % (28, 'user'))]
    data = read(tmp_path, rows)
    assert data['replies'][0]['on'] == 1.5
    assert data['starts'][1]['gap'] == 2.0


def test_missing_playback_records_are_not_estimated(tmp_path, capsys):
    rows = [row for i in range(6) for row in turn(i * 10, 1 + i * 30, on=None)]
    path = write(tmp_path / 'old.log', rows)
    data = read_logs([path], tmp_path)
    assert all(r['on'] is None and r['on_why'] == NO_PLAYBACK for r in data['replies'])
    assert [r['gap_why'] for r in data['starts'][1:]] == [NO_PLAYBACK] * 5
    run(path)
    out = capsys.readouterr().out
    assert '| 通常の発話 | 不足 | 不足 | 0 | 再生の記録なし（鳴ったかは不明） 6 |' in out
    assert '| 通常の発話 | 1.25秒 | 不足 | 6 | なし |' in out       # 中央値は 5 件、p90 は 10 件から


def test_p90_is_an_observed_value(tmp_path, capsys):
    rows = [row for i in range(10) for row in turn(i * 20, 1 + i * 60, on=1.5 + i / 10, n=i + 1)]
    run(write(tmp_path / 'engine.log', rows))
    assert '| 通常の発話 | 1.95秒 | 2.30秒 | 10 | なし |' in capsys.readouterr().out


def test_commit_without_end_is_counted_as_missing(tmp_path):
    rows = [(0, TAKEN % (1, 'user')), (0.1, BARGE), (0.1, INTERRUPT), (2, COLLECTED % '2.00s'),
            (2.1, 'latency correction (ms from commit): commit=+0 audio_sent=+400'),
            (2.1, CLAUSE), (2.5, 'voice on 1')]
    (reply,) = read(tmp_path, rows)['replies']
    assert reply['sent'] is None and reply['on'] is None
    assert reply['sent_why'] == reply['on_why'] == 'END 判定なしで確定'


def barge(at, first_chunk):
    return [(at, TAKEN % (first_chunk, 'model')), (at, BARGE), (at, INTERRUPT_ACK),
            (at, "ack sent immediately ('え？', 0.5s)"),
            (at + 0.1, 'voice off 1'), (at + 0.2, 'voice on 2')]   # 相づちの声


def test_collected_correction_is_success_and_ack_is_not_the_answer(tmp_path):
    rows = turn(0, off=9)[:-1] + barge(4, 13) + [
        (5, INTERRUPT), (5, 'voice off 2'),                           # 相づちを止めただけ
        (6, END % (19, 'model')), (7.3, COLLECTED % '2.50s'), (7.7, CLAUSE),
        (7.8, 'latency correction (ms from end): end=+0 commit=+1300 audio_sent=+1750'),
        (7.9, 'voice on 3'), (9, 'voice off 3')]
    data = read(tmp_path, rows)
    (found,) = data['interrupts']
    assert (found['path'], found['ok'], found['answered']) == ('correction', True, True)
    assert data['replies'][1]['kind'] == 'correction'
    assert data['replies'][1]['sent'] == 1.75
    assert data['replies'][1]['on'] == pytest.approx(1.9)


@pytest.mark.parametrize('tail, ok, why', [
    ([(6, COLLECTED % '0.00s')], False, '音声なし'),
    ([(6, 'send reset_ok (0 bytes of wav)')], False, 'クリア'),
    ([(6, 'generation pump failed; resetting the turn')], False, '例外'),
    ([(6, 'message handling failed; resetting the turn')], False, '例外'),
    ([(6, 'server disconnected')], False, '切断'),
    ([(6, INTERRUPT), (6, 'text turn committed (3 chars)')], False, 'テキスト入力'),
    ([(6, TAKEN % (2, 'user'))], False, 'クリア'),                   # 古いログ: chunk の戻り
    ([], None, 'ログ末尾'),
])
def test_uncollected_correction_is_classified(tmp_path, tail, ok, why):
    (found,) = read(tmp_path, turn(0)[:-1] + barge(4, 13) + tail)['interrupts']
    assert (found['path'], found['ok'], found['why']) == ('correction', ok, why)


@pytest.mark.parametrize('tail, ok', [
    ([(5, END % (17, 'user')), (6.2, COMMIT)], True),
    ([(5, 'send reset_ok (0 bytes of wav)')], False),
    ([], None),
])
def test_interrupt_after_generation_is_a_next_turn(tmp_path, tail, ok):
    rows = turn(0)[:-1] + [(4, INTERRUPT), (4, TAKEN % (13, 'user')), (4.1, 'voice off 1')] + tail
    data = read(tmp_path, rows)
    (found,) = data['interrupts']
    assert (found['path'], found['ok']) == ('next_turn', ok)
    assert data['starts'][1]['gap'] is None and data['starts'][1]['gap_why'] == '割り込み'


def test_text_stop_and_text_reply(tmp_path):
    rows = turn(0)[:-1] + [
        (4, INTERRUPT), (4, 'text turn committed (3 chars)'), (4.1, 'voice off 1'), (4.2, CLAUSE),
        (4.3, 'latency text (ms from commit): commit=+0 audio_sent=+300'), (4.5, 'voice on 2')]
    data = read(tmp_path, rows)
    assert [(r['path'], r['ok']) for r in data['interrupts']] == [('text', True)]
    assert (data['replies'][1]['sent'], data['replies'][1]['on']) == (0.3, 0.5)


def test_reset_does_not_carry_the_previous_reply(tmp_path):
    data = read(tmp_path, turn(0) + [(6, 'send reset_ok (0 bytes of wav)')] + turn(8, n=2))
    assert [r['gap_why'] for r in data['starts']] == ['直前に返答なし'] * 2


def test_copies_of_a_log_are_counted_once(tmp_path):
    rows = turn(0) + turn(8, 20, n=2)
    paths = [write(tmp_path / 'part.log', rows[:3]), write(tmp_path / 'full.log', rows)]
    data = read_logs(paths, tmp_path)
    assert len(data['replies']) == len(data['starts']) == 2
    assert data['replies'][0]['on'] == 1.5


def test_events_in_the_same_millisecond_are_not_dropped_as_copies(tmp_path):
    rows = turn(0)[:-1] + [(4, INTERRUPT), (4, 'text turn committed (3 chars)')] * 2
    path = write(tmp_path / 'engine.log', rows)
    for paths in ([path], [path, path]):            # 写しを渡しても増えない
        data = read_logs(paths, tmp_path)
        assert [(r['path'], r['ok']) for r in data['interrupts']] == [('text', True)] * 2
        assert [r['kind'] for r in data['replies']] == ['voice', 'text', 'text']


def two_runs(tmp_path, listen=(None, None), tokens=('aaa', 'bbb')):
    """同じミリ秒に、通常ターンの確定とテキスト割り込みがある 2 回の起動。初音は 1.5 秒と 2.5 秒。"""
    paths = []
    for name, token, at, on in zip('ab', tokens, listen, (1.5, 2.5)):
        rows = [] if at is None else [(at, 'duplex engine listening on 127.0.0.1:1')]
        rows += turn(0, on=on)[:-1] + [(4, INTERRUPT), (4, 'text turn committed (3 chars)')]
        paths.append(write(tmp_path / ('engine-%s.log' % name), rows, token))
    return paths


def measured(paths, tmp_path):
    data = read_logs(paths, tmp_path)
    return (sorted(r['on'] for r in data['replies'] if r['on'] is not None),
            len(data['starts']), len(data['interrupts']))


def test_same_millisecond_events_of_two_runs_are_both_counted(tmp_path, capsys):
    paths = two_runs(tmp_path)
    copy = tmp_path / 'copy.log'
    copy.write_bytes(paths[0].read_bytes())
    tables = set()
    for order in itertools.permutations(paths + [copy]):
        assert measured(order, tmp_path) == ([1.5, 2.5], 2, 2)
        main([*map(str, order), '--voice-dir', str(tmp_path)])
        tables.add(capsys.readouterr().out)
    assert len(tables) == 1


def test_runs_without_an_id_are_told_apart_by_their_start_line(tmp_path):
    paths = two_runs(tmp_path, listen=(-9, -5))
    for path in paths:                              # 音声の id を付ける前の古いログ
        text = path.read_text(encoding='utf-8')
        path.write_text(text.replace(' voice=aaa-1', '').replace(' voice=bbb-1', ''), encoding='utf-8')
    for order in (paths, paths[::-1], paths * 2):
        assert measured(order, tmp_path) == ([], 2, 2)


@pytest.mark.parametrize('listen', [(None, None), (-9, -5)])
def test_partial_copies_do_not_add_events_or_depend_on_the_order(tmp_path, listen):
    paths = two_runs(tmp_path, listen)
    lines = paths[1].read_text(encoding='utf-8').splitlines(True)
    # 最初の音声の前で切れた写し（id が無い）と、途中から始まる写し（起動の行が無い）。
    for name, part in (('head', lines[:-4]), ('tail', lines[-5:])):
        paths.append(tmp_path / (name + '.log'))
        paths[-1].write_text(''.join(part), encoding='utf-8')
    assert 'voice=' not in paths[2].read_text(encoding='utf-8')
    for order in itertools.permutations(paths):
        assert measured(order, tmp_path) == ([1.5, 2.5], 2, 2)


def test_lost_voice_record_is_not_reported_as_a_voice_that_never_sounded(tmp_path):
    """最後の声の記録が欠けたまま割り込まれた。鳴る前だったとは、記録から言えない。"""
    rows = turn(0) + turn(8, 20, on=None) + [(12, INTERRUPT), (12, TAKEN % (33, 'user'))]
    reply = read(tmp_path, rows)['replies'][1]
    assert (reply['on'], reply['on_why']) == (None, '鳴り始めの記録がないまま割り込み')


def test_report_does_not_print_transcripts(tmp_path, capsys):
    run(write(tmp_path / 'engine.log', turn(0) + [(6, "transcript (stream, final): 'ひみつ'")]))
    assert 'ひみつ' not in capsys.readouterr().out


# ---- 文節と声の対応 ----

def two_clauses(at, first_chunk, n):
    """END は 1 秒後。文節 n・n+1 が END の 1.5〜3 秒後と 3〜5 秒後に鳴り、9 秒後（次の at）に話し始める。"""
    return [(at, TAKEN % (first_chunk, 'user')), (at + 1, END % (first_chunk + 3, 'user')),
            (at + 2.2, COMMIT), (at + 2.2, CLAUSE), (at + 2.4, CLAUSE),
            (at + 2.5, 'voice on %d' % n), (at + 3.9, 'voice off %d' % n),
            (at + 4, 'voice on %d' % (n + 1)), (at + 6, 'voice off %d' % (n + 1))]


def ten_turns(lost=()):
    """lost は、各ターンで記録から落とす声（0 始まりの文節番号, on / off）。"""
    rows = []
    for i in range(10):
        gone = {'voice %s %d' % (kind, 2 * i + 1 + clause) for clause, kind in lost}
        rows += [row for row in two_clauses(i * 10, 1 + i * 30, 2 * i + 1) if row[1] not in gone]
    return rows


VOICES = [(0, 'on'), (0, 'off'), (1, 'on'), (1, 'off')]


@pytest.mark.parametrize('mask', range(16))
def test_lost_voice_records_never_change_the_measured_values(tmp_path, mask):
    """どの声の記録が欠けても、出る値は正しい値だけ。確かめられない分は件数で出る。"""
    lost = [voice for i, voice in enumerate(VOICES) if mask >> i & 1]
    data = read(tmp_path, ten_turns(lost))
    ons = [r['on'] for r in data['replies']]
    gaps = [r['gap'] for r in data['starts'][1:]]
    assert set(ons) <= {1.5, None} and set(gaps) <= {4.0, None}
    assert all(r['on_why'] for r in data['replies'] if r['on'] is None)
    assert all(r['gap_why'] for r in data['starts'] if r['gap'] is None)
    if (0, 'on') in lost:
        assert ons == [None] * 10
    if (1, 'off') in lost:
        assert gaps == [None] * 9
    if not {(0, 'on'), (1, 'off')} & set(lost):
        assert ons == [1.5] * 10 and gaps == [4.0] * 9      # 境界でない声の欠けは影響しない


def test_lost_boundary_records_are_reported_as_shortage(tmp_path, capsys):
    run(write(tmp_path / 'first.log', ten_turns([(0, 'on')])))
    assert '| 通常の発話 | 不足 | 不足 | 0 | 文節との対応を確認できない 10 |' in capsys.readouterr().out
    run(write(tmp_path / 'last.log', ten_turns([(1, 'on'), (1, 'off')])))
    assert ('| 通常の発話 | 不足 | 不足 | 0 | 文節との対応を確認できない 9、直前に返答なし 1 |'
            in capsys.readouterr().out)


@pytest.mark.parametrize('failed, on, gap', [(0, None, 4.0), (1, 1.5, None)])
def test_clause_that_never_sounded_is_not_replaced_by_another(tmp_path, capsys, failed, on, gap):
    """再生に失敗した文節は on / off とも出ない。残りの文節を、最初・最後の代わりにしない。"""
    path = write(tmp_path / 'engine.log', ten_turns([(failed, 'on'), (failed, 'off')]))
    data = read_logs([path], tmp_path)
    assert [r['on'] for r in data['replies']] == [on] * 10
    assert [r['gap'] for r in data['starts'][1:]] == [gap] * 9
    run(path)
    assert '文節との対応を確認できない %d' % (10 if on is None else 9) in capsys.readouterr().out


def test_lost_send_line_makes_its_neighbours_unsure(tmp_path):
    """送った音声の行が欠けたら、どの返答の最初・最後だったか分からない。"""
    path = write(tmp_path / 'engine.log', ten_turns())
    lines = path.read_text(encoding='utf-8').splitlines(True)
    for lost, replies, starts in ((3, {1}, {1, 2}), (4, {2}, {2, 3})):   # 2 件目の返答の最初 / 最後
        path.write_text(''.join(x for x in lines if not x.endswith('voice=tok-%d\n' % lost)),
                        encoding='utf-8')
        data = read_logs([path], tmp_path)
        assert {r['on'] for r in data['replies']} == {1.5, None}
        assert {r['gap'] for r in data['starts'][1:]} == {4.0, None}
        assert data['replies'][min(replies)]['on'] is None
        assert data['starts'][2]['gap'] is None


def test_voice_records_of_another_engine_run_are_ignored(tmp_path):
    path = write(tmp_path / 'engine.log', turn(0))
    voices = tmp_path / 'tok.log'
    voices.write_text(voices.read_text(encoding='utf-8').replace('tok-', 'old-'), encoding='utf-8')
    (reply,) = read_logs([path], tmp_path)['replies']
    assert reply['on'] is None


def test_truncated_voice_record_is_not_read_as_another_voice(tmp_path):
    """tok-12 の書きかけ tok-1 を、1 番の声と取り違えない。"""
    path = write(tmp_path / 'engine.log', turn(0, on=None))
    voices = tmp_path / 'tok.log'
    line = '%s voice on tok-1' % stamp(2.5)
    voices.write_text(line, encoding='utf-8')
    assert read_logs([path], tmp_path)['replies'][0]['on'] is None
    voices.write_text(line + '%s voice on tok-13\n' % stamp(3), encoding='utf-8')
    assert read_logs([path], tmp_path)['replies'][0]['on'] is None


def test_late_voice_off_of_the_stopped_reply_is_not_the_next_replys_end(tmp_path):
    """止めた声の終わりは、音声の無かった次の返答の終わりにはならない。"""
    rows = turn(0)[:-1] + [
        (4, INTERRUPT), (4, TAKEN % (13, 'user')), (4.1, 'voice off 1'),
        (5, END % (17, 'user')), (6.2, COMMIT), (9, TAKEN % (30, 'user'))]
    start = read(tmp_path, rows)['starts'][-1]
    assert start['gap'] is None and start['gap_why'] == '返答の音声なし'


@pytest.mark.parametrize('ack_on', [1.2, 1.7, 3.2])
def test_cancelled_pre_ack_is_not_the_first_voice(tmp_path, ack_on):
    """END → 相づち → 再開 → 最終 END → 本文。相づちが再開や最終 END より後に鳴っても採らない。"""
    rows = []
    for i in range(10):
        at, c, n = i * 20, 1 + i * 60, 2 * i + 1
        rows += sorted([
            (at, TAKEN % (c, 'user')), (at + 1, END % (c + 4, 'user')), (at + 1, CLAUSE),
            (at + 1, PRE_ACK), (at + 1.5, RESUMED % (c + 6, 'user')), (at + 3, END % (c + 10, 'user')),
            (at + ack_on, 'voice on %d' % n), (at + ack_on + 0.6, 'voice off %d' % n),
            (at + 4.2, COMMIT), (at + 4.2, CLAUSE),
            (at + 4.5, 'voice on %d' % (n + 1)), (at + 6, 'voice off %d' % (n + 1))],
            key=lambda row: row[0])
    data = read(tmp_path, rows)
    assert [(r['kind'], r['on']) for r in data['replies']] == [('voice', 1.5)] * 10
    assert [r['gap'] for r in data['starts'][1:]] == [14.0] * 9


def test_pre_ack_turn_of_an_old_log_is_still_listed_separately(tmp_path):
    """音声に id が無い古いログでも、先行相づちのターンを通常の発話に混ぜない。"""
    old = CLAUSE.removesuffix(' voice=')
    rows = [(0, TAKEN % (1, 'user')), (1, END % (5, 'user')), (1, old), (1, PRE_ACK), (2.2, COMMIT), (2.2, old)]
    (reply,) = read(tmp_path, rows)['replies']
    assert (reply['kind'], reply['on'], reply['on_why']) == ('pre_ack', None, NO_PLAYBACK)


@pytest.mark.parametrize('lost, on', [(None, 0.2), ('voice on 1', None)])
def test_pre_ack_without_resume_is_the_first_voice(tmp_path, lost, on):
    rows = [(0, TAKEN % (1, 'user')), (1, END % (5, 'user')), (1, CLAUSE), (1, PRE_ACK),
            (1.2, 'voice on 1'), (1.9, 'voice off 1'), (2.2, COMMIT), (2.2, CLAUSE),
            (2.5, 'voice on 2'), (4, 'voice off 2')]
    (reply,) = read(tmp_path, [row for row in rows if row[1] != lost])['replies']
    assert (reply['kind'], reply['on']) == ('pre_ack', on)


# ---- engine 側の記録 ----

@pytest.fixture
def voice_log(tmp_path, monkeypatch):
    """再生の記録を tmp_path に書かせ、書いた行（時刻と起動の id を除く）を返す関数を渡す。"""
    monkeypatch.setattr(OP.VOICE_LOG, 'directory', tmp_path / 'voices', raising=False)
    OP.VOICE_LOG.start()

    def lines():
        OP.VOICE_LOG.queue.join()
        path = tmp_path / 'voices' / (OP.VOICE_LOG.token + '.log')
        return [line.split(' voice ')[1] for line in path.read_text(encoding='utf-8').splitlines()]
    return lines


class HeldStream:
    """声の記録の行だけ、書き込みが終わらない出力先。"""

    def __init__(self):
        self.open = threading.Event()

    def write(self, text):
        if 'voice o' in text:
            self.open.wait(10)

    def flush(self):
        pass


def test_blocked_voice_record_does_not_delay_the_next_mic_input(tmp_path, monkeypatch):
    """声の記録が書けずに待っている間も、受信ループは再生状態と次のマイク入力を処理し終える。"""
    voices = tmp_path / 'voices'
    voices.mkdir()
    fifo = voices / (getattr(OP.VOICE_LOG, 'token', 'x') + '.log')
    os.mkfifo(fifo)                                 # 読む側が来るまで、開くところで待つ
    monkeypatch.setattr(OP.VOICE_LOG, 'directory', voices, raising=False)
    OP.VOICE_LOG.start()
    stream = HeldStream()
    handler = logging.StreamHandler(stream)
    level = OP.log.level
    engine, _, _ = build([Step()] * 4)
    engine.playback_pending = True
    server = object.__new__(OP.EngineServer)
    server.engine, server.state = engine, threading.Lock()
    server.mic_frames = server.mic_bytes = 0
    ours, theirs = socket.socketpair()
    worker = threading.Thread(target=server._handle, args=(theirs,), daemon=True)
    OP.log.addHandler(handler)
    OP.log.setLevel(logging.INFO)
    try:
        worker.start()
        ours.sendall(b'{"type": "playing", "playing": true, "voice": "x-1"}\n')
        deadline = threading.Event()
        for _ in range(100):                        # 記録のスレッドが書き始めるまで
            if engine.playing and OP.VOICE_LOG.queue.empty():
                break
            deadline.wait(0.02)
        deadline.wait(0.1)
        held = OP.VOICE_LOG.queue.unfinished_tasks
        mic = {'type': 'mic', 'pcm': OP.base64.b64encode(chunk(1)).decode('ascii')}
        ours.sendall(json.dumps(mic).encode() + b'\n')
        ours.shutdown(socket.SHUT_WR)
        worker.join(2)
        done = not worker.is_alive()
        free = server.state.acquire(timeout=0.2)
    finally:
        stream.open.set()
        reader = os.open(fifo, os.O_RDONLY | os.O_NONBLOCK)
        worker.join(5)
        OP.VOICE_LOG.queue.join()
        os.close(reader)
        OP.log.removeHandler(handler)
        OP.log.setLevel(level)
        ours.close()
        theirs.close()
    assert held                                     # 記録は確かに詰まっていた
    assert done and free and server.mic_frames == 1
    assert engine.playing and not engine.playback_pending


def test_full_or_unwritable_voice_log_does_not_reach_the_playback_state(tmp_path, voice_log, monkeypatch):
    blocker = tmp_path / 'file'
    blocker.write_text('')
    engine, _, _ = build([])
    monkeypatch.setattr(OP.VOICE_LOG, 'directory', blocker / 'voices')      # 作れない場所
    engine.set_playing(True, voice='x-1')
    OP.VOICE_LOG.queue.join()
    monkeypatch.setattr(OP.VOICE_LOG, 'directory', tmp_path / 'voices')
    with monkeypatch.context() as patch:
        full = queue.Queue(maxsize=1)
        full.put('')
        patch.setattr(OP.VOICE_LOG, 'queue', full)
        engine.set_playing(False, voice='x-1')
        engine.set_playing(True, voice='x-2')
        assert engine.playing and not engine.playback_pending
    engine.set_playing(False, voice='x-2')          # 書けるようになれば、記録も続く
    assert voice_log() == ['off x-2']


def test_voice_after_a_reset_in_the_middle_of_a_voice_is_recorded(voice_log):
    engine, _, _ = build([])
    engine.set_playing(True, voice='x-1')
    engine.reset()
    engine.set_playing(True, voice='x-2')
    assert voice_log() == ['on x-1', 'on x-2']


def test_engine_records_only_changes_of_the_voice(voice_log, caplog):
    engine, _, sent = build([])
    with caplog.at_level(logging.INFO, logger=OP.log.name):
        for playing, pause, voice in (
                (True, True, None), (True, False, 'x-1'), (True, False, 'x-1'), (False, False, 'x-1'),
                (True, True, None), (True, False, 'x-2'), (False, False, 'x-2'), (False, False, None)):
            engine.set_playing(playing, pause=pause, voice=voice)
    assert voice_log() == ['on x-1', 'off x-1', 'on x-2', 'off x-2']
    assert sent == [] and not caplog.records        # 会話のログには書かない


@pytest.mark.parametrize('outcomes', [
    ('ended', 'ended'), ('failed', 'ended'), ('ended', 'failed'), ('failed', 'failed')])
def test_playback_is_matched_to_the_clause_through_the_server(voice_log, outcomes):
    """engine が送った音声の id が、サーバーの再生通知を通って戻る。鳴らなかった文節は残らない。"""
    async def go():
        engine, _, _ = build([])
        out = queue.Queue()
        for _ in outcomes:
            OP.EngineServer.send(SimpleNamespace(out=out), {
                'type': 'clause', 'spoken': 'そうよ。', 'wav': 'AAAA'})
        hub, ws = StandaloneHub({}), FakeSocket()
        hub.clients.add(ws)
        hub.player, hub.ready = ws, True
        hub.runtime.connected, hub.runtime._out = True, asyncio.Queue()
        server = SimpleNamespace(engine=engine)
        ids = [message['voice'] for message in out.queue]
        while not out.empty():
            hub.runtime._handle(out.get())
        while not hub.events.empty():
            await hub.enqueue(hub.events.get_nowait()[1])
        for outcome in outcomes:
            event = {'id': hub.current, 'generation': hub.generation}
            for kind in (['started', 'ended'] if outcome == 'ended' else ['failed']):
                await hub.player_event(ws, {'type': kind, **event})
        while not hub.runtime._out.empty():
            OP.EngineServer._dispatch(server, hub.runtime._out.get_nowait())
        return ids
    ids = asyncio.run(go())
    expected = [state + ' ' + ident for ident, outcome in zip(ids, outcomes)
                if outcome == 'ended' for state in ('on', 'off')]
    if expected:
        assert voice_log() == expected
    else:
        OP.VOICE_LOG.queue.join()
        assert not (OP.VOICE_LOG.directory / (OP.VOICE_LOG.token + '.log')).exists()


def table_through_server(tmp_path, capsys, clauses, play):
    """返答 10 件と最後の話し始めを、engine の送信 → サーバー → engine の記録 → 集計表と通す。

    play(hub, notify) が 1 件分の再生。notify(種類) は、いまの文節についてのブラウザの通知。
    """
    path = tmp_path / 'engine.log'
    handler = logging.FileHandler(path, encoding='utf-8')
    handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
    level = OP.log.level
    OP.log.addHandler(handler)
    OP.log.setLevel(logging.INFO)

    async def go():
        engine, _, _ = build([])
        out = queue.Queue()
        hub = StandaloneHub({})
        hub.runtime.connected, hub.runtime._out = True, asyncio.Queue()

        async def notify(kind):
            await hub.player_event(hub.player, {
                'type': kind, 'id': hub.current, 'generation': hub.generation})
        for i in range(10):
            if hub.player is None:                  # 最初と、切断した後
                ws = FakeSocket()
                hub.clients.add(ws)
                hub.player = ws
                await hub.player_event(ws, {'type': 'ready', 'ready': True})
            OP.log.info(TAKEN, 1 + i * 30, 'user')
            OP.log.info(END, 4 + i * 30, 'user')
            OP.log.info(COMMIT)
            for _ in range(clauses):
                OP.EngineServer.send(SimpleNamespace(out=out), {
                    'type': 'clause', 'spoken': 'そうよ。', 'wav': 'AAAA'})
                hub.runtime._handle(out.get())
                await hub.enqueue(hub.events.get_nowait()[1])
            await asyncio.sleep(0.005)              # 送信と再生の時刻を分ける
            await play(hub, notify)
            while not hub.runtime._out.empty():
                OP.EngineServer._dispatch(SimpleNamespace(engine=engine), hub.runtime._out.get_nowait())
            OP.VOICE_LOG.queue.join()
            await asyncio.sleep(0.005)
        OP.log.info(TAKEN, 301, 'user')
    try:
        asyncio.run(go())
    finally:
        OP.log.removeHandler(handler)
        OP.log.setLevel(level)
        handler.close()
    main([str(path), '--voice-dir', str(tmp_path / 'voices')])
    on, _, gap = [line for line in capsys.readouterr().out.splitlines() if line.startswith('| 通常の発話 |')]
    return on, gap


def test_failed_first_clause_is_a_shortage_from_the_server_to_the_table(tmp_path, voice_log, capsys):
    """2 文節の返答 10 件で、第 1 文節だけ再生に失敗する。第 2 文節の声を初音にしない。"""
    async def play(hub, notify):
        for kind in ('failed', 'started', 'ended'):
            await notify(kind)
    on, gap = table_through_server(tmp_path, capsys, 2, play)
    assert on == '| 通常の発話 | 不足 | 不足 | 0 | 文節との対応を確認できない 10 |'
    assert gap.endswith('| 10 | 直前に返答なし 1 |')


@pytest.mark.parametrize('notified, stop, ended', [
    (['started'], 'disconnect', False),
    (['started'], 'clear', False),
    (['started'], 'failed', False),
    (['started'], 'cancelled', False),
    (['started', 'audio_ended'], 'disconnect', False),
    (['started', 'ended'], None, True),
    (['started', 'ended'], 'disconnect', True),
    (['started', 'voice_ended'], 'disconnect', True),       # 足した無音の途中で切れた
    (['started', 'voice_ended'], 'clear', True),
    (['started', 'voice_ended', 'ended'], None, True),
])
def test_voice_end_is_measured_only_with_an_end_notification(
        tmp_path, voice_log, capsys, notified, stop, ended):
    """終わりの通知なしに再生が止まった声は、声の終わりとして集計しない。鳴り始めには影響しない。"""
    async def play(hub, notify):
        for kind in notified:
            await notify(kind)
        if stop == 'disconnect':
            await hub.disconnect(hub.player)
        elif stop == 'clear':
            await hub.clear_playback(reset_chat=False)
        elif stop:
            await notify(stop)
        assert not hub.runtime._playing             # 再生状態の解除は、通知の有無によらない
    on, gap = table_through_server(tmp_path, capsys, 1, play)
    assert on.endswith('| 10 | なし |')
    if ended:
        assert gap.endswith('| 10 | 直前に返答なし 1 |')
    else:
        assert gap == '| 通常の発話 | 不足 | 不足 | 0 | 文節との対応を確認できない 10、直前に返答なし 1 |'
    assert sum(line.startswith('off ') for line in voice_log()) == (10 if ended else 0)


@pytest.mark.parametrize('stop', [(False, False, None), (True, True, None), (False, False, 'x-9')])
def test_engine_does_not_record_an_end_it_was_not_told_about(voice_log, stop):
    engine, _, _ = build([])
    engine.set_playing(True, voice='x-1')
    playing, pause, voice = stop
    engine.set_playing(playing, pause=pause, voice=voice)
    assert (engine.playing, engine.playing_pause) == (playing, pause)
    engine.set_playing(True, voice='x-2')
    assert voice_log() == ['on x-1', 'on x-2']


def test_interrupt_ack_plays_under_the_id_of_the_interrupt():
    async def go():
        hub, ws, out = StandaloneHub({}), FakeSocket(), queue.Queue()
        hub.clients.add(ws)
        hub.player, hub.ready = ws, True
        hub.runtime.connected, hub.runtime._out = True, asyncio.Queue()
        OP.EngineServer.send(SimpleNamespace(out=out), {
            'type': 'interrupt', 'ack': {'text': 'ん？', 'wav': 'AAAA'}})
        message = out.get()
        hub.runtime._handle(message)
        await hub.interrupt(hub.events.get_nowait()[1]['ack'])
        await hub.player_event(ws, {'type': 'started', 'id': hub.current, 'generation': hub.generation})
        *_, last = hub.runtime._out._queue
        assert last == {'type': 'playing', 'playing': True, 'voice': message['voice']}
    asyncio.run(go())


def test_real_engine_lines_are_readable(tmp_path, voice_log):
    """engine が実際に出す行を読ませる（行の書式が変わったら、ここで気づく）。"""
    path = tmp_path / 'engine.log'
    handler = logging.FileHandler(path, encoding='utf-8')
    handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
    level = OP.log.level
    OP.log.addHandler(handler)
    OP.log.setLevel(logging.INFO)
    try:
        engine, session, _ = build(
            [Step(OP.TAKEN), Step(), Step(OP.END)] + [Step()] * 4
            + [Step(OP.TAKEN), Step(), Step(OP.END)] + [Step()] * 4)
        engine.feed_mic(chunk(7))
        out = queue.Queue()
        OP.EngineServer.send(SimpleNamespace(out=out), {'type': 'clause', 'wav': 'AAAA'})
        engine.trace.mark('audio_sent')
        time.sleep(0.005)                           # 送信・再生・割り込みの時刻を分ける
        engine.set_playing(True, voice=out.get()['voice'])
        time.sleep(0.005)
        session.generating = True
        engine.generation_done = False
        engine.mode = 'model'
        engine.feed_mic(chunk(7))
    finally:
        OP.log.removeHandler(handler)
        OP.log.setLevel(level)
        handler.close()
    OP.VOICE_LOG.queue.join()                       # 声の記録は別スレッドが書く
    data = read_logs([path], OP.VOICE_LOG.directory)
    assert [r['kind'] for r in data['replies']] == ['voice', 'correction']
    assert data['replies'][0]['sent'] is not None and data['replies'][0]['on'] is not None
    assert [(r['path'], r['ok']) for r in data['interrupts']] == [('correction', True)]


def test_interrupt_line_comes_before_the_start_it_belongs_to(tmp_path, voice_log, caplog):
    """再生中の話しかけを engine に渡す。send interrupt → TAKEN の順に出て、同じ割り込みになる。"""
    with caplog.at_level(logging.INFO, logger=OP.log.name):
        engine, _, _ = build([Step(OP.TAKEN), Step(), Step(OP.END)] + [Step()] * 4
                             + [Step(OP.TAKEN), Step(), Step(OP.END)] + [Step()] * 4)
        engine.send = lambda message: OP.EngineServer.send(SimpleNamespace(out=queue.Queue()), message)
        engine.feed_mic(chunk(7))
        engine.mode, engine.generation_done = 'idle', True
        engine.set_playing(True, voice='x-1')
        engine.feed_mic(chunk(7))
    lines = [record.getMessage() for record in caplog.records]
    stop = next(i for i, line in enumerate(lines) if line.startswith('send interrupt'))
    assert next(line for line in lines[stop:] if line.startswith('atd ')).startswith('atd <|user_turn_taken|>')
    data = read(tmp_path, [(i / 100, line) for i, line in enumerate(lines)])
    assert [(r['path'], r['ok']) for r in data['interrupts']] == [('next_turn', True)]
    assert [r['gap_why'] for r in data['starts']] == ['直前に返答なし', '割り込み']


@pytest.mark.parametrize('seed', range(20))
def test_recorded_voices_are_exactly_the_notified_ones(voice_log, seed):
    """通知・切断・クリア・割り込みがどの順に来ても、残る記録はブラウザの通知と 1 対 1 で一致する。

    id だけが変わって再生状態が変わらない場面があれば、次の声の on が抜けてここで落ちる。
    """
    rng, expected = random.Random(seed), []

    async def go():
        engine, _, _ = build([])
        hub, n = StandaloneHub({}), 0
        hub.runtime.connected, hub.runtime._out = True, asyncio.Queue()
        stale, sounding = [], None                  # sounding: 鳴っていて、終わりの通知がまだの声
        for _ in range(300):
            if hub.player is None:
                ws = FakeSocket()
                hub.clients.add(ws)
                hub.player = ws
                await hub.player_event(ws, {'type': 'ready', 'ready': True})
            step = rng.choice(['clause'] * 3 + ['started'] * 4 + ['voice_ended', 'ended'] * 2
                              + ['failed', 'cancelled', 'stale', 'clear', 'interrupt', 'disconnect'])
            event = {'id': hub.current, 'generation': hub.generation}
            voice = hub.voice_ids.get(hub.current)
            if step == 'clause' or step == 'interrupt':
                n += 1
                clip = {'text': 'うん。', 'spoken': 'うん。', 'wav_bytes': b'x', 'voice': 'x-%d' % n}
                await (hub.enqueue(clip) if step == 'clause' else hub.interrupt(clip))
            elif step == 'clear':
                await hub.clear_playback(reset_chat=False)
            elif step == 'disconnect':
                await hub.disconnect(hub.player)
            elif step == 'stale':
                if stale:                           # 終わった声・止めた声の、遅れて届いた通知
                    await hub.player_event(hub.player, {**rng.choice(stale), 'type': 'ended'})
            elif voice and (step != 'started' or hub.voice == 'waiting'):
                if step == 'started':
                    expected.append('on ' + voice)
                    sounding = voice
                elif step in ('voice_ended', 'ended') and sounding == voice:
                    expected.append('off ' + voice)
                if step != 'started':
                    sounding = None
                await hub.player_event(hub.player, {**event, 'type': step})
            if event['id'] and event['id'] != hub.current:
                stale.append(event)
            while not hub.runtime._out.empty():
                OP.EngineServer._dispatch(SimpleNamespace(engine=engine), hub.runtime._out.get_nowait())
            assert engine.playing == hub.runtime._playing
    asyncio.run(go())
    assert expected and voice_log() == expected
