"""返答が空のまま無言で終わらないことのテスト（実セッション + 偽の Magnitude サーバー）。"""
import threading
import time

import pytest

import duplex_engine as OP
from tests.test_duplex_engine import FakeAtd
from tests.test_magnitude_session import FakeAudio, FakeTokenizer
from tests.test_turn_draft import DraftSynth
from magnitude_session import MagnitudeSession

LOUD = (3000).to_bytes(2, 'little', signed=True) * OP.ATD_CHUNK
REPLY = '早起きするのね。えらいわ。'
SAY = ''.join(OP.EMPTY_REPLY)


class Tokenizer(FakeTokenizer):
    def decode(self, ids, skip_special_tokens=True):
        return ''.join(chr(i) for i in ids)


class Server:
    """request ごとに番号 0 から始め、crop / 追記のたびに番号を進める（fork と同じ）。"""

    def __init__(self, replies, finish_after_crop=True, lose_append=False):
        self.replies = list(replies)
        self.finish_after_crop = finish_after_crop
        self.lose_append = lose_append
        self.lock = threading.Lock()
        self.requests = {}
        self.starts = []

    def post(self, path, payload):
        with self.lock:
            if path.endswith('/start'):
                self.starts.append(payload)
                text = self.replies.pop(0) if self.replies else ''
                if isinstance(text, Exception):
                    raise text
                item = {'events': [], 'done': False, 'epoch': 0}
                self.requests[len(self.starts)] = item
                if text is not None:            # None は、まだ生成中の request
                    self.finish(item, text)
                return {'id': len(self.starts)}
            item = self.requests.get(payload['id'])
            if item is None:
                raise RuntimeError('unknown duplex session')
            if path.endswith('/poll'):
                events = item['events'][payload['since']:]
                if not events:
                    time.sleep(0.002)
                return {'events': events, 'next': len(item['events']), 'done': item['done']}
            if payload.get('close'):
                del self.requests[payload['id']]
            elif payload.get('crop') and not item['done']:
                item['epoch'] += 1
                if self.finish_after_crop:
                    self.finish(item, '前の答え。')
            elif payload.get('audio') and not item['done']:
                item['epoch'] += 0 if self.lose_append else 1
                self.finish(item, REPLY)
            return {'accepted': True}

    @staticmethod
    def finish(item, text):
        item['events'].append({'tokens': [ord(ch) for ch in text],
                               'epochs': [item['epoch']] * len(text)})
        item['events'].append({'completed': True, 'usage': {}})
        item['done'] = True


def build(tmp_path, server, events=(), **options):
    sent, synth = [], DraftSynth()
    session = MagnitudeSession(tmp_path, FakeAudio(), tokenizer=Tokenizer(), live_kv=True,
                               max_tokens=48)
    session._post_path = server.post
    engine = OP.DuplexEngine(FakeAtd(list(events)), session, synth, sent.append,
                             tokens_per_second=1000, first_clause_max_tokens=32,
                             reply_whole_chars=100, **options)
    session.on_clause = lambda text: engine.on_reply_clause(OP.strip_tags(text, ()), text)
    session.on_spec_clause = engine.synthesize_draft
    return engine, session, synth, sent


def settle(engine, session, count=1):
    deadline = time.monotonic() + 5
    while len(session.turns) < count and time.monotonic() < deadline:
        engine.pump()
        time.sleep(0.002)
    assert len(session.turns) == count


def shown(sent, engine):
    return ''.join(m['text'] for m in sent if m['type'] == 'chat' and m['role'] == 'assistant'
                   and m['reply'] == engine.chat_reply)


def interrupted(tmp_path, server, wait_done):
    """返答の生成中に話し続け、訂正として答え直すまで。"""
    engine, session, synth, sent = build(tmp_path, server, turn_draft_enabled=False)
    engine._start_user_turn()
    session.append_audio(LOUD)
    session.finalize_user()
    engine.mode = 'model'
    engine.chat_reply += 1
    session._maybe_start_round()
    deadline = time.monotonic() + 5
    while session._live_id is None and time.monotonic() < deadline:
        time.sleep(0.002)
    engine._barge_in()
    while wait_done and not session._live_done and time.monotonic() < deadline:
        time.sleep(0.002)
    engine.correction_buf = engine.correction_pending = LOUD * 4
    engine._finish_correction()
    settle(engine, session)
    return engine, session, synth, sent


def check(engine, session, synth, sent, text):
    assert shown(sent, engine) == session.turns[-1]['assistant'] == text
    assert ''.join(spoken for spoken, *_ in synth.commits) == text


def test_a_correction_after_the_interrupted_request_ended_is_answered(tmp_path):
    server = Server([None, REPLY])
    result = interrupted(tmp_path, server, wait_done=True)
    check(*result, REPLY)
    assert len(server.starts) == 2          # 作り直しに頼らず、最初の答え直しで返る
    assert len(server.starts[1]['audio']) > len(server.starts[0]['audio'])


def test_a_correction_on_a_live_request_keeps_using_it(tmp_path):
    server = Server([None], finish_after_crop=False)
    check(*interrupted(tmp_path, server, wait_done=False), REPLY)
    assert len(server.starts) == 1


def test_a_lost_append_is_generated_again_from_all_audio(tmp_path):
    server = Server([None, REPLY], finish_after_crop=False, lose_append=True)
    check(*interrupted(tmp_path, server, wait_done=False), REPLY)
    assert len(server.starts) == 2 and server.starts[1]['temperature'] == 0.0


@pytest.mark.parametrize('empty', ['', '[smile]', RuntimeError('down')])
def test_an_empty_correction_is_generated_once_more(tmp_path, empty):
    server = Server([None, empty, REPLY])
    check(*interrupted(tmp_path, server, wait_done=True), REPLY)
    assert len(server.starts) == 3 and server.starts[2]['temperature'] > 0


def test_a_correction_that_stays_empty_is_answered_with_a_fixed_phrase(tmp_path):
    server = Server([None, '', ''])
    check(*interrupted(tmp_path, server, wait_done=True), SAY)
    assert len(server.starts) == 3          # 作り直しは 1 回だけ


def test_a_correction_with_only_a_filler_speaks_the_filler(tmp_path):
    server = Server([None, 'うん。'])
    check(*interrupted(tmp_path, server, wait_done=True), 'うん。')
    assert len(server.starts) == 2


@pytest.mark.parametrize('replies, text, starts', [
    ([REPLY], REPLY, 1), (['', REPLY], REPLY, 2), (['', ''], SAY, 2), (['…'], '…' + SAY, 1)])
def test_a_text_turn_always_has_an_answer(tmp_path, replies, text, starts):
    server = Server(replies)
    engine, session, synth, sent = build(tmp_path, server)
    engine.submit_text('こんにちは')
    settle(engine, session)
    assert shown(sent, engine) == session.turns[0]['assistant'] == text
    assert ''.join(spoken for spoken, *_ in synth.commits) == text.lstrip('…')
    assert len(server.starts) == starts


@pytest.mark.parametrize('replies, text, starts', [
    ([REPLY], REPLY, 1), (['', REPLY], REPLY, 2), (['', '', ''], SAY, 3)])
def test_an_empty_draft_is_regenerated_only_after_the_commit(tmp_path, replies, text, starts):
    server = Server(replies)
    engine, session, _, sent = build(tmp_path, server, [OP.TAKEN, None, OP.END])
    quiet = b'\x01\x00' * OP.ATD_CHUNK
    engine.feed_mic(LOUD * 2)
    engine.feed_mic(quiet * 2)
    deadline = time.monotonic() + 5
    while not (session._round_stopped and not session._queue) and time.monotonic() < deadline:
        engine.pump()
        if session._live_done and session._queue:
            break
        time.sleep(0.002)
    engine.pump()
    assert len(server.starts) == 1 and shown(sent, engine) == ''
    engine.feed_mic(quiet * 4)
    settle(engine, session)
    assert shown(sent, engine) == session.turns[0]['assistant'] == text
    assert len(server.starts) == starts


def test_an_interruption_during_the_retry_does_not_speak_the_phrase(tmp_path):
    server = Server(['', None])
    engine, session, synth, sent = build(tmp_path, server)
    original = session._wait_first_round
    session._wait_first_round = lambda: original(timeout=0.05)
    engine.submit_text('こんにちは')
    deadline = time.monotonic() + 5
    while (len(server.starts) < 2 or session._live_id is None) and time.monotonic() < deadline:
        engine.pump()
    engine._barge_in()
    for _ in range(5):
        engine.pump()
    assert engine.collecting and synth.commits == [] and session.turns == []
    assert not any(m['type'] == 'chat' and m['role'] == 'assistant' for m in sent)
