"""文節の後の無音と、感嘆語の事前生成バンクのテスト。"""
import base64
import io
import json
import queue
import threading
import time
import wave
from pathlib import Path

import pytest

import duplex_engine as OP
from interjections import ClipCache, Entry, InterjectionBank
from test_duplex_engine import FakeAtd, FakeSession, FakeSynth, chunk, wav_bytes
from test_pre_ack import start_main

ROOT = Path(__file__).resolve().parent.parent


def entry(**changes):
    return Entry({'name': 'ふふっ', 'words': ['ふふっ'], 'text': 'ふふっ。', 'tag': '[giggle]',
                  'kinds': ['plain', 'exclaim'], 'use': ['n1', 'n2'], **changes})


def frames(wav):
    with wave.open(io.BytesIO(wav), 'rb') as source:
        return source.readframes(source.getnframes())


class FakeProcess:
    """感嘆語を作る別 worker のプロセス。止められたことだけを記録する。"""

    def __init__(self):
        self.killed = threading.Event()

    def kill(self):
        self.killed.set()

    def wait(self, timeout=None):
        return 0


def make_synth(monkeypatch, bank=None, **options):
    """実際の合成ループを使い、worker への依頼だけを記録する。"""
    asked, out = [], []

    def synthesize(self, req_id, text, epoch, seed=None, tag=None):
        asked.append((text, seed, tag))
        return wav_bytes(0.2, 48000), {'ttfa_ms': 1.0, 'synth_ms': 1.0, 'audio_s': 0.2}

    monkeypatch.setattr(OP.ClauseSynthesizer, '_synthesize', synthesize)
    monkeypatch.setattr(OP.ClauseSynthesizer, '_launch',
                        lambda self: setattr(self, 'worker', FakeProcess()))
    monkeypatch.setattr(OP.ClauseSynthesizer, '_wait_ready', lambda self: None)
    synth = OP.ClauseSynthesizer('x', 'y', backend='irodori-cpu', interjections=bank,
                                 on_message=out.append, **options)
    return synth, asked, out


def run(synth, *clauses):
    synth.thread.start()
    for clause in clauses:
        synth.commit(*clause)
    synth.q.join()
    synth.stop = True
    synth.thread.join(timeout=2)


@pytest.mark.parametrize('spoken, seconds', [
    ('そうよ。', 0.35), ('何よっ!!', 0.35), ('本当？', 0.35), ('えっ!?', 0.35), ('やった！', 0.35),
    ('でも、', 0.15), ('途中で切れた', 0.0), ('それは…', 0.0), ('', 0.0)])
def test_pause_depends_on_the_last_mark(spoken, seconds):
    assert OP.pause_after(spoken, 0.35, 0.15) == seconds


def test_clause_audio_gets_silence_of_the_configured_length(monkeypatch):
    synth, _, out = make_synth(monkeypatch, pause_sentence_s=0.35, pause_comma_s=0.15)
    run(synth, ('でも、', 'でも、'), ('そうよ。', 'そうよ。'), ('途中', '途中'))
    original = frames(wav_bytes(0.2, 48000))
    for message, seconds in zip(out, (0.15, 0.35, 0.0), strict=True):
        pcm = frames(base64.b64decode(message['wav']))
        assert pcm == original + bytes(round(seconds * 48000) * 2)
        assert message['audio_s'] == round(0.2 + seconds, 2)


def test_pause_can_be_disabled(monkeypatch):
    synth, _, out = make_synth(monkeypatch, pause_sentence_s=0, pause_comma_s=0)
    run(synth, ('そうよ。', 'そうよ。'))
    assert base64.b64decode(out[0]['wav']) == wav_bytes(0.2, 48000)


@pytest.mark.parametrize('spoken, name', [
    ('ふふっ!!', 'ふふっ'), ('えっ、', 'えっ！'), ('えっ！', 'えっ！'), ('えっ!?', 'えっ'), ('えっ！？', 'えっ'),
    ('はぁ、', 'はぁ'), ('はぁ!?', 'はぁ？'), ('ん？', 'ん？'), ('うん。', 'うん'), ('へぇ…', 'へぇ'),
    ('へぇ？', 'へぇ？'), ('はぁ！！', None), ('はぁ！！？', 'はぁ？'), ('うん！', None), ('わっ？', None),
    ('ん、', None), ('うん？', None), ('え、', None), ('えっと、', None),
    ('ふふっ、そうね。', None), ('はぁ…何よ、', None), ('。', None), ('', None)])
def test_only_interjection_clauses_match_the_shipped_table(spoken, name):
    found = InterjectionBank.load(ROOT / 'interjections.toml').find(spoken)
    assert (found.name if found else None) == name


def test_shipped_table_offers_three_candidates_of_each_mode():
    for item in InterjectionBank.load(ROOT / 'interjections.toml').entries:
        assert item.candidates() == ['n1', 'n2', 'n3', 't1', 't2', 't3']
        assert item.spec('n2') == (43, None)
        assert item.spec('t3') == (44, item.tag)


@pytest.mark.parametrize('bad', [{'use': ['x1']}, {'use': ['n0']}, {'use': ['n']}, {'kinds': ['ask']}, {'kinds': []},
                                 {'kinds': ['question']}, {'kinds': ['plain', 'question']},
                                 {'kinds': ['plain'], 'text': 'ふふっ？'}])
def test_mistakes_in_the_table_are_rejected(bad):
    with pytest.raises(ValueError):
        entry(**bad)


def test_bank_clip_replaces_synthesis_in_order_and_rotates(monkeypatch):
    bank = InterjectionBank([entry()])
    bank.add(bank.entries[0], 'n1', wav_bytes(0.3, 48000))
    bank.add(bank.entries[0], 'n2', wav_bytes(0.4, 48000))
    synth, asked, out = make_synth(monkeypatch, bank, pause_sentence_s=0.35)
    run(synth, ('そうよ。', 'そうよ。'), ('ふふっ!!', '[smile]ふふっ!!'), ('ふふっ。', 'ふふっ。'),
        ('ふふっ。', 'ふふっ。'))
    assert [text for text, _, _ in asked] == ['そうよ。']      # 感嘆語は worker へ送らない
    assert [m['spoken'] for m in out] == ['そうよ。', 'ふふっ!!', 'ふふっ。', 'ふふっ。']
    assert out[1]['text'] == '[smile]ふふっ!!'                 # 表示の文は元のまま
    assert [m['audio_s'] for m in out[1:]] == [0.65, 0.75, 0.65]
    assert out[1]['ttfa_ms'] == 0.0


def test_cancelled_interjection_is_not_delivered(monkeypatch):
    bank = InterjectionBank([entry()])
    bank.add(bank.entries[0], 'n1', wav_bytes())
    synth, _, out = make_synth(monkeypatch, bank)
    synth.cancel_jobs([synth.commit('ふふっ!!', 'ふふっ!!')])
    run(synth)
    assert out == []


def test_words_outside_the_bank_or_without_clips_are_synthesized(monkeypatch):
    synth, asked, out = make_synth(monkeypatch, InterjectionBank([entry()]))     # 候補の生成は全滅
    run(synth, ('ふふっ!!', 'ふふっ!!'), ('あら、', 'あら、'))
    assert asked == [('ふふっ!!', None, None), ('あら、', None, None)]
    assert len(out) == 2


def test_only_adopted_candidates_are_prepared_and_a_failure_is_skipped(monkeypatch):
    bank = InterjectionBank([entry(use=['n2', 't1', 'n3'])])
    synth, _, _ = make_synth(monkeypatch, bank)
    asked = []

    def synthesize(self, req_id, text, epoch, seed=None, tag=None):
        asked.append((text, seed, tag))
        return (None, None) if tag else (wav_bytes(), {})

    monkeypatch.setattr(OP.ClauseSynthesizer, '_synthesize', synthesize)
    drain(synth)
    assert synth.clip_stats == {'cached': 0, 'made': 2, 'failed': 1}
    assert asked == [('ふふっ。', 43, None), ('ふふっ。', 42, '[giggle]'), ('ふふっ。', 44, None)]
    assert [candidate for candidate, _ in bank.wavs['ふふっ']] == ['n2', 'n3']


def test_tag_mode_uses_only_its_own_tag():
    synth = OP.ClauseSynthesizer('x', 'y', backend='irodori-cpu', tag_prefix='[sulky]',
                                 wrap_tag='forceful')
    assert synth._tts_text('ふふっ。', '[giggle]') == '[giggle] ふふっ。'
    assert synth._tts_text('ふふっ。') == '[sulky] <forceful>ふふっ。</forceful>'


@pytest.mark.parametrize('table', [None, 'broken = ', '[[entry]]\nname = "x"\n'])
def test_engine_starts_without_a_usable_table(monkeypatch, tmp_path, table):
    if table is not None:
        (tmp_path / 'bank.toml').write_text(table, encoding='utf-8')
    assert start_main(monkeypatch, tmp_path, 'interjection_bank = "bank.toml"\n') == [
        ('ack_0', 'ん？'), ('ack_1', 'あら？')]


# ---- 性質 (a): 足した無音は、再生状態とマイクの扱いを変えない ----

def test_clause_reports_the_added_pause(monkeypatch):
    synth, _, out = make_synth(monkeypatch, pause_sentence_s=0.35, pause_comma_s=0.15)
    run(synth, ('そうよ。', 'そうよ。'), ('でも、', 'でも、'), ('途中', '途中'))
    assert [m['pause_s'] for m in out] == [0.35, 0.15, 0.0]


def test_reused_draft_audio_keeps_its_pause():
    sent = []
    engine = OP.DuplexEngine(FakeAtd([]), FakeSession(), FakeSynth(), sent.append)
    engine.on_synth_message({'type': 'clause', 'text': 'はい。', 'speculative': True, 'pause_s': 0.35,
                             'wav': base64.b64encode(wav_bytes()).decode()}, sent.append)
    engine._emit_kept({'text': 'はい。', 'spoken': 'はい。'})
    assert [m['pause_s'] for m in sent if m['type'] == 'clause'] == [0.35]


@pytest.mark.parametrize('gate', [True, False])
def test_mic_reaches_the_atd_during_the_pause_between_clauses(gate):
    atd = FakeAtd([])
    engine = OP.DuplexEngine(atd, FakeSession(), FakeSynth(), lambda m: None,
                             mic_gate_while_playing=gate)
    engine.set_playing(True, pause=True)
    engine.feed_mic(chunk(1))
    assert engine.echo_dropped == 0 and engine.chunk == 1
    engine.set_playing(True)                    # 次の文節の声が始まったら従来どおり
    engine.feed_mic(chunk(1))
    assert engine.echo_dropped == (len(chunk(1)) if gate else 0)


# ---- 性質 (b): 選ぶ候補は token の切れ方で変わらない ----

def stream(pieces, hold):
    """token ごとに届いた文を、セッションと同じ手順で文節にする。"""
    buf, out = '', []
    for piece in pieces:
        clauses, buf = OP.split_clauses(buf + piece, hold=hold)
        out += clauses
    return out + ([buf.strip()] if buf.strip() else [])


def splits(text):
    """text の区切り方を全部作る。"""
    for bits in range(2 ** (len(text) - 1)):
        parts, start = [], 0
        for index in range(1, len(text)):
            if bits >> (index - 1) & 1:
                parts.append(text[start:index])
                start = index
        yield parts + [text[start:]]


@pytest.mark.parametrize('text', [
    'はぁ！！？', 'はぁ！？何よ。', 'へぇ。？', 'えっ、！？そう', 'はぁ！…？', 'ふふっ!!そうね。', 'はぁ。\n？'])
def test_interjection_choice_does_not_depend_on_token_boundaries(text):
    bank = InterjectionBank.load(ROOT / 'interjections.toml')
    whole = stream([text], bank.has_word)
    for parts in splits(text):
        got = stream(parts, bank.has_word)
        assert got[0] == whole[0], parts
        assert bank.find(got[0]) is bank.find(whole[0]), parts


def test_ordinary_clauses_are_not_held():
    bank = InterjectionBank.load(ROOT / 'interjections.toml')
    assert OP.split_clauses('そうよ。', hold=bank.has_word) == (['そうよ。'], '')
    assert OP.split_clauses('そうよ。はぁ！', hold=bank.has_word) == (['そうよ。'], 'はぁ！')
    assert OP.split_clauses('はぁ！', flush=True, hold=bank.has_word) == (['はぁ！'], '')


def test_magnitude_session_waits_for_the_rest_of_the_marks(tmp_path):
    from test_magnitude_session import build
    clauses = []
    session = build(tmp_path, on_clause=clauses.append)
    bank = InterjectionBank.load(ROOT / 'interjections.toml')
    session.hold_clause = bank.has_word
    texts = {1: 'はぁ', 2: '！！', 3: '？', 4: '何よ。'}
    session.tok = type('Tok', (), {'decode': lambda self, ids, **_: texts[ids[0]]})()
    session.generating = True
    session._round_stopped = True
    session._maybe_start_round = lambda: None
    for token in texts:
        session._accept(token)
    assert clauses == ['はぁ！！？', '何よ。']


# ---- 性質 (c): 取り消した後に音声は出ない ----

@pytest.mark.parametrize('spoken', ['ふふっ！', 'そうよ。'])
@pytest.mark.parametrize('one', [True, False])
def test_nothing_is_delivered_after_cancel_returns(monkeypatch, spoken, one):
    """取り出した後・送出の直前で止めて取り消す（事前生成とその場の合成の両方）。"""
    bank = InterjectionBank([entry()])
    bank.add(bank.entries[0], 'n1', wav_bytes(0.2, 48000))
    synth, _, out = make_synth(monkeypatch, bank, pause_sentence_s=0.35)
    reached, resume, pad = threading.Event(), threading.Event(), OP.pad_wav

    def slow_pad(wav, seconds):
        reached.set()
        assert resume.wait(5)
        return pad(wav, seconds)

    monkeypatch.setattr(OP, 'pad_wav', slow_pad)
    synth.thread.start()
    serial = synth.commit(spoken, spoken)
    assert reached.wait(5)
    if one:
        synth.cancel_jobs([serial])
    else:
        synth.cancel()
    resume.set()
    synth.q.join()
    synth.stop = True
    synth.thread.join(timeout=2)
    assert out == []


def test_cancel_waits_for_a_delivery_in_progress(monkeypatch):
    """送出中に取り消したら、送り終えてから戻る（後に送る割り込み通知を追い越さない）。"""
    synth, _, _ = make_synth(monkeypatch)
    order, inside, resume = [], threading.Event(), threading.Event()

    def deliver(message):
        inside.set()
        assert resume.wait(5)
        order.append('clause')

    synth.on_message = deliver
    synth.thread.start()
    synth.commit('そうよ。', 'そうよ。')
    assert inside.wait(5)
    canceller = threading.Thread(target=lambda: (synth.cancel(), order.append('interrupt')))
    canceller.start()
    time.sleep(0.05)
    assert order == []
    resume.set()
    canceller.join(timeout=5)
    synth.stop = True
    synth.thread.join(timeout=2)
    assert order == ['clause', 'interrupt']


@pytest.mark.parametrize('case', ['model', 'generated', 'idle', 'text'])
def test_interrupt_is_announced_after_the_synthesis_is_cancelled(case):
    order = []
    synth = FakeSynth()
    synth.cancel = lambda: order.append('cancel')
    session = FakeSession(tokens=50 if case == 'model' else 1)
    atd = FakeAtd([OP.TAKEN, None, None, None, OP.END])
    engine = OP.DuplexEngine(atd, session, synth, lambda m: order.append(m['type']),
                             tick_samples=320, ack_enabled=False)
    engine.feed_mic(chunk(9))
    engine.set_playing(True)
    if case == 'generated':
        engine.mode, engine.generation_done = 'model', True
    elif case == 'idle':
        engine.idle_after_reply = True
    order.clear()
    if case == 'text':
        engine.submit_text('こんにちは')
    else:
        atd.events = [OP.TAKEN]
        engine.feed_mic(chunk(1))
    assert 'interrupt' in order
    assert order.index('cancel') < order.index('interrupt')


# ---- 起動時間: キャッシュと、裏での生成 ----

def drain(synth):
    synth._queue_interjections()
    synth.clip_thread.start()
    synth.clip_thread.join(timeout=5)
    assert not synth.clip_queue


def cached_synth(monkeypatch, tmp_path, **options):
    bank = InterjectionBank([entry()])
    synth, asked, _ = make_synth(monkeypatch, bank, clip_cache=ClipCache(tmp_path / 'cache'), **options)
    drain(synth)
    assert [candidate for candidate, _ in bank.wavs['ふふっ']] == ['n1', 'n2']
    return synth, asked


def test_second_start_reads_the_cache_without_synthesis(monkeypatch, tmp_path):
    synth, asked = cached_synth(monkeypatch, tmp_path)
    assert len(asked) == 2 and synth.clip_stats == {'cached': 0, 'made': 2, 'failed': 0}
    synth, asked = cached_synth(monkeypatch, tmp_path)
    assert asked == [] and synth.clip_stats == {'cached': 2, 'made': 0, 'failed': 0}


@pytest.mark.parametrize('changed', [
    {'seed': 7}, {'steps': 9}, {'instructions': '低い声で'}, {'tag_prefix': '[shy]'},
    {'wrap_tag': 'soft'}, {'codec_decoder': 'full'}, {'device': 'cpu'}])
def test_changed_voice_settings_are_made_again(monkeypatch, tmp_path, changed):
    cached_synth(monkeypatch, tmp_path)
    _, asked = cached_synth(monkeypatch, tmp_path, **changed)
    assert len(asked) == 2


def test_replaced_reference_and_broken_files_are_made_again(monkeypatch, tmp_path):
    voice = tmp_path / 'voice.gguf'
    voice.write_bytes(b'one')
    cached_synth(monkeypatch, tmp_path, reference=str(voice))
    voice.write_bytes(b'two')
    _, asked = cached_synth(monkeypatch, tmp_path, reference=str(voice))
    assert len(asked) == 2
    for path in (tmp_path / 'cache').glob('*.wav'):
        path.write_bytes(path.read_bytes()[:-100])
    _, asked = cached_synth(monkeypatch, tmp_path, reference=str(voice))
    assert len(asked) == 2


def test_start_does_not_wait_and_a_reply_is_synthesized_meanwhile(monkeypatch):
    bank = InterjectionBank([entry()])
    synth, asked, out = make_synth(monkeypatch, bank)
    synth.may_prepare = lambda: False           # 会話中は裏の生成を進めない
    synth._queue_interjections()
    synth.clip_thread.start()
    run(synth, ('ふふっ。', 'ふふっ。'))
    assert asked == [('ふふっ。', None, None)] and len(out) == 1
    assert len(synth.clip_queue) == 2 and bank.wavs == {}


class Voice:
    """worker のプロセス。感嘆語の合成は、止められるまで終わらない（実物も途中で打ち切れない）。"""

    def __init__(self, order):
        self.order, self.lines = order, queue.Queue()
        self.stdin = self.stdout = self.stderr = self

    def flush(self):
        pass

    def poll(self):
        return None

    def read(self):
        return b''

    def write(self, data):
        message = json.loads(data)
        self.order.append((message['type'], message.get('id')))
        if message['type'] == 'synthesize' and message['id'].startswith('c'):
            for reply in ({'type': 'chunk', 'pcm': base64.b64encode(b'\0\1' * 480).decode()},
                          {'type': 'end'}):
                self.lines.put(json.dumps({**reply, 'id': message['id']}).encode() + b'\n')

    def readline(self):
        return self.lines.get(timeout=5)

    def kill(self):
        self.order.append(('kill', None))
        self.lines.put(b'')

    def wait(self, timeout=None):
        return 0


def wait_for(condition):
    deadline = time.monotonic() + 5
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.002)
    assert condition()


def preparing_synth(monkeypatch, starting=False):
    """返答用の worker と、感嘆語の 1 つ目を作っている（starting なら起動中の）worker。"""
    made, reply, out = [], [], []
    synth = OP.ClauseSynthesizer(
        'x', 'y', backend='irodori-cpu', on_message=out.append, tag_prefix='[shy]', wrap_tag='soft',
        interjections=InterjectionBank([entry(use=['n1'])]))
    synth.worker = Voice(reply)

    def launch(self):
        self.worker = Voice(made)
        made.append(('launch', self._tts_text('a')))
        if not starting:
            self.worker.lines.put(b'{"type": "ready", "model": {}}\n')

    monkeypatch.setattr(OP.ClauseSynthesizer, '_launch', launch)
    synth._queue_interjections()
    synth.thread.start()
    synth.clip_thread.start()
    wait_for(lambda: synth.clip_worker is not None if starting else ('synthesize', 'bank_0_n1') in made)
    return synth, made, reply, out


def finish(synth):
    synth.stop = True
    synth.thread.join(timeout=2)
    synth.clip_thread.join(timeout=2)
    assert not synth.clip_thread.is_alive()


@pytest.mark.parametrize('starting', [True, False])
def test_reply_does_not_wait_for_background_preparation(monkeypatch, starting):
    """裏の生成が終わらなくても返答は合成される。裏の worker は、返答を頼む前に止まる。"""
    synth, made, reply, out = preparing_synth(monkeypatch, starting)
    assert made[0] == ('launch', synth._tts_text('a'))      # 返答と同じ話し方で作る
    assert not synth.busy                       # 裏の生成を「返答の残り」と数えない
    synth.may_prepare = lambda: False
    put = synth.q.put
    synth.q.put = lambda item: (reply.append(('killed', ('kill', None) in made)), put(item))
    synth.commit('そうよ。', 'そうよ。')
    synth.q.join()
    assert [m['spoken'] for m in out] == ['そうよ。']
    assert reply == [('killed', True), ('synthesize', 'c1_0')]      # 裏の依頼は混ざらない
    finish(synth)
    assert len(synth.clip_queue) == 1 and synth.clip_stats['failed'] == 0     # 後でやり直す


def test_background_preparation_stops_when_the_user_starts_and_resumes_later(monkeypatch):
    synth, made, _, _ = preparing_synth(monkeypatch)
    allowed = [False]
    synth.may_prepare = lambda: allowed[0]      # 話しかけられた。返答の合成はまだ無い。
    wait_for(lambda: ('kill', None) in made)
    wait_for(lambda: synth.clip_worker is None)
    assert [kind for kind, _ in made].count('launch') == 1
    allowed[0] = True
    wait_for(lambda: made.count(('synthesize', 'bank_0_n1')) == 2)
    synth.close()
    finish(synth)
    assert synth.clip_worker is None
