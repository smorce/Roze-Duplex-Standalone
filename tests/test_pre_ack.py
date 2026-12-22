"""確定前（END の猶予中）の相づちのテスト。本文の確定時期は変えず、相づちだけ先に送る。"""
import io
import json

import pytest

import duplex_engine as OP
from test_duplex_engine import FakeAtd, FakeSession, FakeSynth, chunk, wav_bytes


def build(events, *, tokens=1, every=2, min_chunks=4, enabled=True, grace_chunks=4):
    sent = []
    atd = FakeAtd(events)
    session = FakeSession(tokens=tokens)
    synth = FakeSynth()
    synth.pre_ack_wavs = [('うん。', wav_bytes(0.4, 48000)), ('ええ。', wav_bytes(0.4, 48000))]
    engine = OP.DuplexEngine(atd, session, synth, sent.append, grace_chunks=grace_chunks,
                             tick_samples=320, pre_ack_enabled=enabled,
                             pre_ack_min_chunks=min_chunks, pre_ack_every=every)
    return engine, atd, session, synth, sent


def pre_acks(sent):
    return [m for m in sent if m.get('type') == 'clause' and m.get('pre_ack')]


def utterance(n_speech=4):
    """TAKEN から n_speech chunk 話して END。"""
    return [OP.TAKEN] + [None] * (n_speech - 1) + [OP.END]


def test_pre_ack_is_sent_at_end_before_the_turn_is_committed():
    engine, atd, session, _, sent = build(utterance(4))
    engine.feed_mic(chunk(5))                   # chunk 4 が END
    acks = pre_acks(sent)
    assert [a['spoken'] for a in acks] == ['うん。']
    assert 'finalize_user' not in session.events  # 確定はまだ（猶予中）
    assert 'ack_sent' in engine.trace.marks


def test_commit_timing_is_unchanged_by_the_pre_ack():
    """相づちあり・なしで、確定する chunk が同じであること（本文の開始時期を変えない）。"""
    commits = {}
    for enabled in (True, False):
        engine, atd, session, _, sent = build(utterance(4), enabled=enabled)
        for index in range(12):
            engine.feed_mic(chunk(1))
            if 'finalize_user' in session.events:
                commits[enabled] = index
                break
    assert commits[True] == commits[False] == 8   # END(4) + grace 4


def test_short_utterance_gets_no_pre_ack():
    """誤 EAGER が集中する発話頭（4 chunk 未満）では出さない。"""
    engine, atd, session, _, sent = build(utterance(2))
    engine.feed_mic(chunk(8))
    assert pre_acks(sent) == []
    assert 'finalize_user' in session.events


def test_pre_ack_is_sent_at_most_once_per_turn():
    """猶予中の再開で END が出直しても、同じターンでは 2 回目を出さない。"""
    engine, atd, session, _, sent = build(utterance(4) + [OP.RESUMED, None, None, OP.END])
    engine.feed_mic(chunk(14))
    assert len(pre_acks(sent)) == 1
    assert engine.policy.grace_cancelled == 1


def test_pre_ack_is_not_sent_every_turn():
    """pre_ack_every=2 なら 2 ターンに 1 回まで（毎ターン固定のフィラーにしない）。"""
    engine, atd, session, _, sent = build(utterance(4), tokens=1, every=2)
    counts = []
    for _turn in range(4):
        atd.events = utterance(4)
        engine.feed_mic(chunk(9))               # END + 猶予で確定し、短い返答を出し終える
        engine.set_playing(True)
        engine.set_playing(False)
        assert engine.mode == 'idle'
        counts.append(len(pre_acks(sent)))
    assert counts == [1, 1, 2, 2]
    assert session.events.count('finalize_user') == 4


def test_pre_ack_longer_than_the_grace_budget_is_not_used():
    """本文より先に鳴り終わらない長さ（grace 1.28s − 余裕 0.35s 超）の相づちは使わない。"""
    engine, atd, session, synth, sent = build(utterance(4))
    synth.pre_ack_wavs = [('うんうん、そうなのね。', wav_bytes(1.0, 48000))]
    engine.feed_mic(chunk(9))
    assert pre_acks(sent) == []
    assert 'finalize_user' in session.events


def test_pre_ack_is_off_by_default_and_not_sent_while_collecting_a_correction():
    engine, atd, session, _, sent = build(utterance(4), enabled=False)
    engine.feed_mic(chunk(9))
    assert pre_acks(sent) == []
    engine, atd, session, _, sent = build([], tokens=50)
    engine.collecting = True
    engine.mode = 'model'
    atd.events = [None] * 4 + [OP.END]
    engine.feed_mic(chunk(5))
    assert pre_acks(sent) == []


def test_pre_ack_does_not_touch_the_correction_ack_state():
    """確定前の相づちは割り込み用の ack_playing を立てない（訂正の許可リスト判定に影響しない）。"""
    engine, atd, session, _, sent = build(utterance(4))
    engine.feed_mic(chunk(5))
    engine.set_playing(True)
    engine.set_playing(False)
    assert engine.ack_playing is False
    assert engine.ack_dropped == 0 and engine.ack_kept == 0


def test_synth_prepares_pre_ack_phrases_at_startup():
    import unittest.mock
    synth = OP.ClauseSynthesizer('irodori-cpu', 'm', backend='irodori-cpu',
                                 ack_phrases=['ん？'], pre_ack_phrases=['うん。', 'ええ。'])
    child = type('Child', (), {})()
    child.stdout = io.BytesIO(json.dumps({'type': 'ready', 'model': {}}).encode() + b'\n')
    child.stderr = io.BytesIO()
    with unittest.mock.patch('subprocess.Popen', return_value=child), \
            unittest.mock.patch.object(synth, '_synthesize', return_value=(wav_bytes(), {})), \
            unittest.mock.patch.object(synth.thread, 'start'):
        synth.start()
    assert [text for text, _ in synth.pre_ack_wavs] == ['うん。', 'ええ。']
    assert [text for text, _ in synth.ack_wavs] == ['ん？']
    assert abs(OP._wav_seconds(wav_bytes(0.4, 48000)) - 0.4) < 1e-6


def start_main(monkeypatch, tmp_path, setting):
    """main() を模擬の worker・モデルで起動し、接続受付までに合成した (id, 文) を返す。"""
    (tmp_path / 'worker').write_text('')
    config = tmp_path / 'config.toml'
    config.write_text(
        '[duplex]\nllm = "transformers"\natd_dir = "."\ngemma_dir = "."\nmtp_enabled = false\n'
        'tts_binary = "worker"\nspeech_binary = "worker"\nasr_model = ""\n'
        'ack_phrases = ["ん？", "あら？"]\npre_ack_phrases = ["うん。", "ええ。"]\n' + setting,
        encoding='utf-8')
    synthesized, at_serve = [], []

    def synthesize(self, req_id, text, epoch):
        synthesized.append((req_id, text))
        return wav_bytes(0.4, 48000), {}

    class Server:
        def __init__(self, *args):
            pass

        def serve_forever(self):
            at_serve.extend(synthesized)

    child = type('Child', (), {})()
    child.stdout = io.BytesIO(json.dumps({'type': 'ready', 'model': {}}).encode() + b'\n')
    child.stderr = io.BytesIO()
    for name in ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE', 'HF_DATASETS_OFFLINE',
                 'HF_HUB_DISABLE_IMPLICIT_TOKEN'):
        monkeypatch.setenv(name, '1')           # main() が書き換えるので、終了時に戻す
    monkeypatch.setattr('sys.argv', ['duplex_engine.py', '--config', str(config)])
    monkeypatch.setattr(OP, 'check_free_vram', lambda _gib: None)
    monkeypatch.setattr(OP, 'AtdSession', lambda *_a, **_k: FakeAtd([]))
    monkeypatch.setattr(OP, 'GemmaSession', lambda *_a, **_k: FakeSession())
    monkeypatch.setattr(OP, 'EngineServer', Server)
    monkeypatch.setattr(OP.subprocess, 'Popen', lambda *_a, **_k: child)
    monkeypatch.setattr(OP.ClauseSynthesizer, '_synthesize', synthesize)
    monkeypatch.setattr(OP.ClauseSynthesizer, '_synth_loop', lambda self: None)
    monkeypatch.setattr(OP.ClauseSynthesizer, 'close', lambda self: None)
    OP.main()
    return at_serve


@pytest.mark.parametrize('setting', ['', 'pre_ack_enabled = false\n'])
def test_startup_does_not_synthesize_pre_acks_when_disabled(monkeypatch, tmp_path, setting):
    """off（既定）の起動で合成するのは、従来どおり割り込み用の相づちだけ。"""
    assert start_main(monkeypatch, tmp_path, setting) == [('ack_0', 'ん？'), ('ack_1', 'あら？')]


def test_startup_synthesizes_pre_acks_when_enabled(monkeypatch, tmp_path):
    assert start_main(monkeypatch, tmp_path, 'pre_ack_enabled = true\n') == [
        ('ack_0', 'ん？'), ('ack_1', 'あら？'), ('pre_ack_0', 'うん。'), ('pre_ack_1', 'ええ。')]
