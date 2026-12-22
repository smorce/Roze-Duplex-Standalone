"""Magnitude 経路の単体テスト（GPU・実 engine なしで通る範囲）。

プロンプトの組み立て、音声 span の積み方、round の後始末（巻き戻し・打ち切り）、
生成 token の文節化を、偽の transport と偽の tokenizer で確かめる。
"""
import json
import re
import struct
import threading
import urllib.error
from unittest import mock

import pytest

import magnitude_audio
from magnitude_session import AUDIO_SPAN, MagnitudeAudio, MagnitudeSession, check_magnitude_ready
from tools.magnitude_gate import judge, num_regex

TABLE = 'あいう。'   # 1 token = 1 文字。4 番目の token が文節の区切り。


class FakeTokenizer:
    """chat template と、固定表による 1 token 復号だけを行う。"""

    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=False):
        parts = ['<bos>']
        for message in messages:
            content = message['content']
            body = ''.join('<|audio|>' for _ in content) if isinstance(content, list) else content
            parts.append('<|turn>%s\n%s<turn|>\n' % (message['role'], body))
        if add_generation_prompt:
            parts.append('<|turn>model\n')
        return ''.join(parts)

    def decode(self, ids, skip_special_tokens=True):
        return ''.join(TABLE[(int(i) - 1) % len(TABLE)] for i in ids)

    def encode(self, text, add_special_tokens=False):
        return [TABLE.index(ch) + 1 for ch in text if ch in TABLE]


class FakeAudio:
    """sidecar の代わり。tick 1 回ぶんの行（12 行 × 4 次元）を返す。"""

    hidden = 4

    def __init__(self):
        self.calls = 0

    def rows(self, window, tail):
        self.calls += 1
        rows = 12
        data = struct.pack('<%df' % (rows * self.hidden), *([0.5] * (rows * self.hidden)))
        return rows, self.hidden, data, 1.0


def build(tmp_path, **kwargs):
    audio = kwargs.pop('audio', FakeAudio())
    kwargs.setdefault('live_kv', False)
    return MagnitudeSession(tmp_path, audio, tokenizer=FakeTokenizer(), **kwargs)


def test_prompt_places_one_span_per_audio_tick(tmp_path):
    session = build(tmp_path, max_tokens=8)
    session.set_prompt('システム')
    session.start_user_turn()
    session.append_audio(b'\x00\x01' * 7680)
    session.append_audio(b'\x00\x01' * 7680)
    prompt, audio = session._build()
    assert prompt.count(AUDIO_SPAN) == 2
    assert prompt.startswith('<bos><|turn>system\nシステム<turn|>\n<|turn>user\n' + AUDIO_SPAN)
    assert prompt.endswith('<turn|>\n<|turn>model\n')
    assert len(audio) == 2 and all(entry['rows'] == 12 for entry in audio)
    for entry in audio:
        with open(entry['file'], 'rb') as handle:
            assert len(handle.read()) == 12 * 4 * 4


def test_correction_adds_a_second_block_without_a_cue(tmp_path):
    session = build(tmp_path, max_tokens=8)
    session.set_prompt('システム')
    session.start_user_turn()
    session.append_audio(b'\x00\x01' * 7680)
    session.finalize_user()
    session.abort_reply()
    session.begin_correction()
    session.append_audio(b'\x00\x01' * 7680)
    session.finalize_correction()
    prompt, audio = session._build()
    # 音声は user ターンの中に 2 つ。model ターンのヘッダで終わる。
    assert prompt.count(AUDIO_SPAN) == 2
    assert prompt.endswith('<turn|>\n<|turn>model\n')
    assert len(audio) == 2


def test_draft_follows_the_model_header_and_the_queue(tmp_path):
    session = build(tmp_path, max_tokens=16)
    session.start_text_turn('こんにちは')
    session._queue = [3, 4]
    with session._state:
        session.emitted = 'あ'
    prompt, audio = session._build()
    assert prompt.endswith('<|turn>model\n' + 'あ' + 'う。')
    assert audio == []


def test_text_turn_text_reaches_the_prompt(tmp_path):
    session = build(tmp_path, max_tokens=16)
    session.start_text_turn('あなたの趣味は？')
    prompt, audio = session._build()
    assert 'あなたの趣味は？' in prompt
    assert '<|audio|>' not in prompt
    assert audio == []


def test_generate_round_emits_clauses_and_stops(tmp_path):
    session = build(tmp_path, max_tokens=16, round_tokens=4)
    clauses = []
    session.on_clause = clauses.append
    calls = []

    def fake_post(payload):
        calls.append(payload)
        return {'tokens': [1, 2, 3, 4], 'finish': 'stop', 'prefill_ms': 5.0,
                'decode_ms': 6.0, 'first_token_ms': 1.0, 'wall_ms': 12.0,
                'prompt_tokens': 10, 'cached_tokens': 0}

    session._post = fake_post
    session.start_text_turn('こんにちは')
    for _ in range(200):
        session.generate_one()
        if session.finished:
            break
        threading.Event().wait(0.005)
    assert session.finished
    assert len(calls) == 1 and calls[0]['max_tokens'] == 4
    assert session.stats()['rounds'] == 1
    assert clauses == ['あいう。']


def test_rollback_discards_the_draft_and_invalidates_the_round(tmp_path):
    session = build(tmp_path, max_tokens=16)
    session.start_text_turn('こんにちは')
    epoch = session._epoch
    session.emitted = 'あ'
    session._queue = [1, 2]
    assert session.rollback() is True
    assert session.emitted == '' and session._queue == []
    assert session._epoch == epoch + 1
    assert session.finished is False


def test_drop_draft_keeps_audio_and_reopens_the_block(tmp_path):
    session = build(tmp_path, max_tokens=16)
    session.begin_correction()
    session.append_audio(b'\x00\x01' * 7680)
    session.provisional_finalize()
    session.emitted = 'まだ'
    session._queue = [7]
    session.drop_draft()
    assert session.block_active is True
    assert session.emitted == '' and session._queue == []
    assert session.generating is False
    assert len(session.spans) == 1


def test_live_correction_defers_provisional_even_when_resubmitting(tmp_path):
    session = build(tmp_path, max_tokens=16, live_kv=True)
    session.begin_correction()           # live request が無いので投げ直し経路
    session.provisional_finalize()
    assert session.draft_base == 0
    assert session.generating is False
    assert session.block_active is True


def test_max_tokens_stops_generation(tmp_path):
    session = build(tmp_path, max_tokens=2, round_tokens=4)
    session._post = lambda payload: {'tokens': [1, 2, 3, 4], 'finish': 'length'}
    session.start_text_turn('こんにちは')
    for _ in range(200):
        session.generate_one()
        if session.finished:
            break
        threading.Event().wait(0.005)
    assert session.finished
    assert session._generated == 2


def test_finish_model_turn_moves_the_turn_to_history(tmp_path):
    session = build(tmp_path, max_tokens=8)
    session.start_text_turn('こんにちは')
    session.emitted = 'やあ'
    session.finish_model_turn()
    assert session.turns == [{'user': 'こんにちは', 'assistant': 'やあ'}]
    assert session.spans == [] and session.emitted == ''


def test_sidecar_frames_round_trip():
    payload = {'rows': 2, 'hidden': 3, 'ms': 1.5}
    frame = magnitude_audio.frame(payload)
    (length,) = struct.unpack('<I', frame[:4])
    assert json.loads(frame[4:4 + length].decode()) == payload


def test_sidecar_rows_for_mask_matches_two_downsamplings():
    assert magnitude_audio.rows_for_mask([1] * 48) == 12
    assert magnitude_audio.rows_for_mask([1] * 96) == 24
    assert magnitude_audio.rows_for_mask([1] * 480) == 120


def test_sidecar_client_reads_rows():
    class FakeStream:
        def __init__(self, data):
            self.buffer = data
            self.written = b''

        def read(self, count):
            chunk, self.buffer = self.buffer[:count], self.buffer[count:]
            return chunk

        def write(self, data):
            self.written += data

        def flush(self):
            pass

    class FakeProcess:
        returncode = None

        def poll(self):
            return None

    data = struct.pack('<4f', 1.0, 2.0, 3.0, 4.0)
    sidecar = MagnitudeAudio.__new__(MagnitudeAudio)
    sidecar.timeout = 10.0
    sidecar.proc = FakeProcess()
    sidecar.proc.stdin = FakeStream(b'')
    sidecar.proc.stdout = FakeStream(
        magnitude_audio.frame({'rows': 2, 'hidden': 2, 'ms': 3.0}) + data)
    rows, hidden, payload, ms = sidecar.rows(b'\x00\x01' * 4, b'\x00\x01' * 4)
    assert (rows, hidden, payload, ms) == (2, 2, data, 3.0)
    # 要求は json 長＋json＋窓＋tick のフレームで送っている。
    written = sidecar.proc.stdin.written
    (length,) = struct.unpack('<I', written[:4])
    assert json.loads(written[4:4 + length].decode()) == {'window': 4, 'tail': 4}
    assert written[4 + length:] == b'\x00\x01' * 8


def test_gate_judge_accepts_kanji_numbers():
    assert re.search(num_regex('5個'), '五個に変更します')
    ok, detail = judge('correction', {'replies': ['五個ね。'], 'utterances': 2, 'clears': 1}, '5個')
    assert ok and detail['found']
    ok, _ = judge('correction', {'replies': ['3個ね。'], 'utterances': 1, 'clears': 1}, '5個')
    assert not ok
    ok, _ = judge('correction', {'replies': ['五個ね。'], 'utterances': 1, 'clears': 0}, '5個')
    assert not ok                         # 次のターンへの分離を訂正の成功と混同しない
    assert judge('silence', {'replies': [], 'utterances': 0, 'clears': 0})[0]
    assert not judge('backchannel', {'replies': ['x'], 'utterances': 1, 'clears': 1})[0]


def test_magnitude_preflight_fails_clearly_without_transformers_fallback():
    error = urllib.error.URLError('connection refused')
    with mock.patch('urllib.request.urlopen', side_effect=error):
        with pytest.raises(RuntimeError) as caught:
            check_magnitude_ready('http://127.0.0.1:10101')
    message = str(caught.value)
    assert './start-magnitude.sh' in message
    assert 'transformers 経路へは自動で切り替えません' in message


def test_magnitude_preflight_checks_health():
    response = mock.MagicMock(status=200)
    response.__enter__.return_value = response
    with mock.patch('urllib.request.urlopen', return_value=response) as opened:
        check_magnitude_ready('http://127.0.0.1:10101/')
    assert opened.call_args.args[0] == 'http://127.0.0.1:10101/health'


def test_live_round_filters_tokens_from_old_context_epochs(tmp_path):
    session = build(tmp_path, max_tokens=4, live_kv=True)
    calls = []

    def fake_post(path, payload):
        calls.append((path, payload))
        if path.endswith('/start'):
            return {'id': 7}
        if path.endswith('/poll'):
            return {'next': 2, 'done': True, 'events': [
                {'tokens': [1, 2, 3], 'epochs': [0, 0, 1]},
                {'completed': True, 'usage': {'completion_tokens': 2},
                 'prompt_ns': 5_000_000, 'predicted_ns': 6_000_000, 'wall_ms': 12},
            ]}
        raise AssertionError(path)

    session._post_path = fake_post
    session.start_text_turn('こんにちは')
    for _ in range(100):
        session.generate_one()
        if session.finished:
            break
        threading.Event().wait(0.005)
    assert session.emitted == 'あい'
    assert session._live_id == 7
    assert session.stats()['rounds'] == 1


def test_live_correction_crops_then_appends_new_user_turn(tmp_path):
    session = build(tmp_path, max_tokens=8, live_kv=True)
    session.start_text_turn('こんにちは')
    session._live_id = 9
    session._live_done = False
    session._round_active = True
    session._live_sent = 0
    epoch = session._epoch
    commands = []
    session._command = commands.append
    session.begin_correction()
    session.append_audio(b'\x00\x01' * 7680)
    assert commands == [{'crop': True}]
    session.finalize_correction()
    assert commands[0] == {'crop': True}
    assert commands[1]['before'] == '<turn|>\n<|turn>user\n'
    assert commands[1]['after'] == '<turn|>\n<|turn>model\n'
    assert len(commands[1]['audio']) == 1
    assert session._live_id == 9 and session._epoch == epoch
    assert session._live_epoch == 2 and session.generating


# ---- 音声 sidecar のチャンクキャッシュ（S18） ----

@pytest.mark.parametrize('rows_total', [12, 24, 36, 48, 60, 144, 240, 1000])
def test_stream_start_keeps_the_model_chunk_phase(rows_total):
    # 窓は 1 tick から 5.76s まで育ち、その後は 5.76s で滑る。窓の先頭は
    # tick 単位（12 フレーム = 7680 サンプル）で動く。
    for base in {0, max(0, rows_total - 144) * 640}:
        # mel のフレーム f がチャンクフレーム f/4 に当たるので、開始は 4 の倍数。
        # 窓の先頭より前は読めない。助走は 2 チャンク以上。
        start_frame, mel_frame, frame_base = magnitude_audio.stream_start(rows_total, base)
        assert mel_frame % 4 == 0
        assert frame_base == mel_frame // 4
        assert mel_frame * magnitude_audio.AudioTower.HOP >= base
        if start_frame == 0:
            assert frame_base == 0
        else:
            assert start_frame - frame_base >= 2
        if rows_total <= 4 * magnitude_audio.AudioTower.CHUNK:
            assert start_frame == 0
        else:
            assert start_frame == rows_total - 4 * magnitude_audio.AudioTower.CHUNK
