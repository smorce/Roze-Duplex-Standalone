from tools.file_gate import Recorder


def test_chat_event_kind_does_not_collide_with_recorder_kind(capsys):
    recorder = Recorder()
    recorder.add('chat', role='user', kind='turn', text='もしもし。')
    assert recorder.events[0]['kind'] == 'chat'
    assert recorder.events[0]['event_kind'] == 'turn'
    assert recorder.events[0]['text'] == 'もしもし。'
