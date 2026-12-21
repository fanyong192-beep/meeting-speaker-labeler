from datetime import datetime, timezone

from voiceprint.transcript_export import format_export
from voiceprint.storage import connect
from test_processing import browser
from test_labeling import speaker_fixture
from voiceprint.app import create_app
from test_upload import platform


def test_formatter_golden_rules():
    recording = dict(title='周会', filename='x.wav', recorded_at='2026-12-18T06:30:00+00:00',
                    uploaded_at='2026-12-18T06:30:00+00:00', duration=3725)
    speakers = [dict(id=1, display_name='李伟'), dict(id=2, display_name='王芳'),
                dict(id=3, display_name='已合并说话人')]
    segments = [
        dict(id=1, speaker_id=1, start=1, end=3, text='上午好', overlap=0, decision=None),
        dict(id=2, speaker_id=2, start=3, end=5, text='无法加入相邻发言', overlap=0,
             decision={'action': 'unidentified', 'speaker_id': None}),
        dict(id=3, speaker_id=1, start=5, end=7, text='接着说', overlap=1, decision=None),
        dict(id=4, speaker_id=1, start=7, end=9, text='继续', overlap=0, decision=None),
        dict(id=5, speaker_id=1, start=9, end=10, text='', overlap=0, decision=None),
        dict(id=6, speaker_id=1, start=10, end=12, text='人工调整归属', overlap=0,
             decision={'action': 'select', 'speaker_id': 2}),
        dict(id=7, speaker_id=3, start=12, end=14, text='', overlap=0, decision=None),
    ]
    text, filename, enabled = format_export(recording, segments, speakers,
        '2026-12-19T02:05:00+00:00', 2)
    assert text == ('周会\n'
        '录制时间：2026-12-18 14:30\u3000时长：1:02:05\u3000导出时间：2026-12-19 10:05\n'
        '说话人：李伟 0:00:06（60%）；无法识别 0:00:02（20%）；王芳 0:00:02（20%）\n'
        '导出时仍有 2 段需确认，归属可能有误\n\n'
        '[00:00:01] 李伟：上午好\n'
        '[00:00:03] 无法识别：无法加入相邻发言\n'
        '[00:00:05] 李伟：接着说继续 （含重叠语音）\n'
        '[00:00:10] 王芳：人工调整归属\n')
    assert filename == '周会_20261218_转写.txt' and enabled
    assert '分数' not in text and '模型' not in text and '稳定' not in text


def test_filename_sanitization_and_chinese_cap():
    recording = dict(title='会/议:*' + '很' * 100, filename='x',
                     recorded_at='2026-12-18T18:00:00+00:00', uploaded_at=None, duration=1)
    text, filename, _ = format_export(recording, [], [], '2026-12-19T00:00:00+00:00', 0)
    assert len(filename) <= 80
    assert filename.startswith('会_议__') and filename.endswith('_20261219_转写.txt')


def test_download_route_uses_current_attribution_and_disables_empty(platform):
    app, data = platform
    speaker, recording_id, _ = speaker_fixture(data)
    client = browser(app)
    with connect(data) as db:
        db.execute("UPDATE recordings SET title='隔离会议',recorded_at='2026-12-18T06:30:00+00:00' WHERE id=?", (recording_id,))
        db.execute("UPDATE segments SET text='合成文字' WHERE recording_id=?", (recording_id,))
        db.execute("UPDATE speakers SET display_name='合成发言人' WHERE id=?", (speaker,))
    page = client.get(f'/recordings/{recording_id}')
    assert '导出转写' in page.text
    response = client.get(f'/recordings/{recording_id}/export')
    assert response.status_code == 200
    assert response.mimetype == 'text/plain'
    assert response.data.startswith(b'\xe9\x9a\x94') and not response.data.startswith(b'\xef\xbb\xbf')
    assert b'\r\n' not in response.data and response.data.endswith(b'\n')
    assert '合成发言人'.encode() in response.data and '合成文字'.encode() in response.data
    with connect(data) as db:
        db.execute("UPDATE segments SET text='' WHERE recording_id=?", (recording_id,))
    page = client.get(f'/recordings/{recording_id}')
    button = page.text.split('导出转写', 1)[0].rsplit('<a ', 1)[-1]
    assert 'aria-disabled="true"' in button and 'href=' not in button
    assert client.get(f'/recordings/{recording_id}/export').status_code == 404


def test_legacy_decision_exports_under_system_speaker():
    recording = dict(title='旧录音', filename='x.wav', recorded_at='2026-12-18T06:30:00+00:00',
                    uploaded_at=None, duration=10)
    speakers = [dict(id=1, display_name='说话人 1')]
    segments = [dict(id=1, speaker_id=1, start=0, end=4, text='旧决定指向全局人物', overlap=0,
                     decision={'action': 'select', 'speaker_id': None, 'legacy_person_id': 7})]
    text, _, enabled = format_export(recording, segments, speakers, '2026-12-19T02:00:00+00:00', 1)
    assert enabled and '[00:00:00] 说话人 1：旧决定指向全局人物' in text
    assert '无法识别' not in text


def test_export_respects_turn_gap():
    recording = dict(title='会议', filename='x', recorded_at='2026-12-18T06:30:00+00:00', uploaded_at=None, duration=10)
    spans = [dict(speaker_id=1,start=a,end=b,text=text,overlap=False,decision=None)
             for a,b,text in [(0,1,'hello'),(1.5,2,'world'),(2.501,3,'下一轮')]]
    text, _, _ = format_export(recording, spans, [dict(id=1,display_name='甲')], '2026-12-19T00:00:00+00:00', 0)
    assert '[00:00:00] 甲：hello world\n[00:00:02] 甲：下一轮\n' in text
