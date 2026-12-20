import json
import re

import pytest

from test_processing import browser
from test_segment_labeling import decide
from voiceprint.app import create_app
from voiceprint.storage import connect


# Explicit synthetic test candidate, pending the owner's decision.
CANDIDATE_DELTA = 0.25
BANNER = '本录音多数片段需确认，可能因音质较差或说话人较多'


def seed_confirmation_recordings(data):
    with connect(data) as db:
        db.executemany("""INSERT INTO recordings
            (id,content_hash,filename,title,uploaded_at,duration,status,original_path,noise_profile)
            VALUES (?,?,'meeting.wav',?,'2026-12-19',40,'ready','originals/meeting.wav',?)""",
            [(1, 'meeting', '项目沟通会', '{"quality_score":0.8,"speech_ratio":1}'),
             (2, 'solo', '语音备忘', '{"quality_score":0.4,"speech_ratio":0.3}')])
        db.executemany('''INSERT INTO speakers
            (id,recording_id,label,clean_speech_seconds) VALUES (?,?,?,?)''',
            [(1, 1, 0, 9), (2, 1, 1, 10), (3, 1, 2, 10), (4, 1, 3, 2.9), (5, 2, 0, 2.9)])
        db.executemany('''INSERT INTO segments
            (id,recording_id,speaker_id,start,end,text,overlap,quality_score)
            VALUES (?,?,?,?,?,?,?,0.8)''', [
                (1, 1, 1, 0, 1, '先确认本周的交付范围。', 0),
                (2, 1, 1, 1, 1.5, '好。', 0),
                (3, 1, 1, 1.5, 10, '接口文档确定后，我们就可以开始联调。', 1),
                (4, 1, 2, 10, 13, '我来准备演示稿。', 0),
                (5, 1, 2, 13, 20, '周四上午把演示稿发给大家。', 0),
                (6, 1, 3, 20, 24, '测试范围需要再确认一下。', 0),
                (7, 1, 3, 24, 30, '这周先核对关键流程。', 0),
                (8, 1, 4, 30, 40, '下次会议再一起看验收结果。', 0),
                (9, 2, 5, 0, 4, '记一下明天要跟进的事项。', 0),
            ])
        # Deliberately store one unsorted candidate list to exercise display ordering.
        candidates = [{'speaker': 0, 'similarity': 0.72}, {'speaker': 2, 'similarity': 0.85},
                      {'speaker': 3, 'similarity': 0.21}, {'speaker': 1, 'similarity': 0.45}]
        db.executemany('''INSERT INTO segment_margin
            (segment_id,margin,candidates,comparison_status,has_comparison_speaker)
            VALUES (?,?,?,'available',1)''',
            [(1, -0.13, json.dumps(candidates)), (2, CANDIDATE_DELTA, '[]'), (3, 0.6, '[]'),
             (4, 0.1, '[]'), (5, 0.6, '[]'), (6, 0.1, '[]'), (8, 0.6, '[]')])


@pytest.fixture
def confirmation_data(tmp_path, monkeypatch):
    monkeypatch.delenv('VOICEPRINT_LIBRARY_FEATURES')
    data = tmp_path / 'confirmation'
    create_app(data)
    seed_confirmation_recordings(data)
    return data


def client_with_candidate(data):
    (data / 'settings.json').write_text(json.dumps({'margin_delta': CANDIDATE_DELTA}))
    return browser(create_app(data))


def assert_marks(client, recording, expected):
    page = client.get(f'/recordings/{recording}')
    assert page.status_code == 200
    marked = re.findall(r'id="segment-(\d+)"[^>]*data-review="yes"', page.text)
    assert [int(segment_id) for segment_id in marked] == expected
    count = len(expected)
    assert page.text.count('class="review-mark"') == count
    assert f'class="confirmation-count">{count} 段需确认' in page.text
    listing = client.get('/').text.split(f'id="recording-{recording}"', 1)[1].split('</a>', 1)[0]  # workspace list rows are links, not table rows
    if count:
        assert f'class="confirmation-count">{count} 段需确认' in listing
    else:
        assert '确认' not in listing
        assert '已分析' in listing
    assert '<option value="review">仅需确认</option>' in page.text
    return page.text


def test_candidate_delta_counts_tiers_and_ranked_evidence(confirmation_data):
    page = assert_marks(client_with_candidate(confirmation_data), 1, [1, 4, 6, 8])
    table = page.split('class="people-overview', 1)[1].split('</section>', 1)[0]
    assert re.findall(r'class="stability-tier"[^>]*>([^<]+)', table) == [
        '稳定', '需留意', '不稳定', '语音过少']
    assert '声纹分' not in table and '0.720' not in table and '区分度' not in table
    assert '重叠语音' in page
    matches = page.split('class="segment-matches"', 1)[1].split('</details>', 1)[0]
    assert re.findall(r'<li>(说话人 \d) <span>相似度 ([\d.]+)', matches) == [
        ('说话人 3', '0.850'), ('说话人 1', '0.720'), ('说话人 2', '0.450'), ('说话人 4', '0.210')]
    assert '区分度 -0.130' in matches
    assert BANNER not in page


@pytest.mark.parametrize('action', ['confirm', 'select', 'create', 'unidentified'])
def test_decision_clears_and_restore_recovers_system_mark(confirmation_data, action):
    client = client_with_candidate(confirmation_data)
    fields = {'select': {'speaker_id': 2}, 'create': {'name': '项目协调人'}}
    assert decide(client, 1, action, **fields.get(action, {})).status_code == 303
    page = assert_marks(client, 1, [4, 6, 8])
    assert ('title="已确认"' in page) == (action == 'confirm')
    assert decide(client, 1, 'restore').status_code == 303
    assert_marks(client, 1, [1, 4, 6, 8])
    # Restore also preserves the system's unflagged state.
    assert decide(client, 2, 'confirm').status_code == 303
    assert decide(client, 2, 'restore').status_code == 303
    assert_marks(client, 1, [1, 4, 6, 8])


def test_unset_delta_only_uses_clean_speech_and_single_speaker_notice(confirmation_data):
    client = browser(create_app(confirmation_data))
    page = assert_marks(client, 1, [8])
    assert '门槛' not in page and 'δ' not in page and '区分度 -0.130' in page
    solo = assert_marks(client, 2, [9])
    assert '仅一位说话人，无可比较对象' in solo and BANNER in solo
    assert decide(client, 9, 'confirm').status_code == 303
    assert BANNER not in assert_marks(client, 2, [])


def test_exactly_three_clean_seconds_does_not_flag_a_single_speaker(confirmation_data):
    client = client_with_candidate(confirmation_data)
    with connect(confirmation_data) as db:
        db.execute('UPDATE speakers SET clean_speech_seconds=3 WHERE id=5')
    page = assert_marks(client, 2, [])
    assert '仅一位说话人，无可比较对象' in page
    assert 'class="stability-tier" data-tier="稳定"' in page


@pytest.mark.parametrize('end,show_banner', [(36, False), (38, False), (38.01, True)])
def test_banner_uses_flagged_speaking_time(confirmation_data, end, show_banner):
    client = client_with_candidate(confirmation_data)
    with connect(confirmation_data) as db:
        # Set up 16 clear seconds and vary the flagged total around 16 seconds.
        db.execute('UPDATE segments SET end=? WHERE id=8', (end,))
        db.execute('UPDATE segments SET end=14 WHERE id=5')
    page = assert_marks(client, 1, [1, 4, 6, 8])
    assert (BANNER in page) == show_banner


def test_segment_quality_details_without_delta(confirmation_data):
    with connect(confirmation_data) as db:
        db.execute('UPDATE recordings SET overlap_intervals=? WHERE id=1',
                   (json.dumps([[1.7, 2.0], [1.8, 2.2], [8.0, 12.0]]),))
        db.execute('UPDATE segments SET quality_score=NULL WHERE id=2')
    client = browser(create_app(confirmation_data))
    page = client.get('/recordings/1')
    assert page.status_code == 200
    details = re.search(r'id="segment-3".*?(?=</li>\s*<li id="segment-4")', page.text, re.S)[0]
    assert '片段音质' in details
    assert '质量分 0.80 / 1' in details
    assert '重叠 2.50 秒' in details
    assert '质量分 暂无' in page.text
    # An old recording without interval evidence must not invent overlap seconds.
    with connect(confirmation_data) as db:
        db.execute('UPDATE recordings SET overlap_intervals=NULL WHERE id=1')
    assert '重叠时长暂无' in client.get('/recordings/1').text


def test_people_avatar_and_row_filter_targets(confirmation_data):
    with connect(confirmation_data) as db:
        db.execute("UPDATE speakers SET display_name='主持人' WHERE id=1")
    page = browser(create_app(confirmation_data)).get('/recordings/1')
    assert page.status_code == 200
    assert 'data-person="s1"' in page.text
    assert 'aria-label="只看主持人的片段">主</button>' in page.text
    assert 'class="swatch filter-person"' in page.text
