"""Speaker matching boundaries and normal re-analysis integration."""
import pytest
from test_reanalysis import case, save, decision, rows, page
from test_upload import platform
from test_processing import browser
from voiceprint.reanalysis import match_speakers
from voiceprint.segment_labeling import rename_speaker
from voiceprint.storage import connect


@pytest.mark.parametrize('end,expected', [(2.999, {}), (3, {1: 2}), (5, {1: 2}), (5.001, {1: 2})])
def test_three_seconds(end, expected):
    assert match_speakers([(1, 0, end)], [(2, 0, end)]) == expected


@pytest.mark.parametrize('end,expected', [(4.999, {}), (5, {}), (5.001, {1: 2})])
def test_strict_half(end, expected):
    assert match_speakers([(1, 0, 10)], [(2, 0, end)]) == expected


@pytest.mark.parametrize('second,expected', [(9, {}), (9.001, {}), (8.999, {1: 2})])
def test_ten_percent(second, expected):
    assert match_speakers([(1, 0, 10)], [(2, 0, 10), (3, 0, second)]) == expected


def test_greedy_one_to_one_and_interval_union():
    assert match_speakers([(1, 0, 10), (2, 0, 8)], [(3, 0, 10), (3, 0, 10)]) == {1: 3}
    assert match_speakers([(1, 0, 10)], [(2, 0, 5), (3, 5, 10)]) == {}


def test_name_history_and_decision_follow_twice(case):
    _, data, recording, speaker, _, segment = case
    rename_speaker(data, recording, speaker, '主讲嘉宾')
    decision(case, segment, 'confirm', speaker)
    for _ in range(2):
        save(case, [(0, 12)])
        current = rows(case)[0]
        with connect(data) as db:
            assert db.execute('SELECT display_name FROM speakers WHERE id=?', (current['speaker_id'],)).fetchone()[0] == '主讲嘉宾'
            assert {r[0] for r in db.execute('SELECT speaker_id FROM segment_attributions')} == {current['speaker_id']}
            assert db.execute('SELECT speaker_id FROM speaker_rename_history').fetchone()[0] == current['speaker_id']
            assert not db.execute('PRAGMA foreign_key_check').fetchall()
        assert current['target'] == current['speaker_id']
        assert '改名未能沿用' not in page(case)


def test_uncarried_note_persists_and_dismisses(case):
    _, data, recording, speaker, _, segment = case
    rename_speaker(data, recording, speaker, '采访嘉宾')
    decision(case, segment, 'confirm', speaker)
    save(case, [(20, 30)])
    client = browser(case[0])
    for _ in range(2):
        assert '改名未能沿用：采访嘉宾' in client.get(f'/recordings/{recording}').text
    with connect(data) as db:
        note = db.execute('SELECT id FROM rename_carry_notes').fetchone()[0]
        names = [r[0] for r in db.execute('SELECT display_name FROM speakers WHERE label>=0')]
        assert all('（2）' not in (name or '') for name in names)
        assert db.execute('SELECT new_name FROM speaker_rename_history').fetchone()[0] == '采访嘉宾'
    path = f'/recordings/{recording}/rename-carry-notes/{note}/dismiss'
    assert client.post(path).status_code == 400
    assert client.post(path, data={'csrf': 'test-csrf'}).status_code == 303
    assert '改名未能沿用：采访嘉宾' not in client.get(f'/recordings/{recording}').text


def test_swapped_labels_and_unmatched_default_name(case):
    from voiceprint.worker import Worker
    _, data, recording, first, second, _ = case
    with connect(data) as db:
        db.execute("INSERT INTO segments(recording_id,speaker_id,start,end,text,overlap) VALUES (?,?,12,24,'乙',0)", (recording, second))
        row = db.execute('SELECT * FROM recordings WHERE id=?', (recording,)).fetchone()
    rename_speaker(data, recording, first, '甲')
    rename_speaker(data, recording, second, '乙')
    Worker(data).save_transcript(row, [dict(start=0,end=12,speaker=1,text='甲',overlap=False,quality_score=.8),
                                     dict(start=12,end=24,speaker=0,text='乙',overlap=False,quality_score=.8)],
                                dict(quality_score=.8,speech_ratio=.8,noise_floor_dbfs=-40))
    with connect(data) as db:
        assert [tuple(r) for r in db.execute('SELECT label,display_name FROM speakers ORDER BY label')] == [(0,'乙'),(1,'甲')]


def test_hidden_default_target_does_not_reserve_visible_name(case):
    decision(case, case[5], 'confirm', case[3])
    save(case, [(20, 30)])
    assert '说话人 1（2）' not in page(case)
    with connect(case[1]) as db:
        # Hidden default targets retain a numeric identity, with localized display.
        from voiceprint.speaker_names import speaker_name
        row = db.execute('SELECT display_name,default_number,label FROM speakers WHERE id=?', (case[3],)).fetchone()
        assert row['display_name'] is None and row['default_number'] == 1
        assert speaker_name(*row, lang='zh') == '说话人 1'
        assert speaker_name(*row, lang='en') == 'Speaker 1'


def test_unmatched_rename_archive_survives_speaker_deletion(case):
    rename_speaker(case[1], case[2], case[3], '历史嘉宾')
    save(case, [(20,30)])
    with connect(case[1]) as db:
        assert not db.execute('SELECT 1 FROM speakers WHERE id=?', (case[3],)).fetchone()
        assert db.execute('SELECT old_name,new_name FROM speaker_rename_archive').fetchone()[:] == ('说话人 1','历史嘉宾')
        assert db.execute('SELECT name FROM rename_carry_notes').fetchone()[0] == '历史嘉宾'


def test_overlapping_spans_count_once():
    assert match_speakers([(1, 0, 6), (1, 4, 10)], [(2, 0, 5.1)]) == {1: 2}
