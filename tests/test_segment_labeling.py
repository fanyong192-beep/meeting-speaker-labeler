import sqlite3

import pytest

from test_upload import platform
from test_processing import browser
from test_labeling import speaker_fixture, label
from test_library_features import library_dump
from voiceprint.app import create_app
from voiceprint.identification import _admit_samples
from voiceprint.library import mutate_person
from voiceprint.rescoring import rescore_next
from voiceprint.storage import connect, migrate


@pytest.fixture
def scenario(platform):
    app, data = platform
    speaker, recording, _ = speaker_fixture(data)
    other, _, _ = speaker_fixture(data, duration=13)
    client = browser(app)
    assert label(client, data, speaker, 'create', name='库内测试人物').status_code == 303
    with connect(data) as db:
        segment = db.execute('SELECT id FROM segments WHERE recording_id=?', (recording,)).fetchone()[0]
        person = db.execute('SELECT id FROM persons').fetchone()[0]
        local = db.execute('INSERT INTO speakers(recording_id,label) VALUES (?,1)', (recording,)).lastrowid
        db.execute("""UPDATE speakers SET display_name='别的录音' WHERE id=?""", (other,))
        db.execute('INSERT INTO candidates VALUES (?,?,.8,1)', (speaker, person))
        db.execute("UPDATE segments SET overlap=1 WHERE id=?", (segment,))
    return app, data, speaker, recording, segment, person, local, other


def decide(client, segment, action, **fields):
    return client.post(f'/segments/{segment}/label', data=dict(csrf='test-csrf', action=action, **fields))


def test_default_recording_decisions_leave_library_and_files_byte_identical(scenario, monkeypatch):
    _, data, speaker, recording, segment, _, local, _ = scenario
    monkeypatch.delenv('VOICEPRINT_LIBRARY_FEATURES')
    client = browser(create_app(data))
    with connect(data) as db:
        db.execute("UPDATE speakers SET attribution_status='proposed', clean_speech_seconds=0 WHERE id=?", (speaker,))
    sample_dir = data / 'voice-samples'
    pending = sample_dir / 'pending.wav'
    pending.write_bytes(b'pending deletion canary')
    with connect(data) as db:
        db.execute("INSERT INTO file_deletions VALUES (?,'voice-samples')", (str(pending.relative_to(data.parent)),))

    def samples():
        return {p.relative_to(sample_dir): p.read_bytes() for p in sample_dir.rglob('*') if p.is_file()}

    before = library_dump(data)
    old_samples = samples()
    assert len(old_samples) >= 2
    url = f'/recordings/{recording}'
    page = client.get(url).text
    assert '说话人 2' in page and '别的录音' not in page and '库内测试人物' not in page
    assert '需确认</span>' in page and 'value="confirm"' in page and '重叠语音' in page
    assert '已手动调整' not in page and 'title="已确认"' not in page
    for action, fields, mark in [
        ('select', {'speaker_id': local}, '已手动调整'),
        ('create', {'name': '发言嘉宾'}, '发言嘉宾'),
        ('unidentified', {}, '无法识别'),
        ('restore', {}, '需确认</span>'),
        ('confirm', {}, 'title="已确认"'),
    ]:
        response = decide(client, segment, action, **fields)
        assert response.status_code == 303 and response.location.endswith(f'#segment-{segment}')
        page = client.get(url).text
        assert mark in page and '声纹样本' not in page
        if action in ('select', 'create', 'unidentified'):
            assert 'value="confirm"' not in page
        if action == 'create':
            assert '<span>发言嘉宾</span>' in page and '12.0 秒 · 1 段' in page
        assert library_dump(data) == before
        assert samples() == old_samples
    assert 'value="confirm"' not in page and '已手动调整' not in page
    history = page.split('片段归属历史', 1)[1].split('</details>', 1)[0]
    actions = [history.index(text) for text in ('已确认', '恢复系统判断', '无法识别', '新建并归属', '改归属')]
    assert actions == sorted(actions)
    assert history.count('当前生效') == 1
    with connect(data) as db:
        human = db.execute("SELECT id,origin,label FROM speakers WHERE display_name='发言嘉宾'").fetchone()
        assert tuple(human)[1:] == ('human', None)
        assert [tuple(row) for row in db.execute("""SELECT recording_id,segment_id,start,end,speaker_id,action
            FROM segment_attributions ORDER BY id""")] == [
                (recording, segment, 0, 12, target, action) for target, action in
                [(local, 'select'), (human['id'], 'create'), (None, 'unidentified'),
                 (speaker, 'restore'), (speaker, 'confirm')]]


@pytest.mark.parametrize('action,fields', [
    ('bad', {}), ('select', {'speaker_id': 999}), ('create', {'name': ''}),
    ('create', {'name': ' 说话人 1 '}),
])
def test_invalid_decisions_rollback(scenario, action, fields):
    app, data, _, _, segment, _, _, _ = scenario
    assert decide(browser(app), segment, action, **fields).status_code == 422
    with connect(data) as db:
        assert db.execute('SELECT COUNT(*) FROM segment_attributions').fetchone()[0] == 0
        assert db.execute("SELECT COUNT(*) FROM speakers WHERE origin='human'").fetchone()[0] == 0


def test_recording_scope_and_http_protection(scenario, monkeypatch):
    _, data, _, _, segment, _, _, other = scenario
    monkeypatch.delenv('VOICEPRINT_LIBRARY_FEATURES')
    app = create_app(data)
    client = browser(app)
    for action in ('select', 'create', 'unidentified', 'restore', 'confirm'):
        path = f'/segments/{segment}/label'
        anonymous = app.test_client().post(path, data={'action': action})
        assert anonymous.status_code == 400  # no CSRF token
        assert client.post(path, data={'action': action}).status_code == 400
    assert decide(client, segment, 'select', speaker_id=other).status_code == 422
    assert decide(client, 999, 'restore').status_code == 422


def test_replacing_segment_preserves_decisions(scenario):
    app, data, speaker, recording, segment, _, local, _ = scenario
    client = browser(app)
    assert decide(client, segment, 'select', speaker_id=local).status_code == 303
    with connect(data) as db:
        db.execute('DELETE FROM segments WHERE id=?', (segment,))
        db.execute("INSERT INTO segments(id,recording_id,speaker_id,start,end,text,overlap) VALUES (?,?,?,0,6,'替换',0)",
                   (segment, recording, speaker))
        assert tuple(db.execute('SELECT segment_id,start,end,speaker_id FROM segment_attributions').fetchone()) == (None, 0, 12, local)
        assert not db.execute('PRAGMA foreign_key_check').fetchall()
        db.execute('DELETE FROM voice_samples')
        db.execute('DELETE FROM attributions')
    assert client.post(f'/recordings/{recording}/reprocess', data=dict(csrf='test-csrf')).status_code == 422
    assert client.post(f'/recordings/{recording}/reprocess',
                       data=dict(csrf='test-csrf', confirmed='yes')).status_code == 303
    with connect(data) as db:
        db.execute('DELETE FROM recordings WHERE id=?', (recording,))
        assert not db.execute('SELECT * FROM segment_attributions').fetchall()


def test_legacy_migration_retains_all_actions_and_snapshot(scenario):
    _, data, speaker, recording, segment, person, _, _ = scenario
    with connect(data) as db:
        db.execute('DROP TABLE segment_attributions')
        db.execute("""CREATE TABLE segment_attributions (
            id INTEGER PRIMARY KEY, segment_id INTEGER NOT NULL REFERENCES segments(id) ON DELETE CASCADE,
            person_id INTEGER REFERENCES persons(id),
            action TEXT NOT NULL CHECK(action IN ('select','create','unidentified','restore')),
            decider TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)""")
        db.executemany("INSERT INTO segment_attributions VALUES (?,?,?,?,'human','2026-01-02')",
                       [(i, segment, target, action) for i, (target, action) in enumerate(
                           [(person, 'select'), (person, 'create'), (None, 'unidentified'), (None, 'restore')], 1)])
    before = library_dump(data)
    migrate(data)
    migrate(data)
    assert library_dump(data) == before
    with connect(data) as db:
        rows = [tuple(row) for row in db.execute("""SELECT id, recording_id, segment_id, start, end,
            speaker_id, action, decider, created_at, legacy_person_id, legacy_person_name
            FROM segment_attributions ORDER BY id""")]
        assert rows == [(i, recording, segment, 0, 12, target, action, 'human', '2026-01-02', legacy,
                         '库内测试人物' if legacy else None) for i, (action, target, legacy) in enumerate(
                            [('select', None, person), ('create', None, person),
                             ('unidentified', None, None), ('restore', speaker, None)], 1)]
        assert db.execute('PRAGMA foreign_key_check').fetchall() == []


def test_database_rejects_cross_recording_target(scenario):
    _, data, _, recording, segment, _, _, other = scenario
    with pytest.raises(sqlite3.IntegrityError), connect(data) as db:
        db.execute("""INSERT INTO segment_attributions(recording_id,segment_id,start,end,speaker_id,action,decider)
            VALUES (?,?,0,12,?,'select','human')""", (recording, segment, other))


def test_enabled_library_rename_and_delete_leave_local_decisions(scenario):
    app, data, _, recording, segment, person, _, _ = scenario
    client = browser(app)
    assert decide(client, segment, 'create', name='本地说话人').status_code == 303
    with connect(data) as db:
        before = [tuple(row) for row in db.execute('SELECT * FROM segment_attributions')]
    assert client.post(f'/recordings/{recording}/persons/{person}/rename',
                       data=dict(csrf='test-csrf', name='改名人物')).status_code == 303
    mutate_person(data, person, 'delete', confirmed=True)
    assert rescore_next(data)
    with connect(data) as db:
        assert [tuple(row) for row in db.execute('SELECT * FROM segment_attributions')] == before
        assert db.execute("SELECT scored_version FROM speakers WHERE origin='human'").fetchone()[0] == -1
    assert '本地说话人' in client.get(f'/recordings/{recording}').text


def test_admission_guard_still_applies_to_adjusted_audio(scenario):
    app, data, speaker, _, segment, person, _, _ = scenario
    assert decide(browser(app), segment, 'unidentified').status_code == 303
    with connect(data) as db:
        assert _admit_samples(db, data, data, data / 'missing.wav', speaker, person,
                              [], None, 'test', 5) == 0


def test_segment_confirm_preserves_existing_library_sample_on_later_speaker_confirmation(scenario):
    app, data, speaker, _, segment, _, _, _ = scenario
    client = browser(app)
    assert decide(client, segment, 'confirm').status_code == 303
    assert label(client, data, speaker, 'confirm').status_code == 303
    with connect(data) as db:
        assert db.execute('SELECT COUNT(*) FROM voice_samples WHERE speaker_id=?', (speaker,)).fetchone()[0] == 1
