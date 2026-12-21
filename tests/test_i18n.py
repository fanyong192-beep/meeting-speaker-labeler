"""English UI paths and lossless migration of a pre-i18n database copy."""
import json
import re
import sqlite3
from urllib.parse import unquote

import pytest

from test_upload import platform, csrf, upload, audio_files
from test_processing import browser
from test_segment_labeling import scenario, decide
from voiceprint.app import create_app
from voiceprint.i18n import LANGUAGE_COOKIE, MESSAGES
from voiceprint.speaker_names import speaker_name
from voiceprint.storage import connect, migrate


def switch(client, lang, destination='/'):
    return client.post('/language', data={
        'csrf': csrf(client), 'language': lang, 'next': destination})


def english_client(app):
    client = browser(app)
    assert switch(client, 'en').status_code == 303
    return client


def test_language_preference_and_default(platform, monkeypatch):
    app, data = platform
    # Drop the suite-wide Chinese pin: this is the shipped default.
    monkeypatch.delenv('VOICEPRINT_DEFAULT_LANGUAGE', raising=False)
    client = app.test_client()
    response = client.get('/')
    assert 'Recording workspace' in response.text
    assert response.headers['Content-Language'] == 'en'
    assert 'Set-Cookie' not in response.headers
    # Accept-Language does not move the default; only the switch does.
    assert 'Recording workspace' in client.get('/', headers={'Accept-Language': 'zh-CN,zh;q=0.9'}).text
    # A browser that already chose Chinese keeps its preference.
    chosen = app.test_client()
    chosen.set_cookie(LANGUAGE_COOKIE, 'zh')
    assert '录音工作区' in chosen.get('/').text
    assert chosen.get('/').headers['Content-Language'] == 'zh'
    response = switch(client, 'zh', '/?q=meeting')
    assert response.status_code == 303 and response.location == '/?q=meeting'
    cookie = response.headers['Set-Cookie']
    assert cookie.startswith(LANGUAGE_COOKIE + '=zh;')
    assert 'HttpOnly' in cookie and 'SameSite=Lax' in cookie and 'Max-Age=31536000' in cookie
    assert 'session' not in cookie.lower()
    assert '录音工作区' in client.get('/').text
    assert '上传录音' in client.get('/').text
    assert client.get('/').headers['Content-Language'] == 'zh'
    restarted = create_app(data).test_client()
    restarted.set_cookie(LANGUAGE_COOKIE, client.get_cookie(LANGUAGE_COOKIE).value)
    assert '录音工作区' in restarted.get('/').text
    assert 'Recording workspace' in app.test_client().get('/').text
    assert switch(client, 'en').status_code == 303
    assert 'Recording workspace' in client.get('/').text
    client.set_cookie(LANGUAGE_COOKIE, 'fr')
    assert 'Recording workspace' in client.get('/').text
    # The deployment can still pin another default explicitly.
    monkeypatch.setenv('VOICEPRINT_DEFAULT_LANGUAGE', 'zh')
    assert '录音工作区' in app.test_client().get('/').text
    monkeypatch.setenv('VOICEPRINT_DEFAULT_LANGUAGE', 'fr')
    assert 'Recording workspace' in app.test_client().get('/').text

@pytest.mark.parametrize('destination', ['https://example.com', '//example.com', '/\\example.com'])
def test_language_redirect_stays_local(platform, destination):
    client = platform[0].test_client()
    assert switch(client, 'en', destination).location == '/'
    assert client.post('/language', data={'language': 'zh'}).status_code == 400
    response = switch(client, 'invalid')
    assert response.status_code == 400 and 'Set-Cookie' not in response.headers


def test_english_workspace_rename_merge_restore_export(scenario, monkeypatch):
    _, data, speaker, recording, segment, _, local, _ = scenario
    monkeypatch.setenv('VOICEPRINT_LIBRARY_FEATURES', '0')
    app = create_app(data)
    client = english_client(app)
    path = f'/recordings/{recording}'
    page = client.get(path).text
    for text in ('Recording workspace', 'Transcript segments', 'People in this recording',
                 'Export transcript', 'Speaker 1', 'Overlapping speech'):
        assert text in page
    assert 'Search recordings' in client.get('/recordings/search?q=').text
    assert '说话人 1' not in page and '转写片段' not in page
    rename_path = f'{path}/local-speakers/{speaker}/rename'
    invalid = client.post(rename_path, data={'csrf': 'test-csrf', 'name': ''})
    assert invalid.status_code == 422 and 'Enter a speaker name' in invalid.text
    response = client.post(rename_path, data={'csrf': 'test-csrf', 'name': '主持人 <Alex>'})
    assert response.status_code == 303
    assert 'Speaker changes saved.' in client.get(response.location).text
    assert '主持人 &lt;Alex&gt;' in client.get(path).text
    assert '主持人 &lt;Alex&gt;' in client.get(path).text
    response = client.post(rename_path, data={'csrf': 'test-csrf', 'name': 'Speaker 2'})
    assert response.status_code == 200 and 'Merge as one speaker?' in response.text
    response = client.post(rename_path, data={
        'csrf': 'test-csrf', 'name': 'Speaker 2', 'merge_target': local})
    assert response.status_code == 303
    assert 'Manually adjusted' in client.get(path).text
    exported = client.get(f'{path}/export')
    assert exported.status_code == 200
    assert 'Recorded:' in exported.text and 'Speakers:' in exported.text
    assert 'Speakers:' in exported.text and 'includes overlapping speech' in exported.text
    assert '_transcript.txt' in unquote(exported.headers['Content-Disposition'])
    assert '测试' in exported.text
    assert decide(client, segment, 'restore').status_code == 303
    assert '主持人 &lt;Alex&gt;' in client.get(path).text
    assert switch(client, 'zh').status_code == 303
    page = client.get(path).text
    assert '主持人 &lt;Alex&gt;' in page and '说话人 2' in page
    assert '录制时间：' in client.get(f'{path}/export').text


def test_explicit_default_looking_name_stays_verbatim(scenario, monkeypatch):
    _, data, speaker, recording, _, _, _, _ = scenario
    monkeypatch.setenv('VOICEPRINT_LIBRARY_FEATURES', '0')
    app = create_app(data)
    client = english_client(app)
    path = f'/recordings/{recording}/local-speakers/{speaker}/rename'
    # An explicit rename to the currently visible default also records intent.
    assert client.post(path, data={'csrf': 'test-csrf', 'name': 'Speaker 1'}).status_code == 303
    assert switch(client, 'zh').status_code == 303
    assert 'Speaker 1' in client.get(f'/recordings/{recording}').text
    assert client.post(path, data={'csrf': 'test-csrf', 'name': '说话人 1'}).status_code == 303
    assert switch(client, 'en').status_code == 303
    assert '说话人 1' in client.get(f'/recordings/{recording}').text
    migrate(data)
    with connect(data) as db:
        row = db.execute('SELECT display_name,default_number FROM speakers WHERE id=?', (speaker,)).fetchone()
        assert tuple(row) == ('说话人 1', None)
        assert [r[0] for r in db.execute('SELECT new_name FROM speaker_rename_history')] == ['Speaker 1', '说话人 1']


def test_english_errors_status_and_dynamic_messages(platform):
    app, _ = platform
    client = english_client(app)
    assert 'Page not found.' in client.get('/missing').text
    assert 'Invalid request.' in client.post('/upload').text
    assert 'Select a valid segment action.' in client.post('/segments/1/label', data={
        'csrf': 'test-csrf', 'action': 'invalid'}).text
    messages = json.loads(re.search(r'<script id="ui-messages"[^>]*>(.*?)</script>', client.get('/').text, re.S)[1])
    assert messages['正在加载原音…'] == 'Loading original audio…'
    assert messages['显示 {value0} 段']['other'] == 'Showing {value0} segments'
    assert messages['{value0} 条']['one'] == '{value0} recording'
    assert messages['请一次上传一个录音文件。'] == 'Upload one recording at a time.'
    from voiceprint.status import recording_status
    with app.test_request_context('/', headers={'Cookie': LANGUAGE_COOKIE + '=en'}):
        for status, stage, reason, expected in [
            ('queued', None, None, 'Queued'), ('processing', None, None, 'Analyzing…'),
            ('ready', None, None, 'Analyzed'), ('failed', 'decode', 'private diagnostic', 'Unable to read audio'),
            ('failed', 'asr', 'private diagnostic', 'An error occurred'),
        ]:
            value = recording_status(dict(status=status, failure_stage=stage, failure_reason=reason, has_speech=True))
            assert expected in value and 'private diagnostic' not in value


def test_timezone_for_pages_duplicate_notice_and_export(platform, audio_files, monkeypatch):
    app, data = platform
    monkeypatch.setenv('VOICEPRINT_LIBRARY_FEATURES', '0')
    monkeypatch.setenv('VOICEPRINT_TIMEZONE', 'America/New_York')
    client = english_client(create_app(data))
    first = upload(client, 'test-csrf', audio_files['wav'])
    recording = int(first.location.split('?')[0].rsplit('/', 1)[1])
    with connect(data) as db:
        db.execute("UPDATE recordings SET recorded_at='2026-12-18T06:30:00+00:00' WHERE id=?", (recording,))
    duplicate = upload(client, 'test-csrf', audio_files['wav'])
    assert 'notice=' in duplicate.location
    assert '2026-12-18' in duplicate.location or 'recordings/1' in duplicate.location
    page = client.get(duplicate.location).text
    assert 'already uploaded' in page
    assert 'America/New_York' in page and '北京时间' not in page
    with connect(data) as db:
        db.execute("UPDATE recordings SET status='ready' WHERE id=?", (recording,))
        speaker = db.execute('INSERT INTO speakers(recording_id,label) VALUES (?,0)', (recording,)).lastrowid
        db.execute("INSERT INTO segments(recording_id,speaker_id,start,end,text,overlap) VALUES (?,?,0,1,'原始转写',0)", (recording, speaker))
    text = client.get(f'/recordings/{recording}/export').text
    assert 'Recorded: 12/18/2026 01:30 AM' in text and 'Speaker 1: 原始转写' in text


def old_database(data):
    """Build the baseline schema with four recordings and 94 segments, before copying."""
    create_app(data)
    with connect(data) as db:
        db.execute('DROP TRIGGER speakers_default_number_insert')
        db.execute('DROP INDEX speakers_default_number')
        db.execute('DROP INDEX speakers_explicit_name')
        db.execute('ALTER TABLE speakers DROP COLUMN default_number')
        db.execute("""CREATE UNIQUE INDEX speakers_recording_name ON speakers(
            recording_id, COALESCE(display_name, '说话人 ' || (label+1)))
            WHERE origin='human' OR label>=0""")
        for recording in range(1, 5):
            db.execute('''INSERT INTO recordings(id,content_hash,filename,title,uploaded_at,duration,status,original_path)
                VALUES (?,?,?,'旧录音','2026-12-18T06:30:00+00:00',300,'ready','originals/old.wav')''',
                       (recording, str(recording), f'old-{recording}.wav'))
            for label, name in [(0, None), (2, '主持人'), (3, '说话人 2'), (4, '说话人 9')]:
                db.execute('INSERT INTO speakers(recording_id,label,display_name) VALUES (?,?,?)', (recording, label, name))
            speakers = db.execute('SELECT id FROM speakers WHERE recording_id=? ORDER BY id', (recording,)).fetchall()
            for target, old, new in [(speakers[1][0], '说话人 3', '主持人'), (speakers[2][0], '嘉宾', '说话人 2')]:
                db.execute("""INSERT INTO speaker_rename_history(recording_id,speaker_id,old_name,new_name,decider)
                    VALUES (?,?,?,?,'human')""", (recording, target, old, new))
            for index in range(24 if recording < 3 else 23):
                segment = db.execute('''INSERT INTO segments(recording_id,speaker_id,start,end,text,overlap)
                    VALUES (?,?,?,?,?,?)''', (recording, speakers[index % 4][0], index * 3, index * 3 + 2,
                                             f'原始转写 {recording}/{index}', index % 2)).lastrowid
                if index < 5:
                    action = ('select', 'create', 'restore', 'unidentified', 'confirm')[index]
                    target = None if action == 'unidentified' else speakers[1 if action == 'select' else 0][0]
                    db.execute("""INSERT INTO segment_attributions(recording_id,segment_id,start,end,speaker_id,action,decider)
                        VALUES (?,?,?,?,?,?,'human')""", (recording, segment, index * 3, index * 3 + 2, target, action))
            db.execute("""INSERT INTO speakers(recording_id,display_name,origin) VALUES (?,'说话人 11','human')""", (recording,))
            db.execute("INSERT INTO rename_carry_notes(recording_id,name,dismissed) VALUES (?,'历史嘉宾',1)", (recording,))
        db.execute("UPDATE recordings SET queued_at=uploaded_at")
        db.execute("""INSERT INTO speaker_rename_archive(recording_id,original_speaker_id,old_name,new_name,decider,created_at)
            VALUES (1,999,'旧名','归档姓名','human','2026-12-18')""")


def snapshot(db, columns=None):
    result = {}
    tables = [r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name")]
    for table in tables:
        selected = columns[table] if columns else [r[1] for r in db.execute(f'PRAGMA table_info({table})')]
        rows = [tuple(r) for r in db.execute(f'SELECT {",".join(selected)} FROM {table}')]
        result[table] = sorted(rows, key=repr)
    return result


def test_migration_on_old_database_copy_is_lossless_and_idempotent(tmp_path, monkeypatch):
    monkeypatch.setenv('VOICEPRINT_LIBRARY_FEATURES', '0')
    original = tmp_path / 'old'
    old_database(original)
    copied = tmp_path / 'copy'
    copied.mkdir()
    with sqlite3.connect(original / 'recordings.sqlite3') as source:
        with sqlite3.connect(copied / 'recordings.sqlite3') as target:
            source.backup(target)
    original_bytes = (original / 'recordings.sqlite3').read_bytes()
    with connect(copied) as db:
        before = snapshot(db)
        columns = {table: [r[1] for r in db.execute(f'PRAGMA table_info({table})')] for table in before}
    assert len(before['recordings']) == 4 and len(before['segments']) == 94
    assert len(before['segment_attributions']) == 20
    assert len(before['speaker_rename_history']) == 8
    assert len(before['speaker_rename_archive']) == 1
    assert len(before['rename_carry_notes']) == 4
    migrate(copied)
    with connect(copied) as db:
        after = snapshot(db, columns)
        # Only proven generated defaults are normalized. All other old columns remain exact.
        name_column = columns['speakers'].index('display_name')
        normalized = []
        for values in before['speakers']:
            values = list(values)
            if values[name_column] == '说话人 9':
                values[name_column] = None
            normalized.append(tuple(values))
        before['speakers'] = sorted(normalized, key=repr)
        assert before == after
        assert not db.execute('PRAGMA foreign_key_check').fetchall()
        assert db.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
        for row in db.execute('SELECT * FROM speakers'):
            zh = speaker_name(row['display_name'], row['default_number'], row['label'], lang='zh')
            en = speaker_name(row['display_name'], row['default_number'], row['label'], lang='en')
            if row['display_name'] is None:
                assert row['default_number'] in (1, 9)
                assert zh == f"说话人 {row['default_number']}"
                assert en == f"Speaker {row['default_number']}"
            else:
                assert zh == en == row['display_name']
        once = snapshot(db)
    migrate(copied)
    migrate(copied)
    with connect(copied) as db:
        assert snapshot(db) == once
    assert (original / 'recordings.sqlite3').read_bytes() == original_bytes
    app = create_app(copied)
    client = english_client(app)
    page = client.get('/recordings/1').text
    assert 'Speaker 1' in page and 'Speaker 9' in page
    assert '说话人 2' in page and '主持人' in page
    text = client.get('/recordings/1/export').text
    assert '原始转写' in text and 'Unidentified' in text and 'Recorded:' in text
    assert switch(client, 'zh').status_code == 303
    assert '说话人 9' in client.get('/recordings/1').text


def test_legacy_pages_and_catalog(platform, scenario):
    app, _, _, recording, _, person, _, _ = scenario
    client = english_client(app)
    for path, expected in [('/persons', 'People'), (f'/persons/{person}', 'Save name'),
                           (f'/recordings/{recording}', 'Speaker review and evidence')]:
        response = client.get(path)
        assert response.status_code == 200 and expected in response.text
    # Compile every template, including rarely visited merge dialogs.
    for name in app.jinja_env.list_templates():
        app.jinja_env.get_template(name)
    assert all(MESSAGES.values())
    for source, target in MESSAGES.items():
        variants = (target['one'], target['other']) if isinstance(target, dict) else (target,)
        for variant in variants:
            assert set(re.findall(r'\{(\w+)\}', source)) == set(re.findall(r'\{(\w+)\}', variant))


def test_person_library_unknown_names_localize_without_rewriting(platform, monkeypatch):
    app, data = platform
    monkeypatch.setenv('VOICEPRINT_LIBRARY_FEATURES', '1')
    client = english_client(create_app(data))
    with connect(data) as db:
        person = db.execute("INSERT INTO persons(display_name,kind,unknown_number,created_by) VALUES ('未知人物 7','Unknown',7,'human')").lastrowid
    assert 'Unknown person 7' in client.get('/persons?tab=unknown').text
    assert 'Unknown person 7' in client.get(f'/persons/{person}').text
    with connect(data) as db:
        assert db.execute('SELECT display_name FROM persons WHERE id=?', (person,)).fetchone()[0] == '未知人物 7'
    assert switch(client, 'zh').status_code == 303
    assert '未知人物 7' in client.get('/persons?tab=unknown').text


def test_message_language_is_selected_at_render_time(platform):
    client = platform[0].test_client()
    for language, expected in [('en', 'Upload recording'), ('zh', '上传录音')]:
        switch(client, language)
        page = client.get('/').text
        assert expected in page
        keys = json.loads(re.search(r'<script id="ui-messages"[^>]*>(.*?)</script>', page, re.S)[1])
        assert keys['请一次上传一个录音文件。'] == MESSAGES['请一次上传一个录音文件。'] if language == 'en' else keys['请一次上传一个录音文件。'] == '请一次上传一个录音文件。'
