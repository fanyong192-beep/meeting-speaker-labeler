"""Deletion evidence uses synthetic recordings and discovers reference columns."""
import re

import pytest

from test_upload import platform, audio_files, upload
from test_processing import browser, stub
from voiceprint.storage import connect
from voiceprint.worker import Worker

TRANSCRIPT = '删除完整性独特转写证据霜雪松柏827364'


@pytest.fixture
def recording(platform, audio_files, monkeypatch):
    app, data = platform
    app.config['LIBRARY_FEATURES'] = False
    monkeypatch.setenv('VOICEPRINT_LIBRARY_FEATURES', '0')
    # create_app reads the flag at construction.
    from voiceprint.app import create_app
    app = create_app(data)
    client = browser(app)
    assert upload(client, 'test-csrf', audio_files['wav']).status_code == 303
    with Worker(data, runner=stub) as worker:
        assert worker.process_next()
    with connect(data) as db:
        db.execute('UPDATE segments SET text=?', (TRANSCRIPT,))
        segment = db.execute('SELECT * FROM segments').fetchone()
        speaker = segment['speaker_id']
        db.execute("UPDATE speakers SET embedding=?,display_name='合成姓名' WHERE id=?", (b'vector', speaker))
        db.execute("INSERT INTO diarization_centers VALUES (?,'synthetic',?)", (speaker, b'center'))
        db.execute("""INSERT INTO segment_attributions
            (recording_id,segment_id,start,end,speaker_id,action,decider)
            VALUES (1,?,0,0.8,?,'confirm','human')""", (segment['id'], speaker))
        db.execute("""INSERT INTO speaker_rename_history
            (recording_id,speaker_id,old_name,new_name,decider)
            VALUES (1,?,'说话人 1','合成姓名','human')""", (speaker,))
        # Future recording-derived tables must cascade too.
        db.execute('CREATE TABLE synthetic_peaks(recording_id INTEGER REFERENCES recordings(id) ON DELETE CASCADE, peaks BLOB)')
        db.execute("INSERT INTO synthetic_peaks VALUES (1,X'0123')")
        original = data / db.execute('SELECT original_path FROM recordings').fetchone()[0]
        db.execute("INSERT INTO write_audit(caller,operation,target) VALUES ('human','segment_label','/segments/' || ? || '/label')", (segment['id'],))
    return client, data, original


def remove(client, identifier=1):
    return client.post(f'/recordings/{identifier}/delete', data={'csrf':'test-csrf','confirmed':'yes'})


def recording_references(db, recording):
    """Discover recording-owned IDs and every schema reference to them."""
    ids = {'recordings': {recording}}
    for table in ('segments', 'speakers'):
        ids[table] = {row[0] for row in db.execute(
            f'SELECT id FROM "{table}" WHERE recording_id=?', (recording,))}
    references = set()
    for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'"):
        table = row[0]
        columns = {r['name'] for r in db.execute(f'PRAGMA table_info("{table}")')}
        for column, parent in [('recording_id', 'recordings'), ('segment_id', 'segments'),
                               ('speaker_id', 'speakers')]:
            if column in columns:
                references.add((table, column, parent))
        for fk in db.execute(f'PRAGMA foreign_key_list("{table}")'):
            if fk['table'] in ids:
                references.add((table, fk['from'], fk['table']))
    return ids, references


def assert_no_recording_references(db, ids, references):
    for table, column, parent in references:
        for identifier in ids[parent]:
            assert not db.execute(f'SELECT 1 FROM "{table}" WHERE "{column}"=?',
                                  (identifier,)).fetchall(), (table, column, identifier)
    for table, identifiers in ids.items():
        for identifier in identifiers:
            assert not db.execute(f'SELECT 1 FROM "{table}" WHERE id=?',
                                  (identifier,)).fetchall(), (table, identifier)


def test_complete_deletion_schema_introspection_secure_text_and_audit(recording):
    client, data, original = recording
    with connect(data) as db:
        ids, references = recording_references(db, 1)
        library_before = {t: [tuple(r) for r in db.execute(f'SELECT * FROM {t}')]
                          for t in ('persons','voice_samples','attributions','candidates')}
    assert original.is_file()
    assert TRANSCRIPT.encode() in (data / 'recordings.sqlite3').read_bytes()
    assert remove(client).status_code == 303
    assert not original.exists()
    with connect(data) as db:
        assert db.execute('PRAGMA secure_delete').fetchone()[0] == 1
        assert_no_recording_references(db, ids, references)
        for table in ids:
            assert not db.execute(f'SELECT * FROM {table}').fetchall()
        for table, before in library_before.items():
            assert [tuple(r) for r in db.execute(f'SELECT * FROM {table}')] == before
        audit = db.execute('SELECT * FROM write_audit').fetchall()
        assert len(audit) == 1
        assert audit[0]['operation'] == 'recording.delete'
        assert re.fullmatch(r'录音 1 于\d{4}-\d\d-\d\d \d\d:\d\d:\d\d被删除', audit[0]['target'])
        assert not db.execute('PRAGMA foreign_key_check').fetchall()
    for path in data.glob('recordings.sqlite3*'):
        assert TRANSCRIPT.encode() not in path.read_bytes()
    assert not list((data / 'processing').iterdir())
    assert client.get('/recordings/1').status_code == 404
    assert client.get('/recordings/1/audio').status_code == 404


@pytest.mark.parametrize('status', ['queued', 'ready', 'failed', 'processing'])
def test_header_confirmation_and_status_guard(recording, status):
    client, data, original = recording
    with connect(data) as db:
        db.execute('UPDATE recordings SET status=?', (status,))
    html = client.get('/recordings/1').text
    header = html.split('<header class="recording-header">')[1].split('</header>')[0]
    assert 'data-delete-recording' in header
    assert '删除后录音、转写和所有调整都将永久清除。' in header
    assert '录音管理' not in html and '已入库声纹样本将保留' not in html
    assert client.post('/recordings/1/delete', data={'csrf':'test-csrf'}).status_code == 422
    response = remove(client)
    if status == 'processing':
        assert 'disabled aria-describedby="delete-unavailable"' in header
        assert '分析中，完成后可删除' in header and '完成后可删除' in response.text
        assert response.status_code == 422 and original.exists()
    else:
        assert response.status_code == 303 and not original.exists()
        with Worker(data, runner=lambda *args: pytest.fail('deleted recording was picked up')) as worker:
            assert not worker.process_next()


def test_reupload_deleted_content(recording, audio_files):
    client, data, original = recording
    assert remove(client).status_code == 303
    response = upload(client, 'test-csrf', audio_files['wav'], filename='重新上传.wav')
    assert response.status_code == 303
    with connect(data) as db:
        rows = db.execute('SELECT * FROM recordings').fetchall()
        assert len(rows) == 1 and rows[0]['status'] == 'queued'
        assert rows[0]['title'] == '重新上传'
        assert (data / rows[0]['original_path']).is_file()


def test_recording_unlink_retry(recording, monkeypatch):
    from pathlib import Path
    from voiceprint.library import cleanup_files
    client, data, original = recording
    unlink = Path.unlink
    def fail(path, *args, **kwargs):
        if path == original:
            raise OSError('synthetic failure')
        return unlink(path, *args, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(Path, 'unlink', fail)
        assert remove(client).status_code == 503
    with connect(data) as db:
        assert db.execute('SELECT COUNT(*) FROM file_deletions').fetchone()[0] == 1
        assert not db.execute('SELECT * FROM recordings').fetchall()
    cleanup_files(data)
    assert not original.exists()
    with connect(data) as db:
        assert not db.execute('SELECT * FROM file_deletions').fetchall()


def test_flag_off_delete_preserves_populated_library(platform, audio_files, monkeypatch):
    from test_library import setup_people
    from voiceprint.app import create_app
    app, data = platform
    setup_people(app, data)
    tables = ('persons', 'voice_samples', 'attributions', 'candidates')
    with connect(data) as db:
        before = {table: [tuple(r) for r in db.execute(f'SELECT * FROM {table} ORDER BY 1')]
                  for table in tables}
        assert before['persons'] and before['voice_samples'] and before['attributions']
    monkeypatch.setenv('VOICEPRINT_LIBRARY_FEATURES', '0')
    client = browser(create_app(data))
    assert upload(client, 'test-csrf', audio_files['wav']).status_code == 303
    with connect(data) as db:
        identifier = db.execute('SELECT MAX(id) FROM recordings').fetchone()[0]
    assert remove(client, identifier).status_code == 303
    with connect(data) as db:
        for table in tables:
            assert [tuple(r) for r in db.execute(f'SELECT * FROM {table} ORDER BY 1')] == before[table]
