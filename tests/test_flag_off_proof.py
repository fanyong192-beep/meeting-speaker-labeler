"""HTTP proofs for the library-off guarantees, using synthetic audio."""
import hashlib
import json

import pytest

from test_labeling import label, speaker_fixture
from test_library_features import library_dump
from test_processing import browser, stub
from test_recording_delete import assert_no_recording_references, recording_references, remove
from test_segment_labeling import decide
from test_upload import audio_files, platform, upload
from voiceprint.app import create_app
from voiceprint.storage import connect
from voiceprint.worker import Worker


def sample_hashes(data):
    return {str(path.relative_to(data)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted((data / 'voice-samples').rglob('*')) if path.is_file()}


@pytest.mark.parametrize('reanalysis_route', ['reanalyze', 'retry', 'reprocess'])
def test_new_upload_full_lifecycle_preserves_library(platform, audio_files, monkeypatch, reanalysis_route):
    """This covers a new upload, all Segment actions, re-analysis and deletion.

    Library rows reference an untouched synthetic old Recording. Full-column dumps
    include voice_samples.speaker_id and confirmation_id, plus all sample hashes.
    Re-analysis/deletion of old library-era recordings belongs to the
    legacy-recording proof instead.
    """
    enabled, data = platform
    old_speaker, old_recording, _ = speaker_fixture(data)
    assert label(browser(enabled), data, old_speaker, 'create', name='旧库人物').status_code == 303
    with connect(data) as db:
        person = db.execute('SELECT id FROM persons').fetchone()[0]
        db.execute('INSERT INTO candidates VALUES (?,?,.8,1)', (old_speaker, person))
        sample = db.execute('SELECT * FROM voice_samples').fetchone()
        assert sample['speaker_id'] == old_speaker and sample['confirmation_id'] is not None
    before = library_dump(data)
    hashes = sample_hashes(data)
    assert hashes
    monkeypatch.setenv('VOICEPRINT_LIBRARY_FEATURES', '0')
    app = create_app(data)
    app.testing = True
    client = browser(app)
    assert client.get('/persons').status_code == 404

    def unchanged():
        assert library_dump(data) == before
        assert sample_hashes(data) == hashes

    def stage(name, original, work):
        stub(name, original, work)
        if name == 'asr':
            (work / 'transcript.json').write_text(json.dumps([
                dict(start=0, end=.4, speaker=0, text='甲发言', overlap=False),
                dict(start=.4, end=.8, speaker=1, text='乙发言', overlap=False)]))
        if name == 'embedding':
            (work / 'speaker-embeddings.json').write_text(json.dumps({
                'model': 'test-cam++-v1', 'speakers': {'0': [1, 0], '1': [0, 1]}}))
        if name == 'quality':
            profile = json.loads((work / 'noise-profile.json').read_text())
            profile['waveform'] = dict(version=1, peaks_per_second=10, duration=1, peaks='80' * 10)
            (work / 'noise-profile.json').write_text(json.dumps(profile))

    assert upload(client, 'test-csrf', audio_files['wav']).status_code == 303
    with connect(data) as db:
        recording = db.execute("SELECT id FROM recordings WHERE status='queued'").fetchone()[0]
    assert recording != old_recording
    url = f'/recordings/{recording}'
    unchanged()
    with Worker(data, runner=stage) as worker:
        assert worker.process_next()
        with connect(data) as db:
            assert db.execute('SELECT status FROM recordings WHERE id=?', (recording,)).fetchone()[0] == 'ready'
            segments = db.execute('SELECT id,speaker_id FROM segments WHERE recording_id=? ORDER BY start', (recording,)).fetchall()
        segment, speaker = segments[0]
        other = segments[1]['speaker_id']
        unchanged()
        for action, fields, mark in [
            ('select', {'speaker_id': other}, '已手动调整'),
            ('create', {'name': '新嘉宾'}, '新嘉宾'),
            ('unidentified', {}, '无法识别'),
            ('restore', {}, '恢复系统判断'),
            ('confirm', {}, 'title="已确认"'),
        ]:
            assert decide(client, segment, action, **fields).status_code == 303
            response = client.get(url)
            assert response.status_code == 200 and mark in response.text
            with connect(data) as db:
                assert db.execute('SELECT action FROM segment_attributions WHERE segment_id=? ORDER BY id DESC',
                                  (segment,)).fetchone()[0] == action
            unchanged()
        assert client.post(url + '/rename', data=dict(csrf='test-csrf', title='证明录音')).status_code == 303
        rename = url + f'/local-speakers/{speaker}/rename'
        assert client.post(rename, data=dict(csrf='test-csrf', name='合并嘉宾')).status_code == 303
        other_rename = url + f'/local-speakers/{other}/rename'
        prompt = client.post(other_rename, data=dict(csrf='test-csrf', name='合并嘉宾'))
        assert prompt.status_code == 200 and '合并为同一人？' in prompt.text
        assert client.post(other_rename, data=dict(csrf='test-csrf', name='合并嘉宾', merge_target=speaker)).status_code == 303
        assert client.get('/recordings/search?q=证明').status_code == 200
        exported = client.get(url + '/export')
        assert exported.status_code == 200 and '甲发言' in exported.text
        assert client.get(url + '/audio').data == audio_files['wav']
        with connect(data) as db:
            ids, references = recording_references(db, recording)
        assert client.post(url + '/' + reanalysis_route,
                           data=dict(csrf='test-csrf', confirmed='yes')).status_code == 303
        assert worker.process_next()
    unchanged()
    assert client.get(url).status_code == 200
    with connect(data) as db:
        row = db.execute('SELECT * FROM recordings WHERE id=?', (recording,)).fetchone()
        assert row['status'] == 'ready'
        assert json.loads(row['noise_profile'])['waveform']['peaks'] == '80' * 10
        original = data / row['original_path']
        current_ids, current_references = recording_references(db, recording)
        for table in ids:
            ids[table].update(current_ids[table])
        references.update(current_references)
    assert original.is_file()
    assert remove(client, recording).status_code == 303
    unchanged()
    assert not original.exists()
    with connect(data) as db:
        assert_no_recording_references(db, ids, references)
        assert not db.execute('PRAGMA foreign_key_check').fetchall()
        assert db.execute('SELECT id FROM recordings WHERE id=?', (old_recording,)).fetchone()
    for path in (url, url + '/audio', url + '/export'):
        assert client.get(path).status_code == 404
