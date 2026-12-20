import hashlib

import numpy as np
import pytest

from test_upload import platform
from test_processing import browser
from test_labeling import speaker_fixture, label
from test_rescoring import seed, drain
from voiceprint.identification import _voiceprint
from voiceprint.storage import connect, migrate
from voiceprint.library import cleanup_files


def setup_people(app, data):
    client = browser(app)
    first, recording, original = speaker_fixture(data, 12)
    source = seed(data, first, recording, original)
    second, _, _ = speaker_fixture(data, 13)
    assert label(client, data, second, 'create', name='目标人物').status_code == 303
    with connect(data) as db:
        target = db.execute("SELECT id FROM persons WHERE kind='Named'").fetchone()[0]
        sample = dict(db.execute('SELECT * FROM voice_samples WHERE person_id=?', (source,)).fetchone())
    return client, source, target, sample, first, recording


def post(client, path, **fields):
    return client.post(path, data=dict(csrf='test-csrf', **fields))


def test_merge_prompt_moves_samples_and_all_attributions(platform):
    app, data = platform
    client, source, target, sample, speaker, recording = setup_people(app, data)
    response = label(client, data, speaker, 'rename', name='目标人物')
    assert response.status_code == 422 and '确认合并' in response.text
    assert post(client, f'/persons/{source}', action='merge', target=target).status_code == 422
    assert post(client, f'/persons/{source}', action='merge', target=target, confirmed='yes').status_code == 303
    with connect(data) as db:
        assert db.execute('SELECT person_id FROM voice_samples WHERE id=?', (sample['id'],)).fetchone()[0] == target
        assert db.execute('SELECT COUNT(*) FROM attributions WHERE person_id=?', (source,)).fetchone()[0] == 0
        assert db.execute('SELECT attribution_person_id FROM speakers WHERE id=?', (speaker,)).fetchone()[0] == target
        assert db.execute('SELECT merged_into FROM persons WHERE id=?', (source,)).fetchone()[0] == target
        assert _voiceprint(db, source) is None
        assert _voiceprint(db, target) is not None
    assert client.get(f'/persons/{source}').status_code == 404
    third, recording, original = speaker_fixture(data, 14)
    fresh = seed(data, third, recording, original, vector=(-1, 0))
    with connect(data) as db:
        assert db.execute('SELECT unknown_number FROM persons WHERE id=?', (fresh,)).fetchone()[0] == 2


def test_move_rebuilds_both_and_worker_preserves_human_moved_seed(platform):
    app, data = platform
    client, source, target, sample, speaker, recording = setup_people(app, data)
    with connect(data) as db:
        db.execute('UPDATE voice_samples SET embedding=? WHERE person_id=?', (np.array([0,1], dtype='<f4').tobytes(), target))
        before = _voiceprint(db, target).copy()
        version = db.execute('SELECT library_version FROM library_state').fetchone()[0]
    assert post(client, f"/samples/{sample['id']}", action='move', target=target).status_code == 303
    with connect(data) as db:
        assert _voiceprint(db, source) is None
        assert not np.allclose(before, _voiceprint(db, target))
        assert db.execute('SELECT library_version FROM library_state').fetchone()[0] == version+1
    drain(data)
    with connect(data) as db:
        assert db.execute('SELECT person_id FROM voice_samples WHERE id=?', (sample['id'],)).fetchone()[0] == target
        assert db.execute('SELECT scored_version FROM speakers WHERE id=?', (speaker,)).fetchone()[0] >= version+1


def test_remove_requires_confirmation_deletes_audio_and_rebuilds(platform):
    app, data = platform
    client, source, target, sample, speaker, recording = setup_people(app, data)
    path = data.parent / sample['audio_path']
    assert post(client, f"/samples/{sample['id']}", action='remove').status_code == 422
    assert path.exists()
    assert post(client, f"/samples/{sample['id']}", action='remove', confirmed='yes').status_code == 303
    assert not path.exists()
    with connect(data) as db:
        assert _voiceprint(db, source) is None
        assert not db.execute('SELECT * FROM sample_sources WHERE sample_id=?', (sample['id'],)).fetchall()


def test_person_delete_human_unidentified_and_number_reserved(platform):
    app, data = platform
    client, source, target, sample, speaker, recording = setup_people(app, data)
    assert post(client, f'/persons/{source}', action='delete').status_code == 422
    assert post(client, f'/persons/{source}', action='delete', confirmed='yes').status_code == 303
    assert not (data.parent / sample['audio_path']).exists()
    with connect(data) as db:
        assert db.execute('SELECT attribution_person_id,attribution_status,attribution_decider FROM speakers WHERE id=?', (speaker,)).fetchone()[:] == (None,'confirmed','human')
        assert db.execute('SELECT person_id,status,decider FROM attributions WHERE speaker_id=? ORDER BY id DESC', (speaker,)).fetchone()[:] == (None,'confirmed','human')
        assert _voiceprint(db, source) is None
        assert db.execute('SELECT deleted_at FROM persons WHERE id=?', (source,)).fetchone()[0]
    fresh_speaker, fresh_recording, original = speaker_fixture(data, 14)
    fresh = seed(data, fresh_speaker, fresh_recording, original, vector=(-1, 0))
    with connect(data) as db:
        assert db.execute('SELECT unknown_number FROM persons WHERE id=?', (fresh,)).fetchone()[0] == 2
    drain(data)
    with connect(data) as db:
        assert db.execute('SELECT attribution_person_id FROM speakers WHERE id=?', (speaker,)).fetchone()[0] is None


def test_recording_delete_keeps_audio_embedding_provenance_and_playback(platform):
    app, data = platform
    client, source, target, sample, speaker, recording = setup_people(app, data)
    assert label(client, data, speaker, 'confirm').status_code == 303
    with connect(data) as db:
        sample = dict(db.execute('SELECT * FROM voice_samples WHERE id=?', (sample['id'],)).fetchone())
        vector = _voiceprint(db, source).copy()
    path = data.parent / sample['audio_path']
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert post(client, f'/recordings/{recording}/delete').status_code == 422
    assert post(client, f'/recordings/{recording}/delete', confirmed='yes').status_code == 303
    with connect(data) as db:
        retained = db.execute('SELECT * FROM voice_samples WHERE id=?', (sample['id'],)).fetchone()
        assert retained['speaker_id'] is None and retained['confirmation_id'] is None
        assert retained['embedding'] == sample['embedding']
        assert retained['provenance'] == 'Human confirmation'
        assert np.array_equal(_voiceprint(db, source), vector)
        assert db.execute('SELECT recording_id FROM sample_sources WHERE sample_id=?', (sample['id'],)).fetchone()[0] == recording
        assert not db.execute('PRAGMA foreign_key_check').fetchall()
        assert not db.execute('SELECT * FROM speakers WHERE recording_id=?', (recording,)).fetchall()
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    assert client.get(f"/samples/{sample['id']}/audio").status_code == 200
    page = client.get(f'/persons/{source}').text
    assert '已删除' in page and '人工确认' in page
    assert f"确认记录 {sample['confirmation_id']}" in page
    migrate(data)
    assert path.exists()


def test_tabs_stats_duplicates_and_source_detail(platform):
    app, data = platform
    client, source, target, sample, speaker, recording = setup_people(app, data)
    page = client.get('/persons?tab=unknown').text
    assert '最近出现 2026-12-19' in page and '1 条归属录音' in page
    assert f'/persons/{source}' in page
    detail = client.get(f'/persons/{source}').text
    assert '可能重复' in detail and '1.000000' in detail and '源录音' in detail and 'controls' in detail
    assert f'/persons/{target}' in client.get('/persons?tab=named').text
    with connect(data) as db:
        db.execute('UPDATE voice_samples SET embedding=? WHERE person_id=?', (np.array([-1,0],dtype='<f4').tobytes(),target))
    assert '暂无高于复核下限' in client.get(f'/persons/{source}').text


@pytest.mark.parametrize('path', ['/persons/1','/samples/1','/recordings/1/delete'])
def test_mutations_need_csrf(platform, path):
    app, data = platform
    assert app.test_client().post(path).status_code == 400  # no CSRF token
    assert browser(app).post(path, data={'action':'delete','confirmed':'yes'}).status_code == 400


def test_file_cleanup_resumes_after_committed_intent(platform):
    app, data = platform
    directory = data / 'voice-samples'
    directory.mkdir(exist_ok=True)
    orphan = directory / 'pending.wav'
    orphan.write_bytes(b'pending')
    with connect(data) as db:
        db.execute('INSERT INTO file_deletions VALUES (?,?)', (str(orphan.relative_to(data.parent)), 'voice-samples'))
    cleanup_files(data)
    assert not orphan.exists()
    cleanup_files(data)


def test_merge_invalid_target_rolls_back_and_retired_target_rejected(platform):
    app, data = platform
    client, source, target, sample, speaker, recording = setup_people(app, data)
    for invalid in (source, 99999):
        assert post(client, f'/persons/{source}', action='merge', target=invalid, confirmed='yes').status_code == 422
    with connect(data) as db:
        assert db.execute('SELECT person_id FROM voice_samples WHERE id=?', (sample['id'],)).fetchone()[0] == source
        db.execute('UPDATE persons SET retired_at=CURRENT_TIMESTAMP WHERE id=?', (target,))
    assert post(client, f"/samples/{sample['id']}", action='move', target=target).status_code == 422


def test_person_delete_guards_latest_history_when_cache_differs(platform):
    app, data = platform
    client, source, target, sample, speaker, recording = setup_people(app, data)
    with connect(data) as db:
        db.execute('UPDATE speakers SET attribution_person_id=NULL WHERE id=?', (speaker,))
    assert post(client, f'/persons/{source}', action='delete', confirmed='yes').status_code == 303
    with connect(data) as db:
        assert db.execute('SELECT attribution_status,attribution_decider FROM speakers WHERE id=?', (speaker,)).fetchone()[:] == ('confirmed','human')
        assert db.execute('SELECT person_id FROM attributions WHERE speaker_id=? ORDER BY id DESC', (speaker,)).fetchone()[0] is None


def test_processing_recording_cannot_be_deleted(platform):
    app, data = platform
    client, source, target, sample, speaker, recording = setup_people(app, data)
    with connect(data) as db:
        db.execute("UPDATE recordings SET status='processing' WHERE id=?", (recording,))
    assert post(client, f'/recordings/{recording}/delete', confirmed='yes').status_code == 422
    with connect(data) as db:
        assert db.execute('SELECT COUNT(*) FROM voice_samples').fetchone()[0] == 2


def test_delete_audio_failure_is_recoverable(platform, monkeypatch):
    app, data = platform
    client, source, target, sample, speaker, recording = setup_people(app, data)
    from pathlib import Path
    unlink = Path.unlink

    def failed_unlink(path, *args, **kwargs):
        if path.name == Path(sample['audio_path']).name:
            raise OSError('simulated unlink failure')
        return unlink(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, 'unlink', failed_unlink)
        assert post(client, f"/samples/{sample['id']}", action='remove', confirmed='yes').status_code == 503
    with connect(data) as db:
        assert db.execute('SELECT COUNT(*) FROM file_deletions').fetchone()[0] == 1
        assert db.execute('SELECT COUNT(*) FROM voice_samples WHERE id=?', (sample['id'],)).fetchone()[0] == 0
    drain(data)
    assert not (data.parent / sample['audio_path']).exists()
