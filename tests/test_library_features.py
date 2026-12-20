import json
import secrets

import numpy as np
import pytest
from scripts.library_checks import blocked_routes, library_dump as deterministic_library_dump

from test_labeling import label, speaker_fixture
from test_processing import browser, stub
from test_upload import audio_files, platform, upload
from voiceprint.app import create_app
from voiceprint.storage import connect
from voiceprint.worker import Worker


def test_disabled_routes_answer_404(platform, monkeypatch):
    enabled, data = platform
    monkeypatch.delenv('VOICEPRINT_LIBRARY_FEATURES')
    disabled = create_app(data)
    disabled_rules = {rule.endpoint for rule in disabled.url_map.iter_rules()}
    for rule in enabled.url_map.iter_rules():
        if (rule.rule.startswith(('/persons', '/samples', '/speakers/'))
                or '/persons/' in rule.rule):
            assert rule.endpoint not in disabled_rules
    routes, methods = blocked_routes(enabled)
    assert routes
    client = disabled.test_client()
    for path in sorted(routes):
        for method in sorted(methods):
            response = client.open(path, method=method)
            assert response.status_code == 404, (path, method, response.status_code)


def test_disabled_pages_render_with_existing_library_and_all_recording_states(platform, monkeypatch):
    enabled, data = platform
    speaker, recording, _ = speaker_fixture(data)
    assert label(browser(enabled), data, speaker, 'create', name='库内测试人物').status_code == 303
    with connect(data) as db:
        for state in ('queued', 'processing', 'failed'):
            db.execute("""INSERT INTO recordings(content_hash,filename,title,uploaded_at,duration,status,original_path)
                VALUES (?,'test.wav',?,'2026-12-19',1,?,'originals/test.wav')""", (state, state, state))
    monkeypatch.delenv('VOICEPRINT_LIBRARY_FEATURES')
    app = create_app(data)
    app.testing = True
    client = browser(app)
    for path, code in [('/', 200), ('/missing', 404),
                       ('/recordings/search?q=test', 200),
                       *((f'/recordings/{identifier}', 200) for identifier in range(recording, recording + 4))]:
        response = client.get(path)
        assert response.status_code == code
        if path != '/recordings/search?q=test':
            assert '<main>' in response.text
        for marker in ('href="/persons', '人物库', '声纹库',
                       'class="speaker-card', '声纹分', '置信档', '核对说话人', '库内测试人物'):
            assert marker not in response.text
    assert '说话人 1' in client.get(f'/recordings/{recording}').text


def library_dump(data):
    tables = {'persons', 'voice_samples', 'attributions', 'candidates'}
    with connect(data) as db:
        result = deterministic_library_dump(db)
    assert all(f'INSERT INTO "{table}" VALUES'.encode() in result for table in tables)
    return result


def test_disabled_worker_persists_embeddings_without_writing_library(platform, audio_files, monkeypatch):
    enabled, data = platform
    speaker, _, _ = speaker_fixture(data)
    assert label(browser(enabled), data, speaker, 'create', name='库内测试人物').status_code == 303
    with connect(data) as db:
        db.execute('INSERT INTO candidates SELECT ?, id, .8, 1 FROM persons', (speaker,))
    before = library_dump(data)
    monkeypatch.delenv('VOICEPRINT_LIBRARY_FEATURES')
    app = create_app(data)
    assert upload(browser(app), 'test-csrf', audio_files['wav']).status_code == 303

    def stage(name, original, work):
        stub(name, original, work)
        if name == 'embedding':
            (work / 'speaker-embeddings.json').write_text(json.dumps({
                'model': 'different-model', 'speakers': {'0': [3, 4]},
            }))

    with Worker(data, runner=stage) as worker:
        assert worker.process_next()
    assert library_dump(data) == before
    with connect(data) as db:
        row = db.execute("""SELECT r.status,s.embedding,s.tier FROM recordings r
            JOIN speakers s ON s.recording_id=r.id ORDER BY r.id DESC LIMIT 1""").fetchone()
        assert row['status'] == 'ready' and row['tier'] is None
        np.testing.assert_array_equal(np.frombuffer(row['embedding'], dtype='<f4'), np.array([.6,.8], dtype='<f4'))


def test_disabled_idle_worker_backfills_without_rescoring(platform, monkeypatch):
    _, data = platform
    _, recording, _ = speaker_fixture(data)
    monkeypatch.delenv('VOICEPRINT_LIBRARY_FEATURES')

    def unexpected_rescore(*args, **kwargs):
        pytest.fail('Disabled worker attempted Library rescoring')

    monkeypatch.setattr('voiceprint.rescoring.rescore_next', unexpected_rescore)
    with Worker(data, runner=stub) as worker:
        assert worker.process_next()
        assert not worker.process_next()
    with connect(data) as db:
        profile = db.execute('SELECT noise_profile FROM recordings WHERE id=?', (recording,)).fetchone()[0]
        assert json.loads(profile)['quality_score'] == .8
