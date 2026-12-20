"""Ticket 03 regressions through upload, worker, retry and rendered pages."""
import json
import re

import pytest

from test_upload import audio_files, upload
from test_processing import browser, stub
from voiceprint.app import create_app
from voiceprint.storage import connect
from voiceprint.worker import STAGES, Worker


@pytest.fixture
def platform(tmp_path, monkeypatch):
    monkeypatch.delenv('VOICEPRINT_LIBRARY_FEATURES', raising=False)
    data = tmp_path / 'platform'
    return create_app(data), data


@pytest.mark.parametrize('failed_stage', (*STAGES, 'persist'))
def test_private_failure_details_and_retry(platform, audio_files, failed_stage, caplog):
    app, data = platform
    client = browser(app)
    upload(client, 'test-csrf', audio_files['wav'])

    def fail(stage, original, work):
        stub(stage, original, work)
        if stage == failed_stage:
            raise RuntimeError('private diagnostic log tail')
        if failed_stage == 'persist' and stage == 'embedding':
            (work / 'noise-profile.json').write_text(json.dumps({'quality_score': 2}))

    reason = ('无法读取该音频文件，请确认文件完整，可重新分析'
              if failed_stage == 'decode' else '分析出错，可重新分析')
    with Worker(data, runner=fail) as worker:
        assert worker.process_next()
        with connect(data) as db:
            row = db.execute('SELECT * FROM recordings').fetchone()
            assert row['failure_stage'] == failed_stage
            assert ('ValueError' if failed_stage == 'persist' else 'RuntimeError') in row['failure_reason']
        assert failed_stage in caplog.text
        assert ('Invalid Noise profile quality' if failed_stage == 'persist'
                else 'private diagnostic log tail') in caplog.text
        for path in ('/', '/recordings/1'):
            html = client.get(path).text
            assert reason in html
            assert '分析失败' in html
            # CSS selectors such as .overlap are unrelated to diagnostics.
            visible = re.sub(r'<style>.*?</style>', '', html, flags=re.S)
            for private in (*STAGES, 'persist', 'RuntimeError', 'ValueError', 'private diagnostic log tail'):
                assert private not in visible
        assert client.post('/recordings/1/retry', data={'csrf': 'test-csrf'}).status_code == 303
        worker.runner = stub
        assert worker.process_next()
    assert '已分析' in client.get('/recordings/1').text


@pytest.mark.parametrize('stage', ('decode', 'asr', None))
def test_startup_interruption(platform, audio_files, caplog, stage):
    app, data = platform
    client = browser(app)
    upload(client, 'test-csrf', audio_files['wav'])
    with connect(data) as db:
        db.execute("UPDATE recordings SET status='processing',failure_stage=?", (stage,))
    with Worker(data, runner=stub) as worker:
        for path in ('/', '/recordings/1'):
            html = client.get(path).text
            assert '分析被中断，可重新分析' in html
            assert 'Worker interrupted' not in html
        with connect(data) as db:
            row = db.execute('SELECT * FROM recordings').fetchone()
            assert row['failure_stage'] == (stage or 'worker')
            assert 'Worker interrupted' in row['failure_reason']
        assert (stage or 'worker') in caplog.text
        assert client.post('/recordings/1/retry', data={'csrf': 'test-csrf'}).status_code == 303
        assert worker.process_next()
    assert '已分析' in client.get('/recordings/1').text


def test_upload_during_processing_and_fresh_browser(platform, audio_files):
    app, data = platform
    client = browser(app)
    upload(client, 'test-csrf', audio_files['wav'])

    def runner(stage, original, work):
        if stage == 'decode':
            assert upload(client, 'test-csrf', audio_files['mp3'], filename='second.mp3').status_code == 303
            fresh = browser(create_app(data))
            for browser in (client, fresh):
                assert '分析中…' in browser.get('/recordings/1').text
                assert '排队中' in browser.get('/recordings/2').text
                html = browser.get('/').text
                assert '分析中…' in html and '排队中' in html
                assert '<progress' not in html
                assert '预计' not in html and '排第' not in html
        stub(stage, original, work)

    with Worker(data, runner=runner) as worker:
        assert worker.process_next()
        worker.runner = stub
        assert worker.process_next()
    html = browser(create_app(data)).get('/').text
    assert html.count('class="recording-row"') == 2 and '1 段需确认' in html


def test_no_speech_is_completed_with_player(platform, audio_files):
    app, data = platform
    client = browser(app)
    upload(client, 'test-csrf', audio_files['wav'])

    def silence(stage, original, work):
        stub(stage, original, work)
        if stage == 'asr':
            (work / 'transcript.json').write_text('[]')

    with Worker(data, runner=silence) as worker:
        assert worker.process_next()
    assert '未检测到语音' in client.get('/').text
    html = client.get('/recordings/1').text
    assert '未检测到语音' in html
    assert '<audio' in html and '本段人员' not in html
    with connect(data) as db:
        assert db.execute('SELECT status FROM recordings').fetchone()['status'] == 'ready'
