import json
import sqlite3
import subprocess

import pytest

from test_upload import platform, audio_files, upload
from voiceprint.worker import STAGES, Worker
from voiceprint.identification import route_speaker


def browser(app):
    # There are no accounts; tests only need a known CSRF token.
    app.config['CSRF_TOKEN'] = 'test-csrf'
    return app.test_client()


def stub(stage, original, work):
    if stage == 'quality':
        spans = json.loads((work / 'transcript.json').read_text())
        for span in spans:
            span['quality_score'] = .8
        (work / 'transcript.json').write_text(json.dumps(spans))
        (work / 'noise-profile.json').write_text(json.dumps(dict(quality_score=.8, speech_ratio=.8, noise_floor_dbfs=-40.0)))
    if stage == 'asr':
        (work / 'transcript.json').write_text(json.dumps([
            dict(start=0, end=0.8, speaker=0, text='你好 hello', overlap=True)]))
    if stage == 'embedding':
        (work / 'speaker-embeddings.json').write_text(json.dumps({'model': 'test-cam++-v1', 'speakers': {}}))


def test_upload_processing_ready_and_original_playback(platform, audio_files):
    app, data = platform
    client = browser(app)
    upload(client, 'test-csrf', audio_files['wav'])
    assert '排队中' in client.get('/').text
    def stage(name, original, work):
        assert '分析中…' in client.get('/').text
        stub(name, original, work)
    with Worker(data, runner=stage) as worker:
        assert worker.process_next()
        assert not worker.process_next()
    assert '1 段需确认' in client.get('/').text  # SPEC 4.1: list shows N 段需确认 when N>0
    page = client.get('/recordings/1')
    assert page.status_code == 200
    assert '你好 hello' in page.text and '重叠语音' in page.text
    assert 'data-start="0.0"' in page.text
    assert client.get('/recordings/1/audio').data == audio_files['wav']
    assert client.get('/recordings/1/audio', headers={'Range': 'bytes=0-9'}).status_code == 206
    assert list((data / 'processing').iterdir()) == []


@pytest.mark.parametrize('scores,clean,expected', [
    ([], 4, 'auto-enrollment'),
        ([.49], 4, 'auto-enrollment'),
    ([.50], 4, 'agent-review'),
    ([.79], 4, 'agent-review'),
    ([.80], 3, 'auto'),
    ([.91], 2.99, 'agent-review'),
    ([.80, .85], 4, 'auto'),
    ([.50, .79], 4, 'agent-review'),
        ([.50], 2, 'agent-review'),
])
def test_every_spec_routing_boundary(scores, clean, expected):
    settings = dict(t_high=.80, t_low=.50, s_min=3)
    result = route_speaker(scores, clean, settings, enrollment_gate=True)
    assert result.tier == expected


def test_failed_enrollment_gate_is_unidentified():
    result = route_speaker([], 3, dict(t_high=.80, t_low=.50, s_min=3), enrollment_gate=False)
    assert result.tier == 'unidentified'


@pytest.mark.parametrize('duration', [2.999, 3, 5.09, 10, 12, 'truncated'])
def test_voice_sample_can_combine_short_gated_segments(platform, audio_files, duration):
    truncated = duration == 'truncated'
    duration = 5 if truncated else duration
    app, data = platform
    client = browser(app)
    long_audio = data / 'long-test.wav'
    subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-f', 'lavfi', '-i',
                    'sine=frequency=440:duration=12', '-y', str(long_audio)], check=True)
    upload(client, 'test-csrf', long_audio.read_bytes())
    def stage(name, original, work):
        if name == 'decode':
            subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-i', str(original), '-ac', '1', '-ar', '16000',
                            '-c:a', 'pcm_s16le', '-y', str(work / 'original.wav')], check=True)
            if truncated:
                import wave
                with wave.open(str(work / 'original.wav'), 'wb') as audio:
                    audio.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
                    audio.writeframes(b'\0' * 32000)
        stub(name, original, work)
        if name in ('asr', 'quality'):
            (work / 'transcript.json').write_text(json.dumps([
                dict(start=0, end=duration / 3, speaker=0, text='a', overlap=False, quality_score=.8),
                dict(start=duration / 3, end=2 * duration / 3, speaker=0, text='b', overlap=False, quality_score=.8),
                dict(start=2 * duration / 3, end=duration, speaker=0, text='c', overlap=False, quality_score=.8),
            ]))
        if name == 'embedding':
            (work / 'speaker-embeddings.json').write_text(json.dumps({
                'model': '3d-speaker-cam++:e4b6ede7ce16997aff4ae69fbca1f0175e2afede',
                'speakers': {'0': [1, 0]}}))
    with Worker(data, runner=stage) as worker:
        worker.process_next()
    with sqlite3.connect(data / 'recordings.sqlite3') as db:
        row = db.execute('SELECT duration,source_segments FROM voice_samples').fetchone()
        if truncated:
            assert db.execute('SELECT status FROM recordings').fetchone()[0] == 'failed'
            assert db.execute('SELECT COUNT(*) FROM persons').fetchone()[0] == 0
            assert row is None
            assert list((data / 'voice-samples').glob('*.wav')) == []
            return
        assert db.execute('SELECT status FROM recordings').fetchone()[0] == 'ready'
        if duration < 3:
            assert row is None
            assert db.execute('SELECT COUNT(*) FROM persons').fetchone()[0] == 0
            assert db.execute('SELECT attribution_person_id FROM speakers').fetchone()[0] is None
            return
        assert row[0] == pytest.approx(duration, abs=1 / 16000)
        assert len(json.loads(row[1])) == 3
    assert ('短种子' in client.get('/persons').text) == (duration < 10)
    # A different recording is scored against the already-enrolled library.
    subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-f', 'lavfi', '-i',
                    'sine=frequency=450:duration=12', '-y', str(long_audio)], check=True)
    upload(client, 'test-csrf', long_audio.read_bytes(), filename='second.wav')
    with Worker(data, runner=stage, scorer=lambda left, right: .80) as worker:
        assert worker.process_next()
    with sqlite3.connect(data / 'recordings.sqlite3') as db:
        assert db.execute('SELECT tier,attribution_status FROM speakers WHERE recording_id=2').fetchone() == ('Auto', 'confirmed')
        assert db.execute('SELECT COUNT(*) FROM voice_samples').fetchone()[0] == 1
        assert db.execute('SELECT library_version FROM library_state').fetchone()[0] == 1


def test_worker_enrolls_clean_original_samples_and_freezes_recording_library(platform, audio_files):
    app, data = platform
    client = browser(app)
    long_audio = data / 'long-test.wav'
    subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-f', 'lavfi', '-i',
                    'sine=frequency=440:duration=24', '-y', str(long_audio)], check=True)
    upload(client, 'test-csrf', long_audio.read_bytes())
    def stage(name, original, work):
        if name == 'decode':
            subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-i', str(original), '-ac', '1', '-ar', '16000',
                            '-c:a', 'pcm_s16le', '-y', str(work / 'original.wav')], check=True)
        stub(name, original, work)
        if name == 'asr':
            (work / 'transcript.json').write_text(json.dumps([
                dict(start=0, end=12, speaker=0, text='first', overlap=False),
                dict(start=12, end=24, speaker=1, text='second', overlap=False),
            ]))
        if name == 'quality':
            (work / 'transcript.json').write_text(json.dumps([
                dict(start=0, end=12, speaker=0, text='first', overlap=False, quality_score=.8),
                dict(start=12, end=24, speaker=1, text='second', overlap=False, quality_score=.8),
            ]))
        if name == 'embedding':
            (work / 'speaker-embeddings.json').write_text(json.dumps({
                'model': '3d-speaker-cam++:e4b6ede7ce16997aff4ae69fbca1f0175e2afede', 'speakers': {'0': [1, 0], '1': [0, 1]}}))
    with Worker(data, runner=stage, scorer=lambda left, right: .1) as worker:
        assert worker.process_next()
    with sqlite3.connect(data / 'recordings.sqlite3') as db:
        people = db.execute('SELECT unknown_number,display_name FROM persons ORDER BY unknown_number').fetchall()
        assert people == [(1, '未知人物 1'), (2, '未知人物 2')]
        assert db.execute('SELECT COUNT(*) FROM voice_samples').fetchone()[0] == 2
        assert db.execute('SELECT library_version FROM library_state').fetchone()[0] == 2
        assert db.execute("SELECT COUNT(*) FROM candidates").fetchone()[0] == 0
        samples = db.execute('SELECT duration,model_identity,provenance,audio_path FROM voice_samples').fetchall()
        assert all(row[0] >= 10 and row[0] <= 30 for row in samples)
        assert all(row[1:] == ('3d-speaker-cam++:e4b6ede7ce16997aff4ae69fbca1f0175e2afede', 'Auto-enrollment', row[3]) for row in samples)
    page = client.get('/recordings/1').text
    assert '人工复核' in page and '未知人物 1' in page
    assert client.get('/persons').status_code == 200



@pytest.mark.parametrize('failed_stage', STAGES)
def test_stage_failure_and_retry(platform, audio_files, failed_stage):
    app, data = platform
    client = browser(app)
    upload(client, 'test-csrf', audio_files['wav'])
    calls = []
    def fail(stage, original, work):
        calls.append(stage)
        (work / 'temporary.wav').write_bytes(b'temporary')
        if stage == failed_stage:
            raise RuntimeError('forced model failure')
        stub(stage, original, work)
    with Worker(data, runner=fail) as worker:
        worker.process_next()
        page = client.get('/').text
        assert '分析失败' in page and '可重新分析' in page
        assert 'forced model failure' not in page and 'RuntimeError' not in page
        assert '你好 hello' not in client.get('/recordings/1').text
        assert list((data / 'processing').iterdir()) == []
        assert calls == list(STAGES[:STAGES.index(failed_stage) + 1])
        assert client.post('/recordings/1/retry', data={'csrf': 'wrong'}).status_code == 400
        assert client.post('/recordings/1/retry', data={'csrf': 'test-csrf'}).status_code == 303
        worker.runner = stub
        worker.process_next()
    assert '1 段需确认' in client.get('/').text  # SPEC 4.1: list shows N 段需确认 when N>0
    assert client.post('/recordings/1/retry', data={'csrf': 'test-csrf'}).status_code == 422
    with sqlite3.connect(data / 'recordings.sqlite3') as db:
        assert db.execute('SELECT COUNT(*) FROM segments').fetchone()[0] == 1


def test_fifo_single_owner_and_interruption_recovery(platform, audio_files):
    app, data = platform
    client = browser(app)
    upload(client, 'test-csrf', audio_files['wav'])
    with sqlite3.connect(data / 'recordings.sqlite3') as db:
        db.execute("""INSERT INTO recordings(content_hash, filename,title,uploaded_at,duration,original_path)
            VALUES ('second','second.wav','第二份','2999-01-01T00:00:00',1,'originals/second')""")
        original = db.execute('SELECT original_path FROM recordings WHERE id=1').fetchone()[0]
    (data / 'originals/second').write_bytes(audio_files['wav'])
    order = []
    def runner(stage, path, work):
        if stage == 'decode':
            order.append(path.name)
        stub(stage, path, work)
    with Worker(data, runner=runner) as worker:
        with pytest.raises(RuntimeError, match='already owns'):
            with Worker(data):
                pass
        worker.process_next()
        worker.process_next()
    assert order == [original.split('/')[-1], 'second']
    with sqlite3.connect(data / 'recordings.sqlite3') as db:
        db.execute("UPDATE recordings SET status='processing',failure_stage='asr' WHERE id=1")
    leftover = data / 'processing/recording-interrupted'
    leftover.mkdir()
    (leftover / 'decoded.wav').write_bytes(b'crash leftover')
    with Worker(data, runner=stub):
        page = client.get('/').text
        assert '分析被中断，可重新分析' in page and 'Worker interrupted' not in page
        assert not leftover.exists()


def test_transcript_rejects_invalid_output_atomically(platform, audio_files):
    app, data = platform
    client = browser(app)
    upload(client, 'test-csrf', audio_files['wav'])
    def invalid(stage, original, work):
        stub(stage, original, work)
        if stage == 'asr':
            (work / 'transcript.json').write_text('[{"start":0,"end":999}]')
    with Worker(data, runner=invalid) as worker:
        worker.process_next()
    page = client.get('/').text
    assert '分析出错，可重新分析' in page and 'persist' not in page
    with sqlite3.connect(data / 'recordings.sqlite3') as db:
        assert db.execute('SELECT COUNT(*) FROM speakers').fetchone()[0] == 0
    assert list((data / 'processing').iterdir()) == []


def test_missing_recording_and_audio_answer_404(platform):
    app, data = platform
    client = app.test_client()
    assert client.get('/recordings/999').status_code == 404
    assert client.get('/recordings/999/audio').status_code == 404



def test_retry_joins_tail_of_arrival_queue(platform, audio_files):
    app, data = platform
    client = browser(app)
    upload(client, 'test-csrf', audio_files['wav'])
    def fail(stage, original, work):
        raise RuntimeError('forced')
    with Worker(data, runner=fail) as worker:
        worker.process_next()
    # Upload a distinct Recording after the first attempt fails.
    upload(client, 'test-csrf', audio_files['mp3'], filename='second.mp3')
    assert client.post('/recordings/1/retry', data={'csrf':'test-csrf'}).status_code == 303
    seen = []
    def runner(stage, original, work):
        if stage == 'decode':
            with sqlite3.connect(data / 'recordings.sqlite3') as db:
                seen.append(db.execute("SELECT id FROM recordings WHERE status='processing'").fetchone()[0])
        stub(stage, original, work)
    with Worker(data, runner=runner) as worker:
        worker.process_next()
        worker.process_next()
    assert seen == [2, 1]
