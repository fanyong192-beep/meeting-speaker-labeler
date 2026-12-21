import json
import math
import wave

import pytest

from test_upload import platform, audio_files, upload
from test_processing import browser, stub
from voiceprint.quality import analyze, clean_seconds, set_threshold
from voiceprint.storage import connect
from voiceprint.worker import Worker


def test_clean_speech_excludes_overlap_low_quality_and_duplicate_time():
    spans = [dict(start=0, end=4, quality_score=.8, overlap=False),
             dict(start=3, end=5, quality_score=.5, overlap=False),
             dict(start=5, end=9, quality_score=.99, overlap=True),
             dict(start=9, end=12, quality_score=.49, overlap=False),
             dict(start=12, end=14, quality_score=None, overlap=False)]
    assert clean_seconds(spans, .5) == 5
    assert clean_seconds(spans, .8) == 4
    assert clean_seconds([], .5) == 0


def test_existing_ready_backfill_and_runtime_threshold(platform, audio_files):
    app, data = platform
    client = browser(app)
    upload(client, 'test-csrf', audio_files['wav'])
    with Worker(data, runner=stub) as worker:
        worker.process_next()
    with connect(data) as db:
        speaker_id = db.execute('SELECT id FROM speakers').fetchone()[0]
        db.execute('UPDATE segments SET overlap=0,quality_score=NULL')
        db.execute('UPDATE recordings SET noise_profile=NULL')
    with Worker(data, runner=stub) as worker:
        assert worker.process_next()
        assert not worker.process_next()
    page = client.get('/recordings/1').text
    assert 'speaker-card' in page and '播放干净语音' in page
    assert '干净语音 0.80 秒' in page
    assert '· 良好' in client.get('/').text
    set_threshold(data, .9)
    assert '干净语音 0.00 秒' in client.get('/recordings/1').text
    assert '音质较差' in client.get('/recordings/1').text
    assert '播放干净语音' not in client.get('/recordings/1').text
    assert '· 较差' in client.get('/').text
    with connect(data) as db:
        assert db.execute('SELECT id FROM speakers').fetchone()[0] == speaker_id
        assert db.execute('SELECT COUNT(*) FROM quality_setting_history').fetchone()[0] == 1
    for invalid in (math.nan, math.inf, -.1, 1.1):
        with pytest.raises(ValueError):
            set_threshold(data, invalid)


def test_real_quality_silence_noise_and_speech(tmp_path):
    import numpy as np
    rate = 16000
    rng = np.random.default_rng(42)
    noise = rng.normal(0, .003, rate)
    speech = .2 * np.sin(np.arange(rate) * 2 * np.pi * 440 / rate) + noise
    for name, samples in [('speech', np.concatenate([noise, speech])),
                          ('noise', np.tile(noise, 2)), ('silence', np.zeros(rate * 2))]:
        path = tmp_path / f'{name}.wav'
        with wave.open(str(path), 'wb') as out:
            out.setparams((1, 2, rate, 0, 'NONE', 'not compressed'))
            out.writeframes((samples * 32767).astype('<i2').tobytes())
        spans = [dict(start=1, end=2)]
        profile = analyze(path, spans)
        assert 0 <= profile['quality_score'] <= 1
        if name == 'speech':
            assert spans[0]['quality_score'] > .9
        else:
            assert spans[0]['quality_score'] < .1
        if name == 'silence':
            assert analyze(path, [])['quality_score'] == 0


def test_backfill_failure_keeps_transcript_and_does_not_spin(platform, audio_files):
    app, data = platform
    client = browser(app)
    upload(client, 'test-csrf', audio_files['wav'])
    with Worker(data, runner=stub) as worker:
        worker.process_next()
    with connect(data) as db:
        db.execute('UPDATE recordings SET noise_profile=NULL')
    def fail(*args):
        raise RuntimeError('forced quality failure')
    with Worker(data, runner=fail) as worker:
        assert worker.process_next()
        assert not worker.process_next()
    assert '你好 hello' in client.get('/recordings/1').text
    assert '底噪补算失败' in client.get('/').text


@pytest.mark.parametrize('overlaps,guard,minimum,expected', [
    ([], 0, .3, [(0, 10)]),
    ([(0, 2)], 0, .3, [(2, 10)]),
    ([(4, 6)], 0, .3, [(0, 4), (6, 10)]),
    ([(8, 12)], 0, .3, [(0, 8)]),
    ([(2, 3), (6, 7), (2.5, 4)], 0, .3, [(0, 2), (4, 6), (7, 10)]),
    ([(4, 6)], .15, .3, [(0, 3.85), (6.15, 10)]),
    ([(.2, 9.8)], 0, .3, []),
    ([(0, 10)], .15, .3, []),
])
def test_subtract_overlap(overlaps, guard, minimum, expected):
    from voiceprint.quality import subtract_overlap
    assert subtract_overlap(0, 10, overlaps, guard, minimum) == expected


def test_profile_scores_clean_pieces_independently(tmp_path):
    import numpy as np
    from voiceprint.quality import profile, clean_spans
    rate = 16000
    noise = np.random.default_rng(42).normal(0, .003, rate)
    loud = .2 * np.sin(np.arange(rate * 3) * 2 * np.pi * 440 / rate)
    with wave.open(str(tmp_path / 'original.wav'), 'wb') as out:
        out.setparams((1, 2, rate, 0, 'NONE', 'not compressed'))
        out.writeframes((np.concatenate([noise, loud]) * 32767).astype('<i2').tobytes())
    (tmp_path / 'transcript.json').write_text(json.dumps([
        dict(start=0, end=4, speaker=0, overlap=True)]))
    (tmp_path / 'overlap.json').write_text('[[1,4]]')
    profile(tmp_path)
    spans = json.loads((tmp_path / 'transcript.json').read_text())
    assert spans[0]['overlap'] is True
    assert spans[0]['quality_score'] > .5
    assert spans[0]['clean_subspans'][0]['quality_score'] < .1
    assert clean_spans(spans, .5) == []
    assert clean_seconds(spans, 0) == .85
    # The same retained overlap intervals can be reused with a new guard setting.
    (tmp_path / 'settings.json').write_text('{"overlap_guard_seconds":0.2}')
    profile(tmp_path)
    assert clean_seconds(json.loads((tmp_path / 'transcript.json').read_text()), 0) == .8


def test_recovered_pieces_persist_and_render(platform, audio_files):
    app, data = platform
    client = browser(app)
    upload(client, 'test-csrf', audio_files['wav'])
    def runner(stage, original, work):
        stub(stage, original, work)
        if stage == 'overlap':
            (work / 'overlap.json').write_text('[[0.4,0.5]]')
        if stage == 'quality':
            spans = json.loads((work / 'transcript.json').read_text())
            spans[0]['clean_subspans'] = [dict(start=0, end=.3, quality_score=.9)]
            (work / 'transcript.json').write_text(json.dumps(spans))
    with Worker(data, runner=runner) as worker:
        assert worker.process_next()
    with connect(data) as db:
        assert json.loads(db.execute('SELECT overlap_intervals FROM recordings').fetchone()[0]) == [[.4, .5]]
        assert db.execute('SELECT clean_speech_seconds FROM speakers').fetchone()[0] == .3
    page = client.get('/recordings/1').text
    assert '重叠语音' in page and '干净语音 0.30 秒' in page
    assert '播放干净语音' in page


def test_worker_replaces_old_library_references_without_guard(platform, audio_files, tmp_path):
    app, data = platform
    client = browser(app)
    upload(client, 'test-csrf', audio_files['wav'])
    with Worker(data, runner=stub) as worker:
        worker.process_next()
    with connect(data) as db:
        recording = db.execute('SELECT * FROM recordings').fetchone()
        speaker = db.execute('SELECT id FROM speakers').fetchone()[0]
        db.execute("INSERT INTO persons(kind,display_name,created_by) VALUES ('Named','保留的人物','human')")
        person = db.execute('SELECT id FROM persons').fetchone()[0]
        db.execute("INSERT INTO attributions(speaker_id,person_id,status,decider) VALUES (?,?,'confirmed','human')", (speaker, person))
    Worker(data).save_transcript(recording, [], dict(quality_score=.8))
    with connect(data) as db:
        assert db.execute('SELECT id FROM speakers').fetchone() is None
        assert db.execute('SELECT id FROM attributions').fetchone() is None
        assert db.execute('SELECT id FROM persons').fetchone()[0] == person
        assert db.execute('SELECT COUNT(*) FROM segments').fetchone()[0] == 0
        assert not db.execute('PRAGMA foreign_key_check').fetchall()


def test_waveform_reuses_quality_reads_and_has_bounded_storage(tmp_path, monkeypatch):
    import voiceprint.quality as quality
    path = tmp_path / 'peaks.wav'
    with wave.open(str(path), 'wb') as out:
        out.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
        out.writeframes(b'\x00\x40' * 16800)
    original = quality.chunks
    reads = []
    def tracked(audio, start=0, end=None):
        reads.append((start, end))
        yield from original(audio, start, end)
    monkeypatch.setattr(quality, 'chunks', tracked)
    result = quality.analyze(path, [dict(start=0, end=.5)])
    assert reads == [(0, None), (0, .5)]
    waveform = result['waveform']
    assert waveform == dict(version=1, peaks_per_second=10, duration=1.05, peaks='80' * 11)
    hourly = waveform | dict(duration=3600, peaks='80' * 36000)
    assert len(json.dumps(hourly).encode()) == 72069
    reads.clear()
    assert 'waveform' not in quality.analyze(path, [], waveform=False)
    assert reads == [(0, None)]


def test_waveform_persists_with_recording_and_deletes(platform, audio_files):
    app, data = platform
    client = browser(app)
    upload(client, 'test-csrf', audio_files['wav'])
    waveform = dict(version=1, peaks_per_second=10, duration=1, peaks='80' * 10)
    def runner(stage, original, work):
        stub(stage, original, work)
        if stage == 'quality':
            path = work / 'noise-profile.json'
            path.write_text(json.dumps(json.loads(path.read_text()) | dict(waveform=waveform)))
    with Worker(data, runner=runner) as worker:
        assert worker.process_next()
    with connect(data) as db:
        assert json.loads(db.execute('SELECT noise_profile FROM recordings').fetchone()[0])['waveform'] == waveform
    html = client.get('/recordings/1').text
    assert '80808080808080808080' in html
    for speed in ('0.75', '1', '1.25', '1.5', '2'):
        assert f'data-speed="{speed}"' in html
    response = client.get('/recordings/1/audio', headers={'Range': 'bytes=0-9'})
    assert response.status_code == 206 and response.data == audio_files['wav'][:10]
    assert client.post('/recordings/1/delete', data={'csrf': 'test-csrf', 'confirmed': 'yes'}).status_code == 303
    with connect(data) as db:
        assert db.execute('SELECT noise_profile FROM recordings').fetchall() == []


def test_quality_is_relative_to_noise_at_quiet_levels(tmp_path):
    import numpy as np
    from voiceprint.quality import DEFAULT_THRESHOLD
    rate = 16000
    rng = np.random.default_rng(22)
    noise = rng.normal(0, .001, rate * 2)
    speech = .02 * np.sin(np.arange(rate * 2) * 2 * np.pi * 220 / rate) + noise
    samples = np.concatenate([noise, speech])
    scores = []
    for gain in (1., .1):
        path = tmp_path / f'gain-{gain}.wav'
        with wave.open(str(path), 'wb') as audio:
            audio.setparams((1, 2, rate, 0, 'NONE', 'not compressed'))
            audio.writeframes((samples * gain * 32767).astype('<i2').tobytes())
        spans = [dict(start=2, end=4, overlap=False)]
        result = analyze(path, spans)
        scores.append(result['quality_score'])
        assert clean_seconds(spans, DEFAULT_THRESHOLD) == 2
    assert abs(scores[0] - scores[1]) < .06


@pytest.mark.parametrize('value,human,expected', [(.5, False, .3), (.5, True, .5), (.7, True, .7), (.7, False, .7)])
def test_quality_default_migration_preserves_human_choices(platform, audio_files, value, human, expected):
    from voiceprint.storage import migrate
    from voiceprint.quality import threshold
    app, data = platform
    client = browser(app)
    upload(client, 'test-csrf', audio_files['wav'])
    with Worker(data, runner=stub) as worker:
        worker.process_next()
    with connect(data) as db:
        db.execute("UPDATE quality_settings SET value=? WHERE name='quality_threshold'", (value,))
        db.execute('UPDATE segments SET overlap=0, quality_score=.3')
        if human:
            db.execute("INSERT INTO quality_setting_history(old_value,new_value,changed_by) VALUES (.8,?,'human')", (value,))
        db.execute('UPDATE speakers SET clean_speech_seconds=0')
    migrate(data)
    migrate(data)
    with connect(data) as db:
        assert threshold(db) == expected
        assert db.execute('SELECT clean_speech_seconds FROM speakers').fetchone()[0] == (.8 if expected == .3 else 0)
        history = db.execute('SELECT * FROM quality_setting_history ORDER BY id').fetchall()
        assert len(history) == int(human or value == .5)
        if not human and value == .5:
            assert (history[0]['old_value'], history[0]['new_value'], history[0]['changed_by']) == (.5, .3, 'migration-quality-v2')
        settings = dict(db.execute('SELECT name,value FROM identification_settings'))
        assert (settings['t_high'], settings['t_low'], settings['s_min']) == (.8, .5, 3.)


def test_fresh_quality_default(platform):
    from voiceprint.quality import DEFAULT_THRESHOLD, threshold
    _, data = platform
    with connect(data) as db:
        assert threshold(db) == DEFAULT_THRESHOLD == .3
        assert db.execute('SELECT COUNT(*) FROM quality_setting_history').fetchone()[0] == 0


@pytest.mark.parametrize('retained_overlaps', [None, '[[0.4,0.5]]'])
def test_v1_backfill_rescores_clean_pieces_and_preserves_identity(platform, audio_files, retained_overlaps):
    import shutil
    from voiceprint.quality import profile
    app, data = platform
    client = browser(app)
    upload(client, 'test-csrf', audio_files['wav'])
    with Worker(data, runner=stub) as worker:
        assert worker.process_next()
    with connect(data) as db:
        speaker = db.execute('SELECT id FROM speakers').fetchone()[0]
        segment = db.execute('SELECT id FROM segments').fetchone()[0]
        db.execute("UPDATE recordings SET noise_profile=?,overlap_intervals=?",
                   (json.dumps(dict(method='energy-snr-v1', quality_score=.9)), retained_overlaps))
        db.execute('UPDATE segments SET clean_subspans=?',
                   (json.dumps([dict(start=0, end=.4, quality_score=.9)]),))
        db.execute("UPDATE quality_settings SET value=0 WHERE name='overlap_guard_seconds'")
        before_attributions = [tuple(r) for r in db.execute('SELECT * FROM attributions')]
    set_threshold(data, .6)
    def runner(stage, original, work):
        if stage == 'decode':
            shutil.copyfile(original, work / 'original.wav')
        elif stage == 'quality':
            profile(work)
        else:
            pytest.fail(f'Backfill unexpectedly ran {stage}')
    with Worker(data, runner=runner) as worker:
        assert worker.process_next()
        assert not worker.process_next()
    with connect(data) as db:
        recording = db.execute('SELECT * FROM recordings').fetchone()
        assert recording['failure_stage'] is None
        assert json.loads(recording['noise_profile'])['method'] == 'energy-contrast-v2'
        row = db.execute('SELECT * FROM segments').fetchone()
        assert (row['id'], row['speaker_id'], row['text'], row['overlap']) == (segment, speaker, '你好 hello', 1)
        pieces = json.loads(row['clean_subspans'])
        assert [(p['start'], p['end']) for p in pieces] == ([(0., .4), (.5, .8)] if retained_overlaps else [(0, .4)])
        assert all(p['quality_score'] < .1 for p in pieces)
        assert db.execute('SELECT clean_speech_seconds FROM speakers').fetchone()[0] == 0
        assert [tuple(r) for r in db.execute('SELECT * FROM attributions')] == before_attributions
        assert db.execute("SELECT value FROM quality_settings WHERE name='quality_threshold'").fetchone()[0] == .6
    assert '· 较差' in client.get('/').text


def test_new_quality_gate_flows_into_identification_and_page(platform, tmp_path):
    from test_labeling import speaker_fixture
    from voiceprint.identification import enroll_recording
    from voiceprint.quality import refresh_clean_seconds
    app, data = platform
    speaker, recording, original = speaker_fixture(data, duration=4)
    work = tmp_path / 'embedding'
    work.mkdir()
    (work / 'speaker-embeddings.json').write_text(json.dumps(dict(model='test-cam++-v1', speakers={'0': [1, 0]})))
    with connect(data) as db:
        db.execute('UPDATE segments SET quality_score=.3')
        db.execute('UPDATE recordings SET noise_profile=?',
                   (json.dumps(dict(quality_score=.3, noise_floor_dbfs=-55, speech_ratio=1.)),))
        refresh_clean_seconds(db)
        assert db.execute('SELECT clean_speech_seconds FROM speakers WHERE id=?', (speaker,)).fetchone()[0] == 4
        enroll_recording(db, data, recording, work, original, original)
        assert db.execute('SELECT duration FROM voice_samples').fetchone()[0] == 4
    client = browser(app)
    assert '· 良好' in client.get('/').text
    set_threshold(data, .31)
    assert '· 较差' in client.get('/').text


def test_embedding_uses_quality_default_and_original_clean_pieces(tmp_path, monkeypatch):
    from contextlib import nullcontext
    import sys
    from types import SimpleNamespace
    import numpy as np
    from voiceprint import pipeline
    with wave.open(str(tmp_path / 'original.wav'), 'wb') as audio:
        audio.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
        audio.writeframes(b'\x00\x20' * 64000)
    (tmp_path / 'settings.json').write_text('{}')
    (tmp_path / 'transcript.json').write_text(json.dumps([
        dict(speaker=0, start=0, end=4, overlap=True, quality_score=.1,
             clean_subspans=[dict(start=1, end=3, quality_score=.3), dict(start=3, end=4, quality_score=.299999)])]))
    observed = []
    class Tensor:
        def detach(self):
            return self
        def cpu(self):
            return self
        def numpy(self):
            return np.array([1., 0.])
    def generate(**kwargs):
        observed.append(kwargs['input'])
        return [dict(spk_embedding=Tensor())]
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(inference_mode=nullcontext))
    monkeypatch.setitem(sys.modules, 'funasr.models.campplus.utils', SimpleNamespace(sv_chunk=lambda spans: spans))
    monkeypatch.setattr(pipeline, 'load_model', lambda name: SimpleNamespace(generate=generate))
    pipeline.embedding(tmp_path)
    assert len(observed) == 1 and len(observed[0]) == 32000
    assert np.all(observed[0] == .25)
    assert json.loads((tmp_path / 'speaker-embeddings.json').read_text())['speakers'] == {'0': [1., 0.]}


def test_clipping_still_rejects_overloaded_speech(tmp_path):
    import numpy as np
    rate = 16000
    noise = np.random.default_rng(22).normal(0, .001, rate)
    overloaded = np.tile(np.array([-1., 1.]), rate // 2)
    path = tmp_path / 'clipped.wav'
    with wave.open(str(path), 'wb') as audio:
        audio.setparams((1, 2, rate, 0, 'NONE', 'not compressed'))
        audio.writeframes((np.concatenate([noise, overloaded]) * 32767).astype('<i2').tobytes())
    spans = [dict(start=1, end=2)]
    assert analyze(path, spans)['quality_score'] == 0


@pytest.mark.parametrize('badge', [False, True])
def test_new_turn_clean_pieces_ignore_badge(tmp_path, badge):
    from voiceprint.quality import profile, clean_spans
    with wave.open(str(tmp_path / 'original.wav'), 'wb') as audio:
        audio.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
        audio.writeframes(b'\x00\x20' * 160000)
    (tmp_path / 'transcript.json').write_text(json.dumps([
        dict(start=0, end=10, speaker=0, overlap=badge)]))
    (tmp_path / 'overlap.json').write_text('[[4,4.2]]')
    profile(tmp_path)
    spans = json.loads((tmp_path / 'transcript.json').read_text())
    pieces = clean_spans(spans, 0)
    assert [(piece['start'], piece['end']) for piece in pieces] == [(0,3.85),(4.3500000000000005,10)]
    assert spans[0]['overlap'] == badge
