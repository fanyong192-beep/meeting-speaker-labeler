import json

import numpy as np
import pytest
import soundfile as sf

from voiceprint import pipeline
from test_upload import platform, audio_files


@pytest.mark.parametrize('kind', ['silence', 'room', 'loud', 'quiet', 'capped', 'transient', 'target'])
def test_constant_bounded_gain(tmp_path, kind):
    rng = np.random.default_rng(21)
    samples = np.sin(np.arange(32000) * 2 * np.pi * 200 / 16000) * .002
    if kind == 'silence':
        samples[:] = 0
    if kind == 'room':
        samples = rng.normal(0, 1e-5, len(samples))
    if kind == 'loud':
        samples *= 490
    if kind == 'capped':
        samples *= .5
    if kind == 'transient':
        samples[16000] = .8
    if kind == 'target':
        samples *= 4
    sf.write(tmp_path / 'original.wav', samples, 16000, subtype='FLOAT')
    before = (tmp_path / 'original.wav').read_bytes()
    pipeline.normalize(tmp_path)
    result, rate = sf.read(tmp_path / 'analysis.wav')
    gain = json.loads((tmp_path / 'gain.json').read_text())
    assert rate == 16000 and len(result) == len(samples)
    assert (tmp_path / 'original.wav').read_bytes() == before
    np.testing.assert_array_equal(result, samples.astype('float32') * gain['gain'])
    assert 1 <= gain['gain'] <= 32
    assert gain['peak_policy'] == 'float_headroom'
    assert gain['peak_ceiling_dbfs'] is None
    assert gain['output_samples_above_one'] == np.count_nonzero(abs(result) > 1)
    from scipy.signal import resample_poly
    output_peak = np.max(np.abs(resample_poly(result, 4, 1)))
    assert output_peak == pytest.approx(gain['output_true_peak'], abs=1e-6)
    if kind == 'transient':
        # Float WAV retains the transient and gives quiet speech the full gain.
        assert sf.info(tmp_path / 'analysis.wav').subtype == 'FLOAT'
        assert abs(result).max() > 1
        assert gain['gain'] == min(32, 10 ** ((gain['target_dbfs'] - gain['level_dbfs']) / 20))
    else:
        assert abs(result).max() < 1
    if kind in ('silence', 'room', 'loud'):
        assert gain['gain'] == 1
        assert (tmp_path / 'analysis.wav').read_bytes() == before
    if kind == 'quiet':
        assert gain['gain'] > 1
    if kind == 'capped':
        assert gain['gain'] == 32
    if kind == 'target':
        assert 1 < gain['gain'] < 32
        assert gain['output_level_dbfs'] == gain['target_dbfs'] == -18


@pytest.mark.parametrize('subtype, amplitude', [('PCM_16', .98), ('FLOAT', 2.0)])
def test_filtered_audio_preserves_float_headroom(tmp_path, subtype, amplitude):
    source = tmp_path / 'analysis.wav'
    output = tmp_path / 'denoised.wav'
    samples = np.sin(np.arange(16000) * 2 * np.pi * 200 / 16000) * amplitude
    sf.write(source, samples, 16000, subtype=subtype)
    pipeline.ffmpeg(source, output, 'anull')
    assert sf.info(output).subtype == subtype
    np.testing.assert_array_equal(sf.read(output)[0], sf.read(source)[0])


def test_decode_and_denoise_wiring(tmp_path, monkeypatch):
    import sys
    calls = []
    monkeypatch.setattr(pipeline, 'ffmpeg', lambda *args: calls.append(args))
    monkeypatch.setattr(pipeline, 'normalize', lambda work: calls.append(('normalize', work)))
    monkeypatch.setattr(sys, 'argv', ['pipeline', 'decode', 'upload.wav', str(tmp_path)])
    pipeline.main()
    assert calls == [(pipeline.Path('upload.wav'), tmp_path / 'original.wav'), ('normalize', tmp_path)]
    monkeypatch.setattr(sys, 'argv', ['pipeline', 'denoise', 'upload.wav', str(tmp_path)])
    pipeline.main()
    assert calls[-1][0] == tmp_path / 'analysis.wav'


def test_vad_reads_analysis(tmp_path, monkeypatch):
    sf.write(tmp_path / 'analysis.wav', np.full(16000, .01), 16000, subtype='FLOAT')
    sf.write(tmp_path / 'original.wav', np.zeros(16000), 16000)
    class Engine:
        def generate(self, input, **kwargs):
            np.testing.assert_allclose(input, .01)
            return [{'value': [[0, 1000]]}]
    monkeypatch.setattr(pipeline, 'load_model', lambda name: Engine())
    pipeline.vad(tmp_path)
    assert pipeline.read(tmp_path, 'vad.json') == [[0, 1]]


def test_backfill_keeps_decoded_original(platform, audio_files):
    from test_processing import browser, stub
    from test_upload import upload
    from voiceprint.storage import connect
    from voiceprint.worker import Worker
    app, data = platform
    upload(browser(app), 'test-csrf', audio_files['wav'])
    with Worker(data, runner=stub) as worker:
        assert worker.process_next()
    with connect(data) as db:
        db.execute('UPDATE recordings SET noise_profile=NULL')
    calls = []
    def runner(stage, original, work):
        calls.append(stage)
        if stage == 'decode':
            pipeline.ffmpeg(original, work / 'original.wav')
            pipeline.normalize(work)
        if stage == 'quality':
            from voiceprint.quality import profile
            before = (work / 'original.wav').read_bytes()
            # Poisoning the analysis copy cannot affect quality's original input.
            (work / 'analysis.wav').write_bytes(b'not audio')
            profile(work)
            assert (work / 'original.wav').read_bytes() == before
    with Worker(data, runner=runner) as worker:
        assert worker.backfill_next()
    assert calls == ['decode', 'quality']
    with connect(data) as db:
        assert db.execute('SELECT failure_stage FROM recordings').fetchone()[0] is None


def test_overlap_reads_analysis(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace
    class Engine:
        def run(self, *args):
            return [np.zeros((1, 600, 7))]
    monkeypatch.setitem(sys.modules, 'onnxruntime', SimpleNamespace(
        SessionOptions=SimpleNamespace, InferenceSession=lambda *args, **kwargs: Engine()))
    sf.write(tmp_path / 'analysis.wav', np.zeros(16000), 16000)
    pipeline.overlap(tmp_path)
    assert pipeline.read(tmp_path, 'overlap.json') == []


def test_embedding_opens_original(tmp_path):
    sf.write(tmp_path / 'original.wav', np.zeros(16000), 16000)
    (tmp_path / 'analysis.wav').write_bytes(b'invalid analysis audio')
    pipeline.write(tmp_path, 'transcript.json', [])
    pipeline.write(tmp_path, 'settings.json', {})
    pipeline.embedding(tmp_path)
    assert pipeline.read(tmp_path, 'speaker-embeddings.json')['speakers'] == {}


def test_measurement_uses_bounded_reads_and_retains_partial_frame(tmp_path, monkeypatch):
    count = 21 * 16000 + 7
    sf.write(tmp_path / 'original.wav', np.zeros(count), 16000)
    original_read = sf.SoundFile.read
    reads = []
    def read(audio, frames=-1, *args, **kwargs):
        reads.append(frames)
        return original_read(audio, frames, *args, **kwargs)
    monkeypatch.setattr(sf.SoundFile, 'read', read)
    pipeline.normalize(tmp_path)
    assert len(reads) == 3
    assert all(0 < frames <= 10 * 16000 + 128 for frames in reads)
    assert sf.info(tmp_path / 'analysis.wav').frames == count


@pytest.mark.parametrize('level', [-65.25, -65.0, -64.75, -42.25, -42.0, -41.75])
def test_gain_floor_and_activation_boundaries(tmp_path, level):
    samples = np.random.default_rng(21).normal(size=160000)
    frame_rms = np.sqrt(np.mean(samples.reshape(-1, 320) ** 2, axis=1))
    samples *= 10 ** (level / 20) / np.percentile(frame_rms, 90)
    sf.write(tmp_path / 'original.wav', samples, 16000, subtype='FLOAT')
    before = (tmp_path / 'original.wav').read_bytes()
    pipeline.normalize(tmp_path)
    gain = pipeline.read(tmp_path, 'gain.json')
    assert gain['level_dbfs'] == level
    if -65 <= level < -42:
        assert gain['gain'] == min(gain['gain_cap'], 10 ** ((gain['target_dbfs'] - level) / 20))
        np.testing.assert_array_equal(
            sf.read(tmp_path / 'analysis.wav')[0], samples.astype('float32') * gain['gain'])
    else:
        assert gain['gain'] == 1
        assert (tmp_path / 'analysis.wav').read_bytes() == before
    assert (tmp_path / 'original.wav').read_bytes() == before
