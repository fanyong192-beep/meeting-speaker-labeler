import json

import numpy as np
import pytest

from test_upload import platform, audio_files, upload
from test_processing import browser, stub
from voiceprint.margin import MODEL_ID, needs_confirmation, segment_evidence
from voiceprint.storage import configured_delta, connect, migrate
from voiceprint.worker import Worker, STAGES


def evidence(start=0, end=2, speaker=0, labels=(0, 1)):
    return segment_evidence(start, end, speaker, np.array([[0, 1], [1, 3]]),
                            np.eye(2), np.eye(2)[list(labels)], np.array(labels))


def test_overlap_duration_weighted_vector_and_ranked_candidates():
    result = evidence(end=3)
    assert np.frombuffer(result['vector'], dtype='<f4') == pytest.approx([1 / np.sqrt(5), 2 / np.sqrt(5)])
    assert result['own_similarity'] == pytest.approx(1 / np.sqrt(5))
    assert result['best_other_similarity'] == pytest.approx(2 / np.sqrt(5))
    assert result['margin'] == pytest.approx(-1 / np.sqrt(5))
    assert [r['speaker'] for r in result['candidates']] == [1, 0]
    assert result['comparison_status'] == 'available'


def test_only_intersecting_windows_and_tie_order():
    assert evidence(end=.1)['margin'] == 1
    assert [r['speaker'] for r in evidence()['candidates']] == [0, 1]


def test_uncovered_segment_never_invents_margin():
    result = evidence(start=3, end=4)
    assert result['comparison_status'] == 'no_window'
    assert result['margin'] is result['vector'] is result['own_similarity'] is None
    assert result['candidates'] == []


def test_single_speaker_has_no_comparison():
    result = evidence(labels=(0,))
    assert result['own_similarity'] is not None
    assert result['margin'] is result['best_other_similarity'] is None
    assert result['comparison_status'] == 'no_comparison_speaker'
    assert not result['has_comparison_speaker']
    assert not evidence(start=3, end=4, labels=(0,))['has_comparison_speaker']
    assert not needs_confirmation(result['margin'], 3, .15)  # candidate δ
    assert needs_confirmation(result['margin'], 2.99, .15)  # candidate δ


def test_zero_vector_is_explicitly_unavailable():
    result = segment_evidence(0, 1, 0, np.array([[0, 1]]), np.zeros((1, 2)), np.eye(2), np.array([0, 1]))
    assert result['comparison_status'] == 'unavailable_vector'
    assert result['margin'] is None


# Every numeric δ in these tests is an unapproved measurement candidate.
@pytest.mark.parametrize('margin,clean,delta,expected', [
    (.1, 4, .15, True), (.2, 4, .15, False), (.15, 3, .15, False),
    (.2, 2.999, .15, True), (.2, 3.001, .15, False),
    (-.5, 3, None, False), (-.5, 2.99, None, True),
    (None, 3, .15, False), (None, 0, None, True),
])
def test_exact_confirmation_rule(margin, clean, delta, expected):
    assert needs_confirmation(margin, clean, delta) is expected


@pytest.mark.parametrize('overlap,duration', [(True, 1), (False, .1)])
def test_overlap_only_and_short_only_do_not_flag(overlap, duration):
    segment = dict(overlap=overlap, start=0, end=duration)
    result = evidence(segment['start'], segment['end'])
    assert not needs_confirmation(result['margin'], 4, .15)  # candidate δ


def test_delta_unset_and_explicit_candidate_settings(tmp_path, caplog):
    assert configured_delta(tmp_path) is None
    assert 'δ 未配置' in caplog.text
    caplog.clear()
    (tmp_path / 'settings.json').write_text(json.dumps({'margin_delta': .15}))  # candidate δ
    assert configured_delta(tmp_path) == .15
    assert not caplog.records
    (tmp_path / 'settings.json').write_text('{"margin_delta":null}')
    assert configured_delta(tmp_path) is None


@pytest.mark.parametrize('value', [True, '0.15', float('nan'), float('inf')])
def test_invalid_delta_setting_rejected(tmp_path, value):
    (tmp_path / 'settings.json').write_text(json.dumps({'margin_delta': value}))
    with pytest.raises(ValueError):
        configured_delta(tmp_path)


def test_web_and_worker_start_warn_when_delta_unset(platform, caplog):
    app, data = platform
    from voiceprint.app import create_app
    caplog.clear()
    create_app(data)
    assert 'δ 未配置' in caplog.text
    caplog.clear()
    with Worker(data):
        pass
    assert 'δ 未配置' in caplog.text


def test_save_pipeline_evidence_all_segments_cascade_and_repeat(platform, audio_files):
    app, data = platform
    upload(browser(app), 'test-csrf', audio_files['wav'])
    boundaries = [dict(start=0, end=.4, speaker=0, text='甲', overlap=True, quality_score=.8),
                  dict(start=.4, end=.8, speaker=1, text='乙', overlap=False, quality_score=.8),
                  dict(start=.8, end=1, speaker=0, text='无窗口', overlap=False, quality_score=.8)]
    def stage(name, original, work):
        stub(name, original, work)
        if name == 'diarization':
            np.savez_compressed(work / 'diarization-evidence.npz', model=MODEL_ID,
                                windows=np.array([[0, .4], [.4, .8]]), vectors=np.eye(2),
                                centers=np.eye(2), labels=np.array([0, 1]))
        if name == 'quality':
            (work / 'transcript.json').write_text(json.dumps(boundaries))
    with Worker(data, runner=stage) as worker:
        assert worker.process_next()
    with connect(data) as db:
        rows = list(db.execute('SELECT * FROM segment_margin ORDER BY segment_id'))
        assert len(rows) == 3
        assert [row['comparison_status'] for row in rows] == ['available', 'available', 'no_window']
        assert all(row['model'] == MODEL_ID and row['has_comparison_speaker'] for row in rows)
        assert rows[0]['margin'] == rows[1]['margin'] == 1
        assert rows[2]['margin'] is None
        assert db.execute('SELECT COUNT(*) FROM diarization_centers').fetchone()[0] == 2
        assert [tuple(row) for row in db.execute('SELECT start,end FROM segments ORDER BY id')] == [(0, .4), (.4, .8), (.8, 1)]
        assert db.execute('SELECT SUM(clean_speech_seconds) FROM speakers').fetchone()[0] == pytest.approx(.6)
        db.execute("UPDATE recordings SET status='queued' WHERE id=1")
    with Worker(data, runner=stage) as worker:
        assert worker.process_next()
    migrate(data)
    with connect(data) as db:
        assert db.execute('SELECT COUNT(*) FROM segment_margin').fetchone()[0] == 3
        db.execute('DELETE FROM recordings WHERE id=1')
        assert db.execute('SELECT COUNT(*) FROM segment_margin').fetchone()[0] == 0
        assert db.execute('SELECT COUNT(*) FROM diarization_centers').fetchone()[0] == 0
        assert not list(db.execute('PRAGMA foreign_key_check'))


def test_legacy_stub_pipeline_marks_missing_evidence(platform, audio_files):
    app, data = platform
    upload(browser(app), 'test-csrf', audio_files['wav'])
    with Worker(data, runner=stub) as worker:
        worker.process_next()
    with connect(data) as db:
        row = db.execute('SELECT * FROM segment_margin').fetchone()
        assert row['comparison_status'] == 'missing_evidence'
        assert row['margin'] is row['model'] is None
        assert not row['has_comparison_speaker']
    assert STAGES == ('decode', 'vad', 'diarization', 'overlap', 'denoise', 'asr', 'quality', 'embedding')


@pytest.mark.parametrize('has_speech', [True, False])
def test_diarization_retains_evidence_without_additional_model_calls(tmp_path, monkeypatch, has_speech):
    import contextlib
    import sys
    from types import SimpleNamespace
    import soundfile as sf
    from voiceprint import pipeline

    windows = [[0, .6], [.4, 1]]
    calls = []
    class Tensor:
        def detach(self):
            return self
        def cpu(self):
            return self
        def numpy(self):
            return np.array([1., 0.])

    class Engine:
        def generate(self, **kwargs):
            calls.append('inference')
            return [{'spk_embedding': Tensor()}]

    def load_model(name):
        calls.append(name)
        return Engine()

    def postprocess(actual_windows, spans, labels, vectors, return_spk_center=False):
        assert return_spk_center
        assert actual_windows == windows
        return [[0, 1, 0]], np.array([[1., 0.]])

    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(inference_mode=contextlib.nullcontext))
    monkeypatch.setitem(sys.modules, 'funasr.models.campplus.cluster_backend',
                        SimpleNamespace(ClusterBackend=lambda: lambda vectors: np.zeros(len(vectors), dtype=int)))
    monkeypatch.setitem(sys.modules, 'funasr.models.campplus.utils', SimpleNamespace(
        sv_chunk=lambda spans: [(a, b, np.zeros(10)) for a, b in windows], postprocess=postprocess))
    monkeypatch.setattr(pipeline, 'load_model', load_model)
    sf.write(tmp_path / 'analysis.wav', np.zeros(16000), 16000)
    (tmp_path / 'vad.json').write_text(json.dumps([[0, 1]] if has_speech else []))
    pipeline.diarization(tmp_path)
    assert calls == (['campplus', 'inference', 'inference'] if has_speech else [])
    with np.load(tmp_path / 'diarization-evidence.npz', allow_pickle=False) as saved:
        assert str(saved['model']) == MODEL_ID
        assert len(saved['windows']) == (2 if has_speech else 0)
        assert len(saved['centers']) == (1 if has_speech else 0)
    assert json.loads((tmp_path / 'diarization.json').read_text()) == (
        [dict(start=0, end=1, speaker=0)] if has_speech else [])
