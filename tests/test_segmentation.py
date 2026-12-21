"""P0 bounded segmentation and persisted-turn inputs."""
from contextlib import nullcontext
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from voiceprint import pipeline


def test_cut_uses_smoothed_pause_and_ignores_zero_crossing():
    rate = 1000
    samples = np.ones(30000)
    samples[22000] = 0
    samples[25000:25400] = .01
    cut = pipeline.asr_chunk_frames(samples, rate, 60000)
    assert 25000 <= cut <= 25400
    assert pipeline.asr_chunk_frames(samples, rate, 30000) == 30000


@pytest.mark.parametrize('remaining', [30001, 30500, 31000, 60000])
def test_cut_progress_cap_and_meaningful_tail(remaining):
    cut = pipeline.asr_chunk_frames(np.zeros(30000), 1000, remaining)
    assert 21000 <= cut <= 30000
    assert remaining - cut >= 1000


def test_vad_boundary_union_duplicates_silence_and_short_tail(tmp_path, monkeypatch):
    sf.write(tmp_path / 'analysis.wav', np.zeros(111 * 16000), 16000)
    results = iter([[[58000, 60000]], [[3000, 7000], [10000, 12000]], [[0, 1000]]])
    sizes = []
    def generate(input, **kwargs):
        sizes.append(len(input))
        return [{'value': next(results)}]
    monkeypatch.setattr(pipeline, 'load_model', lambda name: SimpleNamespace(generate=generate))
    pipeline.vad(tmp_path)
    assert pipeline.read(tmp_path, 'vad.json') == [[58, 62], [65, 67], [110, 111]]
    assert sizes == [60 * 16000, 56 * 16000, 16000]
    assert pipeline.union_intervals([[1, 3], [1, 3], [2, 4], [4, 5]]) == [[1, 5]]
    assert pipeline.union_intervals([[0, 1], [1.03, 2], [2.8, 3]], .04) == [[0, 2], [2.8, 3]]


@pytest.mark.parametrize('left,right,expected', [
    ('中文', '续句', '中文续句'), ('hello', 'world', 'hello world'),
    ('版本2', 'test', '版本2 test'), ('好。', '。继续', '好。继续'),
    ('hello,', ', world', 'hello, world'), ('', ' 好 ', '好'),
])
def test_text_join(left, right, expected):
    assert pipeline.join_text(left, right) == expected


def test_turn_merge_half_second_and_speaker_order():
    spans = [dict(start=a, end=b, speaker=s, text=t) for a,b,s,t in
             [(0, 1, 0, '中'), (1.5, 2, 0, '文'), (2.5001, 3, 0, '隔开'),
              (3, 4, 1, '他'), (4, 5, 0, '我')]]
    merged = pipeline.merge_turns(spans)
    assert [(s['start'],s['end'],s['text']) for s in merged] == [(0,2,'中文'), (2.5001,3,'隔开'), (3,4,'他'), (4,5,'我')]
    assert spans[0]['end'] == 1


@pytest.mark.parametrize('end,intervals,expected', [
    (10, [[0,.5]], False), (10, [[0,1]], False), (10, [[0,1.5]], True),
    (5, [[0,.999]], False), (5, [[0,1]], True),
    (10, [[0,1], [.5,1.4]], False), (10, [[0,1], [2,2.5]], True),
])
def test_overlap_threshold_uses_union(end, intervals, expected):
    assert pipeline.overlap_badge(0, end, intervals) == expected


def test_asr_chunks_return_to_turn_before_same_speaker_merge(tmp_path, monkeypatch):
    samples = np.ones(64 * 16000, dtype='float32') * .1
    samples[25*16000:26*16000] = 0
    sf.write(tmp_path / 'denoised.wav', samples, 16000)
    pipeline.write(tmp_path, 'diarization.json', [dict(start=0,end=63,speaker=0), dict(start=63.5,end=64,speaker=0)])
    pipeline.write(tmp_path, 'overlap.json', [[1,1.2]])
    counts = []
    def generate(input, **kwargs):
        counts.append(len(input))
        return [{'text': '中文'}]
    monkeypatch.setattr(pipeline, 'load_model', lambda name: SimpleNamespace(generate=generate))
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(inference_mode=nullcontext))
    monkeypatch.setitem(sys.modules, 'funasr.utils.postprocess_utils', SimpleNamespace(rich_transcription_postprocess=lambda text:text))
    pipeline.asr(tmp_path)
    assert pipeline.read(tmp_path, 'transcript.json') == [dict(start=0,end=64,speaker=0,text='中文'*len(counts),overlap=False)]
    assert max(counts) <= 30*16000 and sum(counts) == int(63.5*16000)
    assert len(counts) >= 4
