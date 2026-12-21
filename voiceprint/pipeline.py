"""Bounded audio reads, existing local weights, one model per stage process."""
import json
import subprocess
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RATE = 16000
# SenseVoice official example caps a segment at 30 seconds. On 2026-12-21,
# 34 public long monologues (47 minutes) measured CER 9.48% with hard 20s
# cuts, 9.10% with pause-aware 30s cuts; 60s began omitting words.
ASR_MAX_CHUNK_SECONDS = 30
ASR_MIN_REMAINDER_SECONDS = 1
VAD_WINDOW_SECONDS = 60
VAD_OVERLAP_SECONDS = 5
# VAD requires 800ms silence to split. 40ms absorbs frame-edge jitter while
# remaining far below that silence duration.
VAD_JOIN_TOLERANCE_SECONDS = .04
TURN_MAX_GAP_SECONDS = .5
# Three whole AISHELL-4 test meetings (see docs/evaluation.md): 184/137/31 positive-overlap segments,
# median overlap .785/.750/.640s; 107/82/23 had <1s. Requiring both 1s and
# 15% filters brief overlap and requires substantial turn coverage.
OVERLAP_BADGE_MIN_SECONDS = 1.0
OVERLAP_BADGE_MIN_RATIO = .15


def union_intervals(intervals, tolerance=0):
    result = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if result and start <= result[-1][1] + tolerance:
            result[-1][1] = max(result[-1][1], end)
        else:
            result.append([start, end])
    return result


def overlap_badge(start, end, overlaps):
    seconds = sum(max(0, min(end, b) - max(start, a))
                  for a, b in union_intervals(overlaps))
    return (seconds + 1e-9 >= OVERLAP_BADGE_MIN_SECONDS
            and seconds + 1e-9 >= (end - start) * OVERLAP_BADGE_MIN_RATIO)


def join_text(left, right):
    left, right = left.strip(), right.strip()
    if not left or not right:
        return left or right
    punctuation = '，。！？；：、,.!?;:…'
    if left[-1] in punctuation:
        right = right.lstrip(punctuation).lstrip()
    if not right:
        return left
    def latin_or_number(char):
        return char.isdecimal() or 'LATIN' in unicodedata.name(char, '')
    separator = ''
    if latin_or_number(right[0]) and (latin_or_number(left[-1]) or left[-1] in ',.!?;:'):
        separator = ' '
    return left + separator + right


def merge_turns(spans):
    """Merge consecutive same-speaker turns before quality scoring/persistence."""
    result = []
    for span in sorted(spans, key=lambda item: (item['start'], item['end'])):
        if (result and result[-1]['speaker'] == span['speaker']
                and span['start'] <= result[-1]['end'] + TURN_MAX_GAP_SECONDS):
            result[-1]['end'] = max(result[-1]['end'], span['end'])
            result[-1]['text'] = join_text(result[-1]['text'], span['text'])
        else:
            result.append(dict(span))
    return result


def asr_chunk_frames(samples, rate, remaining_frames):
    """Choose a 20ms RMS minimum smoothed over 100ms in the last 30%.

    Reads are bounded to the cap. Leave at least one second after a cut and
    choose the latest equal-energy minimum so silence/constant energy cannot
    create needlessly short chunks. Integer frame counts guarantee progress.
    """
    import numpy as np
    cap = int(ASR_MAX_CHUNK_SECONDS * rate)
    if remaining_frames <= cap:
        return remaining_frames
    frame = max(1, int(.02 * rate))
    lower = int(.7 * cap)
    upper = min(cap, remaining_frames - int(ASR_MIN_REMAINDER_SECONDS * rate))
    count = len(samples) // frame
    rms = np.sqrt(np.mean(np.asarray(samples[:count * frame], dtype=np.float64)
                          .reshape(count, frame) ** 2, axis=1))
    smoothed = np.convolve(np.pad(rms, (2, 2), mode='edge'), np.ones(5) / 5, mode='valid')
    centers = np.arange(count) * frame + frame // 2
    candidates = np.flatnonzero((centers >= lower) & (centers <= upper))
    energies = smoothed[candidates]
    index = candidates[len(energies) - 1 - int(np.argmin(energies[::-1]))]
    return int(centers[index])


def read(work, name):
    return json.loads((work / name).read_text())


def write(work, name, value):
    (work / name).write_text(json.dumps(value, ensure_ascii=False))


def ffmpeg(source, destination, filters=None):
    codec = 'pcm_s16le'
    command = ['ffmpeg', '-nostdin', '-v', 'error', '-y', '-threads', '2',
               '-protocol_whitelist', 'file', '-i', str(source), '-vn', '-ac', '1', '-ar', str(RATE)]
    if filters:
        import soundfile as sf
        # Keep normalized float headroom through denoise and into ASR.
        if sf.info(source).subtype == 'FLOAT':
            codec = 'pcm_f32le'
        command += ['-af', filters]
    subprocess.run(command + ['-c:a', codec, str(destination)], check=True)


def normalize(work):
    """Measure 20 ms RMS with a fixed histogram, then apply one bounded gain."""
    import shutil
    import time
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    started = time.monotonic()
    histogram = np.zeros(12001, dtype=np.int64)
    peak = 0.0
    sample_peak = 0.0
    samples_above_one = 0
    # Overlap the resampling FIR at block boundaries when measuring true peak.
    with sf.SoundFile(work / 'original.wav') as audio:
        frames = len(audio)
        for offset in range(0, frames, 10 * RATE):
            start = max(0, offset - 64)
            audio.seek(start)
            samples = audio.read(min(10 * RATE + 128, frames - start), dtype='float64')
            oversampled = resample_poly(samples, 4, 1)
            left = (offset - start) * 4
            count = min(10 * RATE, frames - offset)
            peak = max(peak, float(np.max(np.abs(oversampled[left:left + count * 4]), initial=0)))
            samples = samples[offset - start:offset - start + count]
            sample_peak = max(sample_peak, float(np.max(np.abs(samples), initial=0)))
            samples_above_one += int(np.count_nonzero(np.abs(samples) > 1))
            padded = np.pad(samples, (0, (-len(samples)) % 320))
            rms = np.sqrt(np.mean(padded.reshape(-1, 320) ** 2, axis=1))
            dbfs = np.clip(20 * np.log10(np.maximum(rms, 1e-6)), -120, 0)
            bins = np.rint(dbfs * 100 + 12000).astype(int)
            histogram += np.bincount(bins, minlength=len(histogram))
    total = int(histogram.sum())
    percentile_rank = max(1, int(np.ceil(total * .9)))
    level_bin = int(np.searchsorted(histogram.cumsum(), percentile_rank)) if total else 0
    level = (level_bin - 12000) / 100
    target = -18.0
    floor = -65.0
    cap = 32.0
    gain = 1.0
    if floor <= level < -42.0:
        requested_gain = 10 ** ((target - level) / 20)
        gain = min(cap, requested_gain)
    if gain == 1.0:
        shutil.copyfile(work / 'original.wav', work / 'analysis.wav')
    else:
        samples_above_one = 0
        with sf.SoundFile(work / 'original.wav') as audio, sf.SoundFile(
                work / 'analysis.wav', 'w', samplerate=RATE, channels=1, subtype='FLOAT') as output:
            for samples in audio.blocks(blocksize=10 * RATE, dtype='float32'):
                scaled = samples * gain
                samples_above_one += int(np.count_nonzero(np.abs(scaled) > 1))
                output.write(scaled)
    write(work, 'gain.json', dict(statistic='p90 20ms RMS, 0.01 dB histogram',
          level_dbfs=level, true_peak=peak, true_peak_oversampling=4,
          target_dbfs=target, silence_floor_dbfs=floor, gain_cap=cap,
          activation_dbfs=-42.0, peak_ceiling_dbfs=None, peak_policy='float_headroom', gain=gain,
          output_true_peak=peak * gain, output_sample_peak=sample_peak * gain,
          output_samples_above_one=samples_above_one,
          output_level_dbfs=level + 20 * float(np.log10(gain)),
          duration_seconds=frames / RATE, seconds=time.monotonic() - started))


def load_model(name):
    import torch
    from funasr import AutoModel
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    return AutoModel(model=str(ROOT / 'models' / name), device='cpu', ncpu=2,
                     disable_update=True, disable_pbar=True)


def vad(work):
    import soundfile as sf
    engine = load_model('vad')
    spans = []
    # Bounded overlapping windows avoid retaining the whole recording/VAD cache.
    with sf.SoundFile(work / 'analysis.wav') as audio:
        for offset in range(0, len(audio), (VAD_WINDOW_SECONDS - VAD_OVERLAP_SECONDS) * RATE):
            audio.seek(offset)
            samples = audio.read(VAD_WINDOW_SECONDS * RATE, dtype='float32')
            result = engine.generate(input=samples, fs=RATE, disable_pbar=True)
            for start, end in result[0]['value']:
                start = max(0, start / 1000) + offset / RATE
                end = min(len(samples) / RATE, end / 1000) + offset / RATE
                if end - start >= .3:
                    spans.append([start, end])
    write(work, 'vad.json', union_intervals(spans, VAD_JOIN_TOLERANCE_SECONDS))


def diarization(work):
    import numpy as np
    import soundfile as sf
    import torch
    from funasr.models.campplus.cluster_backend import ClusterBackend
    from funasr.models.campplus.utils import sv_chunk, postprocess
    from voiceprint.margin import MODEL_ID
    np.random.seed(0)
    spans = read(work, 'vad.json')
    if not spans:
        write(work, 'diarization.json', [])
        np.savez_compressed(work / 'diarization-evidence.npz', model=MODEL_ID,
                            windows=np.empty((0, 2)), vectors=np.empty((0, 0)),
                            centers=np.empty((0, 0)), labels=np.array([], dtype=int))
        return
    engine = load_model('campplus')
    windows, vectors = [], []
    with sf.SoundFile(work / 'analysis.wav') as audio:
        for start, end in spans:
            audio.seek(int(start * RATE))
            samples = audio.read(int(end * RATE) - int(start * RATE), dtype='float32')
            for a, b, chunk in sv_chunk([[start, end, samples]]):
                with torch.inference_mode():
                    result = engine.generate(input=chunk, fs=RATE, batch_size=1, disable_pbar=True)
                vector = result[0]['spk_embedding'].detach().cpu().numpy().reshape(-1)
                vector = vector / np.linalg.norm(vector)
                vectors.append(vector)
                windows.append([a, b])
    vectors = np.stack(vectors)
    # Spectral clustering has quadratic storage. Fit at most 2000 evenly spaced
    # windows and assign the remaining windows to the fitted speaker centers.
    indices = np.linspace(0, len(vectors) - 1, min(2000, len(vectors)), dtype=int)
    labels = ClusterBackend()(vectors[indices]) if len(indices) > 1 else np.array([0])
    if len(indices) < len(vectors):
        centers = np.stack([vectors[indices][labels == label].mean(0) for label in sorted(set(labels))])
        centers /= np.linalg.norm(centers, axis=1, keepdims=True)
        labels = (vectors @ centers.T).argmax(axis=1)
    predicted, centers = postprocess(windows, spans, labels, vectors, return_spk_center=True)
    # postprocess returns centres indexed by its corrected output Speaker labels.
    # Saving happens after clustering and smoothing and cannot affect either.
    np.savez_compressed(work / 'diarization-evidence.npz', model=MODEL_ID,
                        windows=np.asarray(windows), vectors=vectors.astype('<f4'),
                        centers=centers.astype('<f4'), labels=np.arange(len(centers)))
    write(work, 'diarization.json', [dict(start=float(a), end=float(b), speaker=int(c)) for a, b, c in predicted])


def overlap(work):
    import numpy as np
    import onnxruntime as ort
    import soundfile as sf
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    engine = ort.InferenceSession(str(ROOT / 'models/segmentation.onnx'), options,
                                  providers=['CPUExecutionProvider'])
    detected = []
    # Carry the prior window's second half, combining votes with the next window.
    previous = None
    with sf.SoundFile(work / 'analysis.wav') as audio:
        duration = len(audio) / RATE
        for offset in range(0, len(audio), 5 * RATE):
            audio.seek(offset)
            samples = audio.read(10 * RATE, dtype='float32')
            valid = len(samples)
            samples = np.pad(samples, (0, 10 * RATE - valid))
            logits = engine.run(None, {'input_values': samples[None, None, :]})[0][0]
            classes = np.argmax(logits, axis=-1)
            times = np.arange(500) * .02 + .01
            indices = np.clip(np.rint((times - .0309375) / .016875).astype(int), 0, len(classes) - 1)
            votes = (classes[indices] >= 4).astype(int)
            first = votes[:250] if previous is None else (votes[:250] + previous >= 1)
            count = min(250, int(np.ceil(valid / RATE / .02)))
            padded = np.pad(first[:count].astype(int), (1, 1))
            starts = np.flatnonzero(np.diff(padded) == 1) * .02 + offset / RATE
            ends = np.flatnonzero(np.diff(padded) == -1) * .02 + offset / RATE
            for start, end in zip(starts, ends):
                end = min(float(end), duration)
                if detected and start <= detected[-1][1] + .001:
                    detected[-1][1] = end
                else:
                    detected.append([float(start), end])
            previous = votes[250:]
    write(work, 'overlap.json', detected)


def asr(work):
    import soundfile as sf
    import torch
    from funasr.utils.postprocess_utils import rich_transcription_postprocess
    engine = load_model('sensevoice')
    overlaps = read(work, 'overlap.json')
    transcript = []
    with sf.SoundFile(work / 'denoised.wav') as audio:
        for span in read(work, 'diarization.json'):
            first = max(0, int(span['start'] * RATE))
            stop = min(len(audio), int(span['end'] * RATE))
            start = first
            text = ''
            while start < stop:
                audio.seek(start)
                samples = audio.read(min(ASR_MAX_CHUNK_SECONDS * RATE, stop - start), dtype='float32')
                count = asr_chunk_frames(samples, RATE, stop - start)
                with torch.inference_mode():
                    result = engine.generate(input=samples[:count], fs=RATE, language='auto', use_itn=True,
                                             batch_size=1, disable_pbar=True)
                text = join_text(text, rich_transcription_postprocess(result[0]['text']))
                start += count
            if stop > first:
                transcript.append(dict(start=first / RATE, end=stop / RATE,
                                       speaker=span['speaker'], text=text))
    turns = merge_turns(transcript)
    for turn in turns:
        turn['overlap'] = overlap_badge(turn['start'], turn['end'], overlaps)
    write(work, 'transcript.json', turns)


def embedding(work):
    """Embed each Speaker from quality-gated, non-Overlap original audio."""
    import numpy as np
    import soundfile as sf
    import torch
    from funasr.models.campplus.utils import sv_chunk
    from voiceprint.quality import DEFAULT_THRESHOLD, clean_spans
    segments = read(work, 'transcript.json')
    with sf.SoundFile(work / 'original.wav') as audio:
        spans = clean_spans(segments, float(read(work, 'settings.json').get('quality_threshold', DEFAULT_THRESHOLD)))
        if not spans:
            write(work, 'speaker-embeddings.json', {'model': '3d-speaker-cam++:e4b6ede7ce16997aff4ae69fbca1f0175e2afede', 'speakers': {}})
            return
        engine = load_model('campplus')
        vectors = {}
        by_speaker = {}
        for span in spans:
            by_speaker.setdefault(span['speaker'], []).append(span)
        for speaker, speaker_spans in by_speaker.items():
            parts = []
            for span in speaker_spans:
                audio.seek(int(span['start'] * RATE))
                samples = audio.read(int(span['end'] * RATE) - int(span['start'] * RATE), dtype='float32')
                for _, _, chunk in sv_chunk([[span['start'], span['end'], samples]]):
                    with torch.inference_mode():
                        result = engine.generate(input=chunk, fs=RATE, batch_size=1, disable_pbar=True)
                    vector = result[0]['spk_embedding'].detach().cpu().numpy().reshape(-1)
                    norm = np.linalg.norm(vector)
                    if norm:
                        parts.append(vector / norm)
            if parts:
                vector = np.mean(parts, axis=0)
                vectors[str(speaker)] = (vector / np.linalg.norm(vector)).tolist()
    write(work, 'speaker-embeddings.json', {'model': '3d-speaker-cam++:e4b6ede7ce16997aff4ae69fbca1f0175e2afede', 'speakers': vectors})


def main():
    stage, original, directory = sys.argv[1:]
    work = Path(directory)
    if stage == 'decode':
        ffmpeg(Path(original), work / 'original.wav')
        normalize(work)
    elif stage == 'quality':
        from voiceprint.quality import profile
        profile(work)
    elif stage == 'denoise':
        ffmpeg(work / 'analysis.wav', work / 'denoised.wav', 'afftdn=nr=12:nf=-50:tn=1')
    else:
        {'vad': vad, 'diarization': diarization, 'overlap': overlap, 'asr': asr,
         'embedding': embedding}[stage](work)


if __name__ == '__main__':
    main()
