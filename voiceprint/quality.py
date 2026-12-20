"""Model-free quality estimates on original audio, with bounded one-second reads.

The 20th percentile frame RMS approximates the recording's noise floor. This
heuristic is uncalibrated and cannot distinguish stationary speech from noise.
The score is relative energy contrast against that percentile, penalized for
clipping. This conservative proxy measures relative energy contrast.
Stationary speech and noise remain ambiguous.
"""
from voiceprint.i18n import t
import argparse
import json
import math
from pathlib import Path
import wave

from voiceprint.storage import connect, migrate

DEFAULT_THRESHOLD = 0.3


def threshold(db):
    return float(db.execute("SELECT value FROM quality_settings WHERE name='quality_threshold'").fetchone()[0])


def subtract_overlap(start, end, overlaps, guard=.15, minimum=.3):
    """Subtract the union of guarded intervals, keeping sufficiently long pieces."""
    if not all(math.isfinite(v) for v in (start, end, guard, minimum)) or guard < 0 or minimum <= 0:
        raise ValueError('Invalid clean span settings or bounds')
    cursor = start
    result = []
    for left, right in sorted(overlaps):
        if not math.isfinite(left) or not math.isfinite(right) or left < 0 or right <= left:
            raise ValueError('Invalid overlap interval')
        left, right = max(start, left - guard), min(end, right + guard)
        if right <= cursor or left >= end:
            continue
        if left - cursor >= minimum:
            result.append((cursor, left))
        cursor = max(cursor, right)
    if end - cursor >= minimum:
        result.append((cursor, end))
    return result


def clean_spans(segments, minimum):
    result = []
    for source in segments:
        span = dict(source)
        pieces = span.get('clean_subspans')
        if isinstance(pieces, str):
            pieces = json.loads(pieces)
        # Legacy rows retain conservative whole-segment exclusion until backfilled.
        if pieces is None:
            pieces = [] if span['overlap'] else [span]
        for piece in pieces:
            if piece['quality_score'] is not None and piece['quality_score'] >= minimum:
                result.append(span | piece | {'overlap': False})
    return result


def clean_seconds(segments, minimum):
    # Union prevents duplicate or intersecting same-Speaker spans inflating evidence.
    total = 0.0
    previous_end = 0.0
    for span in sorted(clean_spans(segments, minimum), key=lambda item: item['start']):
        total += max(0, span['end'] - max(previous_end, span['start']))
        previous_end = max(previous_end, span['end'])
    return total


def refresh_clean_seconds(db, recording_id=None):
    query = 'SELECT id FROM speakers'
    params = ()
    if recording_id is not None:
        query += ' WHERE recording_id=?'
        params = (recording_id,)
    minimum = threshold(db)
    for speaker in db.execute(query, params).fetchall():
        spans = db.execute('SELECT * FROM segments WHERE speaker_id=?', (speaker['id'],)).fetchall()
        db.execute('UPDATE speakers SET clean_speech_seconds=? WHERE id=?',
                   (clean_seconds(spans, minimum), speaker['id']))


def set_threshold(data, value):
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError('Quality threshold must be between 0 and 1')
    with connect(data) as db:
        db.execute('BEGIN IMMEDIATE')
        old = threshold(db)
        db.execute("UPDATE quality_settings SET value=? WHERE name='quality_threshold'", (value,))
        db.execute('INSERT INTO quality_setting_history(old_value,new_value,changed_by) VALUES (?,?,?)',
                   (old, value, 'human'))
        refresh_clean_seconds(db)


def chunks(audio, start=0, end=None):
    import numpy as np
    rate = audio.getframerate()
    audio.setpos(min(int(start * rate), audio.getnframes()))
    remaining = max(0, min(int(end * rate), audio.getnframes()) - audio.tell()) if end is not None else audio.getnframes() - audio.tell()
    while remaining:
        count = min(remaining, rate)
        samples = np.frombuffer(audio.readframes(count), dtype='<i2').astype(np.float32) / 32768
        if not len(samples):
            break
        remaining -= len(samples)
        yield samples


def analyze(path, segments, *, waveform=True):
    import numpy as np
    with wave.open(str(path), 'rb') as audio:
        if audio.getnchannels() != 1 or audio.getsampwidth() != 2:
            raise ValueError('Quality analysis requires mono PCM16 audio')
        histogram = np.zeros(121, dtype=np.int64)
        peaks = []
        for samples in chunks(audio):
            if waveform:
                width = max(1, audio.getframerate() // 10)
                peaks.extend(round(float(np.max(np.abs(samples[offset:offset + width]))) * 255)
                             for offset in range(0, len(samples), width))
            for offset in range(0, len(samples), 320):
                frame = samples[offset:offset + 320]
                dbfs = 20 * np.log10(max(float(np.sqrt(np.mean(frame * frame))), 1e-6))
                histogram[int(np.clip(round(dbfs + 120), 0, 120))] += 1
        noise_dbfs = int(np.searchsorted(histogram.cumsum(), max(1, math.ceil(histogram.sum() * .2)))) - 120
        weighted = speech = 0.0
        for span in segments:
            energy = clipped = count = 0
            for samples in chunks(audio, span['start'], span['end']):
                energy += float(np.sum(samples * samples))
                clipped += int(np.count_nonzero(np.abs(samples) >= .999))
                count += len(samples)
            rms_dbfs = 10 * math.log10(max(energy / max(count, 1), 1e-12))
            contrast_db = max(0, rms_dbfs - noise_dbfs)
            score = min(1, contrast_db / 20) * max(0, 1 - 10 * clipped / max(count, 1))
            span['quality_score'] = round(score, 6)
            duration = span['end'] - span['start']
            weighted += score * duration
            speech += duration
        duration = audio.getnframes() / audio.getframerate()
        result = dict(method='energy-contrast-v2', quality_score=round(weighted / speech, 6) if speech else 0,
                    noise_floor_dbfs=noise_dbfs, speech_ratio=min(1, speech / duration) if duration else 0)
        if waveform:
            result['waveform'] = dict(version=1, peaks_per_second=10, duration=duration,
                                      peaks=''.join(f'{peak:02x}' for peak in peaks))
        return result


def profile(work):
    path = work / 'transcript.json'
    segments = json.loads(path.read_text())
    result = analyze(work / 'original.wav', segments)
    overlap_path = work / 'overlap.json'
    pieces = []
    if overlap_path.exists():
        overlaps = json.loads(overlap_path.read_text())
        settings_path = work / 'settings.json'
        settings = json.loads(settings_path.read_text()) if settings_path.exists() else {}
        for span in segments:
            span['clean_subspans'] = [dict(start=a, end=b) for a, b in subtract_overlap(
                span['start'], span['end'], overlaps,
                float(settings.get('overlap_guard_seconds', .15)),
                float(settings.get('clean_min_subspan_seconds', .3)))]
    for span in segments:
        retained = span.get('clean_subspans')
        if isinstance(retained, str):
            retained = json.loads(retained)
            span['clean_subspans'] = retained
        if retained is not None:
            pieces.extend(retained)
    if pieces:
        analyze(work / 'original.wav', pieces, waveform=False)
    path.write_text(json.dumps(segments, ensure_ascii=False))
    (work / 'noise-profile.json').write_text(json.dumps(result))


def main():
    parser = argparse.ArgumentParser(description=t('调整质量门槛并重新计算现有说话人的干净语音时长'))
    parser.add_argument('--data-dir', type=Path, default=Path(__file__).resolve().parents[1] / '.runtime')
    parser.add_argument('--threshold', type=float, required=True)
    args = parser.parse_args()
    migrate(args.data_dir)
    set_threshold(args.data_dir, args.threshold)
    print(t('质量门槛及干净语音时长已更新。'))


if __name__ == '__main__':
    main()
