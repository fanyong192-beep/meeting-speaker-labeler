"""CAM++ scoring, Tier routing and bounded Auto-enrollment sample admission."""
from dataclasses import dataclass
import json
import math
from pathlib import Path
import uuid
import wave

import numpy as np

from voiceprint.quality import clean_spans

MODEL_IDENTITY = '3d-speaker-cam++:e4b6ede7ce16997aff4ae69fbca1f0175e2afede'


@dataclass(frozen=True)
class Route:
    tier: str
    target: int | None = None
    status: str | None = 'proposed'
    decider: str = 'system'


def route_speaker(scores, clean, settings, enrollment_gate):
    top = max(scores, default=None)
    if top is not None and top >= settings['t_high'] and clean >= settings['s_min']:
        return Route('auto', status='confirmed')
    if top is not None and (top >= settings['t_low'] or (top >= settings['t_high'] and clean < settings['s_min'])):
        return Route('agent-review', status=None)
    return Route('auto-enrollment' if enrollment_gate else 'unidentified')


def _voiceprint(db, person_id):
    total = None
    count = 0
    for row in db.execute('SELECT embedding FROM voice_samples WHERE person_id=? ORDER BY id', (person_id,)):
        vector = np.frombuffer(row['embedding'], dtype='<f4')
        if total is None:
            total = vector.copy()
        else:
            total += vector
        count += 1
    if total is None:
        return None
    vector = total / count
    norm = np.linalg.norm(vector)
    return vector / norm if norm else vector


def _embedding_bytes(vector):
    value = np.asarray(vector, dtype='<f4').reshape(-1)
    if value.size == 0 or not np.isfinite(value).all():
        raise ValueError('Invalid CAM++ embedding')
    norm = np.linalg.norm(value)
    if norm == 0:
        raise ValueError('Empty CAM++ embedding')
    return (value / norm).astype('<f4').tobytes()


def score_cosine(left, right):
    return float(np.dot(left, right) / (np.linalg.norm(left) * np.linalg.norm(right)))


def enroll_recording(db, data, recording_id, work, original, source_audio, scorer=score_cosine, model_identity=MODEL_IDENTITY):
    embeddings = json.loads((work / 'speaker-embeddings.json').read_text())
    model = embeddings['model']
    state = db.execute('SELECT * FROM library_state WHERE id=1').fetchone()
    if state['model_identity'] and state['model_identity'] != model:
        raise ValueError('Voice Library embedding model differs. Re-enrollment is required before scoring.')
    db.execute('UPDATE library_state SET model_identity=? WHERE id=1', (model,))
    settings = {row['name']: row['value'] for row in db.execute('SELECT name,value FROM identification_settings')}
    settings['quality_threshold'] = float(db.execute("SELECT value FROM quality_settings WHERE name='quality_threshold'").fetchone()[0])
    speakers = db.execute('SELECT * FROM speakers WHERE recording_id=? ORDER BY label', (recording_id,)).fetchall()
    frozen_people = db.execute("SELECT id FROM persons WHERE retired_at IS NULL ORDER BY id").fetchall()
    frozen_candidates = {}
    for person in frozen_people:
        frozen_candidates[person['id']] = _voiceprint(db, person['id'])
    audio_dir = Path(data) / 'voice-samples'
    audio_dir.mkdir(mode=0o700, exist_ok=True)
    for speaker in speakers:
        key = str(speaker['label'])
        vector = (np.frombuffer(_embedding_bytes(embeddings['speakers'][key]), dtype='<f4')
                  if key in embeddings['speakers'] else None)
        spans = db.execute('SELECT * FROM segments WHERE speaker_id=? ORDER BY start,id', (speaker['id'],)).fetchall()
        usable = clean_spans(spans, settings['quality_threshold'])
        clean = float(speaker['clean_speech_seconds'])
        scored = []
        for person_id, voiceprint in frozen_candidates.items():
            if vector is not None and voiceprint is not None:
                score = float(scorer(vector, voiceprint))
                if not math.isfinite(score) or not -1 <= score <= 1:
                    raise ValueError('Invalid voice score')
                scored.append((person_id, score))
        scored.sort(key=lambda item: item[1], reverse=True)
        for person_id, score in scored:
            db.execute('INSERT INTO candidates VALUES (?,?,?,?)',
                       (speaker['id'], person_id, score, state['library_version']))
        top = scored[0][1] if scored else None
        eligible = vector is not None and clean >= settings['s_min'] and bool(usable)
        decision = route_speaker([] if top is None else [top], clean, settings, eligible)
        target = None
        if decision.tier == 'auto':
            target = scored[0][0]
        elif decision.tier == 'auto-enrollment':
            number = db.execute('''UPDATE library_state SET next_unknown_number=next_unknown_number+1,
                library_version=library_version+1 WHERE id=1 RETURNING next_unknown_number-1''').fetchone()[0]
            db.execute("INSERT INTO persons(kind,display_name,unknown_number,created_by) VALUES ('Unknown',?,?,?)",
                       (f'未知人物 {number}', number, 'system'))
            target = db.execute('SELECT last_insert_rowid()').fetchone()[0]
            admitted = _admit_samples(db, data, audio_dir, source_audio, speaker['id'], target,
                                      usable, vector, model, settings['max_samples_per_speaker'])
            if admitted == 0:
                raise ValueError('Auto-enrollment produced no gated Voice sample')
        tier = {'auto': 'Auto', 'agent-review': 'Agent review',
                'auto-enrollment': 'Human review', 'unidentified': 'Human review'}[decision.tier]
        status = 'proposed' if decision.tier in ('auto-enrollment', 'unidentified') else decision.status
        db.execute('UPDATE speakers SET tier=?,embedding=?,attribution_person_id=?,attribution_status=?,attribution_decider=?,scored_version=? WHERE id=?',
                   (tier, vector.tobytes() if vector is not None else None, target, status,
                    decision.decider, state['library_version'], speaker['id']))
        if status is not None:
            db.execute('INSERT INTO attributions(speaker_id,person_id,status,decider) VALUES (?,?,?,?)',
                       (speaker['id'], target, status, decision.decider))


def _admit_samples(db, data, directory, original, speaker_id, person_id, spans, embedding, model, maximum,
                   provenance='Auto-enrollment', confirmation_id=None, created_paths=None):
    if provenance not in ('Auto-enrollment', 'Human confirmation'):
        raise ValueError('Only human Confirmation or Auto-enrollment admits samples')
    if provenance == 'Human confirmation':
        confirmation = db.execute('''SELECT 1 FROM attributions WHERE id=? AND speaker_id=?
            AND person_id=? AND status='confirmed' AND decider='human' ''',
            (confirmation_id, speaker_id, person_id)).fetchone()
        if confirmation is None:
            raise ValueError('Human samples require a human Confirmation to this Person')
    if db.execute("""SELECT 1 FROM segments g JOIN segment_attributions a
        ON a.id=(SELECT MAX(id) FROM segment_attributions WHERE segment_id=g.id)
        WHERE g.speaker_id=? AND a.action NOT IN ('restore','confirm') LIMIT 1""", (speaker_id,)).fetchone():
        return 0
    selected = []
    current = []
    duration = 0.0
    for span in sorted(spans, key=lambda item: item['end'] - item['start'], reverse=True):
        start, end = float(span['start']), float(span['end'])
        while end - start > 0:
            take = min(30 - duration, end - start)
            current.append((span, start, start + take))
            duration += take
            start += take
            if duration >= 30:
                selected.append(current)
                current, duration = [], 0.0
    if (duration >= 10 or (not selected and duration >= 3)) and len(selected) < int(maximum):
        selected.append(current)
    selected = selected[:int(maximum)]
    admitted = 0
    with wave.open(str(original), 'rb') as source:
        channels, width, rate = source.getnchannels(), source.getsampwidth(), source.getframerate()
        if channels != 1 or width != 2 or rate != 16000:
            raise ValueError('Voice samples require original mono PCM16 analysis audio')
        for index, parts in enumerate(selected):
            frames = []
            source_segments = []
            quality_total = 0.0
            sample_duration = 0.0
            for span, start, end in parts:
                source.setpos(int(start * rate))
                expected_frames = int(end * rate) - int(start * rate)
                chunk = source.readframes(expected_frames)
                if len(chunk) != expected_frames * 2:
                    raise ValueError('Truncated original audio while retaining Voice sample')
                actual = len(chunk) / (2 * rate)
                if actual <= 0:
                    continue
                frames.append(chunk)
                sample_duration += actual
                quality_total += actual * float(span['quality_score'])
                source_segments.append(dict(segment_id=span['id'], start=start, end=end))
            if sample_duration <= 0:
                raise ValueError('Empty retained Voice sample')
            target = directory / f'{speaker_id}-{index}-{uuid.uuid4().hex}.wav'
            if created_paths is not None:
                created_paths.append(target)
            with wave.open(str(target), 'wb') as sample:
                sample.setnchannels(1)
                sample.setsampwidth(2)
                sample.setframerate(rate)
                sample.writeframes(b''.join(frames))
            db.execute('''INSERT INTO voice_samples
                (person_id,speaker_id,start,end,duration,audio_path,embedding,model_identity,provenance,quality_score,source_segments,confirmation_id)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?)''',
                       (person_id, speaker_id, min(part[1] for part in parts), max(part[2] for part in parts), sample_duration,
                        str(target.relative_to(Path(data).parent)), embedding.tobytes(), model,
                        provenance, quality_total / sample_duration,
                        json.dumps(source_segments, ensure_ascii=False), confirmation_id))
            admitted += 1
    return admitted

