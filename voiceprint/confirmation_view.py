"""View data for recording-local confirmation and speaker stability."""
from collections import Counter
import json
from math import fsum, isclose

from voiceprint.margin import needs_confirmation


def flagged_segments(db, delta, recording_id=None):
    scope = "r.status='ready'" if recording_id is None else 'r.id=?'
    params = () if recording_id is None else (recording_id,)
    # Migrated Person decisions have no recording-local Speaker to apply.
    rows = db.execute(f"""SELECT g.id, g.recording_id, s.clean_speech_seconds, m.margin, g.carry_reason
        FROM recordings r JOIN segments g ON g.recording_id=r.id
        JOIN speakers s ON s.id=g.speaker_id
        LEFT JOIN segment_margin m ON m.segment_id=g.id
        LEFT JOIN segment_attributions a ON a.id=(
            SELECT id FROM segment_attributions WHERE segment_id=g.id ORDER BY id DESC LIMIT 1
        )
        WHERE {scope} AND (a.action IS NULL OR a.action='restore'
            OR (a.action IN ('select','create') AND a.speaker_id IS NULL))""", params)
    return (row for row in rows if row['carry_reason'] or needs_confirmation(
        row['margin'], row['clean_speech_seconds'], delta))


def confirmation_counts(db, delta):
    return Counter(row['recording_id'] for row in flagged_segments(db, delta))


def confirmation_view(db, recording_id, segments, speakers, delta):
    flagged_ids = {row['id'] for row in flagged_segments(db, delta, recording_id)}
    names_by_label = {speaker['label']: speaker['display_name'] for speaker in speakers
                      if speaker['origin'] == 'system' and speaker['label'] >= 0}
    flagged_durations = []
    durations = []
    for segment in segments:
        duration = segment['end'] - segment['start']
        durations.append(duration)
        flagged = segment['id'] in flagged_ids
        if flagged:
            flagged_durations.append(duration)
        candidates = json.loads(segment['candidate_evidence'] or '[]')
        segment.update(
            needs_confirmation=flagged,
            single_system_speaker=len(names_by_label) == 1,
            candidate_matches=[
                (names_by_label[item['speaker']], item['similarity'])
                for item in sorted(candidates, key=lambda item: (-item['similarity'], item['speaker']))
                if item['speaker'] in names_by_label
            ],
        )
    flagged_seconds = fsum(flagged_durations)
    half = fsum(durations) / 2
    return dict(confirmation_count=len(flagged_ids),
                majority_needs_confirmation=flagged_seconds > half and
                not isclose(flagged_seconds, half, abs_tol=1e-9, rel_tol=0))


def stability_tier(clean_seconds, speaking_seconds, flagged_seconds):
    if clean_seconds < 3:
        return '语音过少'
    clear_seconds = speaking_seconds - flagged_seconds
    for fraction, tier in ((0.9, '稳定'), (0.7, '需留意')):
        boundary = fraction * speaking_seconds
        if clear_seconds >= boundary or isclose(clear_seconds, boundary, abs_tol=1e-9, rel_tol=0):
            return tier
    return '不稳定'
