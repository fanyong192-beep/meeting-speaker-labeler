"""Durable Library-version work, consumed only by the existing serial worker."""
import math

import numpy as np

from voiceprint.identification import _voiceprint, route_speaker, score_cosine
from voiceprint.storage import connect


def retire_empty_unknowns(db):
    # History keeps its Person references. Only the latest Attribution is in effect.
    db.execute('''UPDATE persons SET retired_at=CURRENT_TIMESTAMP
        WHERE kind='Unknown' AND retired_at IS NULL
        AND NOT EXISTS (SELECT 1 FROM voice_samples v WHERE v.person_id=persons.id)
        AND NOT EXISTS (SELECT 1 FROM segment_attributions a WHERE a.legacy_person_id=persons.id
            AND a.action!='restore' AND a.id=(SELECT MAX(id) FROM segment_attributions WHERE segment_id=a.segment_id))
        AND NOT EXISTS (SELECT 1 FROM attributions a WHERE a.person_id=persons.id
            AND a.id=(SELECT MAX(latest.id) FROM attributions latest WHERE latest.speaker_id=a.speaker_id))''')


def rescore_next(data, scorer=None):
    removed = []
    with connect(data) as db:
        # Serialize with Confirmation and Library writes, including the confirmed guard.
        db.execute('BEGIN IMMEDIATE')
        version = db.execute('SELECT library_version FROM library_state WHERE id=1').fetchone()[0]
        speaker = db.execute('''SELECT s.* FROM speakers s JOIN recordings r ON r.id=s.recording_id
            WHERE r.status='ready' AND s.origin='system' AND s.scored_version < ?
            AND COALESCE(s.attribution_status,'') != 'confirmed'
            AND NOT EXISTS (SELECT 1 FROM attributions a WHERE a.speaker_id=s.id
                AND a.id=(SELECT MAX(id) FROM attributions WHERE speaker_id=s.id) AND a.status='confirmed')
            ORDER BY s.scored_version,s.id LIMIT 1''', (version,)).fetchone()
        if speaker is None:
            return False
        samples = db.execute("""SELECT * FROM voice_samples WHERE speaker_id=? AND provenance='Auto-enrollment'
            AND NOT EXISTS (SELECT 1 FROM human_sample_moves m WHERE m.sample_id=voice_samples.id)""",
                             (speaker['id'],)).fetchall()
        seeds = {row['person_id'] for row in samples}
        vector = np.frombuffer(speaker['embedding'], dtype='<f4') if speaker['embedding'] is not None else None
        db.execute('DELETE FROM candidates WHERE speaker_id=?', (speaker['id'],))
        top = None
        for person in db.execute('SELECT id FROM persons WHERE retired_at IS NULL ORDER BY id'):
            # A seed is evidence for its own Unknown, never independent identification evidence.
            if person['id'] in seeds or vector is None:
                continue
            voiceprint = _voiceprint(db, person['id'])
            if voiceprint is None:
                continue
            score = float((scorer or score_cosine)(vector, voiceprint))
            if not math.isfinite(score) or not -1 <= score <= 1:
                raise ValueError('Invalid voice score')
            db.execute('INSERT INTO candidates VALUES (?,?,?,?)', (speaker['id'], person['id'], score, version))
            if top is None or score > top[1]:
                top = (person['id'], score)
        settings = {row['name']: row['value'] for row in db.execute('SELECT * FROM identification_settings')}
        decision = route_speaker([] if top is None else [top[1]], speaker['clean_speech_seconds'], settings, False)
        target = speaker['attribution_person_id'] if seeds else None
        status = 'proposed'
        tier = 'Human review'
        if decision.tier == 'auto':
            target, status, tier = top[0], 'confirmed', 'Auto'
            if samples:
                removed = [row['audio_path'] for row in samples]
                db.execute("""DELETE FROM voice_samples WHERE speaker_id=? AND provenance='Auto-enrollment'
                    AND NOT EXISTS (SELECT 1 FROM human_sample_moves m WHERE m.sample_id=voice_samples.id)""", (speaker['id'],))
                for person_id in seeds:
                    _voiceprint(db, person_id)
                # Withdrawal changes a Voiceprint and schedules a further pass for other Speakers.
                db.execute('UPDATE library_state SET library_version=library_version+1 WHERE id=1')
        elif decision.tier == 'agent-review':
            tier = 'Agent review'
        if (target, status, 'system') != (speaker['attribution_person_id'], speaker['attribution_status'], speaker['attribution_decider']):
            db.execute('INSERT INTO attributions(speaker_id,person_id,status,decider) VALUES (?,?,?,?)',
                       (speaker['id'], target, status, 'system'))
        db.execute('''UPDATE speakers SET tier=?,attribution_person_id=?,attribution_status=?,
            attribution_decider='system',scored_version=? WHERE id=?''', (tier, target, status, version, speaker['id']))
        retire_empty_unknowns(db)
    for relative in removed:
        path = (data.parent / relative).resolve()
        if path.is_relative_to((data / 'voice-samples').resolve()):
            path.unlink(missing_ok=True)
    return True
