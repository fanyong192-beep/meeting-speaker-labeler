"""Time-based carry-over within the transcript replacement transaction."""


def match_speakers(old_spans, new_spans):
    """Greedy one-to-one pairing using unions of system speaking intervals."""
    def grouped(spans):
        result = {}
        for speaker, start, end in sorted(spans):
            intervals = result.setdefault(speaker, [])
            if intervals and start <= intervals[-1][1]:
                intervals[-1] = (intervals[-1][0], max(end, intervals[-1][1]))
            else:
                intervals.append((start, end))
        return result

    old, new = grouped(old_spans), grouped(new_spans)
    candidates = []
    for source, intervals in old.items():
        duration = sum(end - start for start, end in intervals)
        scores = sorted(((sum(max(0, min(b, d) - max(a, c))
                                  for a, b in intervals for c, d in target_spans), target)
                         for target, target_spans in new.items()), reverse=True)
        if len(scores) > 1 and scores[0][0] - scores[1][0] <= scores[0][0] * .1 + 1e-9:
            continue
        for seconds, target in scores:
            if seconds >= 3 and seconds > duration / 2:
                candidates.append((seconds, source, target))
    matches = {}
    used = set()
    for seconds, source, target in sorted(candidates, key=lambda item: (-item[0], item[1], item[2])):
        if source not in matches and target not in used:
            matches[source] = target
            used.add(target)
    return matches


def snapshot_speakers(db, recording_id):
    speakers = db.execute("""SELECT *, COALESCE(display_name, '说话人 ' || (label+1)) AS name
        FROM speakers WHERE recording_id=? AND origin='system' AND label>=0""", (recording_id,)).fetchall()
    spans = db.execute("""SELECT g.speaker_id,g.start,g.end FROM segments g JOIN speakers s ON s.id=g.speaker_id
        WHERE g.recording_id=? AND s.origin='system' AND s.label>=0""", (recording_id,)).fetchall()
    return speakers, [tuple(row) for row in spans]


def carry_speakers(db, recording_id, snapshot, speakers, transcript, decisions):
    old_speakers, old_spans = snapshot
    matches = match_speakers(old_spans, [(speakers[s['speaker']], s['start'], s['end']) for s in transcript])
    old_by_id = {old['id']: old for old in old_speakers}
    target_names = {target: old_by_id[source]['name'] for source, target in matches.items()}
    reserved = {row['name'] for row in db.execute("""SELECT COALESCE(display_name,
        '说话人 ' || (label+1)) AS name FROM speakers
        WHERE recording_id=? AND origin='human'""", (recording_id,))}
    reserved.update(target_names.values())
    for label, target in speakers.items():
        if target in target_names:
            continue
        base = f'说话人 {label + 1}'
        name = base
        suffix = 1
        while name in reserved:
            suffix += 1
            name = f'{base}（{suffix}）'
        target_names[target] = name
        reserved.add(name)
    # Temporarily remove these rows from the partial name index. Historical rows
    # remain hidden and keep their original names for audit.
    for target in speakers.values():
        db.execute('UPDATE speakers SET label=?,display_name=NULL WHERE id=?', (-target - 1, target))
    for target, name in target_names.items():
        label = next(label for label, speaker_id in speakers.items() if speaker_id == target)
        base = f'说话人 {label + 1}'
        db.execute('UPDATE speakers SET display_name=? WHERE id=?', (None if name == base else name, target))
        db.execute('UPDATE speakers SET label=? WHERE id=?', (label, target))
    for old in old_speakers:
        target = matches.get(old['id'])
        if target is None:
            if db.execute('SELECT 1 FROM speaker_rename_history WHERE speaker_id=?', (old['id'],)).fetchone():
                db.execute('INSERT INTO rename_carry_notes(recording_id,name) VALUES (?,?)', (recording_id, old['name']))
            continue
        db.execute('UPDATE speaker_rename_history SET speaker_id=? WHERE speaker_id=?', (target, old['id']))
        db.execute('UPDATE segment_attributions SET speaker_id=? WHERE recording_id=? AND speaker_id=? AND legacy_person_id IS NULL',
                   (target, recording_id, old['id']))
    for decision in decisions:
        if decision['legacy_person_id'] is None:
            decision['speaker_id'] = matches.get(decision['speaker_id'], decision['speaker_id'])
    # Recording-local decision history keeps its targets (SPEC 7.5).
    # Library references follow the foreign-key deletion rules.
    for source in matches:
        db.execute("""DELETE FROM speakers WHERE id=?
            AND NOT EXISTS (SELECT 1 FROM segment_attributions WHERE speaker_id=?)""", (source, source))



def snapshot_decisions(db, recording_id):
    return [dict(row) for row in db.execute("""SELECT g.start,g.end,g.carry_reason,a.* FROM segments g
        LEFT JOIN segment_attributions a ON a.id=(
            SELECT MAX(id) FROM segment_attributions WHERE segment_id=g.id)
        WHERE g.recording_id=? AND (a.id IS NOT NULL OR g.carry_reason IS NOT NULL)
        ORDER BY a.id""", (recording_id,)).fetchall()]


def replace_system_speakers(db, recording_id):
    db.execute('DELETE FROM segments WHERE recording_id=?', (recording_id,))
    retained = db.execute("SELECT id,label,display_name FROM speakers WHERE recording_id=? AND origin='system'",
                          (recording_id,)).fetchall()
    for speaker in retained:
        db.execute("""UPDATE speakers SET display_name=COALESCE(display_name,?),label=? WHERE id=?""",
                   (f"说话人 {speaker['label'] + 1}", -speaker['id'] - 1, speaker['id']))


def carry_decisions(db, recording_id, decisions):
    for segment in db.execute('SELECT * FROM segments WHERE recording_id=?', (recording_id,)).fetchall():
        overlaps = [(item, min(segment['end'], item['end']) - max(segment['start'], item['start']))
                    for item in decisions]
        overlaps = [(item, seconds) for item, seconds in overlaps if seconds > 0]
        if not overlaps:
            continue
        applicable = [(item, seconds) for item, seconds in overlaps
                      if item['id'] is not None and item['legacy_person_id'] is None
                      and item['action'] != 'restore']
        # An explicit Unidentified decision differs from a confirmation with no target.
        targets = {('unidentified', None) if item['action'] == 'unidentified'
                   else ('speaker', item['speaker_id']) for item, _ in applicable}
        eligible = [item for item, seconds in applicable
                    if seconds >= (segment['end'] - segment['start']) / 2]
        if len(targets) == 1 and eligible and not any(item['carry_reason'] for item, _ in overlaps):
            decision = max(eligible, key=lambda item: item['id'])
            db.execute("""INSERT INTO segment_attributions
                (recording_id,segment_id,start,end,speaker_id,action,decider,created_at)
                VALUES (?,?,?,?,?,?,?,?)""", (recording_id, segment['id'], segment['start'], segment['end'],
                decision['speaker_id'], decision['action'], decision['decider'], decision['created_at']))
        elif applicable or any(item['carry_reason'] or item['legacy_person_id'] is not None for item, _ in overlaps):
            db.execute('UPDATE segments SET carry_reason=? WHERE id=?',
                       ('之前的手动调整无法沿用', segment['id']))


def remove_unused_history_targets(db, recording_id):
    orphaned = db.execute("""SELECT id FROM speakers WHERE recording_id=? AND origin='system' AND label<0
        AND id NOT IN (SELECT speaker_id FROM segment_attributions WHERE speaker_id IS NOT NULL)""",
                         (recording_id,)).fetchall()
    for row in orphaned:
        db.execute("""INSERT INTO speaker_rename_archive
            (recording_id,original_speaker_id,old_name,new_name,decider,created_at)
            SELECT recording_id,speaker_id,old_name,new_name,decider,created_at
            FROM speaker_rename_history WHERE speaker_id=?""", (row['id'],))
        db.execute('DELETE FROM speakers WHERE id=?', (row['id'],))
