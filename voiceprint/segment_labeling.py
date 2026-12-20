"""Append recording-local decisions without changing the voiceprint library."""
from voiceprint.labeling import LabelingError
from voiceprint.storage import connect
from voiceprint.i18n import t
from voiceprint.speaker_names import find_speaker, speaker_name


def label_segment(data, segment_id, action, speaker_id=None, name=''):
    if action not in ('select', 'create', 'unidentified', 'restore', 'confirm'):
        raise LabelingError(t('请选择有效的片段操作。'))
    with connect(data) as db:
        db.execute('BEGIN IMMEDIATE')
        segment = db.execute("""SELECT g.* FROM segments g JOIN recordings r ON r.id=g.recording_id
            WHERE g.id=? AND r.status='ready'""", (segment_id,)).fetchone()
        if segment is None:
            raise LabelingError(t('片段不存在或录音尚未就绪。'))
        recording_id = segment['recording_id']
        db.execute('UPDATE segments SET carry_reason=NULL WHERE id=?', (segment_id,))
        target = None
        if action == 'select':
            if not db.execute('SELECT 1 FROM speakers WHERE recording_id=? AND id=?',
                              (recording_id, speaker_id)).fetchone():
                raise LabelingError(t('请选择本录音的说话人。'))
            target = speaker_id
        elif action == 'create':
            name = name.strip()
            if not name or len(name) > 100:
                raise LabelingError(t('请输入 1–100 个字的说话人姓名。'))
            if find_speaker(db, recording_id, name):
                raise LabelingError(t('本录音已有同名说话人，请选择现有说话人。'))
            target = db.execute("""INSERT INTO speakers(recording_id,display_name,origin)
                VALUES (?,?,'human')""", (recording_id, name)).lastrowid
        elif action in ('restore', 'confirm'):
            target = segment['speaker_id']
        db.execute("""INSERT INTO segment_attributions
            (recording_id, segment_id, start, end, speaker_id, action, decider)
            VALUES (?,?,?,?,?,?,'human')""",
                   (recording_id, segment_id, segment['start'], segment['end'], target, action))
    return recording_id


def rename_speaker(data, recording_id, speaker_id, name, merge_target=None):
    """Rename locally, or append one ordinary selection per effective Segment."""
    name = name.strip()
    if not name or len(name) > 100:
        raise LabelingError(t('请输入 1–100 个字的说话人姓名。'))
    with connect(data) as db:
        db.execute('BEGIN IMMEDIATE')
        source = db.execute("""SELECT s.* FROM speakers s
            JOIN recordings r ON r.id=s.recording_id
            WHERE s.id=? AND s.recording_id=? AND r.status='ready'""",
                            (speaker_id, recording_id)).fetchone()
        if source is None:
            raise LabelingError(t('说话人不存在或录音尚未就绪。'))
        old_name = speaker_name(source['display_name'], source['default_number'], source['label'], lang='zh')
        target = find_speaker(db, recording_id, name, exclude=speaker_id)
        if target:
            if merge_target != target['id']:
                return target['id']
            segments = db.execute("""SELECT g.*, a.action, a.speaker_id AS target,
                a.legacy_person_id FROM segments g LEFT JOIN segment_attributions a
                ON a.id=(SELECT MAX(id) FROM segment_attributions WHERE segment_id=g.id)
                WHERE g.recording_id=? ORDER BY g.start,g.id""", (recording_id,)).fetchall()
            for segment in segments:
                effective = segment['target'] if segment['action'] else segment['speaker_id']
                if segment['action'] in ('select', 'create') and segment['target'] is None:
                    effective = segment['speaker_id']
                if effective == speaker_id:
                    db.execute("""INSERT INTO segment_attributions
                        (recording_id,segment_id,start,end,speaker_id,action,decider)
                        VALUES (?,?,?,?,?,'select','human')""",
                               (recording_id, segment['id'], segment['start'], segment['end'], target['id']))
        elif source['display_name'] != name:
            if merge_target is not None:
                raise LabelingError(t('说话人姓名已变化，请重新确认。'))
            db.execute('UPDATE speakers SET display_name=?,default_number=NULL WHERE id=?', (name, speaker_id))
            db.execute("""INSERT INTO speaker_rename_history
                (recording_id,speaker_id,old_name,new_name,decider) VALUES (?,?,?,?,'human')""",
                       (recording_id, speaker_id, old_name, name))
    return None
