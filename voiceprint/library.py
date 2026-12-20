"""Human library mutations share the existing derived Voiceprint and version queue."""
from voiceprint.i18n import t
from voiceprint.identification import _voiceprint
from voiceprint.labeling import LabelingError
from voiceprint.rescoring import retire_empty_unknowns
from voiceprint.storage import connect


def active_person(db, person_id):
    person = db.execute('SELECT * FROM persons WHERE id=? AND retired_at IS NULL', (person_id,)).fetchone()
    if person is None:
        raise LabelingError(t('人物不存在或已退役，请刷新页面。'))
    return person


def rebuild(db, people):
    for person_id in people:
        _voiceprint(db, person_id)
    db.execute('UPDATE library_state SET library_version=library_version+1 WHERE id=1')
    retire_empty_unknowns(db)


def merge(db, source, target):
    active_person(db, source)
    active_person(db, target)
    if source == target:
        raise LabelingError(t('请选择另一个人物。'))
    db.execute('INSERT OR REPLACE INTO human_sample_moves(sample_id) SELECT id FROM voice_samples WHERE person_id=?', (source,))
    db.execute('UPDATE voice_samples SET person_id=? WHERE person_id=?', (target, source))
    db.execute('UPDATE attributions SET person_id=? WHERE person_id=?', (target, source))
    db.execute('UPDATE speakers SET attribution_person_id=? WHERE attribution_person_id=?', (target, source))
    db.execute('DELETE FROM candidates WHERE person_id=?', (source,))
    db.execute('UPDATE persons SET merged_into=?,retired_at=CURRENT_TIMESTAMP WHERE id=?', (target, source))
    rebuild(db, (source, target))


def cleanup_files(data):
    # Durable unlink intents survive a process interruption after the SQLite commit.
    with connect(data) as db:
        db.execute('BEGIN IMMEDIATE')
        for row in db.execute('SELECT * FROM file_deletions').fetchall():
            path = (data.parent / row['path']).resolve()
            if not path.is_relative_to((data / row['root']).resolve()):
                raise ValueError('Invalid deletion path')
            if db.execute('SELECT 1 FROM voice_samples WHERE audio_path=?', (row['path'],)).fetchone():
                continue
            if row['root'] == 'originals' and db.execute('SELECT 1 FROM recordings WHERE original_path=?', (str(path.relative_to(data.resolve())),)).fetchone():
                db.execute('DELETE FROM file_deletions WHERE path=?', (row['path'],))
                continue
            path.unlink(missing_ok=True)
            db.execute('DELETE FROM file_deletions WHERE path=?', (row['path'],))


def mutate_person(data, person_id, action, target=None, name='', confirmed=False):
    with connect(data) as db:
        db.execute('BEGIN IMMEDIATE')
        person = active_person(db, person_id)
        if action == 'merge':
            if not confirmed:
                raise LabelingError(t('请显式确认合并人物。'))
            merge(db, person_id, target)
        elif action == 'rename':
            name = name.strip()
            if not name or len(name) > 100:
                raise LabelingError(t('请输入 1–100 个字的人物姓名。'))
            duplicate = db.execute("SELECT id FROM persons WHERE kind='Named' AND display_name=? AND retired_at IS NULL AND id!=?", (name, person_id)).fetchone()
            if duplicate:
                raise LabelingError(t('已存在同名人物，请使用合并操作并显式确认。'))
            db.execute("UPDATE persons SET kind='Named',display_name=? WHERE id=?", (name, person_id))
            db.execute("INSERT INTO person_name_history(person_id,old_name,new_name,changed_by) VALUES (?,?,?,'human')", (person_id, person['display_name'], name))
        elif action == 'delete':
            if not confirmed:
                raise LabelingError(t('请确认删除，人物的全部声纹证据将被抹除。'))
            db.execute("INSERT OR IGNORE INTO file_deletions SELECT audio_path,'voice-samples' FROM voice_samples WHERE person_id=?", (person_id,))
            db.execute('DELETE FROM voice_samples WHERE person_id=?', (person_id,))
            previous = db.execute('SELECT COALESCE(MAX(id),0) FROM attributions').fetchone()[0]
            db.execute("""INSERT INTO attributions(speaker_id,person_id,status,decider)
                SELECT s.id,NULL,'confirmed','human' FROM speakers s
                WHERE s.attribution_person_id=? OR
                    (SELECT a.person_id FROM attributions a WHERE a.speaker_id=s.id ORDER BY a.id DESC LIMIT 1)=?""", (person_id, person_id))
            db.execute("""UPDATE speakers SET attribution_person_id=NULL,attribution_status='confirmed',attribution_decider='human'
                WHERE id IN (SELECT speaker_id FROM attributions WHERE id>?)""", (previous,))
            db.execute('DELETE FROM candidates WHERE person_id=?', (person_id,))
            db.execute('UPDATE persons SET deleted_at=CURRENT_TIMESTAMP,retired_at=CURRENT_TIMESTAMP WHERE id=?', (person_id,))
            rebuild(db, (person_id,))
        else:
            raise LabelingError(t('无效的人物操作。'))
    cleanup_files(data)


def mutate_sample(data, sample_id, target=None, remove=False, confirmed=False):
    with connect(data) as db:
        db.execute('BEGIN IMMEDIATE')
        sample = db.execute('SELECT * FROM voice_samples WHERE id=?', (sample_id,)).fetchone()
        if sample is None:
            raise LabelingError(t('样本不存在，请刷新页面。'))
        affected = {sample['person_id']}
        if remove:
            if not confirmed:
                raise LabelingError(t('请确认移除，此样本的声纹证据将被抹除。'))
            db.execute("INSERT OR IGNORE INTO file_deletions VALUES (?,'voice-samples')", (sample['audio_path'],))
            db.execute('DELETE FROM voice_samples WHERE id=?', (sample_id,))
        else:
            active_person(db, target)
            if target == sample['person_id']:
                raise LabelingError(t('请选择另一个人物。'))
            affected.add(target)
            db.execute('INSERT OR REPLACE INTO human_sample_moves(sample_id) VALUES (?)', (sample_id,))
            db.execute('UPDATE voice_samples SET person_id=? WHERE id=?', (target, sample_id))
        rebuild(db, affected)
    cleanup_files(data)
    return sample['person_id']


def delete_recording(data, recording_id, confirmed=False):
    if not confirmed:
        raise LabelingError(t('删除后录音、转写和所有调整都将永久清除。'))
    with connect(data) as db:
        db.execute('BEGIN IMMEDIATE')
        recording = db.execute('SELECT * FROM recordings WHERE id=?', (recording_id,)).fetchone()
        if recording is None:
            raise LabelingError(t('录音不存在，请刷新页面。'))
        if recording['status'] == 'processing':
            raise LabelingError(t('分析中，完成后可删除'))
        db.execute('''INSERT OR IGNORE INTO sample_sources(sample_id,recording_id,recording_title,heard_at)
            SELECT v.id,r.id,COALESCE(NULLIF(r.title,''),r.filename),r.uploaded_at
            FROM voice_samples v JOIN speakers s ON s.id=v.speaker_id
            JOIN recordings r ON r.id=s.recording_id WHERE r.id=?''', (recording_id,))
        # Remove endpoint audit trails before the referenced IDs disappear.
        db.execute("DELETE FROM write_audit WHERE operation='recording.upload' AND target=?",
                   (str(recording_id),))
        targets = [f'/recordings/{recording_id}']
        targets.extend(f"/segments/{row['id']}" for row in db.execute(
            'SELECT id FROM segments WHERE recording_id=?', (recording_id,)))
        targets.extend(f"/speakers/{row['id']}" for row in db.execute(
            'SELECT id FROM speakers WHERE recording_id=?', (recording_id,)))
        for target in targets:
            db.execute("DELETE FROM write_audit WHERE target=? OR substr(target,1,?)=?",
                       (target, len(target) + 1, target + '/'))
        db.execute("""INSERT INTO write_audit(caller,operation,target)
            VALUES ('human','recording.delete',
                    '录音 ' || ? || ' 于' || CURRENT_TIMESTAMP || '被删除')""", (recording_id,))
        relative = str((data / recording['original_path']).relative_to(data.parent))
        db.execute("INSERT OR IGNORE INTO file_deletions VALUES (?,'originals')", (relative,))
        db.execute('DELETE FROM segments WHERE recording_id=?', (recording_id,))
        db.execute('DELETE FROM recordings WHERE id=?', (recording_id,))
    cleanup_files(data)
