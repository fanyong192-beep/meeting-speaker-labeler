"""Human labeling reuses the identification sample gate and Library representation."""
from voiceprint.i18n import t
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from voiceprint.identification import _admit_samples, _voiceprint
from voiceprint.quality import clean_spans, threshold
from voiceprint.storage import connect
from voiceprint.rescoring import retire_empty_unknowns


class LabelingError(ValueError):
    pass


class MergeRequired(LabelingError):
    def __init__(self, source, target):
        super().__init__(t('已存在同名人物，请确认是否合并。'))
        self.source = source
        self.target = target


def label_speaker(data, speaker_id, action, expected, person_id=None, name=''):
    if action not in ('confirm', 'select', 'create', 'rename', 'unidentified'):
        raise LabelingError(t('请选择有效的标注操作。'))
    name = name.strip()
    if action in ('create', 'rename') and (not name or len(name) > 100):
        raise LabelingError(t('请输入 1–100 个字的人物姓名。'))
    created = []
    removed = []
    try:
        with connect(data) as db:
            db.execute('BEGIN IMMEDIATE')
            speaker = db.execute('''SELECT s.*,r.original_path,r.status recording_status
                FROM speakers s JOIN recordings r ON r.id=s.recording_id WHERE s.id=?''', (speaker_id,)).fetchone()
            if speaker is None or speaker['recording_status'] != 'ready':
                raise LabelingError(t('说话人不存在或录音尚未就绪。'))
            latest = db.execute('SELECT id FROM attributions WHERE speaker_id=? ORDER BY id DESC LIMIT 1',
                                (speaker_id,)).fetchone()
            if str(latest['id'] if latest else 0) != str(expected):
                raise LabelingError(t('归属已更新，请刷新页面后重新核对。'))
            if action == 'confirm' and speaker['attribution_status'] is None:
                raise LabelingError(t('暂无可确认的归属，请选择人物或标记为无法识别。'))
            target = speaker['attribution_person_id']
            if action in ('create', 'rename'):
                duplicate = db.execute("SELECT id FROM persons WHERE kind='Named' AND retired_at IS NULL AND display_name=?", (name,)).fetchone()
                if duplicate and action == 'rename' and target != duplicate['id']:
                    person = db.execute('SELECT kind FROM persons WHERE id=? AND retired_at IS NULL', (target,)).fetchone()
                    if person and person['kind'] == 'Unknown':
                        raise MergeRequired(target, duplicate['id'])
                if duplicate:
                    raise LabelingError(t('已存在同名的已命名人物，请选择该人物。请在人物库使用合并操作。'))
            if action == 'create':
                target = db.execute("INSERT INTO persons(kind,display_name,created_by) VALUES ('Named',?,'human')", (name,)).lastrowid
            elif action == 'rename':
                person = db.execute('SELECT * FROM persons WHERE id=?', (target,)).fetchone()
                if person is None or person['kind'] != 'Unknown':
                    raise LabelingError(t('只能为当前归属的未知人物原位命名。'))
                db.execute("UPDATE persons SET kind='Named',display_name=? WHERE id=?", (name, target))
                db.execute('INSERT INTO person_name_history(person_id,old_name,new_name,changed_by) VALUES (?,?,?,?)',
                           (target, person['display_name'], name, 'human'))
            elif action == 'select':
                if not db.execute('SELECT 1 FROM persons WHERE id=? AND retired_at IS NULL', (person_id,)).fetchone():
                    raise LabelingError(t('请选择列表中的现有人物。'))
                target = person_id
            elif action == 'unidentified':
                target = None
            confirmation = db.execute("INSERT INTO attributions(speaker_id,person_id,status,decider) VALUES (?,?,'confirmed','human')",
                                      (speaker_id, target)).lastrowid
            samples = db.execute('SELECT * FROM voice_samples WHERE speaker_id=?', (speaker_id,)).fetchall()
            adjusted = db.execute('''SELECT 1 FROM segments g JOIN segment_attributions a
                ON a.id=(SELECT MAX(id) FROM segment_attributions WHERE segment_id=g.id)
                WHERE g.speaker_id=? AND a.action NOT IN ('restore','confirm') LIMIT 1''', (speaker_id,)).fetchone()
            changed = False
            # Existing seed evidence is upgraded in place. A retry never duplicates it.
            keep = not adjusted and bool(samples) and target is not None and all(row['person_id'] == target for row in samples)
            if keep:
                changed = any(row['provenance'] != 'Human confirmation' for row in samples)
                db.execute("UPDATE voice_samples SET provenance='Human confirmation',confirmation_id=? WHERE speaker_id=?",
                           (confirmation, speaker_id))
            else:
                removed = [row['audio_path'] for row in samples]
                db.execute('DELETE FROM voice_samples WHERE speaker_id=?', (speaker_id,))
                changed = bool(samples)
                if not adjusted and target is not None and speaker['embedding'] is not None:
                    spans = clean_spans(db.execute('SELECT * FROM segments WHERE speaker_id=? ORDER BY start,id',
                                                 (speaker_id,)).fetchall(), threshold(db))
                    if sum(span['end'] - span['start'] for span in spans) >= 3:
                        original = (data / speaker['original_path']).resolve()
                        if not original.is_relative_to((data / 'originals').resolve()):
                            raise LabelingError(t('录音路径无效。'))
                        directory = data / 'voice-samples'
                        directory.mkdir(mode=0o700, exist_ok=True)
                        model = db.execute('SELECT model_identity FROM library_state WHERE id=1').fetchone()[0]
                        maximum = min(5, int(db.execute("SELECT value FROM identification_settings WHERE name='max_samples_per_speaker'").fetchone()[0]))
                        with tempfile.TemporaryDirectory(prefix='confirmation-', dir=data / 'tmp') as temporary:
                            decoded = Path(temporary) / 'original.wav'
                            subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-threads', '1', '-i', str(original),
                                            '-ac', '1', '-ar', '16000', '-c:a', 'pcm_s16le', '-threads', '1', str(decoded)],
                                           check=True, capture_output=True, timeout=300)
                            admitted = _admit_samples(db, data, directory, decoded, speaker_id, target, spans,
                                np.frombuffer(speaker['embedding'], dtype='<f4'), model, maximum,
                                provenance='Human confirmation', confirmation_id=confirmation, created_paths=created)
                            changed = changed or admitted > 0
            db.execute("UPDATE speakers SET attribution_person_id=?,attribution_status='confirmed',attribution_decider='human' WHERE id=?",
                       (target, speaker_id))
            if changed:
                # Voiceprints are derived from current samples, never cached independently.
                for affected in {row['person_id'] for row in samples} | ({target} if target is not None else set()):
                    _voiceprint(db, affected)
                db.execute('UPDATE library_state SET library_version=library_version+1 WHERE id=1')
            retire_empty_unknowns(db)
            recording_id = speaker['recording_id']
    except BaseException:
        for path in created:
            path.unlink(missing_ok=True)
        raise
    for relative in removed:
        path = (data.parent / relative).resolve()
        if path.is_relative_to((data / 'voice-samples').resolve()):
            path.unlink(missing_ok=True)
    return recording_id
