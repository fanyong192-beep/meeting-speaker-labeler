"""Single-owner FIFO queue. Model stages run in separate CPU-only processes."""
import argparse
import fcntl
import json
import math
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from voiceprint.app import ROOT
from voiceprint.config import library_features_enabled
from voiceprint.status import INTERRUPTED_REASON
from voiceprint.storage import configured_delta, connect, migrate, persist_evidence
from voiceprint.quality import refresh_clean_seconds

STAGES = ('decode', 'vad', 'diarization', 'overlap', 'denoise', 'asr', 'quality', 'embedding')


def run_stage(stage, original, work):
    env = os.environ | {
        'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2',
        'MKL_NUM_THREADS': '2', 'NUMBA_NUM_THREADS': '2', 'TOKENIZERS_PARALLELISM': 'false',
        'HF_HUB_OFFLINE': '1', 'HF_HOME': str(ROOT / '.cache/huggingface'),
        'MODELSCOPE_CACHE': str(ROOT / '.cache/modelscope'),
        'XDG_CACHE_HOME': str(ROOT / '.cache'),
        'NUMBA_CACHE_DIR': str(ROOT / '.cache/numba'),
        'MPLCONFIGDIR': str(ROOT / '.cache/matplotlib'), 'TMPDIR': str(work),
    }
    with (work / 'stage.log').open('w+') as log:
        result = subprocess.run([sys.executable, '-m', 'voiceprint.pipeline', stage,
                                 str(original), str(work)], cwd=ROOT, env=env,
                                stdout=log, stderr=log, timeout=24 * 60 * 60)
        if result.returncode:
            log.seek(0, 2)
            log.seek(max(0, log.tell() - 2000))
            reason = log.read().strip()[-1000:]
            raise RuntimeError(f'exit {result.returncode}: {reason}')


class Worker:
    def __init__(self, data, runner=run_stage, scorer=None):
        self.data = Path(data).resolve()
        self.runner = runner
        self.scorer = scorer
        self.library_features = library_features_enabled()
        self.lock = None

    def __enter__(self):
        self.lock = (self.data / 'worker.lock').open('a')
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.lock.close()
            self.lock = None
            raise RuntimeError('A processing worker already owns this queue') from None
        try:
            migrate(self.data)
            configured_delta(self.data)
            working = self.data / 'processing'
            working.mkdir(mode=0o700, exist_ok=True)
            for path in working.iterdir():
                if path.is_dir():
                    shutil.rmtree(path)
            with connect(self.data) as db:
                interrupted = db.execute("SELECT id,failure_stage FROM recordings WHERE status='processing'").fetchall()
                db.execute("""UPDATE recordings SET status='failed',
                    failure_stage=COALESCE(failure_stage, 'worker'), failure_reason=?
                    WHERE status='processing'""", (INTERRUPTED_REASON,))
            for row in interrupted:
                logging.getLogger(__name__).warning(
                    'Recording %s interrupted at stage %s: %s',
                    row['id'], row['failure_stage'] or 'worker', INTERRUPTED_REASON)
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *args):
        if self.lock:
            self.lock.close()
            self.lock = None

    def process_next(self):
        if self.lock is None:
            raise RuntimeError('Worker must own the queue lock')
        from voiceprint.library import cleanup_files
        cleanup_files(self.data)
        with connect(self.data) as db:
            db.execute('BEGIN IMMEDIATE')
            row = db.execute("""SELECT * FROM recordings WHERE status='queued'
                ORDER BY COALESCE(queued_at, uploaded_at), id LIMIT 1""").fetchone()
            if row is not None:
                db.execute("UPDATE recordings SET status='processing', failure_stage='decode', failure_reason=NULL WHERE id=?", (row['id'],))
        if row is None:
            if self.library_features:
                from voiceprint.rescoring import rescore_next
                if rescore_next(self.data, scorer=self.scorer):
                    return True
            return self.backfill_next()
        stage = 'decode'
        try:
            original = (self.data / row['original_path']).resolve()
            if not original.is_relative_to(self.data / 'originals'):
                raise ValueError('Original audio path is outside originals')
            with tempfile.TemporaryDirectory(prefix=f"recording-{row['id']}-", dir=self.data / 'processing') as directory:
                work = Path(directory)
                for stage in STAGES:
                    with connect(self.data) as db:
                        db.execute('UPDATE recordings SET failure_stage=? WHERE id=?', (stage, row['id']))
                        if stage == 'quality':
                            settings = {item['name']: item['value'] for item in db.execute(
                                'SELECT name,value FROM quality_settings')}
                            (work / 'settings.json').write_text(json.dumps(settings))
                    self.runner(stage, original, work)
                stage = 'persist'
                transcript = json.loads((work / 'transcript.json').read_text())
                profile = json.loads((work / 'noise-profile.json').read_text())
                self.save_transcript(row, transcript, profile, work, original)
        except Exception as exc:
            logging.getLogger(__name__).exception('Recording %s failed at stage %s', row['id'], stage)
            with connect(self.data) as db:
                db.execute('BEGIN IMMEDIATE')
                db.execute("UPDATE recordings SET status='failed', failure_stage=?, failure_reason=? WHERE id=?",
                           (stage, f'{type(exc).__name__}: {exc}'[-2000:], row['id']))
                # Serialize orphan cleanup with human Confirmation sample writes.
                # A reader snapshot could otherwise see their audio before commit.
                referenced = {item['audio_path'] for item in db.execute('SELECT audio_path FROM voice_samples')}
                for sample in (self.data / 'voice-samples').glob('*.wav') if (self.data / 'voice-samples').exists() else ():
                    if str(sample.relative_to(self.data.parent)) not in referenced:
                        sample.unlink(missing_ok=True)
        return True

    def backfill_next(self):
        with connect(self.data) as db:
            row = db.execute("""SELECT * FROM recordings WHERE status='ready'
                AND (noise_profile IS NULL OR json_extract(noise_profile,'$.method')='energy-snr-v1')
                AND COALESCE(failure_stage,'') != 'quality-backfill'
                ORDER BY id LIMIT 1""").fetchone()
            if row is None:
                return False
            segments = [dict(span) for span in db.execute(
                'SELECT * FROM segments WHERE recording_id=? ORDER BY start,id', (row['id'],))]
        try:
            original = (self.data / row['original_path']).resolve()
            if not original.is_relative_to((self.data / 'originals').resolve()):
                raise ValueError('Original audio path is outside originals')
            with tempfile.TemporaryDirectory(prefix='quality-', dir=self.data / 'processing') as directory:
                work = Path(directory)
                (work / 'transcript.json').write_text(json.dumps(segments))
                if row['overlap_intervals'] is not None:
                    (work / 'overlap.json').write_text(row['overlap_intervals'])
                with connect(self.data) as db:
                    settings = dict(db.execute('SELECT name,value FROM quality_settings'))
                (work / 'settings.json').write_text(json.dumps(settings))
                self.runner('decode', original, work)
                self.runner('quality', original, work)
                scored = json.loads((work / 'transcript.json').read_text())
                profile = json.loads((work / 'noise-profile.json').read_text())
                with connect(self.data) as db:
                    db.execute('BEGIN IMMEDIATE')
                    current = db.execute('SELECT content_hash,uploaded_at,status,noise_profile FROM recordings WHERE id=?', (row['id'],)).fetchone()
                    if (current is None or current['status'] != 'ready'
                            or current['noise_profile'] != row['noise_profile']
                            or (current['content_hash'], current['uploaded_at']) != (row['content_hash'], row['uploaded_at'])):
                        return True
                    current_ids = [s['id'] for s in db.execute(
                        'SELECT id FROM segments WHERE recording_id=? ORDER BY start,id', (row['id'],))]
                    if current_ids != [s['id'] for s in segments]:
                        return True
                    for span in scored:
                        pieces = span.get('clean_subspans')
                        db.execute('UPDATE segments SET quality_score=?,clean_subspans=? WHERE id=? AND recording_id=?',
                                   (span['quality_score'], json.dumps(pieces) if pieces is not None else None,
                                    span['id'], row['id']))
                    refresh_clean_seconds(db, row['id'])
                    db.execute('UPDATE recordings SET noise_profile=?, failure_stage=NULL, failure_reason=NULL WHERE id=?',
                               (json.dumps(profile), row['id']))
        except Exception as exc:
            with connect(self.data) as db:
                db.execute("UPDATE recordings SET failure_stage='quality-backfill',failure_reason=? WHERE id=?",
                           (f'{type(exc).__name__}: {exc}'[-2000:], row['id']))
        return True

    def save_transcript(self, recording, transcript, profile, work=None, original=None):
        if not math.isfinite(profile['quality_score']) or not 0 <= profile['quality_score'] <= 1:
            raise ValueError('Invalid Noise profile quality')
        # Reject malformed model output before making the ready result visible.
        for span in transcript:
            if not math.isfinite(span['quality_score']) or not 0 <= span['quality_score'] <= 1:
                raise ValueError('Invalid Segment quality')
            start, end = span['start'], span['end']
            if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end <= recording['duration'] + .1):
                raise ValueError('Invalid Segment times')
            if not isinstance(span['speaker'], int) or span['speaker'] < 0:
                raise ValueError('Invalid Speaker label')
            if not isinstance(span['text'], str) or not isinstance(span['overlap'], bool):
                raise ValueError('Invalid Segment text or Overlap flag')
        with connect(self.data) as db:
            db.execute('BEGIN IMMEDIATE')
            from voiceprint.reanalysis import snapshot_decisions, replace_system_speakers, carry_decisions, snapshot_speakers, carry_speakers
            speaker_snapshot = snapshot_speakers(db, recording['id'])
            decisions = snapshot_decisions(db, recording['id'])
            replace_system_speakers(db, recording['id'])
            speakers = {}
            for label in sorted({span['speaker'] for span in transcript}):
                base_name = f'说话人 {label + 1}'
                name = base_name
                suffix = 1
                while db.execute("""SELECT 1 FROM speakers WHERE recording_id=?
                    AND (origin='human' OR label>=0) AND COALESCE(display_name, '说话人 ' || (label + 1))=?""",
                                 (recording['id'], name)).fetchone():
                    suffix += 1
                    name = f'{base_name}（{suffix}）'
                speakers[label] = db.execute(
                    'INSERT INTO speakers(recording_id,label,display_name) VALUES (?,?,?)',
                    (recording['id'], label, name if name != base_name else None)).lastrowid
            for span in sorted(transcript, key=lambda item: (item['start'], item['end'])):
                db.execute('''INSERT INTO segments(recording_id,speaker_id,start,end,text,overlap,quality_score,clean_subspans)
                    VALUES (?,?,?,?,?,?,?,?)''', (recording['id'], speakers[span['speaker']], span['start'],
                                             span['end'], span['text'], int(span['overlap']), span['quality_score'],
                                             json.dumps(span['clean_subspans']) if 'clean_subspans' in span else None))
            carry_speakers(db, recording['id'], speaker_snapshot, speakers, transcript, decisions)
            from voiceprint.reanalysis import remove_unused_history_targets
            remove_unused_history_targets(db, recording['id'])
            persist_evidence(db, recording['id'], work)
            carry_decisions(db, recording['id'], decisions)
            if work is not None and (work / 'overlap.json').exists():
                db.execute('UPDATE recordings SET overlap_intervals=? WHERE id=?',
                           ((work / 'overlap.json').read_text(), recording['id']))
            refresh_clean_seconds(db, recording['id'])
            if work is not None:
                from voiceprint.identification import _embedding_bytes
                embeddings = json.loads((work / 'speaker-embeddings.json').read_text())['speakers']
                db.executemany('UPDATE speakers SET embedding=? WHERE id=?', (
                    (_embedding_bytes(embeddings[str(label)]), speaker_id)
                    for label, speaker_id in speakers.items() if str(label) in embeddings
                ))
            if work is not None and self.library_features:
                from voiceprint.identification import enroll_recording
                if self.scorer is None:
                    enroll_recording(db, self.data, recording['id'], work, original,
                                     work / 'original.wav')
                else:
                    enroll_recording(db, self.data, recording['id'], work, original,
                                     work / 'original.wav', scorer=self.scorer)
            db.execute('UPDATE recordings SET noise_profile=? WHERE id=?', (json.dumps(profile), recording['id']))
            db.execute("UPDATE recordings SET status='ready', failure_stage=NULL, failure_reason=NULL WHERE id=?", (recording['id'],))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=Path, default=ROOT / '.runtime')
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    os.umask(0o077)
    with Worker(args.data_dir) as worker:
        if args.once:
            worker.process_next()
        else:
            while True:
                if not worker.process_next():
                    time.sleep(2)


if __name__ == '__main__':
    main()
