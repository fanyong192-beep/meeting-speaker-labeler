"""Legacy-recording proof on synthetic production-shaped data only."""
import hashlib
import wave

import pytest

from test_processing import browser, stub
from voiceprint.app import create_app
from voiceprint.storage import connect
from voiceprint.worker import Worker


def library_snapshot(data):
    with connect(data) as db:
        tables = {
            table: [dict(row) for row in db.execute(f'SELECT * FROM {table} ORDER BY id')]
            for table in ('persons', 'voice_samples')
        }
        tables['sample_sources'] = [dict(row) for row in db.execute(
            'SELECT * FROM sample_sources ORDER BY sample_id')]
    tables['audio'] = {
        str(path.relative_to(data)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted((data / 'voice-samples').rglob('*')) if path.is_file()
    }
    return tables


@pytest.fixture
def legacy_case(tmp_path, monkeypatch):
    monkeypatch.setenv('VOICEPRINT_LIBRARY_FEATURES', '0')
    data = tmp_path / 'platform'
    app = create_app(data)
    app.testing = True
    (data / 'voice-samples').mkdir(exist_ok=True)
    with connect(data) as db:
        for recording, segment_count in ((1, 49), (2, 11)):
            original = data / 'originals' / f'legacy-{recording}.wav'
            with wave.open(str(original), 'wb') as audio:
                audio.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
                audio.writeframes(b'\0\0' * 16000 * 60)
            db.execute('''INSERT INTO recordings
                (id,content_hash,filename,title,uploaded_at,duration,status,original_path)
                VALUES (?,?,?,?,?,60,'ready',?)''',
                       (recording, f'synthetic-{recording}', original.name,
                        f'旧录音 {recording}', '2026-12-19', str(original.relative_to(data))))
            for label in range(5):
                db.execute('INSERT INTO speakers(id,recording_id,label) VALUES (?,?,?)',
                           ((recording - 1) * 5 + label + 1, recording, label))
            for index in range(segment_count):
                db.execute('''INSERT INTO segments
                    (recording_id,speaker_id,start,end,text,overlap)
                    VALUES (?,?,?,?,?,0)''',
                           (recording, (recording - 1) * 5 + index % 5 + 1,
                            index, index + .8, '合成转写'))
        for person in range(1, 4):
            db.execute('''INSERT INTO persons(id,kind,display_name,unknown_number,created_by)
                VALUES (?,'Unknown',?,?,'system')''', (person, f'未知人物 {person}', person))
            sample = data / 'voice-samples' / f'{person}.wav'
            with wave.open(str(sample), 'wb') as audio:
                audio.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
                audio.writeframes(b'\0\0' * 16000 * 5)
            db.execute('''INSERT INTO voice_samples
                (person_id,speaker_id,start,end,duration,audio_path,embedding,
                 model_identity,provenance,quality_score,source_segments,confirmation_id)
                VALUES (?,?,0,5,5,?,?,'synthetic','Auto-enrollment',.8,?,NULL)''',
                       (person, person, str(sample.relative_to(data)),
                        bytes([person]) * 16, f'[{person}]'))
        for speaker in range(1, 11):
            db.execute('''INSERT INTO attributions(speaker_id,person_id,status,decider)
                VALUES (?,?,'Auto','system')''', (speaker, (speaker - 1) % 3 + 1))
        for table, count in (('recordings', 2), ('persons', 3), ('voice_samples', 3),
                             ('sample_sources', 3), ('attributions', 10),
                             ('candidates', 0), ('segment_attributions', 0)):
            assert db.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0] == count
        assert not db.execute('PRAGMA foreign_key_check').fetchall()
    before = library_snapshot(data)
    assert all(row['speaker_id'] is not None and row['confirmation_id'] is None
               for row in before['voice_samples'])
    return browser(app), data, before


@pytest.mark.parametrize('operation', ['reanalyze', 'delete'])
def test_legacy_recordings_only_null_sample_speaker_id(legacy_case, operation):
    client, data, before = legacy_case
    identifiers = (1, 2) if operation == 'reanalyze' else (1,)
    with Worker(data, runner=stub) as worker:
        for identifier in identifiers:
            response = client.post(f'/recordings/{identifier}/{operation}',
                                   data={'csrf': 'test-csrf', 'confirmed': 'yes'})
            assert response.status_code == 303
            if operation == 'reanalyze':
                assert worker.process_next()
            after = library_snapshot(data)
            expected = before | {'voice_samples': [row | {'speaker_id': None}
                                                   for row in before['voice_samples']]}
            # Compare every column, all rows, file inventory and file hashes.
            assert after == expected
            assert len(after['audio']) == 3
            with connect(data) as db:
                assert not db.execute('PRAGMA foreign_key_check').fetchall()
                assert db.execute('SELECT COUNT(*) FROM segment_attributions').fetchone()[0] == 0
                assert db.execute('SELECT COUNT(*) FROM candidates').fetchone()[0] == 0
                assert db.execute('SELECT COUNT(*) FROM attributions').fetchone()[0] == (
                    10 - 5 * identifier if operation == 'reanalyze' else 5)
                if operation == 'reanalyze':
                    assert db.execute('SELECT status FROM recordings WHERE id=?',
                                      (identifier,)).fetchone()[0] == 'ready'
                else:
                    assert not db.execute('SELECT * FROM recordings WHERE id=1').fetchall()
