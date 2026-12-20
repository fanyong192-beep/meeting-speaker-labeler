"""SQLite schema shared by the web service and the serial worker."""
import json
import logging
import math
import re
import sqlite3

from voiceprint.margin import segment_evidence


def connect(data):
    db = sqlite3.connect(data / 'recordings.sqlite3', timeout=60)
    from voiceprint.speaker_names import speaker_name
    db.create_function('ui_speaker_name', 3, lambda name, number, label: speaker_name(name, number, label, explicit=(name is not None and number is None)))
    db.row_factory = sqlite3.Row
    db.execute('PRAGMA foreign_keys=ON')
    db.execute('PRAGMA secure_delete=ON')
    return db


def migrate(data):
    from voiceprint.quality import DEFAULT_THRESHOLD, refresh_clean_seconds

    with connect(data) as db:
        db.execute('BEGIN IMMEDIATE')
        columns = {row['name'] for row in db.execute('PRAGMA table_info(recordings)')}
        for name in ('failure_stage', 'failure_reason', 'queued_at', 'recorded_at'):
            if name not in columns:
                db.execute(f'ALTER TABLE recordings ADD COLUMN {name} TEXT')
        db.execute('UPDATE recordings SET queued_at=uploaded_at WHERE queued_at IS NULL')
        db.executescript('''
            CREATE TABLE IF NOT EXISTS speakers (
                id INTEGER PRIMARY KEY, recording_id INTEGER NOT NULL REFERENCES recordings(id) ON DELETE CASCADE,
                label INTEGER NOT NULL, UNIQUE(recording_id, label), UNIQUE(recording_id, id));
            CREATE TABLE IF NOT EXISTS segments (
                id INTEGER PRIMARY KEY, recording_id INTEGER NOT NULL REFERENCES recordings(id) ON DELETE CASCADE,
                speaker_id INTEGER NOT NULL, start REAL NOT NULL CHECK(start >= 0),
                end REAL NOT NULL CHECK(end > start), text TEXT NOT NULL,
                overlap INTEGER NOT NULL CHECK(overlap IN (0,1)),
                FOREIGN KEY(recording_id, speaker_id) REFERENCES speakers(recording_id, id));
            CREATE INDEX IF NOT EXISTS segments_recording ON segments(recording_id, start, id);
        ''')

        for table, name, kind in (('recordings', 'noise_profile', 'TEXT'),
                                  ('recordings', 'overlap_intervals', 'TEXT'),
                                  ('segments', 'clean_subspans', 'TEXT'),
                                  ('segments', 'quality_score', 'REAL'),
                                  ('speakers', 'clean_speech_seconds', 'REAL NOT NULL DEFAULT 0')):
            names = {row['name'] for row in db.execute(f'PRAGMA table_info({table})')}
            if name not in names:
                db.execute(f'ALTER TABLE {table} ADD COLUMN {name} {kind}')
        db.execute("CREATE TABLE IF NOT EXISTS quality_settings (name TEXT PRIMARY KEY, value REAL NOT NULL CHECK(value BETWEEN 0 AND 1))")
        db.execute("INSERT OR IGNORE INTO quality_settings VALUES ('quality_threshold', ?)", (DEFAULT_THRESHOLD,))
        db.execute("INSERT OR IGNORE INTO quality_settings VALUES ('overlap_guard_seconds', 0.15)")
        db.execute("INSERT OR IGNORE INTO quality_settings VALUES ('clean_min_subspan_seconds', 0.3)")
        db.execute("""CREATE TABLE IF NOT EXISTS quality_setting_history (
            id INTEGER PRIMARY KEY, old_value REAL NOT NULL, new_value REAL NOT NULL,
            changed_by TEXT NOT NULL, changed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)""")
        db.executescript('''
            CREATE TABLE IF NOT EXISTS library_state (
                id INTEGER PRIMARY KEY CHECK(id=1), library_version INTEGER NOT NULL DEFAULT 0,
                next_unknown_number INTEGER NOT NULL DEFAULT 1, model_identity TEXT);
            INSERT OR IGNORE INTO library_state(id) VALUES (1);
            CREATE TABLE IF NOT EXISTS identification_settings (
                name TEXT PRIMARY KEY, value REAL NOT NULL);
            INSERT OR IGNORE INTO identification_settings VALUES
                ('t_high', 0.80), ('t_low', 0.50), ('s_min', 3.0), ('max_samples_per_speaker', 5);
            CREATE TABLE IF NOT EXISTS persons (
                id INTEGER PRIMARY KEY, kind TEXT NOT NULL CHECK(kind IN ('Named','Unknown')),
                display_name TEXT NOT NULL, unknown_number INTEGER UNIQUE,
                created_by TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
            CREATE TABLE IF NOT EXISTS voice_samples (
                id INTEGER PRIMARY KEY, person_id INTEGER NOT NULL REFERENCES persons(id) ON DELETE CASCADE,
                speaker_id INTEGER NOT NULL REFERENCES speakers(id) ON DELETE CASCADE,
                start REAL NOT NULL, end REAL NOT NULL, duration REAL NOT NULL,
                audio_path TEXT NOT NULL, embedding BLOB NOT NULL, model_identity TEXT NOT NULL,
                provenance TEXT NOT NULL, quality_score REAL NOT NULL);
            CREATE INDEX IF NOT EXISTS voice_samples_person ON voice_samples(person_id);
            CREATE TABLE IF NOT EXISTS candidates (
                speaker_id INTEGER NOT NULL REFERENCES speakers(id) ON DELETE CASCADE,
                person_id INTEGER NOT NULL REFERENCES persons(id), voice_score REAL NOT NULL,
                library_version INTEGER NOT NULL, PRIMARY KEY(speaker_id, person_id));
            CREATE TABLE IF NOT EXISTS attributions (
                id INTEGER PRIMARY KEY, speaker_id INTEGER NOT NULL REFERENCES speakers(id) ON DELETE CASCADE,
                person_id INTEGER REFERENCES persons(id), status TEXT NOT NULL,
                decider TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
        ''')
        db.executescript("""
            CREATE TABLE IF NOT EXISTS segment_attributions (
                id INTEGER PRIMARY KEY,
                segment_id INTEGER NOT NULL REFERENCES segments(id) ON DELETE CASCADE,
                person_id INTEGER REFERENCES persons(id),
                action TEXT NOT NULL CHECK(action IN ('select','create','unidentified','restore')),
                decider TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
            CREATE INDEX IF NOT EXISTS segment_attributions_latest ON segment_attributions(segment_id,id);
        """)
        speaker_columns = {row['name'] for row in db.execute('PRAGMA table_info(speakers)')}
        if 'embedding' not in speaker_columns:
            db.execute('ALTER TABLE speakers ADD COLUMN embedding BLOB')
        if 'tier' not in speaker_columns:
            db.execute('ALTER TABLE speakers ADD COLUMN tier TEXT')
        if 'attribution_person_id' not in speaker_columns:
            db.execute('ALTER TABLE speakers ADD COLUMN attribution_person_id INTEGER')
        if 'attribution_status' not in speaker_columns:
            db.execute('ALTER TABLE speakers ADD COLUMN attribution_status TEXT')
        if 'attribution_decider' not in speaker_columns:
            db.execute('ALTER TABLE speakers ADD COLUMN attribution_decider TEXT')
        sample_columns = {row['name'] for row in db.execute('PRAGMA table_info(voice_samples)')}
        if 'source_segments' not in sample_columns:
            db.execute("ALTER TABLE voice_samples ADD COLUMN source_segments TEXT NOT NULL DEFAULT '[]'")

        if 'confirmation_id' not in sample_columns:
            db.execute('ALTER TABLE voice_samples ADD COLUMN confirmation_id INTEGER REFERENCES attributions(id)')
        db.execute("""CREATE TABLE IF NOT EXISTS person_name_history (
            id INTEGER PRIMARY KEY, person_id INTEGER NOT NULL REFERENCES persons(id),
            old_name TEXT NOT NULL, new_name TEXT NOT NULL, changed_by TEXT NOT NULL,
            changed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)""")

        person_columns = {row['name'] for row in db.execute('PRAGMA table_info(persons)')}
        if 'retired_at' not in person_columns:
            db.execute('ALTER TABLE persons ADD COLUMN retired_at TEXT')
        if 'scored_version' not in speaker_columns:
            db.execute('ALTER TABLE speakers ADD COLUMN scored_version INTEGER NOT NULL DEFAULT -1')
            # Establish a deployment baseline without rewriting existing decisions/evidence.
            db.execute('UPDATE speakers SET scored_version=(SELECT library_version FROM library_state WHERE id=1)')
        db.execute('CREATE INDEX IF NOT EXISTS speakers_scored_version ON speakers(scored_version)')
        db.execute('CREATE INDEX IF NOT EXISTS attributions_speaker ON attributions(speaker_id,id)')
        db.execute('CREATE INDEX IF NOT EXISTS voice_samples_speaker ON voice_samples(speaker_id)')
        for name, kind in (('merged_into', 'INTEGER REFERENCES persons(id)'), ('deleted_at', 'TEXT')):
            if name not in person_columns:
                db.execute(f'ALTER TABLE persons ADD COLUMN {name} {kind}')
        db.execute('''CREATE TABLE IF NOT EXISTS sample_sources (
            sample_id INTEGER PRIMARY KEY REFERENCES voice_samples(id) ON DELETE CASCADE,
            recording_id INTEGER NOT NULL, recording_title TEXT NOT NULL, heard_at TEXT NOT NULL)''')
        source_columns = {row['name'] for row in db.execute('PRAGMA table_info(sample_sources)')}
        if 'confirmation_ref' not in source_columns:
            db.execute('ALTER TABLE sample_sources ADD COLUMN confirmation_ref INTEGER')
        db.execute('''INSERT OR IGNORE INTO sample_sources(sample_id,recording_id,recording_title,heard_at)
            SELECT v.id,r.id,COALESCE(NULLIF(r.title,''),r.filename),r.uploaded_at
            FROM voice_samples v JOIN speakers s ON s.id=v.speaker_id
            JOIN recordings r ON r.id=s.recording_id''')
        db.execute('''UPDATE sample_sources SET confirmation_ref=(SELECT confirmation_id FROM voice_samples WHERE id=sample_id)
            WHERE confirmation_ref IS NULL''')
        db.execute('''CREATE TABLE IF NOT EXISTS file_deletions (
            path TEXT PRIMARY KEY, root TEXT NOT NULL)''')
        # Samples outlive source Speakers and confirmation history after Recording deletion.
        if any(row['from'] == 'speaker_id' and row['on_delete'] == 'CASCADE'
               for row in db.execute('PRAGMA foreign_key_list(voice_samples)')):
            db.commit()
            db.execute('PRAGMA foreign_keys=OFF')
            db.execute('BEGIN IMMEDIATE')
            db.execute('''CREATE TABLE voice_samples_retained (
                id INTEGER PRIMARY KEY, person_id INTEGER NOT NULL REFERENCES persons(id) ON DELETE CASCADE,
                speaker_id INTEGER REFERENCES speakers(id) ON DELETE SET NULL,
                start REAL NOT NULL, end REAL NOT NULL, duration REAL NOT NULL,
                audio_path TEXT NOT NULL, embedding BLOB NOT NULL, model_identity TEXT NOT NULL,
                provenance TEXT NOT NULL, quality_score REAL NOT NULL,
                source_segments TEXT NOT NULL DEFAULT '[]',
                confirmation_id INTEGER REFERENCES attributions(id) ON DELETE SET NULL)''')
            db.execute('INSERT INTO voice_samples_retained SELECT * FROM voice_samples')
            db.execute('DROP TABLE voice_samples')
            db.execute('ALTER TABLE voice_samples_retained RENAME TO voice_samples')
            db.execute('CREATE INDEX voice_samples_person ON voice_samples(person_id)')
            db.execute('CREATE INDEX voice_samples_speaker ON voice_samples(speaker_id)')
            db.commit()
            db.execute('PRAGMA foreign_keys=ON')
        db.execute('''CREATE TRIGGER IF NOT EXISTS voice_sample_source AFTER INSERT ON voice_samples
            BEGIN INSERT INTO sample_sources(sample_id,recording_id,recording_title,heard_at,confirmation_ref)
                SELECT NEW.id,r.id,COALESCE(NULLIF(r.title,''),r.filename),r.uploaded_at,NEW.confirmation_id
                FROM speakers s JOIN recordings r ON r.id=s.recording_id WHERE s.id=NEW.speaker_id;
            END''')
        db.execute('''CREATE TABLE IF NOT EXISTS human_sample_moves (
            sample_id INTEGER PRIMARY KEY REFERENCES voice_samples(id) ON DELETE CASCADE,
            moved_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)''')
        db.execute("""CREATE TRIGGER IF NOT EXISTS sample_confirmation_source AFTER UPDATE OF confirmation_id ON voice_samples
            WHEN NEW.confirmation_id IS NOT NULL
            BEGIN UPDATE sample_sources SET confirmation_ref=NEW.confirmation_id WHERE sample_id=NEW.id; END""")
        # Serialize additive migrations when web and worker start together.
        db.commit()
        db.execute('BEGIN IMMEDIATE')
        attribution_columns = {row['name'] for row in db.execute('PRAGMA table_info(attributions)')}
        for name, kind in (('weights', 'TEXT'), ('rationale', 'TEXT')):
            if name not in attribution_columns:
                db.execute(f'ALTER TABLE attributions ADD COLUMN {name} {kind}')
        db.execute('''CREATE TABLE IF NOT EXISTS write_audit (
            id INTEGER PRIMARY KEY, caller TEXT NOT NULL, operation TEXT NOT NULL,
            target TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)''')

        # Single-recording evidence is appended after all legacy migrations.
        db.execute('''CREATE TABLE IF NOT EXISTS segment_margin (
            segment_id INTEGER PRIMARY KEY REFERENCES segments(id) ON DELETE CASCADE,
            model TEXT, vector BLOB, own_similarity REAL, best_other_similarity REAL,
            margin REAL, candidates TEXT NOT NULL, comparison_status TEXT NOT NULL,
            has_comparison_speaker INTEGER NOT NULL CHECK(has_comparison_speaker IN (0,1)))''')
        db.execute('''CREATE TABLE IF NOT EXISTS diarization_centers (
            speaker_id INTEGER PRIMARY KEY REFERENCES speakers(id) ON DELETE CASCADE,
            model TEXT NOT NULL, vector BLOB NOT NULL)''')

        # A system Speaker has a diarization label. Human Speakers have no label.
        db.commit()
        db.execute('PRAGMA foreign_keys=OFF')
        db.execute('BEGIN IMMEDIATE')
        if 'origin' not in {row['name'] for row in db.execute('PRAGMA table_info(speakers)')}:
            schema = db.execute("SELECT sql FROM sqlite_master WHERE name='speakers'").fetchone()[0]
            artifacts = db.execute("""SELECT sql FROM sqlite_master WHERE tbl_name='speakers'
                AND type IN ('index','trigger') AND sql IS NOT NULL""").fetchall()
            db.execute(schema.replace('CREATE TABLE speakers', 'CREATE TABLE speakers_local', 1)
                       .replace('label INTEGER NOT NULL', 'label INTEGER', 1))
            db.execute('INSERT INTO speakers_local SELECT * FROM speakers')
            sample_trigger = db.execute(
                "SELECT sql FROM sqlite_master WHERE name='voice_sample_source'").fetchone()['sql']
            db.execute('DROP TRIGGER voice_sample_source')
            db.execute('DROP TABLE speakers')
            db.execute('ALTER TABLE speakers_local RENAME TO speakers')
            db.execute(sample_trigger)
            for artifact in artifacts:
                db.execute(artifact['sql'])
            db.execute("ALTER TABLE speakers ADD COLUMN display_name TEXT")
            db.execute("""ALTER TABLE speakers ADD COLUMN origin TEXT NOT NULL DEFAULT 'system'
                CHECK((origin='system' AND label IS NOT NULL) OR
                      (origin='human' AND label IS NULL AND display_name IS NOT NULL))""")
            if db.execute('PRAGMA foreign_key_check').fetchone():
                raise sqlite3.IntegrityError('Invalid foreign key after Speaker migration')
        db.commit()
        db.execute('PRAGMA foreign_keys=ON')

        # Legacy Person targets are historical snapshots, with no inferred local Speaker.
        db.execute('BEGIN IMMEDIATE')
        if 'recording_id' not in {row['name'] for row in db.execute('PRAGMA table_info(segment_attributions)')}:
            db.execute("""CREATE TABLE segment_attributions_local (
                id INTEGER PRIMARY KEY,
                recording_id INTEGER NOT NULL REFERENCES recordings(id) ON DELETE CASCADE,
                segment_id INTEGER REFERENCES segments(id) ON DELETE SET NULL,
                start REAL NOT NULL CHECK(start >= 0),
                end REAL NOT NULL CHECK(end > start),
                speaker_id INTEGER,
                action TEXT NOT NULL CHECK(action IN ('select','create','unidentified','restore','confirm')),
                decider TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                legacy_person_id INTEGER, legacy_person_name TEXT,
                FOREIGN KEY(recording_id, speaker_id) REFERENCES speakers(recording_id, id)
                    DEFERRABLE INITIALLY DEFERRED)""")
            db.execute("""INSERT INTO segment_attributions_local
                (id, recording_id, segment_id, start, end, speaker_id, action, decider, created_at,
                 legacy_person_id, legacy_person_name)
                SELECT a.id, g.recording_id, a.segment_id, g.start, g.end,
                       CASE WHEN a.action='restore' THEN g.speaker_id END,
                       a.action, a.decider, a.created_at, a.person_id, p.display_name
                FROM segment_attributions a LEFT JOIN segments g ON g.id=a.segment_id
                LEFT JOIN persons p ON p.id=a.person_id""")
            db.execute('DROP TABLE segment_attributions')
            db.execute('ALTER TABLE segment_attributions_local RENAME TO segment_attributions')
            db.execute('CREATE INDEX segment_attributions_latest ON segment_attributions(segment_id,id)')
            db.execute('CREATE INDEX segment_attributions_recording ON segment_attributions(recording_id,start,end)')

        if 'carry_reason' not in {row['name'] for row in db.execute('PRAGMA table_info(segments)')}:
            db.execute('ALTER TABLE segments ADD COLUMN carry_reason TEXT')

        # Append-only recording-local rename audit, independent of library history.
        db.execute("""CREATE TABLE IF NOT EXISTS speaker_rename_history (
            id INTEGER PRIMARY KEY,
            recording_id INTEGER NOT NULL REFERENCES recordings(id) ON DELETE CASCADE,
            speaker_id INTEGER NOT NULL REFERENCES speakers(id) ON DELETE CASCADE,
            old_name TEXT NOT NULL, new_name TEXT NOT NULL, decider TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)""")

        # Keep the setting, audit and cached clean seconds in one write transaction.
        # A human may deliberately have selected the old default again.
        old = db.execute("SELECT value FROM quality_settings WHERE name='quality_threshold'").fetchone()[0]
        human = db.execute("SELECT 1 FROM quality_setting_history WHERE changed_by='human' LIMIT 1").fetchone()
        if old == .5 and human is None:
            db.execute("UPDATE quality_settings SET value=? WHERE name='quality_threshold'", (DEFAULT_THRESHOLD,))
            db.execute("""INSERT INTO quality_setting_history(old_value,new_value,changed_by)
                VALUES (?,?,'migration-quality-v2')""", (old, DEFAULT_THRESHOLD))
            refresh_clean_seconds(db)

        db.execute("""CREATE TABLE IF NOT EXISTS speaker_rename_archive (
            id INTEGER PRIMARY KEY,
            recording_id INTEGER NOT NULL REFERENCES recordings(id) ON DELETE CASCADE,
            original_speaker_id INTEGER NOT NULL, old_name TEXT NOT NULL,
            new_name TEXT NOT NULL, decider TEXT NOT NULL, created_at TEXT NOT NULL)""")
        # Legacy reanalysis materialized default names. Human renames always have
        # an append-only audit. Preserve every audited name, even "说话人 2".
        db.execute('DROP INDEX IF EXISTS speakers_recording_name')
        db.execute('DROP TRIGGER IF EXISTS speakers_default_number_insert')
        db.execute('DROP INDEX IF EXISTS speakers_default_number')
        if 'default_number' not in {row['name'] for row in db.execute('PRAGMA table_info(speakers)')}:
            db.execute('ALTER TABLE speakers ADD COLUMN default_number INTEGER CHECK(default_number>0)')
            db.execute("""UPDATE speakers SET default_number=label+1
                WHERE origin='system' AND label>=0 AND display_name IS NULL""")
            generated = db.execute("""SELECT id,display_name FROM speakers s
                WHERE origin='system' AND display_name IS NOT NULL
                AND NOT EXISTS (SELECT 1 FROM speaker_rename_history h WHERE h.speaker_id=s.id)
                AND NOT EXISTS (SELECT 1 FROM speaker_rename_archive a WHERE a.original_speaker_id=s.id)""")
            for row in generated.fetchall():
                match = re.fullmatch(r'说话人 ([1-9][0-9]*)', row['display_name'])
                if match:
                    db.execute('UPDATE speakers SET display_name=NULL,default_number=? WHERE id=?',
                               (int(match[1]), row['id']))
        db.execute("""CREATE UNIQUE INDEX IF NOT EXISTS speakers_explicit_name
            ON speakers(recording_id,display_name)
            WHERE (origin='human' OR label>=0) AND display_name IS NOT NULL""")
        db.execute("""CREATE UNIQUE INDEX IF NOT EXISTS speakers_default_number
            ON speakers(recording_id,default_number)
            WHERE origin='system' AND label>=0 AND display_name IS NULL""")
        db.execute("""CREATE TRIGGER IF NOT EXISTS speakers_default_number_insert
            AFTER INSERT ON speakers WHEN NEW.origin='system' AND NEW.label>=0
                AND NEW.display_name IS NULL AND NEW.default_number IS NULL
            BEGIN
                UPDATE speakers SET default_number=NEW.label+1 WHERE id=NEW.id
                    AND NOT EXISTS (SELECT 1 FROM speakers WHERE recording_id=NEW.recording_id
                        AND default_number=NEW.label+1 AND id<>NEW.id);
                UPDATE speakers SET default_number=(
                    SELECT MIN(n) FROM (
                        SELECT 1 n UNION ALL SELECT 2 UNION ALL SELECT 3 UNION ALL SELECT 4
                        UNION ALL SELECT 5 UNION ALL SELECT 6 UNION ALL SELECT 7 UNION ALL SELECT 8
                        UNION ALL SELECT 9 UNION ALL SELECT 10 UNION ALL SELECT 11 UNION ALL SELECT 12
                        UNION ALL SELECT 13 UNION ALL SELECT 14 UNION ALL SELECT 15 UNION ALL SELECT 16
                        UNION ALL SELECT 17 UNION ALL SELECT 18 UNION ALL SELECT 19 UNION ALL SELECT 20
                        UNION ALL SELECT 21 UNION ALL SELECT 22 UNION ALL SELECT 23 UNION ALL SELECT 24
                        UNION ALL SELECT 25 UNION ALL SELECT 26 UNION ALL SELECT 27 UNION ALL SELECT 28
                        UNION ALL SELECT 29 UNION ALL SELECT 30 UNION ALL SELECT 31 UNION ALL SELECT 32
                    ) WHERE n NOT IN (SELECT default_number FROM speakers
                        WHERE recording_id=NEW.recording_id AND id<>NEW.id)
                ) WHERE id=NEW.id AND default_number IS NULL;
            END""")
        db.execute("""CREATE TABLE IF NOT EXISTS rename_carry_notes (
            id INTEGER PRIMARY KEY,
            recording_id INTEGER NOT NULL REFERENCES recordings(id) ON DELETE CASCADE,
            name TEXT NOT NULL, dismissed INTEGER NOT NULL DEFAULT 0)""")


def configured_delta(data):
    """Read optional settings.json margin_delta. Absence skips the Margin rule."""
    path = data / 'settings.json'
    delta = (json.loads(path.read_text()) if path.exists() else {}).get('margin_delta')
    if delta is None:
        logging.getLogger(__name__).warning('需确认门槛 δ 未配置，跳过 Margin 规则，仅应用干净语音少于 3 秒规则')
    elif isinstance(delta, bool) or not isinstance(delta, (int, float)) or not math.isfinite(delta):
        raise ValueError('margin_delta must be a finite number or null')
    return delta


def persist_evidence(db, recording_id, work):
    """Called within save_transcript's transaction after Segment inserts.

    Legacy and stub pipelines without retained windows receive explicit
    missing-evidence rows. Reanalysis replaces rows through the Segment and
    Speaker cascades. Candidate labels belong to this Recording.
    """
    path = work / 'diarization-evidence.npz' if work is not None else None
    evidence = None
    if path is not None and path.exists():
        import numpy as np

        with np.load(path, allow_pickle=False) as saved:
            evidence = {name: saved[name] for name in saved.files}
    speakers = list(db.execute("SELECT id,label FROM speakers WHERE recording_id=? AND origin='system' AND label>=0", (recording_id,)))
    model = None
    if evidence is not None:
        model = str(evidence['model'])
        active = {row['label'] for row in speakers}
        indices = [i for i, label in enumerate(evidence['labels']) if int(label) in active]
        centers = evidence['centers'][indices]
        labels = evidence['labels'][indices]
        by_label = dict(zip(labels, centers))
        for row in speakers:
            db.execute('INSERT INTO diarization_centers(speaker_id,model,vector) VALUES (?,?,?)',
                       (row['id'], model, by_label[row['label']].astype('<f4').tobytes()))
    for row in db.execute('''SELECT g.id,g.start,g.end,s.label FROM segments g JOIN speakers s ON s.id=g.speaker_id
                             WHERE g.recording_id=? ORDER BY g.start,g.end,g.id''', (recording_id,)):
        if evidence is None:
            result = dict(vector=None, own_similarity=None, best_other_similarity=None,
                          margin=None, candidates=[], comparison_status='missing_evidence',
                          has_comparison_speaker=len(speakers) > 1)
        else:
            result = segment_evidence(row['start'], row['end'], row['label'], evidence['windows'],
                                      evidence['vectors'], centers, labels)
        db.execute('''INSERT INTO segment_margin(segment_id,model,vector,own_similarity,
            best_other_similarity,margin,candidates,comparison_status,has_comparison_speaker)
            VALUES (?,?,?,?,?,?,?,?,?)''',
                   (row['id'], model, result['vector'], result['own_similarity'],
                    result['best_other_similarity'], result['margin'],
                    json.dumps(result['candidates'], separators=(',', ':')), result['comparison_status'],
                    int(result['has_comparison_speaker'])))
