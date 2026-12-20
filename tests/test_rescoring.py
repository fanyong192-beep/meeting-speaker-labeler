import json

import numpy as np
import pytest

from test_upload import platform
from test_processing import browser
from test_labeling import label, speaker_fixture
from voiceprint.identification import _voiceprint, enroll_recording
from voiceprint.rescoring import rescore_next, retire_empty_unknowns
from voiceprint.storage import connect, migrate
from voiceprint.worker import Worker


def seed(data, speaker, recording, original, vector=(1, 0)):
    work = data / f'work-{speaker}'
    work.mkdir()
    (work / 'speaker-embeddings.json').write_text(json.dumps(dict(model='test-cam++-v1', speakers={'0': vector})))
    with connect(data) as db:
        enroll_recording(db, data, recording, work, original, original)
        return db.execute('SELECT attribution_person_id FROM speakers WHERE id=?', (speaker,)).fetchone()[0]


def drain(data, scorer=None):
    with Worker(data, scorer=scorer) as worker:
        for _ in range(100):
            if not worker.process_next():
                return
    pytest.fail('Re-scoring did not converge')


def test_override_rebuilds_both_voiceprints_and_queues_background_work(platform):
    app, data = platform
    client = browser(app)
    first, _, _ = speaker_fixture(data, 12)
    second, _, _ = speaker_fixture(data, 13)
    third, _, _ = speaker_fixture(data, 14)
    with connect(data) as db:
        db.execute('UPDATE speakers SET embedding=? WHERE id=?', (np.array([0, 1], dtype='<f4').tobytes(), second))
        db.execute('UPDATE speakers SET embedding=? WHERE id=?', (np.array([.6, .8], dtype='<f4').tobytes(), third))
    label(client, data, first, 'create', name='X')
    label(client, data, second, 'create', name='Y')
    with connect(data) as db:
        x, y = [row[0] for row in db.execute('SELECT id FROM persons ORDER BY id')]
    label(client, data, third, 'select', person_id=x)
    pending, _, _ = speaker_fixture(data, 15)
    with connect(data) as db:
        before = [_voiceprint(db, person).copy() for person in (x, y)]
        version = db.execute('SELECT library_version FROM library_state').fetchone()[0]
    assert label(client, data, first, 'select', person_id=y).status_code == 303
    with connect(data) as db:
        assert db.execute('SELECT person_id FROM voice_samples WHERE speaker_id=?', (first,)).fetchone()[0] == y
        assert [db.execute('SELECT COUNT(*) FROM voice_samples WHERE person_id=?', (p,)).fetchone()[0] for p in (x, y)] == [1, 2]
        assert all(not np.allclose(old, _voiceprint(db, p)) for old, p in zip(before, (x, y)))
        assert db.execute('SELECT library_version FROM library_state').fetchone()[0] == version + 1
        assert db.execute('SELECT tier FROM speakers WHERE id=?', (pending,)).fetchone()[0] == 'Human review'
    drain(data)
    with connect(data) as db:
        assert db.execute('SELECT tier FROM speakers WHERE id=?', (pending,)).fetchone()[0] == 'Agent review'
        assert db.execute('SELECT COUNT(*) FROM voice_samples').fetchone()[0] == 3


def test_duplicate_unknown_cleanup_and_number_never_reused(platform):
    app, data = platform
    first, recording, original = speaker_fixture(data, 12)
    unknown = seed(data, first, recording, original)
    second, _, _ = speaker_fixture(data, 13)
    label(browser(app), data, second, 'create', name='真实人物')
    with connect(data) as db:
        seed_path = data.parent / db.execute('SELECT audio_path FROM voice_samples WHERE speaker_id=?', (first,)).fetchone()[0]
        named = db.execute("SELECT id FROM persons WHERE kind='Named'").fetchone()[0]
        before = db.execute('SELECT library_version FROM library_state').fetchone()[0]
    drain(data)
    with connect(data) as db:
        assert db.execute('SELECT attribution_person_id,attribution_status,tier FROM speakers WHERE id=?', (first,)).fetchone()[:] == (named, 'confirmed', 'Auto')
        assert db.execute('SELECT retired_at FROM persons WHERE id=?', (unknown,)).fetchone()[0]
        assert db.execute('SELECT COUNT(*) FROM voice_samples').fetchone()[0] == 1
        assert _voiceprint(db, unknown) is None
        assert db.execute('SELECT library_version FROM library_state').fetchone()[0] == before + 1
        assert db.execute('SELECT COUNT(*) FROM attributions WHERE person_id=?', (unknown,)).fetchone()[0] == 1
    assert not seed_path.exists()
    assert '未知人物 1' not in browser(app).get('/persons').text
    third, recording, original = speaker_fixture(data, 14)
    fresh = seed(data, third, recording, original, vector=(-1, 0))
    with connect(data) as db:
        assert db.execute('SELECT unknown_number FROM persons WHERE id=?', (fresh,)).fetchone()[0] == 2
    assert label(browser(app), data, third, 'select', person_id=unknown).status_code == 422


@pytest.mark.parametrize('decider,target', [('human', None), ('system', 1), ('ReviewBot', 1)])
def test_confirmed_guard_preserves_speaker_candidates_history(platform, decider, target):
    app, data = platform
    first, _, _ = speaker_fixture(data, 12)
    label(browser(app), data, first, 'create', name='已注册')
    second, _, _ = speaker_fixture(data, 13)
    with connect(data) as db:
        db.execute("UPDATE speakers SET attribution_status='confirmed',attribution_decider=?,attribution_person_id=? WHERE id=?", (decider, target, second))
        db.execute("UPDATE attributions SET status='confirmed',decider=?,person_id=? WHERE speaker_id=?", (decider, target, second))
        db.execute('INSERT INTO candidates VALUES (?,?,.123,0)', (second, 1))
        db.execute("UPDATE recordings SET noise_profile='{}'")
        before = {table: [tuple(row) for row in db.execute(f'SELECT * FROM {table} ORDER BY 1')] for table in ('speakers', 'attributions', 'candidates', 'voice_samples', 'library_state')}
    drain(data)
    with connect(data) as db:
        assert before == {table: [tuple(row) for row in db.execute(f'SELECT * FROM {table} ORDER BY 1')] for table in before}


@pytest.mark.parametrize('score,clean,tier', [(.9, 12, 'Auto'), (.6, 12, 'Agent review'), (.1, 12, 'Human review'), (.9, 2, 'Agent review')])
def test_rerouting_all_tiers_never_admits_samples(platform, score, clean, tier):
    app, data = platform
    first, _, _ = speaker_fixture(data, 12)
    label(browser(app), data, first, 'create', name='已注册')
    second, _, _ = speaker_fixture(data, 13)
    with connect(data) as db:
        db.execute('UPDATE speakers SET clean_speech_seconds=? WHERE id=?', (clean, second))
        before = [tuple(row) for row in db.execute('SELECT * FROM voice_samples')]
        version = db.execute('SELECT library_version FROM library_state').fetchone()[0]
    drain(data, scorer=lambda a, b: score)
    with connect(data) as db:
        assert db.execute('SELECT tier,scored_version FROM speakers WHERE id=?', (second,)).fetchone()[:] == (tier, version)
        assert [tuple(row) for row in db.execute('SELECT * FROM voice_samples')] == before
        assert db.execute('SELECT library_version FROM library_state').fetchone()[0] == version
        assert db.execute('SELECT voice_score,library_version FROM candidates WHERE speaker_id=?', (second,)).fetchone()[:] == (score, version)
    assert not rescore_next(data)


def test_seed_does_not_confirm_itself_and_survives_worker_restart(platform):
    _, data = platform
    speaker, recording, original = speaker_fixture(data)
    person = seed(data, speaker, recording, original)
    drain(data)
    drain(data)
    with connect(data) as db:
        assert db.execute('SELECT attribution_status,attribution_person_id FROM speakers').fetchone()[:] == ('proposed', person)
        assert db.execute('SELECT COUNT(*) FROM voice_samples').fetchone()[0] == 1
        assert db.execute('SELECT COUNT(*) FROM candidates').fetchone()[0] == 0
        assert db.execute('SELECT COUNT(*) FROM attributions').fetchone()[0] == 2


def test_retirement_waits_for_last_effective_attribution(platform):
    app, data = platform
    first, recording, original = speaker_fixture(data, 12)
    person = seed(data, first, recording, original)
    second, _, _ = speaker_fixture(data, 13)
    with connect(data) as db:
        db.execute('UPDATE attributions SET person_id=? WHERE speaker_id=?', (person, second))
        db.execute('UPDATE speakers SET attribution_person_id=? WHERE id=?', (person, second))
    client = browser(app)
    label(client, data, first, 'unidentified')
    with connect(data) as db:
        assert db.execute('SELECT retired_at FROM persons').fetchone()[0] is None
    label(client, data, second, 'unidentified')
    with connect(data) as db:
        assert db.execute('SELECT retired_at FROM persons').fetchone()[0]
        assert db.execute('SELECT COUNT(*) FROM attributions WHERE person_id=?', (person,)).fetchone()[0] == 2


def test_failed_rescore_rolls_back_and_retries(platform):
    app, data = platform
    first, _, _ = speaker_fixture(data, 12)
    label(browser(app), data, first, 'create', name='已注册')
    second, _, _ = speaker_fixture(data, 13)
    with pytest.raises(ValueError, match='Invalid voice score'):
        rescore_next(data, scorer=lambda a, b: float('nan'))
    with connect(data) as db:
        assert db.execute('SELECT scored_version FROM speakers WHERE id=?', (second,)).fetchone()[0] == -1
        assert db.execute('SELECT COUNT(*) FROM candidates').fetchone()[0] == 0
    drain(data)
    with connect(data) as db:
        assert db.execute('SELECT tier FROM speakers WHERE id=?', (second,)).fetchone()[0] == 'Auto'


def test_migration_is_idempotent_and_does_not_drop_pending_work(platform):
    _, data = platform
    speaker_fixture(data)
    migrate(data)
    migrate(data)
    with connect(data) as db:
        assert db.execute('SELECT scored_version FROM speakers').fetchone()[0] == -1
        assert db.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
        assert not db.execute('PRAGMA foreign_key_check').fetchall()


def test_latest_confirmed_history_guards_a_stale_speaker_cache(platform):
    _, data = platform
    speaker, _, _ = speaker_fixture(data)
    with connect(data) as db:
        db.execute("INSERT INTO attributions(speaker_id,status,decider) VALUES (?,'confirmed','human')", (speaker,))
    assert not rescore_next(data)
    with connect(data) as db:
        assert db.execute('SELECT scored_version FROM speakers').fetchone()[0] == -1
        assert db.execute('SELECT COUNT(*) FROM attributions').fetchone()[0] == 2


def test_library_changes_are_coalesced_durably_without_an_embedding(platform):
    _, data = platform
    speaker, _, _ = speaker_fixture(data)
    with connect(data) as db:
        db.execute('UPDATE speakers SET embedding=NULL')
        db.execute('UPDATE library_state SET library_version=library_version+2')
    assert rescore_next(data)
    with connect(data) as db:
        assert db.execute('SELECT scored_version,attribution_person_id,tier FROM speakers').fetchone()[:] == (2, None, 'Human review')
        assert db.execute('SELECT COUNT(*) FROM voice_samples').fetchone()[0] == 0
        assert db.execute('SELECT COUNT(*) FROM persons').fetchone()[0] == 0
        assert db.execute('SELECT COUNT(*) FROM attributions').fetchone()[0] == 1
        db.execute('UPDATE library_state SET library_version=library_version+1')
    assert rescore_next(data)
    assert not rescore_next(data)
    with connect(data) as db:
        assert db.execute('SELECT scored_version FROM speakers').fetchone()[0] == 3
        assert db.execute('SELECT COUNT(*) FROM attributions').fetchone()[0] == 1


def test_overriding_confirmed_unknown_retires_it_and_preserves_history(platform):
    app, data = platform
    speaker, recording, original = speaker_fixture(data)
    person = seed(data, speaker, recording, original)
    client = browser(app)
    assert label(client, data, speaker, 'confirm').status_code == 303
    assert label(client, data, speaker, 'create', name='纠正后的人物').status_code == 303
    with connect(data) as db:
        assert db.execute('SELECT retired_at FROM persons WHERE id=?', (person,)).fetchone()[0]
        assert _voiceprint(db, person) is None
        assert db.execute('SELECT COUNT(*) FROM voice_samples WHERE person_id=?', (person,)).fetchone()[0] == 0
        assert db.execute('SELECT provenance FROM voice_samples').fetchone()[0] == 'Human confirmation'
        assert db.execute("SELECT COUNT(*) FROM attributions WHERE person_id=? AND status='confirmed'", (person,)).fetchone()[0] == 1


def test_legacy_migration_baselines_existing_library_without_evidence_changes(platform):
    _, data = platform
    speaker_fixture(data)
    with connect(data) as db:
        db.execute('UPDATE library_state SET library_version=7')
        db.execute('DROP INDEX speakers_scored_version')
        db.execute('ALTER TABLE speakers DROP COLUMN scored_version')
        db.execute('ALTER TABLE persons DROP COLUMN retired_at')
        before = [tuple(row) for row in db.execute('SELECT * FROM attributions')]
    migrate(data)
    with connect(data) as db:
        assert db.execute('SELECT scored_version FROM speakers').fetchone()[0] == 7
        assert [tuple(row) for row in db.execute('SELECT * FROM attributions')] == before
        db.execute('UPDATE library_state SET library_version=8')
    assert rescore_next(data)
