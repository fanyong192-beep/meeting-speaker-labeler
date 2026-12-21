"""Ticket 10 time-based carry-over through the normal persistence and HTTP paths."""
import json

import pytest

from test_upload import platform, upload
from test_library_features import library_dump
from test_processing import browser, stub
from test_labeling import speaker_fixture
from voiceprint.app import create_app
from voiceprint.reanalysis import snapshot_decisions
from voiceprint.segment_labeling import label_segment
from voiceprint.storage import connect
from voiceprint.worker import Worker


@pytest.fixture
def case(platform, monkeypatch):
    _, data = platform
    monkeypatch.delenv('VOICEPRINT_LIBRARY_FEATURES')
    app = create_app(data)
    speaker, recording, _ = speaker_fixture(data)
    # A current-phase Recording has no library-level writes.
    with connect(data) as db:
        db.execute('DELETE FROM attributions')
        db.execute('UPDATE recordings SET duration=300')
        segment = db.execute('SELECT id FROM segments').fetchone()[0]
        other = db.execute('INSERT INTO speakers(recording_id,label) VALUES (?,1)', (recording,)).lastrowid
    return app, data, recording, speaker, other, segment


def save(case, spans):
    _, data, recording, _, _, _ = case
    with connect(data) as db:
        row = db.execute('SELECT * FROM recordings WHERE id=?', (recording,)).fetchone()
    Worker(data).save_transcript(row, [dict(start=a, end=b, speaker=0, text='新片段',
                                          overlap=False, quality_score=.8) for a, b in spans],
                                 dict(quality_score=.8, speech_ratio=.8, noise_floor_dbfs=-40))



def run_pipeline(case, spans):
    def runner(stage, original, work):
        stub(stage, original, work)
        if stage == 'asr':
            (work / 'transcript.json').write_text(json.dumps([
                dict(start=a, end=b, speaker=0, text='新片段', overlap=False) for a, b in spans]))

    with connect(case[1]) as db:
        db.execute("UPDATE recordings SET status='queued' WHERE id=?", (case[2],))
    with Worker(case[1], runner=runner) as worker:
        assert worker.process_next()
    with connect(case[1]) as db:
        assert db.execute('SELECT status FROM recordings WHERE id=?', (case[2],)).fetchone()[0] == 'ready'


def rows(case):
    with connect(case[1]) as db:
        return db.execute('''SELECT g.*,a.action,a.speaker_id AS target,a.decider,a.created_at
            FROM segments g LEFT JOIN segment_attributions a ON a.id=(
                SELECT MAX(id) FROM segment_attributions WHERE segment_id=g.id)
            WHERE g.recording_id=? ORDER BY g.start''', (case[2],)).fetchall()


def decision(case, segment, action, target=None):
    with connect(case[1]) as db:
        db.execute('''INSERT INTO segment_attributions
            (recording_id,segment_id,start,end,speaker_id,action,decider,created_at)
            SELECT recording_id,id,start,end,?,?, 'human-test','2026-12-19' FROM segments WHERE id=?''',
                   (target, action, segment))


def page(case):
    response = browser(case[0]).get(f'/recordings/{case[2]}')
    assert response.status_code == 200
    return response.text


@pytest.mark.parametrize('action,mark', [('select', '已手动调整'), ('create', '已手动调整'),
                                        ('unidentified', '无法识别'), ('confirm', 'title="已确认"')])
def test_identical_boundaries_carry_every_action_and_mark(case, action, mark):
    _, data, _, speaker, other, segment = case
    label_segment(data, segment, action, speaker_id=other, name='人工嘉宾')
    with connect(data) as db:
        before = dict(db.execute('SELECT * FROM segment_attributions').fetchone())
        orphan = db.execute("INSERT INTO speakers(recording_id,origin,display_name) VALUES (?,'human','空闲嘉宾')",
                            (case[2],)).lastrowid
    run_pipeline(case, [(0, 12)])
    carried = rows(case)[0]
    assert carried['action'] == action and carried['target'] == (carried['speaker_id'] if action == 'confirm' else before['speaker_id'])
    assert carried['decider'] == before['decider'] and carried['created_at'] == before['created_at']
    assert carried['carry_reason'] is None and mark in page(case)
    assert '仅一位说话人，无可比较对象' in page(case)
    with connect(data) as db:
        assert db.execute('SELECT origin FROM speakers WHERE id=?', (orphan,)).fetchone()[0] == 'human'
        assert db.execute('SELECT segment_id FROM segment_attributions WHERE id=?', (before['id'],)).fetchone()[0] is None
        assert not db.execute('PRAGMA foreign_key_check').fetchall()
    # A second identical re-analysis preserves the same target and mark as well.
    run_pipeline(case, [(0, 12)])
    assert rows(case)[0]['target'] == (rows(case)[0]['speaker_id'] if action == 'confirm' else before['speaker_id']) and mark in page(case)


@pytest.mark.parametrize('end,carried', [(24, True), (24.01, False), (240, False)])
def test_half_threshold_and_five_percent_overlap(case, end, carried):
    decision(case, case[5], 'select', case[4])
    save(case, [(0, end)])
    row = rows(case)[0]
    assert (row['action'] == 'select') == carried
    if carried:
        assert row['target'] == case[4] and row['carry_reason'] is None
    else:
        assert row['target'] is None and row['carry_reason'] == '之前的手动调整无法沿用'
        assert '需确认</span>' in page(case) and row['carry_reason'] in page(case)


@pytest.mark.parametrize('null_targets', [False, True])
def test_conflict_precedes_sixty_percent_majority_including_null_actions(case, null_targets):
    _, data, recording, speaker, other, segment = case
    with connect(data) as db:
        db.execute('UPDATE segments SET end=6 WHERE id=?', (segment,))
        second = db.execute("INSERT INTO segments(recording_id,speaker_id,start,end,text,overlap) VALUES (?,?,6,10,'乙',0)",
                            (recording, speaker)).lastrowid
    decision(case, segment, 'confirm' if null_targets else 'select', None if null_targets else speaker)
    decision(case, second, 'unidentified' if null_targets else 'select', None if null_targets else other)
    save(case, [(0, 10)])
    row = rows(case)[0]
    assert row['action'] is None and row['target'] is None
    assert row['carry_reason'] == '之前的手动调整无法沿用'
    with connect(data) as db:
        assert db.execute('SELECT label FROM speakers WHERE id=?', (row['speaker_id'],)).fetchone()[0] == 0
    assert row['carry_reason'] in page(case) and '需确认</span>' in page(case)


@pytest.mark.parametrize('action,mark', [('confirm', 'title="已确认"'), ('unidentified', '无法识别')])
def test_null_target_actions_preserve_marks(case, action, mark):
    decision(case, case[5], action)
    save(case, [(0, 12)])
    assert rows(case)[0]['action'] == action and rows(case)[0]['target'] is None
    assert mark in page(case) and rows(case)[0]['carry_reason'] is None


def test_snapshot_uses_segment_times_and_matched_history_targets_follow(case):
    _, data, recording, speaker, other, segment = case
    decision(case, segment, 'select', speaker)
    decision(case, segment, 'select', other)
    with connect(data) as db:
        db.execute('UPDATE segment_attributions SET start=100,end=200')
        db.execute("UPDATE speakers SET display_name='被取代的旧目标' WHERE id=?", (speaker,))
        snap = snapshot_decisions(db, recording)
        assert len(snap) == 1 and (snap[0]['start'], snap[0]['end']) == (0, 12)
    save(case, [(0, 12)])
    assert rows(case)[0]['target'] == other
    # The old target is removed after its decision is carried to the new identity.
    assert '被取代的旧目标' not in page(case)
    with connect(data) as db:
        # Matched identity carries the superseded history target to the new row.
        assert db.execute('SELECT speaker_id FROM segment_attributions ORDER BY id LIMIT 1').fetchone()[0] == rows(case)[0]['speaker_id']
        assert not db.execute('SELECT id FROM speakers WHERE id=?', (speaker,)).fetchone()
        assert not db.execute('PRAGMA foreign_key_check').fetchall()


def test_unused_system_speakers_disappear(case):
    with connect(case[1]) as db:
        db.execute("UPDATE speakers SET display_name='应消失旧说话人' || id")
    save(case, [(0, 12)])
    with connect(case[1]) as db:
        assert db.execute('SELECT COUNT(*) FROM speakers').fetchone()[0] == 1
        assert db.execute('SELECT label,display_name FROM speakers').fetchone()[:] == (0, '应消失旧说话人1')


def test_uploaded_current_phase_reanalysis_keeps_nonempty_library_byte_identical(case):
    app, data, _, _, _, _ = case
    unrelated, _, _ = speaker_fixture(data, duration=13)
    with connect(data) as db:
        person = db.execute("INSERT INTO persons(kind,display_name,created_by) VALUES ('Named','无关人物','human')").lastrowid
        db.execute('INSERT INTO candidates VALUES (?,?,.8,1)', (unrelated, person))
        db.execute("""INSERT INTO voice_samples(person_id,speaker_id,start,end,duration,audio_path,
            embedding,model_identity,provenance,quality_score)
            VALUES (?,?,0,5,5,'voice-samples/canary.wav',?,'synthetic','Auto-enrollment',.8)""",
                   (person, unrelated, b'vector'))
    before = library_dump(data)
    client = browser(app)
    assert upload(client, 'test-csrf', (data / 'originals' / 'test-12.wav').read_bytes()).status_code == 303
    with connect(data) as db:
        recording = db.execute("SELECT id FROM recordings WHERE status='queued'").fetchone()[0]
    with Worker(data, runner=stub) as worker:
        assert worker.process_next()
        assert library_dump(data) == before
        assert client.post(f'/recordings/{recording}/reanalyze',
                           data={'csrf': 'test-csrf', 'confirmed': 'yes'}).status_code == 303
        assert worker.process_next()
    assert library_dump(data) == before
    with connect(data) as db:
        assert db.execute('SELECT status FROM recordings WHERE id=?', (recording,)).fetchone()[0] == 'ready'
        assert not db.execute('PRAGMA foreign_key_check').fetchall()


@pytest.mark.parametrize('route', ['reanalyze', 'retry', 'reprocess'])
def test_routes_confirmation_states_and_failure_recovery(case, route):
    app, data, recording, _, _, segment = case
    decision(case, segment, 'unidentified')
    client = browser(app)
    url = f'/recordings/{recording}/{route}'
    html = page(case)
    assert html.count('>重新分析此录音</button>') == 1 and '<dialog id="reanalysis-dialog">' in html
    assert 'id="open-reanalysis"' in html and 'id="cancel-reanalysis"' in html
    assert 'onclick=' not in html
    assert '你手动调整、确认过的片段会尽量沿用；沿用不了的会标出来并提醒你。' in html
    assert client.post(url, data={'csrf': 'test-csrf'}).status_code == 422
    assert client.post(url, data={'csrf': 'test-csrf', 'confirmed': 'yes'}).status_code == 303
    assert client.post(url, data={'csrf': 'test-csrf', 'confirmed': 'yes'}).status_code == 409

    def fail(stage, original, work):
        stub(stage, original, work)
        if stage == 'asr':
            raise RuntimeError('synthetic private failure')

    with Worker(data, runner=fail) as worker:
        assert worker.process_next()
        html = page(case)
        assert '分析出错，可重新分析' in html and 'synthetic private failure' not in html
        assert html.count('>重新分析此录音</button>') == 1 and 'reanalysis-dialog' not in html
        assert client.post(url, data={'csrf': 'test-csrf'}).status_code == 303
        worker.runner = stub
        assert worker.process_next()
    assert rows(case)[0]['action'] == 'unidentified' and '已分析' in page(case)


@pytest.mark.parametrize('spans', [[(0, 12)], [(0, 2)]])
def test_legacy_samples_and_person_decisions_report_actual_effects(case, spans):
    _, data, recording, speaker, _, segment = case
    audio = data / 'voice-samples' / 'synthetic.wav'
    audio.parent.mkdir(exist_ok=True)
    audio.write_bytes(b'isolated sample canary')
    with connect(data) as db:
        person = db.execute("INSERT INTO persons(kind,display_name,created_by) VALUES ('Named','旧库人物','human')").lastrowid
        attribution = db.execute("INSERT INTO attributions(speaker_id,person_id,status,decider) VALUES (?,?,'confirmed','human')",
                                 (speaker, person)).lastrowid
        sample = db.execute('''INSERT INTO voice_samples(person_id,speaker_id,start,end,duration,audio_path,
            embedding,model_identity,provenance,quality_score,confirmation_id)
            VALUES (?,?,0,5,5,?,?,'synthetic','Human confirmation',.8,?)''',
                            (person, speaker, str(audio.relative_to(data)), b'vector', attribution)).lastrowid
        db.execute('''INSERT INTO segment_attributions(recording_id,segment_id,start,end,action,decider,
            legacy_person_id,legacy_person_name) VALUES (?,?,0,12,'select','human',?,'旧库人物')''',
                   (recording, segment, person))
        db.execute('INSERT INTO candidates(speaker_id,person_id,voice_score,library_version) VALUES (?,?,.9,0)',
                   (speaker, person))
        person_before = dict(db.execute('SELECT * FROM persons WHERE id=?', (person,)).fetchone())
        before = dict(db.execute('SELECT * FROM voice_samples WHERE id=?', (sample,)).fetchone())
        source = tuple(db.execute('SELECT * FROM sample_sources WHERE sample_id=?', (sample,)).fetchone())
    assert browser(case[0]).post(f'/recordings/{recording}/reanalyze',
        data={'csrf': 'test-csrf', 'confirmed': 'yes'}).status_code == 303
    save(case, spans)
    with connect(data) as db:
        after = dict(db.execute('SELECT * FROM voice_samples WHERE id=?', (sample,)).fetchone())
        assert after == before | {'speaker_id': None, 'confirmation_id': None}
        assert dict(db.execute('SELECT * FROM persons WHERE id=?', (person,)).fetchone()) == person_before
        assert db.execute('SELECT id FROM speakers WHERE id=?', (speaker,)).fetchone() is None
        assert db.execute('SELECT * FROM candidates WHERE speaker_id=?', (speaker,)).fetchone() is None
        assert tuple(db.execute('SELECT * FROM sample_sources WHERE sample_id=?', (sample,)).fetchone()) == source
        legacy = db.execute('SELECT * FROM segment_attributions WHERE legacy_person_id=?', (person,)).fetchone()
        assert legacy['segment_id'] is None and legacy['legacy_person_name'] == '旧库人物'
        assert db.execute('SELECT * FROM attributions WHERE id=?', (attribution,)).fetchone() is None
        assert not db.execute('PRAGMA foreign_key_check').fetchall()
    assert audio.read_bytes() == b'isolated sample canary'
    html = page(case)
    assert '旧库人物' not in html and '之前的手动调整无法沿用' in html and '需确认</span>' in html


def test_margin_and_confirmation_evidence_recomputed(case, tmp_path):
    import numpy as np
    from voiceprint.margin import MODEL_ID
    from voiceprint.confirmation_view import flagged_segments

    _, data, recording, _, _, _ = case
    work = tmp_path / 'evidence'
    work.mkdir()
    (work / 'speaker-embeddings.json').write_text(json.dumps({'speakers': {}}))
    spans = [dict(start=0, end=6, speaker=0, text='甲', overlap=False, quality_score=.8),
             dict(start=6, end=12, speaker=1, text='乙', overlap=False, quality_score=.8)]
    margins = []
    for vectors in (np.eye(2), np.array([[0., 1.], [1., 0.]])):
        np.savez_compressed(work / 'diarization-evidence.npz', model=MODEL_ID,
                            windows=np.array([[0., 6.], [6., 12.]]), vectors=vectors,
                            centers=np.eye(2), labels=np.array([0, 1]))
        with connect(data) as db:
            row = db.execute('SELECT * FROM recordings WHERE id=?', (recording,)).fetchone()
        Worker(data).save_transcript(row, spans, dict(quality_score=.8, speech_ratio=.8, noise_floor_dbfs=-40), work=work)
        with connect(data) as db:
            margins.append([row[0] for row in db.execute('SELECT margin FROM segment_margin ORDER BY segment_id')])
            flags = list(flagged_segments(db, .15, recording))  # Explicit test δ, never a default.
            assert len(flags) == (0 if vectors[0, 0] else 2)
            assert db.execute('SELECT COUNT(*) FROM diarization_centers').fetchone()[0] == 2
    assert margins == [[1., 1.], [-1., -1.]]


def test_uncarried_warning_survives_repeat_and_explicit_confirmation_clears_it(case):
    decision(case, case[5], 'select', case[4])
    save(case, [(0, 240)])
    save(case, [(0, 240)])
    row = rows(case)[0]
    assert row['action'] is None and row['carry_reason'] == '之前的手动调整无法沿用'
    assert '需确认</span>' in page(case)
    label_segment(case[1], row['id'], 'confirm')
    save(case, [(0, 240)])
    assert rows(case)[0]['action'] == 'confirm' and rows(case)[0]['carry_reason'] is None
    assert 'title="已确认"' in page(case) and '之前的手动调整无法沿用' not in page(case)


def test_nonoverlapping_decision_does_not_add_carry_warning(case):
    decision(case, case[5], 'select', case[4])
    save(case, [(20, 30)])
    assert rows(case)[0]['action'] is None and rows(case)[0]['carry_reason'] is None
    assert '之前的手动调整无法沿用' not in page(case)


@pytest.mark.parametrize('action', ['select', 'unidentified'])
@pytest.mark.parametrize('old_end,carried', [(12, True), (6, True), (1, False)])
def test_decision_after_turn_merge_preserves_half_threshold(case, action, old_end, carried):
    from voiceprint.pipeline import merge_turns
    from voiceprint.segment_labeling import rename_speaker
    _, data, recording, speaker, other, segment = case
    rename_speaker(data, recording, speaker, '轮次主讲')
    with connect(data) as db:
        db.execute('UPDATE segments SET end=? WHERE id=?', (old_end, segment))
        if old_end < 12:
            db.execute("INSERT INTO segments(recording_id,speaker_id,start,end,text,overlap) VALUES (?,?,?,12,'后段',0)", (recording,speaker,old_end))
        row = db.execute('SELECT * FROM recordings WHERE id=?', (recording,)).fetchone()
    decision(case, segment, action, other if action == 'select' else None)
    turns = merge_turns([dict(start=0,end=6,speaker=0,text='前'), dict(start=6,end=12,speaker=0,text='后')])
    for turn in turns:
        turn.update(overlap=False, quality_score=.8)
    Worker(data).save_transcript(row, turns, dict(quality_score=.8,speech_ratio=.8,noise_floor_dbfs=-40))
    result = rows(case)
    assert len(result) == 1 and result[0]['text'] == '前后'
    assert result[0]['action'] == (action if carried else None)
    assert result[0]['carry_reason'] == (None if carried else '之前的手动调整无法沿用')
    assert result[0]['target'] == (other if carried and action == 'select' else None)
    with connect(data) as db:
        assert db.execute('SELECT display_name FROM speakers WHERE id=?', (result[0]['speaker_id'],)).fetchone()[0] == '轮次主讲'


def test_conflicting_decisions_after_actual_turn_merge(case):
    from voiceprint.pipeline import merge_turns
    _, data, recording, speaker, other, segment = case
    with connect(data) as db:
        db.execute('UPDATE segments SET end=7 WHERE id=?', (segment,))
        second = db.execute("INSERT INTO segments(recording_id,speaker_id,start,end,text,overlap) VALUES (?,?,7,12,'后',0)", (recording,speaker)).lastrowid
        row = db.execute('SELECT * FROM recordings WHERE id=?', (recording,)).fetchone()
    decision(case, segment, 'select', other)
    decision(case, second, 'unidentified')
    turns = merge_turns([dict(start=0,end=7,speaker=0,text='前'),dict(start=7,end=12,speaker=0,text='后')])
    for turn in turns:
        turn.update(overlap=False,quality_score=.8)
    Worker(data).save_transcript(row, turns, dict(quality_score=.8))
    result = rows(case)
    assert len(result) == 1 and result[0]['action'] is None
    assert result[0]['carry_reason'] == '之前的手动调整无法沿用'
