import hashlib
import json
import wave

import numpy as np
import pytest

from test_upload import platform
from test_processing import browser
from voiceprint.identification import _admit_samples, _voiceprint, enroll_recording
from voiceprint.storage import connect


def speaker_fixture(data, duration=12, tier='Human review', decider='system'):
    path = data / 'originals' / f'test-{duration}.wav'
    with wave.open(str(path), 'wb') as audio:
        audio.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
        audio.writeframes(b'\0' * int(duration * 32000))
    with connect(data) as db:
        recording = db.execute('''INSERT INTO recordings(content_hash,filename,title,uploaded_at,duration,status,original_path)
            VALUES (?,?,?,'2026-12-19',?,'ready',?)''',
            (f'test-{duration}', 'test.wav', '隔离测试', duration, str(path.relative_to(data)))).lastrowid
        speaker = db.execute('''INSERT INTO speakers(recording_id,label,clean_speech_seconds,tier,embedding,
            attribution_status,attribution_decider) VALUES (?,0,?,?,?,'proposed',?)''',
            (recording, duration, tier, np.array([1, 0], dtype='<f4').tobytes(), decider)).lastrowid
        db.execute('''INSERT INTO segments(recording_id,speaker_id,start,end,text,overlap,quality_score)
            VALUES (?,?,0,?,'测试',0,.8)''', (recording, speaker, duration))
        db.execute("INSERT INTO attributions(speaker_id,status,decider) VALUES (?,'proposed',?)", (speaker, decider))
        db.execute("UPDATE library_state SET model_identity='test-cam++-v1'")
    return speaker, recording, path


def label(client, data, speaker, action, **fields):
    with connect(data) as db:
        latest = db.execute('SELECT MAX(id) FROM attributions WHERE speaker_id=?', (speaker,)).fetchone()[0] or 0
    return client.post(f'/speakers/{speaker}/label', data=dict(csrf='test-csrf', expected=latest, action=action, **fields))


@pytest.mark.parametrize('tier,decider', [('Human review', 'system'), ('Agent review', 'ReviewBot'), ('Auto', 'system')])
def test_human_can_confirm_every_tier_and_decider(platform, tier, decider):
    app, data = platform
    client = browser(app)
    speaker, recording, path = speaker_fixture(data, tier=tier, decider=decider)
    assert label(client, data, speaker, 'create', name='张三').status_code == 303
    with connect(data) as db:
        before = dict(db.execute('SELECT * FROM voice_samples').fetchone())
        version = db.execute('SELECT library_version FROM library_state').fetchone()[0]
        assert before['provenance'] == 'Human confirmation'
        assert db.execute('SELECT decider FROM attributions WHERE id=?', (before['confirmation_id'],)).fetchone()[0] == 'human'
        assert _voiceprint(db, before['person_id']).tolist() == [1, 0]
    assert label(client, data, speaker, 'confirm').status_code == 303
    with connect(data) as db:
        assert db.execute('SELECT COUNT(*) FROM voice_samples').fetchone()[0] == 1
        assert db.execute('SELECT library_version FROM library_state').fetchone()[0] == version
        assert db.execute('SELECT COUNT(*) FROM attributions').fetchone()[0] == 3
    page = client.get(f'/recordings/{recording}').text
    assert '归属历史' in page and '当前生效' in page and '人工' in page
    assert '人工确认' in client.get('/persons').text


def test_unknown_rename_keeps_identity_and_upgrades_seed(platform):
    app, data = platform
    client = browser(app)
    speaker, recording, path = speaker_fixture(data, duration=5)
    work = data / 'work'
    work.mkdir()
    (work / 'speaker-embeddings.json').write_text(json.dumps(dict(model='test-cam++-v1', speakers={'0': [1, 0]})))
    with connect(data) as db:
        db.execute('DELETE FROM attributions')
        enroll_recording(db, data, recording, work, path, path)
        before = dict(db.execute('SELECT * FROM voice_samples').fetchone())
        person = db.execute('SELECT id FROM persons').fetchone()[0]
        version = db.execute('SELECT library_version FROM library_state').fetchone()[0]
    digest = hashlib.sha256((data.parent / before['audio_path']).read_bytes()).hexdigest()
    assert label(client, data, speaker, 'rename', name='李四').status_code == 303
    with connect(data) as db:
        after = dict(db.execute('SELECT * FROM voice_samples').fetchone())
        assert db.execute('SELECT id,kind,display_name FROM persons').fetchone()[:] == (person, 'Named', '李四')
        assert db.execute('SELECT COUNT(*) FROM persons').fetchone()[0] == 1
        assert db.execute('SELECT library_version FROM library_state').fetchone()[0] == version + 1
        assert db.execute('SELECT changed_by FROM person_name_history').fetchone()[0] == 'human'
    assert after['id'] == before['id'] and after['person_id'] == before['person_id']
    assert after['embedding'] == before['embedding'] and after['duration'] == 5
    assert after['provenance'] == 'Human confirmation' and after['confirmation_id'] is not None
    assert hashlib.sha256((data.parent / after['audio_path']).read_bytes()).hexdigest() == digest
    assert '李四' in client.get('/persons').text


def test_duplicate_name_blocked_select_and_unidentified(platform):
    app, data = platform
    client = browser(app)
    speaker, recording, path = speaker_fixture(data)
    with connect(data) as db:
        unknown = db.execute("INSERT INTO persons(kind,display_name,unknown_number,created_by) VALUES ('Unknown','未知人物 1',1,'system')").lastrowid
        named = db.execute("INSERT INTO persons(kind,display_name,created_by) VALUES ('Named','王五','human')").lastrowid
        db.execute('UPDATE speakers SET attribution_person_id=?', (unknown,))
        db.execute('UPDATE attributions SET person_id=?', (unknown,))
    response = label(client, data, speaker, 'rename', name='王五')
    assert response.status_code == 422 and '已存在同名' in response.text
    with connect(data) as db:
        assert db.execute('SELECT COUNT(*) FROM attributions').fetchone()[0] == 1
        assert db.execute('SELECT kind FROM persons WHERE id=?', (unknown,)).fetchone()[0] == 'Unknown'
    assert label(client, data, speaker, 'select', person_id=named).status_code == 303
    with connect(data) as db:
        sample = db.execute('SELECT audio_path FROM voice_samples').fetchone()[0]
        assert db.execute('SELECT person_id FROM voice_samples').fetchone()[0] == named
    assert label(client, data, speaker, 'unidentified').status_code == 303
    with connect(data) as db:
        assert db.execute('SELECT attribution_person_id,attribution_status FROM speakers').fetchone()[:] == (None, 'confirmed')
        assert db.execute('SELECT COUNT(*) FROM voice_samples').fetchone()[0] == 0
        assert db.execute('SELECT COUNT(*) FROM attributions').fetchone()[0] == 3
    assert not (data.parent / sample).exists()


@pytest.mark.parametrize('duration,count,seconds', [(2.999, 0, 0), (3, 1, 3), (5, 1, 5), (10, 1, 10), (200, 5, 150)])
def test_human_length_rule_and_five_sample_cap(platform, duration, count, seconds):
    app, data = platform
    speaker, _, _ = speaker_fixture(data, duration=duration)
    assert label(browser(app), data, speaker, 'create', name='长度测试').status_code == 303
    with connect(data) as db:
        samples = db.execute('SELECT duration FROM voice_samples').fetchall()
        assert len(samples) == count
        assert sum(row[0] for row in samples) == pytest.approx(seconds, abs=1/16000)


def test_human_admits_only_high_quality_clean_subspans_preferring_longer(platform):
    app, data = platform
    speaker, _, _ = speaker_fixture(data, duration=200)
    with connect(data) as db:
        # Parent is Overlap. Independently scored clean subspans are authoritative.
        subspans = [dict(start=0, end=4, quality_score=.9), dict(start=10, end=190, quality_score=.8),
                    dict(start=195, end=200, quality_score=.1)]
        db.execute('UPDATE segments SET overlap=1,clean_subspans=?', (json.dumps(subspans),))
    assert label(browser(app), data, speaker, 'create', name='干净片段').status_code == 303
    with connect(data) as db:
        samples = db.execute('SELECT source_segments,duration FROM voice_samples ORDER BY id').fetchall()
        assert len(samples) == 5
        for row in samples:
            assert row['duration'] == 30
            assert all(10 <= part['start'] < part['end'] <= 190 for part in json.loads(row['source_segments']))


@pytest.mark.parametrize('score,tier', [(.8, 'Auto'), (.6, 'Agent review')])
def test_auto_and_agent_routing_never_adds_samples(platform, score, tier):
    app, data = platform
    client = browser(app)
    first, _, _ = speaker_fixture(data, duration=12)
    label(client, data, first, 'create', name='已注册人物')
    second, recording, original = speaker_fixture(data, duration=13)
    work = data / 'work'
    work.mkdir()
    (work / 'speaker-embeddings.json').write_text(json.dumps(dict(model='test-cam++-v1', speakers={'0': [1, 0]})))
    with connect(data) as db:
        samples = [tuple(row) for row in db.execute('SELECT * FROM voice_samples')]
        version = db.execute('SELECT library_version FROM library_state').fetchone()[0]
        enroll_recording(db, data, recording, work, original, original, scorer=lambda a, b: score)
        assert db.execute('SELECT tier FROM speakers WHERE id=?', (second,)).fetchone()[0] == tier
        assert [tuple(row) for row in db.execute('SELECT * FROM voice_samples')] == samples
        assert db.execute('SELECT library_version FROM library_state').fetchone()[0] == version
        with pytest.raises(ValueError, match='Only human'):
            _admit_samples(db, data, data, original, second, 1, [], None, '', 5, provenance='Agent attribution')


def test_csrf_stale_form_and_validation(platform):
    app, data = platform
    speaker, _, _ = speaker_fixture(data)
    url = f'/speakers/{speaker}/label'
    assert app.test_client().post(url).status_code == 400  # no CSRF token
    client = browser(app)
    assert client.post(url).status_code == 400
    assert label(client, data, speaker, 'select', person_id=9999).status_code == 422
    assert label(client, data, speaker, 'create', name='  ').status_code == 422
    assert label(client, data, speaker, 'agent').status_code == 422
    assert label(client, data, speaker, 'create', name='人名').status_code == 303
    response = client.post(url, data=dict(csrf='test-csrf', expected=1, action='unidentified'))
    assert response.status_code == 422 and '归属已更新' in response.text
    with connect(data) as db:
        assert db.execute('SELECT COUNT(*) FROM attributions').fetchone()[0] == 2


def test_failed_decode_rolls_back_name_attribution_and_samples(platform):
    app, data = platform
    speaker, _, path = speaker_fixture(data)
    path.write_bytes(b'broken')
    assert label(browser(app), data, speaker, 'create', name='失败测试').status_code == 422
    with connect(data) as db:
        assert db.execute('SELECT COUNT(*) FROM persons').fetchone()[0] == 0
        assert db.execute('SELECT COUNT(*) FROM attributions').fetchone()[0] == 1
        assert db.execute('SELECT library_version FROM library_state').fetchone()[0] == 0
    assert not list((data / 'voice-samples').glob('*.wav'))


def test_cards_are_ordered_by_review_tier_and_searchable(platform):
    app, data = platform
    speaker_fixture(data)
    with connect(data) as db:
        db.execute("UPDATE speakers SET label=2,tier='Auto'")
        db.execute("INSERT INTO speakers(recording_id,label,tier) VALUES (1,0,'Agent review')")
        db.execute("INSERT INTO speakers(recording_id,label,tier) VALUES (1,1,'Human review')")
    page = browser(app).get('/recordings/1').text
    assert page.index('<h3>说话人 2') < page.index('<h3>说话人 1') < page.index('<h3>说话人 3')
    assert 'class="person-search"' in page and '选择现有人物' in page


def test_failure_after_audio_write_rolls_back_and_preserves_previous_evidence(platform, monkeypatch):
    import voiceprint.labeling as labeling
    app, data = platform
    speaker, _, _ = speaker_fixture(data)
    client = browser(app)
    assert label(client, data, speaker, 'create', name='原人物').status_code == 303
    with connect(data) as db:
        previous = dict(db.execute('SELECT * FROM voice_samples').fetchone())
        version = db.execute('SELECT library_version FROM library_state').fetchone()[0]
    real_admit = labeling._admit_samples

    def fail_after_write(*args, **kwargs):
        real_admit(*args, **kwargs)
        raise ValueError('forced failure after audio write')

    monkeypatch.setattr(labeling, '_admit_samples', fail_after_write)
    assert label(client, data, speaker, 'create', name='失败目标').status_code == 422
    with connect(data) as db:
        assert dict(db.execute('SELECT * FROM voice_samples').fetchone()) == previous
        assert db.execute('SELECT library_version FROM library_state').fetchone()[0] == version
        assert db.execute('SELECT COUNT(*) FROM persons').fetchone()[0] == 1
        assert db.execute('SELECT COUNT(*) FROM attributions').fetchone()[0] == 2
    assert list((data / 'voice-samples').glob('*.wav')) == [data.parent / previous['audio_path']]


def test_agent_record_cannot_be_used_as_human_sample_provenance(platform):
    app, data = platform
    speaker, _, original = speaker_fixture(data)
    with connect(data) as db:
        person = db.execute("INSERT INTO persons(kind,display_name,created_by) VALUES ('Named','测试','human')").lastrowid
        agent = db.execute("INSERT INTO attributions(speaker_id,person_id,status,decider) VALUES (?,?,'confirmed','ReviewBot')",
                           (speaker, person)).lastrowid
        with pytest.raises(ValueError, match='human Confirmation'):
            _admit_samples(db, data, data, original, speaker, person, [], None, '', 5,
                           provenance='Human confirmation', confirmation_id=agent)
        assert db.execute('SELECT COUNT(*) FROM voice_samples').fetchone()[0] == 0
