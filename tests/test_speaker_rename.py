from test_upload import platform
from test_segment_labeling import scenario, decide
from test_processing import browser
from test_library_features import library_dump
from voiceprint.app import create_app
from voiceprint.storage import connect, migrate


def test_rename_merge_restore(scenario, monkeypatch):
    _, data, speaker, recording, segment, _, local, other = scenario
    monkeypatch.delenv('VOICEPRINT_LIBRARY_FEATURES')
    client = browser(create_app(data))
    path = f'/recordings/{recording}/local-speakers/{speaker}/rename'
    before = library_dump(data)
    with connect(data) as db:
        second = db.execute("INSERT INTO segments(recording_id,speaker_id,start,end,text,overlap) VALUES (?,?,12,15,'补充发言',0)", (recording, speaker)).lastrowid
    for name in ['嘉宾', '别的录音', '主讲人']:
        assert client.post(path, data=dict(csrf='test-csrf', name=name)).status_code == 303
    with connect(data) as db:
        assert [r['new_name'] for r in db.execute('SELECT * FROM speaker_rename_history ORDER BY id')] == ['嘉宾', '别的录音', '主讲人']
        assert db.execute('SELECT display_name FROM speakers WHERE id=?', (other,)).fetchone()[0] == '别的录音'
    response = client.post(path, data=dict(csrf='test-csrf', name='说话人 2'))
    assert response.status_code == 200 and '合并为同一人？' in response.text
    with connect(data) as db:
        assert db.execute('SELECT display_name FROM speakers WHERE id=?', (speaker,)).fetchone()[0] == '主讲人'
        assert db.execute('SELECT COUNT(*) FROM segment_attributions').fetchone()[0] == 0
    assert client.post(path, data=dict(csrf='test-csrf', name='说话人 2', merge_target=local)).status_code == 303
    page = client.get(f'/recordings/{recording}').text
    table = page.split('aria-label="本段人员"')[1].split('</section>')[0]
    assert '主讲人' not in table and page.count('已手动调整') == 2
    with connect(data) as db:
        assert [tuple(r) for r in db.execute('SELECT segment_id,speaker_id,action FROM segment_attributions ORDER BY id')] == [(segment, local, 'select'), (second, local, 'select')]
    assert decide(client, segment, 'restore').status_code == 303
    page = client.get(f'/recordings/{recording}').text
    assert '主讲人' in page.split('aria-label="本段人员"')[1].split('</section>')[0]
    assert page.count('已手动调整') == 1
    assert decide(client, segment, 'unidentified').status_code == 303
    page = client.get(f'/recordings/{recording}').text
    assert 'unidentified-person' in page and 'class="filter-person" data-person="unidentified"' in page
    assert library_dump(data) == before
    migrate(data)
    migrate(data)
    assert library_dump(data) == before


def test_rename_validation_and_protection(scenario, monkeypatch):
    _, data, speaker, recording, _, _, _, other = scenario
    monkeypatch.delenv('VOICEPRINT_LIBRARY_FEATURES')
    app = create_app(data)
    client = browser(app)
    path = f'/recordings/{recording}/local-speakers/{speaker}/rename'
    assert app.test_client().post(path).status_code == 400  # no CSRF token
    assert client.post(path, data={'name': '姓名'}).status_code == 400
    for name in ['', ' ' , '字' * 101]:
        assert client.post(path, data=dict(csrf='test-csrf', name=name)).status_code == 422
    assert client.post(f'/recordings/{recording}/local-speakers/{other}/rename', data=dict(csrf='test-csrf', name='姓名')).status_code == 422


def test_merge_uses_effective_assignments_and_retries(scenario, monkeypatch):
    _, data, speaker, recording, segment, _, local, _ = scenario
    monkeypatch.delenv('VOICEPRINT_LIBRARY_FEATURES')
    client = browser(create_app(data))
    with connect(data) as db:
        reassigned = db.execute("INSERT INTO segments(recording_id,speaker_id,start,end,text,overlap) VALUES (?,?,15,18,'已调整',0)", (recording, local)).lastrowid
    assert decide(client, segment, 'unidentified').status_code == 303
    assert decide(client, reassigned, 'select', speaker_id=speaker).status_code == 303
    path = f'/recordings/{recording}/local-speakers/{speaker}/rename'
    fields = dict(csrf='test-csrf', name='说话人 2', merge_target=local)
    assert client.post(path, data=fields).status_code == 303
    assert client.post(path, data=fields).status_code == 303
    with connect(data) as db:
        assert [tuple(row) for row in db.execute('SELECT segment_id,speaker_id,action FROM segment_attributions ORDER BY id')] == [(segment, None, 'unidentified'), (reassigned, speaker, 'select'), (reassigned, local, 'select')]
        assert db.execute('SELECT COUNT(*) FROM speaker_rename_history').fetchone()[0] == 0
        db.execute("UPDATE speakers SET display_name='新姓名' WHERE id=?", (local,))
    assert client.post(path, data=fields).status_code == 422
