"""Workspace entry points and title persistence, using isolated synthetic data."""
import pytest
from voiceprint.app import create_app
from voiceprint.storage import connect
from test_processing import browser


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setenv('VOICEPRINT_LIBRARY_FEATURES', '0')
    app = create_app(tmp_path)
    with connect(tmp_path) as db:
        db.execute("""INSERT INTO recordings
            (content_hash,filename,title,uploaded_at,recorded_at,duration,original_path)
            VALUES ('synthetic','会议.wav','会议','2026-01-01T00:00:00Z',
                    '2026-01-02T20:30:00Z',3735,'synthetic.wav')""")
    return browser(app), tmp_path


def test_workspace_summary_and_flag(workspace):
    client, _ = workspace
    for path in ('/', '/recordings/1'):
        page = client.get(path)
        assert page.status_code == 200
        for text in ('2026-01-03 04:30', '1:02:15', '0 位说话人', '0 小节', '排队中'):
            assert text in page.text
        for text in ('href="/persons', 'class="speaker-card', '<progress'):
            assert text not in page.text


def test_title_persistence_and_empty_refusal(workspace):
    client, data = workspace
    assert client.post('/recordings/1/rename', data={'csrf':'test-csrf','title':'  周会  '}).status_code == 303
    assert client.get('/recordings/1').text.count('周会') == 4
    assert client.post('/recordings/1/rename', data={'csrf':'test-csrf','title':'  '}).status_code == 422
    assert client.post('/recordings/1/rename', data={'title':'越权'}).status_code == 400
    assert '周会' in browser(create_app(data)).get('/').text


def test_empty_workspace(tmp_path, monkeypatch):
    monkeypatch.setenv('VOICEPRINT_LIBRARY_FEATURES', '0')
    html = browser(create_app(tmp_path)).get('/').text
    assert '还没有录音' in html and 'data-upload-picker' in html


def test_selection_and_quality(workspace):
    client, data = workspace
    with connect(data) as db:
        db.execute("""INSERT INTO recordings
            (content_hash,filename,title,uploaded_at,duration,original_path)
            VALUES ('second','访谈.wav','访谈','2026-01-01T00:00:00Z',20,'second.wav')""")
        db.execute("""UPDATE recordings SET noise_profile=
            '{"quality_score":0.1,"noise_floor_dbfs":-22}' WHERE id=1""")
    html = client.get('/recordings/1').text
    assert 'href="/recordings/2"' in html
    assert '底噪 -22 dB · 较差' in html
    assert '<h2>访谈</h2>' in client.get('/recordings/2').text


def test_search_titles_transcripts_and_escaping(workspace):
    client, data = workspace
    with connect(data) as db:
        db.execute("UPDATE recordings SET title='预算 Hello' WHERE id=1")
        db.execute("""INSERT INTO recordings
            (content_hash,filename,title,uploaded_at,duration,original_path,status)
            VALUES ('search','访谈.wav','访谈','2026-01-01T00:00:00Z',3600,'search.wav','ready')""")
        db.execute('INSERT INTO speakers(recording_id,label) VALUES (2,0)')
        db.execute("""INSERT INTO segments(recording_id,speaker_id,start,end,text,overlap)
            VALUES (2,1,60,65,'前文预算 hELLo <script>内容</script> 后文',0)""")
    for query in ('预算', 'hello'):
        html = client.get('/recordings/search', query_string={'q': query}).text
        assert html.count('class="recording-row"') == 2
        assert html.count('class="search-snippet"') == 1
        assert '&lt;script&gt;' in html and '<script>内容' not in html
        assert 'q=' in html
    html = client.get('/recordings/1?q=无命中').text
    assert '没有匹配的录音' in html
    assert 'recording-title' in html
    assert '没有匹配的录音' in client.get('/?q=无命中').text
    assert client.get('/recordings/2?q=hello').status_code == 200
    assert client.get('/recordings/search?q=%25').text.count('class="recording-row"') == 0
    assert client.get('/recordings/search').text.count('class="recording-row"') == 2
