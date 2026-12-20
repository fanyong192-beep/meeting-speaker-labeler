import io
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
from concurrent.futures import ThreadPoolExecutor

import pytest

from voiceprint.app import create_app


@pytest.fixture
def platform(tmp_path, monkeypatch, request):
    if request.module.__name__ == __name__:
        monkeypatch.setenv("VOICEPRINT_LIBRARY_FEATURES", "0")
    app = create_app(tmp_path / "platform")
    app.config["TESTING"] = True
    return app, tmp_path / "platform"


def csrf(client, data=None):
    client.application.config["CSRF_TOKEN"] = "test-csrf"
    return "test-csrf"


def upload(client, token, content, filename="sample.wav", title="测试录音"):
    return client.post("/upload", data={"csrf": token, "audio": (io.BytesIO(content), filename), "title": title})


@pytest.fixture(scope="session")
def audio_files(tmp_path_factory):
    folder = tmp_path_factory.mktemp("formats")
    result = {}
    for extension in ("wav", "mp3", "m4a", "aac", "flac", "ogg", "opus"):
        target = folder / f"sample.{extension}"
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
                        "sine=frequency=440:duration=1", str(target)], check=True)
        result[extension] = target.read_bytes()
    return result


def test_there_are_no_accounts_and_no_cookies(platform):
    app, data = platform
    client = app.test_client()
    response = client.get("/")
    assert response.status_code == 200 and "录音列表" in response.text
    assert "Set-Cookie" not in response.headers
    assert client.get("/no-such-page").status_code == 404
    assert client.post("/no-such-page").status_code == 404
    assert sorted(p.name for p in data.iterdir() if p.is_file()) == ["recordings.sqlite3"]


@pytest.mark.parametrize("extension", ["wav", "mp3", "m4a", "aac", "flac", "ogg", "opus"])
def test_formats_duration_and_original_retention(platform, audio_files, extension):
    app, data = platform
    client = app.test_client()
    token = csrf(client, data)
    response = upload(client, token, audio_files[extension], f"声音.{extension}")
    assert response.status_code == 303
    page = client.get("/").text
    assert "声音" in page and 'class="recording-row"' in page
    assert "排队中" in page and "北京时间" in page and "UTC" not in page
    with sqlite3.connect(data / "recordings.sqlite3") as db:
        duration, = db.execute("SELECT duration FROM recordings").fetchone()
    assert 0.9 <= duration <= 1.2
    assert f"0:00:{int(duration):02d}" in page
    originals = list((data / "originals").iterdir())
    assert len(originals) == 1
    assert originals[0].read_bytes() == audio_files[extension]
    assert list((data / "tmp").iterdir()) == []
    # A fresh app retains the same recording.
    restarted = create_app(data).test_client()
    csrf(restarted, data)
    assert "声音" in restarted.get("/").text


def test_duplicate_returns_existing_recording(platform, audio_files):
    app, data = platform
    client = app.test_client()
    token = csrf(client, data)
    first = upload(client, token, audio_files["wav"])
    second = upload(client, token, audio_files["wav"], "renamed.wav", "另一个标题")
    assert first.location.split("?")[0] == second.location.split("?")[0]
    page = client.get(second.location).text
    assert "这段录音已上传过（sample，" in page
    assert client.get('/').text.count('class="recording-row"') == 1
    assert "另一个标题" not in page
    assert len(list((data / "originals").iterdir())) == 1


def test_concurrent_duplicates(platform, audio_files):
    app, data = platform
    clients = [app.test_client(), app.test_client()]
    tokens = [csrf(client, data) for client in clients]
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(upload, client, token, audio_files["wav"]) for client, token in zip(clients, tokens)]
        responses = [future.result() for future in futures]
    assert all(response.status_code == 303 for response in responses)
    assert responses[0].location.split("?")[0] == responses[1].location.split("?")[0]
    assert clients[0].get("/").text.count('class="recording-row"') == 1


@pytest.mark.parametrize("filename,content,status", [
    ("text.wav", b"not audio", 422), ("text.txt", b"not audio", 415),
    ("empty.mp3", b"", 422), ("playlist.m4a", b"#EXTM3U\n/etc/passwd\n", 422),
])
def test_rejects_non_audio(platform, filename, content, status):
    app, data = platform
    client = app.test_client()
    token = csrf(client, data)
    response = upload(client, token, content, filename)
    assert response.status_code == status
    assert "音频" in response.text
    assert list((data / "originals").iterdir()) == []
    assert list((data / "tmp").iterdir()) == []


def test_upload_size_limit_and_exact_boundary(platform, audio_files):
    app, data = platform
    client = app.test_client()
    token = csrf(client, data)
    content = audio_files["wav"]
    (data / "settings.json").write_text(json.dumps({"max_upload_bytes": len(content) - 1}))
    response = upload(client, token, content)
    assert response.status_code == 413
    assert "大小限制" in response.text
    assert list((data / "tmp").iterdir()) == []
    (data / "settings.json").write_text(json.dumps({"max_upload_bytes": len(content)}))
    assert upload(client, token, content).status_code == 303


@pytest.mark.parametrize("percent,warns,refuses", [(80, False, False), (81, True, False),
                                                     (95, True, False), (96, True, True)])
def test_disk_thresholds(platform, audio_files, monkeypatch, percent, warns, refuses):
    app, data = platform
    client = app.test_client()
    token = csrf(client, data)
    usage = shutil.disk_usage(data)
    monkeypatch.setattr(shutil, "disk_usage", lambda _: type(usage)(100, percent, 100 - percent))
    page = client.get("/").text
    assert ("磁盘空间不足" in page) == warns
    response = upload(client, token, audio_files["wav"])
    assert response.status_code == (507 if refuses else 303)
    if refuses:
        assert "磁盘使用率" in response.text
        assert list((data / "originals").iterdir()) == []


def test_disk_settings_are_reloaded(platform, audio_files, monkeypatch):
    app, data = platform
    client = app.test_client()
    token = csrf(client, data)
    usage = shutil.disk_usage(data)
    monkeypatch.setattr(shutil, "disk_usage", lambda _: type(usage)(100, 71, 29))
    (data / "settings.json").write_text(json.dumps({"disk_warn_percent": 60, "disk_refuse_percent": 70}))
    assert "磁盘空间不足" in client.get("/").text
    assert upload(client, token, audio_files["wav"]).status_code == 507


def test_csrf_public_peer_and_host_rejected(platform, audio_files):
    app, data = platform
    client = app.test_client()
    csrf(client, data)
    assert upload(client, "wrong", audio_files["wav"]).status_code == 400
    assert client.get("/", environ_overrides={"REMOTE_ADDR": "8.8.8.8"}).status_code == 403
    assert client.get("/", headers={"Host": "8.8.8.8:8653"}).status_code == 400
    assert list((data / "originals").iterdir()) == []



def test_disk_fills_during_upload(platform, audio_files, monkeypatch):
    app, data = platform
    client = app.test_client()
    token = csrf(client, data)
    usage = shutil.disk_usage(data)
    readings = iter([50, 96])
    monkeypatch.setattr(shutil, "disk_usage", lambda _: type(usage)(100, next(readings, 96), 4))
    assert upload(client, token, audio_files["wav"]).status_code == 507
    assert list((data / "originals").iterdir()) == []
    assert list((data / "tmp").iterdir()) == []


@pytest.mark.parametrize('filename', ['会议.第一版.最终.wav', 'many.parts.name.wav'])
def test_filename_title_and_fallback_time(platform, audio_files, filename):
    app, data = platform
    client = app.test_client()
    token = csrf(client, data)
    page = client.get('/').text
    assert 'name="title"' not in page and 'action="/upload"' not in page
    assert upload(client, token, audio_files['wav'], filename).status_code == 303
    with sqlite3.connect(data / 'recordings.sqlite3') as db:
        title, recorded, uploaded = db.execute('SELECT title,recorded_at,uploaded_at FROM recordings').fetchone()
    assert title == Path(filename).stem
    assert recorded == uploaded


@pytest.mark.parametrize('seconds,status', [(10800, 303), (10800.001, 422)])
def test_duration_boundary(platform, audio_files, monkeypatch, seconds, status):
    app, data = platform
    client = app.test_client()
    token = csrf(client, data)
    monkeypatch.setattr(subprocess, 'run', lambda *a, **k: subprocess.CompletedProcess(a, 0,
        json.dumps({'streams': [{'codec_type': 'audio'}], 'format': {'duration': str(seconds)}}).encode()))
    response = upload(client, token, audio_files['wav'])
    assert response.status_code == status
    if status == 422:
        assert '录音超过 3 小时，请缩短后再上传。' in response.text
        with sqlite3.connect(data / 'recordings.sqlite3') as db:
            assert db.execute('SELECT COUNT(*) FROM recordings').fetchone()[0] == 0
        assert not list((data / 'originals').iterdir())
    assert not list((data / 'tmp').iterdir())


def test_creation_time_duplicate_and_reupload_after_delete(platform, audio_files):
    from voiceprint.library import delete_recording
    app, data = platform
    target = data / 'metadata.m4a'
    subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'sine=duration=0.2',
                    '-metadata', 'creation_time=2024-01-02T20:30:00Z', str(target)], check=True)
    client = app.test_client()
    token = csrf(client, data)
    content = target.read_bytes()
    response = upload(client, token, content, '会议.最终.m4a')
    assert response.status_code == 303
    with sqlite3.connect(data / 'recordings.sqlite3') as db:
        row = db.execute('SELECT id,title,recorded_at FROM recordings').fetchone()
    assert row[1:] == ('会议.最终', '2024-01-02T20:30:00+00:00')
    client.get(response.location)
    duplicate = upload(client, token, content, 'other.m4a')
    assert duplicate.location.split("?")[0] == response.location.split("?")[0]
    assert '这段录音已上传过（会议.最终，2024-01-03 04:30:00），已为你打开' in client.get(duplicate.location).text
    delete_recording(data, row[0], confirmed=True)
    assert upload(client, token, content, '新录音.m4a').status_code == 303
    with sqlite3.connect(data / 'recordings.sqlite3') as db:
        assert db.execute('SELECT title FROM recordings').fetchall() == [('新录音',)]


def test_declared_over_one_gb(platform):
    app, data = platform
    client = app.test_client()
    csrf(client, data)
    response = client.open('/upload', method='POST', environ_overrides={'CONTENT_LENGTH': '1000065537'},
                           headers={'X-CSRF-Token': 'test-csrf'})
    assert response.status_code == 413
    assert not list((data / 'originals').iterdir())
    assert not list((data / 'tmp').iterdir())
