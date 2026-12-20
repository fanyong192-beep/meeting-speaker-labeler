from voiceprint.i18n import t, language, display_timezone, MESSAGES, LANGUAGE_COOKIE, LANGUAGES, time_format
import hashlib
import ipaddress
import json
import math
import os
import re
from pathlib import Path
import secrets
import shutil
import sqlite3
import subprocess
import tempfile
from datetime import datetime, timedelta, timezone
from urllib.parse import quote

from flask import g, Flask, Request, abort, redirect, render_template, request, url_for, send_file
from werkzeug.exceptions import HTTPException

from voiceprint.storage import configured_delta, migrate, connect as storage_connect
from voiceprint.config import library_features_enabled
from voiceprint.confirmation_view import confirmation_counts, confirmation_view, stability_tier
from voiceprint.status import recording_status
from voiceprint.labeling import label_speaker, LabelingError, MergeRequired
from voiceprint.quality import threshold, clean_spans, clean_seconds
from voiceprint.library import mutate_person, mutate_sample, delete_recording
from voiceprint.identification import _voiceprint, score_cosine
from voiceprint.transcript_export import format_export
from voiceprint.speaker_names import person_name, speaker_name

ROOT = Path(__file__).resolve().parents[1]
DEFAULTS = {"max_upload_bytes": 1_000_000_000, "disk_warn_percent": 80, "disk_refuse_percent": 95}
EXTENSIONS = {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".opus"}


class InsufficientStorage(HTTPException):
    code = 507
    description = t('磁盘使用率超过拒绝阈值，请释放空间后重试。')


def initialize(data):
    data.mkdir(mode=0o700, parents=True, exist_ok=True)
    data.chmod(0o700)
    for name in ("originals", "tmp"):
        (data / name).mkdir(mode=0o700, exist_ok=True)
    with storage_connect(data) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS recordings (
            id INTEGER PRIMARY KEY, content_hash TEXT NOT NULL UNIQUE,
            filename TEXT NOT NULL, title TEXT NOT NULL, source TEXT NOT NULL DEFAULT 'manual upload',
            uploaded_at TEXT NOT NULL, duration REAL NOT NULL,
            status TEXT NOT NULL DEFAULT 'queued', created_by TEXT NOT NULL DEFAULT 'human',
            original_path TEXT NOT NULL)""")
    migrate(data)

def audit(db, caller, operation, target):
    db.execute('INSERT INTO write_audit(caller,operation,target) VALUES (?,?,?)',
               (caller, operation, str(target)))


def create_app(data_dir=None):
    data = Path(data_dir or ROOT / ".runtime")
    initialize(data)
    library_features = library_features_enabled()
    delta = configured_delta(data)

    class GuardedUpload(tempfile.SpooledTemporaryFile):
        def __init__(self):
            super().__init__(max_size=512 * 1024, mode="w+b", dir=data / "tmp")
            self.uploaded_bytes = 0

        def write(self, chunk):
            self.uploaded_bytes += len(chunk)
            if self.uploaded_bytes > settings()["max_upload_bytes"]:
                abort(413)
            disk_guard()
            return super().write(chunk)

    class UploadRequest(Request):
        def _get_file_stream(self, total_content_length, content_type, filename=None, content_length=None):
            return GuardedUpload()

    app = Flask(__name__)
    app.request_class = UploadRequest
    # The language cookie stores only a UI preference. The CSRF token is random per process
    # and only ever appears in pages this app serves, which is what
    # stops another site from posting forms through a visitor's
    # browser. One-time notices ride the redirect URL instead of a
    # cookie (see flash() below).
    app.config.update(CSRF_TOKEN=secrets.token_urlsafe(32),
                      TRUSTED_HOSTS=["127.0.0.1", "localhost", os.environ.get("VOICEPRINT_BIND_HOST", "127.0.0.1")])
    notices = {}

    def flash(message):
        now = datetime.now(timezone.utc).timestamp()
        for key in [k for k, (_, at) in notices.items() if now - at > 600]:
            notices.pop(key, None)
        token = secrets.token_urlsafe(16)
        notices[token] = (message, now)
        g.notice = token

    app.add_template_filter(recording_status, "recording_status")
    app.add_template_filter(person_name, "person_name")

    @app.context_processor
    def template_context():
        item = notices.pop(request.args.get("notice", ""), None)
        fresh = item and datetime.now(timezone.utc).timestamp() - item[1] <= 600
        return dict(t=t, language=language(),
                    timezone_label=t('北京时间') if str(display_timezone()) == 'Asia/Shanghai' else str(display_timezone()),
                    ui_messages=MESSAGES if language() == 'en' else {key: key for key in MESSAGES},
                    library_features=library_features,
                    csrf_token=app.config["CSRF_TOKEN"],
                    notices=[t(item[0])] if fresh else [])

    @app.post('/language')
    def set_language():
        selected = request.form.get('language')
        if selected not in LANGUAGES:
            abort(400)
        destination = request.form.get('next', '/')
        if not destination.startswith('/') or destination.startswith('//') or '\\' in destination or any(ord(char) < 32 for char in destination):
            destination = '/'
        response = redirect(destination, code=303)
        response.set_cookie(LANGUAGE_COOKIE, selected, max_age=365 * 24 * 3600,
                            httponly=True, secure=request.is_secure, samesite='Lax')
        return response

    def settings():
        path = data / "settings.json"
        values = DEFAULTS | (json.loads(path.read_text()) if path.exists() else {})
        if not (0 <= values["disk_warn_percent"] < values["disk_refuse_percent"] <= 100):
            raise ValueError("Invalid disk thresholds")
        if not isinstance(values["max_upload_bytes"], int) or values["max_upload_bytes"] <= 0:
            raise ValueError("Invalid upload limit")
        return values

    def disk_percent():
        usage = shutil.disk_usage(data)
        return usage.used / usage.total * 100

    def disk_guard():
        if disk_percent() > settings()["disk_refuse_percent"]:
            raise InsufficientStorage()

    def connect():
        return storage_connect(data)

    @app.before_request
    def protect():
        # Validate Host before anything builds URLs from it.
        try:
            request.host
        except HTTPException:
            return app.response_class(t('请求无效，请检查文件或刷新页面。'), status=400, mimetype='text/plain; charset=utf-8')
        # Also reject public peers if an upstream router forwards the LAN port.
        peer = ipaddress.ip_address(request.remote_addr or "127.0.0.1")
        allowed = (ipaddress.ip_network("127.0.0.0/8"), ipaddress.ip_network("192.168.0.0/16"),
                   ipaddress.ip_network("10.0.0.0/8"), ipaddress.ip_network("172.16.0.0/12"))
        if not any(peer in network for network in allowed):
            abort(403, t('仅限内网或 VPN 访问。'))
        if not library_features and (
            request.path.startswith(('/persons', '/samples', '/speakers/'))
            or request.path == '/speakers'
            or (request.path.startswith('/recordings/') and '/persons/' in request.path)
        ):
            abort(404)
        limits = settings()
        request.max_content_length = limits["max_upload_bytes"] + 64 * 1024
        if request.endpoint == "upload":
            disk_guard()
        if request.method == "POST" and request.endpoint:
            token = request.headers.get("X-CSRF-Token") or request.form.get("csrf", "")
            if not secrets.compare_digest(token, app.config["CSRF_TOKEN"]):
                abort(400, t('页面已过期，请刷新后重试。'))

    @app.after_request
    def headers(response):
        notice = getattr(g, "notice", None)
        if notice and response.status_code in (301, 302, 303, 307, 308) and response.location:
            base, _, fragment = response.location.partition("#")
            joiner = "&" if "?" in base else "?"
            response.location = f"{base}{joiner}notice={notice}" + (f"#{fragment}" if fragment else "")
        response.headers["Content-Language"] = language()
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Content-Security-Policy"] = "default-src 'self'; style-src 'self' 'unsafe-inline'; form-action 'self'; frame-ancestors 'none'"
        return response

    @app.errorhandler(HTTPException)
    def error(exc):
        messages = {413: t('文件超过上传大小限制。'), 400: t('请求无效，请检查文件或刷新页面。'),
                    404: t('页面不存在。'), 405: t('不支持此操作。')}
        message = t(exc.description) if exc.code in (415, 422, 507, 403) else messages.get(exc.code, t('请求失败，请重试。'))
        return render_template("error.html", message=message), exc.code

    @app.errorhandler(OSError)
    def storage_error(exc):
        app.logger.error("Storage operation failed (errno=%s)", exc.errno)
        message = t('存储暂时不可用，请检查磁盘空间后重试。')
        return render_template("error.html", message=message), 503

    @app.template_filter('beijing_time')
    def beijing_time(value):
        if not value:
            return t('录制时间未知')
        moment = datetime.fromisoformat(value.replace('Z', '+00:00'))
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)
        return moment.astimezone(display_timezone()).strftime(time_format())

    @app.template_filter('recording_duration')
    def recording_duration(value):
        seconds = int(value or 0)
        return f'{seconds // 3600}:{seconds // 60 % 60:02d}:{seconds % 60:02d}'

    def workspace_data():
        query = request.args.get("q", "").strip()
        pattern = re.compile(re.escape(query), re.IGNORECASE) if query else None
        with connect() as db:
            db.execute('BEGIN')
            rows = [dict(row) for row in db.execute("""SELECT recordings.*, EXISTS(
                SELECT 1 FROM segments WHERE recording_id=recordings.id) AS has_speech,
                (SELECT count(*) FROM speakers WHERE recording_id=recordings.id) AS speaker_count,
                (SELECT count(*) FROM segments WHERE recording_id=recordings.id) AS segment_count
                FROM recordings ORDER BY id DESC""")]
            minimum = threshold(db)
            counts = confirmation_counts(db, delta)
            snippets = {}
            if pattern:
                for segment in db.execute('SELECT recording_id,text FROM segments ORDER BY recording_id,start,id'):
                    recording_id = segment['recording_id']
                    if recording_id in snippets:
                        continue
                    text = segment['text'] or ''
                    match = pattern.search(text)
                    if match:
                        start, end = max(0, match.start() - 28), min(len(text), match.end() + 45)
                        snippets[recording_id] = ('…' if start else '') + text[start:end] + ('…' if end < len(text) else '')
        for row in rows:
            row['confirmation_count'] = counts[row['id']]
        visible = []
        for row in rows:
            row['search_snippet'] = snippets.get(row['id']) if pattern else None
            if not pattern or row['search_snippet'] or pattern.search(row['title'] or row['filename']):
                visible.append(row)
        return dict(recordings=visible, all_recordings=rows, search_query=query,
                    disk=disk_percent(), settings=settings(), quality_threshold=minimum)

    @app.get('/recordings/search')
    def recording_search():
        return render_template('recordings.html', **workspace_data())

    @app.get("/")
    def recordings():
        workspace = workspace_data()
        if workspace['recordings']:
            return labeling(workspace['recordings'][0]['id'])
        return render_template('workspace.html', **workspace)

    @app.post('/recordings/<int:recording_id>/rename')
    def recording_rename(recording_id):
        get_recording(recording_id)
        title = request.form.get('title', '').strip()
        if not title:
            abort(422, description=t('标题不能为空。'))
        with connect() as db:
            db.execute('UPDATE recordings SET title=? WHERE id=?', (title, recording_id))
        return redirect(url_for('labeling', recording_id=recording_id), code=303)

    def get_recording(recording_id):
        with connect() as db:
            row = db.execute("""SELECT recordings.*, EXISTS(
                SELECT 1 FROM segments WHERE recording_id=recordings.id) AS has_speech
                FROM recordings WHERE id=?""", (recording_id,)).fetchone()
        if row is None:
            abort(404)
        return row

    def recording_header_data(row):
        return dict(recording=row, profile=json.loads(row['noise_profile']) if row['noise_profile'] else None)

    def segment_list_data(db, recording_id):
        segments = [dict(row) for row in db.execute("""SELECT g.*, m.margin, m.candidates AS candidate_evidence
            FROM segments g LEFT JOIN segment_margin m ON m.segment_id=g.id
            WHERE g.recording_id=? ORDER BY g.start,g.id""", (recording_id,))]
        by_id = {segment['id']: segment for segment in segments}
        for segment in segments:
            segment['decisions'] = []
        for item in db.execute("""SELECT a.*,
            ui_speaker_name(s.display_name,s.default_number,s.label) AS display_name,
            s.display_name AS explicit_name,s.default_number AS speaker_default_number,
            s.label AS speaker_label FROM segment_attributions a LEFT JOIN speakers s ON s.id=a.speaker_id
            WHERE a.recording_id=? AND a.segment_id IS NOT NULL ORDER BY a.id DESC""", (recording_id,)):
            by_id[item['segment_id']]['decisions'].append(item)
        for segment in segments:
            latest = segment['decisions'][0] if segment['decisions'] else None
            # A historical Person selection cannot be applied as a local Speaker.
            if latest and latest['action'] in ('select', 'create') and latest['speaker_id'] is None:
                latest = None
            action = latest['action'] if latest else None
            segment['effective_decision'] = latest
            segment['adjusted'] = action in ('select', 'create', 'unidentified')
            segment['confirmed'] = action == 'confirm'
        return segments

    def speaker_evidence_data(db, recording_id, segments, minimum):
        speakers = [dict(speaker) for speaker in db.execute(
            '''SELECT *,ui_speaker_name(display_name,default_number,label) AS localized_name
                FROM speakers WHERE recording_id=? AND origin='system' AND label>=0 ORDER BY
                CASE tier WHEN 'Human review' THEN 0 WHEN 'Agent review' THEN 1 ELSE 2 END,label''', (recording_id,))]
        for speaker in speakers:
            speaker['candidates'] = [dict(candidate) for candidate in db.execute(
                '''SELECT persons.id person_id,persons.display_name,persons.kind,persons.unknown_number,candidates.voice_score FROM candidates
                   JOIN persons ON persons.id=candidates.person_id
                   WHERE candidates.speaker_id=? AND persons.retired_at IS NULL ORDER BY candidates.voice_score DESC LIMIT 3''',
                (speaker['id'],))]
            speaker['history'] = [dict(item) for item in db.execute('''SELECT a.*,p.display_name,p.kind,p.unknown_number
                FROM attributions a LEFT JOIN persons p ON p.id=a.person_id
                WHERE a.speaker_id=? ORDER BY a.id DESC''', (speaker['id'],))]
            for item in speaker['history']:
                weights = json.loads(item['weights']) if item['weights'] else {}
                item['weight_labels'] = []
                for person_id, value in weights.items():
                    person = db.execute('SELECT display_name,kind,unknown_number FROM persons WHERE id=?', (person_id,)).fetchone()
                    item['weight_labels'].append(dict(name=person_name(person) if person else t('人物 {value0}', value0=person_id), value=value))
            speaker['latest_id'] = speaker['history'][0]['id'] if speaker['history'] else 0
            if speaker['attribution_person_id']:
                person = db.execute('SELECT display_name,kind,unknown_number FROM persons WHERE id=?',
                                    (speaker['attribution_person_id'],)).fetchone()
                speaker['attribution_name'] = person_name(person) if person else None
                speaker['attribution_kind'] = person['kind'] if person else None
        people = [dict(item) for item in db.execute('SELECT id,display_name,kind,unknown_number FROM persons WHERE retired_at IS NULL ORDER BY display_name,id')]
        for speaker in speakers:
            spans = [span for span in segments if span['speaker_id'] == speaker['id']]
            speaker['excerpts'] = clean_spans(spans, minimum)[:3]
            spans = clean_spans(spans, 0)
            total = sum(span['end'] - span['start'] for span in spans)
            speaker['quality_score'] = sum(span['quality_score'] * (span['end'] - span['start']) for span in spans if span['quality_score'] is not None) / total if total else 0
        return dict(speakers=speakers, people=people)

    def people_table_data(segments, speakers, people, local_speakers, minimum):
        evidence_speakers = {speaker['id']: speaker for speaker in speakers}
        overview = {}
        by_speaker = {speaker['id']: speaker for speaker in speakers}
        by_person = {person['id']: person for person in people}
        local_by_id = {speaker['id']: speaker for speaker in local_speakers}
        reassigned_speakers = set()
        total_seconds = sum(segment['end'] - segment['start'] for segment in segments)
        for segment in segments:
            system_id = segment['speaker_id']
            decision = segment['effective_decision']
            target = decision['speaker_id'] if decision else system_id
            if target != system_id:
                reassigned_speakers.update((system_id, target))
            speaker = by_speaker.get(system_id)
            person_id = speaker['attribution_person_id'] if speaker and decision is None else None
            person = by_person.get(person_id)
            unidentified = target is None or (
                speaker and decision is None and
                speaker['attribution_status'] == 'confirmed' and speaker['attribution_decider'] == 'human'
                and not person)
            key = f'p{person_id}' if person else ('unidentified' if unidentified else f's{target}')
            name = person_name(person) if person else (t('无法识别') if unidentified else local_by_id[target]['display_name'])
            segment.update(person_key=key, person_name=name, color=(person_id if person else (target or system_id)) % 8)
            entry = overview.setdefault(key, dict(key=key, name=name, person_id=person_id if person else None,
                speaker_id=None if unidentified or person else target, unidentified=unidentified,
                unknown=bool(person and person['kind'] == 'Unknown'), color=segment['color'], seconds=0, count=0, speakers=[], spans=[], flagged_seconds=0))
            entry['seconds'] += segment['end'] - segment['start']
            entry['count'] += 1
            entry['spans'].append(segment)
            if segment['needs_confirmation']:
                entry['flagged_seconds'] += segment['end'] - segment['start']
            if speaker and not segment['adjusted'] and speaker not in entry['speakers']:
                if 'localized_name' not in speaker:
                    speaker = dict(speaker, localized_name=local_by_id[speaker['id']]['display_name'])
                entry['speakers'].append(speaker)
        used_colors = {entry['color'] for entry in overview.values() if entry['person_id']}
        for entry in overview.values():
            if not entry['person_id']:
                entry['color'] = next((color for color in range(8) if color not in used_colors), entry['color'])
                used_colors.add(entry['color'])
            if entry['key'] != 'unidentified':
                source_id = entry['spans'][0]['speaker_id']
                if entry['key'] == f's{source_id}' and source_id not in reassigned_speakers:
                    clean = local_by_id[source_id]['clean_speech_seconds']
                else:
                    clean = clean_seconds(entry['spans'], minimum)
                entry['stability_tier'] = stability_tier(clean, entry['seconds'], entry['flagged_seconds'])
            entry['share'] = entry['seconds'] / total_seconds * 100 if total_seconds else 0
        for segment in segments:
            segment['color'] = overview[segment['person_key']]['color']
        return overview.values()

    def player_data(recording_id):
        return dict(audio_url=url_for('original_audio', recording_id=recording_id))

    @app.get('/recordings/<int:recording_id>')
    def labeling(recording_id):
        row = get_recording(recording_id)
        header = recording_header_data(row)
        header.update(workspace_data())
        with connect() as db:
            header['rename_carry_notes'] = db.execute('SELECT * FROM rename_carry_notes WHERE recording_id=? AND dismissed=0 ORDER BY id', (recording_id,)).fetchall()
        header['recording_counts'] = next(item for item in header['all_recordings'] if item['id'] == recording_id)
        if row['status'] != 'ready':
            return render_template('labeling.html', **header)
        with connect() as db:
            db.execute('BEGIN')
            segments = segment_list_data(db, recording_id)
            overlaps = json.loads(row['overlap_intervals']) if row['overlap_intervals'] is not None else None
            for segment in segments:
                segment['overlap_seconds'] = None
                if overlaps is not None:
                    cursor = segment['start']
                    seconds = 0.0
                    for start, end in sorted(overlaps):
                        end = min(end, segment['end'])
                        seconds += max(0.0, end - max(start, cursor))
                        cursor = max(cursor, end)
                    segment['overlap_seconds'] = seconds
            header['has_export_text'] = any((segment['text'] or '').strip() for segment in segments)
            minimum = threshold(db)
            evidence = dict(speakers=[], people=[])
            local_speakers = db.execute("""SELECT id,origin,label,clean_speech_seconds,default_number,display_name,
                ui_speaker_name(display_name,default_number,label) AS localized_name
                FROM speakers WHERE recording_id=? ORDER BY label IS NULL,label,id""", (recording_id,)).fetchall()
            local_speakers = [dict(speaker, display_name=speaker_name(speaker['display_name'], speaker['default_number'], speaker['label'])) for speaker in local_speakers]
            visible_ids = {segment['speaker_id'] for segment in segments}
            visible_ids.update(segment['effective_decision']['speaker_id'] for segment in segments
                               if segment['effective_decision'])
            # Historical targets retain their audit FK, but do not become empty choices.
            local_speakers = [speaker for speaker in local_speakers
                              if speaker['origin'] == 'human' or speaker['label'] >= 0
                              or speaker['id'] in visible_ids]
            rename_history = db.execute('SELECT * FROM speaker_rename_history WHERE recording_id=? ORDER BY id',
                                        (recording_id,)).fetchall()
            if library_features:
                evidence = speaker_evidence_data(db, recording_id, segments, minimum)
            header.update(confirmation_view(db, recording_id, segments, local_speakers, delta))
        overview = people_table_data(segments, **evidence, local_speakers=local_speakers, minimum=minimum)
        header['recording_counts']['speaker_count'] = len(overview)
        return render_template('labeling.html', **header, **evidence, **player_data(recording_id),
                               segments=segments, overview=overview,
                               local_speakers=local_speakers, rename_history=rename_history)

    @app.post('/recordings/<int:recording_id>/rename-carry-notes/<int:note_id>/dismiss')
    def dismiss_rename_note(recording_id, note_id):
        get_recording(recording_id)
        with connect() as db:
            db.execute('UPDATE rename_carry_notes SET dismissed=1 WHERE id=? AND recording_id=?', (note_id, recording_id))
        return redirect(url_for('labeling', recording_id=recording_id), code=303)

    @app.get('/recordings/<int:recording_id>/export')
    def export_transcript(recording_id):
        row = get_recording(recording_id)
        if row['status'] != 'ready':
            abort(404)
        with connect() as db:
            segments = [dict(item) for item in db.execute('''SELECT g.*,m.margin,
                m.candidates AS candidate_evidence FROM segments g LEFT JOIN segment_margin m
                ON m.segment_id=g.id WHERE g.recording_id=? ORDER BY g.start,g.id''', (recording_id,))]
            decisions = {item['segment_id']: dict(item) for item in db.execute('''
                SELECT a.* FROM segment_attributions a JOIN (
                    SELECT segment_id,MAX(id) id FROM segment_attributions
                    WHERE recording_id=? AND segment_id IS NOT NULL GROUP BY segment_id
                ) latest ON latest.id=a.id''', (recording_id,))}
            for segment in segments:
                decision = decisions.get(segment['id'])
                if decision and decision['action'] in ('restore', 'confirm'):
                    decision = None
                segment['decision'] = decision
            speakers = [dict(item) for item in db.execute('''SELECT id,label,origin,display_name,default_number FROM speakers WHERE recording_id=?''', (recording_id,))]
            speakers = [dict(item, display_name=speaker_name(item['display_name'], item['default_number'], item['label'])) for item in speakers]
            count = confirmation_view(db, recording_id, segments, speakers, delta)['confirmation_count']
        moment = datetime.now(timezone.utc).isoformat()
        body, filename, has_text = format_export(dict(row), segments, speakers, moment, count)
        if not has_text:
            abort(404)
        return app.response_class(body.encode('utf-8'), mimetype='text/plain; charset=utf-8',
            headers={'Content-Disposition': f"attachment; filename=transcript.txt; filename*=UTF-8''{quote(filename)}"})

    @app.post('/segments/<int:segment_id>/label')
    def segment_label(segment_id):
        from voiceprint.segment_labeling import label_segment
        disk_guard()
        try:
            recording_id = label_segment(data, segment_id, request.form.get('action'),
                request.form.get('speaker_id', type=int), request.form.get('name', ''))
        except LabelingError as exc:
            abort(422, str(exc))
        flash({'restore': t('已恢复系统判断。'), 'confirm': t('已确认系统判断。')}.get(
            request.form.get('action'), t('片段归属已保存。')))
        return redirect(url_for('labeling', recording_id=recording_id, _anchor=f'segment-{segment_id}'), code=303)

    @app.post('/recordings/<int:recording_id>/local-speakers/<int:speaker_id>/rename')
    def local_speaker_rename(recording_id, speaker_id):
        from voiceprint.segment_labeling import rename_speaker
        disk_guard()
        name = request.form.get('name', '')
        try:
            target = rename_speaker(data, recording_id, speaker_id, name,
                                    request.form.get('merge_target', type=int))
        except LabelingError as exc:
            abort(422, str(exc))
        if target is not None:
            return render_template('recording/speaker_merge.html', recording_id=recording_id,
                                   speaker_id=speaker_id, name=name.strip(), target=target)
        flash(t('说话人调整已保存。'))
        return redirect(url_for('labeling', recording_id=recording_id), code=303)

    def recording_person_rename(recording_id, person_id):
        from voiceprint.library import mutate_person
        get_recording(recording_id)
        try:
            mutate_person(data, person_id, 'rename', name=request.form.get('name', ''))
        except LabelingError as exc:
            abort(422, str(exc))
        flash(t('人物名称已保存，样本和历史已保留。'))
        return redirect(url_for('labeling', recording_id=recording_id), code=303)

    def human_label(speaker_id):
        disk_guard()
        try:
            person_id = request.form.get('person_id', type=int)
            recording_id = label_speaker(data, speaker_id, request.form.get('action'),
                request.form.get('expected'), person_id=person_id, name=request.form.get('name', ''))
        except MergeRequired as exc:
            return render_template('merge.html', source=exc.source, target=exc.target), 422
        except LabelingError as exc:
            abort(422, str(exc))
        except (subprocess.SubprocessError, ValueError):
            abort(422, t('无法保存声纹样本，请检查录音后重试。'))
        with connect() as db:
            adjusted = db.execute('''SELECT 1 FROM segments g JOIN segment_attributions a
                ON a.id=(SELECT MAX(id) FROM segment_attributions WHERE segment_id=g.id)
                WHERE g.speaker_id=? AND a.action NOT IN ('restore','confirm') LIMIT 1''', (speaker_id,)).fetchone()
        flash(t('人工标注已保存。此说话人含手动调整片段，本次未写入声纹样本。') if adjusted else t('人工标注已保存。'))
        return redirect(url_for('labeling', recording_id=recording_id, _anchor=f'speaker-{speaker_id}'), code=303)

    def persons():
        tab = 'named' if request.args.get('tab') == 'named' else 'unknown'
        with connect() as db:
            people = [dict(row) for row in db.execute("""SELECT p.*,
                (SELECT COUNT(*) FROM voice_samples v WHERE v.person_id=p.id) sample_count,
                (SELECT COALESCE(SUM(duration),0) FROM voice_samples v WHERE v.person_id=p.id) sample_seconds,
                (SELECT COUNT(*) FROM voice_samples v WHERE v.person_id=p.id AND duration<10) short_seed_count,
                (SELECT COUNT(DISTINCT recording_id) FROM speakers s WHERE s.attribution_person_id=p.id) recording_count,
                (SELECT MAX(r.uploaded_at) FROM speakers s JOIN recordings r ON r.id=s.recording_id
                    WHERE s.attribution_person_id=p.id) last_heard
                FROM persons p WHERE retired_at IS NULL ORDER BY p.unknown_number,p.display_name,p.id""")]
            samples = db.execute('SELECT v.*,p.display_name,p.kind,p.unknown_number FROM voice_samples v JOIN persons p ON p.id=v.person_id ORDER BY v.id').fetchall()
            version = db.execute('SELECT library_version FROM library_state WHERE id=1').fetchone()[0]
            settings = {row['name']: row['value'] for row in db.execute('SELECT * FROM identification_settings')}
        return render_template('persons.html', people=people, tab=tab, version=version, settings=settings, samples=samples)

    def person_detail(person_id):
        with connect() as db:
            person = db.execute('SELECT * FROM persons WHERE id=? AND retired_at IS NULL', (person_id,)).fetchone()
            if person is None:
                abort(404)
            samples = db.execute("""SELECT v.*,COALESCE(src.recording_id,r.id) source_id,
                COALESCE(src.recording_title,r.title) source_title,r.id live_recording,
                COALESCE(v.confirmation_id,src.confirmation_ref) source_confirmation
                FROM voice_samples v LEFT JOIN sample_sources src ON src.sample_id=v.id
                LEFT JOIN speakers s ON s.id=v.speaker_id LEFT JOIN recordings r ON r.id=s.recording_id
                WHERE v.person_id=? ORDER BY v.id""", (person_id,)).fetchall()
            people = db.execute('SELECT * FROM persons WHERE retired_at IS NULL AND id!=? ORDER BY display_name,id', (person_id,)).fetchall()
            attributed = db.execute('SELECT s.*,r.title FROM speakers s JOIN recordings r ON r.id=s.recording_id WHERE s.attribution_person_id=? ORDER BY r.id,s.label', (person_id,)).fetchall()
            duplicates = []
            vector = _voiceprint(db, person_id)
            low = db.execute("SELECT value FROM identification_settings WHERE name='t_low'").fetchone()[0]
            if person['kind'] == 'Unknown' and vector is not None:
                for other in people:
                    candidate = _voiceprint(db, other['id'])
                    if candidate is not None:
                        score = score_cosine(vector, candidate)
                        if score > low:
                            duplicates.append(dict(id=other['id'], display_name=person_name(other), score=score))
                duplicates.sort(key=lambda item: (-item['score'], item['id']))
        return render_template('person.html', person=person, samples=samples, people=people, attributed=attributed, duplicates=duplicates)

    def person_action(person_id):
        action = request.form.get('action')
        name = request.form.get('name', '').strip()
        if action == 'rename':
            with connect() as db:
                duplicate = db.execute("SELECT id FROM persons WHERE kind='Named' AND display_name=? AND retired_at IS NULL AND id!=?", (name, person_id)).fetchone()
            if duplicate:
                return render_template('merge.html', source=person_id, target=duplicate['id']), 422
        try:
            mutate_person(data, person_id, action, request.form.get('target', type=int), name,
                          request.form.get('confirmed') == 'yes')
        except LabelingError as exc:
            abort(422, str(exc))
        return redirect(url_for('persons'), code=303)

    def sample_action(sample_id):
        if request.form.get('action') not in ('move', 'remove'):
            abort(422)
        try:
            person_id = mutate_sample(data, sample_id, request.form.get('target', type=int),
                request.form.get('action') == 'remove', request.form.get('confirmed') == 'yes')
        except LabelingError as exc:
            abort(422, str(exc))
        return redirect(url_for('person_detail', person_id=person_id), code=303)

    def sample_audio(sample_id):
        with connect() as db:
            sample = db.execute('SELECT audio_path FROM voice_samples WHERE id=?', (sample_id,)).fetchone()
        if sample is None:
            abort(404)
        path = (data.parent / sample['audio_path']).resolve()
        if not path.is_relative_to((data / 'voice-samples').resolve()) or not path.is_file():
            abort(404)
        return send_file(path, conditional=True)

    @app.post('/recordings/<int:recording_id>/delete')
    def recording_delete(recording_id):
        if not library_features and request.form.get('confirmed') != 'yes':
            abort(422, t('删除后录音、转写和所有调整都将永久清除。'))
        try:
            delete_recording(data, recording_id, request.form.get('confirmed') == 'yes')
        except LabelingError as exc:
            abort(422, str(exc))
        return redirect(url_for('recordings'), code=303)

    @app.get('/recordings/<int:recording_id>/audio')
    def original_audio(recording_id):
        row = get_recording(recording_id)
        path = (data / row['original_path']).resolve()
        if not path.is_relative_to((data / 'originals').resolve()):
            abort(404)
        return send_file(path, download_name=row['filename'], conditional=True)

    @app.post('/recordings/<int:recording_id>/retry', endpoint='retry')
    @app.post('/recordings/<int:recording_id>/reprocess', endpoint='reprocess')
    @app.post('/recordings/<int:recording_id>/reanalyze')
    def reanalyze(recording_id):
        with connect() as db:
            db.execute('BEGIN IMMEDIATE')
            row = db.execute('SELECT status FROM recordings WHERE id=?', (recording_id,)).fetchone()
            if row is None:
                abort(404)
            if row['status'] not in ('ready', 'failed'):
                abort(409)
            if row['status'] == 'ready' and request.form.get('confirmed') != 'yes':
                abort(422, t('请确认重新分析此录音。'))
            db.execute("""UPDATE recordings SET status='queued',queued_at=?,
                failure_stage=NULL,failure_reason=NULL WHERE id=?""",
                (datetime.now(timezone.utc).isoformat(), recording_id))
        return redirect(url_for('labeling', recording_id=recording_id), code=303)

    @app.post("/upload")
    def upload():
        disk_guard()
        uploaded = request.files.get("audio")
        if not uploaded or Path(uploaded.filename).suffix.lower() not in EXTENSIONS:
            abort(415, t('请选择 wav、mp3、m4a/aac、flac 或 ogg/opus 音频文件。'))
        filename = uploaded.filename.replace("\\", "/").split("/")[-1][:255]
        title = Path(filename).stem
        uploaded_at = datetime.now(timezone.utc).isoformat()
        digest = hashlib.sha256()
        size = 0
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=data / "tmp", delete=False) as out:
                temporary = Path(out.name)
                while chunk := uploaded.stream.read(1024 * 1024):
                    size += len(chunk)
                    if size > settings()["max_upload_bytes"]:
                        abort(413)
                    disk_guard()
                    digest.update(chunk)
                    out.write(chunk)
                out.flush()
                os.fsync(out.fileno())
            try:
                result = subprocess.run(
                    ["ffprobe", "-v", "error", "-protocol_whitelist", "file", "-format_whitelist", "wav,mp3,mov,aac,flac,ogg", "-show_entries",
                     "stream=codec_type,duration:stream_disposition=attached_pic:stream_tags=creation_time:format=duration,format_name:format_tags=creation_time", "-of", "json", str(temporary)],
                    capture_output=True, timeout=30, check=True)
                info = json.loads(result.stdout)
                streams = info.get("streams", [])
                if not any(s["codec_type"] == "audio" for s in streams) or any(s["codec_type"] == "video" and not s.get("disposition", {}).get("attached_pic") for s in streams):
                    raise ValueError("Not audio-only")
                durations = [info.get("format", {}).get("duration")] + [s.get("duration") for s in streams]
                duration = next(float(value) for value in durations if value not in (None, "N/A"))
                if not math.isfinite(duration) or duration <= 0:
                    raise ValueError("Invalid duration")
            except (subprocess.SubprocessError, ValueError, KeyError, StopIteration):
                abort(422, t('文件不是有效音频，或无法读取时长。'))
            if duration > 3 * 60 * 60:
                abort(422, t('录音超过 3 小时，请缩短后再上传。'))
            recorded_at = uploaded_at
            metadata_times = [info.get("format", {}).get("tags", {}).get("creation_time")]
            metadata_times.extend(s.get("tags", {}).get("creation_time") for s in streams)
            for value in metadata_times:
                if not value:
                    continue
                try:
                    instant = datetime.fromisoformat(value.replace("Z", "+00:00"))
                    if instant.tzinfo is not None:
                        recorded_at = instant.astimezone(timezone.utc).isoformat()
                        break
                except (ValueError, OverflowError):
                    continue
            content_hash = digest.hexdigest()
            destination = data / "originals" / content_hash
            with connect() as db:
                db.execute("BEGIN IMMEDIATE")
                existing = db.execute("SELECT id,title,filename,recorded_at,uploaded_at FROM recordings WHERE content_hash=?", (content_hash,)).fetchone()
                if existing:
                    recording_id = existing["id"]
                    recorded_time = datetime.fromisoformat(existing["recorded_at"] or existing["uploaded_at"])
                    if recorded_time.tzinfo is None:
                        recorded_time = recorded_time.replace(tzinfo=timezone.utc)
                    display_time = recorded_time.astimezone(display_timezone()).strftime(("%Y-%m-%d %H:%M:%S" if language() == "zh" else "%m/%d/%Y %I:%M:%S %p"))
                    flash(t('这段录音已上传过（{value0}，{value1}），已为你打开', value0=existing['title'] or existing['filename'], value1=display_time))
                else:
                    disk_guard()
                    os.replace(temporary, destination)
                    try:
                        cursor = db.execute("""INSERT INTO recordings
                            (content_hash, filename, title, uploaded_at, duration, original_path,created_by,source,recorded_at)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                            (content_hash, filename, title, uploaded_at, duration,
                             str(destination.relative_to(data)), 'human',
                             'manual upload', recorded_at or None))
                        audit(db, 'human', 'recording.upload', cursor.lastrowid)
                        db.commit()
                    except Exception:
                        destination.unlink(missing_ok=True)
                        raise
                    recording_id = cursor.lastrowid
                    flash(t('录音上传成功，正在排队。'))
            return redirect(url_for("labeling", recording_id=recording_id), code=303)
        finally:
            if temporary:
                temporary.unlink(missing_ok=True)

    if library_features:
        app.add_url_rule('/recordings/<int:recording_id>/persons/<int:person_id>/rename', view_func=recording_person_rename, methods=['POST'])
        app.add_url_rule('/speakers/<int:speaker_id>/label', view_func=human_label, methods=['POST'])
        app.add_url_rule('/persons', view_func=persons, methods=['GET'])
        app.add_url_rule('/persons/<int:person_id>', view_func=person_detail, methods=['GET'])
        app.add_url_rule('/persons/<int:person_id>', view_func=person_action, methods=['POST'])
        app.add_url_rule('/samples/<int:sample_id>', view_func=sample_action, methods=['POST'])
        app.add_url_rule('/samples/<int:sample_id>/audio', view_func=sample_audio, methods=['GET'])

    @app.after_request
    def human_write_audit(response):
        if request.method in ('POST', 'PUT', 'PATCH', 'DELETE') and response.status_code < 400 and request.endpoint not in ('upload', 'recording_delete'):
            with connect() as db:
                audit(db, 'human', request.endpoint or 'human.write', request.path)
        return response

    return app
