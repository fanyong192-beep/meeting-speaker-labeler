"""Plain-text transcript export formatting."""
from datetime import datetime, timezone
from voiceprint.i18n import t, display_timezone, time_format
from voiceprint.pipeline import join_text, TURN_MAX_GAP_SECONDS



def _time(value):
    moment = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(display_timezone())


def _clock(seconds):
    value = int(seconds)
    return f'{value // 3600:02d}:{value // 60 % 60:02d}:{value % 60:02d}'


def _duration(seconds):
    value = int(seconds)
    return f'{value // 3600}:{value // 60 % 60:02d}:{value % 60:02d}'


def _filename(title, recorded_at):
    illegal = '<>:"/\\|?*'
    safe = ''.join('_' if char in illegal or ord(char) < 32 else char for char in title).strip().rstrip('.')
    safe = safe or t('转写')
    suffix = f'_{_time(recorded_at):%Y%m%d}_{t("转写")}.txt'
    safe = safe[:80 - len(suffix)]
    return safe + suffix


def format_export(recording, segments, speakers, exported_at, confirmation_count):
    """Return UTF-8-ready text, filename and whether any text can be exported."""
    moment = _time(recording['recorded_at'] or recording['uploaded_at'])
    exported = _time(exported_at)
    speaker_by_id = {speaker['id']: speaker for speaker in speakers}
    effective = []
    seconds_by_key = {}
    names_by_key = {}
    for segment in segments:
        decision = segment['decision']
        if decision and (decision.get('legacy_person_id') is not None
                         or (decision['action'] in ('select', 'create')
                             and decision.get('speaker_id') is None)):
            decision = None  # no recording-local target; page shows system + needs confirmation
        speaker_id = decision['speaker_id'] if decision else segment['speaker_id']
        if decision and decision['action'] == 'unidentified':
            speaker_id = None
        if speaker_id is None:
            key, name = 'unidentified', t('无法识别')
        else:
            speaker = speaker_by_id.get(speaker_id)
            if speaker is None:
                key, name = 'unidentified', t('无法识别')
            else:
                key, name = f's{speaker_id}', speaker['display_name']
        item = dict(segment, speaker_key=key, speaker_name=name)
        effective.append(item)
        if (segment['text'] or '').strip():
            seconds_by_key[key] = seconds_by_key.get(key, 0) + segment['end'] - segment['start']
            names_by_key[key] = name

    total = sum(seconds_by_key.values())
    header = [recording['title'] or recording['filename'],
              t('录制时间：{recorded}　时长：{duration}　导出时间：{exported}',
                recorded=moment.strftime(time_format()), duration=_duration(recording['duration']),
                exported=exported.strftime(time_format()))]
    if total:
        people = [t('{name} {duration}（{share}%）', name=names_by_key[key],
                    duration=_duration(seconds), share=round(seconds / total * 100))
                  for key, seconds in seconds_by_key.items()]
        header.append(t('说话人：') + t('；').join(people))
    if confirmation_count:
        header.append(t('导出时仍有 {count} 段需确认，归属可能有误', count=confirmation_count))

    lines = []
    current = None
    for segment in effective:
        if not (segment['text'] or '').strip():
            continue
        key = segment['speaker_key']
        if (key == 'unidentified' or current is None or current['speaker_key'] != key
                or segment['start'] > current['end'] + TURN_MAX_GAP_SECONDS):
            if current:
                lines.append(current)
            current = dict(speaker_key=key, start=segment['start'], name=segment['speaker_name'],
                           text='', end=segment['end'], overlap=False)
        current['text'] = join_text(current['text'], segment['text'])
        current['end'] = max(current['end'], segment['end'])
        current['overlap'] = current['overlap'] or bool(segment['overlap'])
        if key == 'unidentified':
            lines.append(current)
            current = None
    if current:
        lines.append(current)
    body = [t('[{clock}] {name}：{text}', clock=_clock(line['start']), name=line['name'], text=line['text'])
            + (t(' （含重叠语音）') if line['overlap'] else '') for line in lines]
    text = '\n'.join(header + [''] + body) + '\n'
    return text, _filename(recording['title'] or recording['filename'], recording['recorded_at'] or recording['uploaded_at']), bool(body)
