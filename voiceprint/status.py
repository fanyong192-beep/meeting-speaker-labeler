"""Plain-Chinese recording status, with technical diagnostics kept private."""
from voiceprint.i18n import t

INTERRUPTED_REASON = 'Worker interrupted. Retry from the Recording list.'


def recording_status(recording):
    status = recording['status']
    if status == 'failed':
        if recording['failure_reason'] == INTERRUPTED_REASON:
            reason = t('分析被中断，可重新分析')
        elif recording['failure_stage'] == 'decode':
            reason = t('无法读取该音频文件，请确认文件完整，可重新分析')
        else:
            reason = t('分析出错，可重新分析')
        return t('分析失败 · ') + reason
    if status == 'ready':
        return t('已分析') if ('has_speech' not in recording.keys() or recording['has_speech']) else t('未检测到语音')
    return {'queued': t('排队中'), 'processing': t('分析中…')}.get(status, t('分析中…'))
