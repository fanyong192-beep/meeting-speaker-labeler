"""Plain-Chinese recording status, with technical diagnostics kept private."""

INTERRUPTED_REASON = 'Worker interrupted. Retry from the Recording list.'


def recording_status(recording):
    status = recording['status']
    if status == 'failed':
        if recording['failure_reason'] == INTERRUPTED_REASON:
            reason = '分析被中断，可重新分析'
        elif recording['failure_stage'] == 'decode':
            reason = '无法读取该音频文件，请确认文件完整，可重新分析'
        else:
            reason = '分析出错，可重新分析'
        return '分析失败 · ' + reason
    if status == 'ready':
        return '已分析' if recording['has_speech'] else '未检测到语音'
    return {'queued': '排队中', 'processing': '分析中…'}.get(status, '分析中…')
