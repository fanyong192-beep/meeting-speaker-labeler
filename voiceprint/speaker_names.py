"""Recording-local speaker identity and localized display names."""
from voiceprint.i18n import t


def speaker_name(name, number, label=None, *, lang=None, explicit=True):
    if name is not None and explicit:
        return name
    if number is None and label is not None and label >= 0:
        number = label + 1
    if number is None:
        return None
    return t('说话人 {value0}', value0=number, lang=lang)


def find_speaker(db, recording_id, name, exclude=None):
    """Resolve submitted visible names at the UI boundary, preferring explicit names."""
    rows = db.execute('''SELECT id,display_name,default_number,label FROM speakers
        WHERE recording_id=? AND id<>? AND (origin='human' OR label>=0)
        ORDER BY display_name IS NULL,id''', (recording_id, exclude or -1))
    return next((row for row in rows if speaker_name(
        row['display_name'], row['default_number'], row['label']) == name), None)


def person_name(person):
    name = person['display_name']
    if ('kind' in person.keys() and 'unknown_number' in person.keys()
            and person['kind'] == 'Unknown' and person['unknown_number'] is not None):
        number = person['unknown_number']
        if name == t('未知人物 {value0}', value0=number, lang='zh'):
            return t('未知人物 {value0}', value0=number)
    return name
