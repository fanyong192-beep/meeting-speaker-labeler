"""Shared UI messages. Chinese source text is also the message key."""
import json
import os
from pathlib import Path
from zoneinfo import ZoneInfo

from flask import has_request_context, request

MESSAGES = json.loads(Path(__file__).with_name('messages.json').read_text())
LANGUAGE_COOKIE = 'voiceprint_language'
LANGUAGES = ('zh', 'en')


def language():
    # An explicit browser preference always wins. New visitors get the
    # configured default (English out of the box); Accept-Language is
    # deliberately not consulted, so the default stays predictable and
    # the on-page switch remains the one way a browser changes language.
    if has_request_context():
        value = request.cookies.get(LANGUAGE_COOKIE)
        if value in LANGUAGES:
            return value
    configured = os.environ.get('VOICEPRINT_DEFAULT_LANGUAGE', 'en')
    return configured if configured in LANGUAGES else 'en'


def time_format():
    return '%m/%d/%Y %I:%M %p' if language() == 'en' else '%Y-%m-%d %H:%M'


def display_timezone():
    return ZoneInfo(os.environ.get('VOICEPRINT_TIMEZONE', 'Asia/Shanghai'))


class Message(str):
    """Keep notice arguments available until the redirect is rendered."""

    def __new__(cls, source, values, lang):
        template = MESSAGES.get(source, source) if lang == 'en' else source
        if isinstance(template, dict):
            template = template['one'] if values[template['count']] == 1 else template['other']
        result = super().__new__(cls, template.format(**values) if values else template)
        result.source = source
        result.values = values
        return result


def t(source, *, lang=None, **values):
    if isinstance(source, Message):
        source, values = source.source, source.values
    return Message(source, values, lang or language())
