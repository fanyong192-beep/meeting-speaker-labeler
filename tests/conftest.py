import pytest


@pytest.fixture(autouse=True)
def enable_library_for_existing_suite(monkeypatch):
    monkeypatch.setenv('VOICEPRINT_LIBRARY_FEATURES', '1')


@pytest.fixture(autouse=True)
def chinese_ui_for_existing_suite(monkeypatch):
    # The suite's assertions are written against the Chinese UI, so pin
    # it explicitly here. The shipped default is English; the tests
    # that prove that delete this variable themselves.
    monkeypatch.setenv('VOICEPRINT_DEFAULT_LANGUAGE', 'zh')
