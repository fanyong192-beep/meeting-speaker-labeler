import pytest


@pytest.fixture(autouse=True)
def enable_library_for_existing_suite(monkeypatch):
    monkeypatch.setenv('VOICEPRINT_LIBRARY_FEATURES', '1')
