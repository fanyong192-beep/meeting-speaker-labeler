"""WSGI entry point for the single Gunicorn worker."""
import os
import tempfile

from voiceprint.app import ROOT, create_app

os.umask(0o077)
data = ROOT / ".runtime"
(data / "tmp").mkdir(parents=True, mode=0o700, exist_ok=True)
tempfile.tempdir = str(data / "tmp")
# This worker is the sole owner of temporary ingest files, including crash leftovers.
for path in (data / "tmp").iterdir():
    if path.is_file():
        path.unlink()
app = create_app(data)
