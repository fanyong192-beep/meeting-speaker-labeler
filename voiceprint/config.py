"""Deployment settings shared by the web and worker processes."""
import os


def library_features_enabled():
    # Experimental cross-recording library code. Off by default and
    # outside the supported single-recording scope; see README.
    return os.environ.get('VOICEPRINT_LIBRARY_FEATURES') == '1'
