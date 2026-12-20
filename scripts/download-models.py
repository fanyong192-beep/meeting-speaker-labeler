#!/usr/bin/env python3
"""Download the four models into data/models, exactly where Compose mounts them.

Model weights are not part of this repository and are not covered by
its Apache-2.0 licence. Each model keeps its own licence (see
THIRD_PARTY_NOTICES.md), so this script makes you look at the terms
once and say so explicitly:

    python3 scripts/download-models.py --accept-model-licenses

About 972 MB in total, most of it SenseVoiceSmall. Versions are
pinned by revision and every file is verified against a SHA-256
measured on first download; a mismatch stops the script instead of
leaving a half-trusted weight on disk. Downloads land in a .part
file first, and files that already verify are skipped, so re-running
is always safe. Standard library only, no account or token needed.

The three FunASR models come from Hugging Face with ModelScope as a
fallback mirror (same hashes either way). A clean-build test from
mainland China showed why the fallback can't wait for an error:
Hugging Face answered happily and then delivered about 0.1 MB/s,
which puts the 893 MB SenseVoice weights at roughly two and a half
hours, while ModelScope on the same connection did 32 MB/s. So a
source that's still crawling after 25 seconds gets abandoned in
favour of the mirror. The pyannote ONNX segmentation model only has
the Hugging Face source; it's under 6 MB, so it's allowed to crawl.
"""
import argparse
import hashlib
import sys
import time
import urllib.request
from pathlib import Path

# (primary url, fallback url or None, path under data/models, sha256)
FILES = [
    ('https://huggingface.co/FunAudioLLM/SenseVoiceSmall/resolve/4fc3c8672be577c524b60dc91b119a70f164ded1/model.pt', 'https://modelscope.cn/models/iic/SenseVoiceSmall/resolve/master/model.pt', 'sensevoice/model.pt', '833ca2dcfdf8ec91bd4f31cfac36d6124e0c459074d5e909aec9cabe6204a3ea'),
    ('https://huggingface.co/FunAudioLLM/SenseVoiceSmall/resolve/4fc3c8672be577c524b60dc91b119a70f164ded1/config.yaml', 'https://modelscope.cn/models/iic/SenseVoiceSmall/resolve/master/config.yaml', 'sensevoice/config.yaml', 'f71e239ba36705564b5bf2d2ffd07eece07b8e3f2bbf6d2c99d8df856339ac19'),
    ('https://huggingface.co/FunAudioLLM/SenseVoiceSmall/resolve/4fc3c8672be577c524b60dc91b119a70f164ded1/configuration.json', 'https://modelscope.cn/models/iic/SenseVoiceSmall/resolve/master/configuration.json', 'sensevoice/configuration.json', '02810a7f8e9e8aee10370a265f7e799728ce25b4c00cdbf4602b303ee395a38e'),
    ('https://huggingface.co/FunAudioLLM/SenseVoiceSmall/resolve/4fc3c8672be577c524b60dc91b119a70f164ded1/am.mvn', 'https://modelscope.cn/models/iic/SenseVoiceSmall/resolve/master/am.mvn', 'sensevoice/am.mvn', '29b3c740a2c0cfc6b308126d31d7f265fa2be74f3bb095cd2f143ea970896ae5'),
    ('https://huggingface.co/FunAudioLLM/SenseVoiceSmall/resolve/4fc3c8672be577c524b60dc91b119a70f164ded1/chn_jpn_yue_eng_ko_spectok.bpe.model', 'https://modelscope.cn/models/iic/SenseVoiceSmall/resolve/master/chn_jpn_yue_eng_ko_spectok.bpe.model', 'sensevoice/chn_jpn_yue_eng_ko_spectok.bpe.model', 'aa87f86064c3730d799ddf7af3c04659151102cba548bce325cf06ba4da4e6a8'),
    ('https://huggingface.co/funasr/campplus/resolve/e4b6ede7ce16997aff4ae69fbca1f0175e2afede/campplus_cn_common.bin', 'https://modelscope.cn/models/iic/speech_campplus_sv_zh-cn_16k-common/resolve/master/campplus_cn_common.bin', 'campplus/campplus_cn_common.bin', '3388cf5fd3493c9ac9c69851d8e7a8badcfb4f3dc631020c4961371646d5ada8'),
    ('https://huggingface.co/funasr/campplus/resolve/e4b6ede7ce16997aff4ae69fbca1f0175e2afede/config.yaml', 'https://modelscope.cn/models/iic/speech_campplus_sv_zh-cn_16k-common/resolve/master/config.yaml', 'campplus/config.yaml', '17342041bd5b22f6fd7e32f6e7a267b0bf65f018c0a721bada6547e3d28fbfc9'),
    ('https://huggingface.co/funasr/campplus/resolve/e4b6ede7ce16997aff4ae69fbca1f0175e2afede/configuration.json', 'https://modelscope.cn/models/iic/speech_campplus_sv_zh-cn_16k-common/resolve/master/configuration.json', 'campplus/configuration.json', '6f7acaf1e81ca121f4a3c71b6ddb66beec24350a3ef330e2c846f17829176a8f'),
    ('https://huggingface.co/funasr/fsmn-vad/resolve/df20e6b30c653645fa4ff125cacfcabd1020a669/model.pt', 'https://modelscope.cn/models/iic/speech_fsmn_vad_zh-cn-16k-common-pytorch/resolve/master/model.pt', 'vad/model.pt', 'b3be75be477f0780277f3bae0fe489f48718f585f3a6e45d7dd1fbb1a4255fc5'),
    ('https://huggingface.co/funasr/fsmn-vad/resolve/df20e6b30c653645fa4ff125cacfcabd1020a669/config.yaml', 'https://modelscope.cn/models/iic/speech_fsmn_vad_zh-cn-16k-common-pytorch/resolve/master/config.yaml', 'vad/config.yaml', '486861ca26ddb79081663b6179cb204c6bfae71c52f04aafc48a9e9d8dde1e93'),
    ('https://huggingface.co/funasr/fsmn-vad/resolve/df20e6b30c653645fa4ff125cacfcabd1020a669/configuration.json', 'https://modelscope.cn/models/iic/speech_fsmn_vad_zh-cn-16k-common-pytorch/resolve/master/configuration.json', 'vad/configuration.json', '7bce8867e37d55c3dd8f672695ced18077a2be199ea529a5d432d5350fc0acba'),
    ('https://huggingface.co/funasr/fsmn-vad/resolve/df20e6b30c653645fa4ff125cacfcabd1020a669/am.mvn', 'https://modelscope.cn/models/iic/speech_fsmn_vad_zh-cn-16k-common-pytorch/resolve/master/am.mvn', 'vad/am.mvn', 'df189fd5f4352df84a0fd464eeab4e450a5e645665d6b38f13c832492261a739'),
    ('https://huggingface.co/onnx-community/pyannote-segmentation-3.0/resolve/733a93b6473d019a773298e08cefa686894b1854/onnx/model.onnx', None, 'segmentation.onnx', '057ee564753071c0b09b5b611648b50ac188d50846bff5f01e9f7bbf1591ea25'),
]

TERMS = """
This will download four models, each under its own licence:

  SenseVoiceSmall (speech recognition, FunAudioLLM/Alibaba)
    FunASR Model Open Source License 1.1 -- a custom licence, not
    an OSI one. It requires attribution and keeping the model name,
    and its wording on commercial use is ambiguous (section 2.1 and
    section 3 pull in different directions). Read it yourself before
    using this project commercially:
    https://github.com/modelscope/FunASR/blob/main/MODEL_LICENSE
  CAM++ (speaker embeddings, 3D-Speaker)        Apache-2.0
  FSMN-VAD (voice activity detection, FunASR)   Apache-2.0
  pyannote segmentation-3.0 ONNX (overlap)      MIT

Full details in THIRD_PARTY_NOTICES.md. Downloading means you accept
those terms for your own use; this project does not redistribute
any weights.

Re-run with --accept-model-licenses to go ahead.
"""


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


class TooSlow(Exception):
    pass


def fetch(url, destination, expected, abandon_if_slow=False):
    temporary = destination.with_suffix(destination.suffix + '.part')
    request = urllib.request.Request(url, headers={'User-Agent': 'meeting-speaker-labeler model downloader'})
    started = time.monotonic()
    with urllib.request.urlopen(request, timeout=120) as source, temporary.open('wb') as target:
        total = int(source.headers.get('Content-Length') or 0)
        done = 0
        while chunk := source.read(1024 * 1024):
            target.write(chunk)
            done += len(chunk)
            elapsed = time.monotonic() - started
            # Only judge big files, and only once the connection has had
            # a fair chance to get going. 1 MB/s is generous: below it
            # the largest model takes over fifteen minutes, and the
            # mirror exists precisely for the networks where this happens.
            if abandon_if_slow and total > 20 * 1024**2 and elapsed > 25 and done / elapsed < 1024**2:
                raise TooSlow(f'{done / elapsed / 1024**2:.2f} MB/s after {elapsed:.0f}s')
            if total > 20 * 1024**2:
                print(f'\r  {destination.name}: {done / 1024**2:.0f}/{total / 1024**2:.0f} MB', end='', flush=True)
    if total > 20 * 1024**2:
        print()
    actual = sha256(temporary)
    if actual != expected:
        temporary.unlink(missing_ok=True)
        raise ValueError(f'SHA-256 mismatch for {destination.name}: got {actual}, pinned {expected}')
    temporary.replace(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--accept-model-licenses', action='store_true',
                        help='you have read the model licences in THIRD_PARTY_NOTICES.md')
    parser.add_argument('--data-dir', default=None,
                        help='data directory (default: ./data beside compose.yaml)')
    parser.add_argument('--check', action='store_true',
                        help='only verify files already on disk, download nothing')
    args = parser.parse_args()

    root = Path(args.data_dir) if args.data_dir else Path(__file__).resolve().parents[1] / 'data'
    models = root / 'models'

    if args.check:
        bad = 0
        for _, _, relative, expected in FILES:
            path = models / relative
            state = 'ok' if path.exists() and sha256(path) == expected else 'MISSING/BAD'
            bad += state != 'ok'
            print(f'{state:12} {relative}')
        return 1 if bad else 0

    if not args.accept_model_licenses:
        print(TERMS)
        return 2

    for primary, fallback, relative, expected in FILES:
        destination = models / relative
        if destination.exists() and sha256(destination) == expected:
            print(f'skip (verified) {relative}')
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        last_error = None
        urls = [u for u in (primary, fallback) if u]
        for position, url in enumerate(urls):
            for attempt in range(3):
                try:
                    print(f'downloading {relative} from {url.split("/")[2]}')
                    fetch(url, destination, expected, abandon_if_slow=position < len(urls) - 1)
                    last_error = None
                    break
                except TooSlow as error:
                    # Retrying a slow source just wastes another 25
                    # seconds; go straight to the mirror.
                    last_error = error
                    print(f'\n  too slow ({error}), switching to the mirror')
                    break
                except Exception as error:  # network, HTTP, hash: try again, then the mirror
                    last_error = error
                    print(f'  {type(error).__name__}: {error}')
                    time.sleep(2)
            if last_error is None:
                break
        if last_error is not None:
            print(f'Failed to download {relative}. Check your network and re-run; finished files are kept.',
                  file=sys.stderr)
            return 1
    print(f'All models present and verified under {models}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
