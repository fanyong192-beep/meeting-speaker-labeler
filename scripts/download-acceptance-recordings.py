#!/usr/bin/env python3
"""Download public Mandarin meeting recordings for acceptance, session by session.

Channels and licenses are documented in docs/evaluation.md.
Only public, clearly licensed corpora belong here. Audio never enters git; this
script and the manifest it writes carry the provenance instead.

Examples:
    # The acceptance set (default), with mono copies and the long file
    python3 scripts/download-acceptance-recordings.py acceptance --dest /path/to/corpus

    # Any other AISHELL-4 session, whole meeting plus RTTM and TextGrid
    python3 scripts/download-acceptance-recordings.py aishell4 test/L_R003S01C02 train_S/20200624_S_R001S03C01

    # What sessions exist in a split
    python3 scripts/download-acceptance-recordings.py list-aishell4 test

    # An AliMeeting test far-field session (8-channel WAV plus RTTM)
    python3 scripts/download-acceptance-recordings.py alimeeting R8009_M8021_MS810

    # An official OpenSLR archive, when a whole split is really wanted
    python3 scripts/download-acceptance-recordings.py archive aishell4-test

Downloads resume from a .part file, verify a pinned SHA-256 when one is known,
and skip files that are already complete, so re-running is always safe.
Mono derivation needs ffmpeg; everything else is the standard library.
No account is needed anywhere in this script.
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Pinned revisions: a mirror can be re-uploaded, a revision cannot.
AISHELL4_REPO = "shenyunhang/AISHELL-4"
AISHELL4_REV = "df062e4993eeb9873605f8c74d6fac1db0560799"
ALIMEETING_REPO = "ggfox00000/dia-alimeeting-test"
ALIMEETING_REV = "cef2837c4a1a0762074522c1bbbbb90eb4d1acf5"

ARCHIVES = {
    # Official OpenSLR archives. The training splits are large; pull
    # single sessions unless you really want a whole split.
    "aishell4-test": "https://openslr.trmal.net/resources/111/test.tar.gz",
    "aishell4-train-L": "https://openslr.trmal.net/resources/111/train_L.tar.gz",
    "aishell4-train-M": "https://openslr.trmal.net/resources/111/train_M.tar.gz",
    "aishell4-train-S": "https://openslr.trmal.net/resources/111/train_S.tar.gz",
    "alimeeting-eval": "https://speech-lab-share-data.oss-cn-shanghai.aliyuncs.com/AliMeeting/openlr/Eval_Ali.tar.gz",
    "alimeeting-test": "https://speech-lab-share-data.oss-cn-shanghai.aliyuncs.com/AliMeeting/openlr/Test_Ali.tar.gz",
    "alimeeting-train-far": "https://speech-lab-share-data.oss-cn-shanghai.aliyuncs.com/AliMeeting/openlr/Train_Ali_far.tar.gz",
    "alimeeting-train-near": "https://speech-lab-share-data.oss-cn-shanghai.aliyuncs.com/AliMeeting/openlr/Train_Ali_near.tar.gz",
}

# Acceptance set, chosen before evaluation from room size, speaker count and
# duration alone, before any model saw a frame of it. AISHELL-4 had never been
# used in this project (an early experiment used AISHELL-1; all diarization tuning and
# evidence used AliMeeting), so the whole corpus is held out.
# No public labeled Mandarin meeting corpus has a single session over an hour
# (AISHELL-4 test tops out at 39.9 minutes, AliMeeting test at about 35), so
# the long file joins two whole sessions of the same five people in the same
# room on the same array, with two seconds of silence at the join and the RTTM
# offset to match. It proves duration, clustering sampling and speed. It must
# not be reported as a naturally recorded hour-long meeting.
ACCEPTANCE = {
    "sessions": [
        {"split": "test", "session": "L_R004S03C01", "role": "whole meeting, large room, 7 speakers"},
        {"split": "test", "session": "M_R003S02C01", "role": "whole meeting, medium room, 6 speakers"},
        {"split": "test", "session": "S_R004S01C01", "role": "whole meeting, small room, 5 speakers"},
        {"split": "test", "session": "S_R003S03C01", "role": "long file, first half (same 5 people as S_R003S04C01)"},
        {"split": "test", "session": "S_R003S04C01", "role": "long file, second half (same 5 people as S_R003S03C01)"},
    ],
    "long": {"name": "S_R003S03-S04C01-long", "parts": ["S_R003S03C01", "S_R003S04C01"], "gap_seconds": 2.0},
}

# SHA-256 of the acceptance originals, measured on first download.
# A mismatch on a later run means the mirror changed under the pinned revision
# or the local file is damaged; either way, stop rather than measure on it.
PINNED_SHA256 = {
    "L_R004S03C01.TextGrid": "f9551adf9379b9154f37f10096d822feec39f478188c2774c42d395f5036b9e5",
    "L_R004S03C01.flac": "ff75477b8f1d061d3ec7fe878b94f815c836e74e3fb694d206c0fd177db7e4a3",
    "L_R004S03C01.rttm": "94597aba6204ec7e6228e6785536359411f9f86ccce8e5bf48ed142337eee46f",
    "M_R003S02C01.TextGrid": "353bf10080287cccbe8cbef4ced2846ccb8c8b6982968264e1277a389d0177cd",
    "M_R003S02C01.flac": "b74f2c00c374b899c7b0154a1b492a9429b0dd270e0f236d83abff0f7a2c7e0f",
    "M_R003S02C01.rttm": "a46f07dd09b9e1062a3f366e8194fb37699acbad0e7728613bfe5527acc773bc",
    "S_R003S03C01.TextGrid": "97a068c1f256de01da303683c4fa52110cb22b379c6d3bbabe7b79eef7f92a09",
    "S_R003S03C01.flac": "209648e4364e623398d7fe0c87dc7d48fa9f2ad23f4c39526297a583043c94cc",
    "S_R003S03C01.rttm": "4dd7829d27c2d4cb15f27927f1df0da0756403c56f619d797f732ac8978adb03",
    "S_R003S04C01.TextGrid": "a195c27877382949d81afed4f69a309b0d6cf9f64f142f3f2c03ee7c2859b671",
    "S_R003S04C01.flac": "14bfc817867ca9c6226b8650cdd25ef1833a6afd9bbc7f1b769f243acfeeae91",
    "S_R003S04C01.rttm": "1ed1bfb56be4a1e1c3aab37850783359e43f441d1729e5b58bb175e41af1848e",
    "S_R004S01C01.TextGrid": "036bde0e39a5c4cdf770cf7d6d52ea66cd6d43b44bdb468dcf4ef0fbef261c4b",
    "S_R004S01C01.flac": "89ce19bfdf94fab9648cf1a67b0d1dd963b118c72080b22241833b56baa42ff7",
    "S_R004S01C01.rttm": "7117b9e254d5fd56f2df71880d7808d1fb38666f3d4f2efaa378a51bffb6c8da",
}


def sha256(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def request(url, headers=None):
    merged = {"User-Agent": "voiceprint-labeler corpus downloader"}
    merged.update(headers or {})
    return urllib.request.Request(url, headers=merged)


def download(url, dest, expected_sha=None, attempts=4):
    """Resumable download to dest, via dest.part. Returns (bytes, sha256)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        digest = sha256(dest)
        if expected_sha and digest != expected_sha:
            raise SystemExit(f"{dest}: SHA-256 {digest} does not match pinned {expected_sha}; "
                             "move it aside yourself if you really want a fresh copy")
        print(f"have  {dest.name}  {dest.stat().st_size} bytes", flush=True)
        return dest.stat().st_size, digest
    part = dest.with_suffix(dest.suffix + ".part")
    last_error = None
    for attempt in range(1, attempts + 1):
        have = part.stat().st_size if part.exists() else 0
        headers = {"Range": f"bytes={have}-"} if have else {}
        try:
            with urllib.request.urlopen(request(url, headers), timeout=120) as response:
                if have and response.status != 206:
                    have = 0  # server ignored the range; start over
                mode = "ab" if have else "wb"
                total = have + int(response.headers.get("Content-Length") or 0)
                print(f"get   {dest.name}  from {have} of {total or '?'} bytes (attempt {attempt})", flush=True)
                with open(part, mode) as out:
                    shutil.copyfileobj(response, out, 1024 * 1024)
            break
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as error:
            last_error = error
            print(f"      {dest.name}: {error}; resuming", flush=True)
    else:
        raise SystemExit(f"{url}: gave up after {attempts} attempts: {last_error}")
    digest = sha256(part)
    if expected_sha and digest != expected_sha:
        raise SystemExit(f"{dest}: downloaded SHA-256 {digest} does not match pinned {expected_sha}; "
                         f"the .part file is left at {part} for inspection")
    part.rename(dest)
    print(f"done  {dest.name}  {dest.stat().st_size} bytes  sha256 {digest}", flush=True)
    return dest.stat().st_size, digest


def hf_url(repo, rev, path):
    return f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}"


def aishell4_files(split, session):
    """(url, relative name) for one whole AISHELL-4 meeting and its labels."""
    base = f"{split}"
    return [
        (hf_url(AISHELL4_REPO, AISHELL4_REV, f"{base}/wav/{session}.flac"), f"{session}.flac"),
        (hf_url(AISHELL4_REPO, AISHELL4_REV, f"{base}/TextGrid/{session}.rttm"), f"{session}.rttm"),
        (hf_url(AISHELL4_REPO, AISHELL4_REV, f"{base}/TextGrid/{session}.TextGrid"), f"{session}.TextGrid"),
    ]


def probe(path):
    """Duration, channels and rate from ffprobe; None when ffprobe is absent."""
    if not shutil.which("ffprobe"):
        return None
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=channels,sample_rate,codec_name",
         "-show_entries", "format=duration", "-of", "json", str(path)],
        capture_output=True, text=True, check=True).stdout
    data = json.loads(out)
    stream = data["streams"][0]
    return {"duration_seconds": round(float(data["format"]["duration"]), 3),
            "channels": stream["channels"], "sample_rate": int(stream["sample_rate"]),
            "codec": stream["codec_name"]}


def rttm_stats(path):
    speakers, turns, speech, end = {}, 0, 0.0, 0.0
    for line in Path(path).read_text().splitlines():
        fields = line.split()
        if len(fields) >= 8 and fields[0] == "SPEAKER":
            start, dur = float(fields[3]), float(fields[4])
            turns += 1
            speech += dur
            end = max(end, start + dur)
            speakers[fields[7]] = round(speakers.get(fields[7], 0.0) + dur, 1)
    return {"speakers": sorted(speakers), "speaker_seconds": speakers, "turns": turns,
            "labeled_speech_seconds": round(speech, 1), "last_turn_end_seconds": round(end, 1)}


def mono(source, dest):
    """Channel 0 as 16 kHz mono WAV: what a user uploading one recorder would give us.

    Channel 0 alone, never a downmix. Summing an 8-microphone array comb-filters
    the speech and flatters nobody; every earlier AliMeeting measurement in this
    project also used channel 0, so the numbers stay comparable.
    """
    if dest.exists():
        print(f"have  {dest.name}", flush=True)
        return
    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg is needed for the mono copies")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(source),
                    "-af", "pan=mono|c0=c0", "-ar", "16000", "-c:a", "pcm_s16le", str(dest)],
                   check=True)
    print(f"mono  {dest.name}", flush=True)


def join_long(dest_dir, name, parts, gap):
    """Join mono sessions with silence and merge their RTTMs with the same offset."""
    out_wav, out_rttm = dest_dir / f"{name}.wav", dest_dir / f"{name}.rttm"
    durations = [probe(dest_dir / f"{p}-ch0.wav")["duration_seconds"] for p in parts]
    if not out_wav.exists():
        inputs = []
        for part in parts:
            inputs += ["-i", str(dest_dir / f"{part}-ch0.wav")]
        silence = "".join(f"anullsrc=r=16000:cl=mono,atrim=0:{gap}[g{i}];" for i in range(len(parts) - 1))
        chain = ""
        for i in range(len(parts)):
            chain += f"[{i}:a]"
            if i < len(parts) - 1:
                chain += f"[g{i}]"
        graph = f"{silence}{chain}concat=n={2 * len(parts) - 1}:v=0:a=1[out]"
        subprocess.run(["ffmpeg", "-v", "error", "-y", *inputs, "-filter_complex", graph,
                        "-map", "[out]", "-ar", "16000", "-c:a", "pcm_s16le", str(out_wav)], check=True)
        print(f"join  {out_wav.name}", flush=True)
    offset, lines = 0.0, []
    for part, duration in zip(parts, durations):
        for line in (dest_dir / f"{part}.rttm").read_text().splitlines():
            fields = line.split()
            if len(fields) >= 8 and fields[0] == "SPEAKER":
                fields[1] = name
                fields[3] = f"{float(fields[3]) + offset:.3f}"
                lines.append(" ".join(fields))
        offset += duration + gap
    out_rttm.write_text("\n".join(lines) + "\n")
    return out_wav, out_rttm, durations


def fetch_sessions(dest, specs, jobs):
    jobs_list = []
    for spec in specs:
        for url, name in aishell4_files(spec["split"], spec["session"]):
            jobs_list.append((url, dest / name, PINNED_SHA256.get(name)))
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(lambda j: download(j[0], j[1], j[2]), jobs_list))


def describe(dest, spec):
    session = spec["session"]
    record = {"session": session, "split": spec["split"], "role": spec.get("role"),
              "source": f"AISHELL-4 (OpenSLR SLR111), HuggingFace mirror {AISHELL4_REPO} at {AISHELL4_REV}",
              "license": "CC BY-SA 4.0 (official OpenSLR listing; the mirror card says apache-2.0 and is wrong)",
              "files": {}}
    for url, name in aishell4_files(spec["split"], session):
        path = dest / name
        record["files"][name] = {"url": url, "bytes": path.stat().st_size, "sha256": sha256(path)}
    record["audio"] = probe(dest / f"{session}.flac")
    record["labels"] = rttm_stats(dest / f"{session}.rttm")
    record["labels"]["kind"] = ("RTTM speaker turns plus TextGrid with per-speaker tiers, "
                                "transcript text and word-level timing")
    return record


def cmd_acceptance(args):
    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    fetch_sessions(dest, ACCEPTANCE["sessions"], args.jobs)
    records = []
    for spec in ACCEPTANCE["sessions"]:
        mono(dest / f"{spec['session']}.flac", dest / f"{spec['session']}-ch0.wav")
        record = describe(dest, spec)
        wav = dest / f"{spec['session']}-ch0.wav"
        record["mono"] = {"file": wav.name, "derivation": "channel 0, 16 kHz PCM16, no downmix, no gain change",
                          "bytes": wav.stat().st_size, "sha256": sha256(wav), **(probe(wav) or {})}
        records.append(record)
    long = ACCEPTANCE["long"]
    out_wav, out_rttm, durations = join_long(dest, long["name"], long["parts"], long["gap_seconds"])
    manifest = {
        "set": "acceptance recordings",
        "chosen": "2026-12-20, from room size, speaker count and duration, before any model output existed",
        "held_out": ("AISHELL-4 was never used in this project before this set. An early experiment used AISHELL-1 "
                     "read speech; every diarization measurement, threshold discussion and fix used "
                     "AliMeeting. Nothing was tuned on these sessions, rooms or speakers."),
        "license": "CC BY-SA 4.0; attribution and share-alike apply to redistributed derivatives. Audio stays out of git.",
        "sessions": records,
        "long_file": {
            "file": out_wav.name, "rttm": out_rttm.name, "parts": long["parts"],
            "gap_seconds": long["gap_seconds"], "part_durations_seconds": durations,
            "construction": ("Two whole AISHELL-4 test sessions of the same five people in the same small "
                             "room on the same array, channel 0, joined with two seconds of silence; RTTM "
                             "merged with the same offset. No public labeled Mandarin meeting corpus has a "
                             "single session over an hour, so this file carries the duration, clustering-"
                             "sampling and speed proof. It is not a naturally recorded hour-long meeting "
                             "and must not be reported as one; diarization quality is read from the three "
                             "whole meetings, with this file's DER reported separately and labeled."),
            "bytes": out_wav.stat().st_size, "sha256": sha256(out_wav),
            **(probe(out_wav) or {}), "labels": rttm_stats(out_rttm),
        },
    }
    (dest / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(f"\nmanifest  {dest / 'manifest.json'}")
    for record in records:
        print(f"  {record['session']}  {record['audio']['duration_seconds'] / 60:.1f} min  "
              f"{len(record['labels']['speakers'])} speakers  {record['labels']['turns']} turns  {record['role']}")
    lf = manifest["long_file"]
    print(f"  {lf['file']}  {lf['duration_seconds'] / 60:.1f} min  {len(lf['labels']['speakers'])} speakers  long file")


def cmd_aishell4(args):
    dest = Path(args.dest)
    specs = []
    for item in args.sessions:
        split, _, session = item.partition("/")
        if not session:
            raise SystemExit(f"{item}: write it as split/session, for example test/L_R003S01C02")
        specs.append({"split": split, "session": session})
    fetch_sessions(dest, specs, args.jobs)
    for spec in specs:
        mono(dest / f"{spec['session']}.flac", dest / f"{spec['session']}-ch0.wav")
        print(json.dumps(describe(dest, spec), ensure_ascii=False, indent=2))


def cmd_list_aishell4(args):
    url = (f"https://huggingface.co/api/datasets/{AISHELL4_REPO}/tree/{AISHELL4_REV}/"
           f"{args.split}/TextGrid")
    with urllib.request.urlopen(request(url), timeout=60) as response:
        entries = json.load(response)
    sessions = sorted(e["path"].rsplit("/", 1)[-1][:-5] for e in entries if e["path"].endswith(".rttm"))
    print(f"{args.split}: {len(sessions)} sessions")
    for session in sessions:
        print(f"  {args.split}/{session}")


def cmd_alimeeting(args):
    dest = Path(args.dest)
    jobs_list = []
    for session in args.sessions:
        jobs_list.append((hf_url(ALIMEETING_REPO, ALIMEETING_REV, f"audio/far/{session}.wav"),
                          dest / f"{session}.wav", None))
        jobs_list.append((hf_url(ALIMEETING_REPO, ALIMEETING_REV, f"rttm/far/{session}.rttm"),
                          dest / f"{session}.rttm", None))
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(lambda j: download(j[0], j[1], j[2]), jobs_list))
    for session in args.sessions:
        mono(dest / f"{session}.wav", dest / f"{session}-ch0.wav")
        print(session, probe(dest / f"{session}.wav"), rttm_stats(dest / f"{session}.rttm"))


def cmd_archive(args):
    url = ARCHIVES[args.name]
    download(url, Path(args.dest) / url.rsplit("/", 1)[-1])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dest", default="corpus/acceptance",
                        help="where audio goes; keep it outside the repository")
    parser.add_argument("--jobs", type=int, default=5, help="parallel downloads")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("acceptance", help="the acceptance set, mono copies, long file and manifest")
    p = sub.add_parser("aishell4", help="whole AISHELL-4 sessions, as split/session")
    p.add_argument("sessions", nargs="+")
    p = sub.add_parser("list-aishell4", help="sessions available in a split")
    p.add_argument("split", choices=["test", "train_L", "train_M", "train_S"])
    p = sub.add_parser("alimeeting", help="AliMeeting test far-field sessions by id")
    p.add_argument("sessions", nargs="+")
    p = sub.add_parser("archive", help="an official OpenSLR archive")
    p.add_argument("name", choices=sorted(ARCHIVES))
    args = parser.parse_args()
    {"acceptance": cmd_acceptance, "aishell4": cmd_aishell4, "list-aishell4": cmd_list_aishell4,
     "alimeeting": cmd_alimeeting, "archive": cmd_archive}[args.command](args)


if __name__ == "__main__":
    main()
