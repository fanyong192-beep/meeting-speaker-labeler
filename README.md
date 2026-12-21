# meeting-speaker-labeler

> 🌐 [中文 →](README.zh-CN.md) ｜ **English (this page)** ｜ ▶️ [Live demo / 在线演示](https://voiceprint-demo.dynv6.net:8654)

A local tool that separates speakers and transcribes Mandarin meeting recordings. You upload a recording, it works out who spoke when and turns the speech into text on your own machine, using only the CPU. Then you listen through it section by section, put names to the speakers, fix anything it attributed to the wrong person, and export a plain-text transcript with names on it.

This is a working prototype, not a polished product. It does well with two-person calls and small meeting rooms, and it starts missing people as the room gets bigger. The measured numbers are under [Measured results](#measured-results) below — read those before you decide whether to install it.

The interface switches between Chinese and English from the top-right corner of the page. It defaults to English (a deployment can change that with `VOICEPRINT_DEFAULT_LANGUAGE=zh`), and your choice is remembered in a cookie that holds nothing but `zh` or `en`. Names you've typed and the transcript itself are never translated; only the interface and the generated labels (「说话人 2」 becomes "Speaker 2") follow the language. The exported TXT follows it too.

## Try it first: live demo

**https://voiceprint-demo.dynv6.net:8654**

This is a demo instance running on the author's own machine, best effort and not guaranteed to be up. Upload a recording and you'll see exactly what the speaker separation and transcript look like, without installing anything. The demo has rules of its own, and they aren't the same as deploying this code yourself:

- **There are no accounts, so anyone who opens the page can see and play what you upload. Don't upload sensitive meetings, or anything you wouldn't want public.** Visitor deletion is switched off on the demo, which means you can't delete your own upload either, so think before you send it
- Recordings are capped at 30 minutes and 200MB, and only one analysis runs at a time, so you may queue behind someone else. Those are the demo site's limits, not the software's: your own deployment allows 1GB and 3 hours, and deletion works normally
- Recordings aren't deleted automatically, but the owner may clear them out by hand. Don't treat it as storage
- The machine sits behind an ordinary broadband connection, so a shutdown or a dropped line will take it offline for a while. That doesn't mean the project is dead — come back later, or install your own copy using the steps below

## What it does, and what it doesn't

It handles one recording at a time:

- Uploads wav, mp3, m4a/aac, flac and ogg/opus. The m4a files that iPhone Voice Memos and call recordings export go straight in. The limits are 1GB and 3 hours per file
- Separates speakers and transcribes automatically, marking the stretches where people talk over each other
- Lets you rename speakers in the people overview; if you give two speakers the same name, it asks whether you meant to merge them
- Plays the original audio section by section, and each section can be reassigned, marked unidentifiable, or handed back to the system's own judgement
- Offers a "needs confirmation" filter, a bottom player, and re-analysis that keeps your manual corrections
- Exports TXT

What it doesn't do matters just as much:

- There's no recognition across recordings. The same person in two recordings is two unrelated speakers, and you'll name them twice
- You can't edit the transcript text in the page, only who each section belongs to
- There are no accounts. See [Security](#security)
- The repo still contains a batch of experimental voiceprint-library code that's off by default (`VOICEPRINT_LIBRARY_FEATURES`). It isn't supported, and in a default deployment those routes simply return 404

## Getting it running

You need Docker and Compose, and I've only verified this on x86_64 Linux. Don't bother trying ARM or a Mac yet — the wheels in the dependency lock probably aren't all there.

```sh
git clone https://github.com/fanyong192-beep/meeting-speaker-labeler.git
cd meeting-speaker-labeler
./scripts/setup.sh
python3 scripts/download-models.py --accept-model-licenses
docker compose up -d --build
```

Then open http://127.0.0.1:8653 .

A few things worth knowing before you run those:

- `setup.sh` creates `data/` and sets the container user to you. Skip it and Docker creates the directory as root, the container can't write to it, and the first start dies right there
- The models don't ship with the repo. The download script fetches four of them, about 972MB in total, checks each one against a SHA-256, and puts them exactly where Compose mounts them. `--accept-model-licenses` isn't a formality: the licence on the SenseVoice weights is genuinely ambiguous, so read [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) first. Downloads start with Hugging Face; from mainland China that connects fine and then delivers about 0.1 MB/s, so if a source is still under 1 MB/s after 25 seconds the script switches itself to the ModelScope mirror (32 MB/s on the same connection, identical hashes) instead of leaving you to wait it out
- There's no prebuilt image, so the first build installs the whole dependency tree. I ran the clean build from scratch twice, empty cache both times, and got 13 minutes once and 28 the next. The difference was entirely download speed: the 223MB torch wheel comes from pytorch.org with no mirror available, so it's the long pole whenever the network is having a bad day. If you're in mainland China the default sources will be much slower; `.env.example` has a Tsinghua mirror example you can uncomment
- The very first step of the build pulls the `ubuntu:24.04` base image from Docker Hub. From mainland China that pull can be very slow or fail outright, and it happens before any mirror setting takes effect, so the Tsinghua mirrors in `.env` can't help with it. If you get stuck there, give Docker a registry mirror you can actually reach (`registry-mirrors` in `daemon.json`), or pull the image on a machine that can and carry it over with `docker save`. My own clean build pulled it fine on a mainland broadband line, but another network may not
- Recordings, the database and the models all live in `data/`. A backup is a copy of that directory

Display and export times use the time zone in `VOICEPRINT_TIMEZONE` (an IANA name, `Asia/Shanghai` by default). Set it in `.env` if you're somewhere else.

### Hardware

CPU only — no graphics card needed. The model stages are pinned to 2 threads in the code, so a 16-core machine doesn't help; single-core speed is what counts.

| | Measured |
|---|---|
| Image | 3.68GB |
| Models | about 972MB |
| Disk | set aside 8–10GB, not counting your recordings |
| Memory | about 2.53GB at the analysis peak, and roughly 55MiB per container when idle. Start with 8GB |
| Speed | 39–46 minutes per hour of audio. That was a 2015 laptop CPU limited to 2 cores, with the host heavily loaded at the time. A modern CPU should be faster, but I haven't measured one and I'm not going to guess |

One worker takes recordings from a serial queue, one at a time. An hour-long meeting taking three quarters of an hour is normal, so upload it and go do something else.

### Reaching it from your LAN or your phone

By default the port binds to 127.0.0.1 only. To use it from your phone, set `VOICEPRINT_LAN_HOST` in `.env` to this machine's LAN address — the exact address the browser will use, not 0.0.0.0, because the app also checks it against the Host header — then run `docker compose up -d` again.

Two things about uploading from a phone: there's no resumable upload, so don't lock the screen or switch away from the browser while a file is going up. And Apple's call recordings live in the "Call Recordings" folder of Notes, where the browser can't pick them; in Notes, use "Save Audio File" to put the recording in "On My iPhone" first.

## Security

**This tool has no built-in accounts. It's designed as a single-person tool on a network you control.** Anyone who can reach the port can listen to, export and delete every recording. There are no users and no permission levels. Don't expose it to the public internet, and don't put a tunnel in front of it.

- If you really need remote access, put your own authenticating reverse proxy in front of it, or use a VPN
- The app does check that requests come from a private address, and the forms carry CSRF tokens, but don't lean on the first of those. Docker's bridge rewrites the source IP to the bridge gateway, so in a container deployment that check does almost nothing, and a reverse proxy or tunnel gets around it just as easily. The port binding is the only real line of defence
- Traffic is plain HTTP
- Recordings and voice embeddings are personal information, and voiceprints count as biometric data in plenty of places. Who you record, how long you keep it, and whether you need to tell people and get their consent — that's on whoever deploys this. This version doesn't build a voiceprint library across recordings, and deleting a recording deletes everything derived from it

## Measured results

The numbers come from three complete AISHELL-4 meetings, held out as a whole: this project had never touched that corpus before the evaluation. DER uses 20ms frames, no collar, and overlap counted in the denominator. The method and how to reproduce it are in [docs/evaluation.md](docs/evaluation.md).

| Setting | DER | Speakers (found / labelled) |
|---|---:|---:|
| Small meeting room, 39 minutes | 6.38% | 5/5 |
| Large meeting room, 37 minutes | 16.63% | 5/7 |
| Medium meeting room, 39 minutes | 27.73% | 5/6 |

The small room is the comfort zone. With more people, the main error is several speakers being merged into one, and the speaker count came out right in only one of the three meetings. These are the known defects, listed as they are rather than after I've fixed them:

- The medium room missed 568.00 seconds of speech — nearly ten minutes that wasn't detected at all — and I haven't finished diagnosing why
- "Needs confirmation" basically doesn't catch errors. Before the segmentation fix it flagged none of 931 segments across the three meetings, catching 0 of 204.40 seconds of wrong-speaker speech. The fix merges those into 730 turns and the threshold has not been swept again; the conclusion stands. I swept 1864 candidate thresholds for picking suspicious segments automatically, and not one of them could both catch 80% of the errors and keep the queue under 25%, so I deliberately didn't set one. An empty confirmation queue doesn't mean the speakers are right; reading through the result yourself is a required step
- Overlapping speech is marked, not separated. Where people talk over each other, neither the transcript nor the attribution is reliable
- One person can be split into two, and two people can be merged into one. The system can't detect the second case on its own
- A naturally recorded meeting longer than an hour has never been tested. The long-file evidence is 77.9 minutes made by splicing two complete meetings with the same five people, at 16.14% DER. That proves duration and speed, not quality on a real long meeting
- Real conditions like a recorder tossed on the table or air-conditioning noise haven't been accepted; the evaluation used a fixed microphone array. I've tried two-person calls myself and they felt good, but that's a subjective impression without labels or a DER

On language: the interface is bilingual, but the pipeline behind it was built and measured for Mandarin. Transcription calls SenseVoice with automatic language detection, and the model itself supports English, so an English recording will probably produce text. Nobody has measured how well the speaker separation holds up in English, and the thresholds were tuned on Mandarin corpora. Treat English recordings as untested.

## How it works

A Flask web app and one serial CPU worker, with SQLite for storage and Docker Compose running the two containers. The worker has no network at all; every model is a local file.

The pipeline runs gain normalisation → FSMN-VAD to find speech → CAM++ speaker embeddings with spectral clustering to separate speakers → a pyannote ONNX model to mark overlap → FFmpeg denoising → SenseVoice transcription → audio-quality and attribution evidence. Segmentation works by turn: the VAD runs in 60-second windows with 5 seconds of overlap and stitches the boundaries, a long turn is transcribed in chunks of at most 30 seconds cut at a nearby pause, and the chunks are joined back before consecutive turns from the same speaker within 0.5 seconds merge into one. The page and the export both show whole turns. An overlap badge needs at least 1 second of overlap covering 15% of the turn, so one "mm-hm" from someone else no longer marks the whole turn as crosstalk. Past 25 minutes of effective speech it clusters a sample and assigns the rest by cluster centre, because spectral clustering otherwise needs quadratic memory. Each model stage runs in its own process, which is what keeps peak memory under control.

The design trade-offs are recorded in [docs/design.md](docs/design.md). The most important one: without a voiceprint library, the page never shows a score like "98% this is Zhang San", because the system has nothing to compare against and a number like that would only mislead you.

## Development

The tests need the full dependency set — one of them imports torch — so the easiest place to run them is inside the built image, or in a venv installed from the Dockerfile's three requirements files. The fixtures are all synthetic audio; you don't need to download a corpus or the models.

```sh
python3 -m pytest tests -q
```

If you want to reproduce the evaluation numbers, `scripts/download-acceptance-recordings.py` downloads AISHELL-4 and AliMeeting by session, with pinned versions and checksums. Audio doesn't go into git.

## Licence

The code is Apache-2.0; see [LICENSE](LICENSE). The model weights aren't in this repository and aren't covered by that licence. CAM++ and FSMN-VAD are Apache-2.0, pyannote segmentation is MIT, and SenseVoiceSmall is under Alibaba's own FunASR Model License 1.1, whose commercial-use terms contradict themselves — I couldn't find an official clarification. Read the original yourself before using this commercially. The links and the key points are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
