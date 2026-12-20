# Third-party notices

The code in this repository is Apache-2.0 (see [LICENSE](LICENSE)). Model weights are not in this repository and are not covered by that licence. `scripts/download-models.py` fetches them from their upstream homes for your own use, and each model keeps its own terms.

## Models

### SenseVoiceSmall — speech recognition

- From FunAudioLLM (Alibaba): https://huggingface.co/FunAudioLLM/SenseVoiceSmall
- Licence: FunASR Model Open Source License 1.1, a custom licence rather than an OSI one. https://github.com/modelscope/FunASR/blob/main/MODEL_LICENSE
- Read it before commercial use. Section 2.1 and section 3 pull in different directions on whether commercial use is allowed, and I could not find an official clarification. The licence also requires attribution, keeping the model name, and contains a non-disparagement clause and a right to revise the terms unilaterally.

### CAM++ — speaker embeddings

- From 3D-Speaker: https://github.com/modelscope/3D-Speaker (weights via https://huggingface.co/funasr/campplus)
- Licence: Apache-2.0. Commercial use and redistribution are fine.

### FSMN-VAD — voice activity detection

- From FunASR: https://huggingface.co/funasr/fsmn-vad
- Licence: Apache-2.0, per the model card. Keep the attribution and the model name and there is nothing to argue about.

### pyannote segmentation-3.0 (ONNX) — overlap detection

- Original model by the pyannote team (CNRS and contributors): https://huggingface.co/pyannote/segmentation-3.0/blob/main/README.md
- This project uses the ONNX conversion: https://huggingface.co/onnx-community/pyannote-segmentation-3.0/blob/main/README.md
- Licence: MIT. The form on the official repository only collects contact details; the model itself is MIT.

## Runtime components

The image is built on your machine, so this project does not redistribute any of these. The main ones:

| Component | Licence | How it's used |
|---|---|---|
| FunASR, ModelScope | Apache-2.0 | Model loading and clustering |
| PyTorch / torchaudio (CPU) | BSD-3-Clause | Inference |
| ONNX Runtime | MIT | Segmentation model |
| Flask, Werkzeug, gunicorn | BSD-3-Clause / MIT | Web service |
| NumPy, SciPy, scikit-learn, soundfile | BSD / MIT | Audio and clustering math |
| FFmpeg | GPL build in Ubuntu | Called as a command-line subprocess for decoding and denoising; see https://ffmpeg.org/legal.html |
| libsndfile | LGPL-2.1 | Dynamically linked, unmodified |
| Ubuntu 24.04 base | Various | Container base |

One boundary worth stating: the lock files carry roughly 85 transitive dependencies, and I checked the main components and the copyleft candidates rather than generating a full SBOM. If you ever publish a pre-built image of this, you become a redistributor of FFmpeg and the Ubuntu base packages, and you should generate that inventory inside the image first.

## Evaluation corpora

No audio or annotations are in this repository. The numbers in the README come from AISHELL-4 (OpenSLR SLR111, CC BY-SA 4.0, https://www.openslr.org/111/). AliMeeting (SLR119, also CC BY-SA 4.0, https://www.openslr.org/119/) was used during development tuning. Measurement numbers with attribution are fine; the corpora themselves stay with their publishers, and `scripts/download-acceptance-recordings.py` fetches them from upstream if you want to reproduce the evaluation.
