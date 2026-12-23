# Standalone Interview VAD Pipeline (Silero VAD)

A modular, standalone Python pipeline for analyzing uploaded interview recordings using the official **Silero VAD** model. It handles audio preprocessing (via FFmpeg), voice activity detection, pause/silence analysis, interview analytics, and structured JSON export.

## Folder Structure

```text
VAD/
├── pyproject.toml
├── requirements.txt
├── README.md
├── src/
│   └── interview_vad/
│       ├── __init__.py
│       ├── __main__.py
│       ├── analytics.py        # Interview speech/pause/silence analytics
│       ├── cli.py              # Command-line interface
│       ├── config.py           # Preprocessing, VAD, segmentation & analytics configs
│       ├── exceptions.py       # Clear domain-specific error hierarchy
│       ├── logging_utils.py    # Configurable console & file logging
│       ├── models.py           # Structured dataclasses & JSON schema serialization
│       ├── pipeline.py         # End-to-end orchestrator (single model load)
│       ├── preprocessing.py    # Validation & FFmpeg normalization (16 kHz mono WAV)
│       ├── segmentation.py     # Gap merging, long pause & confirmed silence analysis
│       └── vad/
│           ├── __init__.py
│           ├── base.py         # Abstract BaseVAD & backend registry
│           └── silero.py       # Official Silero VAD backend + streamed long-audio support
└── tests/
    ├── audio_fixtures.py
    ├── test_analytics_and_pipeline.py
    ├── test_integration_real.py
    ├── test_preprocessing.py
    └── test_vad_and_segmentation.py
```

## Workflow

1. **Preprocessing (`preprocessing.py`)**
   - Validates file existence, readability, size, format, and audio stream metadata.
   - Preserves the original file untouched.
   - Skips conversion if the input is already a valid 16 kHz mono 16-bit PCM WAV; otherwise converts WAV, MP3, WEBM, M4A, OGG, FLAC, etc. to a temporary 16 kHz mono WAV via FFmpeg and cleans up temporary files automatically.
2. **VAD Inference (`vad/silero.py`)**
   - Loads the official `silero-vad` model (`load_silero_vad`) **once** and reuses it across recordings.
   - Streams audio in bounded chunks (`chunk_duration_s`) so multi-hour recordings run in constant memory while collecting per-frame speech probabilities.
   - Configured by default (`min_speech_duration_ms=120`, `speech_pad_ms=100`, `threshold=0.45`) to preserve short interview responses such as `"Yes"`, `"No"`, and `"Okay"`.
3. **Speech & Silence Analysis (`segmentation.py`)**
   - Merges micro-gaps (`merge_gap_ms`) to prevent unnecessary fragmentation, clamps boundaries, and extracts speech segments with `start_s`, `end_s`, `duration_s`, probabilities, and `rms_dbfs`.
   - Computes non-speech intervals across leading, inter-speech, and trailing gaps.
   - Marks long inter-speech pauses (`is_long_pause`) and distinguishes **detected non-speech** (`non_speech_audio`, e.g., background noise, breathing, music) from **confirmed silence** (`confirmed_silence`, verified by both RMS dBFS and low speech probability).
4. **Interview Analytics & JSON Output (`analytics.py`, `pipeline.py`)**
   - Computes total/speech/non-speech/confirmed-silence durations and percentages, segment/interval counts, average/min/max speech segment durations, longest pause, and speech segments per minute.
   - Writes structured UTF-8 JSON containing `metadata`, `vad_config`, `speech_segments`, `non_speech_intervals`, and `analytics`.

## Quick Start with Docker Compose

Run the full Interview VAD web UI (with FFmpeg, CPU-only PyTorch, ONNX Runtime, non-root user, health checks, and persistent model cache) using a single command:

```bash
# Build and start in the foreground
docker compose up --build

# Or start in the background
docker compose up -d --build
```

Open `http://localhost:8000` in your browser. Health status is available at `http://localhost:8000/health`.

To stop and remove the container and network:

```bash
docker compose down
```

(Add `-v` to also remove the named model cache volume.)

### Optional Configuration

Copy `.env.example` to `.env` to customize settings such as `HOST_PORT`, `LOG_LEVEL`, or optional Whisper transcription:

```bash
cp .env.example .env
# Edit INSTALL_WHISPER=true to bundle faster-whisper, then rebuild:
docker compose up --build
```

### Run the CLI via Docker

Place audio files in `./uploads` and save reports to `./reports`:

```bash
docker compose run --rm vad-pipeline \
  interview-vad /app/data/uploads/interview.mp3 -o /app/data/reports/interview_vad.json --timeline
```

## Setup Instructions

### 1. System Dependency: FFmpeg

Install FFmpeg so non-WAV formats (MP3, WEBM, M4A, etc.), stereo tracks, and non-16 kHz recordings can be decoded and normalized:

```bash
# macOS (Homebrew)
brew install ffmpeg

# Ubuntu / Debian
sudo apt update && sudo apt install -y ffmpeg
```

### 2. Python Virtual Environment & Packages

Python 3.9+ is required (3.10–3.12 recommended).

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
pip install -e .
```

## Running the Pipeline

### Local Upload & Link Web UI (Multiple Files + URLs)

Launch the local web interface to drag-and-drop multiple audio files and/or paste multiple direct audio links and inspect chronological `speech detected` / `no speech detected` timeline reports:

```bash
PYTHONPATH=src python -m interview_vad.web_ui --open
```

Or after `pip install -e .`:

```bash
interview-vad-ui --open
```

### Command Line

```bash
python -m interview_vad path/to/interview.mp3 -o reports/interview_vad.json --timeline
```

To also transcribe the spoken words inside each detected VAD interval (optional, requires `pip install faster-whisper`):

```bash
python -m interview_vad path/to/interview.mp3 --timeline --transcribe --whisper-model base
```

Useful tuning flags:

```bash
python -m interview_vad recording.webm \
  --threshold 0.45 \
  --min-speech-ms 120 \
  --min-silence-ms 300 \
  --speech-pad-ms 100 \
  --merge-gap-ms 250 \
  --long-pause-s 1.5 \
  --silence-rms-dbfs -45.0 \
  --log-level INFO \
  --output reports/recording_vad.json
```

Add `--onnx` to run Silero VAD via ONNX Runtime instead of PyTorch JIT.

### Python API

```python
from interview_vad import InterviewVADPipeline, PipelineConfig, VADConfig

config = PipelineConfig(
    vad=VADConfig(
        threshold=0.45,
        min_speech_duration_ms=120,  # preserves "Yes", "No", "Okay"
        min_silence_duration_ms=300,
        speech_pad_ms=100,
    )
)

pipeline = InterviewVADPipeline(config=config)  # loads Silero VAD once
result = pipeline.analyze("interview.webm", output_json_path="output/interview_vad.json")
print(result.analytics)
```

## Running Tests

Run the unit test suite (including synthetic audio tests for short/quiet speech, long pauses, background noise, breathing, music, overlapping speakers, varied pitch/volume, stereo/sample-rate conversion, corrupted files, and streamed long recordings):

```bash
python3 -m unittest discover -s tests -v
```

If `pytest` is installed, you can also run:

```bash
pytest -v
```

`tests/test_integration_real.py` automatically runs end-to-end checks against the real `silero-vad` model and `ffmpeg` binary when they are installed in your environment.

