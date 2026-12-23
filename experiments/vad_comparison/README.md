# Temporary VAD Comparison Experiment (Silero vs. TEN VAD vs. ISSEN VAD)

This folder is completely isolated from `src/interview_vad/`. You can test **TEN VAD** and **ISSEN VAD** alongside **Silero VAD**, and if you decide not to keep them, remove this entire directory without affecting the main pipeline:

```bash
rm -rf experiments/vad_comparison
```

## 1. Optional Model Setup

- **Silero VAD** (`silero`, `silero_onnx`): already installed in `.venv`.
- **TEN VAD** (`ten`):
  ```bash
  .venv/bin/pip install ten-vad
  ```
- **ISSEN VAD** (`issen`):
  Download `issen-vad.onnx` and `issen_vad.py` from Hugging Face (`https://huggingface.co/isseninc/issen-vad`):
  ```bash
  mkdir -p experiments/vad_comparison/models
  curl -fL -o experiments/vad_comparison/models/issen-vad.onnx https://huggingface.co/isseninc/issen-vad/resolve/main/issen-vad.onnx
  curl -fL -o experiments/vad_comparison/models/issen_vad.py https://huggingface.co/isseninc/issen-vad/resolve/main/issen_vad.py
  ```

## 2. Run the Comparison

### Option A — Upload Recordings in the Browser UI (Multiple Files + URLs)

```bash
.venv/bin/python experiments/vad_comparison/ui.py --open
```

Opens `http://127.0.0.1:8010`, where you can upload 5–10 recordings (and/or paste links), select `Silero` / `TEN` / `ISSEN`, optionally paste ground-truth annotations JSON, and download `.json` / `.csv` benchmark reports.

### Option B — Run from the Terminal

Put 5–10 test interview recordings in a folder (e.g., `recordings/`) and run:

```bash
.venv/bin/python experiments/vad_comparison/benchmark.py \
  recordings/ \
  --models silero silero_onnx ten issen \
  --issen-onnx experiments/vad_comparison/models/issen-vad.onnx \
  --output-json reports/comparison.json \
  --output-csv reports/comparison.csv
```

Any model that is not installed yet is automatically skipped with a warning, so you can run `silero` vs. `ten` immediately even before downloading `issen-vad.onnx`.

## 3. Optional Precision / Recall / F1 Evaluation

Create an `annotations.json` file with your manually labeled `[start_s, end_s]` speech intervals:

```json
{
  "interview_1.mp3": [[0.96, 2.79], [3.48, 9.12], [9.53, 12.52]],
  "interview_2.wav": [[1.20, 5.40], [7.10, 14.00]]
}
```

Then pass `--annotations annotations.json` to compute Precision, Recall, F1, false positive seconds, missed speech seconds, and mean boundary error (ms) alongside RTF and traced peak RAM.

## 4. Run Experiment Unit Tests

```bash
.venv/bin/pytest experiments/vad_comparison/test_comparison.py -v
```

