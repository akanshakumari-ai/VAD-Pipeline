"""Temporary standalone Web UI for uploading multiple recordings and benchmarking VAD models.

Lives strictly inside `experiments/vad_comparison/` so removing that folder removes it completely.
"""

import argparse
import csv
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import logging
from pathlib import Path
import shutil
import sys
import tempfile
import threading
from typing import Any, Dict, List, Optional, Tuple
import webbrowser

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from interview_vad.config import PreprocessingConfig, SegmentationConfig, VADConfig
from interview_vad.exceptions import InterviewVADError
from interview_vad.logging_utils import configure_logging
from interview_vad.preprocessing import preprocessed_audio_context
from interview_vad.segmentation import build_segments_and_intervals
from interview_vad.sources import download_audio_url
from interview_vad.vad.base import BaseVAD
from interview_vad.web_ui import parse_multipart_form_data

from experiments.vad_comparison.benchmark import build_candidate_backends, run_benchmark

logger = logging.getLogger("interview_vad.experiment.ui")

_MAX_UPLOAD_BYTES = 400 * 1024 * 1024  # 400 MB

_HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>VAD Comparison Experiment — Silero vs TEN vs ISSEN</title>
  <style>
    :root {
      --bg: #0f172a;
      --panel: #1e293b;
      --panel-alt: #0b1220;
      --border: #334155;
      --text: #f1f5f9;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --accent-hover: #0ea5e9;
      --speech: #22c55e;
      --silence: #475569;
      --warn: #f59e0b;
      --ok-bg: rgba(34, 197, 94, 0.12);
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }
    .container { max-width: 1180px; margin: 0 auto; padding: 26px 20px 60px; }
    h1 { margin: 0 0 6px; font-size: 1.6rem; }
    .subtitle { color: var(--muted); margin: 0 0 20px; font-size: 0.94rem; }
    .card {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 20px;
      margin-bottom: 20px;
      overflow-x: auto;
    }
    .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
    @media (max-width: 760px) { .grid { grid-template-columns: 1fr; } }
    label { display: block; font-size: 0.85rem; font-weight: 600; margin-bottom: 6px; color: #cbd5e1; }
    .dropzone {
      border: 2px dashed var(--border);
      border-radius: 10px;
      padding: 18px;
      text-align: center;
      background: var(--panel-alt);
      cursor: pointer;
    }
    .dropzone.dragover { border-color: var(--accent); }
    .dropzone input { display: none; }
    .file-list { margin-top: 10px; font-size: 0.84rem; color: var(--muted); text-align: left; max-height: 120px; overflow-y: auto; }
    textarea, input[type="text"], input[type="number"] {
      width: 100%;
      background: var(--panel-alt);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 9px 11px;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 0.85rem;
    }
    textarea { min-height: 112px; resize: vertical; }
    .models-row { display: flex; gap: 18px; flex-wrap: wrap; margin-top: 14px; align-items: center; }
    .models-row label { display: inline-flex; align-items: center; gap: 6px; margin: 0; cursor: pointer; }
    .params { display: grid; grid-template-columns: repeat(6, 1fr); gap: 10px; margin-top: 14px; }
    @media (max-width: 900px) { .params { grid-template-columns: repeat(3, 1fr); } }
    .actions { display: flex; gap: 12px; align-items: center; margin-top: 16px; flex-wrap: wrap; }
    button {
      background: var(--accent);
      color: #082f49;
      border: none;
      border-radius: 8px;
      padding: 10px 18px;
      font-weight: 700;
      cursor: pointer;
    }
    button:hover { background: var(--accent-hover); }
    button:disabled { opacity: 0.55; cursor: not-allowed; }
    .btn-secondary {
      background: transparent;
      color: var(--text);
      border: 1px solid var(--border);
      padding: 7px 12px;
      font-size: 0.82rem;
    }
    table { width: 100%; border-collapse: collapse; font-size: 0.86rem; margin-top: 10px; }
    th, td { text-align: left; padding: 8px 9px; border-bottom: 1px solid var(--border); white-space: nowrap; }
    th { color: #cbd5e1; font-size: 0.76rem; text-transform: uppercase; letter-spacing: 0.03em; }
    .warn-box {
      background: rgba(245, 158, 11, 0.14);
      border: 1px solid var(--warn);
      color: #fde68a;
      padding: 10px 12px;
      border-radius: 8px;
      font-size: 0.86rem;
      margin-bottom: 14px;
    }
    .verdict-box {
      background: var(--ok-bg);
      border: 1px solid var(--speech);
      color: #dcfce7;
      padding: 12px 14px;
      border-radius: 10px;
      font-size: 0.9rem;
      margin-bottom: 16px;
    }
    .bar-row { display: flex; align-items: center; gap: 10px; margin: 6px 0; }
    .bar-label { width: 105px; font-size: 0.84rem; font-weight: 700; color: #cbd5e1; }
    .bar {
      flex: 1;
      display: flex;
      height: 14px;
      border-radius: 7px;
      overflow: hidden;
      background: var(--panel-alt);
      border: 1px solid var(--border);
    }
    .bar-speech { background: var(--speech); height: 100%; }
    .bar-silence { background: var(--silence); height: 100%; opacity: 0.45; }
    .status { color: var(--muted); font-size: 0.9rem; }
  </style>
</head>
<body>
  <div class="container">
    <h1>VAD Model Comparison Experiment</h1>
    <p class="subtitle">Compare <strong>Silero VAD</strong>, <strong>TEN VAD</strong>, and <strong>ISSEN VAD</strong> on speed (RTF &amp; speedup), isolated native RSS memory, probability contrast, baseline agreement, and ROC-AUC / F1.</p>

    <form id="cmp-form" class="card">
      <div class="grid">
        <div>
          <label>Upload Recordings (multiple WAV, MP3, WEBM, M4A...)</label>
          <div id="dropzone" class="dropzone">
            <div>Drop recordings here or <strong>click to browse</strong></div>
            <input id="file-input" type="file" multiple accept="audio/*,.wav,.mp3,.webm,.m4a,.ogg,.flac,.mp4" />
            <div id="file-list" class="file-list"></div>
          </div>
        </div>
        <div>
          <label for="urls-input">Or Paste Audio Links (one URL per line)</label>
          <textarea id="urls-input" placeholder="https://example.com/interview_1.mp3&#10;https://example.com/interview_2.wav"></textarea>
        </div>
      </div>

      <div class="models-row">
        <span style="font-size:0.85rem;font-weight:700;color:#cbd5e1;">Models:</span>
        <label><input type="checkbox" class="model-cb" value="silero" checked /> Silero VAD (PyTorch)</label>
        <label><input type="checkbox" class="model-cb" value="silero_onnx" checked /> Silero VAD (ONNX)</label>
        <label><input type="checkbox" class="model-cb" value="ten" checked /> TEN VAD</label>
        <label><input type="checkbox" class="model-cb" value="issen" checked /> ISSEN VAD</label>
      </div>

      <div class="params">
        <div>
          <label for="threshold">Default Thresh</label>
          <input id="threshold" type="number" step="0.05" min="0.05" max="0.95" value="0.45" />
        </div>
        <div>
          <label for="ten-threshold">TEN Thresh (opt)</label>
          <input id="ten-threshold" type="number" step="0.05" min="0.05" max="0.95" placeholder="0.45" />
        </div>
        <div>
          <label for="issen-threshold">ISSEN Thresh (opt)</label>
          <input id="issen-threshold" type="number" step="0.05" min="0.05" max="0.95" placeholder="0.45" />
        </div>
        <div>
          <label for="min-speech">Min Speech (ms)</label>
          <input id="min-speech" type="number" step="10" min="20" value="120" />
        </div>
        <div>
          <label for="min-silence">Min Silence (ms)</label>
          <input id="min-silence" type="number" step="50" min="50" value="300" />
        </div>
        <div>
          <label for="issen-onnx">ISSEN ONNX Path</label>
          <input id="issen-onnx" type="text" value="experiments/vad_comparison/models/issen-vad.onnx" />
        </div>
      </div>

      <div style="margin-top:14px;">
        <label for="annotations-input">Optional Ground-Truth Annotations JSON (enables ROC-AUC, PR-AUC, F1, Best Calibrated F1, Boundary Error)</label>
        <textarea id="annotations-input" style="min-height:68px;" placeholder='{"interview_1.mp3": [[0.96, 2.79], [3.48, 9.12]]}'></textarea>
      </div>

      <div class="actions">
        <button id="submit-btn" type="submit">Run Comparison Benchmark</button>
        <button id="clear-btn" type="button" class="btn-secondary">Clear</button>
        <span id="status" class="status"></span>
      </div>
    </form>

    <div id="results"></div>
  </div>

  <script>
    const fileInput = document.getElementById("file-input");
    const dropzone = document.getElementById("dropzone");
    const fileList = document.getElementById("file-list");
    const urlsInput = document.getElementById("urls-input");
    const form = document.getElementById("cmp-form");
    const submitBtn = document.getElementById("submit-btn");
    const clearBtn = document.getElementById("clear-btn");
    const statusEl = document.getElementById("status");
    const resultsEl = document.getElementById("results");

    let selectedFiles = [];

    function escapeHtml(str) {
      return String(str)
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;");
    }

    function renderFiles() {
      fileList.innerHTML = selectedFiles.length
        ? selectedFiles.map(f => `<div>• ${escapeHtml(f.name)} (${(f.size/1024).toFixed(1)} KB)</div>`).join("")
        : "";
    }

    dropzone.addEventListener("click", () => fileInput.click());
    fileInput.addEventListener("change", () => { selectedFiles = Array.from(fileInput.files || []); renderFiles(); });
    dropzone.addEventListener("dragover", e => { e.preventDefault(); dropzone.classList.add("dragover"); });
    dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
    dropzone.addEventListener("drop", e => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
      selectedFiles = Array.from(e.dataTransfer.files || []);
      renderFiles();
    });

    clearBtn.addEventListener("click", () => {
      selectedFiles = [];
      fileInput.value = "";
      urlsInput.value = "";
      resultsEl.innerHTML = "";
      statusEl.textContent = "";
      renderFiles();
    });

    function downloadFile(filename, content, mime) {
      const blob = new Blob([content], { type: mime });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = filename;
      a.click();
      URL.revokeObjectURL(url);
    }

    function renderComparison(data) {
      resultsEl.innerHTML = "";

      if (data.skipped && Object.keys(data.skipped).length) {
        const warn = document.createElement("div");
        warn.className = "warn-box";
        warn.innerHTML = "<strong>Skipped unavailable models:</strong><br/>" +
          Object.entries(data.skipped).map(([m, msg]) => `• <strong>${escapeHtml(m)}</strong>: ${escapeHtml(msg)}`).join("<br/>");
        resultsEl.appendChild(warn);
      }

      if (data.verdict && data.verdict.fastest_model) {
        const v = data.verdict;
        const vBox = document.createElement("div");
        vBox.className = "verdict-box";
        vBox.innerHTML = `
          <strong>Comparison Verdict</strong><br/>
          • <strong>Fastest:</strong> ${escapeHtml(v.fastest_model)} (RTF ${v.fastest_rtf}, ${v.fastest_speedup_x}x real-time)<br/>
          • <strong>Lowest Process RAM:</strong> ${escapeHtml(v.lowest_memory_model)} (${v.lowest_memory_mb} MB)<br/>
          • <strong>Accuracy / Separation:</strong> ${escapeHtml(v.accuracy_note)}
        `;
        resultsEl.appendChild(vBox);
      }

      const summaryCard = document.createElement("div");
      summaryCard.className = "card";
      const rows = Object.entries(data.summary || {}).map(([model, s]) => {
        const bestF1Cell = s.avg_best_f1 !== null && s.avg_best_f1 !== undefined
          ? `${s.avg_best_f1} (@${s.recommended_threshold})`
          : "-";
        return `
          <tr>
            <td><strong>${escapeHtml(model)}</strong></td>
            <td>${s.threshold_used}</td>
            <td>${s.overall_rtf.toFixed(5)} (${s.speedup_x}x)</td>
            <td>${s.native_rss_mb !== null ? s.native_rss_mb + " MB" : "-"}</td>
            <td>${s.avg_prob_contrast ?? "-"}</td>
            <td>${s.avg_agreement_vs_silero_f1 ?? "-"}</td>
            <td>${s.avg_roc_auc ?? "-"}</td>
            <td>${s.avg_pr_auc ?? "-"}</td>
            <td>${s.avg_f1 ?? "-"}</td>
            <td>${bestF1Cell}</td>
            <td>${s.avg_boundary_error_ms !== null ? s.avg_boundary_error_ms + " ms" : "-"}</td>
          </tr>
        `;
      }).join("");

      summaryCard.innerHTML = `
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;">
          <h2 style="margin:0;font-size:1.15rem;">Overall Benchmark Summary</h2>
          <div style="display:flex;gap:8px;">
            <button type="button" class="btn-secondary" id="dl-json">Download JSON</button>
            <button type="button" class="btn-secondary" id="dl-csv">Download CSV</button>
          </div>
        </div>
        <table>
          <thead>
            <tr>
              <th>Model</th><th>Thresh</th><th>RTF (Speedup)</th><th>Native RSS</th>
              <th>Prob Contrast</th><th>Silero Agree</th><th>ROC-AUC</th><th>PR-AUC</th>
              <th>F1</th><th>Best F1</th><th>BndErr</th>
            </tr>
          </thead>
          <tbody>${rows}</tbody>
        </table>
      `;
      resultsEl.appendChild(summaryCard);

      document.getElementById("dl-json").addEventListener("click", () => {
        downloadFile("vad_comparison.json", JSON.stringify(data, null, 2), "application/json");
      });
      document.getElementById("dl-csv").addEventListener("click", () => {
        downloadFile("vad_comparison.csv", data.csv_text || "", "text/csv");
      });

      const byFile = {};
      (data.runs || []).forEach(r => {
        if (!byFile[r.file]) byFile[r.file] = [];
        byFile[r.file].push(r);
      });

      Object.entries(byFile).forEach(([fileName, modelRuns]) => {
        const card = document.createElement("div");
        card.className = "card";
        const timelineBars = (data.timelines && data.timelines[fileName]) ? Object.entries(data.timelines[fileName]).map(([m, segs]) => {
          const total = Math.max(modelRuns[0].duration_s, 0.001);
          const spans = segs.map(seg => {
            const pct = Math.max(0.4, (seg.duration_s / total) * 100);
            const cls = seg.kind === "speech" ? "bar-speech" : "bar-silence";
            return `<div class="${cls}" style="width:${pct}%" title="${seg.start_s.toFixed(2)}-${seg.end_s.toFixed(2)}s ${seg.label}"></div>`;
          }).join("");
          return `<div class="bar-row"><span class="bar-label">${escapeHtml(m)}</span><div class="bar">${spans}</div></div>`;
        }).join("") : "";

        const runRows = modelRuns.map(r => `
          <tr>
            <td><strong>${escapeHtml(r.model)}</strong></td>
            <td>${r.processing_time_s}s (${r.speedup_x}x)</td>
            <td>${r.cpu_time_s}s</td>
            <td>${r.speech_segments}</td>
            <td>${r.speech_duration_s}s (${r.speech_percentage}%)</td>
            <td>${r.longest_pause_s}s</td>
            <td>${r.prob_contrast ?? "-"}</td>
            <td>${r.agreement_vs_silero_f1 ?? "-"}</td>
            <td>${r.roc_auc ?? "-"}</td>
            <td>${r.f1 ?? "-"}</td>
          </tr>
        `).join("");

        card.innerHTML = `
          <h3 style="margin:0 0 10px;font-size:1rem;">${escapeHtml(fileName)} (${modelRuns[0].duration_s}s)</h3>
          ${timelineBars}
          <table>
            <thead>
              <tr><th>Model</th><th>Time (Speedup)</th><th>CPU</th><th>Segments</th><th>Speech</th><th>Longest Pause</th><th>Contrast</th><th>Silero Agree</th><th>ROC-AUC</th><th>F1</th></tr>
            </thead>
            <tbody>${runRows}</tbody>
          </table>
        `;
        resultsEl.appendChild(card);
      });
    }

    form.addEventListener("submit", async e => {
      e.preventDefault();
      const models = Array.from(document.querySelectorAll(".model-cb:checked")).map(cb => cb.value);
      if (!models.length) {
        statusEl.textContent = "Select at least one VAD model.";
        return;
      }
      if (!selectedFiles.length && !urlsInput.value.trim()) {
        statusEl.textContent = "Upload at least one audio file or paste a URL.";
        return;
      }

      const fd = new FormData();
      selectedFiles.forEach(f => fd.append("files", f, f.name));
      fd.append("urls", urlsInput.value.trim());
      fd.append("models", models.join(","));
      fd.append("threshold", document.getElementById("threshold").value);
      fd.append("ten_threshold", document.getElementById("ten-threshold").value.trim());
      fd.append("issen_threshold", document.getElementById("issen-threshold").value.trim());
      fd.append("min_speech_duration_ms", document.getElementById("min-speech").value);
      fd.append("min_silence_duration_ms", document.getElementById("min-silence").value);
      fd.append("issen_onnx", document.getElementById("issen-onnx").value.trim());
      fd.append("annotations", document.getElementById("annotations-input").value.trim());

      submitBtn.disabled = true;
      statusEl.textContent = "Running benchmark across selected models...";
      try {
        const resp = await fetch("/api/compare", { method: "POST", body: fd });
        const payload = await resp.json();
        if (!resp.ok) throw new Error(payload.error || "Comparison failed");
        renderComparison(payload);
        statusEl.textContent = "Benchmark complete.";
      } catch (err) {
        statusEl.textContent = `Error: ${err.message}`;
      } finally {
        submitBtn.disabled = false;
      }
    });
  </script>
</body>
</html>
"""


class ComparisonServerState:
    """Caches loaded comparison backends and isolated RSS profiles across browser runs."""

    def __init__(self, custom_backends: Optional[Dict[str, BaseVAD]] = None) -> None:
        self._lock = threading.Lock()
        self._custom_backends = custom_backends
        self._cached_backends: Dict[str, BaseVAD] = {}
        self._cached_profiles: Dict[str, Dict[str, Any]] = {}

    def resolve_backends(
        self,
        selected: List[str],
        issen_onnx: Optional[str],
    ) -> Tuple[Dict[str, BaseVAD], Dict[str, Dict[str, Any]], Dict[str, str]]:
        if self._custom_backends is not None:
            chosen = {k: v for k, v in self._custom_backends.items() if k in selected}
            profiles = {k: {"model_load_time_s": 0.0, "native_rss_mb": None} for k in chosen}
            skipped = {k: "Not provided" for k in selected if k not in chosen}
            return chosen, profiles, skipped

        missing = [m for m in selected if m not in self._cached_backends]
        if missing:
            loaded, profs = build_candidate_backends(missing, issen_onnx=issen_onnx)
            self._cached_backends.update(loaded)
            self._cached_profiles.update(profs)

        chosen = {m: self._cached_backends[m] for m in selected if m in self._cached_backends}
        profiles = {m: self._cached_profiles[m] for m in chosen if m in self._cached_profiles}
        skipped: Dict[str, str] = {}
        for name in selected:
            if name not in chosen:
                if name == "ten":
                    skipped[name] = "Install with: .venv/bin/pip install ten-vad"
                elif name == "issen":
                    skipped[name] = (
                        "Download issen-vad.onnx from https://huggingface.co/isseninc/issen-vad"
                    )
                else:
                    skipped[name] = "Unavailable"
        return chosen, profiles, skipped


class ComparisonRequestHandler(BaseHTTPRequestHandler):
    """HTTP handler serving the comparison UI and `/api/compare` endpoint."""

    def __init__(self, *args, state: ComparisonServerState, **kwargs) -> None:
        self.state = state
        super().__init__(*args, **kwargs)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        logger.info("%s - %s", self.address_string(), format % args)

    def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
        raw = json.dumps(payload, allow_nan=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:  # noqa: N802
        if self.path not in ("/", "/index.html"):
            self._send_json(404, {"error": "Not found"})
            return
        body = _HTML_PAGE.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/api/compare":
            self._send_json(404, {"error": "Not found"})
            return

        content_type = self.headers.get("Content-Type", "")
        if "multipart/form-data" not in content_type.lower():
            self._send_json(400, {"error": "Content-Type must be multipart/form-data."})
            return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(400, {"error": "Invalid Content-Length header."})
            return

        if content_length <= 0 or content_length > _MAX_UPLOAD_BYTES:
            self._send_json(400, {"error": "Invalid request size."})
            return

        body = self.rfile.read(content_length)
        try:
            uploaded_files, fields = parse_multipart_form_data(content_type, body)
            models = [m.strip().lower() for m in fields.get("models", "silero").split(",") if m.strip()]
            default_thresh = float(fields.get("threshold", "0.45"))
            vad_cfg = VADConfig(
                threshold=default_thresh,
                min_speech_duration_ms=int(fields.get("min_speech_duration_ms", "120")),
                min_silence_duration_ms=int(fields.get("min_silence_duration_ms", "300")),
            )
            model_thresholds: Dict[str, float] = {}
            if fields.get("ten_threshold", "").strip():
                model_thresholds["ten"] = float(fields["ten_threshold"])
            if fields.get("issen_threshold", "").strip():
                model_thresholds["issen"] = float(fields["issen_threshold"])

            issen_onnx = fields.get("issen_onnx") or None
            ann_raw = (fields.get("annotations") or "").strip()
            annotations: Dict[str, List[Tuple[float, float]]] = {}
            if ann_raw:
                parsed_ann = json.loads(ann_raw)
                for k, v in parsed_ann.items():
                    annotations[k] = [
                        (float(item["start_s"]), float(item["end_s"]))
                        if isinstance(item, dict)
                        else (float(item[0]), float(item[1]))
                        for item in v
                    ]
        except (ValueError, json.JSONDecodeError, KeyError, TypeError) as exc:
            self._send_json(400, {"error": f"Invalid parameters or annotations JSON: {exc}"})
            return

        raw_urls = [u.strip() for u in (fields.get("urls") or "").splitlines() if u.strip()]
        if not uploaded_files and not raw_urls:
            self._send_json(400, {"error": "No audio files or URLs provided."})
            return

        temp_dir = Path(tempfile.mkdtemp(prefix="vad_cmp_ui_"))
        audio_paths: List[Path] = []
        skipped_inputs: Dict[str, str] = {}

        try:
            for idx, (filename, content) in enumerate(uploaded_files, start=1):
                target = temp_dir / f"{idx:02d}_{filename}"
                target.write_bytes(content)
                if filename in annotations:
                    annotations[target.name] = annotations[filename]
                audio_paths.append(target)

            for idx, url in enumerate(raw_urls, start=1):
                try:
                    dl_path = download_audio_url(url, temp_dir / f"url_{idx}")
                    if url in annotations:
                        annotations[dl_path.name] = annotations[url]
                    audio_paths.append(dl_path)
                except InterviewVADError as exc:
                    skipped_inputs[url] = str(exc)

            if not audio_paths:
                self._send_json(400, {"error": f"All inputs failed: {skipped_inputs}"})
                return

            with self.state._lock:
                backends, profiles, skipped_models = self.state.resolve_backends(
                    models, issen_onnx
                )
                if not backends:
                    self._send_json(
                        400,
                        {"error": f"No selected models could be loaded: {skipped_models}"},
                    )
                    return

                report = run_benchmark(
                    audio_files=audio_paths,
                    backends=backends,
                    vad_config=vad_cfg,
                    seg_config=SegmentationConfig(),
                    annotations=annotations,
                    model_profiles=profiles,
                    model_thresholds=model_thresholds,
                    include_timelines=True,
                )

            csv_buf = io.StringIO()
            if report["runs"]:
                writer = csv.DictWriter(csv_buf, fieldnames=list(report["runs"][0].keys()))
                writer.writeheader()
                writer.writerows(report["runs"])

            skipped_all = {**skipped_models, **skipped_inputs}
            self._send_json(
                200,
                {
                    **report,
                    "skipped": skipped_all,
                    "csv_text": csv_buf.getvalue(),
                },
            )
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="vad-comparison-ui",
        description="Launch a temporary local UI to upload recordings and benchmark Silero/TEN/ISSEN VAD.",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8010)
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args(argv)

    configure_logging(level="INFO")
    state = ComparisonServerState()
    handler = partial(ComparisonRequestHandler, state=state)
    server = ThreadingHTTPServer((args.host, args.port), handler)
    url = f"http://{args.host}:{server.server_address[1]}"
    logger.info("VAD Comparison UI running at %s (Ctrl+C to stop)", url)
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Shutting down VAD Comparison UI")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
