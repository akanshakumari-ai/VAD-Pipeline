"""Simple local web UI for uploading multiple audio files/URLs and viewing timeline reports."""

import argparse
from collections import OrderedDict
from email.parser import BytesParser
from email.policy import default as email_default
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import mimetypes
from pathlib import Path
import shutil
import signal
import sys
import tempfile
import threading
from typing import Any, Dict, List, Optional, Tuple
import uuid
import webbrowser

from interview_vad.config import (
    PipelineConfig,
    SegmentationConfig,
    TranscriptionConfig,
    VADConfig,
)
from interview_vad.exceptions import InterviewVADError, TranscriptionError
from interview_vad.logging_utils import configure_logging
from interview_vad.pipeline import InterviewVADPipeline
from interview_vad.reporter import (
    build_timeline_entries,
    format_text_report,
    format_timeline_lines,
)
from interview_vad.sources import download_audio_url

logger = logging.getLogger("interview_vad.web_ui")

_MAX_UPLOAD_BYTES = 300 * 1024 * 1024  # 300 MB per request

_HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Interview VAD — Upload & Timeline Report</title>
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
      --speech-bg: rgba(34, 197, 94, 0.14);
      --silence: #64748b;
      --silence-bg: rgba(100, 116, 139, 0.16);
      --pause: #f59e0b;
      --error: #ef4444;
      --error-bg: rgba(239, 68, 68, 0.14);
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }
    .container {
      max-width: 980px;
      margin: 0 auto;
      padding: 28px 20px 60px;
    }
    h1 { margin: 0 0 6px; font-size: 1.65rem; }
    .subtitle { color: var(--muted); margin: 0 0 22px; font-size: 0.95rem; }
    .card {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 20px;
      margin-bottom: 20px;
    }
    .grid {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 16px;
    }
    @media (max-width: 760px) { .grid { grid-template-columns: 1fr; } }
    label {
      display: block;
      font-size: 0.85rem;
      font-weight: 600;
      margin-bottom: 6px;
      color: #cbd5e1;
    }
    .dropzone {
      border: 2px dashed var(--border);
      border-radius: 10px;
      padding: 18px;
      text-align: center;
      background: var(--panel-alt);
      cursor: pointer;
      transition: border-color 0.15s;
    }
    .dropzone.dragover { border-color: var(--accent); }
    .dropzone input { display: none; }
    .file-list {
      margin-top: 10px;
      font-size: 0.84rem;
      color: var(--muted);
      text-align: left;
      max-height: 110px;
      overflow-y: auto;
    }
    textarea, input[type="number"] {
      width: 100%;
      background: var(--panel-alt);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px 12px;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 0.86rem;
    }
    textarea { min-height: 116px; resize: vertical; }
    .params {
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 12px;
      margin-top: 16px;
    }
    @media (max-width: 760px) { .params { grid-template-columns: repeat(2, 1fr); } }
    .actions {
      display: flex;
      align-items: center;
      gap: 12px;
      margin-top: 18px;
    }
    button {
      background: var(--accent);
      color: #082f49;
      border: none;
      border-radius: 8px;
      padding: 10px 18px;
      font-weight: 700;
      font-size: 0.92rem;
      cursor: pointer;
    }
    button:hover { background: var(--accent-hover); }
    button:disabled { opacity: 0.55; cursor: not-allowed; }
    .btn-secondary {
      background: transparent;
      color: var(--text);
      border: 1px solid var(--border);
      padding: 6px 12px;
      font-size: 0.8rem;
      font-weight: 600;
    }
    .btn-secondary:hover { background: rgba(255, 255, 255, 0.06); }
    .status { color: var(--muted); font-size: 0.9rem; }
    .result-header {
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      gap: 12px;
      flex-wrap: wrap;
      margin-bottom: 12px;
    }
    .result-title { font-size: 1.05rem; font-weight: 700; word-break: break-all; }
    .badges {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-bottom: 14px;
    }
    .badge {
      background: var(--panel-alt);
      border: 1px solid var(--border);
      border-radius: 999px;
      padding: 4px 10px;
      font-size: 0.8rem;
      color: #e2e8f0;
    }
    .bar {
      display: flex;
      width: 100%;
      height: 14px;
      border-radius: 7px;
      overflow: hidden;
      background: var(--panel-alt);
      border: 1px solid var(--border);
      margin-bottom: 14px;
    }
    .bar-seg-speech { background: var(--speech); height: 100%; }
    .bar-seg-silence { background: var(--silence); height: 100%; opacity: 0.55; }
    .bar-seg-pause { background: var(--pause); height: 100%; opacity: 0.85; }
    .timeline {
      background: var(--panel-alt);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 12px;
      max-height: 360px;
      overflow-y: auto;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 0.85rem;
    }
    .tl-row {
      display: flex;
      gap: 10px;
      padding: 5px 8px;
      border-radius: 6px;
      margin-bottom: 4px;
      align-items: baseline;
    }
    .tl-speech { background: var(--speech-bg); }
    .tl-silence { background: var(--silence-bg); color: #cbd5e1; }
    .tl-time { min-width: 118px; font-weight: 700; color: #f8fafc; }
    .tl-label { font-weight: 700; }
    .tl-speech .tl-label { color: #86efac; }
    .tl-silence .tl-label { color: #94a3b8; }
    .tl-transcript { color: #f8fafc; font-style: italic; }
    .tl-meta { color: var(--muted); font-size: 0.8rem; }
    .play-btn {
      background: rgba(56, 189, 248, 0.16);
      color: var(--accent);
      border: 1px solid rgba(56, 189, 248, 0.35);
      border-radius: 6px;
      padding: 2px 8px;
      font-size: 0.76rem;
      font-weight: 700;
      cursor: pointer;
    }
    .play-btn:hover { background: rgba(56, 189, 248, 0.28); }
    .warn-box {
      background: rgba(245, 158, 11, 0.14);
      border: 1px solid var(--pause);
      color: #fde68a;
      padding: 10px 12px;
      border-radius: 8px;
      font-size: 0.85rem;
      margin-bottom: 12px;
    }
    .checkbox-row {
      display: flex;
      align-items: center;
      gap: 14px;
      flex-wrap: wrap;
      margin-top: 14px;
      font-size: 0.88rem;
      color: #cbd5e1;
    }
    .checkbox-row label {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      margin: 0;
      cursor: pointer;
    }
    select {
      background: var(--panel-alt);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 5px 8px;
      font-size: 0.85rem;
    }
    audio { width: 100%; height: 34px; margin-bottom: 12px; }
    .error-box {
      background: var(--error-bg);
      border: 1px solid var(--error);
      color: #fecaca;
      padding: 12px 14px;
      border-radius: 8px;
      font-size: 0.9rem;
    }
  </style>
</head>
<body>
  <div class="container">
    <h1>Interview VAD Pipeline</h1>
    <p class="subtitle">Upload one or more audio recordings and/or paste direct audio links to generate speech &amp; silence timeline reports using Silero VAD.</p>

    <form id="vad-form" class="card">
      <div class="grid">
        <div>
          <label>Upload Audio Files (WAV, MP3, WEBM, M4A, OGG, FLAC...)</label>
          <div id="dropzone" class="dropzone">
            <div>Drop files here or <strong>click to browse</strong></div>
            <div style="font-size:0.8rem;color:var(--muted);margin-top:4px;">Multiple files supported</div>
            <input id="file-input" type="file" multiple accept="audio/*,.wav,.mp3,.webm,.m4a,.ogg,.flac,.aac,.opus,.mp4" />
            <div id="file-list" class="file-list"></div>
          </div>
        </div>
        <div>
          <label for="urls-input">Paste Audio Links (one URL per line)</label>
          <textarea id="urls-input" placeholder="https://example.com/interview_1.mp3&#10;https://example.com/interview_2.wav"></textarea>
        </div>
      </div>

      <div class="params" style="grid-template-columns: repeat(5, 1fr);">
        <div>
          <label for="threshold">Threshold (0-1)</label>
          <input id="threshold" type="number" step="0.05" min="0.05" max="0.95" value="0.45" />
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
          <label for="long-pause">Long Pause (s)</label>
          <input id="long-pause" type="number" step="0.1" min="0.2" value="1.5" />
        </div>
        <div>
          <label for="min-speech-dbfs">Min Speech (dBFS)</label>
          <input id="min-speech-dbfs" type="number" step="1" max="0" min="-90" value="-50" />
        </div>
      </div>

      <div class="checkbox-row">
        <label>
          <input id="transcribe-toggle" type="checkbox" />
          Transcribe spoken text per interval (local Whisper)
        </label>
        <label style="font-weight:500;">
          Model:
          <select id="whisper-model">
            <option value="tiny">tiny (fastest)</option>
            <option value="base" selected>base (recommended)</option>
            <option value="small">small (more accurate)</option>
          </select>
        </label>
      </div>

      <div class="actions">
        <button id="submit-btn" type="submit">Analyze Recordings</button>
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
    const form = document.getElementById("vad-form");
    const submitBtn = document.getElementById("submit-btn");
    const clearBtn = document.getElementById("clear-btn");
    const statusEl = document.getElementById("status");
    const resultsEl = document.getElementById("results");

    let selectedFiles = [];

    function renderSelectedFiles() {
      if (!selectedFiles.length) {
        fileList.innerHTML = "";
        return;
      }
      fileList.innerHTML = selectedFiles
        .map(f => `<div>• ${escapeHtml(f.name)} (${(f.size / 1024).toFixed(1)} KB)</div>`)
        .join("");
    }

    function escapeHtml(str) {
      return String(str)
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;");
    }

    dropzone.addEventListener("click", () => fileInput.click());
    fileInput.addEventListener("change", () => {
      selectedFiles = Array.from(fileInput.files || []);
      renderSelectedFiles();
    });

    dropzone.addEventListener("dragover", e => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    });
    dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
    dropzone.addEventListener("drop", e => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
      selectedFiles = Array.from(e.dataTransfer.files || []);
      renderSelectedFiles();
    });

    clearBtn.addEventListener("click", () => {
      selectedFiles = [];
      fileInput.value = "";
      urlsInput.value = "";
      resultsEl.innerHTML = "";
      statusEl.textContent = "";
      renderSelectedFiles();
    });

    function downloadText(filename, content, mime) {
      const blob = new Blob([content], { type: mime });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = filename;
      a.click();
      URL.revokeObjectURL(url);
    }

    function renderResults(items) {
      resultsEl.innerHTML = "";
      items.forEach((item, idx) => {
        const card = document.createElement("div");
        card.className = "card";

        if (item.status !== "ok") {
          card.innerHTML = `
            <div class="result-title">${escapeHtml(item.source)}</div>
            <div class="error-box" style="margin-top:10px;">${escapeHtml(item.error)}</div>
          `;
          resultsEl.appendChild(card);
          return;
        }

        const ana = item.report.analytics;
        const total = Math.max(ana.total_duration_s, 0.001);
        const barHtml = item.timeline.map(seg => {
          const pct = Math.max(0.4, (seg.duration_s / total) * 100);
          const cls = seg.kind === "speech"
            ? "bar-seg-speech"
            : (seg.is_long_pause ? "bar-seg-pause" : "bar-seg-silence");
          const title = `${seg.start_s.toFixed(2)}-${seg.end_s.toFixed(2)}s: ${seg.label} (${seg.details})`;
          return `<div class="${cls}" style="width:${pct}%" title="${escapeHtml(title)}"></div>`;
        }).join("");

        const rowsHtml = item.timeline.map((seg, rIdx) => {
          const cls = seg.kind === "speech" ? "tl-speech" : "tl-silence";
          const labelText = seg.kind === "speech" ? "speech detected" : "no speech detected";
          const transcriptHtml = seg.transcript
            ? `<span class="tl-transcript">"${escapeHtml(seg.transcript)}"</span>`
            : "";
          return `
            <div class="tl-row ${cls}">
              <button type="button" class="play-btn" data-card="${idx}" data-start="${seg.start_s}" data-end="${seg.end_s}" id="play-${idx}-${rIdx}">&#9654;</button>
              <span class="tl-time">${seg.start_s.toFixed(2)} - ${seg.end_s.toFixed(2)}s</span>
              <span class="tl-label">${labelText}</span>
              ${transcriptHtml}
              <span class="tl-meta">(${escapeHtml(seg.details)})</span>
            </div>
          `;
        }).join("");

        const warnHtml = item.warning
          ? `<div class="warn-box">${escapeHtml(item.warning)}</div>`
          : "";
        const audioHtml = item.audio_url
          ? `<audio id="audio-${idx}" controls preload="metadata" src="${escapeHtml(item.audio_url)}"></audio>`
          : "";

        card.innerHTML = `
          <div class="result-header">
            <div class="result-title">${escapeHtml(item.source)}</div>
            <div style="display:flex;gap:8px;">
              <button type="button" class="btn-secondary" id="copy-${idx}">Copy Report</button>
              <button type="button" class="btn-secondary" id="txt-${idx}">Download .txt</button>
              <button type="button" class="btn-secondary" id="json-${idx}">Download .json</button>
            </div>
          </div>
          ${warnHtml}
          ${audioHtml}
          <div class="badges">
            <span class="badge">Duration: ${ana.total_duration_s}s</span>
            <span class="badge">Speech: ${ana.speech_duration_s}s (${ana.speech_percentage}%)</span>
            <span class="badge">No Speech: ${ana.non_speech_duration_s}s (${ana.non_speech_percentage}%)</span>
            <span class="badge">Segments: ${ana.speech_segment_count}</span>
            <span class="badge">Longest Pause: ${ana.longest_pause_s}s</span>
            <span class="badge">Segments/min: ${ana.speech_segments_per_minute}</span>
          </div>
          <div class="bar">${barHtml}</div>
          <div class="timeline">${rowsHtml || "<div>No intervals detected</div>"}</div>
        `;
        resultsEl.appendChild(card);

        const audioEl = document.getElementById(`audio-${idx}`);
        let activeStopTime = null;
        if (audioEl) {
          audioEl.addEventListener("timeupdate", () => {
            if (activeStopTime !== null && audioEl.currentTime >= activeStopTime) {
              audioEl.pause();
              activeStopTime = null;
            }
          });
          card.querySelectorAll(".play-btn").forEach(btn => {
            btn.addEventListener("click", () => {
              const start = parseFloat(btn.dataset.start);
              const end = parseFloat(btn.dataset.end);
              activeStopTime = end;
              audioEl.currentTime = start;
              audioEl.play();
            });
          });
        }

        const stem = item.source.replace(/[^a-zA-Z0-9._-]+/g, "_");
        document.getElementById(`copy-${idx}`).addEventListener("click", async () => {
          await navigator.clipboard.writeText(item.report_text);
          statusEl.textContent = `Copied report for ${item.source}`;
        });
        document.getElementById(`txt-${idx}`).addEventListener("click", () => {
          downloadText(`${stem}_vad_report.txt`, item.report_text, "text/plain");
        });
        document.getElementById(`json-${idx}`).addEventListener("click", () => {
          downloadText(`${stem}_vad.json`, JSON.stringify(item.report, null, 2), "application/json");
        });
      });
    }

    form.addEventListener("submit", async e => {
      e.preventDefault();
      const urlsText = urlsInput.value.trim();
      if (!selectedFiles.length && !urlsText) {
        statusEl.textContent = "Please upload at least one audio file or paste an audio URL.";
        return;
      }

      const fd = new FormData();
      selectedFiles.forEach(file => fd.append("files", file, file.name));
      fd.append("urls", urlsText);
      fd.append("threshold", document.getElementById("threshold").value);
      fd.append("min_speech_duration_ms", document.getElementById("min-speech").value);
      fd.append("min_silence_duration_ms", document.getElementById("min-silence").value);
      fd.append("long_pause_threshold_s", document.getElementById("long-pause").value);
      fd.append("min_speech_rms_dbfs", document.getElementById("min-speech-dbfs").value);
      fd.append("transcribe", document.getElementById("transcribe-toggle").checked ? "true" : "false");
      fd.append("whisper_model", document.getElementById("whisper-model").value);

      submitBtn.disabled = true;
      statusEl.textContent = "Analyzing recordings with Silero VAD...";

      try {
        const resp = await fetch("/api/analyze", { method: "POST", body: fd });
        const payload = await resp.json();
        if (!resp.ok) {
          throw new Error(payload.error || "Analysis failed");
        }
        renderResults(payload.results || []);
        statusEl.textContent = `Done — analyzed ${(payload.results || []).length} item(s).`;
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


def parse_multipart_form_data(
    content_type: str,
    body: bytes,
) -> Tuple[List[Tuple[str, bytes]], Dict[str, str]]:
    """Parse multipart/form-data payloads using stdlib email parser (Python 3.9-3.13+)."""
    header = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8")
    msg = BytesParser(policy=email_default).parsebytes(header + body)
    if not msg.is_multipart():
        raise ValueError("Expected multipart/form-data request body.")

    files: List[Tuple[str, bytes]] = []
    fields: Dict[str, str] = {}

    for part in msg.iter_parts():
        field_name = part.get_param("name", header="content-disposition")
        filename = part.get_filename()
        payload = part.get_payload(decode=True) or b""
        if filename:
            safe_name = Path(filename).name
            files.append((safe_name, payload))
        elif field_name:
            fields[field_name] = payload.decode("utf-8", errors="replace")

    return files, fields


class VADServerState:
    """Thread-safe container holding a single loaded VAD backend and audio preview cache."""

    def __init__(
        self,
        pipeline: Optional[InterviewVADPipeline] = None,
        max_cached_previews: int = 25,
    ) -> None:
        self._lock = threading.Lock()
        self._pipeline = pipeline or InterviewVADPipeline()
        self._preview_dir = Path(tempfile.mkdtemp(prefix="interview_vad_preview_"))
        self._previews: "OrderedDict[str, Path]" = OrderedDict()
        self._max_cached_previews = max_cached_previews

    def close(self) -> None:
        shutil.rmtree(self._preview_dir, ignore_errors=True)
        self._previews.clear()

    @property
    def is_ready(self) -> bool:
        """Return True once the underlying VAD backend is loaded."""
        return bool(self._pipeline.vad_backend.is_loaded)

    @property
    def use_onnx(self) -> bool:
        """Return True when the pipeline is configured for ONNX inference."""
        return bool(self._pipeline.config.vad.use_onnx)

    def register_preview(self, audio_path: Path) -> str:
        """Copy an analyzed recording to the preview cache and return its audio_id."""
        audio_id = uuid.uuid4().hex
        cached_path = self._preview_dir / f"{audio_id}{audio_path.suffix.lower()}"
        shutil.copy2(audio_path, cached_path)
        with self._lock:
            self._previews[audio_id] = cached_path
            while len(self._previews) > self._max_cached_previews:
                _, evicted = self._previews.popitem(last=False)
                evicted.unlink(missing_ok=True)
        return audio_id

    def get_preview_path(self, audio_id: str) -> Optional[Path]:
        with self._lock:
            path = self._previews.get(audio_id)
            if path and path.exists():
                return path
        return None

    def analyze_file(
        self,
        audio_path: Path,
        source_label: str,
        source_type: str,
        vad_cfg: VADConfig,
        seg_cfg: SegmentationConfig,
        trans_cfg: Optional[TranscriptionConfig] = None,
    ) -> Dict[str, Any]:
        tcfg = trans_cfg or TranscriptionConfig(enabled=False)
        warning: Optional[str] = None

        with self._lock:
            self._pipeline.config = PipelineConfig(
                preprocessing=self._pipeline.config.preprocessing,
                vad=vad_cfg,
                segmentation=seg_cfg,
                analytics=self._pipeline.config.analytics,
                transcription=tcfg,
            )
            try:
                result = self._pipeline.analyze(audio_path)
            except TranscriptionError as exc:
                logger.warning("Transcription skipped for '%s': %s", source_label, exc)
                warning = f"Transcription skipped: {exc}"
                self._pipeline.config.transcription = TranscriptionConfig(enabled=False)
                result = self._pipeline.analyze(audio_path)

        audio_id = self.register_preview(audio_path)
        return {
            "source": source_label,
            "type": source_type,
            "status": "ok",
            "warning": warning,
            "audio_url": f"/api/audio/{audio_id}",
            "timeline": build_timeline_entries(result),
            "timeline_lines": format_timeline_lines(result),
            "report_text": format_text_report(result, source_label=source_label),
            "report": result.to_dict(),
        }


class VADRequestHandler(BaseHTTPRequestHandler):
    """HTTP handler serving the upload UI and `/api/analyze` endpoint."""

    def __init__(self, *args, state: VADServerState, **kwargs) -> None:
        self.state = state
        super().__init__(*args, **kwargs)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        logger.info("%s - %s", self.address_string(), format % args)

    def _send_json(self, status_code: int, payload: Dict[str, Any]) -> None:
        raw = json.dumps(payload, allow_nan=False).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _send_audio_preview(self, audio_path: Path) -> None:
        data = audio_path.read_bytes()
        total_len = len(data)
        mime_type, _ = mimetypes.guess_type(str(audio_path))
        content_type = mime_type or "application/octet-stream"
        range_header = self.headers.get("Range")

        if range_header and range_header.startswith("bytes="):
            spec = range_header.replace("bytes=", "", 1).split(",")[0].strip()
            start_str, _, end_str = spec.partition("-")
            start = int(start_str) if start_str else 0
            end = int(end_str) if end_str else total_len - 1
            start = max(0, min(start, total_len - 1))
            end = max(start, min(end, total_len - 1))
            chunk = data[start : end + 1]
            self.send_response(206)
            self.send_header("Content-Type", content_type)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Range", f"bytes {start}-{end}/{total_len}")
            self.send_header("Content-Length", str(len(chunk)))
            self.end_headers()
            self.wfile.write(chunk)
            return

        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(total_len))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:  # noqa: N802
        route = self.path.split("?", 1)[0]
        if route == "/health":
            ready = self.state.is_ready
            self._send_json(
                200 if ready else 503,
                {"status": "ok" if ready else "starting", "model_loaded": ready},
            )
            return

        if route.startswith("/api/audio/"):
            audio_id = route.split("/api/audio/", 1)[1].strip()
            preview = self.state.get_preview_path(audio_id)
            if preview is None:
                self._send_json(404, {"error": "Audio preview not found"})
                return
            self._send_audio_preview(preview)
            return

        if route not in ("/", "/index.html"):
            self._send_json(404, {"error": "Not found"})
            return
        body = _HTML_PAGE.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/api/analyze":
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
            self._send_json(
                400,
                {"error": f"Request body size must be between 1 and {_MAX_UPLOAD_BYTES} bytes."},
            )
            return

        body = self.rfile.read(content_length)
        try:
            uploaded_files, fields = parse_multipart_form_data(content_type, body)
            vad_cfg = VADConfig(
                threshold=float(fields.get("threshold", "0.45")),
                min_speech_duration_ms=int(fields.get("min_speech_duration_ms", "120")),
                min_silence_duration_ms=int(fields.get("min_silence_duration_ms", "300")),
                use_onnx=self.state.use_onnx,
            )
            seg_cfg = SegmentationConfig(
                long_pause_threshold_s=float(fields.get("long_pause_threshold_s", "1.5")),
                min_speech_rms_dbfs=float(fields.get("min_speech_rms_dbfs", "-50.0")),
            )
            trans_cfg = TranscriptionConfig(
                enabled=fields.get("transcribe", "false").lower() == "true",
                model_size=fields.get("whisper_model", "base"),
            )
        except ValueError as exc:
            self._send_json(400, {"error": str(exc)})
            return

        raw_urls = [
            line.strip()
            for line in (fields.get("urls") or "").splitlines()
            if line.strip()
        ]
        if not uploaded_files and not raw_urls:
            self._send_json(400, {"error": "No audio files or URLs were provided."})
            return

        results: List[Dict[str, Any]] = []
        temp_dir = Path(tempfile.mkdtemp(prefix="interview_vad_web_"))

        try:
            for idx, (filename, content) in enumerate(uploaded_files, start=1):
                target = temp_dir / f"upload_{idx}_{filename}"
                target.write_bytes(content)
                try:
                    results.append(
                        self.state.analyze_file(
                            target,
                            source_label=filename,
                            source_type="file",
                            vad_cfg=vad_cfg,
                            seg_cfg=seg_cfg,
                            trans_cfg=trans_cfg,
                        )
                    )
                except (InterviewVADError, ValueError) as exc:
                    results.append(
                        {
                            "source": filename,
                            "type": "file",
                            "status": "error",
                            "error": str(exc),
                        }
                    )

            for idx, url in enumerate(raw_urls, start=1):
                url_dir = temp_dir / f"url_{idx}"
                try:
                    downloaded = download_audio_url(url, url_dir)
                    results.append(
                        self.state.analyze_file(
                            downloaded,
                            source_label=url,
                            source_type="url",
                            vad_cfg=vad_cfg,
                            seg_cfg=seg_cfg,
                            trans_cfg=trans_cfg,
                        )
                    )
                except (InterviewVADError, ValueError) as exc:
                    results.append(
                        {
                            "source": url,
                            "type": "url",
                            "status": "error",
                            "error": str(exc),
                        }
                    )
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

        self._send_json(200, {"results": results})


def create_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    pipeline: Optional[InterviewVADPipeline] = None,
) -> ThreadingHTTPServer:
    """Create a configured ThreadingHTTPServer ready to serve requests."""
    state = VADServerState(pipeline=pipeline)
    handler = partial(VADRequestHandler, state=state)
    return ThreadingHTTPServer((host, port), handler)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="interview-vad-ui",
        description="Launch a local web UI to upload multiple audio files/links and generate VAD reports.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8000, help="Port to listen on (default: 8000).")
    parser.add_argument("--open", action="store_true", help="Open the UI in your default browser.")
    parser.add_argument(
        "--onnx",
        action="store_true",
        help="Use Silero VAD ONNX runtime instead of PyTorch JIT (faster on CPU).",
    )
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = parser.parse_args(argv)

    configure_logging(level=args.log_level)
    pipeline = InterviewVADPipeline(
        config=PipelineConfig(vad=VADConfig(use_onnx=args.onnx))
    )
    state = VADServerState(pipeline=pipeline)
    handler = partial(VADRequestHandler, state=state)
    server = ThreadingHTTPServer((args.host, args.port), handler)
    url = f"http://{args.host}:{server.server_address[1]}"
    logger.info("Interview VAD upload UI running at %s (Ctrl+C to stop)", url)

    if args.open:
        webbrowser.open(url)

    shutdown_started = threading.Event()

    def _handle_sigterm(signum: int, _frame: Any) -> None:
        if shutdown_started.is_set():
            return
        shutdown_started.set()
        logger.info("Received signal %d; shutting down Interview VAD upload UI", signum)
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _handle_sigterm)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Shutting down Interview VAD upload UI")
    finally:
        server.server_close()
        state.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())

