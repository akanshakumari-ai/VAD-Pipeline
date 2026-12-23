"""Helpers to safely fetch audio recordings from HTTP/HTTPS URLs."""

import logging
from pathlib import Path
from typing import Optional
from urllib.error import HTTPError, URLError
from urllib.parse import unquote, urlparse
from urllib.request import Request, urlopen

from interview_vad.config import SUPPORTED_AUDIO_EXTENSIONS
from interview_vad.exceptions import AudioValidationError

logger = logging.getLogger("interview_vad.sources")

_CONTENT_TYPE_EXT = {
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/wave": ".wav",
    "audio/mpeg": ".mp3",
    "audio/mp3": ".mp3",
    "audio/webm": ".webm",
    "video/webm": ".webm",
    "audio/ogg": ".ogg",
    "application/ogg": ".ogg",
    "audio/opus": ".opus",
    "audio/mp4": ".m4a",
    "audio/x-m4a": ".m4a",
    "audio/aac": ".aac",
    "audio/flac": ".flac",
    "video/mp4": ".mp4",
}


def _infer_filename_from_url(url: str, content_type: Optional[str]) -> str:
    parsed = urlparse(url)
    raw_name = Path(unquote(parsed.path)).name or "remote_audio"
    safe_name = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in raw_name)
    ext = Path(safe_name).suffix.lower()

    if ext in SUPPORTED_AUDIO_EXTENSIONS:
        return safe_name

    if content_type:
        mime = content_type.split(";")[0].strip().lower()
        mapped_ext = _CONTENT_TYPE_EXT.get(mime)
        if mapped_ext:
            stem = Path(safe_name).stem or "remote_audio"
            return f"{stem}{mapped_ext}"

    # Fallback extension so FFmpeg can inspect the stream
    stem = Path(safe_name).stem or "remote_audio"
    return f"{stem}.mp3"


def download_audio_url(
    url: str,
    dest_dir: Path,
    timeout_s: float = 30.0,
    max_bytes: int = 250 * 1024 * 1024,
) -> Path:
    """Download an HTTP/HTTPS audio URL into `dest_dir` with size and status checks."""
    cleaned = url.strip()
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        raise AudioValidationError(
            f"Unsupported or invalid audio URL '{url}'. Only http:// and https:// URLs are allowed."
        )

    dest_dir.mkdir(parents=True, exist_ok=True)
    request = Request(
        cleaned,
        headers={"User-Agent": "InterviewVADPipeline/0.1"},
    )

    try:
        with urlopen(request, timeout=timeout_s) as response:
            status = getattr(response, "status", 200)
            if status and status >= 400:
                raise AudioValidationError(
                    f"Failed to download '{url}': HTTP status {status}"
                )

            content_type = response.headers.get("Content-Type")
            content_length_raw = response.headers.get("Content-Length")
            if content_length_raw:
                try:
                    if int(content_length_raw) > max_bytes:
                        raise AudioValidationError(
                            f"Remote audio '{url}' exceeds max size limit ({max_bytes} bytes)."
                        )
                except ValueError:
                    pass

            filename = _infer_filename_from_url(cleaned, content_type)
            target_path = dest_dir / filename
            total_written = 0
            chunk_size = 64 * 1024

            with target_path.open("wb") as out:
                while True:
                    chunk = response.read(chunk_size)
                    if not chunk:
                        break
                    total_written += len(chunk)
                    if total_written > max_bytes:
                        raise AudioValidationError(
                            f"Remote audio '{url}' exceeds max size limit ({max_bytes} bytes)."
                        )
                    out.write(chunk)
    except HTTPError as exc:
        raise AudioValidationError(
            f"HTTP error downloading '{url}': {exc.code} {exc.reason}"
        ) from exc
    except URLError as exc:
        raise AudioValidationError(f"Could not reach '{url}': {exc.reason}") from exc
    except AudioValidationError:
        raise
    except OSError as exc:
        raise AudioValidationError(f"Failed downloading '{url}': {exc}") from exc

    if not target_path.exists() or target_path.stat().st_size == 0:
        raise AudioValidationError(f"Downloaded file from '{url}' is empty.")

    logger.info("Downloaded '%s' (%d bytes) to '%s'", url, total_written, target_path.name)
    return target_path

