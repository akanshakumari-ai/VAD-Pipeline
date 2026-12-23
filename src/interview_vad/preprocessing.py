"""Audio validation and FFmpeg-based preprocessing to 16 kHz mono WAV."""

from contextlib import contextmanager
import json
import logging
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any, Dict, Iterator, Optional, Tuple, Union
import wave

from interview_vad.config import SUPPORTED_AUDIO_EXTENSIONS, PreprocessingConfig
from interview_vad.exceptions import (
    AudioPreprocessingError,
    AudioValidationError,
    FFmpegNotFoundError,
)
from interview_vad.models import AudioMetadata, PreprocessedAudio

logger = logging.getLogger("interview_vad.preprocessing")


def _probe_wav_stdlib(path: Path) -> Optional[Dict[str, Any]]:
    """Inspect a WAV file using Python's built-in wave module if possible.

    Returns None when the WAV encoding is not standard PCM readable by `wave`
    (for example IEEE float WAV), allowing FFmpeg to handle it.
    """
    try:
        with wave.open(str(path), "rb") as wf:
            channels = wf.getnchannels()
            sample_width = wf.getsampwidth()
            sample_rate = wf.getframerate()
            n_frames = wf.getnframes()
            comp_type = wf.getcomptype()
    except wave.Error as exc:
        # Non-PCM WAV (e.g. IEEE float format code 3) can still be decoded by FFmpeg,
        # while truncated/corrupted files will fail in FFmpeg as well.
        logger.debug("stdlib wave could not parse %s directly: %s", path.name, exc)
        return None
    except OSError as exc:
        raise AudioValidationError(f"Failed to read audio file '{path}': {exc}") from exc

    if channels <= 0 or sample_rate <= 0 or n_frames <= 0:
        raise AudioValidationError(
            f"Audio file '{path}' contains empty or invalid stream parameters "
            f"(channels={channels}, sample_rate={sample_rate}, frames={n_frames})."
        )

    return {
        "channels": channels,
        "sample_width": sample_width,
        "sample_rate": sample_rate,
        "n_frames": n_frames,
        "duration_s": n_frames / float(sample_rate),
        "codec": f"pcm_{comp_type}_{sample_width * 8}bit",
    }


def _ensure_binary(binary_name: str) -> str:
    """Resolve an external binary path or raise FFmpegNotFoundError."""
    resolved = shutil.which(binary_name)
    if not resolved:
        raise FFmpegNotFoundError(
            f"Required binary '{binary_name}' was not found on PATH. "
            "Install FFmpeg (e.g. 'brew install ffmpeg' on macOS or 'apt install ffmpeg' on Linux)."
        )
    return resolved


def _probe_with_ffprobe(path: Path, ffprobe_binary: str) -> Dict[str, Any]:
    """Run ffprobe to inspect audio stream metadata and validate the file."""
    ffprobe_path = _ensure_binary(ffprobe_binary)
    cmd = [
        ffprobe_path,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:
        raise AudioPreprocessingError(f"Failed to execute ffprobe: {exc}") from exc

    if proc.returncode != 0:
        stderr = (proc.stderr or "").strip()
        raise AudioValidationError(
            f"Invalid or corrupted audio file '{path}': ffprobe failed ({stderr or 'unknown error'})."
        )

    try:
        payload = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise AudioValidationError(
            f"Failed to parse ffprobe output for '{path}': {exc}"
        ) from exc

    streams = payload.get("streams") or []
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]
    if not audio_streams:
        raise AudioValidationError(f"File '{path}' contains no audio stream.")

    stream = audio_streams[0]
    fmt = payload.get("format") or {}

    try:
        sample_rate = int(stream.get("sample_rate") or 0)
        channels = int(stream.get("channels") or 0)
    except (TypeError, ValueError) as exc:
        raise AudioValidationError(
            f"Invalid audio stream metadata in '{path}': {exc}"
        ) from exc

    duration_raw = stream.get("duration") or fmt.get("duration")
    duration_s = 0.0
    if duration_raw is not None:
        try:
            duration_s = float(duration_raw)
        except (TypeError, ValueError):
            duration_s = 0.0

    if sample_rate <= 0 or channels <= 0:
        raise AudioValidationError(
            f"Invalid audio parameters in '{path}': sample_rate={sample_rate}, channels={channels}."
        )

    return {
        "channels": channels,
        "sample_rate": sample_rate,
        "duration_s": duration_s,
        "codec": stream.get("codec_name"),
    }


def _convert_with_ffmpeg(
    input_path: Path,
    output_wav_path: Path,
    config: PreprocessingConfig,
) -> None:
    """Convert any supported audio file to mono 16-bit PCM WAV at target_sample_rate."""
    ffmpeg_path = _ensure_binary(config.ffmpeg_binary)
    cmd = [
        ffmpeg_path,
        "-y",
        "-v",
        "error",
        "-i",
        str(input_path),
        "-vn",
        "-ac",
        str(config.target_channels),
        "-ar",
        str(config.target_sample_rate),
        "-c:a",
        "pcm_s16le",
        "-f",
        "wav",
        str(output_wav_path),
    ]
    logger.info(
        "Converting '%s' via FFmpeg to %d Hz, %d ch PCM WAV",
        input_path.name,
        config.target_sample_rate,
        config.target_channels,
    )
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except OSError as exc:
        raise AudioPreprocessingError(f"Failed to execute ffmpeg: {exc}") from exc

    if proc.returncode != 0:
        stderr = (proc.stderr or "").strip()
        raise AudioPreprocessingError(
            f"FFmpeg failed while preprocessing '{input_path}': {stderr or 'unknown error'}"
        )

    if not output_wav_path.exists() or output_wav_path.stat().st_size == 0:
        raise AudioPreprocessingError(
            f"FFmpeg produced an empty output file for '{input_path}'."
        )


def validate_input_file(
    input_path: Path,
    config: PreprocessingConfig,
) -> Tuple[int, str]:
    """Validate file existence, size, readability, and extension."""
    if not input_path.exists():
        raise AudioValidationError(f"Audio file does not exist: '{input_path}'")
    if not input_path.is_file():
        raise AudioValidationError(f"Path is not a regular file: '{input_path}'")

    try:
        file_size = input_path.stat().st_size
    except OSError as exc:
        raise AudioValidationError(f"Cannot stat file '{input_path}': {exc}") from exc

    if file_size == 0:
        raise AudioValidationError(f"Audio file is empty (0 bytes): '{input_path}'")

    if config.max_file_size_bytes is not None and file_size > config.max_file_size_bytes:
        raise AudioValidationError(
            f"Audio file '{input_path}' exceeds maximum allowed size "
            f"({file_size} > {config.max_file_size_bytes} bytes)."
        )

    ext = input_path.suffix.lower()
    if ext not in SUPPORTED_AUDIO_EXTENSIONS:
        raise AudioValidationError(
            f"Unsupported audio format '{ext or '<none>'}' for '{input_path}'. "
            f"Supported extensions: {', '.join(sorted(SUPPORTED_AUDIO_EXTENSIONS))}"
        )

    return file_size, ext.lstrip(".")


def preprocess_audio(
    input_path: Union[str, Path],
    config: Optional[PreprocessingConfig] = None,
) -> PreprocessedAudio:
    """Validate and normalize an interview recording to mono 16 kHz PCM WAV.

    The original recording is never modified. If the input is already a valid
    16 kHz mono 16-bit PCM WAV file, it is used directly without conversion.
    All other formats, sample rates, channel counts, or encodings are decoded
    and normalized via FFmpeg into a temporary WAV file.
    """
    cfg = config or PreprocessingConfig()
    src_path = Path(input_path).expanduser().resolve()
    file_size, file_format = validate_input_file(src_path, cfg)

    wav_info = _probe_wav_stdlib(src_path) if src_path.suffix.lower() == ".wav" else None

    if (
        wav_info is not None
        and wav_info["sample_rate"] == cfg.target_sample_rate
        and wav_info["channels"] == cfg.target_channels
        and wav_info["sample_width"] == 2
    ):
        logger.info(
            "Input '%s' is already %d Hz mono 16-bit PCM WAV; skipping FFmpeg conversion",
            src_path.name,
            cfg.target_sample_rate,
        )
        metadata = AudioMetadata(
            original_path=str(src_path),
            file_name=src_path.name,
            file_format=file_format,
            file_size_bytes=file_size,
            original_sample_rate=wav_info["sample_rate"],
            original_channels=wav_info["channels"],
            original_codec=wav_info["codec"],
            processed_sample_rate=cfg.target_sample_rate,
            processed_channels=cfg.target_channels,
            duration_s=round(wav_info["duration_s"], 6),
            total_samples=wav_info["n_frames"],
            converted_via_ffmpeg=False,
        )
        return PreprocessedAudio(
            metadata=metadata,
            processed_wav_path=str(src_path),
            is_temporary=False,
        )

    # Probe original metadata via ffprobe when available, or fallback to stdlib wav info.
    if wav_info is not None:
        orig_info = wav_info
    else:
        orig_info = _probe_with_ffprobe(src_path, cfg.ffprobe_binary)

    temp_root = Path(cfg.temp_dir) if cfg.temp_dir else None
    if temp_root is not None:
        temp_root.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(tempfile.mkdtemp(prefix="interview_vad_", dir=temp_root))
    temp_wav = temp_dir / f"{src_path.stem}_16k_mono.wav"

    try:
        _convert_with_ffmpeg(src_path, temp_wav, cfg)
        converted_info = _probe_wav_stdlib(temp_wav)
        if converted_info is None:
            raise AudioPreprocessingError(
                f"Converted WAV file '{temp_wav}' is not valid PCM."
            )
    except Exception:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise

    metadata = AudioMetadata(
        original_path=str(src_path),
        file_name=src_path.name,
        file_format=file_format,
        file_size_bytes=file_size,
        original_sample_rate=orig_info["sample_rate"],
        original_channels=orig_info["channels"],
        original_codec=orig_info.get("codec"),
        processed_sample_rate=converted_info["sample_rate"],
        processed_channels=converted_info["channels"],
        duration_s=round(converted_info["duration_s"], 6),
        total_samples=converted_info["n_frames"],
        converted_via_ffmpeg=True,
    )
    logger.debug(
        "Preprocessed '%s': %d Hz %d ch -> %d Hz %d ch (%.2fs)",
        src_path.name,
        metadata.original_sample_rate,
        metadata.original_channels,
        metadata.processed_sample_rate,
        metadata.processed_channels,
        metadata.duration_s,
    )
    return PreprocessedAudio(
        metadata=metadata,
        processed_wav_path=str(temp_wav),
        is_temporary=True,
    )


def cleanup_preprocessed(
    preprocessed: Optional[PreprocessedAudio],
    keep_temp_files: bool = False,
) -> None:
    """Delete temporary converted files while never touching the original file."""
    if preprocessed is None or keep_temp_files or not preprocessed.is_temporary:
        return

    temp_wav = Path(preprocessed.processed_wav_path)
    original_path = Path(preprocessed.metadata.original_path).resolve()
    if temp_wav.resolve() == original_path:
        return

    temp_dir = temp_wav.parent
    if temp_dir.name.startswith("interview_vad_"):
        shutil.rmtree(temp_dir, ignore_errors=True)
        logger.debug("Cleaned up temporary preprocessing directory '%s'", temp_dir)
    elif temp_wav.exists():
        temp_wav.unlink(missing_ok=True)


@contextmanager
def preprocessed_audio_context(
    input_path: Union[str, Path],
    config: Optional[PreprocessingConfig] = None,
) -> Iterator[PreprocessedAudio]:
    """Context manager that preprocesses audio and cleans up temporary artifacts."""
    cfg = config or PreprocessingConfig()
    preprocessed = preprocess_audio(input_path, cfg)
    try:
        yield preprocessed
    finally:
        cleanup_preprocessed(preprocessed, keep_temp_files=cfg.keep_temp_files)
