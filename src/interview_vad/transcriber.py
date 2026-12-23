"""Optional Whisper-based speech transcription scoped strictly to detected VAD intervals."""

from abc import ABC, abstractmethod
import array
import logging
from pathlib import Path
from typing import Any, Callable, List, Optional, Tuple
import wave

from interview_vad.config import TranscriptionConfig
from interview_vad.exceptions import TranscriptionError
from interview_vad.models import SpeechSegment

logger = logging.getLogger("interview_vad.transcriber")


def _read_wav_segment_pcm16(
    wav_path: str,
    start_s: float,
    end_s: float,
) -> Tuple[List[float], int]:
    """Read [start_s, end_s] from a 16-bit mono WAV into normalized [-1.0, 1.0] floats."""
    path = Path(wav_path)
    if not path.exists():
        raise TranscriptionError(f"WAV file not found for transcription: '{wav_path}'")

    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        if wf.getnchannels() != 1 or wf.getsampwidth() != 2:
            raise TranscriptionError("Expected normalized mono 16-bit PCM WAV for transcription.")

        start_idx = max(0, min(n_frames, int(round(start_s * sr))))
        end_idx = max(start_idx, min(n_frames, int(round(end_s * sr))))
        total = end_idx - start_idx
        if total <= 0:
            return [], sr

        wf.setpos(start_idx)
        raw = wf.readframes(total)

    samples = array.array("h")
    samples.frombytes(raw)
    scale = 1.0 / 32768.0
    return [s * scale for s in samples], sr


class BaseTranscriber(ABC):
    """Abstract interface for optional interval-level speech transcription."""

    @property
    @abstractmethod
    def is_loaded(self) -> bool:
        """Return True when the underlying ASR model is loaded."""

    @abstractmethod
    def load(self) -> None:
        """Load the transcription model once."""

    @abstractmethod
    def transcribe_segment(
        self,
        wav_path: str,
        start_s: float,
        end_s: float,
        config: TranscriptionConfig,
    ) -> str:
        """Return transcribed text for the given [start_s, end_s] interval."""

    def transcribe_segments(
        self,
        wav_path: str,
        segments: List[SpeechSegment],
        config: TranscriptionConfig,
    ) -> List[SpeechSegment]:
        """Populate `transcript` on each SpeechSegment in place and return the list."""
        if not segments:
            return segments
        if not self.is_loaded:
            self.load()
        for seg in segments:
            seg.transcript = self.transcribe_segment(
                wav_path=wav_path,
                start_s=seg.start_s,
                end_s=seg.end_s,
                config=config,
            )
        return segments


class WhisperTranscriber(BaseTranscriber):
    """Local Whisper transcriber supporting `faster-whisper` or `openai-whisper`."""

    def __init__(
        self,
        model_size: str = "base",
        device: str = "cpu",
        compute_type: str = "int8",
        model_loader: Optional[Callable[[], Tuple[str, Any]]] = None,
    ) -> None:
        self._model_size = model_size
        self._device = device
        self._compute_type = compute_type
        self._model_loader = model_loader
        self._backend_kind: Optional[str] = None
        self._model: Any = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        if self._model is not None:
            return

        if self._model_loader is not None:
            self._backend_kind, self._model = self._model_loader()
            logger.info("Loaded transcriber via custom loader (%s)", self._backend_kind)
            return

        # Prefer faster-whisper for CPU speed & low memory; fall back to openai-whisper.
        try:
            from faster_whisper import WhisperModel  # type: ignore

            self._model = WhisperModel(
                self._model_size,
                device=self._device,
                compute_type=self._compute_type,
            )
            self._backend_kind = "faster_whisper"
            logger.info(
                "Loaded faster-whisper model '%s' (device=%s, compute_type=%s)",
                self._model_size,
                self._device,
                self._compute_type,
            )
            return
        except ImportError:
            pass
        except Exception as exc:
            raise TranscriptionError(f"Failed to load faster-whisper model: {exc}") from exc

        try:
            import whisper  # type: ignore

            self._model = whisper.load_model(self._model_size, device=self._device)
            self._backend_kind = "openai_whisper"
            logger.info("Loaded openai-whisper model '%s'", self._model_size)
            return
        except ImportError as exc:
            raise TranscriptionError(
                "Speech transcription requires 'faster-whisper' (recommended) or 'openai-whisper'. "
                "Install via: .venv/bin/pip install faster-whisper"
            ) from exc
        except Exception as exc:
            raise TranscriptionError(f"Failed to load openai-whisper model: {exc}") from exc

    def transcribe_segment(
        self,
        wav_path: str,
        start_s: float,
        end_s: float,
        config: TranscriptionConfig,
    ) -> str:
        if not self.is_loaded:
            self.load()

        floats, _ = _read_wav_segment_pcm16(wav_path, start_s, end_s)
        if not floats:
            return ""

        if self._backend_kind == "custom_callable":
            return str(self._model(floats, config)).strip()

        try:
            import numpy as np
        except ImportError as exc:
            raise TranscriptionError("numpy is required for audio transcription.") from exc

        audio_np = np.asarray(floats, dtype=np.float32)

        try:
            if self._backend_kind == "faster_whisper":
                segments_iter, _ = self._model.transcribe(
                    audio_np,
                    language=config.language,
                    vad_filter=False,
                )
                return " ".join(
                    part.text.strip() for part in segments_iter if part.text.strip()
                ).strip()

            if self._backend_kind == "openai_whisper":
                res = self._model.transcribe(
                    audio_np,
                    fp16=False,
                    language=config.language,
                )
                return str(res.get("text") or "").strip()
        except Exception as exc:
            raise TranscriptionError(
                f"Failed transcribing segment {start_s:.2f}-{end_s:.2f}s: {exc}"
            ) from exc

        raise TranscriptionError(f"Unsupported transcriber backend: {self._backend_kind}")

