"""Official Silero VAD backend with single-load lifecycle and long-audio streaming."""

import array
from contextlib import nullcontext
import logging
import math
from pathlib import Path
from typing import Any, Callable, List, Optional, Tuple
import wave

from interview_vad.config import VADConfig
from interview_vad.exceptions import VADBackendError, VADModelLoadError
from interview_vad.models import RawSpeechSegment, VADResult
from interview_vad.vad.base import BaseVAD, register_vad_backend

logger = logging.getLogger("interview_vad.vad.silero")


def _pcm16_bytes_to_floats(raw_bytes: bytes) -> List[float]:
    """Convert little-endian 16-bit signed PCM bytes into normalized [-1.0, 1.0] floats."""
    samples = array.array("h")
    samples.frombytes(raw_bytes)
    scale = 1.0 / 32768.0
    return [s * scale for s in samples]


def _extract_segments_from_probs(
    speech_probs: List[float],
    total_samples: int,
    config: VADConfig,
) -> List[RawSpeechSegment]:
    """Apply Silero-compatible hysteresis, min duration, max duration, and padding.

    Matches Silero VAD's timestamp extraction semantics so long recordings streamed
    in chunks produce consistent boundaries without holding the full tensor in RAM.
    """
    sr = config.sampling_rate
    window_size = config.window_size_samples
    threshold = config.threshold
    neg_threshold = (
        config.neg_threshold
        if config.neg_threshold is not None
        else max(0.05, threshold - 0.15)
    )

    min_speech_samples = int(sr * config.min_speech_duration_ms / 1000.0)
    min_silence_samples = int(sr * config.min_silence_duration_ms / 1000.0)
    speech_pad_samples = int(sr * config.speech_pad_ms / 1000.0)
    max_speech_samples = (
        float("inf")
        if math.isinf(config.max_speech_duration_s)
        else int(sr * config.max_speech_duration_s)
    )
    min_silence_samples_at_max = int(sr * 0.098)

    triggered = False
    speeches: List[dict] = []
    current_speech: dict = {}
    temp_end = 0
    prev_end = 0
    next_start = 0

    for i, speech_prob in enumerate(speech_probs):
        cur_sample = window_size * i

        if speech_prob >= threshold and temp_end:
            temp_end = 0
            if next_start < prev_end:
                next_start = cur_sample

        if speech_prob >= threshold and not triggered:
            triggered = True
            current_speech["start"] = cur_sample
            continue

        if (
            triggered
            and not math.isinf(max_speech_samples)
            and (cur_sample - current_speech["start"]) > max_speech_samples
        ):
            if prev_end:
                current_speech["end"] = prev_end
                speeches.append(current_speech)
                current_speech = {}
                if next_start < prev_end:
                    triggered = False
                else:
                    current_speech["start"] = next_start
                prev_end = 0
                next_start = 0
                temp_end = 0
            else:
                current_speech["end"] = cur_sample
                speeches.append(current_speech)
                current_speech = {}
                prev_end = 0
                next_start = 0
                temp_end = 0
                triggered = False
                continue

        if speech_prob < neg_threshold and triggered:
            if not temp_end:
                temp_end = cur_sample
            if (cur_sample - temp_end) > min_silence_samples_at_max:
                prev_end = temp_end
            if (cur_sample - temp_end) < min_silence_samples:
                continue
            current_speech["end"] = temp_end
            if (current_speech["end"] - current_speech["start"]) >= min_speech_samples:
                speeches.append(current_speech)
            current_speech = {}
            prev_end = 0
            next_start = 0
            temp_end = 0
            triggered = False

    if current_speech and (total_samples - current_speech["start"]) >= min_speech_samples:
        current_speech["end"] = total_samples
        speeches.append(current_speech)

    # Apply speech padding and resolve overlaps between consecutive segments
    for idx, speech in enumerate(speeches):
        if idx == 0:
            speech["start"] = max(0, speech["start"] - speech_pad_samples)
        if idx != len(speeches) - 1:
            silence_duration = speeches[idx + 1]["start"] - speech["end"]
            if silence_duration < 2 * speech_pad_samples:
                half_pad = silence_duration // 2
                speech["end"] += half_pad
                speeches[idx + 1]["start"] = max(0, speeches[idx + 1]["start"] - half_pad)
            else:
                speech["end"] = min(total_samples, speech["end"] + speech_pad_samples)
                speeches[idx + 1]["start"] = max(
                    0, speeches[idx + 1]["start"] - speech_pad_samples
                )
        else:
            speech["end"] = min(total_samples, speech["end"] + speech_pad_samples)

    results: List[RawSpeechSegment] = []
    for speech in speeches:
        start_sample = max(0, int(speech["start"]))
        end_sample = min(total_samples, int(speech["end"]))
        if end_sample <= start_sample:
            continue
        start_idx = start_sample // window_size
        end_idx = max(start_idx + 1, math.ceil(end_sample / window_size))
        seg_probs = speech_probs[start_idx:end_idx]
        mean_prob = sum(seg_probs) / len(seg_probs) if seg_probs else None
        max_prob = max(seg_probs) if seg_probs else None
        results.append(
            RawSpeechSegment(
                start_s=start_sample / float(sr),
                end_s=end_sample / float(sr),
                mean_probability=round(mean_prob, 4) if mean_prob is not None else None,
                max_probability=round(max_prob, 4) if max_prob is not None else None,
            )
        )
    return results


@register_vad_backend("silero")
class SileroVAD(BaseVAD):
    """Official Silero VAD implementation supporting single-load and chunked inference."""

    backend_name = "silero"
    supports_probabilities = True

    def __init__(
        self,
        use_onnx: bool = False,
        num_threads: int = 1,
        model_loader: Optional[Callable[..., Any]] = None,
        timestamp_fn: Optional[Callable[..., Any]] = None,
    ) -> None:
        self._use_onnx = use_onnx
        self._num_threads = num_threads
        self._model_loader = model_loader
        self._timestamp_fn = timestamp_fn
        self._model: Any = None
        self._torch: Any = None
        self._get_speech_timestamps: Optional[Callable[..., Any]] = timestamp_fn

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        """Load the official Silero VAD model once into memory."""
        if self._model is not None:
            return

        if self._model_loader is not None:
            try:
                import torch  # type: ignore

                self._torch = torch
                if self._num_threads > 0:
                    torch.set_num_threads(self._num_threads)
            except ImportError:
                self._torch = None

            self._model = self._model_loader(onnx=self._use_onnx)
            logger.info("Loaded Silero VAD model via custom loader (onnx=%s)", self._use_onnx)
            return

        try:
            import torch
        except ImportError as exc:
            raise VADModelLoadError(
                "PyTorch is required for Silero VAD. Install dependencies via 'pip install -r requirements.txt'."
            ) from exc

        self._torch = torch
        if self._num_threads > 0:
            try:
                torch.set_num_threads(self._num_threads)
            except Exception as exc:  # pragma: no cover - defensive runtime guard
                logger.debug("Could not set torch num_threads=%d: %s", self._num_threads, exc)

        try:
            from silero_vad import get_speech_timestamps, load_silero_vad

            if not self._use_onnx and not hasattr(getattr(torch, "jit", None), "load"):
                logger.warning(
                    "PyTorch %s does not provide torch.jit.load; using Silero VAD ONNX runtime instead.",
                    getattr(torch, "__version__", "unknown"),
                )
                self._use_onnx = True

            self._model = load_silero_vad(onnx=self._use_onnx)
            if self._get_speech_timestamps is None:
                self._get_speech_timestamps = get_speech_timestamps
            logger.info("Loaded official Silero VAD model (onnx=%s)", self._use_onnx)
        except ImportError as exc:
            raise VADModelLoadError(
                "The 'silero-vad' package is required. Install via 'pip install silero-vad'."
            ) from exc
        except Exception as exc:
            raise VADModelLoadError(f"Failed to initialize Silero VAD model: {exc}") from exc

    def _reset_model_states(self) -> None:
        if hasattr(self._model, "reset_states"):
            self._model.reset_states()

    def _to_tensor(self, samples: List[float]) -> Any:
        if self._torch is not None:
            return self._torch.tensor(samples, dtype=self._torch.float32)
        return samples

    def _no_grad_context(self) -> Any:
        if self._torch is not None:
            return self._torch.no_grad()
        return nullcontext()

    @staticmethod
    def _extract_scalar_prob(output: Any) -> float:
        if hasattr(output, "item"):
            return float(output.item())
        return float(output)

    def _compute_frame_probabilities_streamed(
        self,
        wav_path: Path,
        config: VADConfig,
    ) -> Tuple[List[float], int, int]:
        """Stream a 16 kHz mono WAV in bounded chunks and compute per-frame probabilities."""
        window_size = config.window_size_samples
        frame_probs: List[float] = []

        with wave.open(str(wav_path), "rb") as wf:
            sample_rate = wf.getframerate()
            channels = wf.getnchannels()
            sample_width = wf.getsampwidth()
            total_samples = wf.getnframes()

            if channels != 1 or sample_width != 2 or sample_rate != config.sampling_rate:
                raise VADBackendError(
                    f"Expected normalized {config.sampling_rate} Hz mono 16-bit WAV, "
                    f"got {sample_rate} Hz, {channels} ch, {sample_width * 8}-bit."
                )

            chunk_frames = max(
                window_size,
                int(config.chunk_duration_s * sample_rate // window_size) * window_size,
            )

            self._reset_model_states()
            remainder: List[float] = []

            with self._no_grad_context():
                while True:
                    raw = wf.readframes(chunk_frames)
                    if not raw:
                        break
                    floats = remainder + _pcm16_bytes_to_floats(raw)
                    usable = (len(floats) // window_size) * window_size
                    remainder = floats[usable:]

                    for offset in range(0, usable, window_size):
                        window = floats[offset : offset + window_size]
                        tensor = self._to_tensor(window)
                        prob = self._extract_scalar_prob(self._model(tensor, sample_rate))
                        frame_probs.append(prob)

                if remainder:
                    padded = remainder + [0.0] * (window_size - len(remainder))
                    tensor = self._to_tensor(padded)
                    prob = self._extract_scalar_prob(self._model(tensor, sample_rate))
                    frame_probs.append(prob)

        return frame_probs, total_samples, sample_rate

    def _run_official_timestamps(
        self,
        wav_path: Path,
        config: VADConfig,
        total_samples: int,
    ) -> List[Tuple[int, int]]:
        """Invoke official silero_vad.get_speech_timestamps on the full audio tensor."""
        with wave.open(str(wav_path), "rb") as wf:
            raw = wf.readframes(total_samples)
        floats = _pcm16_bytes_to_floats(raw)
        audio_tensor = self._to_tensor(floats)

        self._reset_model_states()
        kwargs = {
            "threshold": config.threshold,
            "sampling_rate": config.sampling_rate,
            "min_speech_duration_ms": config.min_speech_duration_ms,
            "max_speech_duration_s": config.max_speech_duration_s,
            "min_silence_duration_ms": config.min_silence_duration_ms,
            "speech_pad_ms": config.speech_pad_ms,
            "return_seconds": False,
            "window_size_samples": config.window_size_samples,
        }
        if config.neg_threshold is not None:
            kwargs["neg_threshold"] = config.neg_threshold

        raw_timestamps = self._get_speech_timestamps(audio_tensor, self._model, **kwargs)
        return [(int(seg["start"]), int(seg["end"])) for seg in raw_timestamps]

    def detect_speech(self, wav_path: str, config: VADConfig) -> VADResult:
        """Detect speech segments and frame probabilities for a normalized WAV file."""
        if not self.is_loaded:
            self.load()

        path = Path(wav_path)
        if not path.exists():
            raise VADBackendError(f"Normalized WAV file not found: '{wav_path}'")

        try:
            frame_probs, total_samples, sample_rate = self._compute_frame_probabilities_streamed(
                path, config
            )
            duration_s = total_samples / float(sample_rate)

            # For recordings within chunk_duration_s when official get_speech_timestamps is available,
            # use it directly; for longer recordings, use the streamed probability sequence so memory stays O(1).
            use_official_batch = (
                self._get_speech_timestamps is not None
                and duration_s <= max(config.chunk_duration_s, 300.0)
            )
            if use_official_batch:
                sample_pairs = self._run_official_timestamps(path, config, total_samples)
                segments: List[RawSpeechSegment] = []
                window_size = config.window_size_samples
                for start_sample, end_sample in sample_pairs:
                    start_sample = max(0, start_sample)
                    end_sample = min(total_samples, end_sample)
                    if end_sample <= start_sample:
                        continue
                    start_idx = start_sample // window_size
                    end_idx = max(start_idx + 1, math.ceil(end_sample / window_size))
                    seg_probs = frame_probs[start_idx:end_idx]
                    mean_prob = sum(seg_probs) / len(seg_probs) if seg_probs else None
                    max_prob = max(seg_probs) if seg_probs else None
                    segments.append(
                        RawSpeechSegment(
                            start_s=start_sample / float(sample_rate),
                            end_s=end_sample / float(sample_rate),
                            mean_probability=round(mean_prob, 4) if mean_prob is not None else None,
                            max_probability=round(max_prob, 4) if max_prob is not None else None,
                        )
                    )
            else:
                logger.info(
                    "Using constant-memory streamed Silero timestamp extraction for %.1fs recording",
                    duration_s,
                )
                segments = _extract_segments_from_probs(frame_probs, total_samples, config)

            return VADResult(
                backend_name=self.backend_name,
                model_version="silero-vad-onnx" if self._use_onnx else "silero-vad-jit",
                sampling_rate=sample_rate,
                duration_s=duration_s,
                segments=segments,
                frame_probabilities=frame_probs,
                frame_duration_s=config.window_size_samples / float(sample_rate),
                supports_probabilities=True,
            )
        except VADBackendError:
            raise
        except Exception as exc:
            raise VADBackendError(f"Silero VAD inference failed on '{wav_path}': {exc}") from exc
