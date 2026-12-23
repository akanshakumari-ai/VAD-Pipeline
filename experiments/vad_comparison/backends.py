"""Experimental BaseVAD adapters for TEN VAD and ISSEN VAD.

Kept strictly inside `experiments/vad_comparison/` so the core `interview_vad`
package stays untouched and this experiment can be deleted cleanly at any time.
"""

import array
import logging
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple
import wave

from interview_vad.config import VADConfig
from interview_vad.exceptions import VADBackendError, VADModelLoadError
from interview_vad.models import VADResult
from interview_vad.vad.base import BaseVAD
from interview_vad.vad.silero import _extract_segments_from_probs

logger = logging.getLogger("interview_vad.experiment.backends")


def _stream_pcm16_frames(
    wav_path: Path,
    expected_sr: int,
    hop_samples: int,
    chunk_duration_s: float,
) -> Tuple[Iterator[List[int]], int, int]:
    """Return a streaming iterator of fixed-size int16 frames plus total samples and sample rate.

    Reads the WAV file in bounded `chunk_duration_s` blocks so memory stays O(1)
    even on multi-hour recordings (matching SileroVAD's streaming footprint).
    """
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        total_samples = wf.getnframes()

    if sr != expected_sr or channels != 1 or sampwidth != 2:
        raise VADBackendError(
            f"Expected {expected_sr} Hz mono 16-bit WAV, got {sr} Hz, {channels} ch, {sampwidth * 8}-bit."
        )

    read_frames = max(
        hop_samples,
        int(chunk_duration_s * sr // hop_samples) * hop_samples,
    )

    def _iter_frames() -> Iterator[List[int]]:
        with wave.open(str(wav_path), "rb") as wf:
            remainder: List[int] = []
            while True:
                raw = wf.readframes(read_frames)
                if not raw:
                    break
                arr = array.array("h")
                arr.frombytes(raw)
                buf = remainder + list(arr)
                usable = (len(buf) // hop_samples) * hop_samples
                remainder = buf[usable:]
                for offset in range(0, usable, hop_samples):
                    yield buf[offset : offset + hop_samples]

            if remainder:
                yield remainder + [0] * (hop_samples - len(remainder))

    return _iter_frames(), total_samples, sr


class TenVADBackend(BaseVAD):
    """Experimental adapter for TEN-framework/ten-vad (`pip install ten-vad`)."""

    backend_name = "ten"
    supports_probabilities = True

    def __init__(
        self,
        hop_size: int = 256,
        threshold: float = 0.5,
        model_loader: Optional[Callable[..., Any]] = None,
    ) -> None:
        if hop_size not in (160, 256):
            raise ValueError("TEN VAD hop_size must be 160 (10ms) or 256 (16ms).")
        self._hop_size = hop_size
        self._init_threshold = threshold
        self._model_loader = model_loader
        self._model: Any = None
        self._np: Any = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        if self._model is not None:
            return
        try:
            import numpy as np
        except ImportError as exc:
            raise VADModelLoadError("numpy is required for TEN VAD.") from exc
        self._np = np

        if self._model_loader is not None:
            self._model = self._model_loader(
                hop_size=self._hop_size, threshold=self._init_threshold
            )
            return

        try:
            from ten_vad import TenVad  # type: ignore

            self._model = TenVad(hop_size=self._hop_size, threshold=self._init_threshold)
            logger.info("Loaded TEN VAD (hop_size=%d)", self._hop_size)
        except ImportError as exc:
            raise VADModelLoadError(
                "TEN VAD is not installed. Install with: .venv/bin/pip install ten-vad"
            ) from exc
        except Exception as exc:
            raise VADModelLoadError(f"Failed to initialize TEN VAD: {exc}") from exc

    @staticmethod
    def _extract_prob(output: Any) -> float:
        if isinstance(output, (tuple, list)):
            return float(output[0])
        return float(output)

    def detect_speech(self, wav_path: str, config: VADConfig) -> VADResult:
        if not self.is_loaded:
            self.load()
        if hasattr(self._model, "reset"):
            self._model.reset()

        path = Path(wav_path)
        frame_iter, total_samples, sr = _stream_pcm16_frames(
            path,
            expected_sr=16000,
            hop_samples=self._hop_size,
            chunk_duration_s=config.chunk_duration_s,
        )

        np = self._np
        probs: List[float] = []
        for frame in frame_iter:
            frame_np = np.asarray(frame, dtype=np.int16)
            probs.append(self._extract_prob(self._model.process(frame_np)))

        effective_cfg = VADConfig(
            backend=self.backend_name,
            threshold=config.threshold,
            neg_threshold=config.neg_threshold,
            min_speech_duration_ms=config.min_speech_duration_ms,
            max_speech_duration_s=config.max_speech_duration_s,
            min_silence_duration_ms=config.min_silence_duration_ms,
            speech_pad_ms=config.speech_pad_ms,
            window_size_samples=self._hop_size,
            sampling_rate=sr,
            chunk_duration_s=config.chunk_duration_s,
        )
        segments = _extract_segments_from_probs(probs, total_samples, effective_cfg)
        return VADResult(
            backend_name=self.backend_name,
            model_version=f"ten-vad-hop{self._hop_size}",
            sampling_rate=sr,
            duration_s=total_samples / float(sr),
            segments=segments,
            frame_probabilities=probs,
            frame_duration_s=self._hop_size / float(sr),
            supports_probabilities=True,
        )


class _GenericStatefulOnnxIssen:
    """Fallback ONNX Runtime wrapper for `issen-vad.onnx` when `issen_vad.py` is absent."""

    def __init__(self, onnx_path: Path) -> None:
        import numpy as np
        import onnxruntime as ort

        self._np = np
        self._session = ort.InferenceSession(
            str(onnx_path),
            providers=["CPUExecutionProvider"],
        )
        self._inputs = self._session.get_inputs()
        self._outputs = self._session.get_outputs()
        self._audio_input_name = self._inputs[0].name
        self._state_inputs = self._inputs[1:]
        self._states: Dict[str, Any] = {}
        self.reset_states()

    def reset_states(self) -> None:
        np = self._np
        self._states = {}
        for inp in self._state_inputs:
            shape = [dim if isinstance(dim, int) and dim > 0 else 1 for dim in inp.shape]
            dtype = np.int64 if "int64" in inp.type else np.float32
            self._states[inp.name] = np.zeros(shape, dtype=dtype)

    def speech_probability(self, frame_float32: Any) -> float:
        np = self._np
        audio_in = frame_float32
        expected_shape = self._inputs[0].shape
        if len(expected_shape) == 2 and audio_in.ndim == 1:
            audio_in = audio_in[np.newaxis, :]
        elif len(expected_shape) == 3 and audio_in.ndim == 1:
            audio_in = audio_in[np.newaxis, np.newaxis, :]

        feed = {self._audio_input_name: audio_in.astype(np.float32)}
        feed.update(self._states)
        outputs = self._session.run(None, feed)
        prob = float(np.asarray(outputs[0]).reshape(-1)[0])

        for state_inp, state_val in zip(self._state_inputs, outputs[1:]):
            self._states[state_inp.name] = state_val
        return prob


class IssenVADBackend(BaseVAD):
    """Experimental adapter for ISSEN VAD (`isseninc/issen-vad`, 40ms / 640-sample frames)."""

    backend_name = "issen"
    supports_probabilities = True
    _FRAME_SAMPLES = 640  # 40 ms @ 16 kHz

    def __init__(
        self,
        onnx_path: Optional[str] = None,
        model_loader: Optional[Callable[[], Any]] = None,
    ) -> None:
        default_onnx = Path(__file__).resolve().parent / "models" / "issen-vad.onnx"
        self._onnx_path = Path(onnx_path) if onnx_path else default_onnx
        self._model_loader = model_loader
        self._model: Any = None
        self._np: Any = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        if self._model is not None:
            return
        try:
            import numpy as np
        except ImportError as exc:
            raise VADModelLoadError("numpy is required for ISSEN VAD.") from exc
        self._np = np

        if self._model_loader is not None:
            self._model = self._model_loader()
            return

        if not self._onnx_path.exists():
            raise VADModelLoadError(
                "ISSEN VAD ONNX model not found. Download `issen-vad.onnx` from "
                "https://huggingface.co/isseninc/issen-vad and pass `--issen-onnx /path/to/issen-vad.onnx`."
            )

        try:
            import sys

            onnx_dir = str(self._onnx_path.parent)
            if onnx_dir not in sys.path:
                sys.path.insert(0, onnx_dir)
            from issen_vad import IssenVad  # type: ignore

            self._model = IssenVad(str(self._onnx_path))
            logger.info("Loaded ISSEN VAD via official IssenVad wrapper (%s)", self._onnx_path)
            return
        except ImportError:
            pass
        except Exception as exc:
            raise VADModelLoadError(f"Failed initializing IssenVad wrapper: {exc}") from exc

        try:
            self._model = _GenericStatefulOnnxIssen(self._onnx_path)
            logger.info("Loaded ISSEN VAD via onnxruntime (%s)", self._onnx_path)
        except Exception as exc:
            raise VADModelLoadError(f"Failed loading ISSEN ONNX model: {exc}") from exc

    def detect_speech(self, wav_path: str, config: VADConfig) -> VADResult:
        if not self.is_loaded:
            self.load()
        if hasattr(self._model, "reset_states"):
            self._model.reset_states()

        path = Path(wav_path)
        frame_iter, total_samples, sr = _stream_pcm16_frames(
            path,
            expected_sr=16000,
            hop_samples=self._FRAME_SAMPLES,
            chunk_duration_s=config.chunk_duration_s,
        )

        np = self._np
        scale = np.float32(1.0 / 32768.0)
        probs: List[float] = []
        for frame in frame_iter:
            frame_f32 = np.asarray(frame, dtype=np.float32) * scale
            probs.append(float(self._model.speech_probability(frame_f32)))

        effective_cfg = VADConfig(
            backend=self.backend_name,
            threshold=config.threshold,
            neg_threshold=config.neg_threshold,
            min_speech_duration_ms=config.min_speech_duration_ms,
            max_speech_duration_s=config.max_speech_duration_s,
            min_silence_duration_ms=config.min_silence_duration_ms,
            speech_pad_ms=config.speech_pad_ms,
            window_size_samples=self._FRAME_SAMPLES,
            sampling_rate=sr,
            chunk_duration_s=config.chunk_duration_s,
        )
        segments = _extract_segments_from_probs(probs, total_samples, effective_cfg)
        return VADResult(
            backend_name=self.backend_name,
            model_version="issen-vad-onnx",
            sampling_rate=sr,
            duration_s=total_samples / float(sr),
            segments=segments,
            frame_probabilities=probs,
            frame_duration_s=self._FRAME_SAMPLES / float(sr),
            supports_probabilities=True,
        )
