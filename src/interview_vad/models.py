"""Structured data models for pipeline inputs, intermediate outputs, and final JSON."""

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import math
from typing import Any, Dict, List, Optional


def _json_safe(value: Any) -> Any:
    """Recursively convert non-finite floats (Inf/NaN) to None for strict RFC-8259 JSON."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    return value


@dataclass
class AudioMetadata:
    """Metadata describing the original recording and normalized audio."""

    original_path: str
    file_name: str
    file_format: str
    file_size_bytes: int
    original_sample_rate: int
    original_channels: int
    original_codec: Optional[str]
    processed_sample_rate: int
    processed_channels: int
    duration_s: float
    total_samples: int
    converted_via_ffmpeg: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PreprocessedAudio:
    """Result of the preprocessing stage pointing to normalized 16 kHz mono WAV."""

    metadata: AudioMetadata
    processed_wav_path: str
    is_temporary: bool = True


@dataclass
class RawSpeechSegment:
    """Raw speech timestamp interval returned by a VAD backend."""

    start_s: float
    end_s: float
    mean_probability: Optional[float] = None
    max_probability: Optional[float] = None


@dataclass
class VADResult:
    """Output of a VAD backend run on normalized audio."""

    backend_name: str
    model_version: Optional[str]
    sampling_rate: int
    duration_s: float
    segments: List[RawSpeechSegment]
    frame_probabilities: Optional[List[float]] = None
    frame_duration_s: float = 0.032
    supports_probabilities: bool = True


@dataclass
class SpeechSegment:
    """Final post-processed speech segment with acoustic and probability metadata."""

    id: int
    start_s: float
    end_s: float
    duration_s: float
    mean_probability: Optional[float] = None
    max_probability: Optional[float] = None
    rms_dbfs: Optional[float] = None
    transcript: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class NonSpeechInterval:
    """Non-speech gap or edge interval between/around speech segments."""

    id: int
    start_s: float
    end_s: float
    duration_s: float
    position: str  # "leading" | "inter_speech" | "trailing"
    is_long_pause: bool
    classification: str  # "confirmed_silence" | "non_speech_audio"
    confirmed_silence: bool
    rms_dbfs: Optional[float] = None
    mean_probability: Optional[float] = None
    max_probability: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class InterviewAnalytics:
    """Aggregated interview speech and silence metrics."""

    total_duration_s: float
    speech_duration_s: float
    non_speech_duration_s: float
    confirmed_silence_duration_s: float
    ambient_non_speech_duration_s: float
    speech_percentage: float
    non_speech_percentage: float
    confirmed_silence_percentage: float
    speech_segment_count: int
    non_speech_interval_count: int
    confirmed_silence_interval_count: int
    long_pause_count: int
    avg_speech_segment_duration_s: float
    min_speech_segment_duration_s: float
    max_speech_segment_duration_s: float
    avg_non_speech_duration_s: float
    longest_pause_s: float
    longest_non_speech_interval_s: float
    speech_segments_per_minute: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class InterviewAnalysisResult:
    """Complete structured output saved to JSON for an analyzed interview recording."""

    schema_version: str = "1.0.0"
    generated_at_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    metadata: Optional[AudioMetadata] = None
    vad_config: Dict[str, Any] = field(default_factory=dict)
    speech_segments: List[SpeechSegment] = field(default_factory=list)
    non_speech_intervals: List[NonSpeechInterval] = field(default_factory=list)
    analytics: Optional[InterviewAnalytics] = None

    def to_dict(self) -> Dict[str, Any]:
        return _json_safe(
            {
                "schema_version": self.schema_version,
                "generated_at_utc": self.generated_at_utc,
                "metadata": self.metadata.to_dict() if self.metadata else None,
                "vad_config": self.vad_config,
                "speech_segments": [seg.to_dict() for seg in self.speech_segments],
                "non_speech_intervals": [iv.to_dict() for iv in self.non_speech_intervals],
                "analytics": self.analytics.to_dict() if self.analytics else None,
            }
        )

