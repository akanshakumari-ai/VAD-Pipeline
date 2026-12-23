"""Configuration dataclasses for preprocessing, VAD, segmentation, and analytics."""

from dataclasses import dataclass, field
from typing import Optional


SUPPORTED_AUDIO_EXTENSIONS = frozenset(
    {
        ".wav",
        ".mp3",
        ".webm",
        ".m4a",
        ".aac",
        ".ogg",
        ".opus",
        ".flac",
        ".mp4",
        ".mkv",
        ".wma",
        ".aiff",
        ".aif",
    }
)


@dataclass
class PreprocessingConfig:
    """Configuration for audio validation and FFmpeg normalization."""

    target_sample_rate: int = 16000
    target_channels: int = 1
    ffmpeg_binary: str = "ffmpeg"
    ffprobe_binary: str = "ffprobe"
    keep_temp_files: bool = False
    temp_dir: Optional[str] = None
    max_file_size_bytes: Optional[int] = None


@dataclass
class VADConfig:
    """Configuration for VAD inference.

    Defaults are tuned for interview audio so brief backchannels and short
    responses ("Yes", "No", "Okay") are preserved while micro-glitches are ignored.
    """

    backend: str = "silero"
    threshold: float = 0.45
    neg_threshold: Optional[float] = None
    min_speech_duration_ms: int = 120
    max_speech_duration_s: float = float("inf")
    min_silence_duration_ms: int = 300
    speech_pad_ms: int = 100
    window_size_samples: int = 512
    sampling_rate: int = 16000
    use_onnx: bool = False
    chunk_duration_s: float = 60.0
    num_threads: int = 1

    def __post_init__(self) -> None:
        if not 0.0 < self.threshold < 1.0:
            raise ValueError(f"threshold must be in (0, 1), got {self.threshold}")
        if self.neg_threshold is not None and not 0.0 <= self.neg_threshold < self.threshold:
            raise ValueError(
                f"neg_threshold must be in [0, threshold), got {self.neg_threshold}"
            )
        if self.min_speech_duration_ms < 0:
            raise ValueError("min_speech_duration_ms must be >= 0")
        if self.min_silence_duration_ms < 0:
            raise ValueError("min_silence_duration_ms must be >= 0")
        if self.speech_pad_ms < 0:
            raise ValueError("speech_pad_ms must be >= 0")
        if self.sampling_rate not in (8000, 16000):
            raise ValueError(f"sampling_rate must be 8000 or 16000, got {self.sampling_rate}")
        if self.chunk_duration_s <= 0:
            raise ValueError("chunk_duration_s must be > 0")


@dataclass
class SegmentationConfig:
    """Configuration for speech segment post-processing and silence classification."""

    merge_gap_ms: int = 250
    min_segment_duration_ms: int = 100
    min_speech_rms_dbfs: Optional[float] = -50.0
    long_pause_threshold_s: float = 1.5
    include_edge_intervals_in_longest_pause: bool = False
    silence_rms_dbfs_threshold: float = -45.0
    silence_prob_threshold: float = 0.25

    def __post_init__(self) -> None:
        if self.merge_gap_ms < 0:
            raise ValueError("merge_gap_ms must be >= 0")
        if self.min_segment_duration_ms < 0:
            raise ValueError("min_segment_duration_ms must be >= 0")
        if self.long_pause_threshold_s <= 0:
            raise ValueError("long_pause_threshold_s must be > 0")
        if not 0.0 <= self.silence_prob_threshold <= 1.0:
            raise ValueError("silence_prob_threshold must be in [0, 1]")


@dataclass
class AnalyticsConfig:
    """Configuration for interview analytics computation."""

    round_decimals: int = 3


@dataclass
class TranscriptionConfig:
    """Optional speech-to-text transcription for detected VAD speech intervals."""

    enabled: bool = False
    model_size: str = "base"
    language: Optional[str] = None
    device: str = "cpu"
    compute_type: str = "int8"


@dataclass
class PipelineConfig:
    """Top-level configuration aggregating all pipeline stages."""

    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    vad: VADConfig = field(default_factory=VADConfig)
    segmentation: SegmentationConfig = field(default_factory=SegmentationConfig)
    analytics: AnalyticsConfig = field(default_factory=AnalyticsConfig)
    transcription: TranscriptionConfig = field(default_factory=TranscriptionConfig)

