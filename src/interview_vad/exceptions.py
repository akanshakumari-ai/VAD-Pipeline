"""Custom exception hierarchy for the interview VAD pipeline."""


class InterviewVADError(Exception):
    """Base exception for all errors in the interview VAD pipeline."""


class AudioValidationError(InterviewVADError):
    """Raised when an input audio file is missing, unreadable, empty, or corrupted."""


class FFmpegNotFoundError(InterviewVADError):
    """Raised when FFmpeg/FFprobe is required for decoding/conversion but unavailable."""


class AudioPreprocessingError(InterviewVADError):
    """Raised when FFmpeg conversion or audio normalization fails."""


class VADModelLoadError(InterviewVADError):
    """Raised when the VAD model cannot be loaded or initialized."""


class VADBackendError(InterviewVADError):
    """Raised when VAD inference fails on preprocessed audio."""


class TranscriptionError(InterviewVADError):
    """Raised when optional speech transcription fails or its backend is missing."""

