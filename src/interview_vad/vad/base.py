"""VAD backend abstraction and registry for extensible voice activity detection."""

from abc import ABC, abstractmethod
from typing import Callable, Dict, Type

from interview_vad.config import VADConfig
from interview_vad.models import VADResult


class BaseVAD(ABC):
    """Abstract base class for pluggable VAD backends."""

    backend_name: str = "base"
    supports_probabilities: bool = False

    @property
    @abstractmethod
    def is_loaded(self) -> bool:
        """Return True when the underlying VAD model is loaded and ready."""

    @abstractmethod
    def load(self) -> None:
        """Load the VAD model once into memory (idempotent)."""

    @abstractmethod
    def detect_speech(self, wav_path: str, config: VADConfig) -> VADResult:
        """Run VAD on a normalized mono 16-bit PCM WAV file."""


_VAD_REGISTRY: Dict[str, Type[BaseVAD]] = {}


def register_vad_backend(name: str) -> Callable[[Type[BaseVAD]], Type[BaseVAD]]:
    """Decorator to register a VAD backend implementation by name."""

    def _decorator(cls: Type[BaseVAD]) -> Type[BaseVAD]:
        _VAD_REGISTRY[name.lower()] = cls
        return cls

    return _decorator


def create_vad_backend(name: str, **kwargs) -> BaseVAD:
    """Instantiate a registered VAD backend by name."""
    key = name.lower()
    if key not in _VAD_REGISTRY:
        available = ", ".join(sorted(_VAD_REGISTRY)) or "<none>"
        raise ValueError(
            f"Unknown VAD backend '{name}'. Available backends: {available}"
        )
    return _VAD_REGISTRY[key](**kwargs)


def list_vad_backends() -> list[str]:
    """Return sorted names of registered VAD backends."""
    return sorted(_VAD_REGISTRY.keys())

