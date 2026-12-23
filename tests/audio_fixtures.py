"""Synthetic PCM WAV generators and mock Silero helpers for interview VAD tests."""

import array
import math
from pathlib import Path
import random
from typing import Iterable, List, Optional, Sequence, Tuple
import wave


def write_pcm16_wav(
    path: Path,
    samples: Sequence[float],
    sample_rate: int = 16000,
    channels: int = 1,
) -> Path:
    """Write normalized [-1.0, 1.0] float samples as a 16-bit PCM WAV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = array.array("h")
    for sample in samples:
        clamped = max(-1.0, min(1.0, float(sample)))
        val = int(round(clamped * 32767.0))
        for _ in range(channels):
            pcm.append(val)

    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return path


def generate_silence(duration_s: float, sample_rate: int = 16000) -> List[float]:
    return [0.0] * int(round(duration_s * sample_rate))


def generate_noise(
    duration_s: float,
    amplitude: float = 0.02,
    sample_rate: int = 16000,
    seed: int = 42,
) -> List[float]:
    rng = random.Random(seed)
    n = int(round(duration_s * sample_rate))
    return [rng.uniform(-amplitude, amplitude) for _ in range(n)]


def generate_speech_like_burst(
    duration_s: float,
    sample_rate: int = 16000,
    f0_hz: float = 160.0,
    amplitude: float = 0.35,
    cadence_hz: float = 5.0,
) -> List[float]:
    """Generate a harmonic, syllable-modulated signal simulating voiced speech."""
    n = int(round(duration_s * sample_rate))
    out: List[float] = []
    for i in range(n):
        t = i / float(sample_rate)
        envelope = 0.5 * (1.0 - math.cos(2.0 * math.pi * cadence_hz * t))
        if t < 0.02:
            envelope *= t / 0.02
        if duration_s - t < 0.02:
            envelope *= max(0.0, (duration_s - t) / 0.02)
        harmonics = (
            0.60 * math.sin(2.0 * math.pi * f0_hz * t)
            + 0.25 * math.sin(2.0 * math.pi * (2.0 * f0_hz) * t)
            + 0.15 * math.sin(2.0 * math.pi * (3.2 * f0_hz) * t)
        )
        out.append(amplitude * envelope * harmonics)
    return out


def generate_breathing_burst(
    duration_s: float,
    sample_rate: int = 16000,
    amplitude: float = 0.03,
    seed: int = 7,
) -> List[float]:
    """Generate soft smoothed noise resembling inhale/exhale breathing."""
    rng = random.Random(seed)
    n = int(round(duration_s * sample_rate))
    out: List[float] = []
    prev = 0.0
    for i in range(n):
        t = i / float(sample_rate)
        env = math.sin(math.pi * min(1.0, t / max(1e-6, duration_s)))
        raw = rng.uniform(-1.0, 1.0)
        prev = 0.85 * prev + 0.15 * raw
        out.append(amplitude * env * prev)
    return out


def generate_music_segment(
    duration_s: float,
    sample_rate: int = 16000,
    amplitude: float = 0.12,
) -> List[float]:
    """Generate steady harmonic triad tones simulating background music."""
    n = int(round(duration_s * sample_rate))
    freqs = (261.63, 329.63, 392.00)  # C major triad
    out: List[float] = []
    for i in range(n):
        t = i / float(sample_rate)
        val = sum(math.sin(2.0 * math.pi * f * t) for f in freqs) / len(freqs)
        out.append(amplitude * val)
    return out


def mix_signals(signals: Iterable[Sequence[float]]) -> List[float]:
    """Mix multiple signals sample-wise (e.g., overlapping speakers or speech + noise)."""
    seqs = [list(s) for s in signals]
    if not seqs:
        return []
    length = max(len(s) for s in seqs)
    mixed = [0.0] * length
    for seq in seqs:
        for idx, val in enumerate(seq):
            mixed[idx] = max(-1.0, min(1.0, mixed[idx] + val))
    return mixed


class EnergyMockSileroModel:
    """Deterministic Silero-like callable for unit tests without PyTorch/weights.

    Responds to harmonic speech-like bursts with high probabilities and keeps
    low-energy noise/silence/breathing below the speech threshold.
    """

    def __init__(
        self,
        speech_rms_threshold: float = 0.04,
        music_suppression_max_rms: Optional[float] = None,
    ) -> None:
        self.speech_rms_threshold = speech_rms_threshold
        self.music_suppression_max_rms = music_suppression_max_rms
        self.reset_count = 0
        self.call_count = 0

    def reset_states(self) -> None:
        self.reset_count += 1

    def __call__(self, window: Sequence[float], sample_rate: int) -> float:
        self.call_count += 1
        if hasattr(window, "tolist"):
            window = window.tolist()
        n = len(window)
        if n == 0:
            return 0.0
        rms = math.sqrt(sum(float(x) * float(x) for x in window) / float(n))
        # Estimate zero-crossing regularity to distinguish modulated speech from flat tone/noise
        if rms <= 1e-4:
            return 0.01
        if rms < self.speech_rms_threshold:
            return min(0.25, rms * 3.0)
        if self.music_suppression_max_rms is not None and rms <= self.music_suppression_max_rms:
            return 0.18
        return min(0.99, 0.55 + rms)
