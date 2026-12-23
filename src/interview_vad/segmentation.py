"""Speech segment post-processing, pause detection, and silence classification."""

import array
import logging
import math
from pathlib import Path
from typing import List, Optional, Tuple
import wave

from interview_vad.config import SegmentationConfig
from interview_vad.models import (
    NonSpeechInterval,
    RawSpeechSegment,
    SpeechSegment,
    VADResult,
)

logger = logging.getLogger("interview_vad.segmentation")

_SILENCE_FLOOR_DBFS = -120.0
_BOUNDARY_EPS_S = 1e-4


def _compute_interval_rms_dbfs(
    wav_path: Optional[str],
    start_s: float,
    end_s: float,
    chunk_samples: int = 16000 * 30,
) -> Optional[float]:
    """Compute RMS amplitude in dBFS for [start_s, end_s] from a 16-bit mono WAV."""
    if not wav_path or end_s <= start_s:
        return None
    path = Path(wav_path)
    if not path.exists():
        return None

    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        if wf.getsampwidth() != 2 or wf.getnchannels() != 1:
            return None

        start_idx = max(0, min(n_frames, int(round(start_s * sr))))
        end_idx = max(start_idx, min(n_frames, int(round(end_s * sr))))
        total = end_idx - start_idx
        if total <= 0:
            return _SILENCE_FLOOR_DBFS

        wf.setpos(start_idx)
        remaining = total
        sum_sq = 0.0
        scale = 1.0 / 32768.0

        while remaining > 0:
            to_read = min(remaining, chunk_samples)
            raw = wf.readframes(to_read)
            if not raw:
                break
            samples = array.array("h")
            samples.frombytes(raw)
            for sample in samples:
                norm = sample * scale
                sum_sq += norm * norm
            remaining -= len(samples)

    rms = math.sqrt(sum_sq / float(total)) if total > 0 else 0.0
    if rms <= 1e-12:
        return _SILENCE_FLOOR_DBFS
    return round(max(_SILENCE_FLOOR_DBFS, 20.0 * math.log10(rms)), 2)


def _probability_stats_for_range(
    frame_probs: Optional[List[float]],
    frame_duration_s: float,
    start_s: float,
    end_s: float,
) -> Tuple[Optional[float], Optional[float]]:
    """Compute mean and max speech probability across frames overlapping [start_s, end_s]."""
    if not frame_probs or frame_duration_s <= 0 or end_s <= start_s:
        return None, None
    start_idx = max(0, int(math.floor(start_s / frame_duration_s)))
    end_idx = min(len(frame_probs), max(start_idx + 1, int(math.ceil(end_s / frame_duration_s))))
    window = frame_probs[start_idx:end_idx]
    if not window:
        return None, None
    return round(sum(window) / len(window), 4), round(max(window), 4)


def _merge_close_segments(
    segments: List[RawSpeechSegment],
    total_duration_s: float,
    merge_gap_s: float,
) -> List[RawSpeechSegment]:
    """Clamp segments to recording bounds and merge overlapping or closely spaced gaps."""
    cleaned: List[RawSpeechSegment] = []
    for seg in segments:
        start = max(0.0, min(total_duration_s, seg.start_s))
        end = max(0.0, min(total_duration_s, seg.end_s))
        if end - start > _BOUNDARY_EPS_S:
            cleaned.append(
                RawSpeechSegment(
                    start_s=start,
                    end_s=end,
                    mean_probability=seg.mean_probability,
                    max_probability=seg.max_probability,
                )
            )

    if not cleaned:
        return []

    cleaned.sort(key=lambda s: (s.start_s, s.end_s))
    merged: List[RawSpeechSegment] = [cleaned[0]]

    for current in cleaned[1:]:
        prev = merged[-1]
        gap = current.start_s - prev.end_s
        if gap <= merge_gap_s:
            prev_dur = max(_BOUNDARY_EPS_S, prev.end_s - prev.start_s)
            curr_dur = max(_BOUNDARY_EPS_S, current.end_s - current.start_s)
            if prev.mean_probability is not None and current.mean_probability is not None:
                mean_prob = (
                    prev.mean_probability * prev_dur + current.mean_probability * curr_dur
                ) / (prev_dur + curr_dur)
            else:
                mean_prob = prev.mean_probability or current.mean_probability

            if prev.max_probability is not None and current.max_probability is not None:
                max_prob = max(prev.max_probability, current.max_probability)
            else:
                max_prob = prev.max_probability or current.max_probability

            merged[-1] = RawSpeechSegment(
                start_s=prev.start_s,
                end_s=max(prev.end_s, current.end_s),
                mean_probability=round(mean_prob, 4) if mean_prob is not None else None,
                max_probability=round(max_prob, 4) if max_prob is not None else None,
            )
        else:
            merged.append(current)

    return merged


def _classify_non_speech(
    rms_dbfs: Optional[float],
    mean_probability: Optional[float],
    max_probability: Optional[float],
    config: SegmentationConfig,
) -> Tuple[bool, str]:
    """Distinguish confirmed silence from non-speech audio (noise, breathing, music)."""
    checks: List[bool] = []
    if rms_dbfs is not None:
        checks.append(rms_dbfs <= config.silence_rms_dbfs_threshold)
    prob_for_silence = mean_probability if mean_probability is not None else max_probability
    if prob_for_silence is not None:
        checks.append(prob_for_silence <= config.silence_prob_threshold)

    if not checks:
        return False, "non_speech_audio"

    is_confirmed_silence = all(checks)
    classification = "confirmed_silence" if is_confirmed_silence else "non_speech_audio"
    return is_confirmed_silence, classification


def build_segments_and_intervals(
    vad_result: VADResult,
    wav_path: Optional[str] = None,
    config: Optional[SegmentationConfig] = None,
) -> Tuple[List[SpeechSegment], List[NonSpeechInterval]]:
    """Generate final speech segments and non-speech intervals from raw VAD output."""
    cfg = config or SegmentationConfig()
    total_duration = max(0.0, vad_result.duration_s)
    merge_gap_s = cfg.merge_gap_ms / 1000.0
    min_seg_s = cfg.min_segment_duration_ms / 1000.0

    merged_raw = _merge_close_segments(vad_result.segments, total_duration, merge_gap_s)

    speech_segments: List[SpeechSegment] = []
    seg_id = 1
    for raw_seg in merged_raw:
        dur = raw_seg.end_s - raw_seg.start_s
        if dur + _BOUNDARY_EPS_S < min_seg_s:
            continue

        mean_prob, max_prob = _probability_stats_for_range(
            vad_result.frame_probabilities,
            vad_result.frame_duration_s,
            raw_seg.start_s,
            raw_seg.end_s,
        )
        if mean_prob is None:
            mean_prob = raw_seg.mean_probability
        if max_prob is None:
            max_prob = raw_seg.max_probability

        rms_dbfs = _compute_interval_rms_dbfs(wav_path, raw_seg.start_s, raw_seg.end_s)
        if (
            rms_dbfs is not None
            and cfg.min_speech_rms_dbfs is not None
            and rms_dbfs < cfg.min_speech_rms_dbfs
        ):
            logger.debug(
                "Dropping low-energy speech candidate %.3f-%.3fs (%.2f dBFS < %.2f dBFS)",
                raw_seg.start_s,
                raw_seg.end_s,
                rms_dbfs,
                cfg.min_speech_rms_dbfs,
            )
            continue

        speech_segments.append(
            SpeechSegment(
                id=seg_id,
                start_s=round(raw_seg.start_s, 3),
                end_s=round(raw_seg.end_s, 3),
                duration_s=round(dur, 3),
                mean_probability=mean_prob,
                max_probability=max_prob,
                rms_dbfs=rms_dbfs,
            )
        )
        seg_id += 1

    # Derive non-speech intervals across [0, total_duration]
    raw_gaps: List[Tuple[float, float, str]] = []
    if total_duration > _BOUNDARY_EPS_S:
        if not speech_segments:
            raw_gaps.append((0.0, total_duration, "entire_recording"))
        else:
            if speech_segments[0].start_s > _BOUNDARY_EPS_S:
                raw_gaps.append((0.0, speech_segments[0].start_s, "leading"))
            for idx in range(len(speech_segments) - 1):
                gap_start = speech_segments[idx].end_s
                gap_end = speech_segments[idx + 1].start_s
                if gap_end - gap_start > _BOUNDARY_EPS_S:
                    raw_gaps.append((gap_start, gap_end, "inter_speech"))
            if total_duration - speech_segments[-1].end_s > _BOUNDARY_EPS_S:
                raw_gaps.append((speech_segments[-1].end_s, total_duration, "trailing"))

    non_speech_intervals: List[NonSpeechInterval] = []
    for idx, (gap_start, gap_end, position) in enumerate(raw_gaps, start=1):
        dur = gap_end - gap_start
        mean_prob, max_prob = _probability_stats_for_range(
            vad_result.frame_probabilities,
            vad_result.frame_duration_s,
            gap_start,
            gap_end,
        )
        rms_dbfs = _compute_interval_rms_dbfs(wav_path, gap_start, gap_end)
        confirmed_silence, classification = _classify_non_speech(
            rms_dbfs, mean_prob, max_prob, cfg
        )
        counts_as_pause = (
            position == "inter_speech" or cfg.include_edge_intervals_in_longest_pause
        )
        is_long_pause = counts_as_pause and (dur >= cfg.long_pause_threshold_s)

        non_speech_intervals.append(
            NonSpeechInterval(
                id=idx,
                start_s=round(gap_start, 3),
                end_s=round(gap_end, 3),
                duration_s=round(dur, 3),
                position=position,
                is_long_pause=is_long_pause,
                classification=classification,
                confirmed_silence=confirmed_silence,
                rms_dbfs=rms_dbfs,
                mean_probability=mean_prob,
                max_probability=max_prob,
            )
        )

    logger.debug(
        "Generated %d speech segments and %d non-speech intervals over %.2fs",
        len(speech_segments),
        len(non_speech_intervals),
        total_duration,
    )
    return speech_segments, non_speech_intervals

