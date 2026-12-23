"""Interview speech and silence analytics computation."""

from typing import List, Optional

from interview_vad.config import AnalyticsConfig, SegmentationConfig
from interview_vad.models import InterviewAnalytics, NonSpeechInterval, SpeechSegment


def compute_interview_analytics(
    total_duration_s: float,
    speech_segments: List[SpeechSegment],
    non_speech_intervals: List[NonSpeechInterval],
    segmentation_config: Optional[SegmentationConfig] = None,
    analytics_config: Optional[AnalyticsConfig] = None,
) -> InterviewAnalytics:
    """Compute interview-level speech, pause, and silence analytics."""
    seg_cfg = segmentation_config or SegmentationConfig()
    ana_cfg = analytics_config or AnalyticsConfig()
    ndigits = ana_cfg.round_decimals

    total_dur = max(0.0, float(total_duration_s))
    speech_durations = [max(0.0, s.duration_s) for s in speech_segments]
    speech_dur = min(total_dur, sum(speech_durations))
    non_speech_dur = max(0.0, total_dur - speech_dur)

    confirmed_silence_intervals = [
        iv for iv in non_speech_intervals if iv.confirmed_silence
    ]
    confirmed_silence_dur = min(
        non_speech_dur, sum(max(0.0, iv.duration_s) for iv in confirmed_silence_intervals)
    )
    ambient_non_speech_dur = max(0.0, non_speech_dur - confirmed_silence_dur)

    if total_dur > 0.0:
        speech_pct = (speech_dur / total_dur) * 100.0
        non_speech_pct = (non_speech_dur / total_dur) * 100.0
        confirmed_silence_pct = (confirmed_silence_dur / total_dur) * 100.0
        segments_per_min = len(speech_segments) / (total_dur / 60.0)
    else:
        speech_pct = 0.0
        non_speech_pct = 0.0
        confirmed_silence_pct = 0.0
        segments_per_min = 0.0

    if speech_durations:
        avg_speech_dur = sum(speech_durations) / len(speech_durations)
        min_speech_dur = min(speech_durations)
        max_speech_dur = max(speech_durations)
    else:
        avg_speech_dur = 0.0
        min_speech_dur = 0.0
        max_speech_dur = 0.0

    if non_speech_intervals:
        all_non_speech_durs = [max(0.0, iv.duration_s) for iv in non_speech_intervals]
        avg_non_speech_dur = sum(all_non_speech_durs) / len(all_non_speech_durs)
        longest_non_speech = max(all_non_speech_durs)
    else:
        avg_non_speech_dur = 0.0
        longest_non_speech = 0.0

    if seg_cfg.include_edge_intervals_in_longest_pause:
        pause_candidates = [max(0.0, iv.duration_s) for iv in non_speech_intervals]
    else:
        pause_candidates = [
            max(0.0, iv.duration_s)
            for iv in non_speech_intervals
            if iv.position == "inter_speech"
        ]
    longest_pause = max(pause_candidates) if pause_candidates else 0.0
    long_pause_count = sum(1 for iv in non_speech_intervals if iv.is_long_pause)

    return InterviewAnalytics(
        total_duration_s=round(total_dur, ndigits),
        speech_duration_s=round(speech_dur, ndigits),
        non_speech_duration_s=round(non_speech_dur, ndigits),
        confirmed_silence_duration_s=round(confirmed_silence_dur, ndigits),
        ambient_non_speech_duration_s=round(ambient_non_speech_dur, ndigits),
        speech_percentage=round(speech_pct, 2),
        non_speech_percentage=round(non_speech_pct, 2),
        confirmed_silence_percentage=round(confirmed_silence_pct, 2),
        speech_segment_count=len(speech_segments),
        non_speech_interval_count=len(non_speech_intervals),
        confirmed_silence_interval_count=len(confirmed_silence_intervals),
        long_pause_count=long_pause_count,
        avg_speech_segment_duration_s=round(avg_speech_dur, ndigits),
        min_speech_segment_duration_s=round(min_speech_dur, ndigits),
        max_speech_segment_duration_s=round(max_speech_dur, ndigits),
        avg_non_speech_duration_s=round(avg_non_speech_dur, ndigits),
        longest_pause_s=round(longest_pause, ndigits),
        longest_non_speech_interval_s=round(longest_non_speech, ndigits),
        speech_segments_per_minute=round(segments_per_min, 2),
    )

