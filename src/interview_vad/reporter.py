"""Human-readable timeline formatting for interview VAD analysis results."""

from typing import Any, Dict, List, Optional

from interview_vad.models import (
    InterviewAnalysisResult,
    NonSpeechInterval,
    SpeechSegment,
)


def build_timeline_entries(result: InterviewAnalysisResult) -> List[Dict[str, Any]]:
    """Merge speech segments and non-speech intervals into chronological entries."""
    entries: List[Dict[str, Any]] = []

    for seg in result.speech_segments:
        details: List[str] = [f"{seg.duration_s:.2f}s"]
        if seg.mean_probability is not None:
            details.append(f"prob {seg.mean_probability:.2f}")
        if seg.rms_dbfs is not None:
            details.append(f"{seg.rms_dbfs:.1f} dBFS")
        label = (
            f'speech detected ("{seg.transcript}")'
            if seg.transcript
            else "speech detected"
        )
        entries.append(
            {
                "kind": "speech",
                "id": seg.id,
                "start_s": seg.start_s,
                "end_s": seg.end_s,
                "duration_s": seg.duration_s,
                "label": label,
                "transcript": seg.transcript,
                "details": ", ".join(details),
                "mean_probability": seg.mean_probability,
                "max_probability": seg.max_probability,
                "rms_dbfs": seg.rms_dbfs,
                "is_long_pause": False,
                "confirmed_silence": False,
            }
        )

    for iv in result.non_speech_intervals:
        silence_label = (
            "confirmed silence" if iv.confirmed_silence else "non-speech audio"
        )
        details = [silence_label, f"{iv.duration_s:.2f}s"]
        if iv.is_long_pause:
            details.append("long pause")
        if iv.rms_dbfs is not None:
            details.append(f"{iv.rms_dbfs:.1f} dBFS")
        entries.append(
            {
                "kind": "non_speech",
                "id": iv.id,
                "start_s": iv.start_s,
                "end_s": iv.end_s,
                "duration_s": iv.duration_s,
                "label": "no speech detected",
                "details": ", ".join(details),
                "position": iv.position,
                "classification": iv.classification,
                "mean_probability": iv.mean_probability,
                "max_probability": iv.max_probability,
                "rms_dbfs": iv.rms_dbfs,
                "is_long_pause": iv.is_long_pause,
                "confirmed_silence": iv.confirmed_silence,
            }
        )

    entries.sort(key=lambda item: (item["start_s"], item["end_s"], item["kind"]))
    return entries


def format_timeline_lines(result: InterviewAnalysisResult) -> List[str]:
    """Format chronological timeline lines such as `0.10-2.00 - speech detected (...)`."""
    lines: List[str] = []
    for entry in build_timeline_entries(result):
        lines.append(
            f"{entry['start_s']:.2f}-{entry['end_s']:.2f} - "
            f"{entry['label']} ({entry['details']})"
        )
    return lines


def format_text_report(
    result: InterviewAnalysisResult,
    source_label: Optional[str] = None,
) -> str:
    """Render a complete human-readable timeline and analytics report for a recording."""
    meta = result.metadata
    ana = result.analytics
    name = source_label or (meta.file_name if meta else "recording")

    header: List[str] = [f"=== Interview VAD Report: {name} ==="]
    if meta:
        header.append(
            f"Format: {meta.file_format} | Original: {meta.original_sample_rate} Hz, "
            f"{meta.original_channels} ch | Duration: {meta.duration_s:.2f}s"
        )
    if ana:
        header.append(
            f"Speech: {ana.speech_duration_s:.2f}s ({ana.speech_percentage:.1f}%) across "
            f"{ana.speech_segment_count} segments | "
            f"Non-speech: {ana.non_speech_duration_s:.2f}s ({ana.non_speech_percentage:.1f}%)"
        )
        header.append(
            f"Avg segment: {ana.avg_speech_segment_duration_s:.2f}s | "
            f"Longest pause: {ana.longest_pause_s:.2f}s | "
            f"Segments/min: {ana.speech_segments_per_minute:.2f}"
        )

    timeline = format_timeline_lines(result)
    if not timeline:
        timeline = ["(No audio intervals detected)"]

    return "\n".join(header + ["", "Timeline:"] + timeline)

