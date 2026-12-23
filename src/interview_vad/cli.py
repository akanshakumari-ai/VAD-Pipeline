"""Command-line interface for the standalone Interview VAD pipeline."""

import argparse
import json
import sys
from typing import List, Optional

from interview_vad.config import (
    PipelineConfig,
    PreprocessingConfig,
    SegmentationConfig,
    TranscriptionConfig,
    VADConfig,
)
from interview_vad.exceptions import InterviewVADError
from interview_vad.logging_utils import configure_logging
from interview_vad.pipeline import InterviewVADPipeline
from interview_vad.reporter import format_text_report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="interview-vad",
        description="Analyze interview recordings with Silero VAD and output speech/silence analytics.",
    )
    parser.add_argument(
        "input_audio",
        help="Path to the interview audio file (WAV, MP3, WEBM, M4A, OGG, FLAC, etc.).",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="Path to save the output JSON report (default: <input_stem>_vad.json).",
    )
    parser.add_argument("--threshold", type=float, default=0.45, help="Speech probability threshold (0-1).")
    parser.add_argument(
        "--neg-threshold",
        type=float,
        default=None,
        help="Negative hysteresis threshold (default: max(0.05, threshold - 0.15)).",
    )
    parser.add_argument(
        "--min-speech-ms",
        type=int,
        default=120,
        help="Minimum speech duration in ms (lower values preserve short 'Yes'/'No' responses).",
    )
    parser.add_argument(
        "--min-silence-ms",
        type=int,
        default=300,
        help="Minimum silence duration in ms to split speech segments.",
    )
    parser.add_argument(
        "--speech-pad-ms",
        type=int,
        default=100,
        help="Padding added to the start and end of speech segments in ms.",
    )
    parser.add_argument(
        "--merge-gap-ms",
        type=int,
        default=250,
        help="Merge adjacent speech segments separated by <= this gap in ms.",
    )
    parser.add_argument(
        "--long-pause-s",
        type=float,
        default=1.5,
        help="Minimum duration in seconds for an inter-speech gap to count as a long pause.",
    )
    parser.add_argument(
        "--silence-rms-dbfs",
        type=float,
        default=-45.0,
        help="RMS dBFS ceiling to classify a non-speech interval as confirmed silence.",
    )
    parser.add_argument(
        "--min-speech-rms-dbfs",
        type=float,
        default=-50.0,
        help="Minimum RMS dBFS required for a detected speech segment (filters faint room noise).",
    )
    parser.add_argument(
        "--onnx",
        action="store_true",
        help="Use Silero VAD ONNX runtime instead of PyTorch JIT.",
    )
    parser.add_argument(
        "--chunk-duration-s",
        type=float,
        default=60.0,
        help="Chunk duration in seconds for streaming long recordings.",
    )
    parser.add_argument(
        "--keep-temp",
        action="store_true",
        help="Keep temporary converted 16 kHz mono WAV files.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity.",
    )
    parser.add_argument(
        "--log-file",
        default=None,
        help="Optional path to write logs to a file.",
    )
    parser.add_argument(
        "--print-json",
        action="store_true",
        help="Print the resulting JSON payload to stdout.",
    )
    parser.add_argument(
        "--timeline",
        action="store_true",
        help="Print a human-readable chronological speech/no-speech timeline report.",
    )
    parser.add_argument(
        "--transcribe",
        action="store_true",
        help="Transcribe detected speech segments using local Whisper (requires faster-whisper or openai-whisper).",
    )
    parser.add_argument(
        "--whisper-model",
        default="base",
        help="Whisper model size when --transcribe is enabled (default: base).",
    )
    parser.add_argument(
        "--language",
        default=None,
        help="Optional language code for Whisper transcription (e.g., en).",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logger = configure_logging(level=args.log_level, log_file=args.log_file)

    output_path = args.output
    if output_path is None:
        from pathlib import Path

        src = Path(args.input_audio)
        output_path = str(src.with_name(f"{src.stem}_vad.json"))

    try:
        config = PipelineConfig(
            preprocessing=PreprocessingConfig(keep_temp_files=args.keep_temp),
            vad=VADConfig(
                threshold=args.threshold,
                neg_threshold=args.neg_threshold,
                min_speech_duration_ms=args.min_speech_ms,
                min_silence_duration_ms=args.min_silence_ms,
                speech_pad_ms=args.speech_pad_ms,
                use_onnx=args.onnx,
                chunk_duration_s=args.chunk_duration_s,
            ),
            segmentation=SegmentationConfig(
                merge_gap_ms=args.merge_gap_ms,
                long_pause_threshold_s=args.long_pause_s,
                silence_rms_dbfs_threshold=args.silence_rms_dbfs,
                min_speech_rms_dbfs=args.min_speech_rms_dbfs,
            ),
            transcription=TranscriptionConfig(
                enabled=args.transcribe,
                model_size=args.whisper_model,
                language=args.language,
            ),
        )
        pipeline = InterviewVADPipeline(config=config)
        result = pipeline.analyze(args.input_audio, output_json_path=output_path)
        if args.timeline:
            print(format_text_report(result))
        if args.print_json:
            print(json.dumps(result.to_dict(), indent=2, allow_nan=False))
        return 0
    except (InterviewVADError, ValueError) as exc:
        logger.error("Pipeline failed: %s", exc)
        return 1
    except Exception as exc:  # pragma: no cover - defensive top-level CLI guard
        logger.exception("Unexpected error during VAD analysis: %s", exc)
        return 2


if __name__ == "__main__":
    sys.exit(main())

