"""End-to-end orchestrator tying preprocessing, VAD, segmentation, and analytics together."""

from dataclasses import asdict
import json
import logging
from pathlib import Path
from typing import Optional, Union

from interview_vad.analytics import compute_interview_analytics
from interview_vad.config import PipelineConfig
from interview_vad.models import InterviewAnalysisResult
from interview_vad.preprocessing import preprocessed_audio_context
from interview_vad.segmentation import build_segments_and_intervals
from interview_vad.transcriber import BaseTranscriber, WhisperTranscriber
from interview_vad.vad import BaseVAD, create_vad_backend

logger = logging.getLogger("interview_vad.pipeline")


class InterviewVADPipeline:
    """Standalone pipeline for analyzing uploaded interview audio recordings.

    Loads the configured VAD backend once and reuses it across recordings.
    """

    def __init__(
        self,
        config: Optional[PipelineConfig] = None,
        vad_backend: Optional[BaseVAD] = None,
        transcriber: Optional[BaseTranscriber] = None,
        eager_load: bool = True,
    ) -> None:
        self.config = config or PipelineConfig()
        if vad_backend is not None:
            self._vad = vad_backend
        else:
            self._vad = create_vad_backend(
                self.config.vad.backend,
                use_onnx=self.config.vad.use_onnx,
                num_threads=self.config.vad.num_threads,
            )

        self._transcriber: Optional[BaseTranscriber] = transcriber
        self._custom_transcriber: bool = transcriber is not None
        self._transcriber_model_size: Optional[str] = None
        if eager_load and not self._vad.is_loaded:
            self._vad.load()
        if eager_load and self.config.transcription.enabled:
            self._ensure_transcriber().load()

    def _ensure_transcriber(self) -> BaseTranscriber:
        tcfg = self.config.transcription
        if self._transcriber is None or (
            not self._custom_transcriber and self._transcriber_model_size != tcfg.model_size
        ):
            self._transcriber = WhisperTranscriber(
                model_size=tcfg.model_size,
                device=tcfg.device,
                compute_type=tcfg.compute_type,
            )
            self._transcriber_model_size = tcfg.model_size
        return self._transcriber

    @property
    def vad_backend(self) -> BaseVAD:
        return self._vad

    def analyze(
        self,
        input_path: Union[str, Path],
        output_json_path: Optional[Union[str, Path]] = None,
    ) -> InterviewAnalysisResult:
        """Analyze an interview audio file and optionally write structured JSON output."""
        if not self._vad.is_loaded:
            self._vad.load()

        src_path = Path(input_path)
        logger.info("Starting interview VAD analysis for '%s'", src_path)

        with preprocessed_audio_context(src_path, self.config.preprocessing) as prep:
            vad_result = self._vad.detect_speech(prep.processed_wav_path, self.config.vad)
            speech_segments, non_speech_intervals = build_segments_and_intervals(
                vad_result=vad_result,
                wav_path=prep.processed_wav_path,
                config=self.config.segmentation,
            )
            if self.config.transcription.enabled and speech_segments:
                transcriber = self._ensure_transcriber()
                transcriber.transcribe_segments(
                    wav_path=prep.processed_wav_path,
                    segments=speech_segments,
                    config=self.config.transcription,
                )
            analytics = compute_interview_analytics(
                total_duration_s=prep.metadata.duration_s,
                speech_segments=speech_segments,
                non_speech_intervals=non_speech_intervals,
                segmentation_config=self.config.segmentation,
                analytics_config=self.config.analytics,
            )
            result = InterviewAnalysisResult(
                metadata=prep.metadata,
                vad_config=asdict(self.config.vad),
                speech_segments=speech_segments,
                non_speech_intervals=non_speech_intervals,
                analytics=analytics,
            )

        if output_json_path is not None:
            self.save_json(result, output_json_path)

        logger.info(
            "Completed analysis for '%s': %d speech segments (%.1f%% speech), longest pause %.2fs",
            src_path.name,
            analytics.speech_segment_count,
            analytics.speech_percentage,
            analytics.longest_pause_s,
        )
        return result

    @staticmethod
    def save_json(
        result: InterviewAnalysisResult,
        output_path: Union[str, Path],
    ) -> Path:
        """Persist analysis results as formatted UTF-8 JSON."""
        out_path = Path(output_path).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as fh:
            json.dump(result.to_dict(), fh, indent=2, allow_nan=False)
        logger.info("Saved analysis JSON to '%s'", out_path)
        return out_path 
