"""Unit tests for interview analytics, pipeline orchestration, JSON output, and CLI."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from interview_vad.analytics import compute_interview_analytics
from interview_vad.cli import main as cli_main
from interview_vad.config import PipelineConfig, SegmentationConfig, VADConfig
from interview_vad.models import NonSpeechInterval, RawSpeechSegment, SpeechSegment, VADResult
from interview_vad.pipeline import InterviewVADPipeline
from interview_vad.vad import BaseVAD, create_vad_backend, list_vad_backends, register_vad_backend
from interview_vad.vad.silero import SileroVAD
from tests.audio_fixtures import (
    EnergyMockSileroModel,
    generate_silence,
    generate_speech_like_burst,
    write_pcm16_wav,
)


class AnalyticsAndPipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_interview_analytics_metrics(self) -> None:
        speech = [
            SpeechSegment(id=1, start_s=2.0, end_s=10.0, duration_s=8.0),
            SpeechSegment(id=2, start_s=15.0, end_s=25.0, duration_s=10.0),
            SpeechSegment(id=3, start_s=26.0, end_s=30.0, duration_s=4.0),
        ]
        non_speech = [
            NonSpeechInterval(
                id=1,
                start_s=0.0,
                end_s=2.0,
                duration_s=2.0,
                position="leading",
                is_long_pause=False,
                classification="confirmed_silence",
                confirmed_silence=True,
            ),
            NonSpeechInterval(
                id=2,
                start_s=10.0,
                end_s=15.0,
                duration_s=5.0,
                position="inter_speech",
                is_long_pause=True,
                classification="confirmed_silence",
                confirmed_silence=True,
            ),
            NonSpeechInterval(
                id=3,
                start_s=25.0,
                end_s=26.0,
                duration_s=1.0,
                position="inter_speech",
                is_long_pause=False,
                classification="non_speech_audio",
                confirmed_silence=False,
            ),
            NonSpeechInterval(
                id=4,
                start_s=30.0,
                end_s=60.0,
                duration_s=30.0,
                position="trailing",
                is_long_pause=False,
                classification="confirmed_silence",
                confirmed_silence=True,
            ),
        ]

        analytics = compute_interview_analytics(
            total_duration_s=60.0,
            speech_segments=speech,
            non_speech_intervals=non_speech,
            segmentation_config=SegmentationConfig(long_pause_threshold_s=1.5),
        )

        self.assertEqual(analytics.total_duration_s, 60.0)
        self.assertEqual(analytics.speech_duration_s, 22.0)
        self.assertEqual(analytics.non_speech_duration_s, 38.0)
        self.assertEqual(analytics.confirmed_silence_duration_s, 37.0)
        self.assertEqual(analytics.ambient_non_speech_duration_s, 1.0)
        self.assertAlmostEqual(analytics.speech_percentage, 36.67, places=2)
        self.assertAlmostEqual(analytics.non_speech_percentage, 63.33, places=2)
        self.assertEqual(analytics.speech_segment_count, 3)
        self.assertEqual(analytics.non_speech_interval_count, 4)
        self.assertEqual(analytics.long_pause_count, 1)
        self.assertAlmostEqual(analytics.avg_speech_segment_duration_s, 7.333, places=2)
        self.assertEqual(analytics.longest_pause_s, 5.0)
        self.assertEqual(analytics.longest_non_speech_interval_s, 30.0)
        self.assertEqual(analytics.speech_segments_per_minute, 3.0)

    def test_all_silence_analytics_edge_case(self) -> None:
        non_speech = [
            NonSpeechInterval(
                id=1,
                start_s=0.0,
                end_s=10.0,
                duration_s=10.0,
                position="entire_recording",
                is_long_pause=False,
                classification="confirmed_silence",
                confirmed_silence=True,
            )
        ]
        analytics = compute_interview_analytics(10.0, [], non_speech)
        self.assertEqual(analytics.speech_segment_count, 0)
        self.assertEqual(analytics.speech_percentage, 0.0)
        self.assertEqual(analytics.non_speech_percentage, 100.0)
        self.assertEqual(analytics.avg_speech_segment_duration_s, 0.0)
        self.assertEqual(analytics.longest_pause_s, 0.0)
        self.assertEqual(analytics.longest_non_speech_interval_s, 10.0)

    def test_end_to_end_pipeline_saves_structured_json(self) -> None:
        audio = (
            generate_silence(0.6)
            + generate_speech_like_burst(1.2, amplitude=0.35)
            + generate_silence(2.0)
            + generate_speech_like_burst(1.0, amplitude=0.30)
            + generate_silence(0.5)
        )
        wav_path = write_pcm16_wav(self.tmp_dir / "interview.wav", audio)
        out_json = self.tmp_dir / "reports" / "interview_vad.json"

        mock_vad = SileroVAD(model_loader=lambda onnx=False: EnergyMockSileroModel(0.05))
        pipeline = InterviewVADPipeline(
            config=PipelineConfig(vad=VADConfig(threshold=0.45)),
            vad_backend=mock_vad,
        )
        result = pipeline.analyze(wav_path, output_json_path=out_json)

        self.assertTrue(out_json.exists())
        payload = json.loads(out_json.read_text(encoding="utf-8"))
        self.assertIn("schema_version", payload)
        self.assertIn("metadata", payload)
        self.assertIn("speech_segments", payload)
        self.assertIn("non_speech_intervals", payload)
        self.assertIn("analytics", payload)
        self.assertEqual(payload["metadata"]["processed_sample_rate"], 16000)
        self.assertEqual(payload["metadata"]["processed_channels"], 1)
        self.assertEqual(len(payload["speech_segments"]), result.analytics.speech_segment_count)
        self.assertEqual(result.analytics.speech_segment_count, 2)
        self.assertEqual(result.analytics.long_pause_count, 1)

    def test_extensible_vad_backend_registry(self) -> None:
        @register_vad_backend("dummy_test_vad")
        class DummyVAD(BaseVAD):
            backend_name = "dummy_test_vad"
            supports_probabilities = False

            def __init__(self, **kwargs) -> None:
                self._loaded = False

            @property
            def is_loaded(self) -> bool:
                return self._loaded

            def load(self) -> None:
                self._loaded = True

            def detect_speech(self, wav_path: str, config: VADConfig) -> VADResult:
                return VADResult(
                    backend_name=self.backend_name,
                    model_version="1.0",
                    sampling_rate=16000,
                    duration_s=3.0,
                    segments=[RawSpeechSegment(start_s=0.5, end_s=1.5)],
                    supports_probabilities=False,
                )

        self.assertIn("dummy_test_vad", list_vad_backends())
        backend = create_vad_backend("dummy_test_vad")
        pipeline = InterviewVADPipeline(
            config=PipelineConfig(vad=VADConfig(backend="dummy_test_vad")),
            vad_backend=backend,
        )
        wav_path = write_pcm16_wav(
            self.tmp_dir / "ext.wav",
            generate_speech_like_burst(3.0, amplitude=0.3),
        )
        result = pipeline.analyze(wav_path)
        self.assertEqual(result.analytics.speech_segment_count, 1)

    def test_cli_returns_nonzero_on_invalid_input(self) -> None:
        exit_code = cli_main([str(self.tmp_dir / "nonexistent.wav")])
        self.assertEqual(exit_code, 1)


if __name__ == "__main__":
    unittest.main()

