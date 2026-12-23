"""Unit tests for Silero VAD wrapper, short responses, long pauses, noise, and segmentation."""

from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from interview_vad.config import SegmentationConfig, VADConfig
from interview_vad.models import RawSpeechSegment, VADResult
from interview_vad.segmentation import build_segments_and_intervals
from interview_vad.vad.silero import SileroVAD
from tests.audio_fixtures import (
    EnergyMockSileroModel,
    generate_breathing_burst,
    generate_music_segment,
    generate_noise,
    generate_silence,
    generate_speech_like_burst,
    mix_signals,
    write_pcm16_wav,
)


class SileroAndSegmentationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_model_loaded_once_across_multiple_recordings(self) -> None:
        load_calls = 0
        mock_model = EnergyMockSileroModel()

        def loader(onnx=False):
            nonlocal load_calls
            load_calls += 1
            return mock_model

        vad = SileroVAD(model_loader=loader)
        vad.load()
        vad.load()
        self.assertEqual(load_calls, 1)

        wav1 = write_pcm16_wav(
            self.tmp_dir / "a.wav", generate_speech_like_burst(0.8), sample_rate=16000
        )
        wav2 = write_pcm16_wav(
            self.tmp_dir / "b.wav", generate_speech_like_burst(0.8), sample_rate=16000
        )

        cfg = VADConfig(threshold=0.45, min_speech_duration_ms=100, chunk_duration_s=0.5)
        res1 = vad.detect_speech(str(wav1), cfg)
        res2 = vad.detect_speech(str(wav2), cfg)

        self.assertEqual(load_calls, 1)
        self.assertEqual(mock_model.reset_count, 2)
        self.assertGreaterEqual(len(res1.segments), 1)
        self.assertGreaterEqual(len(res2.segments), 1)
        self.assertTrue(res1.supports_probabilities)
        self.assertIsNotNone(res1.frame_probabilities)

    def test_preserves_short_and_quiet_responses(self) -> None:
        # Simulate "Yes" (0.18s), quiet "No" (0.20s), "Okay" (0.25s) separated by 2.0s pauses
        audio = (
            generate_silence(0.5)
            + generate_speech_like_burst(0.22, amplitude=0.30, f0_hz=185.0)
            + generate_silence(2.0)
            + generate_speech_like_burst(0.22, amplitude=0.10, f0_hz=125.0)
            + generate_silence(2.0)
            + generate_speech_like_burst(0.28, amplitude=0.25, f0_hz=210.0)
            + generate_silence(0.5)
        )
        wav_path = write_pcm16_wav(self.tmp_dir / "short_responses.wav", audio)

        mock_model = EnergyMockSileroModel(speech_rms_threshold=0.02)
        vad = SileroVAD(model_loader=lambda onnx=False: mock_model)
        vad_cfg = VADConfig(
            threshold=0.45,
            min_speech_duration_ms=120,
            min_silence_duration_ms=300,
            speech_pad_ms=60,
        )
        vad_res = vad.detect_speech(str(wav_path), vad_cfg)
        speech_segs, non_speech = build_segments_and_intervals(
            vad_res,
            wav_path=str(wav_path),
            config=SegmentationConfig(long_pause_threshold_s=1.5),
        )

        self.assertEqual(len(speech_segs), 3)
        long_pauses = [iv for iv in non_speech if iv.is_long_pause]
        self.assertEqual(len(long_pauses), 2)

    def test_distinguishes_confirmed_silence_from_noise_breathing_and_music(self) -> None:
        # 1.0s confirmed silence | 1.0s speech | 1.5s background noise | 1.0s speech | 1.2s breathing | 1.0s speech | 1.5s music
        audio = (
            generate_silence(1.0)
            + generate_speech_like_burst(1.0, amplitude=0.35)
            + generate_noise(1.5, amplitude=0.025)
            + generate_speech_like_burst(1.0, amplitude=0.35)
            + generate_breathing_burst(1.2, amplitude=0.04)
            + generate_speech_like_burst(1.0, amplitude=0.35)
            + generate_music_segment(1.5, amplitude=0.06)
        )
        wav_path = write_pcm16_wav(self.tmp_dir / "mixed_non_speech.wav", audio)

        # Keep noise, breathing, and low-level music below speech threshold
        mock_model = EnergyMockSileroModel(
            speech_rms_threshold=0.06,
            music_suppression_max_rms=0.07,
        )
        vad = SileroVAD(model_loader=lambda onnx=False: mock_model)
        vad_res = vad.detect_speech(str(wav_path), VADConfig(threshold=0.5, speech_pad_ms=40))
        speech_segs, non_speech = build_segments_and_intervals(
            vad_res,
            wav_path=str(wav_path),
            config=SegmentationConfig(
                silence_rms_dbfs_threshold=-45.0,
                silence_prob_threshold=0.30,
                long_pause_threshold_s=1.2,
            ),
        )

        self.assertEqual(len(speech_segs), 3)
        confirmed = [iv for iv in non_speech if iv.confirmed_silence]
        ambient = [iv for iv in non_speech if not iv.confirmed_silence]
        self.assertGreaterEqual(len(confirmed), 1)
        self.assertEqual(confirmed[0].position, "leading")
        self.assertEqual(confirmed[0].classification, "confirmed_silence")
        self.assertGreaterEqual(len(ambient), 2)
        self.assertTrue(all(iv.classification == "non_speech_audio" for iv in ambient))

    def test_overlapping_speakers_and_varied_accents_volumes(self) -> None:
        speaker_a = generate_speech_like_burst(1.2, f0_hz=115.0, amplitude=0.35, cadence_hz=4.0)
        speaker_b = generate_silence(0.4) + generate_speech_like_burst(
            1.2, f0_hz=230.0, amplitude=0.25, cadence_hz=6.5
        )
        overlap = mix_signals([speaker_a, speaker_b])
        varied_speaker_quiet = generate_speech_like_burst(
            1.0, f0_hz=195.0, amplitude=0.14, cadence_hz=7.2
        )
        full_audio = (
            generate_silence(0.3)
            + overlap
            + generate_silence(1.8)
            + varied_speaker_quiet
            + generate_silence(0.3)
        )
        wav_path = write_pcm16_wav(self.tmp_dir / "overlap.wav", full_audio)

        mock_model = EnergyMockSileroModel(speech_rms_threshold=0.03)
        vad = SileroVAD(model_loader=lambda onnx=False: mock_model)
        vad_res = vad.detect_speech(str(wav_path), VADConfig(threshold=0.45))
        speech_segs, _ = build_segments_and_intervals(vad_res, wav_path=str(wav_path))

        self.assertEqual(len(speech_segs), 2)
        self.assertGreater(speech_segs[0].duration_s, 1.3)

    def test_avoids_unnecessary_segmentation_by_merging_micro_gaps(self) -> None:
        # Two raw detections separated by a 150ms gap should merge when merge_gap_ms=250
        raw_vad = VADResult(
            backend_name="silero",
            model_version="mock",
            sampling_rate=16000,
            duration_s=5.0,
            segments=[
                RawSpeechSegment(start_s=0.50, end_s=1.80, mean_probability=0.88, max_probability=0.96),
                RawSpeechSegment(start_s=1.95, end_s=3.20, mean_probability=0.82, max_probability=0.93),
                RawSpeechSegment(start_s=4.50, end_s=4.55, mean_probability=0.60, max_probability=0.62),  # 50ms glitch dropped
            ],
        )
        speech_segs, non_speech = build_segments_and_intervals(
            raw_vad,
            wav_path=None,
            config=SegmentationConfig(merge_gap_ms=250, min_segment_duration_ms=100),
        )
        self.assertEqual(len(speech_segs), 1)
        self.assertAlmostEqual(speech_segs[0].start_s, 0.50, places=2)
        self.assertAlmostEqual(speech_segs[0].end_s, 3.20, places=2)
        self.assertEqual(len(non_speech), 2)  # leading and trailing

    def test_long_recording_streams_across_many_chunks(self) -> None:
        # 20-second recording streamed in 2-second chunks (10 chunks) to verify continuity
        audio = (
            generate_silence(2.0)
            + generate_speech_like_burst(5.0, amplitude=0.35)
            + generate_silence(5.0)
            + generate_speech_like_burst(5.0, amplitude=0.35)
            + generate_silence(3.0)
        )
        wav_path = write_pcm16_wav(self.tmp_dir / "long_stream.wav", audio)
        mock_model = EnergyMockSileroModel(speech_rms_threshold=0.05)
        vad = SileroVAD(model_loader=lambda onnx=False: mock_model)

        cfg = VADConfig(threshold=0.45, chunk_duration_s=2.0, speech_pad_ms=50)
        res = vad.detect_speech(str(wav_path), cfg)

        self.assertAlmostEqual(res.duration_s, 20.0, places=2)
        self.assertEqual(len(res.segments), 2)
        # Speech crossing chunk boundaries at t=2..7 and t=12..17 must stay intact
        self.assertGreater(res.segments[0].end_s - res.segments[0].start_s, 4.5)
        self.assertGreater(res.segments[1].end_s - res.segments[1].start_s, 4.5)

    def test_official_get_speech_timestamps_branch_and_probabilities(self) -> None:
        audio = generate_silence(0.5) + generate_speech_like_burst(0.8, amplitude=0.35) + generate_silence(0.5)
        wav_path = write_pcm16_wav(self.tmp_dir / "official_branch.wav", audio)
        mock_model = EnergyMockSileroModel(speech_rms_threshold=0.05)

        captured_kwargs = {}

        def fake_get_speech_timestamps(tensor, model, **kwargs):
            captured_kwargs.update(kwargs)
            return [{"start": 8000, "end": 20800}]

        vad = SileroVAD(
            model_loader=lambda onnx=False: mock_model,
            timestamp_fn=fake_get_speech_timestamps,
        )
        res = vad.detect_speech(str(wav_path), VADConfig(threshold=0.45, min_speech_duration_ms=120))

        self.assertEqual(len(res.segments), 1)
        self.assertAlmostEqual(res.segments[0].start_s, 0.5, places=2)
        self.assertAlmostEqual(res.segments[0].end_s, 1.3, places=2)
        self.assertIsNotNone(res.segments[0].mean_probability)
        self.assertIsNotNone(res.segments[0].max_probability)
        self.assertEqual(captured_kwargs["min_speech_duration_ms"], 120)
        self.assertEqual(captured_kwargs["sampling_rate"], 16000)

    def test_drops_sub_noise_floor_false_positive_speech_segments(self) -> None:
        # 1.0s real speech (~ -20 dBFS) followed by 1.5s near-silent tail (~ -60 dBFS)
        audio = (
            generate_speech_like_burst(1.0, amplitude=0.35)
            + generate_noise(1.5, amplitude=0.002)
        )
        wav_path = write_pcm16_wav(self.tmp_dir / "tail_false_positive.wav", audio)
        raw_vad = VADResult(
            backend_name="silero",
            model_version="mock",
            sampling_rate=16000,
            duration_s=2.5,
            segments=[
                RawSpeechSegment(start_s=0.0, end_s=1.0, mean_probability=0.85, max_probability=0.99),
                RawSpeechSegment(start_s=1.6, end_s=2.5, mean_probability=0.46, max_probability=0.80),
            ],
            frame_probabilities=[0.85] * 32 + [0.10] * 18 + [0.46] * 29,
            frame_duration_s=0.032,
        )
        speech_segs, non_speech = build_segments_and_intervals(
            raw_vad,
            wav_path=str(wav_path),
            config=SegmentationConfig(min_speech_rms_dbfs=-50.0),
        )
        self.assertEqual(len(speech_segs), 1)
        self.assertEqual(len(non_speech), 1)
        self.assertAlmostEqual(non_speech[0].start_s, 1.0, places=2)
        self.assertAlmostEqual(non_speech[0].end_s, 2.5, places=2)


if __name__ == "__main__":
    unittest.main()
