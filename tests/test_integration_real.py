"""Optional integration tests requiring real silero-vad, torch, and ffmpeg."""

import importlib.util
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from interview_vad.config import PipelineConfig, VADConfig
from interview_vad.pipeline import InterviewVADPipeline
from tests.audio_fixtures import (
    generate_silence,
    generate_speech_like_burst,
    write_pcm16_wav,
)

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_SILERO = importlib.util.find_spec("silero_vad") is not None
HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


@unittest.skipUnless(
    HAS_TORCH and HAS_SILERO,
    "Requires torch and silero-vad installed (pip install -r requirements.txt)",
)
class RealSileroIntegrationTests(unittest.TestCase):
    def test_real_silero_vad_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            wav_path = write_pcm16_wav(
                tmp_dir / "sample.wav",
                generate_silence(0.5)
                + generate_speech_like_burst(1.2, amplitude=0.35)
                + generate_silence(1.0),
            )
            out_json = tmp_dir / "out.json"
            pipeline = InterviewVADPipeline(
                config=PipelineConfig(vad=VADConfig(threshold=0.3))
            )
            result = pipeline.analyze(wav_path, output_json_path=out_json)
            self.assertTrue(out_json.exists())
            self.assertEqual(result.metadata.processed_sample_rate, 16000)

    @unittest.skipUnless(HAS_FFMPEG, "Requires ffmpeg and ffprobe on PATH")
    def test_real_ffmpeg_stereo_resampling(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            stereo_44k = write_pcm16_wav(
                tmp_dir / "stereo_44k.wav",
                generate_speech_like_burst(1.0, sample_rate=44100),
                sample_rate=44100,
                channels=2,
            )
            pipeline = InterviewVADPipeline()
            result = pipeline.analyze(stereo_44k)
            self.assertTrue(result.metadata.converted_via_ffmpeg)
            self.assertEqual(result.metadata.original_sample_rate, 44100)
            self.assertEqual(result.metadata.original_channels, 2)
            self.assertEqual(result.metadata.processed_sample_rate, 16000)
            self.assertEqual(result.metadata.processed_channels, 1)


if __name__ == "__main__":
    unittest.main()

