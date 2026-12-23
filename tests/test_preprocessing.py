"""Unit tests for audio validation and FFmpeg-based preprocessing."""

import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from interview_vad.config import PreprocessingConfig
from interview_vad.exceptions import (
    AudioPreprocessingError,
    AudioValidationError,
    FFmpegNotFoundError,
)
from interview_vad.preprocessing import (
    cleanup_preprocessed,
    preprocess_audio,
    preprocessed_audio_context,
)
from tests.audio_fixtures import generate_speech_like_burst, write_pcm16_wav


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class PreprocessingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_valid_16khz_mono_wav_skips_ffmpeg_and_preserves_original(self) -> None:
        wav_path = self.tmp_dir / "clean_interview.wav"
        samples = generate_speech_like_burst(1.2, sample_rate=16000)
        write_pcm16_wav(wav_path, samples, sample_rate=16000, channels=1)
        original_hash = _sha256(wav_path)

        result = preprocess_audio(wav_path)
        self.assertFalse(result.metadata.converted_via_ffmpeg)
        self.assertFalse(result.is_temporary)
        self.assertEqual(result.metadata.original_sample_rate, 16000)
        self.assertEqual(result.metadata.original_channels, 1)
        self.assertEqual(result.metadata.processed_sample_rate, 16000)
        self.assertEqual(result.metadata.processed_channels, 1)
        self.assertAlmostEqual(result.metadata.duration_s, 1.2, places=2)
        self.assertEqual(_sha256(wav_path), original_hash)

    def test_stereo_44100hz_wav_triggers_ffmpeg_conversion_and_preserves_source(self) -> None:
        stereo_wav = self.tmp_dir / "stereo_interview.wav"
        samples = generate_speech_like_burst(1.0, sample_rate=44100)
        write_pcm16_wav(stereo_wav, samples, sample_rate=44100, channels=2)
        original_hash = _sha256(stereo_wav)

        def fake_run(cmd, capture_output=True, text=True, check=False):
            # Emulate ffmpeg writing a valid 16kHz mono WAV to the final argument
            out_wav = Path(cmd[-1])
            write_pcm16_wav(
                out_wav,
                generate_speech_like_burst(1.0, sample_rate=16000),
                sample_rate=16000,
                channels=1,
            )
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with patch("interview_vad.preprocessing.shutil.which", return_value="/usr/bin/ffmpeg"), patch(
            "interview_vad.preprocessing.subprocess.run", side_effect=fake_run
        ) as mock_run:
            with preprocessed_audio_context(stereo_wav) as prep:
                self.assertTrue(prep.metadata.converted_via_ffmpeg)
                self.assertTrue(prep.is_temporary)
                self.assertEqual(prep.metadata.original_sample_rate, 44100)
                self.assertEqual(prep.metadata.original_channels, 2)
                self.assertEqual(prep.metadata.processed_sample_rate, 16000)
                self.assertEqual(prep.metadata.processed_channels, 1)
                temp_wav = Path(prep.processed_wav_path)
                self.assertTrue(temp_wav.exists())
                self.assertNotEqual(temp_wav.resolve(), stereo_wav.resolve())

            # Temp file cleaned up after context exit; original preserved
            self.assertFalse(temp_wav.exists())
            self.assertEqual(_sha256(stereo_wav), original_hash)
            mock_run.assert_called_once()

    def test_mp3_and_webm_probed_and_converted_via_ffmpeg(self) -> None:
        for ext, codec in [(".mp3", "mp3"), (".webm", "opus")]:
            src = self.tmp_dir / f"candidate{ext}"
            src.write_bytes(b"FAKE_ENCODED_AUDIO_BYTES")
            original_hash = _sha256(src)

            def fake_run(cmd, capture_output=True, text=True, check=False):
                if "ffprobe" in cmd[0]:
                    payload = (
                        '{"streams":[{"codec_type":"audio","codec_name":"'
                        + codec
                        + '","sample_rate":"48000","channels":2,"duration":"2.5"}],'
                        '"format":{"duration":"2.5"}}'
                    )
                    return subprocess.CompletedProcess(cmd, 0, stdout=payload, stderr="")
                out_wav = Path(cmd[-1])
                write_pcm16_wav(
                    out_wav,
                    generate_speech_like_burst(2.5, sample_rate=16000),
                    sample_rate=16000,
                    channels=1,
                )
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            with patch("interview_vad.preprocessing.shutil.which", side_effect=lambda b: f"/usr/bin/{b}"), patch(
                "interview_vad.preprocessing.subprocess.run", side_effect=fake_run
            ):
                prep = preprocess_audio(src)
                self.assertTrue(prep.metadata.converted_via_ffmpeg)
                self.assertEqual(prep.metadata.file_format, ext.lstrip("."))
                self.assertEqual(prep.metadata.original_codec, codec)
                self.assertEqual(prep.metadata.original_sample_rate, 48000)
                self.assertEqual(prep.metadata.original_channels, 2)
                self.assertEqual(_sha256(src), original_hash)
                cleanup_preprocessed(prep)

    def test_invalid_files_raise_clear_validation_errors(self) -> None:
        # Missing file
        with self.assertRaises(AudioValidationError):
            preprocess_audio(self.tmp_dir / "missing.wav")

        # Directory instead of file
        with self.assertRaises(AudioValidationError):
            preprocess_audio(self.tmp_dir)

        # Empty file
        empty_file = self.tmp_dir / "empty.wav"
        empty_file.write_bytes(b"")
        with self.assertRaises(AudioValidationError):
            preprocess_audio(empty_file)

        # Unsupported extension
        bad_ext = self.tmp_dir / "notes.txt"
        bad_ext.write_text("not audio", encoding="utf-8")
        with self.assertRaises(AudioValidationError):
            preprocess_audio(bad_ext)

    def test_corrupted_wav_and_missing_ffmpeg_raise_explicit_errors(self) -> None:
        corrupted = self.tmp_dir / "corrupted.wav"
        corrupted.write_bytes(b"RIFF____CORRUPTED_DATA")

        with patch("interview_vad.preprocessing.shutil.which", return_value=None):
            with self.assertRaises(FFmpegNotFoundError):
                preprocess_audio(corrupted)

        def failing_probe(cmd, capture_output=True, text=True, check=False):
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="Invalid data found")

        with patch("interview_vad.preprocessing.shutil.which", return_value="/usr/bin/ffprobe"), patch(
            "interview_vad.preprocessing.subprocess.run", side_effect=failing_probe
        ):
            with self.assertRaises(AudioValidationError):
                preprocess_audio(corrupted)

    def test_ffmpeg_conversion_failure_raises_preprocessing_error(self) -> None:
        mp3 = self.tmp_dir / "broken.mp3"
        mp3.write_bytes(b"ID3broken")

        def run_side_effect(cmd, capture_output=True, text=True, check=False):
            if "ffprobe" in cmd[0]:
                payload = '{"streams":[{"codec_type":"audio","codec_name":"mp3","sample_rate":"44100","channels":1,"duration":"1.0"}]}'
                return subprocess.CompletedProcess(cmd, 0, stdout=payload, stderr="")
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="Decoder failed")

        with patch("interview_vad.preprocessing.shutil.which", side_effect=lambda b: f"/usr/bin/{b}"), patch(
            "interview_vad.preprocessing.subprocess.run", side_effect=run_side_effect
        ):
            with self.assertRaises(AudioPreprocessingError):
                preprocess_audio(mp3, PreprocessingConfig())


if __name__ == "__main__":
    unittest.main()

