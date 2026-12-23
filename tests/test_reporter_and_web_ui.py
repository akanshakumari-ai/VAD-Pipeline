"""Unit tests for timeline reporting, URL downloading, and the multi-file/URL web UI."""

import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from interview_vad.config import PipelineConfig, TranscriptionConfig, VADConfig
from interview_vad.exceptions import AudioValidationError
from interview_vad.models import (
    AudioMetadata,
    InterviewAnalysisResult,
    InterviewAnalytics,
    NonSpeechInterval,
    SpeechSegment,
)
from interview_vad.pipeline import InterviewVADPipeline
from interview_vad.reporter import format_text_report, format_timeline_lines
from interview_vad.sources import download_audio_url
from interview_vad.transcriber import WhisperTranscriber
from interview_vad.vad.silero import SileroVAD
from interview_vad.web_ui import (
    VADRequestHandler,
    VADServerState,
    parse_multipart_form_data,
)
from tests.audio_fixtures import (
    EnergyMockSileroModel,
    generate_silence,
    generate_speech_like_burst,
    write_pcm16_wav,
)


def _encode_multipart(files, fields):
    boundary = "----InterviewVADTestBoundary123"
    buf = io.BytesIO()
    for name, value in fields.items():
        buf.write(f"--{boundary}\r\n".encode())
        buf.write(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode())
        buf.write(f"{value}\r\n".encode())
    for field_name, filename, data in files:
        buf.write(f"--{boundary}\r\n".encode())
        buf.write(
            f'Content-Disposition: form-data; name="{field_name}"; filename="{filename}"\r\n'
            f"Content-Type: audio/wav\r\n\r\n".encode()
        )
        buf.write(data)
        buf.write(b"\r\n")
    buf.write(f"--{boundary}--\r\n".encode())
    return f"multipart/form-data; boundary={boundary}", buf.getvalue()


class ReporterAndWebUITests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_timeline_format_lines_and_text_report(self) -> None:
        result = InterviewAnalysisResult(
            metadata=AudioMetadata(
                original_path="/tmp/call.mp3",
                file_name="call.mp3",
                file_format="mp3",
                file_size_bytes=12345,
                original_sample_rate=48000,
                original_channels=1,
                original_codec="mp3",
                processed_sample_rate=16000,
                processed_channels=1,
                duration_s=2.5,
                total_samples=40000,
                converted_via_ffmpeg=True,
            ),
            speech_segments=[
                SpeechSegment(
                    id=1,
                    start_s=0.1,
                    end_s=2.0,
                    duration_s=1.9,
                    mean_probability=0.88,
                    max_probability=0.99,
                    rms_dbfs=-22.5,
                    transcript="hello",
                )
            ],
            non_speech_intervals=[
                NonSpeechInterval(
                    id=1,
                    start_s=0.0,
                    end_s=0.1,
                    duration_s=0.1,
                    position="leading",
                    is_long_pause=False,
                    classification="confirmed_silence",
                    confirmed_silence=True,
                    rms_dbfs=-80.0,
                ),
                NonSpeechInterval(
                    id=2,
                    start_s=2.0,
                    end_s=2.5,
                    duration_s=0.5,
                    position="trailing",
                    is_long_pause=False,
                    classification="confirmed_silence",
                    confirmed_silence=True,
                    rms_dbfs=-78.0,
                ),
            ],
            analytics=InterviewAnalytics(
                total_duration_s=2.5,
                speech_duration_s=1.9,
                non_speech_duration_s=0.6,
                confirmed_silence_duration_s=0.6,
                ambient_non_speech_duration_s=0.0,
                speech_percentage=76.0,
                non_speech_percentage=24.0,
                confirmed_silence_percentage=24.0,
                speech_segment_count=1,
                non_speech_interval_count=2,
                confirmed_silence_interval_count=2,
                long_pause_count=0,
                avg_speech_segment_duration_s=1.9,
                min_speech_segment_duration_s=1.9,
                max_speech_segment_duration_s=1.9,
                avg_non_speech_duration_s=0.3,
                longest_pause_s=0.0,
                longest_non_speech_interval_s=0.5,
                speech_segments_per_minute=24.0,
            ),
        )
        lines = format_timeline_lines(result)
        self.assertEqual(len(lines), 3)
        self.assertIn('0.10-2.00 - speech detected ("hello")', lines[1])
        self.assertIn("2.00-2.50 - no speech detected", lines[2])

        report = format_text_report(result)
        self.assertIn("Interview VAD Report: call.mp3", report)
        self.assertIn('0.10-2.00 - speech detected ("hello")', report)

    def test_download_audio_url_validation_and_success(self) -> None:
        with self.assertRaises(AudioValidationError):
            download_audio_url("file:///etc/passwd", self.tmp_dir)

        wav_path = write_pcm16_wav(
            self.tmp_dir / "source.wav", generate_speech_like_burst(0.6)
        )
        wav_bytes = wav_path.read_bytes()

        class FakeResponse:
            status = 200
            headers = {"Content-Type": "audio/wav", "Content-Length": str(len(wav_bytes))}

            def __init__(self) -> None:
                self._bio = io.BytesIO(wav_bytes)

            def read(self, n=-1):
                return self._bio.read(n)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        with patch("interview_vad.sources.urlopen", return_value=FakeResponse()):
            out = download_audio_url("https://example.com/audio/sample", self.tmp_dir / "dl")
        self.assertTrue(out.exists())
        self.assertEqual(out.suffix, ".wav")
        self.assertEqual(out.read_bytes(), wav_bytes)

    def test_multipart_parser_and_web_ui_batch_files_and_urls(self) -> None:
        wav1 = write_pcm16_wav(
            self.tmp_dir / "clip1.wav",
            generate_silence(0.4) + generate_speech_like_burst(0.8, amplitude=0.35) + generate_silence(0.4),
        )
        wav2 = write_pcm16_wav(
            self.tmp_dir / "clip2.wav",
            generate_speech_like_burst(1.0, amplitude=0.35),
        )
        remote_wav = write_pcm16_wav(
            self.tmp_dir / "remote.wav",
            generate_silence(0.5) + generate_speech_like_burst(0.7, amplitude=0.35),
        )

        ct, body = _encode_multipart(
            files=[("files", "clip1.wav", wav1.read_bytes()), ("files", "clip2.wav", wav2.read_bytes())],
            fields={"urls": "https://example.com/remote.wav\nftp://invalid-scheme.wav", "threshold": "0.45"},
        )
        parsed_files, parsed_fields = parse_multipart_form_data(ct, body)
        self.assertEqual([name for name, _ in parsed_files], ["clip1.wav", "clip2.wav"])
        self.assertEqual(parsed_fields["threshold"], "0.45")

        mock_vad = SileroVAD(model_loader=lambda onnx=False: EnergyMockSileroModel(0.05))
        pipeline = InterviewVADPipeline(
            config=PipelineConfig(vad=VADConfig(threshold=0.45)),
            vad_backend=mock_vad,
        )
        state = VADServerState(pipeline=pipeline)

        def invoke_handler(method: str, path: str, headers_dict=None, raw_body: bytes = b""):
            wfile = io.BytesIO()
            handler = VADRequestHandler.__new__(VADRequestHandler)
            handler.state = state
            handler.path = path
            handler.command = method
            handler.request_version = "HTTP/1.1"
            handler.rfile = io.BytesIO(raw_body)
            handler.wfile = wfile
            handler.headers = headers_dict or {}
            status_holder = {}
            response_headers = {}

            def send_response(code, message=None):
                status_holder["code"] = code

            def send_header(k, v):
                response_headers[k] = v

            handler.send_response = send_response
            handler.send_header = send_header
            handler.end_headers = lambda: None
            if method == "GET":
                handler.do_GET()
            else:
                handler.do_POST()
            return status_holder["code"], response_headers, wfile.getvalue()

        get_code, _, html_bytes = invoke_handler("GET", "/")
        self.assertEqual(get_code, 200)
        self.assertIn("Interview VAD Pipeline", html_bytes.decode("utf-8"))

        def fake_dl(url, dest_dir):
            if not url.startswith("https://"):
                raise AudioValidationError("Unsupported URL scheme")
            dest_dir.mkdir(parents=True, exist_ok=True)
            p = dest_dir / "remote.wav"
            p.write_bytes(remote_wav.read_bytes())
            return p

        with patch("interview_vad.web_ui.download_audio_url", side_effect=fake_dl):
            post_code, _, json_bytes = invoke_handler(
                "POST",
                "/api/analyze",
                headers_dict={"Content-Type": ct, "Content-Length": str(len(body))},
                raw_body=body,
            )

        self.assertEqual(post_code, 200)
        self.assertNotIn(b"Infinity", json_bytes)
        self.assertNotIn(b"NaN", json_bytes)
        payload = json.loads(json_bytes.decode("utf-8"))
        results = payload["results"]
        self.assertEqual(len(results), 4)
        self.assertEqual(results[0]["status"], "ok")
        self.assertEqual(results[1]["status"], "ok")
        self.assertEqual(results[2]["status"], "ok")
        self.assertEqual(results[3]["status"], "error")
        self.assertTrue(results[0]["audio_url"].startswith("/api/audio/"))
        self.assertTrue(any("speech detected" in line for line in results[0]["timeline_lines"]))
        self.assertTrue(any("no speech detected" in line for line in results[0]["timeline_lines"]))

        # Verify Range audio preview serving for click-to-play intervals
        preview_code, preview_headers, preview_bytes = invoke_handler(
            "GET",
            results[0]["audio_url"],
            headers_dict={"Range": "bytes=0-99"},
        )
        self.assertEqual(preview_code, 206)
        self.assertEqual(len(preview_bytes), 100)
        self.assertIn("Content-Range", preview_headers)
        state.close()

    def test_pipeline_interval_transcription_populates_segments(self) -> None:
        wav_path = write_pcm16_wav(
            self.tmp_dir / "spoken.wav",
            generate_silence(0.5)
            + generate_speech_like_burst(0.9, amplitude=0.35)
            + generate_silence(0.5),
        )
        mock_vad = SileroVAD(model_loader=lambda onnx=False: EnergyMockSileroModel(0.05))
        mock_transcriber = WhisperTranscriber(
            model_loader=lambda: ("custom_callable", lambda floats, cfg: "hello there")
        )
        pipeline = InterviewVADPipeline(
            config=PipelineConfig(
                vad=VADConfig(threshold=0.45),
                transcription=TranscriptionConfig(enabled=True),
            ),
            vad_backend=mock_vad,
            transcriber=mock_transcriber,
        )
        result = pipeline.analyze(wav_path)
        self.assertEqual(len(result.speech_segments), 1)
        self.assertEqual(result.speech_segments[0].transcript, "hello there")
        lines = format_timeline_lines(result)
        self.assertTrue(any('speech detected ("hello there")' in line for line in lines))


if __name__ == "__main__":
    unittest.main()
