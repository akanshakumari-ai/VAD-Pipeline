"""Self-contained unit tests for the temporary TEN/ISSEN/Silero comparison experiment."""

import io
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(_REPO_ROOT))

from interview_vad.config import VADConfig
from interview_vad.vad.silero import SileroVAD
from tests.audio_fixtures import (
    EnergyMockSileroModel,
    generate_silence,
    generate_speech_like_burst,
    write_pcm16_wav,
)

from experiments.vad_comparison.backends import IssenVADBackend, TenVADBackend
from experiments.vad_comparison.benchmark import run_benchmark
from experiments.vad_comparison.metrics import (
    compute_probability_contrast,
    compute_roc_pr_auc,
    evaluate_against_ground_truth,
    find_best_threshold_f1,
)
from experiments.vad_comparison.ui import ComparisonRequestHandler, ComparisonServerState


class _MockTenModel:
    def reset(self) -> None:
        pass

    def process(self, frame_int16):
        rms = math.sqrt(float((frame_int16.astype("float32") ** 2).mean())) / 32768.0
        prob = 0.90 if rms >= 0.05 else 0.05
        return prob, (1 if prob >= 0.5 else 0)


class _MockIssenModel:
    def reset_states(self) -> None:
        pass

    def speech_probability(self, frame_float32):
        rms = math.sqrt(float((frame_float32 ** 2).mean()))
        return 0.92 if rms >= 0.05 else 0.04


class VADComparisonExperimentTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_accuracy_metrics_precision_recall_f1_and_boundary_error(self) -> None:
        acc = evaluate_against_ground_truth(
            predicted_intervals=[(1.05, 2.95), (5.00, 7.00)],
            ground_truth_intervals=[(1.00, 3.00)],
            duration_s=8.0,
        )
        self.assertGreater(acc.recall, 0.90)
        self.assertLess(acc.precision, 0.60)
        self.assertAlmostEqual(acc.false_positive_s, 2.0, delta=0.05)
        self.assertAlmostEqual(acc.missed_speech_s, 0.10, delta=0.05)
        self.assertAlmostEqual(acc.mean_boundary_error_ms, 50.0, delta=5.0)

    def test_benchmark_compares_silero_ten_and_issen_with_rtf_and_f1(self) -> None:
        wav1 = write_pcm16_wav(
            self.tmp_dir / "rec1.wav",
            generate_silence(1.0)
            + generate_speech_like_burst(1.5, amplitude=0.35)
            + generate_silence(1.0),
        )
        wav2 = write_pcm16_wav(
            self.tmp_dir / "rec2.wav",
            generate_silence(0.5)
            + generate_speech_like_burst(1.2, amplitude=0.35)
            + generate_silence(0.8),
        )

        backends = {
            "silero": SileroVAD(model_loader=lambda onnx=False: EnergyMockSileroModel(0.05)),
            "ten": TenVADBackend(model_loader=lambda hop_size=256, threshold=0.5: _MockTenModel()),
            "issen": IssenVADBackend(model_loader=lambda: _MockIssenModel()),
        }
        for b in backends.values():
            b.load()

        annotations = {
            "rec1.wav": [(1.0, 2.5)],
            "rec2.wav": [(0.5, 1.7)],
        }
        report = run_benchmark(
            audio_files=[wav1, wav2],
            backends=backends,
            vad_config=VADConfig(threshold=0.45, speech_pad_ms=40),
            annotations=annotations,
        )

        self.assertEqual(len(report["runs"]), 6)
        self.assertEqual(set(report["summary"].keys()), {"silero", "ten", "issen"})
        for model_name, stats in report["summary"].items():
            self.assertEqual(stats["files_evaluated"], 2)
            self.assertGreater(stats["overall_rtf"], 0.0)
            self.assertGreater(stats["speedup_x"], 0.0)
            self.assertGreaterEqual(stats["avg_f1"], 0.80, f"{model_name} F1 too low")
            self.assertGreaterEqual(stats["avg_roc_auc"], 0.75)
            self.assertGreaterEqual(stats["avg_pr_auc"], 0.75)
            self.assertIsNotNone(stats["avg_best_f1"])
            self.assertIsNotNone(stats["avg_prob_contrast"])
            self.assertIsNotNone(stats["avg_agreement_vs_silero_f1"])
        self.assertIn("fastest_model", report["verdict"])
        self.assertIn("most_accurate_model", report["verdict"])

    def test_roc_pr_auc_best_threshold_and_prob_contrast(self) -> None:
        # Frame duration 0.1s over 1.0s: first 5 frames silent, last 5 frames speech
        probs = [0.10, 0.12, 0.08, 0.15, 0.11, 0.62, 0.85, 0.90, 0.88, 0.70]
        roc_auc, pr_auc = compute_roc_pr_auc(probs, 0.1, [(0.5, 1.0)])
        best_f1, best_thresh = find_best_threshold_f1(probs, 0.1, [(0.5, 1.0)])
        sp_p, ns_p, contrast = compute_probability_contrast(probs, 0.1, [(0.5, 1.0)])
        self.assertEqual(roc_auc, 1.0)
        self.assertEqual(pr_auc, 1.0)
        self.assertEqual(best_f1, 1.0)
        self.assertGreaterEqual(best_thresh, 0.20)
        self.assertGreater(sp_p, ns_p)
        self.assertGreater(contrast, 0.5)

    def test_comparison_ui_handles_multi_file_upload_and_models(self) -> None:
        wav1 = write_pcm16_wav(
            self.tmp_dir / "rec1.wav",
            generate_silence(0.6) + generate_speech_like_burst(1.0, amplitude=0.35) + generate_silence(0.6),
        )
        wav2 = write_pcm16_wav(
            self.tmp_dir / "rec2.wav",
            generate_speech_like_burst(1.0, amplitude=0.35),
        )
        custom_backends = {
            "silero": SileroVAD(model_loader=lambda onnx=False: EnergyMockSileroModel(0.05)),
            "ten": TenVADBackend(model_loader=lambda hop_size=256, threshold=0.5: _MockTenModel()),
        }
        for b in custom_backends.values():
            b.load()

        state = ComparisonServerState(custom_backends=custom_backends)
        boundary = "----CmpUITestBoundary"
        buf = io.BytesIO()
        fields = {
            "models": "silero,ten,issen",
            "threshold": "0.45",
            "ten_threshold": "0.55",
            "annotations": json.dumps({"rec1.wav": [[0.6, 1.6]]}),
        }
        for k, v in fields.items():
            buf.write(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode())
        for name, data in [("rec1.wav", wav1.read_bytes()), ("rec2.wav", wav2.read_bytes())]:
            buf.write(
                f'--{boundary}\r\nContent-Disposition: form-data; name="files"; filename="{name}"\r\n'
                f"Content-Type: audio/wav\r\n\r\n".encode()
            )
            buf.write(data + b"\r\n")
        buf.write(f"--{boundary}--\r\n".encode())
        body = buf.getvalue()
        ct = f"multipart/form-data; boundary={boundary}"

        wfile = io.BytesIO()
        handler = ComparisonRequestHandler.__new__(ComparisonRequestHandler)
        handler.state = state
        handler.path = "/api/compare"
        handler.command = "POST"
        handler.request_version = "HTTP/1.1"
        handler.rfile = io.BytesIO(body)
        handler.wfile = wfile
        handler.headers = {"Content-Type": ct, "Content-Length": str(len(body))}
        code_holder = {}
        handler.send_response = lambda code, msg=None: code_holder.__setitem__("code", code)
        handler.send_header = lambda k, v: None
        handler.end_headers = lambda: None
        handler.do_POST()

        self.assertEqual(code_holder["code"], 200)
        payload = json.loads(wfile.getvalue().decode("utf-8"))
        self.assertEqual(set(payload["summary"].keys()), {"silero", "ten"})
        self.assertIn("issen", payload["skipped"])
        self.assertEqual(len(payload["runs"]), 4)
        self.assertTrue(payload["csv_text"].startswith("file,model,"))


if __name__ == "__main__":
    unittest.main()

