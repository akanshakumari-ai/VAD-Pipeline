"""Benchmark runner comparing Silero VAD, TEN VAD, and ISSEN VAD on interview files."""

import argparse
import csv
import json
import logging
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time
import tracemalloc
from typing import Any, Dict, List, Optional, Sequence, Tuple
import wave

# Ensure project `src/` is importable when invoked directly as a script
_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from interview_vad.analytics import compute_interview_analytics
from interview_vad.config import (
    SUPPORTED_AUDIO_EXTENSIONS,
    PreprocessingConfig,
    SegmentationConfig,
    VADConfig,
)
from interview_vad.exceptions import InterviewVADError
from interview_vad.logging_utils import configure_logging
from interview_vad.preprocessing import preprocessed_audio_context
from interview_vad.segmentation import build_segments_and_intervals
from interview_vad.vad.base import BaseVAD
from interview_vad.vad.silero import SileroVAD

from experiments.vad_comparison.backends import IssenVADBackend, TenVADBackend
from experiments.vad_comparison.metrics import (
    compute_probability_contrast,
    compute_roc_pr_auc,
    evaluate_against_ground_truth,
    find_best_threshold_f1,
)

logger = logging.getLogger("interview_vad.experiment.benchmark")


def _rss_mb() -> float:
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return raw / (1024.0 * 1024.0)
    return raw / 1024.0


def _write_dummy_1s_wav(path: Path) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * 16000)


def measure_isolated_native_rss_mb(
    model_name: str,
    issen_onnx: Optional[str] = None,
    ten_hop_size: int = 256,
) -> Optional[float]:
    """Measure true process RSS (including C++/PyTorch/ONNX native memory) in an isolated child process."""
    script = """
import json, resource, sys
from pathlib import Path
sys.path.insert(0, %r)
sys.path.insert(0, %r)
from interview_vad.config import VADConfig
from interview_vad.vad.silero import SileroVAD
from experiments.vad_comparison.backends import TenVADBackend, IssenVADBackend

name = %r
issen_onnx = %r
ten_hop = %d
wav_path = %r

if name == "silero":
    b = SileroVAD(use_onnx=False)
elif name == "silero_onnx":
    b = SileroVAD(use_onnx=True)
elif name == "ten":
    b = TenVADBackend(hop_size=ten_hop)
elif name == "issen":
    b = IssenVADBackend(onnx_path=issen_onnx)
else:
    raise ValueError(name)

b.load()
b.detect_speech(wav_path, VADConfig())
rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
mb = rss / (1024.0 * 1024.0) if sys.platform == "darwin" else rss / 1024.0
print(json.dumps({"native_rss_mb": round(mb, 2)}))
"""
    with tempfile.TemporaryDirectory(prefix="vad_rss_probe_") as tmp:
        dummy_wav = Path(tmp) / "probe.wav"
        _write_dummy_1s_wav(dummy_wav)
        code = script % (
            str(_SRC_DIR),
            str(_REPO_ROOT),
            model_name,
            issen_onnx,
            ten_hop_size,
            str(dummy_wav),
        )
        try:
            proc = subprocess.run(
                [sys.executable, "-c", code],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            if proc.returncode != 0:
                return None
            last_line = (proc.stdout or "").strip().splitlines()[-1]
            return float(json.loads(last_line)["native_rss_mb"])
        except Exception:
            return None


def load_annotations(annotations_path: Optional[Path]) -> Dict[str, List[Tuple[float, float]]]:
    """Load ground-truth intervals keyed by filename or path from JSON."""
    if annotations_path is None:
        return {}
    raw = json.loads(annotations_path.read_text(encoding="utf-8"))
    parsed: Dict[str, List[Tuple[float, float]]] = {}
    for key, items in raw.items():
        intervals: List[Tuple[float, float]] = []
        for item in items:
            if isinstance(item, dict):
                intervals.append((float(item["start_s"]), float(item["end_s"])))
            else:
                intervals.append((float(item[0]), float(item[1])))
        parsed[key] = intervals
    return parsed


def build_candidate_backends(
    selected: Sequence[str],
    issen_onnx: Optional[str] = None,
    ten_hop_size: int = 256,
    measure_native_rss: bool = True,
) -> Tuple[Dict[str, BaseVAD], Dict[str, Dict[str, Any]]]:
    """Instantiate, load, warm up, and profile requested comparison backends."""
    available: Dict[str, BaseVAD] = {}
    model_profiles: Dict[str, Dict[str, Any]] = {}
    factories = {
        "silero": lambda: SileroVAD(use_onnx=False),
        "silero_onnx": lambda: SileroVAD(use_onnx=True),
        "ten": lambda: TenVADBackend(hop_size=ten_hop_size),
        "issen": lambda: IssenVADBackend(onnx_path=issen_onnx),
    }

    with tempfile.TemporaryDirectory(prefix="vad_warmup_") as tmp:
        warmup_wav = Path(tmp) / "warmup.wav"
        _write_dummy_1s_wav(warmup_wav)

        for name in selected:
            key = name.lower().strip()
            if key not in factories:
                logger.warning("Unknown comparison backend '%s'; skipping.", name)
                continue
            backend = factories[key]()
            try:
                t0 = time.perf_counter()
                backend.load()
                load_s = time.perf_counter() - t0
                # Warm up JIT/ONNX graph so first real recording isn't penalized
                backend.detect_speech(str(warmup_wav), VADConfig())
                native_rss = (
                    measure_isolated_native_rss_mb(
                        key, issen_onnx=issen_onnx, ten_hop_size=ten_hop_size
                    )
                    if measure_native_rss
                    else None
                )
                available[key] = backend
                model_profiles[key] = {
                    "model_load_time_s": round(load_s, 4),
                    "native_rss_mb": native_rss,
                }
                logger.info(
                    "Loaded backend '%s' in %.3fs (isolated RSS=%s MB)",
                    key,
                    load_s,
                    native_rss if native_rss is not None else "n/a",
                )
            except InterviewVADError as exc:
                logger.warning("Skipping backend '%s': %s", key, exc)

    return available, model_profiles


def _build_verdict(summary: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    if not summary:
        return {}
    fastest = min(summary.items(), key=lambda kv: kv[1]["overall_rtf"])
    rss_candidates = [
        (k, v) for k, v in summary.items() if v.get("native_rss_mb") is not None
    ]
    lowest_ram = (
        min(rss_candidates, key=lambda kv: kv[1]["native_rss_mb"])
        if rss_candidates
        else min(summary.items(), key=lambda kv: kv[1]["max_traced_peak_mb"])
    )

    auc_candidates = [(k, v) for k, v in summary.items() if v.get("avg_roc_auc") is not None]
    f1_candidates = [(k, v) for k, v in summary.items() if v.get("avg_f1") is not None]

    if auc_candidates:
        best_acc = max(auc_candidates, key=lambda kv: kv[1]["avg_roc_auc"])
        acc_reason = (
            f"{best_acc[0]} achieved the highest threshold-independent ROC-AUC "
            f"({best_acc[1]['avg_roc_auc']:.4f})"
        )
        best_acc_model = best_acc[0]
    elif f1_candidates:
        best_acc = max(f1_candidates, key=lambda kv: kv[1]["avg_f1"])
        acc_reason = f"{best_acc[0]} achieved the highest F1 ({best_acc[1]['avg_f1']:.4f})"
        best_acc_model = best_acc[0]
    else:
        contrast_candidates = [
            (k, v) for k, v in summary.items() if v.get("avg_prob_contrast") is not None
        ]
        if contrast_candidates:
            best_c = max(contrast_candidates, key=lambda kv: kv[1]["avg_prob_contrast"])
            best_acc_model = best_c[0]
            acc_reason = (
                f"{best_c[0]} showed the cleanest speech/non-speech probability separation "
                f"(contrast={best_c[1]['avg_prob_contrast']:.3f}); add ground-truth annotations for F1/AUC."
            )
        else:
            best_acc_model = None
            acc_reason = "Add ground-truth annotations JSON to rank accuracy with F1 and ROC-AUC."

    return {
        "fastest_model": fastest[0],
        "fastest_rtf": fastest[1]["overall_rtf"],
        "fastest_speedup_x": fastest[1]["speedup_x"],
        "lowest_memory_model": lowest_ram[0],
        "lowest_memory_mb": (
            lowest_ram[1].get("native_rss_mb")
            if lowest_ram[1].get("native_rss_mb") is not None
            else lowest_ram[1]["max_traced_peak_mb"]
        ),
        "most_accurate_model": best_acc_model,
        "accuracy_note": acc_reason,
    }


def run_benchmark(
    audio_files: Sequence[Path],
    backends: Dict[str, BaseVAD],
    vad_config: Optional[VADConfig] = None,
    seg_config: Optional[SegmentationConfig] = None,
    annotations: Optional[Dict[str, List[Tuple[float, float]]]] = None,
    model_profiles: Optional[Dict[str, Dict[str, Any]]] = None,
    model_thresholds: Optional[Dict[str, float]] = None,
    include_timelines: bool = False,
) -> Dict[str, Any]:
    """Run all loaded VAD backends on the exact same preprocessed audio recordings."""
    base_vcfg = vad_config or VADConfig()
    scfg = seg_config or SegmentationConfig()
    ann_map = annotations or {}
    profiles = model_profiles or {}
    thresh_overrides = model_thresholds or {}
    per_run_rows: List[Dict[str, Any]] = []
    timelines: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}

    # Cache predicted intervals per file so we can measure baseline agreement vs Silero
    file_predictions: Dict[str, Dict[str, Tuple[List[Tuple[float, float]], float]]] = {}

    for audio_path in audio_files:
        with preprocessed_audio_context(audio_path, PreprocessingConfig()) as prep:
            gt = ann_map.get(audio_path.name) or ann_map.get(str(audio_path))
            duration_s = prep.metadata.duration_s
            file_predictions[audio_path.name] = {}
            if include_timelines:
                timelines[audio_path.name] = {}

            for model_name, backend in backends.items():
                thresh = thresh_overrides.get(model_name, base_vcfg.threshold)
                neg_thresh = (
                    base_vcfg.neg_threshold
                    if model_name not in thresh_overrides
                    and base_vcfg.neg_threshold is not None
                    else max(0.05, thresh - 0.15)
                )
                vcfg = VADConfig(
                    backend=model_name,
                    threshold=thresh,
                    neg_threshold=neg_thresh,
                    min_speech_duration_ms=base_vcfg.min_speech_duration_ms,
                    max_speech_duration_s=base_vcfg.max_speech_duration_s,
                    min_silence_duration_ms=base_vcfg.min_silence_duration_ms,
                    speech_pad_ms=base_vcfg.speech_pad_ms,
                    window_size_samples=base_vcfg.window_size_samples,
                    sampling_rate=base_vcfg.sampling_rate,
                    use_onnx=base_vcfg.use_onnx,
                    chunk_duration_s=base_vcfg.chunk_duration_s,
                    num_threads=base_vcfg.num_threads,
                )

                tracemalloc.start()
                cpu_start = time.process_time()
                wall_start = time.perf_counter()

                vad_result = backend.detect_speech(prep.processed_wav_path, vcfg)

                wall_s = time.perf_counter() - wall_start
                cpu_s = time.process_time() - cpu_start
                _, peak_bytes = tracemalloc.get_traced_memory()
                tracemalloc.stop()

                speech_segs, non_speech = build_segments_and_intervals(
                    vad_result=vad_result,
                    wav_path=prep.processed_wav_path,
                    config=scfg,
                )
                analytics = compute_interview_analytics(
                    total_duration_s=duration_s,
                    speech_segments=speech_segs,
                    non_speech_intervals=non_speech,
                    segmentation_config=scfg,
                )
                rtf = wall_s / duration_s if duration_s > 0 else 0.0
                speedup_x = (1.0 / rtf) if rtf > 0 else 0.0
                pred_pairs = [(s.start_s, s.end_s) for s in speech_segs]
                file_predictions[audio_path.name][model_name] = (pred_pairs, duration_s)

                if include_timelines:
                    bars = [
                        {
                            "kind": "speech",
                            "start_s": s.start_s,
                            "end_s": s.end_s,
                            "duration_s": s.duration_s,
                            "label": "speech detected",
                        }
                        for s in speech_segs
                    ] + [
                        {
                            "kind": "non_speech",
                            "start_s": iv.start_s,
                            "end_s": iv.end_s,
                            "duration_s": iv.duration_s,
                            "label": "no speech detected",
                        }
                        for iv in non_speech
                    ]
                    bars.sort(key=lambda b: (b["start_s"], b["end_s"]))
                    timelines[audio_path.name][model_name] = bars

                mean_sp_p, mean_ns_p, contrast = compute_probability_contrast(
                    vad_result.frame_probabilities,
                    vad_result.frame_duration_s,
                    pred_pairs,
                )

                row: Dict[str, Any] = {
                    "file": audio_path.name,
                    "model": model_name,
                    "threshold_used": thresh,
                    "duration_s": round(duration_s, 3),
                    "processing_time_s": round(wall_s, 4),
                    "cpu_time_s": round(cpu_s, 4),
                    "rtf": round(rtf, 5),
                    "speedup_x": round(speedup_x, 1),
                    "traced_peak_mb": round(peak_bytes / (1024.0 * 1024.0), 3),
                    "speech_segments": analytics.speech_segment_count,
                    "speech_duration_s": analytics.speech_duration_s,
                    "speech_percentage": analytics.speech_percentage,
                    "longest_pause_s": analytics.longest_pause_s,
                    "mean_speech_prob": mean_sp_p,
                    "mean_non_speech_prob": mean_ns_p,
                    "prob_contrast": contrast,
                    "agreement_vs_silero_f1": None,
                    "roc_auc": None,
                    "pr_auc": None,
                    "precision": None,
                    "recall": None,
                    "f1": None,
                    "best_f1": None,
                    "best_threshold": None,
                    "false_positive_s": None,
                    "missed_speech_s": None,
                    "mean_boundary_error_ms": None,
                }

                if gt is not None:
                    acc = evaluate_against_ground_truth(pred_pairs, gt, duration_s)
                    row.update(acc.to_dict())
                    roc_auc, pr_auc = compute_roc_pr_auc(
                        vad_result.frame_probabilities,
                        vad_result.frame_duration_s,
                        gt,
                    )
                    best_f1, best_thresh = find_best_threshold_f1(
                        vad_result.frame_probabilities,
                        vad_result.frame_duration_s,
                        gt,
                    )
                    row["roc_auc"] = roc_auc
                    row["pr_auc"] = pr_auc
                    row["best_f1"] = best_f1
                    row["best_threshold"] = best_thresh

                per_run_rows.append(row)

    # Compute agreement against Silero baseline per file when Silero is present
    for row in per_run_rows:
        preds_for_file = file_predictions.get(row["file"], {})
        if "silero" in preds_for_file:
            if row["model"] == "silero":
                row["agreement_vs_silero_f1"] = 1.0
            else:
                silero_segs, dur_s = preds_for_file["silero"]
                model_segs, _ = preds_for_file[row["model"]]
                agree = evaluate_against_ground_truth(model_segs, silero_segs, dur_s)
                row["agreement_vs_silero_f1"] = agree.f1

    # Aggregate summary per model across all recordings
    summary: Dict[str, Dict[str, Any]] = {}
    for model_name in backends:
        rows = [r for r in per_run_rows if r["model"] == model_name]
        if not rows:
            continue
        total_audio_s = sum(r["duration_s"] for r in rows)
        total_proc_s = sum(r["processing_time_s"] for r in rows)
        total_cpu_s = sum(r["cpu_time_s"] for r in rows)
        overall_rtf = total_proc_s / total_audio_s if total_audio_s > 0 else 0.0
        speedup_x = (1.0 / overall_rtf) if overall_rtf > 0 else 0.0

        def _avg(field: str) -> Optional[float]:
            vals = [r[field] for r in rows if r[field] is not None]
            return round(sum(vals) / len(vals), 4) if vals else None

        prof = profiles.get(model_name, {})
        best_thresh_vals = [r["best_threshold"] for r in rows if r["best_threshold"] is not None]
        rec_thresh = (
            round(sum(best_thresh_vals) / len(best_thresh_vals), 2)
            if best_thresh_vals
            else None
        )

        summary[model_name] = {
            "files_evaluated": len(rows),
            "threshold_used": rows[0]["threshold_used"],
            "model_load_time_s": prof.get("model_load_time_s"),
            "native_rss_mb": prof.get("native_rss_mb"),
            "total_audio_s": round(total_audio_s, 3),
            "total_processing_s": round(total_proc_s, 4),
            "total_cpu_s": round(total_cpu_s, 4),
            "overall_rtf": round(overall_rtf, 5),
            "speedup_x": round(speedup_x, 1),
            "max_traced_peak_mb": max(r["traced_peak_mb"] for r in rows),
            "avg_prob_contrast": _avg("prob_contrast"),
            "avg_agreement_vs_silero_f1": _avg("agreement_vs_silero_f1"),
            "avg_roc_auc": _avg("roc_auc"),
            "avg_pr_auc": _avg("pr_auc"),
            "avg_precision": _avg("precision"),
            "avg_recall": _avg("recall"),
            "avg_f1": _avg("f1"),
            "avg_best_f1": _avg("best_f1"),
            "recommended_threshold": rec_thresh,
            "avg_boundary_error_ms": (
                round(avg_b, 2) if (avg_b := _avg("mean_boundary_error_ms")) is not None else None
            ),
        }

    result: Dict[str, Any] = {
        "runs": per_run_rows,
        "summary": summary,
        "verdict": _build_verdict(summary),
    }
    if include_timelines:
        result["timelines"] = timelines
    return result


def _collect_audio_inputs(inputs: Sequence[str]) -> List[Path]:
    files: List[Path] = []
    for raw in inputs:
        p = Path(raw).expanduser().resolve()
        if p.is_dir():
            for child in sorted(p.iterdir()):
                if child.is_file() and child.suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS:
                    files.append(child)
        elif p.is_file():
            files.append(p)
        else:
            logger.warning("Skipping missing path: %s", raw)
    return files


def _print_summary_table(report: Dict[str, Any]) -> None:
    summary = report["summary"]
    print("\n=== VAD Comparison Summary ===")
    header = (
        f"{'Model':<12} {'Thresh':>6} {'RTF':>8} {'Speed':>7} {'RSS(MB)':>8} "
        f"{'Contrast':>8} {'SileroF1':>8} {'ROC-AUC':>7} {'F1':>6} {'BestF1':>7} {'BndErr':>7}"
    )
    print(header)
    print("-" * len(header))
    for model, stats in summary.items():
        rss = f"{stats['native_rss_mb']:.1f}" if stats["native_rss_mb"] is not None else "-"
        con = f"{stats['avg_prob_contrast']:.3f}" if stats["avg_prob_contrast"] is not None else "-"
        agr = (
            f"{stats['avg_agreement_vs_silero_f1']:.3f}"
            if stats["avg_agreement_vs_silero_f1"] is not None
            else "-"
        )
        auc = f"{stats['avg_roc_auc']:.3f}" if stats["avg_roc_auc"] is not None else "-"
        f1 = f"{stats['avg_f1']:.3f}" if stats["avg_f1"] is not None else "-"
        bf1 = f"{stats['avg_best_f1']:.3f}" if stats["avg_best_f1"] is not None else "-"
        bnd = (
            f"{stats['avg_boundary_error_ms']:.1f}ms"
            if stats["avg_boundary_error_ms"] is not None
            else "-"
        )
        print(
            f"{model:<12} {stats['threshold_used']:>6.2f} {stats['overall_rtf']:>8.5f} "
            f"{stats['speedup_x']:>6.1f}x {rss:>8} {con:>8} {agr:>8} "
            f"{auc:>7} {f1:>6} {bf1:>7} {bnd:>7}"
        )

    verdict = report.get("verdict") or {}
    if verdict:
        print("\nVerdict:")
        print(
            f"  Fastest: {verdict.get('fastest_model')} "
            f"(RTF {verdict.get('fastest_rtf')}, {verdict.get('fastest_speedup_x')}x real-time)"
        )
        print(
            f"  Lowest RAM: {verdict.get('lowest_memory_model')} "
            f"({verdict.get('lowest_memory_mb')} MB)"
        )
        print(f"  Accuracy: {verdict.get('accuracy_note')}")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="vad-benchmark",
        description="Compare Silero VAD, TEN VAD, and ISSEN VAD on the same interview recordings.",
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help="Audio file paths or directories containing 5-10 interview recordings.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["silero", "silero_onnx", "ten", "issen"],
        help="Models to compare (choices: silero, silero_onnx, ten, issen).",
    )
    parser.add_argument(
        "--issen-onnx",
        default=None,
        help="Path to downloaded issen-vad.onnx file.",
    )
    parser.add_argument(
        "--ten-hop-size",
        type=int,
        default=256,
        choices=[160, 256],
        help="TEN VAD hop size in samples at 16 kHz (160=10ms, 256=16ms).",
    )
    parser.add_argument(
        "--annotations",
        default=None,
        help="Optional JSON file with manually annotated speech [start_s, end_s] timestamps.",
    )
    parser.add_argument("--threshold", type=float, default=0.45)
    parser.add_argument("--ten-threshold", type=float, default=None, help="Optional TEN VAD threshold override.")
    parser.add_argument("--issen-threshold", type=float, default=None, help="Optional ISSEN VAD threshold override.")
    parser.add_argument("--min-speech-ms", type=int, default=120)
    parser.add_argument("--min-silence-ms", type=int, default=300)
    parser.add_argument("-o", "--output-json", default=None, help="Save detailed JSON results.")
    parser.add_argument("--output-csv", default=None, help="Save per-recording CSV table.")
    args = parser.parse_args(argv)

    configure_logging(level="INFO")
    files = _collect_audio_inputs(args.inputs)
    if not files:
        logger.error("No valid audio files found in inputs.")
        return 1

    backends, profiles = build_candidate_backends(
        args.models,
        issen_onnx=args.issen_onnx,
        ten_hop_size=args.ten_hop_size,
    )
    if not backends:
        logger.error("No VAD backends could be loaded.")
        return 1

    thresholds: Dict[str, float] = {}
    if args.ten_threshold is not None:
        thresholds["ten"] = args.ten_threshold
    if args.issen_threshold is not None:
        thresholds["issen"] = args.issen_threshold

    annotations = load_annotations(Path(args.annotations)) if args.annotations else {}
    report = run_benchmark(
        audio_files=files,
        backends=backends,
        vad_config=VADConfig(
            threshold=args.threshold,
            min_speech_duration_ms=args.min_speech_ms,
            min_silence_duration_ms=args.min_silence_ms,
        ),
        annotations=annotations,
        model_profiles=profiles,
        model_thresholds=thresholds,
    )

    _print_summary_table(report)

    if args.output_json:
        out_json = Path(args.output_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        logger.info("Saved comparison JSON to %s", out_json)

    if args.output_csv and report["runs"]:
        out_csv = Path(args.output_csv)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = list(report["runs"][0].keys())
        with out_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(report["runs"])
        logger.info("Saved comparison CSV to %s", out_csv)

    return 0


if __name__ == "__main__":
    sys.exit(main())
