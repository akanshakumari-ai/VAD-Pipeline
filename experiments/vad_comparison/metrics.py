"""Threshold-dependent & threshold-independent accuracy and probability-separation metrics."""

from dataclasses import asdict, dataclass
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple


@dataclass
class AccuracyMetrics:
    """Comparison against manually annotated ground-truth speech intervals."""

    precision: float
    recall: float
    f1: float
    false_positive_s: float
    missed_speech_s: float
    mean_boundary_error_ms: Optional[float]
    matched_gt_segments: int
    total_gt_segments: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _intervals_to_grid(
    intervals: Sequence[Tuple[float, float]],
    duration_s: float,
    step_s: float = 0.01,
) -> List[bool]:
    n_steps = max(1, int(math.ceil(duration_s / step_s)))
    grid = [False] * n_steps
    for start_s, end_s in intervals:
        s_idx = max(0, min(n_steps, int(round(start_s / step_s))))
        e_idx = max(s_idx, min(n_steps, int(round(end_s / step_s))))
        for i in range(s_idx, e_idx):
            grid[i] = True
    return grid


def _segment_iou(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    if inter <= 0.0:
        return 0.0
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0.0 else 0.0


def evaluate_against_ground_truth(
    predicted_intervals: Sequence[Tuple[float, float]],
    ground_truth_intervals: Sequence[Tuple[float, float]],
    duration_s: float,
    step_s: float = 0.01,
    iou_match_threshold: float = 0.3,
) -> AccuracyMetrics:
    """Compute frame-level Precision, Recall, F1, FP/FN seconds, and boundary accuracy."""
    pred_grid = _intervals_to_grid(predicted_intervals, duration_s, step_s=step_s)
    gt_grid = _intervals_to_grid(ground_truth_intervals, duration_s, step_s=step_s)

    tp = sum(1 for p, g in zip(pred_grid, gt_grid) if p and g)
    fp = sum(1 for p, g in zip(pred_grid, gt_grid) if p and not g)
    fn = sum(1 for p, g in zip(pred_grid, gt_grid) if not p and g)

    precision = tp / float(tp + fp) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    recall = tp / float(tp + fn) if (tp + fn) > 0 else (1.0 if fp == 0 else 0.0)
    f1 = (
        (2.0 * precision * recall) / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    boundary_errors_ms: List[float] = []
    matched = 0
    for gt_seg in ground_truth_intervals:
        best_iou = 0.0
        best_pred: Optional[Tuple[float, float]] = None
        for pred_seg in predicted_intervals:
            iou = _segment_iou(gt_seg, pred_seg)
            if iou > best_iou:
                best_iou = iou
                best_pred = pred_seg
        if best_pred is not None and best_iou >= iou_match_threshold:
            matched += 1
            err_s = (abs(best_pred[0] - gt_seg[0]) + abs(best_pred[1] - gt_seg[1])) / 2.0
            boundary_errors_ms.append(err_s * 1000.0)

    mean_boundary_ms = (
        round(sum(boundary_errors_ms) / len(boundary_errors_ms), 2)
        if boundary_errors_ms
        else None
    )

    return AccuracyMetrics(
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1=round(f1, 4),
        false_positive_s=round(fp * step_s, 3),
        missed_speech_s=round(fn * step_s, 3),
        mean_boundary_error_ms=mean_boundary_ms,
        matched_gt_segments=matched,
        total_gt_segments=len(ground_truth_intervals),
    )


def _align_frame_labels(
    frame_probs: Sequence[float],
    frame_duration_s: float,
    ground_truth_intervals: Sequence[Tuple[float, float]],
) -> List[int]:
    """Label each model frame as 1 (speech) if its midpoint falls inside a GT interval."""
    labels: List[int] = []
    for idx in range(len(frame_probs)):
        mid_s = (idx + 0.5) * frame_duration_s
        is_speech = any(start <= mid_s <= end for start, end in ground_truth_intervals)
        labels.append(1 if is_speech else 0)
    return labels


def compute_roc_pr_auc(
    frame_probs: Optional[Sequence[float]],
    frame_duration_s: float,
    ground_truth_intervals: Sequence[Tuple[float, float]],
) -> Tuple[Optional[float], Optional[float]]:
    """Compute threshold-independent ROC-AUC and PR-AUC from raw frame probabilities."""
    if not frame_probs or frame_duration_s <= 0:
        return None, None

    labels = _align_frame_labels(frame_probs, frame_duration_s, ground_truth_intervals)
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None, None

    pairs = sorted(zip(frame_probs, labels), key=lambda x: x[0], reverse=True)

    # ROC-AUC via trapezoidal rule over sorted scores
    tps = 0
    fps = 0
    prev_tpr = 0.0
    prev_fpr = 0.0
    roc_auc = 0.0
    pr_auc = 0.0
    prev_recall = 0.0

    for _, label in pairs:
        if label == 1:
            tps += 1
        else:
            fps += 1
        tpr = tps / float(n_pos)
        fpr = fps / float(n_neg)
        roc_auc += (fpr - prev_fpr) * (tpr + prev_tpr) * 0.5
        prev_tpr = tpr
        prev_fpr = fpr

        precision = tps / float(tps + fps)
        if tpr > prev_recall:
            pr_auc += (tpr - prev_recall) * precision
            prev_recall = tpr

    return round(roc_auc, 4), round(pr_auc, 4)


def find_best_threshold_f1(
    frame_probs: Optional[Sequence[float]],
    frame_duration_s: float,
    ground_truth_intervals: Sequence[Tuple[float, float]],
    thresholds: Sequence[float] = (
        0.20,
        0.25,
        0.30,
        0.35,
        0.40,
        0.45,
        0.50,
        0.55,
        0.60,
        0.65,
        0.70,
        0.75,
        0.80,
    ),
) -> Tuple[Optional[float], Optional[float]]:
    """Sweep probability thresholds to find each model's optimal calibrated frame F1."""
    if not frame_probs or frame_duration_s <= 0:
        return None, None

    labels = _align_frame_labels(frame_probs, frame_duration_s, ground_truth_intervals)
    best_thresh: Optional[float] = None
    best_f1 = -1.0

    for thresh in thresholds:
        tp = sum(1 for p, y in zip(frame_probs, labels) if p >= thresh and y == 1)
        fp = sum(1 for p, y in zip(frame_probs, labels) if p >= thresh and y == 0)
        fn = sum(1 for p, y in zip(frame_probs, labels) if p < thresh and y == 1)
        prec = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = thresh

    return (round(best_f1, 4), best_thresh) if best_thresh is not None else (None, None)


def compute_probability_contrast(
    frame_probs: Optional[Sequence[float]],
    frame_duration_s: float,
    speech_intervals: Sequence[Tuple[float, float]],
) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """Measure speech vs. non-speech probability separation without needing ground truth.

    Returns `(mean_speech_prob, mean_non_speech_prob, contrast)` where higher contrast
    indicates cleaner separation between speech turns and pauses.
    """
    if not frame_probs or frame_duration_s <= 0:
        return None, None, None

    speech_vals: List[float] = []
    non_speech_vals: List[float] = []
    for idx, prob in enumerate(frame_probs):
        mid_s = (idx + 0.5) * frame_duration_s
        if any(s <= mid_s <= e for s, e in speech_intervals):
            speech_vals.append(float(prob))
        else:
            non_speech_vals.append(float(prob))

    if not speech_vals or not non_speech_vals:
        mean_sp = round(sum(speech_vals) / len(speech_vals), 4) if speech_vals else None
        mean_ns = round(sum(non_speech_vals) / len(non_speech_vals), 4) if non_speech_vals else None
        return mean_sp, mean_ns, None

    mean_sp = sum(speech_vals) / len(speech_vals)
    mean_ns = sum(non_speech_vals) / len(non_speech_vals)
    return round(mean_sp, 4), round(mean_ns, 4), round(mean_sp - mean_ns, 4)
