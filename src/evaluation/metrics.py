# Evaluation metrics. Paper Sec. 4.1
import numpy as np
from typing import Dict, List, Tuple
from scipy.ndimage import maximum_filter1d, label as _label_segments, maximum as _segment_maximum
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_fscore_support


def _point_adjust_with_labels(y_pred: np.ndarray, labels: np.ndarray, num: int) -> np.ndarray:
    y_pred_adj = y_pred.copy()
    if num == 0:
        return y_pred_adj
    seg_has_hit = _segment_maximum(y_pred, labels=labels, index=np.arange(1, num + 1))
    lut = np.zeros(num + 1, dtype=y_pred.dtype)
    lut[1:] = seg_has_hit
    mask = labels > 0
    y_pred_adj[mask] = np.maximum(y_pred[mask], lut[labels[mask]])
    return y_pred_adj


def point_adjustment(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    labels, num = _label_segments(np.asarray(y_true))
    return _point_adjust_with_labels(y_pred, labels, num)


def compute_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    point_adjust: bool = True,
) -> Dict[str, float]:
    y_pred_raw = (scores >= threshold).astype(int)
    y_pred = point_adjustment(y_true, y_pred_raw) if point_adjust else y_pred_raw

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    precision_raw, recall_raw, f1_raw, _ = precision_recall_fscore_support(
        y_true, y_pred_raw, average="binary", zero_division=0
    )

    try:
        auroc = roc_auc_score(y_true, scores)
    except ValueError:
        auroc = float("nan")

    try:
        auprc = average_precision_score(y_true, scores)
    except ValueError:
        auprc = float("nan")

    delay = detection_delay(y_true, y_pred)

    try:
        vroc = vus_roc(y_true, scores)
    except ValueError:
        vroc = float("nan")
    try:
        vpr = vus_pr(y_true, scores)
    except ValueError:
        vpr = float("nan")
    aff_precision, aff_recall = affiliation_precision_recall(y_true, y_pred_raw)
    aff_f1 = _safe_f1(aff_precision, aff_recall)

    return {
        "precision": float(precision_raw),
        "recall": float(recall_raw),
        "f1_raw": float(f1_raw),
        "precision_point_adjusted": float(precision),
        "recall_point_adjusted": float(recall),
        "f1": float(f1),
        "point_adjusted_f1": float(f1),
        "auroc": float(auroc),
        "auprc": float(auprc),
        "detection_delay": float(delay),
        "vus_roc": float(vroc),
        "vus_pr": float(vpr),
        "affiliation_precision": float(aff_precision),
        "affiliation_recall": float(aff_recall),
        "affiliation_f1": float(aff_f1),
    }


def _safe_f1(precision: float, recall: float) -> float:
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def detection_delay(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    delays = []
    i = 0
    n = len(y_true)
    while i < n:
        if y_true[i] == 1:
            seg_start = i
            while i < n and y_true[i] == 1:
                i += 1
            seg_end = i
            for j in range(seg_start, seg_end):
                if y_pred[j] == 1:
                    delays.append(j - seg_start)
                    break
        else:
            i += 1

    return float(np.mean(delays)) if delays else 0.0



def _buffered_labels(y_true: np.ndarray, buffer_size: int) -> np.ndarray:
    if buffer_size <= 0:
        return y_true.astype(int)
    dilated = maximum_filter1d(y_true.astype(float), size=2 * buffer_size + 1)
    return (dilated > 0).astype(int)


def vus_roc(y_true: np.ndarray, scores: np.ndarray, max_buffer: int = None, n_buffers: int = 25) -> float:
    y_true = np.asarray(y_true)
    if max_buffer is None:
        max_buffer = max(1, len(y_true) // 20)
    buffers = np.unique(np.linspace(0, max_buffer, n_buffers).astype(int))
    aucs = []
    for b in buffers:
        y_b = _buffered_labels(y_true, int(b))
        if y_b.min() == y_b.max():
            continue
        aucs.append(roc_auc_score(y_b, scores))
    if not aucs:
        raise ValueError("vus_roc: no buffer width produced both classes (all-normal or all-anomalous labels)")
    return float(np.mean(aucs))


def vus_pr(y_true: np.ndarray, scores: np.ndarray, max_buffer: int = None, n_buffers: int = 25) -> float:
    y_true = np.asarray(y_true)
    if max_buffer is None:
        max_buffer = max(1, len(y_true) // 20)
    buffers = np.unique(np.linspace(0, max_buffer, n_buffers).astype(int))
    aps = []
    for b in buffers:
        y_b = _buffered_labels(y_true, int(b))
        if y_b.min() == y_b.max():
            continue
        aps.append(average_precision_score(y_b, scores))
    if not aps:
        raise ValueError("vus_pr: no buffer width produced both classes (all-normal or all-anomalous labels)")
    return float(np.mean(aps))


def _segments(binary: np.ndarray) -> List[Tuple[int, int]]:
    """Contiguous runs of 1s as [start, end) index pairs."""
    segments = []
    n = len(binary)
    i = 0
    while i < n:
        if binary[i] == 1:
            j = i
            while j < n and binary[j] == 1:
                j += 1
            segments.append((i, j))
            i = j
        else:
            i += 1
    return segments


def _distance_to_nearest_segment_array(n: int, segments: List[Tuple[int, int]]) -> np.ndarray:
    is_in = np.zeros(n, dtype=bool)
    for s, e in segments:
        is_in[s:e] = True

    dist = np.full(n, n, dtype=np.int64)
    dist[is_in] = 0

    running = n
    for i in range(n):
        if is_in[i]:
            running = 0
        else:
            running += 1
        if running < dist[i]:
            dist[i] = running

    running = n
    for i in range(n - 1, -1, -1):
        if is_in[i]:
            running = 0
        else:
            running += 1
        if running < dist[i]:
            dist[i] = running

    return dist


def affiliation_precision_recall(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float]:
    n = len(y_true)
    true_segments = _segments(np.asarray(y_true))
    pred_segments = _segments(np.asarray(y_pred))

    if not true_segments and not pred_segments:
        return 1.0, 1.0
    if not true_segments:
        return 0.0, 1.0
    if not pred_segments:
        return 1.0, 0.0

    dist_to_pred = _distance_to_nearest_segment_array(n, pred_segments)
    dist_to_true = _distance_to_nearest_segment_array(n, true_segments)

    recalls = []
    for i, (s, e) in enumerate(true_segments):
        zone_left = 0 if i == 0 else (true_segments[i - 1][1] + s) // 2
        zone_right = n if i == len(true_segments) - 1 else (e + true_segments[i + 1][0]) // 2
        zone_len = max(zone_right - zone_left, 1)
        mean_dist = dist_to_pred[s:e].mean()
        recalls.append(1.0 - min(mean_dist / zone_len, 1.0))

    precisions = []
    for s, e in pred_segments:
        left_bound = max((te for (_, te) in true_segments if te <= s), default=0)
        right_bound = min((ts for (ts, _) in true_segments if ts >= e), default=n)
        zone_len = max(right_bound - left_bound, 1)
        mean_dist = dist_to_true[s:e].mean()
        precisions.append(1.0 - min(mean_dist / zone_len, 1.0))

    return float(np.mean(precisions)), float(np.mean(recalls))


def affiliation_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    precision, recall = affiliation_precision_recall(y_true, y_pred)
    return _safe_f1(precision, recall)
