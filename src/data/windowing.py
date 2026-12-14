from typing import List, NamedTuple, Optional

import numpy as np


class WindowedTrace(NamedTuple):
    trace_id: str
    windows: np.ndarray       # (num_windows, window_size, n_features)
    window_labels: np.ndarray  # (num_windows,), 1 if any point in [i, i+window) is anomalous
    label: Optional[int]      # trace-level label (Gait), or None for point-level datasets


def make_windows(
    data: np.ndarray,
    window_size: int,
    stride: int,
    labels: Optional[np.ndarray] = None,
    trace_id: str = "trace",
    trace_label: Optional[int] = None,
) -> WindowedTrace:
    t = data.shape[0]
    if t < window_size:
        return WindowedTrace(trace_id, np.empty((0, window_size, data.shape[1]), dtype=data.dtype),
                              np.empty((0,), dtype=np.int64), trace_label)
    starts = np.arange(0, t - window_size + 1, stride)
    windows = np.stack([data[s:s + window_size] for s in starts], axis=0)
    if labels is not None:
        window_labels = np.array([int(labels[s:s + window_size].any()) for s in starts], dtype=np.int64)
    else:
        window_labels = np.zeros(len(starts), dtype=np.int64)
    return WindowedTrace(trace_id, windows, window_labels, trace_label)


def concat_traces(traces: List[WindowedTrace]):
    all_windows = np.concatenate([tr.windows for tr in traces], axis=0) if traces else np.empty((0,))
    all_labels = np.concatenate([tr.window_labels for tr in traces], axis=0) if traces else np.empty((0,))
    trace_ids = np.concatenate([[tr.trace_id] * len(tr.windows) for tr in traces]) if traces else np.empty((0,), dtype=object)
    return all_windows, all_labels, trace_ids
