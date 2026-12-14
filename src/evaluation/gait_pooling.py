# Trace-level score pooling and threshold calibration for Gait. Paper Appendix D.2
from typing import Sequence

import numpy as np


def pool_trace_scores(window_scores: np.ndarray, top_frac: float = 0.1) -> float:
    """Mean of the highest-scoring `top_frac` fraction of windows within one trace."""
    if window_scores.size == 0:
        return 0.0
    k = max(1, int(np.ceil(top_frac * window_scores.size)))
    top_k = np.partition(window_scores, -k)[-k:]
    return float(top_k.mean())


def pool_all_traces(per_trace_window_scores: Sequence[np.ndarray], top_frac: float = 0.1) -> np.ndarray:
    return np.array([pool_trace_scores(s, top_frac) for s in per_trace_window_scores])
