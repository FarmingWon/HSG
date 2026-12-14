# Threshold calibration. Paper Table 5/Sec 4.1
import numpy as np


def percentile_threshold(scores: np.ndarray, percentile: float = 95) -> float:
    return float(np.percentile(scores, percentile))


def pot_threshold(scores: np.ndarray, q: float = 1e-3, level: float = 0.98) -> float:
    from scipy.stats import genpareto

    t = np.percentile(scores, level * 100)
    excesses = scores[scores > t] - t
    if len(excesses) < 10:
        return float(t)
    try:
        c, loc, scale = genpareto.fit(excesses, floc=0)
        threshold = t + (scale / c) * (pow(q / len(excesses) * len(scores), -c) - 1)
    except Exception:
        threshold = float(t)
    return float(threshold)
