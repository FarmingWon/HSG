import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from state_geometry.scorer import GeometricPerturbationScorer, DEFAULT_WEIGHTS


def test_higher_phi_score_means_more_anomalous():
    torch.manual_seed(0)
    n_normal, n_anom = 200, 200
    normal = {
        "theta": torch.randn(n_normal) * 0.1,
        "omega": torch.randn(n_normal) * 0.1,
        "alpha": torch.randn(n_normal) * 0.1,
        "rho": torch.randn(n_normal) * 0.1,
    }
    anomalous = {k: v + 3.0 for k, v in normal.items()}
    scorer = GeometricPerturbationScorer(weights=DEFAULT_WEIGHTS)
    scorer.fit(normal)

    normal_scores = scorer.score(normal)["phi"].numpy()
    anom_scores = scorer.score(anomalous)["phi"].numpy()

    y_true = np.concatenate([np.zeros(n_normal), np.ones(n_anom)])
    scores = np.concatenate([normal_scores, anom_scores])
    auroc = roc_auc_score(y_true, scores)
    assert auroc > 0.9, f"expected clearly-separable synthetic case to score AUROC>0.9, got {auroc}"
