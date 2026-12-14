import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from state_geometry.geometry import HypersphericalStateGeometry, log_map, parallel_transport
from state_geometry.scorer import GeometricPerturbationScorer


def _geo(mode="intrinsic", low_speed_threshold=1e-4):
    return HypersphericalStateGeometry(geometry_mode=mode, low_speed_threshold=low_speed_threshold)


def test_speed_change_raises_alpha_not_rho():
    d = 3
    axis = F.normalize(torch.tensor([0.0, 0.0, 1.0]), dim=-1)
    base = torch.tensor([1.0, 0.0, 0.0])
    angles = torch.tensor([0.0, 0.05, 0.15, 0.35])  # accelerating steps along one direction
    states = []
    for a in angles:
        c, s = torch.cos(a), torch.sin(a)
        states.append(c * base + s * torch.cross(axis, base, dim=0))
    states = torch.stack(states)
    prototypes = F.normalize(torch.randn(2, d), dim=-1)
    out = _geo()(states, prototypes)
    assert out["alpha"][2:].sum() > 0
    assert out["rho"][2:].abs().sum() < 1e-2


def test_low_speed_steps_excluded_not_zero_imputed():
    states = F.normalize(torch.tensor([1.0, 0.0, 0.0, 0.0]), dim=-1).unsqueeze(0).repeat(6, 1)
    prototypes = F.normalize(torch.randn(2, 4), dim=-1)
    out = _geo(low_speed_threshold=1e-3)(states, prototypes)
    assert not out["valid_mask"][2:].any()  # masked invalid, not just zero


def test_log_map_antipodal_guard_stays_finite():
    u = F.normalize(torch.tensor([[1.0, 0.0, 0.0]]), dim=-1)
    v = F.normalize(torch.tensor([[-1.0, 1e-6, 0.0]]), dim=-1)
    out = log_map(u, v)
    assert torch.isfinite(out).all()


def test_parallel_transport_preserves_norm():
    u = F.normalize(torch.tensor([[1.0, 0.0, 0.0]]), dim=-1)
    v = F.normalize(torch.tensor([[0.0, 1.0, 0.0]]), dim=-1)
    w = torch.tensor([[0.0, 0.0, 1.0]])  # orthogonal to u
    transported = parallel_transport(u, v, w)
    assert torch.allclose(transported.norm(dim=-1), w.norm(dim=-1), atol=1e-5)
    # transported vector must remain orthogonal to the new base point v.
    assert torch.allclose((transported * v).sum(dim=-1), torch.zeros(1), atol=1e-5)


def test_scorer_zero_second_order_weights_ignore_alpha_rho():
    descriptors = {
        "theta": torch.tensor([0.1, 0.2, 0.3]),
        "omega": torch.tensor([0.4, 0.5, 0.6]),
        "alpha": torch.tensor([0.7, 0.8, 0.9]),
        "rho": torch.tensor([1.0, 1.1, 1.2]),
    }
    scorer = GeometricPerturbationScorer(weights={"theta": 1.0, "omega": 1.0, "alpha": 0.0, "rho": 0.0})
    scorer.fit(descriptors)
    out1 = scorer.score(descriptors)["phi"]
    perturbed = dict(descriptors)
    perturbed["alpha"] = descriptors["alpha"] * 100
    perturbed["rho"] = descriptors["rho"] * 100
    out2 = scorer.score(perturbed)["phi"]
    assert torch.allclose(out1, out2, atol=1e-5)


def test_scorer_rejects_negative_weights():
    try:
        GeometricPerturbationScorer(weights={"theta": -1.0})
        assert False, "expected ValueError"
    except ValueError:
        pass
