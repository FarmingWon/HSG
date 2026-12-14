import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from state_geometry.geometry import HypersphericalStateGeometry


def _random_trajectory(n=8, d=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, d, generator=g)
    return F.normalize(x, dim=-1)


def test_first_and_second_order_descriptor_dims():
    states = _random_trajectory(10, 5, seed=1)
    prototypes = F.normalize(torch.randn(3, 5), dim=-1)
    geo = HypersphericalStateGeometry(geometry_mode="intrinsic")
    out = geo(states, prototypes)
    first = torch.stack([out["theta"], out["omega"]], dim=-1)
    second = torch.stack([out["theta"], out["omega"], out["alpha"], out["rho"]], dim=-1)
    assert first.shape == (10, 2)
    assert second.shape == (10, 4)


def test_descriptor_alignment_first_valid_index():
    states = _random_trajectory(10, 5, seed=2)
    prototypes = F.normalize(torch.randn(3, 5), dim=-1)
    geo = HypersphericalStateGeometry(geometry_mode="intrinsic")
    out = geo(states, prototypes)
    assert not out["valid_omega"][0]
    assert out["valid_omega"][1:].all()
    assert not out["valid_alpha"][0] and not out["valid_alpha"][1]
    assert out["valid_alpha"][2:].all()


def test_constant_trajectory_descriptors_are_zero_and_finite():
    s = F.normalize(torch.tensor([1.0, 0.2, 0.0, 0.0]), dim=-1).unsqueeze(0).repeat(8, 1)
    prototypes = F.normalize(torch.randn(2, 4), dim=-1)
    geo = HypersphericalStateGeometry(geometry_mode="intrinsic")
    out = geo(s, prototypes)
    assert torch.isfinite(out["omega"]).all()
    assert torch.allclose(out["omega"][1:], torch.zeros(7), atol=1e-3)
    assert torch.allclose(out["alpha"][2:], torch.zeros(6), atol=1e-3)


def test_noisy_trajectory_descriptors_stay_finite():
    states = _random_trajectory(50, 6, seed=3)
    prototypes = F.normalize(torch.randn(4, 6), dim=-1)
    geo = HypersphericalStateGeometry(geometry_mode="intrinsic", low_speed_threshold=1e-4)
    out = geo(states, prototypes)
    for key in ("theta", "omega", "alpha", "rho"):
        assert torch.isfinite(out[key]).all()
