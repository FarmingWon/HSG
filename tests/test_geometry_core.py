import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from state_geometry.geometry import geodesic_distance, log_map


def _random_unit(n, d, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, d, generator=g)
    return x / x.norm(dim=-1, keepdim=True)


def test_hyperspherical_state_unit_norm_random():
    s = _random_unit(16, 8, seed=1)
    assert torch.allclose(s.norm(dim=-1), torch.ones(16), atol=1e-5)


def test_hyperspherical_state_unit_norm_near_zero_input_still_unit_after_normalize():
    z = torch.full((4, 8), 1e-6)
    s = z / z.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    assert torch.isfinite(s).all()
    assert torch.allclose(s.norm(dim=-1), torch.ones(4), atol=1e-3)


def test_geodesic_distance_self_is_zero():
    s = _random_unit(10, 6, seed=2)
    d = geodesic_distance(s, s)
    assert torch.allclose(d, torch.zeros(10), atol=1e-3)


def test_geodesic_distance_is_symmetric():
    u = _random_unit(10, 6, seed=3)
    v = _random_unit(10, 6, seed=4)
    assert torch.allclose(geodesic_distance(u, v), geodesic_distance(v, u), atol=1e-5)


def test_geodesic_distance_antipodal_is_finite_pi():
    u = _random_unit(5, 4, seed=5)
    v = -u
    d = geodesic_distance(u, v)
    assert torch.isfinite(d).all()
    assert torch.allclose(d, torch.full((5,), torch.pi), atol=1e-3)


def test_log_map_output_is_in_tangent_space():
    """log_map(u, v) must be orthogonal to the BASE state u (Appendix A.1, Eq. 25: Log_u(v) in T_u S^{d-1})."""
    u = _random_unit(20, 5, seed=6)
    v = _random_unit(20, 5, seed=7)
    tangent = log_map(u, v)
    dot = (tangent * u).sum(dim=-1)
    assert torch.allclose(dot, torch.zeros(20), atol=1e-4)


def test_log_map_no_nan_or_inf():
    u = _random_unit(30, 4, seed=8)
    v = _random_unit(30, 4, seed=9)
    tangent = log_map(u, v)
    assert torch.isfinite(tangent).all()
