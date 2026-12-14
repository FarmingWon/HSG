import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from data.windowing import make_windows
from state_geometry.geometry import HypersphericalStateGeometry


def test_no_window_spans_two_traces():
    trace_a = np.ones((20, 4), dtype=np.float32)
    trace_b = np.zeros((20, 4), dtype=np.float32)  # visually distinguishable

    wa = make_windows(trace_a, window_size=5, stride=1, trace_id="A")
    wb = make_windows(trace_b, window_size=5, stride=1, trace_id="B")

    assert np.all(wa.windows == 1.0)
    assert np.all(wb.windows == 0.0)


def test_descriptor_history_does_not_cross_trace_boundary():
    d = 4
    a_end = F.normalize(torch.tensor([[1.0, 0.0, 0.0, 0.0]]), dim=-1)
    b_start_direction = F.normalize(torch.tensor([[-1.0, 0.01, 0.0, 0.0]]), dim=-1)  # ~antipodal to a_end

    prototypes = F.normalize(torch.randn(2, d), dim=-1)
    geo = HypersphericalStateGeometry(geometry_mode="intrinsic")

    trace_b_states = torch.cat([b_start_direction, F.normalize(torch.randn(5, d), dim=-1)], dim=0)
    out_correct = geo(trace_b_states, prototypes, prev_h=None, prev_prev_h=None)
    assert not bool(out_correct["valid_omega"][0])

    out_wrong = geo(trace_b_states, prototypes, prev_h=a_end, prev_prev_h=None)
    assert bool(out_wrong["valid_omega"][0])
    assert out_wrong["omega"][0].item() > 3.0  # ~pi: a real (wrong) cross-boundary jump


def test_no_omega_alpha_rho_computed_between_independently_windowed_traces():
    trace_a = torch.ones(10, 4)
    trace_a = F.normalize(trace_a, dim=-1)
    trace_b = -torch.ones(10, 4)
    trace_b = F.normalize(trace_b, dim=-1)
    prototypes = F.normalize(torch.randn(2, 4), dim=-1)
    geo = HypersphericalStateGeometry(geometry_mode="intrinsic")

    out_a = geo(trace_a, prototypes, prev_h=None, prev_prev_h=None)
    out_b = geo(trace_b, prototypes, prev_h=None, prev_prev_h=None)
    assert not bool(out_a["valid_omega"][0])
    assert not bool(out_b["valid_omega"][0])
