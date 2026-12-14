import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from models.hsg_encoder import HSGEncoder
from state_geometry.losses import consistency_loss


def _model(seed=0, K=3, d=4):
    torch.manual_seed(seed)
    return HSGEncoder(input_dim=6, hidden_dim=d, num_prototypes=K)


def test_compactness_loss_matches_eq19_exactly():
    model = _model(1, K=2, d=3)
    with torch.no_grad():
        model.prototypes.data = F.normalize(torch.eye(3)[:2], dim=-1)
    h = F.normalize(torch.tensor([[1.0, 0.1, 0.0], [0.0, 1.0, 0.2]]), dim=-1)
    tau_p = 1.0
    cos = h @ model._normalized_prototypes().t()
    pi = F.softmax(cos / tau_p, dim=-1)
    expected = (pi * (1.0 - cos)).sum(dim=-1).mean()
    actual = model.compactness_loss(h, tau_p)
    assert torch.allclose(actual, expected, atol=1e-6)


def test_smoothness_loss_matches_eq20_exactly():
    model = _model(2)
    h = F.normalize(torch.randn(5, 4), dim=-1)
    config = {"alpha": 0.0, "beta": 1.0, "lambda_smooth": 1.0, "use_soft_compactness": False,
              "use_proto_separation": False, "use_usage_balance_loss": False, "use_geometry_loss": False}
    loss = model.compute_train_loss(h, prev_h=None, config=config)
    expected = (1.0 - (h[1:] * h[:-1]).sum(dim=-1)).mean()
    assert torch.allclose(loss, expected, atol=1e-5)


def test_prototype_separation_loss_matches_eq22_exactly():
    model = _model(3, K=3, d=4)
    proto = model._normalized_prototypes()
    sim = proto @ proto.t()
    K = proto.shape[0]
    off_diag_sum = 0.0
    count = 0
    for i in range(K):
        for j in range(K):
            if i != j:
                off_diag_sum += max(0.0, sim[i, j].item() - 0.2)
                count += 1
    expected = off_diag_sum / count
    actual = model._prototype_separation_loss(separation_margin=0.2).item()
    assert abs(actual - expected) < 1e-5


def test_usage_balance_loss_is_kl_to_uniform_and_zero_when_uniform():
    model = _model(4, K=2, d=2)
    with torch.no_grad():
        model.prototypes.data = F.normalize(torch.tensor([[1.0, 0.0], [-1.0, 0.0]]), dim=-1)
    h = F.normalize(torch.tensor([[1.0, 0.001], [-1.0, 0.001]]), dim=-1)
    loss = model._usage_balance_loss(h, tau_p=0.01)
    assert loss.item() < 1e-2


def test_consistency_loss_matches_eq21_exactly():
    a_t = torch.tensor([[1.0, 2.0], [0.0, 0.0], [3.0, -1.0]])
    expected = (a_t ** 2).sum(dim=-1).mean()
    assert torch.allclose(consistency_loss(a_t), expected)


def test_loss_terms_zero_contribution_when_disabled():
    model = _model(5, K=3, d=4)
    h = F.normalize(torch.randn(6, 4), dim=-1)
    base_config = {"alpha": 0.5, "beta": 0.0, "lambda_smooth": 1.0, "use_soft_compactness": False,
                   "use_proto_separation": False, "use_usage_balance_loss": False, "use_geometry_loss": False}
    with_sep = dict(base_config, use_proto_separation=True, lambda_proto_sep=0.3, separation_margin=0.2)
    loss_without = model.compute_train_loss(h, None, base_config)
    loss_with = model.compute_train_loss(h, None, with_sep)
    expected_delta = 0.3 * model._prototype_separation_loss(0.2)
    assert torch.allclose(loss_with - loss_without, expected_delta, atol=1e-5)


def test_margin_magnitude_temporal_losses_are_excluded_from_config():
    model = _model(6, K=2, d=3)
    h = F.normalize(torch.randn(4, 3), dim=-1)
    config = {"alpha": 0.5, "beta": 0.0, "use_soft_compactness": False,
              "use_proto_separation": False, "use_usage_balance_loss": False, "use_geometry_loss": False}
    config_with_nonpaper_flags = dict(config, use_margin_loss=True, use_magnitude_score=True,
                                       use_temporal_transition_loss=True)
    loss_a = model.compute_train_loss(h, None, config)
    loss_b = model.compute_train_loss(h, None, config_with_nonpaper_flags)
    assert torch.allclose(loss_a, loss_b)
    assert not hasattr(model, "_angular_margin_loss")
    assert not hasattr(model, "_temporal_transition_loss")
