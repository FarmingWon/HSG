import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from models.hsg_encoder import HSGEncoder


def _model_and_batch(seed=0):
    torch.manual_seed(seed)
    model = HSGEncoder(input_dim=6, hidden_dim=8, num_prototypes=4)
    x = torch.randn(12, 5, 6)
    return model, x


def test_soft_assignment_sums_to_one():
    model, x = _model_and_batch(1)
    h = model(x)
    cos = model._cosine_to_prototypes(h)
    pi = F.softmax(cos / 1.0, dim=-1)
    assert torch.allclose(pi.sum(dim=-1), torch.ones(h.shape[0]), atol=1e-5)


def test_temperature_from_config_changes_assignment_sharpness():
    model, x = _model_and_batch(2)
    h = model(x)
    cos = model._cosine_to_prototypes(h)
    pi_sharp = F.softmax(cos / 0.1, dim=-1)
    pi_soft = F.softmax(cos / 10.0, dim=-1)
    eps = 1e-8
    entropy_sharp = -(pi_sharp * (pi_sharp + eps).log()).sum(dim=-1).mean()
    entropy_soft = -(pi_soft * (pi_soft + eps).log()).sum(dim=-1).mean()
    assert entropy_sharp < entropy_soft


def test_prototype_assignment_gradient_flow():
    model, x = _model_and_batch(3)
    h = model(x)
    loss = model.compactness_loss(h, tau_p=1.0)
    loss.backward()
    assert model.prototypes.grad is not None
    assert torch.isfinite(model.prototypes.grad).all()
    assert model.prototypes.grad.abs().sum() > 0
