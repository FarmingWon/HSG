from typing import Optional

import torch


def consistency_loss(a_t: torch.Tensor, valid_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """L_cons = mean(||a_t||_2^2), Paper Sec. 3.6 Eq. (21)."""
    if valid_mask is not None:
        if not torch.any(valid_mask):
            return torch.zeros((), device=a_t.device, dtype=a_t.dtype)
        a_t = a_t[valid_mask]
    return a_t.pow(2).sum(dim=-1).mean()
