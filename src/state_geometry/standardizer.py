from typing import Dict, Optional

import torch


class RobustDescriptorStandardizer:
    def __init__(self, eps: float = 1e-8):
        self.eps = eps
        self._median: Dict[str, torch.Tensor] = {}
        self._iqr: Dict[str, torch.Tensor] = {}
        self._fitted = False

    def fit(
        self,
        descriptors: Dict[str, torch.Tensor],
        valid_mask: Optional[torch.Tensor] = None,
    ) -> "RobustDescriptorStandardizer":
        for name, values in descriptors.items():
            v = values.detach().flatten()
            m = valid_mask.flatten() if valid_mask is not None else None
            if m is not None:
                v = v[m]
            if v.numel() == 0:
                median = torch.zeros((), dtype=values.dtype)
                iqr = torch.ones((), dtype=values.dtype)
            else:
                q = torch.quantile(v.float(), torch.tensor([0.25, 0.5, 0.75], device=v.device))
                median = q[1].to(values.dtype)
                iqr = (q[2] - q[0]).to(values.dtype)
            self._median[name] = median.cpu()
            self._iqr[name] = iqr.cpu()
        self._fitted = True
        return self

    def transform(self, descriptors: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        if not self._fitted:
            raise RuntimeError("RobustDescriptorStandardizer.transform() called before fit().")
        out: Dict[str, torch.Tensor] = {}
        for name, values in descriptors.items():
            if name not in self._median:
                raise KeyError(f"Standardizer was not fit on descriptor {name!r}")
            median = self._median[name].to(values.device, values.dtype)
            iqr = self._iqr[name].to(values.device, values.dtype)
            denom = torch.where(iqr.abs() > self.eps, iqr, torch.ones_like(iqr))
            out[name] = (values - median) / denom
        return out

    def state_dict(self) -> Dict:
        return {
            "median": {k: v.clone() for k, v in self._median.items()},
            "iqr": {k: v.clone() for k, v in self._iqr.items()},
            "fitted": self._fitted,
        }

    def load_state_dict(self, state: Dict) -> None:
        self._median = {k: v.clone() for k, v in state["median"].items()}
        self._iqr = {k: v.clone() for k, v in state["iqr"].items()}
        self._fitted = state.get("fitted", True)
