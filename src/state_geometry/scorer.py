from typing import Dict, Optional

import torch

from .standardizer import RobustDescriptorStandardizer

# Paper Appendix D.2: HSG-2nd, equal weight on all four standardized descriptors.
DEFAULT_WEIGHTS = {"theta": 1.0, "omega": 1.0, "alpha": 1.0, "rho": 1.0}

# Paper Appendix D.2 / Sec 4.2
HSG_1ST_WEIGHTS = {"theta": 1.0, "omega": 1.0, "alpha": 0.0, "rho": 0.0}


class GeometricPerturbationScorer:
    def __init__(
        self,
        weights: Optional[Dict[str, float]] = None,
        standardizer: Optional[RobustDescriptorStandardizer] = None,
    ):
        self.weights = dict(weights) if weights is not None else dict(DEFAULT_WEIGHTS)
        for name, w in self.weights.items():
            if w < 0:
                raise ValueError(f"Phi_t weights must be nonnegative, got {name}={w}")
        self.standardizer = standardizer or RobustDescriptorStandardizer()

    def fit(
        self,
        descriptors: Dict[str, torch.Tensor],
        valid_mask: Optional[torch.Tensor] = None,
    ) -> "GeometricPerturbationScorer":
        self.standardizer.fit(descriptors, valid_mask)
        return self

    def score(
        self,
        descriptors: Dict[str, torch.Tensor],
        geometry_mode: Optional[str] = None,
        descriptor_set: Optional[str] = None,
    ) -> Dict[str, object]:
        standardized = self.standardizer.transform(descriptors)
        phi = None
        for name, weight in self.weights.items():
            if weight == 0.0 or name not in standardized:
                continue
            term = weight * standardized[name]
            phi = term if phi is None else phi + term
        if phi is None:
            phi = torch.zeros_like(next(iter(standardized.values())))

        out = {f"{name}_standardized": value for name, value in standardized.items()}
        out["phi"] = phi
        out["_geometry_mode"] = geometry_mode
        out["_descriptor_set"] = descriptor_set or ",".join(k for k, w in self.weights.items() if w != 0.0)
        return out
