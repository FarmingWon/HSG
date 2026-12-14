# HSG encoder: 2-layer LSTM -> hyperspherical projection -> multi-prototype compactness/separation/usage-balance regularization + second-order geometry consistency loss.
import math
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from state_geometry.geometry import HypersphericalStateGeometry
from state_geometry.losses import consistency_loss


class TemporalEncoder(nn.Module):
    # Paper Sec. 3.1/Eq. (1): 2-layer LSTM encoder producing the Euclidean latent state z_t (the last layer's final hidden state).

    def __init__(self, input_dim: int, hidden_dim: int = 128, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, window_size, input_dim)
        _, (h_n, _) = self.lstm(x)
        # h_n: (num_layers, batch, hidden_dim) - take last layer
        return h_n[-1]  # (batch, hidden_dim)


class HSGEncoder(nn.Module):
    # Multi-prototype HSG encoder (paper Sec. 3.1-3.3).

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
        num_prototypes: int = 4,
        use_geometry_loss: bool = True,
        use_geometry_score: bool = True,
        geometry_mode: str = "intrinsic",
        lambda_geometry: float = 0.1,
        low_speed_threshold: float = 1e-4,
        use_soft_compactness: bool = True,
        tau_p: float = 1.0,
        use_usage_balance_loss: bool = True,
        lambda_usage_balance: float = 0.1,
    ):
        super().__init__()
        self.encoder = TemporalEncoder(input_dim, hidden_dim, num_layers, dropout)
        self.hidden_dim = hidden_dim
        self.num_prototypes = max(2, int(num_prototypes))
        # Paper Sec. 3.3, Eq. (5): C = {c_k}_{k=1}^K subset S^{d-1}.
        self.prototypes = nn.Parameter(torch.randn(self.num_prototypes, hidden_dim))
        with torch.no_grad():
            self.prototypes.data = F.normalize(self.prototypes.data, dim=-1)

        self._center_initialized = False

        self.use_geometry_loss = use_geometry_loss
        self.use_geometry_score = use_geometry_score
        self.geometry_mode = geometry_mode
        self.lambda_geometry = lambda_geometry
        self.geometry = HypersphericalStateGeometry(
            geometry_mode=geometry_mode, low_speed_threshold=low_speed_threshold
        )
        self.use_soft_compactness = use_soft_compactness
        self.tau_p = tau_p
        self.use_usage_balance_loss = use_usage_balance_loss
        self.lambda_usage_balance = lambda_usage_balance

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def project(self, z: torch.Tensor) -> torch.Tensor:
        """Paper Sec. 3.2: s_t = z_t / ||z_t||_2 
        (ell_2 normalization onto the unit hypersphere)."""
        return z / z.norm(dim=-1, keepdim=True).clamp(min=1e-8)

    def _normalized_prototypes(self) -> torch.Tensor:
        return F.normalize(self.prototypes, dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encode(x)
        return self.project(z)

    def initialize_center(self, h: torch.Tensor):
        """Initialize prototypes from batch directions"""
        with torch.no_grad():
            n = h.shape[0]
            if n >= self.num_prototypes:
                chunks = torch.chunk(h, self.num_prototypes, dim=0)
                proto = torch.stack([F.normalize(c.mean(dim=0), dim=0) for c in chunks], dim=0)
            else:
                reps = (self.num_prototypes + n - 1) // n
                proto = h.repeat(reps, 1)[:self.num_prototypes]
                proto = F.normalize(proto, dim=-1)
            self.prototypes.data = proto
        self._center_initialized = True

    def normalize_center(self):
        # Paper Sec. 3.6: re-normalize prototypes after each optimization step.
        with torch.no_grad():
            self.prototypes.data = F.normalize(self.prototypes.data, dim=-1)

    def _cosine_to_prototypes(self, h: torch.Tensor) -> torch.Tensor:
        return h @ self._normalized_prototypes().transpose(0, 1)

    def center_score(self, h: torch.Tensor) -> torch.Tensor:
        """ theta~_t = 1-max_k(c_k^T s_t), paper Sec. 3.3 Eq. (7)."""
        cos = self._cosine_to_prototypes(h)
        max_cos, _ = torch.max(cos, dim=-1)
        return 1.0 - max_cos

    def nearest_assignments(self, h: torch.Tensor) -> torch.Tensor:
        cos = self._cosine_to_prototypes(h)
        return torch.argmax(cos, dim=-1)

    def compactness_loss(self, h: torch.Tensor, tau_p: float) -> torch.Tensor:
        # L_comp, paper Sec. 3.6 Eq. (19): mean_t sum_k pi_{t,k}(1-s_t^Tc_k), pi_{t,k}=softmax_k(s_t^T c_k / tau_p).
        cos = self._cosine_to_prototypes(h)
        pi = F.softmax(cos / tau_p, dim=-1)
        return (pi * (1.0 - cos)).sum(dim=-1).mean()

    def _usage_balance_loss(self, h: torch.Tensor, tau_p: float) -> torch.Tensor:
        # Prototype-usage balancing, paper Appendix D.3: the soft-assignment mass pibar_k = (1/N) sum_t pi_{t,k}.
        cos = self._cosine_to_prototypes(h)
        pi = F.softmax(cos / tau_p, dim=-1)
        usage = pi.mean(dim=0)
        eps = 1e-8
        return (usage * (usage + eps).log()).sum() + math.log(self.num_prototypes)

    def _prototype_separation_loss(self, separation_margin: float) -> torch.Tensor:
        # L_sep, paper Sec. 3.6 Eq. (22): (1/(K(K-1))) sum_{i!=j} max(0, c_i^T c_j - delta).
        proto = self._normalized_prototypes()
        sim = proto @ proto.transpose(0, 1)
        eye = torch.eye(self.num_prototypes, device=sim.device, dtype=torch.bool)
        off_diag = sim[~eye]
        return F.relu(off_diag - separation_margin).mean()

    def collapse_diagnostics(self, h: torch.Tensor) -> Dict[str, float]:
        mean_dir = h.mean(dim=0)
        effective_state_variance = 1.0 - mean_dir.norm().clamp(max=1.0)

        assign = self.nearest_assignments(h)
        counts = torch.bincount(assign, minlength=self.num_prototypes).float()
        usage = counts / counts.sum().clamp(min=1.0)
        eps = 1e-8
        prototype_usage_entropy = -(usage * (usage + eps).log()).sum() / math.log(self.num_prototypes)

        return {
            "effective_state_variance": effective_state_variance.item(),
            "prototype_usage_entropy": prototype_usage_entropy.item(),
        }

    def _geometry_descriptors(
        self,
        h: torch.Tensor,
        prev_h: Optional[torch.Tensor],
        prev_prev_h: Optional[torch.Tensor],
        geometry_mode: str,
    ) -> Dict[str, torch.Tensor]:
        ph = prev_h[-1:].detach() if prev_h is not None else None
        pph = prev_prev_h[-1:].detach() if prev_prev_h is not None else None
        return self.geometry(h, self._normalized_prototypes(), prev_h=ph, prev_prev_h=pph, geometry_mode=geometry_mode)

    def compute_train_loss(
        self,
        h: torch.Tensor,
        prev_h: Optional[torch.Tensor],
        config: Dict[str, Any],
        prev_prev_h: Optional[torch.Tensor] = None,
        loss_breakdown: Optional[Dict[str, float]] = None,
    ) -> torch.Tensor:
        # Paper Sec. 3.6, Eq. (18): L = eta1*L_comp + eta2*L_smooth + eta3*L_cons + eta4*L_sep.
        alpha = config.get("alpha", 0.5)     # eta1 (compactness)
        beta = config.get("beta", 0.5)       # eta2 (smoothness)
        lambda_smooth = config.get("lambda_smooth", 1.0)
        use_proto_separation = config.get("use_proto_separation", True)

        lambda_proto_sep = config.get("lambda_proto_sep", 0.1)  # eta4 (separation)
        separation_margin = config.get("separation_margin", 0.2)
        use_soft_compactness = config.get("use_soft_compactness", self.use_soft_compactness)
        tau_p = config.get("tau_p", self.tau_p)
        use_usage_balance_loss = config.get("use_usage_balance_loss", self.use_usage_balance_loss)
        lambda_usage_balance = config.get("lambda_usage_balance", self.lambda_usage_balance)

        l_center = self.compactness_loss(h, tau_p) if use_soft_compactness else self.center_score(h).mean()

        # Paper Sec. 3.6, Eq. (20): L_smooth = mean_t(1 - s_t^T s_{t-1}).
        smooth_terms = []
        if beta > 0 and lambda_smooth > 0:
            if h.shape[0] > 1:
                smooth_terms.append((1.0 - (h[1:] * h[:-1].detach()).sum(dim=-1)).mean())
            if prev_h is not None:
                smooth_terms.append((1.0 - (h[:1] * prev_h[-1:].detach()).sum(dim=-1)).mean())
        l_smooth = torch.stack(smooth_terms).mean() if smooth_terms else torch.tensor(0.0, device=h.device)

        loss = alpha * l_center + beta * lambda_smooth * l_smooth

        if use_proto_separation:
            loss = loss + lambda_proto_sep * self._prototype_separation_loss(separation_margin)
        if use_usage_balance_loss:
            loss = loss + lambda_usage_balance * self._usage_balance_loss(h, tau_p)

        if loss_breakdown is not None:
            loss_breakdown["base_loss"] = loss.item()
            loss_breakdown["geometry_loss"] = 0.0
            loss_breakdown["weighted_geometry_loss"] = 0.0

        use_geometry_loss = config.get("use_geometry_loss", self.use_geometry_loss)
        if use_geometry_loss:
            lambda_geometry = config.get("lambda_geometry", self.lambda_geometry)  # eta3 (consistency)
            geometry_mode = config.get("geometry_mode", self.geometry_mode)
            geo = self._geometry_descriptors(h, prev_h, prev_prev_h, geometry_mode)
            # Paper Sec. 3.6, Eq. (21): L_cons = mean(||a_t||_2^2).
            l_cons = consistency_loss(geo["a_raw"], valid_mask=geo["valid_mask"])
            weighted_l_cons = lambda_geometry * l_cons
            loss = loss + weighted_l_cons
            if loss_breakdown is not None:
                loss_breakdown["geometry_loss"] = l_cons.item()
                loss_breakdown["weighted_geometry_loss"] = weighted_l_cons.item()
        return loss
