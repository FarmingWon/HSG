# Hyperspherical geometry and state descriptors from Sections 3.2-3.5 and Appendix A. 

from typing import Dict, Optional

import torch
import torch.nn as nn


def geodesic_distance(u: torch.Tensor, v: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """
    Angular geodesic distance between unit vectors u and v.
    Paper Section 3.4 defines d_g(u, v) = arccos(u^T v), which is used in Eq. (11): omega_t = ||v_t||_2 = d_g(s_{t-1}, s_t).
    Appendix A.1 also uses d_g(u,v)=arccos(u^T v) in the log-map/parallel-transport formulas.
    """
    dot = (u * v).sum(dim=-1).clamp(-1.0 + eps, 1.0 - eps)
    return torch.acos(dot)


def log_map(u: torch.Tensor, v: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """
    Riemannian log map on S^{d-1}: tangent vector at u pointing toward v, with norm equal to the geodesic distance d_g(u, v).
    Paper Appendix A.1, Eq. (25): Log_u(v) = (d_g(u,v)/sin(d_g(u,v))) * (v - (u^T v) u) in T_u S^{d-1}.
    """
    dot = (u * v).sum(dim=-1, keepdim=True).clamp(-1.0 + eps, 1.0 - eps)
    theta = torch.acos(dot)  # (N, 1)
    sin_theta = torch.sin(theta).clamp(min=eps)
    diff = v - dot * u
    coeff = theta / sin_theta
    result = coeff * diff
    near_identical = theta.squeeze(-1) < eps
    return torch.where(near_identical.unsqueeze(-1), torch.zeros_like(result), result)


def parallel_transport(u: torch.Tensor, v: torch.Tensor, w: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """
    Parallel-transport tangent vector w (at u, i.e. w . u == 0) along the geodesic from u to v, returning the transported vector in T_v S^{d-1}.
    Paper Appendix A.1, Eq. (26): Gamma^v_u(w) = w - (Log_u(v)^T w / d_g(u,v)^2) * (Log_u(v) + Log_v(u)).
    """
    dot_uv = (u * v).sum(dim=-1, keepdim=True).clamp(-1.0 + eps, 1.0 - eps)
    theta = torch.acos(dot_uv)  # (N, 1)
    v_perp = v - dot_uv * u
    v_perp_norm = v_perp.norm(dim=-1, keepdim=True).clamp(min=eps)
    e2 = v_perp / v_perp_norm
    a = (w * e2).sum(dim=-1, keepdim=True)
    w_perp = w - a * e2
    transported = w_perp + a * (torch.cos(theta) * e2 - torch.sin(theta) * u)
    near_identical = theta.squeeze(-1) < eps
    return torch.where(near_identical.unsqueeze(-1), w, transported)


def _prototype_theta(states: torch.Tensor, prototypes: torch.Tensor, mode: str, eps: float) -> torch.Tensor:
    """
    Position deviation theta_t.
    Paper Sec. 3.3, Eq. (6): theta_t = min_k d_g(s_t, c_k).
    """
    cos = states @ prototypes.transpose(0, 1)
    max_cos, _ = torch.max(cos, dim=-1)
    if mode == "intrinsic":
        return torch.acos(max_cos.clamp(-1.0 + eps, 1.0 - eps))
    return 1.0 - max_cos


class HypersphericalStateGeometry(nn.Module):
    # Computes g_t = (theta_t, omega_t, alpha_t, rho_t)
    def __init__(self, geometry_mode: str = "proxy", low_speed_threshold: float = 1e-4, eps: float = 1e-7):
        super().__init__()
        assert geometry_mode in ("proxy", "intrinsic")
        self.geometry_mode = geometry_mode
        self.low_speed_threshold = low_speed_threshold
        self.eps = eps

    def forward(
        self,
        states: torch.Tensor,
        prototypes: torch.Tensor,
        prev_h: Optional[torch.Tensor] = None,
        prev_prev_h: Optional[torch.Tensor] = None,
        geometry_mode: Optional[str] = None,
    ) -> Dict[str, torch.Tensor]:
        mode = geometry_mode or self.geometry_mode
        eps = self.eps
        n = states.shape[0]
        device = states.device

        history = []
        if prev_prev_h is not None:
            history.append(prev_prev_h.reshape(1, -1))
        if prev_h is not None:
            history.append(prev_h.reshape(1, -1))
        n_hist = len(history)
        full = torch.cat(history + [states], dim=0) if history else states

        theta_full = _prototype_theta(full, prototypes, mode, eps)
        theta = theta_full[n_hist:]

        # Paper Eq. (10)-(11): v_t = Log_{s_{t-1}}(s_t), omega_t = ||v_t||_2 = d_g(s_{t-1}, s_t). 
        # The proxy branch is the ablation-only cosine surrogate 1 - s_{t-1}^T s_t (Appendix C.2).
        if mode == "intrinsic":
            omega_full = torch.zeros(full.shape[0], device=device, dtype=full.dtype)
            if full.shape[0] > 1:
                omega_full[1:] = geodesic_distance(full[:-1], full[1:], eps)
        else:
            omega_full = torch.zeros(full.shape[0], device=device, dtype=full.dtype)
            if full.shape[0] > 1:
                omega_full[1:] = 1.0 - (full[1:] * full[:-1]).sum(dim=-1)

        valid_omega = torch.zeros(full.shape[0], dtype=torch.bool, device=device)
        valid_omega[1:] = True

        alpha_full = torch.zeros_like(omega_full)
        rho_full = torch.zeros_like(omega_full)
        valid_alpha = torch.zeros(full.shape[0], dtype=torch.bool, device=device)
        valid_rho = torch.zeros(full.shape[0], dtype=torch.bool, device=device)

        velocity = None
        transported_velocity = None
        turning_angle = torch.zeros(full.shape[0], device=device, dtype=full.dtype)
        a_raw_full = torch.zeros(full.shape[0], full.shape[1], device=device, dtype=full.dtype)

        if mode == "intrinsic":
            # Paper Eq. (12): a_t = v_t - Gamma^{s_{t-1}}_{s_{t-2}}(v_{t-1}).
            if full.shape[0] > 1:
                velocity_full = log_map(full[:-1], full[1:], eps)  # v_t at index t (t>=1), tangent at full[t-1]
                velocity = torch.zeros(full.shape[0], full.shape[1], device=device, dtype=full.dtype)
                velocity[1:] = velocity_full
            if full.shape[0] > 2:
                transported = parallel_transport(full[:-2], full[1:-1], velocity[1:-1], eps)  # transport v_{t-1} to T_{s_{t-1}}
                a_t = velocity[2:] - transported  # index t (t>=2); this is L_cons's raw a_t (Eq. 21)
                v_t = velocity[2:]
                v_t_norm = v_t.norm(dim=-1, keepdim=True).clamp(min=eps)
                # Paper Eq. (13)-(15): v_hat_t = v_t/||v_t||_2
                v_hat = v_t / v_t_norm
                a_par = (a_t * v_hat).sum(dim=-1, keepdim=True) * v_hat
                a_perp = a_t - a_par
                # Paper Def. 2, Eq. (16): alpha_t = ||a_par_t||_2 (tangential acceleration / speed change).
                alpha_full[2:] = a_par.norm(dim=-1)
                mean_speed = 0.5 * (omega_full[1:-1] + omega_full[2:])
                # Paper Def. 3, Eq. (17): rho_t = ||a_perp_t||_2 / (0.5*(omega_{t-1}+omega_t) + eps)
                rho_raw = a_perp.norm(dim=-1) / (mean_speed + eps)
                low_speed = mean_speed < self.low_speed_threshold
                rho_full[2:] = torch.where(low_speed, torch.zeros_like(rho_raw), rho_raw)
                valid_alpha[2:] = True
                valid_rho[2:] = ~low_speed
                a_raw_full[2:] = a_t
                transported_velocity = torch.zeros_like(velocity)
                transported_velocity[2:] = transported
                turning_angle[2:] = geodesic_distance(
                    transported / transported.norm(dim=-1, keepdim=True).clamp(min=eps),
                    v_hat,
                    eps,
                )
        else:
            if full.shape[0] > 2:
                # Ablation-only proxy (Appendix C.2, Eq. 35):
                # alpha_t ~= |omega_t - omega_{t-1}|.
                alpha_full[2:] = torch.abs(omega_full[2:] - omega_full[1:-1])
                valid_alpha[2:] = True
                chord = full[1:] - full[:-1]  # (N-1, d), chord[t-1] = full[t]-full[t-1]
                chord_prev = chord[:-1]
                chord_curr = chord[1:]
                cn_prev = chord_prev.norm(dim=-1).clamp(min=eps)
                cn_curr = chord_curr.norm(dim=-1).clamp(min=eps)
                cos_turn = (chord_prev * chord_curr).sum(dim=-1) / (cn_prev * cn_curr)
                turn_angle = torch.acos(cos_turn.clamp(-1.0 + eps, 1.0 - eps))
                mean_speed = 0.5 * (omega_full[1:-1] + omega_full[2:])
                rho_raw = turn_angle / (mean_speed + eps)
                low_speed = mean_speed < self.low_speed_threshold
                rho_full[2:] = torch.where(low_speed, torch.zeros_like(rho_raw), rho_raw)
                valid_rho[2:] = ~low_speed
                a_raw_full[2:] = chord_curr - chord_prev
        result = {
            "theta": theta,
            "omega": omega_full[n_hist:],
            "alpha": alpha_full[n_hist:],
            "rho": rho_full[n_hist:],
            "a_raw": a_raw_full[n_hist:],
            "valid_mask": valid_rho[n_hist:],
            "valid_omega": valid_omega[n_hist:],
            "valid_alpha": valid_alpha[n_hist:],
        }
        if velocity is not None:
            result["velocity"] = velocity[n_hist:]
        if transported_velocity is not None:
            result["transported_velocity"] = transported_velocity[n_hist:]
        result["turning_angle"] = turning_angle[n_hist:]
        result["mean_speed"] = 0.5 * (
            torch.cat([omega_full[:1], omega_full[:-1]])[n_hist:] + omega_full[n_hist:]
        )
        return result
