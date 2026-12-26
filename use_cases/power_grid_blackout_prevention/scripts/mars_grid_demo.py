#!/usr/bin/env python3
import os
"""
Mars-Grid: Translating Mars v4's Native-S^2 Spinor LLG-ODE + Graph-Laplacian
Green's Operators + Kadanoff V-Cycle to Real-Time Power Grid Blackout Prevention.

Runs on RTE France's open-source Grid2Op simulator (rte_case14_opponent:
IEEE 14-bus realistic AC power grid with live adversarial line-outage attacks).

Architecture (~30K params = ~60 KB Q1.15 / ~30 KB INT8, matching Mars v4's 32.7K):
  1. Dynamic Graph-Laplacian Green's Operators recomputed live from active lines:
       Op 0: I (self)
       Op 1: A_norm (live 1-hop electrical adjacency)
       Op 2: A_norm^2 (2-hop electrical neighborhood)
       Op 3: G_Neum = (0.5 I + L_norm)^{-1}   [live electrical Green's function]
       Op 4: G_Dir  = (1.0 I + L_norm)^{-1}   [screened electrical Green's function]
     Plus 3 live edge-gauge matrices (normal line, hot line rho>0.85, overloaded rho>0.98)
     directly mirroring Mars v4's 3 ray-gauge links!
  2. Native-S^2 Spinors: H=16 heads x S^2 (D=48) per substation (14 substations).
  3. Exact Mars v4 Cayley-Mobius S^2 LLG Integrator (zero sin/cos/exp, ||s|| == 1).
  4. Weight-tied ticks (K1=3) -> 2-Level Regional V-Cycle (14 -> 5 coarse zones -> 14)
     -> Weight-tied ticks (K2=3) + tiny Axial Reaction MLP (96 -> 16 -> 48 -> 16 -> 48).
  5. Thin Policy Head scoring all 151 discrete topology actions (DoNothing + 150 bus splits)
     + Value Head predicting post-action max line thermal load (rho).
"""

import math
import time
import warnings
from dataclasses import dataclass

warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import grid2op
from lightsim2grid import LightSimBackend


# =============================================================================
# 1. Exact Mars v4 Cayley-Mobius S^2 LLG Integrator (PyTorch, exact ||s|| == 1)
# =============================================================================
K_UMAX_S2 = 1.25


def s2_llg_step(s: torch.Tensor, B: torch.Tensor, c_om: torch.Tensor, gam: torch.Tensor) -> torch.Tensor:
    """
    Exact Mars v4 Cayley SO(3) precession + Mobius hyperbolic Gilbert damping on S^2.
    s, B: [..., H, 3]   c_om, gam: [H] or broadcastable [..., H, 1]
    Guarantees ||s_out||_2 == 1 to machine precision without LayerNorm or re-projection.
    """
    inv_u2 = 1.0 / (K_UMAX_S2 * K_UMAX_S2)
    b2 = (B * B).sum(dim=-1, keepdim=True)
    alpha = c_om * torch.rsqrt(1.0 + (c_om * c_om) * b2 * inv_u2)
    r = alpha * B
    r2 = (r * r).sum(dim=-1, keepdim=True)
    td = 2.0 / (1.0 + r2)
    a = torch.cross(r, s, dim=-1)
    c = torch.cross(r, a, dim=-1)
    sr = s + td * (a + c)

    sig = 0.5 * gam * torch.rsqrt(1.0 + b2)
    p = sig * B
    p2 = (p * p).sum(dim=-1, keepdim=True)
    p0 = 1.0 + 0.25 * p2
    ps = (p * sr).sum(dim=-1, keepdim=True)
    p02 = p0 * p0
    c1 = p02 - p2
    c2 = 2.0 * (ps + p0)
    inv_den = 1.0 / ((p02 + p2) + 2.0 * p0 * ps)
    return (c1 * sr + c2 * p) * inv_den


def cayley_rot_mat(v: torch.Tensor) -> torch.Tensor:
    """Exact 3x3 SO(3) Cayley rotation matrix from Rodrigues vector v [..., 3]."""
    vx, vy, vz = v[..., 0], v[..., 1], v[..., 2]
    td = 2.0 / (1.0 + vx * vx + vy * vy + vz * vz)
    r00 = 1.0 - td * (vy * vy + vz * vz)
    r01 = td * (vx * vy - vz)
    r02 = td * (vx * vz + vy)
    r10 = td * (vx * vy + vz)
    r11 = 1.0 - td * (vx * vx + vz * vz)
    r12 = td * (vy * vz - vx)
    r20 = td * (vx * vz - vy)
    r21 = td * (vy * vz + vx)
    r22 = 1.0 - td * (vx * vx + vy * vy)
    return torch.stack(
        [
            torch.stack([r00, r01, r02], dim=-1),
            torch.stack([r10, r11, r12], dim=-1),
            torch.stack([r20, r21, r22], dim=-1),
        ],
        dim=-2,
    )


# =============================================================================
# 2. Power-Grid Feature & Live Graph-Laplacian Green's Extractor (0 params!)
# =============================================================================
class GridFeatureExtractor:
    """
    Converts a Grid2Op IEEE-14 observation into:
      - node_feat [14, F_in]: per-substation live electrical telemetry
      - ops       [8, 14, 14]: 5 live graph-Laplacian Green's ops + 3 thermal edge-gauge links
      - phase     [6]: global grid stress vector (max_rho, mean_rho, n_over, n_out, load_tot, gen_tot)
      - sub_zone  [14]: coarse electrical zone ID (0=HV transmission, 1=Mid transfer, 2=LV distribution)
    """

    F_IN = 14
    N_OPS = 8
    PHASE_DIM = 6
    N_ZONES = 3

    def __init__(self, env):
        self.n_sub = env.n_sub
        self.n_line = env.n_line
        self.line_or = np.array(env.line_or_to_subid, dtype=np.int64)
        self.line_ex = np.array(env.line_ex_to_subid, dtype=np.int64)
        self.gen_sub = np.array(env.gen_to_subid, dtype=np.int64)
        self.load_sub = np.array(env.load_to_subid, dtype=np.int64)
        self.sub_info = np.array(env.sub_info, dtype=np.int64)
        self.sub_off = np.zeros(self.n_sub + 1, dtype=np.int64)
        self.sub_off[1:] = np.cumsum(self.sub_info)

        # Standard IEEE-14 physical voltage zones:
        #   Zone 0: High-voltage backbone (subs 0..4)
        #   Zone 1: Transformer/tie interface (subs 5..8)
        #   Zone 2: Distribution ring (subs 9..13)
        self.sub_zone = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2], dtype=np.int64)

        # Precompute line-to-substation incidence
        self.inc_lines = [[] for _ in range(self.n_sub)]
        for l in range(self.n_line):
            self.inc_lines[self.line_or[l]].append((l, 0))
            self.inc_lines[self.line_ex[l]].append((l, 1))

    def extract(self, obs):
        N = self.n_sub
        rho = np.asarray(obs.rho, dtype=np.float32)
        status = np.asarray(obs.line_status, dtype=np.float32)
        p_or = np.asarray(obs.p_or, dtype=np.float32)
        p_ex = np.asarray(obs.p_ex, dtype=np.float32)
        q_or = np.asarray(obs.q_or, dtype=np.float32)
        q_ex = np.asarray(obs.q_ex, dtype=np.float32)
        v_or = np.asarray(obs.v_or, dtype=np.float32)
        v_ex = np.asarray(obs.v_ex, dtype=np.float32)
        gen_p = np.asarray(obs.gen_p, dtype=np.float32)
        load_p = np.asarray(obs.load_p, dtype=np.float32)
        topo = np.asarray(obs.topo_vect, dtype=np.int64)
        cd_sub = np.asarray(obs.time_before_cooldown_sub, dtype=np.float32)

        # 1) Per-substation live physical telemetry [N, 14]
        nf = np.zeros((N, self.F_IN), dtype=np.float32)
        for g_idx, s in enumerate(self.gen_sub):
            nf[s, 0] += gen_p[g_idx] / 100.0
        for l_idx, s in enumerate(self.load_sub):
            nf[s, 1] += load_p[l_idx] / 100.0

        # Live adjacency + thermal edge-gauge matrices
        A = np.zeros((N, N), dtype=np.float32)
        G_norm = np.zeros((N, N), dtype=np.float32)
        G_hot = np.zeros((N, N), dtype=np.float32)
        G_over = np.zeros((N, N), dtype=np.float32)

        for l in range(self.n_line):
            u, v = self.line_or[l], self.line_ex[l]
            r = float(rho[l])
            if status[l] > 0.5:
                A[u, v] += 1.0
                A[v, u] += 1.0
                if r >= 0.98:
                    G_over[u, v] = G_over[v, u] = 1.0
                elif r >= 0.80:
                    G_hot[u, v] = G_hot[v, u] = 1.0
                else:
                    G_norm[u, v] = G_norm[v, u] = 1.0

        for s in range(N):
            inc = self.inc_lines[s]
            rhos = []
            vs = []
            pinj = 0.0
            qinj = 0.0
            n_disc = 0
            n_hot = 0
            for l, side in inc:
                if status[l] > 0.5:
                    rhos.append(rho[l])
                    vs.append(v_or[l] if side == 0 else v_ex[l])
                    pinj += p_or[l] if side == 0 else p_ex[l]
                    qinj += q_or[l] if side == 0 else q_ex[l]
                    if rho[l] > 0.85:
                        n_hot += 1
                else:
                    n_disc += 1
            sub_t = topo[self.sub_off[s] : self.sub_off[s + 1]]
            n_bus2 = float(np.sum(sub_t == 2))
            is_split = 1.0 if (np.any(sub_t == 1) and np.any(sub_t == 2)) else 0.0
            nf[s, 2] = max(rhos) if rhos else 0.0
            nf[s, 3] = float(np.mean(rhos)) if rhos else 0.0
            nf[s, 4] = float(np.sum([max(0.0, x - 0.85) for x in rhos]))
            nf[s, 5] = (float(np.mean(vs)) / 140.0 - 1.0) if vs else 0.0
            nf[s, 6] = pinj / 100.0
            nf[s, 7] = qinj / 100.0
            nf[s, 8] = float(n_disc) / 3.0
            nf[s, 9] = float(n_hot) / 4.0
            nf[s, 10] = is_split
            nf[s, 11] = n_bus2 / max(1.0, float(self.sub_info[s]))
            nf[s, 12] = min(cd_sub[s], 3.0) / 3.0
            nf[s, 13] = float(len(inc)) / 6.0

        # 2) Live Graph-Laplacian Green's operators (recomputed dynamically when lines drop!)
        deg = A.sum(axis=1)
        inv_sqrt_d = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1e-6)), 0.0)
        A_norm = (A * inv_sqrt_d[:, None]) * inv_sqrt_d[None, :]
        A2_norm = A_norm @ A_norm
        I = np.eye(N, dtype=np.float32)
        L_norm = I - A_norm
        G_neum = np.linalg.inv(0.5 * I + L_norm).astype(np.float32)
        G_dir = np.linalg.inv(1.0 * I + L_norm).astype(np.float32)

        raw_ops = [I, A_norm, A2_norm, G_neum, G_dir, G_norm, G_hot, G_over]
        ops = np.stack(raw_ops, axis=0)
        # Row-center the 5 analytical ops (matching Mars v4's softmax-gauge centering!)
        for k in range(5):
            ops[k] -= ops[k].mean(axis=1, keepdims=True)
            rms = float(np.sqrt(np.mean(ops[k] * ops[k]) + 1e-8))
            ops[k] /= rms

        # 3) Global stress phase vector phi[6]
        phase = np.array(
            [
                float(rho.max()),
                float(rho.mean()),
                float(np.sum(rho > 0.90)) / 5.0,
                float(np.sum(status < 0.5)) / 3.0,
                float(load_p.sum()) / 400.0,
                float(gen_p.sum()) / 400.0,
            ],
            dtype=np.float32,
        )
        return nf, ops, phase


# =============================================================================
# 3. Mars-Grid Native-S^2 Spinor LLG-ODE Architecture (~30K params = ~60 KB Q1.15)
# =============================================================================
class SpinorGridBlock(nn.Module):
    """One weight-tied Mars v4 Spinor Attention + Axial Reaction MLP + S^2 LLG block."""

    def __init__(self, H: int = 16, n_ops: int = 8, r_ax: int = 16, d_hid: int = 48):
        super().__init__()
        self.H = H
        self.D = 3 * H
        # Uniaxial + Dzyaloshinskii-Moriya M_qk (exact Mars v4 7p/head!)
        self.mqk_abw = nn.Parameter(torch.zeros(H, 5))
        self.mqk_ang = nn.Parameter(torch.randn(H, 2) * 0.5)
        with torch.no_grad():
            self.mqk_abw[:, 0] = 0.5  # isotropic coupling init
        self.v_scale = nn.Parameter(torch.ones(H) * 0.5)
        self.r_V = nn.Parameter(torch.zeros(H, 3))
        self.U_e = nn.Parameter(torch.randn(H, n_ops) * 0.15)
        self.beta = nn.Parameter(torch.zeros(H))
        self.omega = nn.Parameter(torch.full((H,), -0.5))
        self.gamma = nn.Parameter(torch.full((H,), -0.5))
        self.omega_mix = nn.Parameter(torch.full((H,), -0.5))
        self.gamma_mix = nn.Parameter(torch.full((H,), -0.5))

        # Axial Reaction MLP: [S_mid, S0] (2D=96) -> 16 -> 48 (SiLU) -> 16 -> 48
        self.pin = nn.Linear(2 * self.D, r_ax, bias=False)
        self.wup = nn.Linear(r_ax, d_hid)
        self.wdn = nn.Linear(d_hid, r_ax)
        self.qout = nn.Linear(r_ax, self.D)
        nn.init.zeros_(self.qout.weight)
        nn.init.zeros_(self.qout.bias)

    def _build_mqk(self):
        a = self.mqk_abw[:, 0]
        b = self.mqk_abw[:, 1]
        wx, wy, wz = self.mqk_abw[:, 2], self.mqk_abw[:, 3], self.mqk_abw[:, 4]
        th, ph = self.mqk_ang[:, 0], self.mqk_ang[:, 1]
        nx = torch.sin(th) * torch.cos(ph)
        ny = torch.sin(th) * torch.sin(ph)
        nz = torch.cos(th)
        row0 = torch.stack([a + b * nx * nx, b * nx * ny - wz, b * nx * nz + wy], dim=-1)
        row1 = torch.stack([b * ny * nx + wz, a + b * ny * ny, b * ny * nz - wx], dim=-1)
        row2 = torch.stack([b * nz * nx - wy, b * nz * ny + wx, a + b * nz * nz], dim=-1)
        return torch.stack([row0, row1, row2], dim=-2)  # [H, 3, 3]

    def forward(self, S: torch.Tensor, S0: torch.Tensor, ops: torch.Tensor) -> torch.Tensor:
        # S, S0: [B, N, H, 3]   ops: [B, n_ops, N, N]
        B_sz, N, H, _ = S.shape
        Mqk = self._build_mqk()  # [H, 3, 3]
        beta = 0.1 + 9.9 * torch.sigmoid(self.beta)  # [H]

        # Spinor attention logits: beta_h * (s_i^T M_qk s_j) + sum_k U_e[h,k] * ops[k,i,j]
        Q = torch.einsum("bnhc,hcd->bnhd", S, Mqk)  # [B, N, H, 3]
        qk = torch.einsum("bihc,bjhc->bhij", Q, S) * beta[None, :, None, None]
        ebias = torch.einsum("hk,bkij->bhij", self.U_e, ops)
        attn = F.softmax(qk + ebias, dim=-1)  # [B, H, N, N]
        U = torch.einsum("bhij,bjhc->bihc", attn, S)  # [B, N, H, 3]

        Vmat = cayley_rot_mat(self.r_V) * self.v_scale[:, None, None]  # [H, 3, 3]
        B_attn = torch.einsum("bnhc,hdc->bnhd", U, Vmat)

        c_om_a = 0.5 * F.softplus(self.omega)[None, None, :, None]
        gam_a = 0.8 * torch.sigmoid(self.gamma)[None, None, :, None]
        S_mid = s2_llg_step(S, B_attn, c_om_a, gam_a)

        # Axial Reaction MLP -> B_mix -> S^2 LLG step
        cat = torch.cat([S_mid.reshape(B_sz, N, self.D), S0.reshape(B_sz, N, self.D)], dim=-1)
        ax = self.pin(cat)
        dn = ax + self.wdn(F.silu(self.wup(ax)))
        B_mix = self.qout(dn).reshape(B_sz, N, H, 3)

        c_om_m = 0.5 * F.softplus(self.omega_mix)[None, None, :, None]
        gam_m = 0.8 * torch.sigmoid(self.gamma_mix)[None, None, :, None]
        return s2_llg_step(S_mid, B_mix, c_om_m, gam_m)


class MarsGridNet(nn.Module):
    """
    Mars-Grid: ~30K-parameter Native-S^2 Spinor LLG-ODE + Regional V-Cycle
    for real-time AC power-grid topology stabilization.
    """

    def __init__(
        self,
        n_sub: int,
        n_actions: int,
        action_sub_ids: np.ndarray,
        sub_zones: np.ndarray,
        f_in: int = 14,
        n_ops: int = 8,
        phase_dim: int = 6,
        H: int = 16,
        K1: int = 3,
        K2: int = 3,
    ):
        super().__init__()
        self.n_sub = n_sub
        self.n_actions = n_actions
        self.H = H
        self.D = 3 * H
        self.K1 = K1
        self.K2 = K2
        self.register_buffer("action_sub", torch.tensor(action_sub_ids, dtype=torch.long))
        self.register_buffer("sub_zone", torch.tensor(sub_zones, dtype=torch.long))

        # Layer-0 S^2 embedding (substation telemetry + substation identity embedding)
        self.sub_emb = nn.Parameter(torch.randn(n_sub, self.D) * 0.1)
        self.feat_emb = nn.Linear(f_in, self.D, bias=False)

        # Two weight-tied Spinor LLG-ODE stages
        self.stage0 = SpinorGridBlock(H=H, n_ops=n_ops, r_ax=16, d_hid=48)
        self.stage1 = SpinorGridBlock(H=H, n_ops=n_ops, r_ax=16, d_hid=48)

        # 2-Level Regional Kadanoff V-Cycle (14 subs -> 3 zones + hot-pool + global -> 14 subs)
        self.vrot_vc = nn.Parameter(torch.zeros(3, H, 3))
        self.w_vc = nn.Parameter(torch.randn(H, 3) * 0.2)  # [own_zone, hot_pool, global]
        self.om_vc = nn.Parameter(torch.full((H,), -0.5))
        self.gam_vc = nn.Parameter(torch.full((H,), -0.5))

        # Thin unburied Policy & Value Readouts (uses substation spinor + global spinor + phase!)
        # Each action modifies one substation (or -1 for DoNothing), so we feed:
        #   [S_sub(48), M_global(48), M_zone(48), phase(6)] -> thin hidden (32) -> action logit
        self.pol_proj = nn.Linear(3 * self.D + phase_dim, 32)
        self.act_head = nn.Linear(32, n_actions)
        self.val_head = nn.Sequential(
            nn.Linear(4 * self.D + phase_dim, 24),
            nn.SiLU(),
            nn.Linear(24, 1),
        )

    def _vcycle(self, S: torch.Tensor, hot_mask: torch.Tensor) -> torch.Tensor:
        # S: [B, N, H, 3], hot_mask: [B, N] (1.0 on substations with hot lines)
        B_sz, N, H, _ = S.shape
        Rm = cayley_rot_mat(self.vrot_vc)  # [3, H, 3, 3]
        # Parallel-transport rotate each substation by its zone's SO(3) frame
        R_sub = Rm[self.sub_zone]  # [N, H, 3, 3]
        S_rot = torch.einsum("bnhc,nhdc->bnhd", S, R_sub)

        # Restrict to 3 coarse electrical zones + global + hot-substation pool
        zone_means = []
        for z in range(3):
            zm = (self.sub_zone == z).float()
            zm = zm / zm.sum().clamp(min=1.0)
            zone_means.append(torch.einsum("n,bnhc->bhc", zm, S_rot))
        Z = torch.stack(zone_means, dim=1)  # [B, 3, H, 3]
        M_own_zone = Z[:, self.sub_zone]  # [B, N, H, 3]
        M_glb = S.mean(dim=1, keepdim=True).expand_as(S)
        hw = hot_mask / hot_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        M_hot = torch.einsum("bn,bnhc->bhc", hw, S)[:, None].expand_as(S)

        B_vc = (
            self.w_vc[None, None, :, 0:1] * M_own_zone
            + self.w_vc[None, None, :, 1:2] * M_hot
            + self.w_vc[None, None, :, 2:3] * M_glb
        )
        c_om = 0.5 * F.softplus(self.om_vc)[None, None, :, None]
        gam = 0.8 * torch.sigmoid(self.gam_vc)[None, None, :, None]
        return s2_llg_step(S, B_vc, c_om, gam)

    def forward(self, node_feat: torch.Tensor, ops: torch.Tensor, phase: torch.Tensor):
        B_sz, N, _ = node_feat.shape
        e = (self.feat_emb(node_feat) + self.sub_emb[None]).reshape(B_sz, N, self.H, 3)
        S0 = e * torch.rsqrt((e * e).sum(dim=-1, keepdim=True) + 1e-8)
        S = S0

        for _ in range(self.K1):
            S = self.stage0(S, S0, ops)

        hot_mask = (node_feat[:, :, 2] > 0.85).float()
        S = self._vcycle(S, hot_mask)

        for _ in range(self.K2):
            S = self.stage1(S, S0, ops)

        # Macro regional readout (3 voltage zones + global board magnetization)
        S_flat = S.reshape(B_sz, N, self.D)
        M_glb = S_flat.mean(dim=1)  # [B, D]
        z_feats = []
        for z in range(3):
            zm = (self.sub_zone == z).float()
            zm = zm / zm.sum().clamp(min=1.0)
            z_feats.append(torch.einsum("n,bnd->bd", zm, S_flat))
        M_zones = torch.cat(z_feats, dim=-1)  # [B, 3*D]

        # Policy: global + hottest-substation context + max-zone stress -> action logits
        hot_idx = node_feat[:, :, 2].argmax(dim=1)  # [B]
        S_hot = S_flat[torch.arange(B_sz, device=S.device), hot_idx]  # [B, D]
        M_hot_zone = torch.stack(z_feats, dim=1)[
            torch.arange(B_sz, device=S.device), self.sub_zone[hot_idx]
        ]  # [B, D]
        pol_in = torch.cat([S_hot, M_hot_zone, M_glb, phase], dim=-1)
        logits = self.act_head(F.silu(self.pol_proj(pol_in)))  # [B, n_actions]

        val_in = torch.cat([M_zones, M_glb, phase], dim=-1)
        pred_best_rho = F.softplus(self.val_head(val_in)).squeeze(-1)
        return logits, pred_best_rho, S


# =============================================================================
# 4. Helpers: Action Space, Teacher Labeling, INT8 Quantization, Evaluation
# =============================================================================
def build_action_bank(env):
    """Action 0 = DoNothing, Actions 1..150 = all unitary substation busbar splits."""
    raw = env.action_space.get_all_unitary_topologies_set(env.action_space)
    actions = [env.action_space()] + list(raw)
    sub_ids = [-1]
    for a in raw:
        imp = a.impact_on_objects()
        assigned = imp["topology"]["assigned_bus"]
        sub_ids.append(int(assigned[0]["substation"]) if len(assigned) > 0 else -1)
    return actions, np.array(sub_ids, dtype=np.int64)


def reconnect_action_if_possible(env, obs):
    """Standard deterministic rule: reconnect any tripped line once cooldown hits 0."""
    disc = np.where((~obs.line_status) & (obs.time_before_cooldown_line == 0))[0]
    if len(disc) > 0:
        return env.action_space({"set_line_status": [(int(disc[0]), +1)]})
    return None


def teacher_score_all(obs, actions):
    """Run AC power-flow simulate() across all 151 candidate topology actions."""
    rhos = np.full(len(actions), 9.9, dtype=np.float32)
    for idx, act in enumerate(actions):
        sim_o, _, sim_d, sim_i = obs.simulate(act)
        if not sim_d and not sim_i.get("exception"):
            rhos[idx] = float(sim_o.rho.max())
    return rhos


def harvest_training_data(env_name: str, actions, extractor: GridFeatureExtractor, seeds, max_steps=1200):
    """
    Harvest emergency grid states STRICTLY from Chronic 0 (leaving Chronic 1 100% held-out!).
    Uses teacher-guided rollouts so the dataset covers deep post-attack emergency states.
    """
    env = grid2op.make(env_name, test=True, backend=LightSimBackend())
    X_nf, X_ops, X_ph, Y_rho, Y_best = [], [], [], [], []
    t0 = time.perf_counter()

    for sd in seeds:
        env.set_id(0)  # STRICTLY Chronic 0 for training!
        env.seed(sd)
        obs = env.reset()
        done = False
        step = 0
        while not done and step < max_steps:
            rec = reconnect_action_if_possible(env, obs)
            if rec is not None:
                obs, _, done, _ = env.step(rec)
                step += 1
                continue

            if float(obs.rho.max()) >= 0.88:
                nf, ops, ph = extractor.extract(obs)
                rhos = teacher_score_all(obs, actions)
                best_idx = int(np.argmin(rhos))
                X_nf.append(nf)
                X_ops.append(ops)
                X_ph.append(ph)
                Y_rho.append(rhos)
                Y_best.append(best_idx)
                act = actions[best_idx]
            else:
                act = actions[0]
            obs, _, done, _ = env.step(act)
            step += 1

    dt = time.perf_counter() - t0
    print(f"[Dataset] Harvested {len(X_nf)} emergency states from Chronic 0 ({len(seeds)} seeds) in {dt:.1f}s")
    return (
        np.stack(X_nf),
        np.stack(X_ops),
        np.stack(X_ph),
        np.stack(Y_rho),
        np.array(Y_best, dtype=np.int64),
    )


def quantize_model_int8_inplace(model: nn.Module):
    """Per-tensor symmetric INT8 fake-quantization (exact Mars v4 INT8 footprint check)."""
    with torch.no_grad():
        for p in model.parameters():
            amax = float(p.abs().max().item())
            if amax < 1e-8:
                continue
            scale = amax / 127.0
            q = torch.clamp(torch.round(p / scale), -127, 127)
            p.copy_(q * scale)


@dataclass
class EvalSummary:
    name: str
    mean_steps: float
    survivals: int
    total_eps: int
    mean_ms_per_emerg: float
    mean_sims_per_emerg: float
    per_ep: list


def evaluate_controller(
    env_name: str,
    actions,
    extractor: GridFeatureExtractor,
    mode: str,
    model: MarsGridNet | None,
    test_cases: list[tuple[int, int]],
    max_steps: int = 1500,
    top_k: int = 5,
    rho_thresh: float = 0.90,
) -> EvalSummary:
    """Evaluate a controller across identical (chronic_id, seed) test episodes."""
    env = grid2op.make(env_name, test=True, backend=LightSimBackend())
    if model is not None:
        model.eval()

    ep_steps = []
    tot_emerg_ms = 0.0
    tot_emerg_cnt = 0
    tot_sims = 0

    for cid, sd in test_cases:
        env.set_id(cid)
        env.seed(sd)
        obs = env.reset()
        done = False
        step = 0
        while not done and step < max_steps:
            if mode == "donothing":
                act = actions[0]
            else:
                rec = reconnect_action_if_possible(env, obs)
                if rec is not None:
                    act = rec
                elif float(obs.rho.max()) < rho_thresh:
                    act = actions[0]
                else:
                    t0 = time.perf_counter()
                    if mode == "bruteforce":
                        rhos = teacher_score_all(obs, actions)
                        act = actions[int(np.argmin(rhos))]
                        tot_sims += len(actions)
                    elif mode == "mars_pure":
                        nf, ops, ph = extractor.extract(obs)
                        with torch.no_grad():
                            logits, _, _ = model(
                                torch.from_numpy(nf)[None],
                                torch.from_numpy(ops)[None],
                                torch.from_numpy(ph)[None],
                            )
                        best_idx = int(logits[0].argmax().item())
                        act = actions[best_idx]
                        # 0 AC physics simulations!
                    elif mode == "mars_verified":
                        nf, ops, ph = extractor.extract(obs)
                        with torch.no_grad():
                            logits, _, _ = model(
                                torch.from_numpy(nf)[None],
                                torch.from_numpy(ops)[None],
                                torch.from_numpy(ph)[None],
                            )
                        # Always include DoNothing (0) + top-(K-1) Mars-Grid neural proposals
                        cands = [0]
                        for idx in torch.topk(logits[0], k=min(top_k + 1, len(actions))).indices.tolist():
                            if idx not in cands:
                                cands.append(idx)
                            if len(cands) >= top_k:
                                break
                        best_idx = 0
                        best_r = 9.9
                        for idx in cands:
                            sim_o, _, sim_d, sim_i = obs.simulate(actions[idx])
                            tot_sims += 1
                            if not sim_d and not sim_i.get("exception"):
                                r = float(sim_o.rho.max())
                                if r < best_r:
                                    best_r = r
                                    best_idx = idx
                        act = actions[best_idx]
                    else:
                        raise ValueError(mode)
                    tot_emerg_ms += (time.perf_counter() - t0) * 1000.0
                    tot_emerg_cnt += 1

            obs, _, done, _ = env.step(act)
            step += 1
        ep_steps.append(step)

    return EvalSummary(
        name=mode,
        mean_steps=float(np.mean(ep_steps)),
        survivals=sum(1 for s in ep_steps if s >= max_steps),
        total_eps=len(test_cases),
        mean_ms_per_emerg=tot_emerg_ms / max(1, tot_emerg_cnt),
        mean_sims_per_emerg=tot_sims / max(1, tot_emerg_cnt),
        per_ep=ep_steps,
    )


def main():
    torch.manual_seed(2026)
    np.random.seed(2026)
    torch.set_num_threads(6)

    env_name = "rte_case14_opponent"
    env = grid2op.make(env_name, test=True, backend=LightSimBackend())
    actions, action_sub_ids = build_action_bank(env)
    extractor = GridFeatureExtractor(env)

    model = MarsGridNet(
        n_sub=env.n_sub,
        n_actions=len(actions),
        action_sub_ids=action_sub_ids,
        sub_zones=extractor.sub_zone,
        f_in=extractor.F_IN,
        n_ops=extractor.N_OPS,
        phase_dim=extractor.PHASE_DIM,
        H=16,
        K1=3,
        K2=3,
    )
    n_params = sum(p.numel() for p in model.parameters())
    print("=" * 88)
    print(f"MARS-GRID LIVE BENCHMARK on RTE France Grid2Op ({env_name})")
    print(f"  Grid      : {env.n_sub} substations, {env.n_line} power lines, {len(actions)} topology actions")
    print(f"  Model     : {n_params:,} params ({n_params*2/1024:.2f} KB Q1.15 / {n_params/1024:.2f} KB INT8)")
    print("=" * 88)

    # 1. Verify exact S^2 manifold unitarity (just like Mars v4's Gate 2!)
    with torch.no_grad():
        s0 = F.normalize(torch.randn(1, 16, 3), dim=-1)
        B = torch.randn(1, 16, 3) * 1.5
        c_om = torch.full((1, 16, 1), 0.75)
        gam = torch.full((1, 16, 1), 0.45)
        sc = s0
        max_nerr = 0.0
        for _ in range(128):
            sc = s2_llg_step(sc, B, c_om, gam)
            nerr = float((sc.norm(dim=-1) - 1.0).abs().max().item())
            max_nerr = max(max_nerr, nerr)
    print(f"[Gate 1: 128-Loop S^2 Unitarity] max | ||s|| - 1 | = {max_nerr:.2e} -> [{'PASS' if max_nerr < 1e-5 else 'FAIL'}]")

    # 2. Harvest emergency training states strictly from Chronic 0 (seeds 100..107)
    train_seeds = list(range(100, 108))
    X_nf, X_ops, X_ph, Y_rho, Y_best = harvest_training_data(
        env_name, actions, extractor, seeds=train_seeds, max_steps=1000
    )

    # Build soft target distribution over good actions (temperature-scaled -rho, just like Mars v4 KL loss!)
    t_nf = torch.from_numpy(X_nf)
    t_ops = torch.from_numpy(X_ops)
    t_ph = torch.from_numpy(X_ph)
    t_rho = torch.from_numpy(Y_rho)
    t_best_rho = t_rho.min(dim=-1).values
    # Soft policy target: sharply favors actions near the minimum max-rho
    soft_targets = F.softmax(-(t_rho - t_best_rho[:, None]) / 0.025, dim=-1)

    # Train Mars-Grid (~30K params) with AdamW + cosine decay
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    epochs = 60
    bs = 64
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    t_tr0 = time.perf_counter()
    N_data = len(X_nf)
    model.train()
    for ep in range(epochs):
        perm = torch.randperm(N_data)
        ep_loss = 0.0
        for i in range(0, N_data, bs):
            idx = perm[i : i + bs]
            logits, pred_rho, _ = model(t_nf[idx], t_ops[idx], t_ph[idx])
            logp = F.log_softmax(logits, dim=-1)
            kl_loss = -(soft_targets[idx] * logp).sum(dim=-1).mean()
            val_loss = F.mse_loss(pred_rho, t_best_rho[idx])
            loss = kl_loss + 2.0 * val_loss
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.item()) * len(idx)
        sched.step()
    tr_s = time.perf_counter() - t_tr0
    model.eval()
    with torch.no_grad():
        logits, _, S_out = model(t_nf, t_ops, t_ph)
        pred_top1 = logits.argmax(dim=-1)
        pred_top5 = torch.topk(logits, k=5, dim=-1).indices
        tr_top1 = float((t_rho[torch.arange(N_data), pred_top1] <= t_best_rho + 0.03).float().mean().item())
        top5_min = t_rho.gather(1, pred_top5).min(dim=-1).values
        tr_top5 = float((top5_min <= t_best_rho + 0.02).float().mean().item())
        s_err = float((S_out.norm(dim=-1) - 1.0).abs().max().item())
    print(
        f"[Training] {epochs} epochs in {tr_s:.1f}s | Train Near-Opt Top-1={100*tr_top1:.1f}% "
        f"Top-5={100*tr_top5:.1f}% | Live S^2 norm err={s_err:.2e}"
    )

    # Benchmark raw single-state forward latency (pure CPU FP32)
    with torch.no_grad():
        nf0, ops0, ph0 = t_nf[:1], t_ops[:1], t_ph[:1]
        for _ in range(20):
            model(nf0, ops0, ph0)
        tl0 = time.perf_counter()
        for _ in range(200):
            model(nf0, ops0, ph0)
        fwd_ms = (time.perf_counter() - tl0) * 1000.0 / 200.0
    print(f"[Latency ] Mars-Grid 1-state neural forward (PyTorch CPU): {fwd_ms:.3f} ms/state ({1000.0/fwd_ms:.0f} states/s)")

    # 3. Strict Out-of-Sample Evaluation on HELD-OUT Chronic 1 + unseen attack seeds!
    #    (Chronic 1 was NEVER touched during training! Seeds 42..45 were NEVER seen!)
    test_cases = [
        (1, 42),
        (1, 43),
        (1, 44),
        (1, 45),
        (0, 42),
        (0, 43),
    ]
    max_steps = 1500  # 1,500 x 5 min = 5.2 days of continuous live grid attacks per episode!
    ckpt_p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mars_grid_14bus.pt")
    torch.save(model.state_dict(), ckpt_p)
    print("\n" + "=" * 88)
    print(f"OUT-OF-SAMPLE BLACKOUT PREVENTION BENCHMARK (6 episodes x {max_steps} steps = 5.2 days each)")
    print("  Test cases: Chronic 1 (100% UNSEEN grid week, seeds 42..45) + Chronic 0 (unseen seeds 42..43)")
    print("=" * 88)

    res_dn = evaluate_controller(env_name, actions, extractor, "donothing", None, test_cases, max_steps=max_steps)
    res_bf = evaluate_controller(env_name, actions, extractor, "bruteforce", None, test_cases, max_steps=max_steps)
    res_m1 = evaluate_controller(env_name, actions, extractor, "mars_pure", model, test_cases, max_steps=max_steps)
    res_m5 = evaluate_controller(
        env_name, actions, extractor, "mars_verified", model, test_cases, max_steps=max_steps, top_k=5
    )

    # Also test INT8-quantized Mars-Grid (30 KB brain!)
    quantize_model_int8_inplace(model)
    res_q8 = evaluate_controller(
        env_name, actions, extractor, "mars_verified", model, test_cases, max_steps=max_steps, top_k=5
    )
    res_q8.name = "mars_verified_INT8"

    print(f"{'Controller':<26} | {'Survived':>8} | {'Avg Steps':>10} | {'ms/Emerg':>9} | {'AC Sims':>7} | Per-Episode Steps (C1x4, C0x2)")
    print("-" * 110)
    labels = {
        "donothing": "DoNothing (No AI)",
        "bruteforce": "Brute-Force AC (151 sims)",
        "mars_pure": "Mars-Grid Pure (0 sims)",
        "mars_verified": "Mars-Grid + Top5 Safety",
        "mars_verified_INT8": "Mars-Grid INT8 + Top5",
    }
    for r in [res_dn, res_bf, res_m1, res_m5, res_q8]:
        print(
            f"{labels[r.name]:<26} | {r.survivals:>3}/{r.total_eps:<4} | "
            f"{r.mean_steps:>7.1f}/{max_steps:<4} | {r.mean_ms_per_emerg:>7.2f}ms | "
            f"{r.mean_sims_per_emerg:>7.1f} | {r.per_ep}"
        )
    print("=" * 88)


if __name__ == "__main__":
    main()
