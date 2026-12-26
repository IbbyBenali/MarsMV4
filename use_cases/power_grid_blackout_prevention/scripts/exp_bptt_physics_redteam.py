#!/usr/bin/env python3
"""
Final Suite #1 + #4a:
  1. End-to-End Differentiable Physics Training (BPTT directly through 2nd-order RK4 Swing ODE — NO Weak Teacher!)
     Tests whether 4.6 KB Mars-Swing trained directly on physics (3 seeds) beats:
       - Classical Riccati LQR on 14-bus Std-Inertia & Low-Inertia 80% Renewables (Ideal & Sparse/25ms)
       - 118-bus Classical Local Droop (60.0%) ZERO-SHOT without ever seeing 118 buses!
  2. Red-Team Blind Spot B (Lying / Cyber-Spoofed Wire-Status Sensors):
     Corrupts 20% of live line-status reports (false outages + missed breaks) fed into Green's operator!
  3. Red-Team Blind Spot C (3rd-Order Coupled Voltage Collapse V_i(t) + Reactive Power Q_i):
     Adds real dynamic bus voltage sag (collapse blackout if V_i < 0.70 pu, cf. 1989 Quebec & 2003 US)
     comparing Mars-Swing-VQ (~5 KB) vs Std-GNN-VQ vs Classical AVR+Droop!
"""

import os
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from exp_close_gap3_swing import (
    D_DAMP,
    EDGES_14,
    M_INERTIA,
    N_BUS,
    P_BASE,
    U_MAX,
    MarsSwingNet,
    build_B_and_ops,
    make_nf_batch,
    quant_clone,
)
from exp_close_w1_w3a_swing import HV_CORRIDOR_EDGES, SPARSE_MASK, StdGnnSwingNet
from exp_lqr_low_inertia import eval_regime, solve_swing_lqr
from exp_scale_118bus_transfer import eval_generic_grid, load_real_grid_topology, make_test_scenarios
from mars_grid_demo import SpinorGridBlock


def torch_rk4_step(th, om, B_t, P_t, u, M_t, D_t, dt=0.01):
    def rhs(t_, w_):
        diff = t_.unsqueeze(2) - t_.unsqueeze(1)
        pe = (B_t * torch.sin(diff)).sum(dim=2)
        return w_, (P_t - pe - D_t * w_ + u) / M_t

    k1t, k1w = rhs(th, om)
    k2t, k2w = rhs(th + 0.5 * dt * k1t, om + 0.5 * dt * k1w)
    k3t, k3w = rhs(th + 0.5 * dt * k2t, om + 0.5 * dt * k2w)
    k4t, k4w = rhs(th + dt * k3t, om + dt * k3w)
    return th + (dt / 6.0) * (k1t + 2 * k2t + 2 * k3t + k4t), om + (dt / 6.0) * (k1w + 2 * k2w + 2 * k3w + k4w)


def train_bptt_physics(model, seed, steps_train=260, batch_size=32, horizon=40):
    """
    End-to-End Differentiable Physics Training (NO weak heuristic teacher!):
    Directly backpropagates through 40 RK4 steps (0.40 s) of nonlinear swing physics across
    randomized N-1/N-2/N-3 faults, voltage sag, and BOTH standard & low-inertia renewable regimes!
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 7000)
    held_lines = {0, 1, 3, 17}
    train_lines = [i for i in range(len(EDGES_14)) if i not in held_lines]
    edge_u = torch.tensor([e[0] for e in EDGES_14], dtype=torch.long)
    edge_v = torch.tensor([e[1] for e in EDGES_14], dtype=torch.long)

    opt = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps_train, eta_min=2e-4)
    model.train()

    # Pre-cache 200 diverse training topologies (strictly excluding held_lines 0,1,3,17!)
    topo_pool = []
    for _ in range(200):
        alive = np.ones(len(EDGES_14), dtype=bool)
        k_cut = int(rng.integers(1, 3))
        alive[rng.choice(train_lines, size=k_cut, replace=False)] = False
        B, ops, dg, dc = build_B_and_ops(alive)
        sag = float(rng.uniform(0.78, 1.0))
        topo_pool.append((B * sag, ops, dg, dc, alive))

    for it in range(steps_train):
        picks = rng.integers(0, len(topo_pool), size=batch_size)
        B_b = torch.tensor(np.stack([topo_pool[p][0] for p in picks]), dtype=torch.float32)
        ops_b = torch.tensor(np.stack([topo_pool[p][1] for p in picks]), dtype=torch.float32)
        dg_b = torch.tensor(np.stack([topo_pool[p][2] for p in picks]), dtype=torch.float32)
        dc_b = torch.tensor(np.stack([topo_pool[p][3] for p in picks]), dtype=torch.float32)
        al_b = torch.tensor(np.stack([topo_pool[p][4] for p in picks]), dtype=torch.float32)

        # Mix standard inertia & low-inertia renewables + diverse fault kicks
        m_scale = rng.uniform(0.28, 1.05, size=(batch_size, 1))
        M_t = torch.tensor(M_INERTIA[None, :] * m_scale, dtype=torch.float32)
        D_t = torch.tensor(D_DAMP[None, :] * np.where(m_scale < 0.5, 0.70, 1.0), dtype=torch.float32)
        P_np = P_BASE[None, :] * rng.uniform(0.85, 1.32, size=(batch_size, N_BUS))
        P_np -= P_np.mean(axis=1, keepdims=True)
        P_t = torch.tensor(P_np, dtype=torch.float32)

        th = torch.tensor(rng.normal(0, 0.35, size=(batch_size, N_BUS)), dtype=torch.float32)
        om = torch.tensor(rng.normal(0, 1.05, size=(batch_size, N_BUS)), dtype=torch.float32)

        loss = 0.0
        for s in range(horizon):
            th_r = th - th.mean(dim=1, keepdim=True)
            nf = torch.stack([
                torch.sin(th_r), torch.cos(th_r), torch.clamp(om, -5.0, 5.0),
                P_t / 3.0, dg_b, dc_b
            ], dim=-1)
            u = model(nf, ops_b)
            th, om = torch_rk4_step(th, om, B_b, P_t, u, M_t, D_t, dt=0.01)
            # Physics-native survival loss: penalize corridor angle separation (NOT global mean!), omega, and soft barrier near 1.3 rad!
            ang_edge = (th[:, edge_u] - th[:, edge_v]) * al_b
            barrier = F.relu(ang_edge.abs() - 0.95).pow(2).mean()
            loss = loss + 3.0 * (ang_edge.pow(2).mean()) + 1.8 * (om.pow(2).mean()) + 25.0 * barrier + 0.02 * (u.pow(2).mean())

        loss = loss / horizon
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
        opt.step()
        sched.step()
    model.eval()
    return model


# =============================================================================
# Red-Team Blind Spot C: 3rd-Order Coupled Voltage Collapse V_i(t) + Reactive Q
# =============================================================================
class MarsSwingVQNet(nn.Module):
    """~5.0 KB INT8 controller outputting BOTH active power u_P and reactive voltage support u_Q!"""
    def __init__(self, H=12, K=3):
        super().__init__()
        self.H = H; self.D = 3 * H; self.K = K
        self.feat_emb = nn.Linear(7, self.D, bias=False)  # adds live bus voltage V_i!
        self.block = SpinorGridBlock(H=H, n_ops=5, r_ax=16, d_hid=48)
        self.head = nn.Sequential(nn.Linear(self.D + 7, 24), nn.SiLU(), nn.Linear(24, 2))

    def forward(self, nf, ops):
        B, N, _ = nf.shape
        e = self.feat_emb(nf).reshape(B, N, self.H, 3)
        S0 = e * torch.rsqrt((e * e).sum(dim=-1, keepdim=True) + 1e-8)
        S = S0
        for _ in range(self.K):
            S = self.block(S, S0, ops)
        raw = torch.tanh(self.head(torch.cat([S.reshape(B, N, self.D), nf], dim=-1)))
        u_p = raw[:, :, 0] * 1.80
        u_p = u_p - u_p.mean(dim=-1, keepdim=True)
        u_q = raw[:, :, 1] * 1.40  # Reactive inverter VAR injection (pu)
        return u_p, u_q


class StdGnnVQNet(nn.Module):
    def __init__(self, d=24, K=3):
        super().__init__()
        self.K = K
        self.feat_emb = nn.Linear(7, d)
        self.op_mix = nn.Parameter(torch.randn(d, 5) * 0.25)
        self.w_msg = nn.Linear(d, d); self.w_self = nn.Linear(d, d); self.ln1 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, 40), nn.SiLU(), nn.Linear(40, d)); self.ln2 = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(d + 7, 24), nn.SiLU(), nn.Linear(24, 2))

    def forward(self, nf, ops):
        x = self.feat_emb(nf)
        for _ in range(self.K):
            agg = torch.einsum("bkij,bjd->bkid", ops, x)
            msg = torch.einsum("bkid,dk->bid", agg, self.op_mix)
            x = self.ln1(x + F.silu(self.w_self(x) + self.w_msg(msg)))
            x = self.ln2(x + self.ffn(x))
        raw = torch.tanh(self.head(torch.cat([x, nf], dim=-1)))
        u_p = raw[:, :, 0] * 1.80
        u_p = u_p - u_p.mean(dim=-1, keepdim=True)
        u_q = raw[:, :, 1] * 1.40
        return u_p, u_q


def run_voltage_collapse_suite():
    """
    3rd-Order Coupled Electromechanical + Voltage-Collapse DAE:
      M d(om)/dt + D om = P - sum_j B_ij V_i V_j sin(th_i - th_j) + u_P
      tau_V dV_i/dt     = E_f - V_i - 0.18 * Q_elec(th, V) - Q_gic_sat + u_Q
    Blackout if ANY corridor |th_u - th_v| >= 1.55 OR ANY bus voltage V_i < 0.70 pu!
    """
    rng = np.random.default_rng(2003)  # 2003 Northeast voltage-collapse blackout year
    held_lines = {0, 1, 3, 17}
    train_lines = [i for i in range(len(EDGES_14)) if i not in held_lines]
    edge_u = torch.tensor([e[0] for e in EDGES_14], dtype=torch.long)
    edge_v = torch.tensor([e[1] for e in EDGES_14], dtype=torch.long)
    M_t = torch.tensor(M_INERTIA[None, :], dtype=torch.float32)
    D_t = torch.tensor(D_DAMP[None, :], dtype=torch.float32)

    def vq_step(th, om, V, B_t, P_t, Q_load, u_p, u_q, dt=0.01):
        diff = th.unsqueeze(2) - th.unsqueeze(1)
        VV = V.unsqueeze(2) * V.unsqueeze(1)
        p_elec = (B_t * VV * torch.sin(diff)).sum(dim=2)
        q_net = (B_t * (V.unsqueeze(2).pow(2) - VV * torch.cos(diff))).sum(dim=2)
        d_om = (P_t - p_elec - D_t * om + u_p) / M_t
        d_V = (1.02 - V - 0.18 * (q_net + Q_load) + 0.35 * u_q) / 0.25
        return th + dt * om, om + dt * d_om, torch.clamp(V + dt * d_V, 0.35, 1.35)

    # Build 80 zero-shot G5 GIC voltage-collapse storms (held-out HV lines + heavy reactive Q_gic drain!)
    B_l, op_l, P_l, Q_l, dg_l, dc_l, t0_l, w0_l, V0_l, al_l = [], [], [], [], [], [], [], [], [], []
    for _ in range(80):
        alive = np.ones(len(EDGES_14), dtype=bool)
        h_pick = int(rng.choice(list(held_lines)))
        alive[h_pick] = False
        pool = [e for e in HV_CORRIDOR_EDGES if e != h_pick]
        alive[int(rng.choice(pool))] = False
        B, ops, dg, dc = build_B_and_ops(alive)
        P_f = P_BASE * rng.uniform(0.95, 1.25, size=N_BUS); P_f -= P_f.mean()
        # GIC transformer saturation absorbs massive reactive power Q_load!
        Q_gic = rng.uniform(1.1, 2.2, size=N_BUS)
        B_l.append(B); op_l.append(ops); P_l.append(P_f); Q_l.append(Q_gic)
        dg_l.append(dg); dc_l.append(dc)
        t0_l.append(rng.normal(0, 0.30, size=N_BUS))
        w0_l.append(rng.normal(0, 0.80, size=N_BUS))
        V0_l.append(rng.uniform(0.84, 0.94, size=N_BUS))
        al_l.append(alive)

    B_ev = torch.tensor(np.stack(B_l), dtype=torch.float32)
    op_ev = torch.tensor(np.stack(op_l), dtype=torch.float32)
    P_ev = torch.tensor(np.stack(P_l), dtype=torch.float32)
    Q_ev = torch.tensor(np.stack(Q_l), dtype=torch.float32)
    dg_ev = torch.tensor(np.stack(dg_l), dtype=torch.float32)
    dc_ev = torch.tensor(np.stack(dc_l), dtype=torch.float32)
    t0_ev = torch.tensor(np.stack(t0_l), dtype=torch.float32)
    w0_ev = torch.tensor(np.stack(w0_l), dtype=torch.float32)
    V0_ev = torch.tensor(np.stack(V0_l), dtype=torch.float32)
    al_ev = torch.tensor(np.stack(al_l), dtype=torch.float32)

    @torch.no_grad()
    def eval_vq(fn_ctrl):
        th, om, V = t0_ev.clone(), w0_ev.clone(), V0_ev.clone()
        ok = torch.ones(len(th), dtype=torch.bool)
        for _ in range(180):  # 1.8 s
            u_p, u_q = fn_ctrl(th, om, V)
            th, om, V = vq_step(th, om, V, B_ev, P_ev, Q_ev, u_p, u_q, dt=0.01)
            ang = (th[:, edge_u] - th[:, edge_v]).abs() * al_ev
            ok &= (ang.max(dim=1).values < 1.55) & (om.abs().max(dim=1).values < 8.5) & (V.min(dim=1).values >= 0.70)
        return 100.0 * float(ok.float().mean().item())

    s_no = eval_vq(lambda th, om, V: (torch.zeros_like(th), torch.zeros_like(V)))
    s_avr = eval_vq(lambda th, om, V: (torch.clamp(-0.85 * om, -1.8, 1.8), torch.clamp(2.2 * (1.0 - V), -1.4, 1.4)))

    print("\n--- RED-TEAM BLIND SPOT C: 3rd-ORDER COUPLED VOLTAGE COLLAPSE (V_i < 0.70 pu = BLACKOUT!) ---")
    print(f"  No Control = {s_no:5.1f}% | Classical Local AVR + Droop = {s_avr:5.1f}%")

    for nm, ctor in [("Mars-Swing-VQ (5.0 KB INT8, S^2+Green's)", MarsSwingVQNet), ("Std-GNN-VQ (4.5 KB, LN+Green's)", StdGnnVQNet)]:
        res32, res8 = [], []
        for sd in [101, 202, 303]:
            torch.manual_seed(sd)
            m = ctor()
            opt = torch.optim.AdamW(m.parameters(), lr=3.5e-3, weight_decay=1e-4)
            m.train()
            for _ in range(160):
                alive = np.ones(len(EDGES_14), dtype=bool)
                alive[rng.choice(train_lines, size=2, replace=False)] = False
                B, ops, dg, dc = build_B_and_ops(alive)
                bs = 24
                Bt = torch.tensor(B[None].repeat(bs, 0), dtype=torch.float32)
                opt_t = torch.tensor(ops[None].repeat(bs, 0), dtype=torch.float32)
                dgt = torch.tensor(dg[None].repeat(bs, 0), dtype=torch.float32)
                dct = torch.tensor(dc[None].repeat(bs, 0), dtype=torch.float32)
                alt = torch.tensor(alive[None].repeat(bs, 0), dtype=torch.float32)
                Pn = P_BASE[None, :] * rng.uniform(0.85, 1.25, size=(bs, N_BUS)); Pn -= Pn.mean(axis=1, keepdims=True)
                Pt = torch.tensor(Pn, dtype=torch.float32)
                Qt = torch.tensor(rng.uniform(0.7, 2.0, size=(bs, N_BUS)), dtype=torch.float32)
                th = torch.tensor(rng.normal(0, 0.3, size=(bs, N_BUS)), dtype=torch.float32)
                om = torch.tensor(rng.normal(0, 0.85, size=(bs, N_BUS)), dtype=torch.float32)
                V = torch.tensor(rng.uniform(0.82, 0.98, size=(bs, N_BUS)), dtype=torch.float32)
                loss = 0.0
                for _s in range(32):
                    tr = th - th.mean(dim=1, keepdim=True)
                    nf = torch.stack([torch.sin(tr), torch.cos(tr), torch.clamp(om, -5, 5), Pt / 3.0, dgt, dct, V - 1.0], dim=-1)
                    up, uq = m(nf, opt_t)
                    th, om, V = vq_step(th, om, V, Bt, Pt, Qt, up, uq, dt=0.01)
                    ang = (th[:, edge_u] - th[:, edge_v]) * alt
                    loss = loss + 3.0 * ang.pow(2).mean() + 1.5 * om.pow(2).mean() + 14.0 * (V - 1.0).pow(2).mean() + 30.0 * F.relu(0.78 - V).pow(2).mean()
                opt.zero_grad(); (loss / 32.0).backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.5); opt.step()
            m.eval()
            m8 = quant_clone(m, 8)
            def mk(net):
                def _f(th, om, V):
                    tr = th - th.mean(dim=1, keepdim=True)
                    nf = torch.stack([torch.sin(tr), torch.cos(tr), torch.clamp(om, -5, 5), P_ev / 3.0, dg_ev, dc_ev, V - 1.0], dim=-1)
                    return net(nf, op_ev)
                return _f
            res32.append(eval_vq(mk(m)))
            res8.append(eval_vq(mk(m8)))
        print(f"  {nm:<44}: FP32={np.mean(res32):5.1f}+/-{np.std(res32):4.1f}% | INT8={np.mean(res8):5.1f}+/-{np.std(res8):4.1f}%")


def main():
    t0 = time.perf_counter()
    torch.set_num_threads(6)
    rng = np.random.default_rng(2026)

    # 1. Exact same 14-bus G5 storm + Low-Inertia test suite as Exp #2 (for apples-to-apples LQR comparison!)
    held_lines = {0, 1, 3, 17}
    B_intact, _, _, _ = build_B_and_ops(np.ones(len(EDGES_14), dtype=bool))
    M_low, D_low = M_INERTIA * 0.30, D_DAMP * 0.70
    K_int_std = solve_swing_lqr(B_intact, M_INERTIA, D_DAMP)
    K_int_low = solve_swing_lqr(B_intact, M_low, D_low)

    B_l, op_l, op_spoof_l, P_l, dg_l, dc_l, t0_l, w0_l, al_l = [], [], [], [], [], [], [], [], []
    for _ in range(80):
        for _try in range(20):
            alive = np.ones(len(EDGES_14), dtype=bool)
            hp = int(rng.choice(list(held_lines))); alive[hp] = False
            pool = [e for e in HV_CORRIDOR_EDGES if e != hp]
            for e in rng.choice(pool, size=(2 if rng.random() < 0.5 else 1), replace=False):
                alive[int(e)] = False
            deg = np.zeros(N_BUS, dtype=int)
            for idx, (u, v, _) in enumerate(EDGES_14):
                if alive[idx]: deg[u] += 1; deg[v] += 1
            if deg.min() >= 1: break
        B, ops, dg, dc = build_B_and_ops(alive)
        sag = rng.uniform(0.75, 0.85)
        for idx, (u, v, _) in enumerate(EDGES_14):
            if alive[idx] and idx in HV_CORRIDOR_EDGES: B[u, v] *= sag; B[v, u] *= sag
        # RED-TEAM BLIND SPOT B: 20% LYING / CYBER-SPOOFED WIRE-STATUS SENSORS!
        alive_lied = alive.copy()
        flip = rng.choice(len(EDGES_14), size=4, replace=False)  # 4/20 = 20% wrong wire telemetry!
        alive_lied[flip] = ~alive_lied[flip]
        _, ops_spoof, _, _ = build_B_and_ops(alive_lied)

        P_f = P_BASE * rng.uniform(0.95, 1.30, size=N_BUS); P_f[:9] += rng.normal(0, 0.25, size=9); P_f -= P_f.mean()
        B_l.append(B); op_l.append(ops); op_spoof_l.append(ops_spoof); P_l.append(P_f)
        dg_l.append(dg); dc_l.append(dc); t0_l.append(rng.normal(0, 0.35, size=N_BUS)); w0_l.append(rng.normal(0, 0.85, size=N_BUS)); al_l.append(alive)

    B_b, ops_t, ops_sp_t = np.stack(B_l), torch.from_numpy(np.stack(op_l)), torch.from_numpy(np.stack(op_spoof_l))
    P_b, dg_b, dc_b, th0_b, om0_b, al_b = np.stack(P_l), np.stack(dg_l), np.stack(dc_l), np.stack(t0_l), np.stack(w0_l), np.stack(al_l)

    # Also load 36-bus & 118-bus zero-shot scenarios!
    n36, e36, p36, M36, D36 = load_real_grid_topology("l2rpn_neurips_2020_track1")
    n118, e118, p118, M118, D118 = load_real_grid_topology("l2rpn_wcci_2022")
    sc36 = make_test_scenarios(n36, e36, p36, 60, (3, 5), np.random.default_rng(2026))
    sc118 = make_test_scenarios(n118, e118, p118, 60, (6, 10), np.random.default_rng(2026))

    def lqr_fn(K):
        def _f(th, om, *_):
            x = np.concatenate([th - th.mean(axis=1, keepdims=True), om], axis=1)
            u = -(x @ K.T); u -= u.mean(axis=1, keepdims=True)
            return np.clip(u, -U_MAX, U_MAX)
        return _f

    print("=" * 114)
    print("FINAL SUITE #1 & #4a: END-TO-END DIFFERENTIABLE PHYSICS (BPTT, NO TEACHER!) + RED-TEAM SPOOFING & VOLTAGE COLLAPSE")
    print("=" * 114)
    lqr_std = eval_regime(B_b, ops_t, P_b, dg_b, dc_b, th0_b, om0_b, al_b, lqr_fn(K_int_std), M_INERTIA, D_DAMP, False)[0]
    lqr_low = eval_regime(B_b, ops_t, P_b, dg_b, dc_b, th0_b, om0_b, al_b, lqr_fn(K_int_low), M_low, D_low, False)[0]
    lqr_low_r = eval_regime(B_b, ops_t, P_b, dg_b, dc_b, th0_b, om0_b, al_b, lqr_fn(K_int_low), M_low, D_low, True)[0]
    dr_36 = eval_generic_grid(n36, e36, *sc36, M36, D36, lambda th, om, *_: np.clip(-0.85 * om, -U_MAX, U_MAX))
    dr_118 = eval_generic_grid(n118, e118, *sc118, M118, D118, lambda th, om, *_: np.clip(-0.85 * om, -U_MAX, U_MAX))
    print(f"  [Baselines] 14b Std LQR={lqr_std:4.1f}% | 14b LowM LQR={lqr_low:4.1f}% | 14b LowM 5-Bus+25ms LQR={lqr_low_r:4.1f}% | 36b Droop={dr_36:4.1f}% | 118b Droop={dr_118:4.1f}%")
    print("-" * 114)

    seeds = [101, 202, 303]
    for nm, fn in [("Mars-Swing-BPTT (4.6 KB INT8, S^2+Green's)", lambda: MarsSwingNet(H=12, K=3)),
                   ("Std-GNN-BPTT    (4.1 KB INT8, LN+Green's)",  lambda: StdGnnSwingNet(use_greens=True, d=24, K=3))]:
        r_std, r_low, r_low_r, r_spoof, r_36, r_118 = [], [], [], [], [], []
        for sd in seeds:
            m = train_bptt_physics(fn(), seed=sd, steps_train=260, batch_size=32, horizon=40)
            m8 = quant_clone(m, 8)
            def mk(net):
                def _c(th, om, B, op_t, P, dg, dc):
                    nf = torch.from_numpy(make_nf_batch(th, om, P, dg, dc))
                    with torch.no_grad(): return net(nf, op_t).numpy()
                return _c
            r_std.append(eval_regime(B_b, ops_t, P_b, dg_b, dc_b, th0_b, om0_b, al_b, mk(m8), M_INERTIA, D_DAMP, False)[0])
            r_low.append(eval_regime(B_b, ops_t, P_b, dg_b, dc_b, th0_b, om0_b, al_b, mk(m8), M_low, D_low, False)[0])
            r_low_r.append(eval_regime(B_b, ops_t, P_b, dg_b, dc_b, th0_b, om0_b, al_b, mk(m8), M_low, D_low, True)[0])
            # RED-TEAM BLIND SPOT B: Feed 20% LYING / SPOOFED wire-status Green's matrix!
            r_spoof.append(eval_regime(B_b, ops_sp_t, P_b, dg_b, dc_b, th0_b, om0_b, al_b, mk(m8), M_INERTIA, D_DAMP, False)[0])
            r_36.append(eval_generic_grid(n36, e36, *sc36, M36, D36, mk(m8)))
            r_118.append(eval_generic_grid(n118, e118, *sc118, M118, D118, mk(m8)))
        print(f"  {nm} (INT8, 3 seeds):")
        print(f"    14b Std G5 Storm   = {np.mean(r_std):5.1f}+/-{np.std(r_std):4.1f}%  | 20% Lying Wire Sensors = {np.mean(r_spoof):5.1f}+/-{np.std(r_spoof):4.1f}%")
        print(f"    14b LowM 80% Renew = {np.mean(r_low):5.1f}+/-{np.std(r_low):4.1f}%  | LowM 5-Bus+25ms+Noise  = {np.mean(r_low_r):5.1f}+/-{np.std(r_low_r):4.1f}%")
        print(f"    Zero-Shot 14->36b  = {np.mean(r_36):5.1f}+/-{np.std(r_36):4.1f}%  | Zero-Shot 14->118b     = {np.mean(r_118):5.1f}+/-{np.std(r_118):4.1f}%")

    # Run Red-Team Blind Spot C (3rd-Order Coupled Voltage Collapse!)
    run_voltage_collapse_suite()
    print(f"\n  Done in {time.perf_counter()-t0:.1f}s")
    print("=" * 114)


if __name__ == "__main__":
    main()
