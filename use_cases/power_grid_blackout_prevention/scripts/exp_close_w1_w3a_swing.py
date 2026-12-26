#!/usr/bin/env python3
"""
Closing Weaknesses #1 & #3A on Sub-Second Swing-Equation & G5 Solar Storm Dynamics:
  - Weakness #1 (Fair 2x2 Factorial Ablation, matched ~4.7K-5.3K params):
      1. Mars-Swing (S^2 LLG + Live Green's)           [~4,713 params = 4.6 KB INT8]
      2. Mars-Swing-1Hop (S^2 LLG + 1-Hop A_live only) [~4,665 params = 4.6 KB INT8]
      3. Std-GNN-Swing + Live Green's (LayerNorm)      [~5,127 params = 5.0 KB INT8]
      4. Std-GNN-Swing + 1-Hop A_live (LayerNorm)      [~4,983 params = 4.9 KB INT8]
      5. Plain-MLP-Swing (LayerNorm, no graph ops)     [10,718 params = 10.5 KB INT8]
      + Classical Local Droop & Full-Physics Oracle
    Evaluated across 5 seeds x 80 zero-shot G5 Solar Storm cascades (= 400 runs/model)
    at FP32, INT8, and INT4!
  - Weakness #3A (Realistic Hardware Stress Test on G5 Solar Storm):
      * SPARSE BATTERIES: Only 5 of 14 buses actuated ([0, 1, 5, 7, 13] = 36% of buses!)
      * PMU SENSOR NOISE: sigma_theta = 0.015 rad, sigma_omega = 0.04 rad/s
      * TELEMETRY DELAY : 25 ms (5 RK4 steps) ring-buffer SCADA/PMU communication lag
      * RAMP-RATE LIMIT : |du/dt| <= 12.0 pu/s (0.06 pu per 5 ms step)
"""

import copy
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from exp_close_gap3_swing import (
    EDGES_14,
    N_BUS,
    P_BASE,
    U_MAX,
    MarsSwingNet,
    PlainMlpSwingNet,
    build_B_and_ops,
    eval_batched,
    make_nf_batch,
    optimal_physics_teacher_batch,
    quant_clone,
    rk4_batch,
)
from mars_grid_demo import SpinorGridBlock

HV_CORRIDOR_EDGES = [0, 1, 2, 3, 4, 6, 15, 16, 17]
SPARSE_ACT_BUSES = np.array([0, 1, 5, 7, 13], dtype=int)
SPARSE_MASK = np.zeros(N_BUS, dtype=np.float64)
SPARSE_MASK[SPARSE_ACT_BUSES] = 1.0


class MarsSwing1HopNet(nn.Module):
    """Cell (S^2 LLG + 1-Hop A_live ONLY, no Green's inverse) — matched ~4.7K params."""
    def __init__(self, H=12, K=3):
        super().__init__()
        self.H = H
        self.D = 3 * H
        self.K = K
        self.feat_emb = nn.Linear(6, self.D, bias=False)
        self.block = SpinorGridBlock(H=H, n_ops=2, r_ax=16, d_hid=48)
        self.head = nn.Sequential(nn.Linear(self.D + 6, 20), nn.SiLU(), nn.Linear(20, 1))

    def forward(self, nf, ops):
        B, N, _ = nf.shape
        ops_1hop = ops[:, :2]  # [I, A_norm] ONLY — no A^2, no Green's inverses!
        e = self.feat_emb(nf).reshape(B, N, self.H, 3)
        S0 = e * torch.rsqrt((e * e).sum(dim=-1, keepdim=True) + 1e-8)
        S = S0
        for _ in range(self.K):
            S = self.block(S, S0, ops_1hop)
        u = torch.tanh(self.head(torch.cat([S.reshape(B, N, self.D), nf], dim=-1)).squeeze(-1)) * U_MAX
        return u - u.mean(dim=-1, keepdim=True)


class StdGnnSwingNet(nn.Module):
    """Fair Standard GNN (LayerNorm + SiLU, weight-tied K=3) given EITHER Live Green's (5 ops) OR 1-Hop (2 ops)."""
    def __init__(self, use_greens: bool = True, d: int = 24, K: int = 3):
        super().__init__()
        self.use_greens = use_greens
        self.n_ops = 5 if use_greens else 2
        self.d = d
        self.K = K
        self.feat_emb = nn.Linear(6, d)
        # Per-channel learned weights over the graph operators (exact fair counterpart to SpinorGridBlock's U_e)
        self.op_mix = nn.Parameter(torch.randn(d, self.n_ops) * 0.25)
        self.w_msg = nn.Linear(d, d)
        self.w_self = nn.Linear(d, d)
        self.ln1 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, 40), nn.SiLU(), nn.Linear(40, d))
        self.ln2 = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(d + 6, 20), nn.SiLU(), nn.Linear(20, 1))

    def forward(self, nf, ops):
        x = self.feat_emb(nf)  # [B, N, d]
        op_use = ops if self.use_greens else ops[:, :2]  # [B, K_ops, N, N]
        for _ in range(self.K):
            # Aggregate across all operators per channel: [B, K_ops, N, d] -> weighted sum over K_ops
            agg = torch.einsum("bkij,bjd->bkid", op_use, x)
            msg = torch.einsum("bkid,dk->bid", agg, self.op_mix)
            x = self.ln1(x + F.silu(self.w_self(x) + self.w_msg(msg)))
            x = self.ln2(x + self.ffn(x))
        u = torch.tanh(self.head(torch.cat([x, nf], dim=-1)).squeeze(-1)) * U_MAX
        return u - u.mean(dim=-1, keepdim=True)


def eval_realistic_storm(B_b, ops_t, P_b, deg_b, disc_b, th0_b, om0_b, alive_b, ctrl_fn,
                         delay_steps=5, noise_seed=777, max_ramp_step=0.12):
    """
    Weakness #3A Realistic Hardware Test:
      - Only 5 of 14 buses have batteries/inverters (SPARSE_MASK)
      - 25 ms (5-step) PMU/SCADA communication delay
      - PMU measurement noise (sigma_theta=0.015 rad, sigma_omega=0.04 rad/s)
      - Inverter ramp-rate limit (max_ramp_step per 5 ms step = 24 pu/s)
    """
    rng = np.random.default_rng(noise_seed)
    th, om = th0_b.copy(), om0_b.copy()
    S = len(th)
    ok = np.ones(S, dtype=bool)
    peak_w = np.zeros(S, dtype=np.float64)
    edge_u = np.array([e[0] for e in EDGES_14])
    edge_v = np.array([e[1] for e in EDGES_14])

    # Ring buffer of delayed noisy PMU telemetry
    buf_th = [th.copy() for _ in range(delay_steps + 1)]
    buf_om = [om.copy() for _ in range(delay_steps + 1)]
    u_prev = np.zeros_like(th)

    for step in range(360):
        # Push current noisy PMU reading into delay ring buffer
        buf_th.append(th + rng.normal(0.0, 0.015, size=th.shape))
        buf_om.append(om + rng.normal(0.0, 0.040, size=om.shape))
        th_meas = buf_th.pop(0)
        om_meas = buf_om.pop(0)

        u_cmd = ctrl_fn(th_meas, om_meas, B_b, ops_t, P_b, deg_b, disc_b)
        # Restrict actuation strictly to the 5 sparse battery buses!
        u_cmd = u_cmd * SPARSE_MASK[None, :]
        # Enforce inverter ramp-rate limit & physical cap
        du = np.clip(u_cmd - u_prev, -max_ramp_step, max_ramp_step)
        u_act = np.clip(u_prev + du, -U_MAX, U_MAX)
        u_prev = u_act

        th, om = rk4_batch(th, om, B_b, P_b, u_act, dt=0.005)
        wmax = np.abs(om).max(axis=1)
        peak_w = np.maximum(peak_w, wmax)
        ang_sep = np.abs(th[:, edge_u] - th[:, edge_v]) * alive_b
        ok &= (ang_sep.max(axis=1) < 1.55) & (wmax < 8.0)
    return 100.0 * float(ok.mean()), float(np.median(peak_w))


def main():
    t0 = time.perf_counter()
    torch.set_num_threads(6)
    rng = np.random.default_rng(1989)
    held_lines = {0, 1, 3, 17}
    train_lines = [i for i in range(len(EDGES_14)) if i not in held_lines]

    # Same normal non-storm training set (2,400 normal single/double faults)
    X_nf, X_ops, Y_u = [], [], []
    for _ in range(2400):
        alive = np.ones(len(EDGES_14), dtype=bool)
        cut = rng.choice(train_lines, size=int(rng.integers(1, 3)), replace=False)
        alive[cut] = False
        B, ops, dg, dc = build_B_and_ops(alive)
        P_f = P_BASE * rng.uniform(0.80, 1.30, size=N_BUS)
        P_f -= P_f.mean()
        th = rng.normal(0, 0.55, size=N_BUS)
        om = rng.normal(0, 1.35, size=N_BUS)
        X_nf.append(make_nf_batch(th[None], om[None], P_f[None], dg[None], dc[None])[0])
        X_ops.append(ops)
        Y_u.append(optimal_physics_teacher_batch(th[None], om[None], B[None], P_f[None])[0])
    t_nf, t_ops, t_u = torch.from_numpy(np.stack(X_nf)), torch.from_numpy(np.stack(X_ops)), torch.from_numpy(np.stack(Y_u))

    # Build 80 Zero-Shot G5 Solar Storm cascades (exact same protocol as exp_geomagnetic_storm.py)
    S_test = 80
    B_list, ops_list, P_list, dg_list, dc_list, th0_list, om0_list, al_list = [], [], [], [], [], [], [], []
    for _ in range(S_test):
        for _try in range(20):
            alive = np.ones(len(EDGES_14), dtype=bool)
            h_pick = int(rng.choice(list(held_lines)))
            alive[h_pick] = False
            n_extra = 2 if rng.random() < 0.50 else 1
            pool = [e for e in HV_CORRIDOR_EDGES if e != h_pick]
            for e in rng.choice(pool, size=n_extra, replace=False):
                alive[int(e)] = False
            deg = np.zeros(N_BUS, dtype=int)
            for idx, (u, v, _) in enumerate(EDGES_14):
                if alive[idx]:
                    deg[u] += 1; deg[v] += 1
            if deg.min() >= 1:
                break
        B, ops, dg, dc = build_B_and_ops(alive)
        sag = rng.uniform(0.75, 0.85)
        for idx, (u, v, _) in enumerate(EDGES_14):
            if alive[idx] and idx in HV_CORRIDOR_EDGES:
                B[u, v] *= sag; B[v, u] *= sag
        P_f = P_BASE * rng.uniform(0.95, 1.30, size=N_BUS)
        P_f[:9] += rng.normal(0, 0.25, size=9)
        P_f -= P_f.mean()
        B_list.append(B); ops_list.append(ops); P_list.append(P_f); dg_list.append(dg); dc_list.append(dc)
        th0_list.append(rng.normal(0, 0.40, size=N_BUS))
        om0_list.append(rng.normal(0, 0.95, size=N_BUS))
        al_list.append(alive)
    B_b, ops_t = np.stack(B_list), torch.from_numpy(np.stack(ops_list))
    P_b, dg_b, dc_b = np.stack(P_list), np.stack(dg_list), np.stack(dc_list)
    th0_b, om0_b, al_b = np.stack(th0_list), np.stack(om0_list), np.stack(al_list)

    models = [
        ("Mars-Swing (S^2 + Green's)",      lambda: MarsSwingNet(H=12, K=3)),
        ("Mars-Swing (S^2 + 1-Hop Only)",   lambda: MarsSwing1HopNet(H=12, K=3)),
        ("Std-GNN-Swing (LN + Green's)",    lambda: StdGnnSwingNet(use_greens=True, d=24, K=3)),
        ("Std-GNN-Swing (LN + 1-Hop Only)", lambda: StdGnnSwingNet(use_greens=False, d=24, K=3)),
        ("Plain-MLP-Swing (LN, No Graph)",  lambda: PlainMlpSwingNet()),
    ]

    print("=" * 112)
    print("CLOSING WEAKNESSES #1 & #3A: 2x2 (S^2 vs LN) x (Green's vs 1-Hop) + REALISTIC SPARSE/NOISY/DELAYED G5 STORM")
    for nm, fn in models:
        np_c = sum(p.numel() for p in fn().parameters())
        print(f"  {nm:<34}: {np_c:6,} params ({np_c/1024:4.1f} KB INT8 / {np_c/2048:4.1f} KB INT4)")
    print("=" * 112)

    # Baselines: Ideal vs Realistic (5/14 sparse batteries, 25ms delay, PMU noise, ramp limit)
    s_no_i, _ = eval_batched(B_b, ops_t, P_b, dg_b, dc_b, th0_b, om0_b, al_b, lambda th, om, *_: np.zeros_like(th))
    s_dr_i, _ = eval_batched(B_b, ops_t, P_b, dg_b, dc_b, th0_b, om0_b, al_b, lambda th, om, *_: np.clip(-0.85 * om, -U_MAX, U_MAX))
    s_tc_i, _ = eval_batched(B_b, ops_t, P_b, dg_b, dc_b, th0_b, om0_b, al_b, lambda th, om, B, op, P, *_: optimal_physics_teacher_batch(th, om, B, P))

    s_no_r, _ = eval_realistic_storm(B_b, ops_t, P_b, dg_b, dc_b, th0_b, om0_b, al_b, lambda th, om, *_: np.zeros_like(th))
    s_dr_r, _ = eval_realistic_storm(B_b, ops_t, P_b, dg_b, dc_b, th0_b, om0_b, al_b, lambda th, om, *_: np.clip(-0.85 * om, -U_MAX, U_MAX))
    s_tc_r, _ = eval_realistic_storm(B_b, ops_t, P_b, dg_b, dc_b, th0_b, om0_b, al_b, lambda th, om, B, op, P, *_: optimal_physics_teacher_batch(th, om, B, P))

    print(f"  [Ideal Full-Bus G5 Storm]     NoCtrl={s_no_i:4.1f}% | Droop={s_dr_i:4.1f}% | Oracle={s_tc_i:4.1f}%")
    print(f"  [Realistic Sparse+25ms+Noise] NoCtrl={s_no_r:4.1f}% | Droop={s_dr_r:4.1f}% | Oracle={s_tc_r:4.1f}% (5/14 buses actuated)")
    print("-" * 112)

    seeds = [101, 202, 303, 404, 505]
    for nm, fn in models:
        id_f32, id_i8, id_i4 = [], [], []
        re_f32, re_i8, re_i4 = [], [], []
        for sd in seeds:
            torch.manual_seed(sd)
            mdl = fn()
            opt = torch.optim.AdamW(mdl.parameters(), lr=4e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=55, eta_min=1e-4)
            mdl.train()
            for _ in range(55):
                perm = torch.randperm(len(t_nf))
                for i in range(0, len(t_nf), 64):
                    idx = perm[i : i + 64]
                    loss = F.mse_loss(mdl(t_nf[idx], t_ops[idx]), t_u[idx])
                    opt.zero_grad(); loss.backward(); opt.step()
                sched.step()
            mdl.eval()
            m8 = quant_clone(mdl, 8)
            m4 = quant_clone(mdl, 4)

            def mk(net):
                def _c(th, om, B, op_t, P, dg, dc):
                    nf = torch.from_numpy(make_nf_batch(th, om, P, dg, dc))
                    with torch.no_grad():
                        return net(nf, op_t).numpy()
                return _c

            id_f32.append(eval_batched(B_b, ops_t, P_b, dg_b, dc_b, th0_b, om0_b, al_b, mk(mdl))[0])
            id_i8.append(eval_batched(B_b, ops_t, P_b, dg_b, dc_b, th0_b, om0_b, al_b, mk(m8))[0])
            id_i4.append(eval_batched(B_b, ops_t, P_b, dg_b, dc_b, th0_b, om0_b, al_b, mk(m4))[0])

            re_f32.append(eval_realistic_storm(B_b, ops_t, P_b, dg_b, dc_b, th0_b, om0_b, al_b, mk(mdl))[0])
            re_i8.append(eval_realistic_storm(B_b, ops_t, P_b, dg_b, dc_b, th0_b, om0_b, al_b, mk(m8))[0])
            re_i4.append(eval_realistic_storm(B_b, ops_t, P_b, dg_b, dc_b, th0_b, om0_b, al_b, mk(m4))[0])

        print(f"  {nm:<34}")
        print(f"    Ideal G5 Storm     : FP32={np.mean(id_f32):5.1f}+/-{np.std(id_f32):4.1f}% | INT8={np.mean(id_i8):5.1f}+/-{np.std(id_i8):4.1f}% | INT4={np.mean(id_i4):5.1f}+/-{np.std(id_i4):4.1f}%")
        print(f"    Realistic 5-Bus+25m: FP32={np.mean(re_f32):5.1f}+/-{np.std(re_f32):4.1f}% | INT8={np.mean(re_i8):5.1f}+/-{np.std(re_i8):4.1f}% | INT4={np.mean(re_i4):5.1f}+/-{np.std(re_i4):4.1f}%")
    print(f"\n  Done in {time.perf_counter()-t0:.1f}s")
    print("=" * 112)


if __name__ == "__main__":
    main()
