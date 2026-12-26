#!/usr/bin/env python3
"""
Solar / Geomagnetic Storm (G5 GIC) Cascade Stress Test (Zero-Shot, 5 Seeds x 80 Events = 400 Runs/Model).

Models the coupled electromechanical signature of a severe Coronal Mass Ejection (CME) /
Geomagnetically Induced Current (GIC) event (cf. 1989 Hydro-Quebec 90-second collapse):
  1. Training sees ONLY normal localized N-1/N-2 line faults (NO geomagnetic storms,
     NO correlated N-3 corridor trips, NO regional voltage/susceptance sag, and 4 HV lines held out).
  2. Zero-Shot G5 Geomagnetic Storm Test hits the grid simultaneously with:
     - Correlated N-2 / N-3 trips along an oriented high-voltage GIC corridor (including held-out HV lines)
     - 15-25% effective susceptance (B_ij) sag on remaining HV lines (proxy for transformer half-cycle
       saturation & SVC/reactive-power voltage depression)
     - Directional regional power-imbalance shock across affected substations.

NOTE: This is an electromechanical + susceptance-sag proxy for GIC cascades, NOT a full 3-phase
harmonic core-saturation EMT simulation (which requires PSCAD / RTDS / PowerWorld GIC).
"""

import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import torch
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
)

# High-voltage east-west / north-south long-corridor edges most vulnerable to directional GICs
HV_CORRIDOR_EDGES = [0, 1, 2, 3, 4, 6, 15, 16, 17]


def main():
    t0 = time.perf_counter()
    torch.set_num_threads(6)
    rng = np.random.default_rng(1989)  # 1989 Hydro-Quebec geomagnetic blackout year
    held_lines = {0, 1, 3, 17}
    train_lines = [i for i in range(len(EDGES_14)) if i not in held_lines]

    # 1. Standard non-storm training set (2,400 normal single/double faults; ZERO GIC storm data!)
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
    t_nf = torch.from_numpy(np.stack(X_nf))
    t_ops = torch.from_numpy(np.stack(X_ops))
    t_u = torch.from_numpy(np.stack(Y_u))

    # 2. Build 80 Zero-Shot G5 Geomagnetic Storm events:
    #    - Correlated N-2 (50%) or N-3 (50%) trips along HV GIC corridors (always hitting >=1 held-out HV line)
    #    - 15-25% susceptance sag (transformer saturation / SVC reactive-power voltage collapse proxy)
    #    - Regional generator/load disturbance shock (svc trip + harmonic relay trip)
    S_test = 80
    B_list, ops_list, P_list, dg_list, dc_list, th0_list, om0_list, al_list = [], [], [], [], [], [], [], []
    for _ in range(S_test):
        # Ensure graph remains connected (no trivial isolated node) while severing 2-3 correlated HV lines
        for _try in range(20):
            alive = np.ones(len(EDGES_14), dtype=bool)
            # Always trip 1 held-out HV corridor line + 1 or 2 more correlated corridor lines
            h_pick = int(rng.choice(list(held_lines)))
            alive[h_pick] = False
            n_extra = 2 if rng.random() < 0.50 else 1
            pool = [e for e in HV_CORRIDOR_EDGES if e != h_pick]
            for e in rng.choice(pool, size=n_extra, replace=False):
                alive[int(e)] = False
            # Verify every bus still has degree >= 1
            deg = np.zeros(N_BUS, dtype=int)
            for idx, (u, v, _) in enumerate(EDGES_14):
                if alive[idx]:
                    deg[u] += 1
                    deg[v] += 1
            if deg.min() >= 1:
                break

        B, ops, dg, dc = build_B_and_ops(alive)
        # Apply 15-25% regional voltage/susceptance sag on remaining HV lines (GIC transformer saturation!)
        sag = rng.uniform(0.75, 0.85)
        for idx, (u, v, _) in enumerate(EDGES_14):
            if alive[idx] and idx in HV_CORRIDOR_EDGES:
                B[u, v] *= sag
                B[v, u] *= sag

        # Correlated regional shock on HV buses 0..8
        P_f = P_BASE * rng.uniform(0.95, 1.30, size=N_BUS)
        P_f[:9] += rng.normal(0, 0.25, size=9)
        P_f -= P_f.mean()

        B_list.append(B)
        ops_list.append(ops)
        P_list.append(P_f)
        dg_list.append(dg)
        dc_list.append(dc)
        th0_list.append(rng.normal(0, 0.40, size=N_BUS))
        om0_list.append(rng.normal(0, 0.95, size=N_BUS))
        al_list.append(alive)

    B_b, ops_t = np.stack(B_list), torch.from_numpy(np.stack(ops_list))
    P_b, dg_b, dc_b = np.stack(P_list), np.stack(dg_list), np.stack(dc_list)
    th0_b, om0_b, al_b = np.stack(th0_list), np.stack(om0_list), np.stack(al_list)

    p_mars = sum(p.numel() for p in MarsSwingNet().parameters())
    p_mlp = sum(p.numel() for p in PlainMlpSwingNet().parameters())

    print("=" * 104)
    print("SOLAR / GEOMAGNETIC STORM (G5 GIC PROXY): ZERO-SHOT N-2/N-3 CORRIDOR + VOLTAGE-SAG CASCADE")
    print(f"  Mars-Swing (S^2 LLG + Live Green's): {p_mars:,} params ({p_mars/1024:.1f} KB INT8 / {p_mars/2048:.1f} KB INT4)")
    print(f"  Plain-MLP-Swing (LayerNorm)        : {p_mlp:,} params ({p_mlp/1024:.1f} KB INT8 / {p_mlp/2048:.1f} KB INT4)")
    print("  Test: 80 zero-shot G5 storm cascades (correlated N-2/N-3 HV corridor trips + 15-25% B_ij voltage sag)")
    print("=" * 104)

    s_no, w_no = eval_batched(B_b, ops_t, P_b, dg_b, dc_b, th0_b, om0_b, al_b, lambda th, om, *_: np.zeros_like(th))
    s_dr, w_dr = eval_batched(B_b, ops_t, P_b, dg_b, dc_b, th0_b, om0_b, al_b, lambda th, om, *_: np.clip(-0.85 * om, -U_MAX, U_MAX))
    s_tc, w_tc = eval_batched(B_b, ops_t, P_b, dg_b, dc_b, th0_b, om0_b, al_b, lambda th, om, B, op, P, *_: optimal_physics_teacher_batch(th, om, B, P))
    print(f"  No Control (Natural Damping)       : Sync Survival = {s_no:5.1f}% | Median Peak |dw| = {w_no:.2f} rad/s")
    print(f"  Classical Local Droop Control      : Sync Survival = {s_dr:5.1f}% | Median Peak |dw| = {w_dr:.2f} rad/s")
    print(f"  Full-Physics Teacher (Oracle)      : Sync Survival = {s_tc:5.1f}% | Median Peak |dw| = {w_tc:.2f} rad/s")

    seeds = [101, 202, 303, 404, 505]
    for name, fn in [("Mars-Swing (S^2 + Live Green's)", MarsSwingNet), ("Plain-MLP-Swing (LayerNorm)", PlainMlpSwingNet)]:
        f32_r, i8_r, i4_r = [], [], []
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
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                sched.step()
            mdl.eval()

            def mk(net):
                def _c(th, om, B, op_t, P, dg, dc):
                    nf = torch.from_numpy(make_nf_batch(th, om, P, dg, dc))
                    with torch.no_grad():
                        return net(nf, op_t).numpy()
                return _c

            f32_r.append(eval_batched(B_b, ops_t, P_b, dg_b, dc_b, th0_b, om0_b, al_b, mk(mdl))[0])
            i8_r.append(eval_batched(B_b, ops_t, P_b, dg_b, dc_b, th0_b, om0_b, al_b, mk(quant_clone(mdl, 8)))[0])
            i4_r.append(eval_batched(B_b, ops_t, P_b, dg_b, dc_b, th0_b, om0_b, al_b, mk(quant_clone(mdl, 4)))[0])
        print(
            f"  {name:<34} : FP32 = {np.mean(f32_r):5.1f}+/-{np.std(f32_r):4.1f}% | "
            f"INT8 = {np.mean(i8_r):5.1f}+/-{np.std(i8_r):4.1f}% | "
            f"INT4 = {np.mean(i4_r):5.1f}+/-{np.std(i4_r):4.1f}%"
        )
    print(f"  Done in {time.perf_counter()-t0:.1f}s")
    print("=" * 104)


if __name__ == "__main__":
    main()
