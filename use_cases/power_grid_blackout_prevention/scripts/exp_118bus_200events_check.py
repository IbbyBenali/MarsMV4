#!/usr/bin/env python3
"""
Follow-Up Verification Suite (200-Event Synthetic Swing Benchmark):
  1. Single large 200-event 118-bus zero-shot size-transfer draw (replacing conflicting 60-event draws)
     comparing No Control, Classical Local Droop, Mars-Swing-BPTT (real ops and blank ops=0),
     and Std-GNN-BPTT (real ops and blank ops=0).
  2. Honest 200-event 14-bus wire-telemetry spoofing test comparing:
       (a) Clean telemetry
       (b) Blank ops = 0 (node features dg/dc intact)
       (c) Legacy ops-only 20% spoof (dg/dc intact — shows why previous '0% drop' was a no-op!)
       (d) Full 20% wire-telemetry spoof (BOTH ops AND node dg/dc corrupted!)

All models are seeded strictly BEFORE construction (fixing the previous fn()-before-seed bug)
and trained across CPU cores in parallel with torch.set_num_threads(1).
Note: This is a simplified synthetic electromechanical proxy (Grid2Op wiring topology only;
synthetic inertia, damping, line weights, and full-bus batteries).
"""

import concurrent.futures
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import torch

from exp_close_gap3_swing import (
    N_BUS, EDGES_14, M_INERTIA, D_DAMP, P_BASE, U_MAX,
    build_B_and_ops, make_nf_batch, MarsSwingNet, quant_clone,
)
from exp_geomagnetic_storm import HV_CORRIDOR_EDGES
from exp_close_w1_w3a_swing import StdGnnSwingNet
from exp_scale_118bus_transfer import load_real_grid_topology, make_test_scenarios, eval_generic_grid
from exp_bptt_physics_redteam import train_bptt_physics, eval_regime


def build_datasets():
    rng14 = np.random.default_rng(2027)
    held_lines = {0, 1, 3, 17}
    B_l, op_l, op_sp_l, P_l, dg_l, dc_l, dg_sp_l, dc_sp_l, t0_l, w0_l, al_l = [], [], [], [], [], [], [], [], [], [], []
    for _ in range(200):
        for _try in range(20):
            alive = np.ones(len(EDGES_14), dtype=bool)
            hp = int(rng14.choice(list(held_lines))); alive[hp] = False
            pool = [e for e in HV_CORRIDOR_EDGES if e != hp]
            for e in rng14.choice(pool, size=(2 if rng14.random() < 0.5 else 1), replace=False):
                alive[int(e)] = False
            deg = np.zeros(N_BUS, dtype=int)
            for idx, (u, v, _) in enumerate(EDGES_14):
                if alive[idx]: deg[u] += 1; deg[v] += 1
            if deg.min() >= 1: break
        B, ops, dg, dc = build_B_and_ops(alive)
        sag = rng14.uniform(0.75, 0.85)
        for idx, (u, v, _) in enumerate(EDGES_14):
            if alive[idx] and idx in HV_CORRIDOR_EDGES: B[u, v] *= sag; B[v, u] *= sag
        alive_lied = alive.copy()
        flip = rng14.choice(len(EDGES_14), size=4, replace=False)
        alive_lied[flip] = ~alive_lied[flip]
        _, ops_sp, dg_sp, dc_sp = build_B_and_ops(alive_lied)

        P_f = P_BASE * rng14.uniform(0.95, 1.30, size=N_BUS); P_f[:9] += rng14.normal(0, 0.25, size=9); P_f -= P_f.mean()
        B_l.append(B); op_l.append(ops); op_sp_l.append(ops_sp); P_l.append(P_f)
        dg_l.append(dg); dc_l.append(dc); dg_sp_l.append(dg_sp); dc_sp_l.append(dc_sp)
        t0_l.append(rng14.normal(0, 0.35, size=N_BUS)); w0_l.append(rng14.normal(0, 0.85, size=N_BUS)); al_l.append(alive)

    d14 = (
        np.stack(B_l), torch.from_numpy(np.stack(op_l)), torch.from_numpy(np.stack(op_sp_l)),
        np.stack(P_l), np.stack(dg_l), np.stack(dc_l), np.stack(dg_sp_l), np.stack(dc_sp_l),
        np.stack(t0_l), np.stack(w0_l), np.stack(al_l),
    )
    n118, e118, p118, M118, D118 = load_real_grid_topology("l2rpn_wcci_2022")
    sc118 = make_test_scenarios(n118, e118, p118, 200, (6, 10), np.random.default_rng(2027))
    return d14, (n118, e118, sc118, M118, D118)


def run_one_swing_seed(job):
    key, sd = job
    t0 = time.perf_counter()
    torch.set_num_threads(1)
    (B_b, ops_t, ops_sp_t, P_b, dg_b, dc_b, dg_sp_b, dc_sp_b, th0_b, om0_b, al_b), (n118, e118, sc118, M118, D118) = build_datasets()
    ops_zero_t = torch.zeros_like(ops_t)

    torch.manual_seed(sd); np.random.seed(sd)
    net = MarsSwingNet(H=12, K=3) if key == "mars" else StdGnnSwingNet(use_greens=True, d=24, K=3)
    m = train_bptt_physics(net, seed=sd, steps_train=260, batch_size=32, horizon=40)
    m8 = quant_clone(m, 8)

    def mk(mdl, zero_ops=False):
        def _c(th, om, B, op_t, P, dg, dc):
            nf = torch.from_numpy(make_nf_batch(th, om, P, dg, dc))
            op_use = torch.zeros_like(op_t) if zero_ops else op_t
            with torch.no_grad(): return mdl(nf, op_use).numpy()
        return _c

    c14 = eval_regime(B_b, ops_t, P_b, dg_b, dc_b, th0_b, om0_b, al_b, mk(m8, False), M_INERTIA, D_DAMP, False)[0]
    b14 = eval_regime(B_b, ops_zero_t, P_b, dg_b, dc_b, th0_b, om0_b, al_b, mk(m8, False), M_INERTIA, D_DAMP, False)[0]
    o14 = eval_regime(B_b, ops_sp_t, P_b, dg_b, dc_b, th0_b, om0_b, al_b, mk(m8, False), M_INERTIA, D_DAMP, False)[0]
    f14 = eval_regime(B_b, ops_sp_t, P_b, dg_sp_b, dc_sp_b, th0_b, om0_b, al_b, mk(m8, False), M_INERTIA, D_DAMP, False)[0]
    r118 = eval_generic_grid(n118, e118, *sc118, M118, D118, mk(m8, False))
    b118 = eval_generic_grid(n118, e118, *sc118, M118, D118, mk(m8, True))
    return (key, sd, c14, b14, o14, f14, r118, b118, time.perf_counter() - t0)


def fmt(arr):
    return f"{np.mean(arr):5.1f} +/- {np.std(arr):4.1f}%"


def main():
    t0 = time.perf_counter()
    (B_b, ops_t, _, P_b, dg_b, dc_b, _, _, th0_b, om0_b, al_b), (n118, e118, sc118, M118, D118) = build_datasets()
    no_14 = eval_regime(B_b, ops_t, P_b, dg_b, dc_b, th0_b, om0_b, al_b, lambda th, *_: np.zeros_like(th), M_INERTIA, D_DAMP, False)[0]
    dr_14 = eval_regime(B_b, ops_t, P_b, dg_b, dc_b, th0_b, om0_b, al_b, lambda th, om, *_: np.clip(-0.85 * om, -U_MAX, U_MAX), M_INERTIA, D_DAMP, False)[0]
    no_118 = eval_generic_grid(n118, e118, *sc118, M118, D118, lambda th, *_: np.zeros_like(th))
    dr_118 = eval_generic_grid(n118, e118, *sc118, M118, D118, lambda th, om, *_: np.clip(-0.85 * om, -U_MAX, U_MAX))

    print("=" * 116, flush=True)
    print("FOLLOW-UP CHECK: 200-EVENT 118-BUS TRANSFER & HONEST 200-EVENT 14-BUS SPOOFING (3 seeds, seeded BEFORE init)", flush=True)
    print(f"  [Baselines 200 events] 14b: NoCtrl={no_14:4.1f}% | Droop={dr_14:4.1f}%  ||  118b: NoCtrl={no_118:4.1f}% | Droop={dr_118:4.1f}%", flush=True)
    print("=" * 116, flush=True)

    jobs = [(k, sd) for k in ("mars", "gnn") for sd in (101, 202, 303)]
    by_k = {"mars": [], "gnn": []}
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
        for res in ex.map(run_one_swing_seed, jobs):
            by_k[res[0]].append(res)
            print(
                f"  [done {res[8]:5.1f}s] {res[0]:<5} sd={res[1]} | 14b Clean={res[2]:4.1f}% Blank={res[3]:4.1f}% OpsSp={res[4]:4.1f}% FullSp={res[5]:4.1f}% "
                f"| 118b Real={res[6]:4.1f}% Blank={res[7]:4.1f}%",
                flush=True,
            )

    print("-" * 116, flush=True)
    for k, nm in [("mars", "Mars-Swing-BPTT (4.6 KB INT8, S^2+ops)"), ("gnn", "Std-GNN-BPTT    (4.1 KB INT8, LN+ops)")]:
        rs = by_k[k]
        print(f"  {nm}:", flush=True)
        print(
            f"    14b  (200 events): Clean={fmt([r[2] for r in rs])} | Blank ops=0={fmt([r[3] for r in rs])} "
            f"| ops-only 20% spoof={fmt([r[4] for r in rs])} | FULL (ops+dg/dc) 20% spoof={fmt([r[5] for r in rs])}",
            flush=True,
        )
        print(f"    118b (200 events): Real ops={fmt([r[6] for r in rs])} | Blank ops=0={fmt([r[7] for r in rs])}", flush=True)
    print(f"\n  Done in {time.perf_counter()-t0:.1f}s", flush=True)
    print("=" * 116, flush=True)


if __name__ == "__main__":
    main()
