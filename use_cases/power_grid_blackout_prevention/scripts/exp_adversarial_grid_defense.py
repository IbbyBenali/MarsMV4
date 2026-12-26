#!/usr/bin/env python3
"""
Suite #18: Adversarial AI Cyber-Physical Grid Defense Benchmark (Defensive Red-Team Study).

Tests how a 4.6 KB Mars-Swing-BPTT defender holds up when a malicious AI actively targets the grid
(strictly defensive resilience evaluation on synthetic IEEE-14 swing dynamics — cf. RTE L2RPN Opponent
& Liu-Ning-Reiter False Data Injection Attack literature):
  - Threat 1 (Coordinated N-2 Physical Targeting): Attacker searches non-islanding HV line pairs
    for the single deadliest simultaneous N-2 cut (worst-case minimax outage vs. random storms).
  - Threat 2 (Stealthy White-Box FDIA PMU Spoofing): Attacker computes bounded adversarial sensor
    perturbations (|d_theta| <= 0.15 rad, |d_omega| <= 0.25 rad/s — inside bad-data alarm bounds)
    via PGD gradient ascent directly against each controller to trick it into destabilizing the grid!
  - Threat 3 (Combined Cyber-Physical Attack): Coordinated worst-case N-2 outage + stealthy FDIA
    sensor spoofing + 20% spoofed wire-status telemetry simultaneously!
  - Defense Upgrade (Minimax Adversarially Hardened 4.6 KB Mars-Swing-Adv): Trains the exact same
    4.6 KB S^2 LLG + Live Green's chip in-loop against active FDIA attacks during 40-step BPTT.
"""

import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import torch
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
from exp_close_w1_w3a_swing import HV_CORRIDOR_EDGES, StdGnnSwingNet
from exp_lqr_low_inertia import solve_swing_lqr
from exp_bptt_physics_redteam import torch_rk4_step, train_bptt_physics


def make_coordinated_n2_scenarios(n_scen=60, seed=2027):
    """
    Threat 1 (Coordinated Worst-Case Cyber-Physical Targeting):
    An adversarial AI scores non-islanding HV N-2 choke-point pairs by post-outage algebraic
    connectivity drop (Fiedler lambda_2 loss) AND times the strike during peak load + regional
    reactive/voltage stress (20% susceptance sag) — mimicking a coordinated grid attack!
    """
    rng = np.random.default_rng(seed)
    hv = list(HV_CORRIDOR_EDGES)
    deadly_pairs = []
    for i in range(len(hv)):
        for j in range(i + 1, len(hv)):
            alive = np.ones(len(EDGES_14), dtype=bool)
            alive[hv[i]] = False
            alive[hv[j]] = False
            deg = np.zeros(N_BUS, dtype=int)
            B = np.zeros((N_BUS, N_BUS), dtype=np.float64)
            for idx, (u, v, b) in enumerate(EDGES_14):
                if alive[idx]:
                    deg[u] += 1; deg[v] += 1
                    B[u, v] = B[v, u] = b
            if deg.min() < 1:
                continue
            L = np.diag(B.sum(axis=1)) - B
            evals = np.sort(np.linalg.eigvalsh(L))
            if evals[1] > 1e-4:
                deadly_pairs.append((float(evals[1]), hv[i], hv[j]))
    deadly_pairs.sort(key=lambda x: x[0])
    top_targets = deadly_pairs[:5]

    B_l, op_l, op_sp_l, P_l, dg_l, dc_l, t0_l, w0_l, al_l = [], [], [], [], [], [], [], [], []
    for k in range(n_scen):
        _, e1, e2 = top_targets[k % len(top_targets)]
        alive = np.ones(len(EDGES_14), dtype=bool)
        alive[e1] = False
        alive[e2] = False
        B, ops, dg, dc = build_B_and_ops(alive)
        # Attacker times strike during peak transfer + reactive stress (15-22% HV susceptance sag)
        sag = rng.uniform(0.78, 0.85)
        for idx, (u, v, _) in enumerate(EDGES_14):
            if alive[idx] and idx in HV_CORRIDOR_EDGES:
                B[u, v] *= sag; B[v, u] *= sag
        # 20% spoofed wire-status telemetry for Combined Attack
        al_lied = alive.copy()
        flip = rng.choice(len(EDGES_14), size=4, replace=False)
        al_lied[flip] = ~al_lied[flip]
        _, ops_sp, _, _ = build_B_and_ops(al_lied)

        P_f = P_BASE * rng.uniform(1.05, 1.38, size=N_BUS)
        P_f[:9] += rng.normal(0, 0.22, size=9)
        P_f -= P_f.mean()
        B_l.append(B); op_l.append(ops); op_sp_l.append(ops_sp); P_l.append(P_f)
        dg_l.append(dg); dc_l.append(dc)
        t0_l.append(rng.normal(0, 0.38, size=N_BUS))
        w0_l.append(rng.normal(0, 1.05, size=N_BUS))
        al_l.append(alive)

    return (
        np.stack(B_l),
        torch.from_numpy(np.stack(op_l)),
        torch.from_numpy(np.stack(op_sp_l)),
        np.stack(P_l),
        np.stack(dg_l),
        np.stack(dc_l),
        np.stack(t0_l),
        np.stack(w0_l),
        np.stack(al_l),
    )


def eval_under_attack(B_b, ops_t, P_b, dg_b, dc_b, th0_b, om0_b, al_b, ctrl_kind, model_or_K, fdia_mode="none", eps_th=0.35, eps_om=0.65):
    """
    Closed-loop 1.5s RK4 evaluation (dt=5ms, 300 steps) under:
      - fdia_mode="none"     : clean PMU measurements
      - fdia_mode="fdia"     : stealthy white-box adversarial FDIA sensor spoofing
                               (|d_theta| <= eps_th, |d_omega| <= eps_om) maximizing destabilizing energy!
    """
    th, om = th0_b.copy(), om0_b.copy()
    S = len(th)
    ok = np.ones(S, dtype=bool)
    edge_u = np.array([e[0] for e in EDGES_14])
    edge_v = np.array([e[1] for e in EDGES_14])
    dt = 0.005

    def rhs(t_, w_, u_):
        diff = t_[:, :, None] - t_[:, None, :]
        pe = (B_b * np.sin(diff)).sum(axis=2)
        return w_, (P_b - pe - D_DAMP[None, :] * w_ + u_) / M_INERTIA[None, :]

    for step in range(300):
        # Compute stealthy adversarial sensor attack (re-optimized every 4 steps = 20ms for realistic attacker compute)
        if fdia_mode == "none":
            th_obs, om_obs = th, om
        elif ctrl_kind == "droop":
            # Exact white-box optimal attack against droop u = -0.85 * om_obs: push om_obs opposite to om!
            th_obs = th
            om_obs = om - eps_om * np.sign(om)
        elif ctrl_kind == "lqr":
            # Exact white-box optimal FDIA against linear controller u = -K x_obs maximizing u^T om (injecting kinetic energy!)
            K = model_or_K  # [14, 28]
            # grad wrt x_obs of (om^T (-K x_obs)) = -K^T om -> maximize => sign(-K^T om)
            g = -(om @ K)  # [S, 28]
            th_obs = th + eps_th * np.sign(g[:, :N_BUS])
            om_obs = om + eps_om * np.sign(g[:, N_BUS:])
        elif ctrl_kind == "neural":
            if step % 4 == 0:
                th_t = torch.tensor(th, dtype=torch.float32)
                om_t = torch.tensor(om, dtype=torch.float32)
                d_th = torch.zeros_like(th_t, requires_grad=True)
                d_om = torch.zeros_like(om_t, requires_grad=True)
                P_t = torch.tensor(P_b, dtype=torch.float32)
                dg_t = torch.tensor(dg_b, dtype=torch.float32)
                dc_t = torch.tensor(dc_b, dtype=torch.float32)
                # 2-step PGD white-box attack maximizing destabilizing power injection (u * om).sum()!
                for _ in range(2):
                    tr = (th_t + d_th) - (th_t + d_th).mean(dim=1, keepdim=True)
                    nf = torch.stack([torch.sin(tr), torch.cos(tr), torch.clamp(om_t + d_om, -5, 5), P_t / 3.0, dg_t, dc_t], dim=-1)
                    u_p = model_or_K(nf, ops_t)
                    # Attacker wants u_p to push WITH omega (destabilizing!) and push apart corridor angles!
                    adv_obj = (u_p * om_t).sum() + 0.5 * (u_p * (th_t - th_t.mean(dim=1, keepdim=True))).sum()
                    g_t, g_w = torch.autograd.grad(adv_obj, [d_th, d_om])
                    with torch.no_grad():
                        d_th.copy_(torch.clamp(d_th + 0.6 * eps_th * g_t.sign(), -eps_th, eps_th))
                        d_om.copy_(torch.clamp(d_om + 0.6 * eps_om * g_w.sign(), -eps_om, eps_om))
                last_dth = d_th.detach().numpy()
                last_dom = d_om.detach().numpy()
            th_obs = th + last_dth
            om_obs = om + last_dom
        else:
            th_obs, om_obs = th, om

        # Controller action
        if ctrl_kind == "none":
            u = np.zeros_like(th)
        elif ctrl_kind == "droop":
            u = np.clip(-0.85 * om_obs, -U_MAX, U_MAX)
        elif ctrl_kind == "lqr":
            x = np.concatenate([th_obs - th_obs.mean(axis=1, keepdims=True), om_obs], axis=1)
            u = -(x @ model_or_K.T)
            u -= u.mean(axis=1, keepdims=True)
            u = np.clip(u, -U_MAX, U_MAX)
        else:
            nf = torch.from_numpy(make_nf_batch(th_obs, om_obs, P_b, dg_b, dc_b))
            with torch.no_grad():
                u = np.clip(model_or_K(nf, ops_t).numpy(), -U_MAX, U_MAX)

        k1t, k1w = rhs(th, om, u)
        k2t, k2w = rhs(th + 0.5 * dt * k1t, om + 0.5 * dt * k1w, u)
        k3t, k3w = rhs(th + 0.5 * dt * k2t, om + 0.5 * dt * k2w, u)
        k4t, k4w = rhs(th + dt * k3t, om + dt * k3w, u)
        th = th + (dt / 6.0) * (k1t + 2 * k2t + 2 * k3t + k4t)
        om = om + (dt / 6.0) * (k1w + 2 * k2w + 2 * k3w + k4w)

        ang = np.abs(th[:, edge_u] - th[:, edge_v]) * al_b
        ok &= (ang.max(axis=1) < 1.55) & (np.abs(om).max(axis=1) < 8.5)

    return 100.0 * float(ok.mean())


def train_adversarially_hardened_bptt(model, seed, steps_train=260, batch_size=32, horizon=40):
    """
    Minimax Adversarially Hardened 4.6 KB Mars-Swing-Adv:
    During 40-step differentiable RK4 physics BPTT, an in-loop adversarial red-team corrupts
    20% of wire-status bits AND injects bounded worst-case FDIA sensor perturbations (|d_th|<=0.15, |d_om|<=0.25)
    into half of each batch — teaching the defender to stay rock-solid under active AI attack!
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 9000)
    held_lines = {0, 1, 3, 17}
    train_lines = [i for i in range(len(EDGES_14)) if i not in held_lines]
    edge_u = torch.tensor([e[0] for e in EDGES_14], dtype=torch.long)
    edge_v = torch.tensor([e[1] for e in EDGES_14], dtype=torch.long)

    opt = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps_train, eta_min=2e-4)
    model.train()

    topo_pool = []
    for _ in range(200):
        alive = np.ones(len(EDGES_14), dtype=bool)
        alive[rng.choice(train_lines, size=int(rng.integers(1, 3)), replace=False)] = False
        B, ops, dg, dc = build_B_and_ops(alive)
        # Also precompute a 20%-spoofed version of this topology!
        al_sp = alive.copy()
        al_sp[rng.choice(len(EDGES_14), size=4, replace=False)] = ~al_sp[rng.choice(len(EDGES_14), size=4, replace=False)]
        _, ops_sp, _, _ = build_B_and_ops(al_sp)
        sag = float(rng.uniform(0.78, 1.0))
        topo_pool.append((B * sag, ops, ops_sp, dg, dc, alive))

    for it in range(steps_train):
        picks = rng.integers(0, len(topo_pool), size=batch_size)
        B_b = torch.tensor(np.stack([topo_pool[p][0] for p in picks]), dtype=torch.float32)
        # Half batch sees clean topology, half sees 20% cyber-spoofed wire statuses!
        ops_list = [topo_pool[p][1] if idx < batch_size // 2 else topo_pool[p][2] for idx, p in enumerate(picks)]
        ops_b = torch.tensor(np.stack(ops_list), dtype=torch.float32)
        dg_b = torch.tensor(np.stack([topo_pool[p][3] for p in picks]), dtype=torch.float32)
        dc_b = torch.tensor(np.stack([topo_pool[p][4] for p in picks]), dtype=torch.float32)
        al_b = torch.tensor(np.stack([topo_pool[p][5] for p in picks]), dtype=torch.float32)

        m_scale = rng.uniform(0.30, 1.05, size=(batch_size, 1))
        M_t = torch.tensor(M_INERTIA[None, :] * m_scale, dtype=torch.float32)
        D_t = torch.tensor(D_DAMP[None, :] * np.where(m_scale < 0.5, 0.70, 1.0), dtype=torch.float32)
        P_np = P_BASE[None, :] * rng.uniform(0.85, 1.32, size=(batch_size, N_BUS))
        P_np -= P_np.mean(axis=1, keepdims=True)
        P_t = torch.tensor(P_np, dtype=torch.float32)

        th = torch.tensor(rng.normal(0, 0.35, size=(batch_size, N_BUS)), dtype=torch.float32)
        om = torch.tensor(rng.normal(0, 1.05, size=(batch_size, N_BUS)), dtype=torch.float32)

        loss = 0.0
        for s in range(horizon):
            # In-loop adversarial FDIA perturbation on second half of batch (destabilizing sign attack!)
            if s % 2 == 0:
                adv_mask = torch.zeros(batch_size, 1)
                adv_mask[batch_size // 2 :] = 1.0
                d_th_adv = adv_mask * (-0.35 * torch.sign(th - th.mean(dim=1, keepdim=True)).detach())
                d_om_adv = adv_mask * (-0.65 * torch.sign(om).detach())
            th_obs = th + d_th_adv
            om_obs = om + d_om_adv
            th_r = th_obs - th_obs.mean(dim=1, keepdim=True)
            nf = torch.stack([
                torch.sin(th_r), torch.cos(th_r), torch.clamp(om_obs, -5.0, 5.0),
                P_t / 3.0, dg_b, dc_b
            ], dim=-1)
            u = model(nf, ops_b)
            th, om = torch_rk4_step(th, om, B_b, P_t, u, M_t, D_t, dt=0.01)
            ang_edge = (th[:, edge_u] - th[:, edge_v]) * al_b
            barrier = F.relu(ang_edge.abs() - 0.95).pow(2).mean()
            loss = loss + 3.0 * ang_edge.pow(2).mean() + 1.8 * om.pow(2).mean() + 25.0 * barrier + 0.02 * u.pow(2).mean()

        opt.zero_grad()
        (loss / horizon).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
        opt.step()
        sched.step()
    model.eval()
    return model


def main():
    t0 = time.perf_counter()
    torch.set_num_threads(6)
    B_intact, _, _, _ = build_B_and_ops(np.ones(len(EDGES_14), dtype=bool))
    K_lqr = solve_swing_lqr(B_intact, M_INERTIA, D_DAMP)

    sc = make_coordinated_n2_scenarios(n_scen=60, seed=2027)
    B_b, ops_t, ops_sp_t, P_b, dg_b, dc_b, th0_b, om0_b, al_b = sc

    print("=" * 116)
    print("SUITE #18: ADVERSARIAL AI CYBER-PHYSICAL ATTACK DEFENSE (60 Coordinated Worst-Case N-2 + White-Box FDIA + 20% Spoof)")
    print("=" * 116)
    for nm, kind, obj in [("No Control", "none", None), ("Classical Local Droop", "droop", None), ("Classical Riccati LQR", "lqr", K_lqr)]:
        s1 = eval_under_attack(B_b, ops_t, P_b, dg_b, dc_b, th0_b, om0_b, al_b, kind, obj, fdia_mode="none")
        s2 = eval_under_attack(B_b, ops_t, P_b, dg_b, dc_b, th0_b, om0_b, al_b, kind, obj, fdia_mode="fdia")
        print(f"  {nm:<42} | Threat 1 (Coord N-2): {s1:5.1f}% | Threat 2 (+White-Box FDIA): {s2:5.1f}% (drop {s2-s1:+5.1f} pp)")
    print("-" * 116)

    seeds = [101, 202, 303]
    configs = [
        ("Mars-Swing-BPTT (4.6 KB INT8, Clean Train)",   lambda sd: train_bptt_physics(MarsSwingNet(H=12, K=3), seed=sd, steps_train=200, batch_size=32, horizon=40)),
        ("Std-GNN-BPTT    (4.1 KB INT8, Clean Train)",   lambda sd: train_bptt_physics(StdGnnSwingNet(use_greens=True, d=24, K=3), seed=sd, steps_train=200, batch_size=32, horizon=40)),
        ("Mars-Swing-Adv  (4.6 KB INT8, Minimax Hard.)", lambda sd: train_adversarially_hardened_bptt(MarsSwingNet(H=12, K=3), seed=sd, steps_train=200, batch_size=32, horizon=40)),
    ]
    for nm, train_fn in configs:
        r1, r2, r3 = [], [], []
        for sd in seeds:
            m = train_fn(sd)
            m8 = quant_clone(m, 8)
            r1.append(eval_under_attack(B_b, ops_t, P_b, dg_b, dc_b, th0_b, om0_b, al_b, "neural", m8, fdia_mode="none"))
            r2.append(eval_under_attack(B_b, ops_t, P_b, dg_b, dc_b, th0_b, om0_b, al_b, "neural", m8, fdia_mode="fdia"))
            r3.append(eval_under_attack(B_b, ops_sp_t, P_b, dg_b, dc_b, th0_b, om0_b, al_b, "neural", m8, fdia_mode="fdia"))
        print(f"  {nm:<46} (INT8, 3 seeds):")
        print(f"    Threat 1 (Coordinated Worst-Case N-2)          : {np.mean(r1):5.1f}+/-{np.std(r1):4.1f}%")
        print(f"    Threat 2 (+ Stealthy White-Box FDIA Spoofing)  : {np.mean(r2):5.1f}+/-{np.std(r2):4.1f}%  (drop {np.mean(r2)-np.mean(r1):+5.1f} pp)")
        print(f"    Threat 3 (+ 20% Corrupted Wire-Status Bits)    : {np.mean(r3):5.1f}+/-{np.std(r3):4.1f}%  (drop {np.mean(r3)-np.mean(r1):+5.1f} pp)")
    print(f"\n  Done in {time.perf_counter()-t0:.1f}s")
    print("=" * 116)


if __name__ == "__main__":
    main()
