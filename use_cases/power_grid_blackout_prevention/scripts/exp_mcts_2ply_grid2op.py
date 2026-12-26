#!/usr/bin/env python3
import os
"""
High-Impact Experiment #4: Mars v4's Missing Half on Grids — 2-Ply Neural-Guided Tree Search (MCTS-Lite)!

Compares on BOTH 14-bus (rte_case14_opponent, 12 unseen C1 eps) AND 36-bus (l2rpn_neurips_2020_track1,
12 unseen Winter eps) across 3 independent training seeds:
  1. DoNothing
  2. 1-Step AC Brute Force (151 sims on 14-bus / 147 sims on 36-bus)
  3. Mars-Grid 1-Ply Top-K Safe (5 sims on 14-bus / 8 sims on 36-bus)
  4. Mars-Grid 2-Ply Neural-Guided Contingency Tree Search (MCTS-Lite):
       - Ply 1: Evaluate Top-K neural candidates in LightSim2Grid AC power flow.
       - Ply 2: For the top 3 surviving candidates, simulate the WORST-CASE next N-1 line outage
                (cutting the most-loaded surviving line) AND use Mars-Grid's neural value + policy
                head to score whether the grid remains recoverable after a second hit!
       - Pick the move minimizing minimax(rho_ply1, rho_after_second_hit) + calm-grid recovery!
"""

import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn.functional as F
import grid2op
from lightsim2grid import LightSimBackend

from mars_grid_demo import GridFeatureExtractor, build_action_bank, reconnect_action_if_possible, teacher_score_all
from exp_close_gaps_14bus import MarsGrid14EquivNet, train_fast
from exp_36bus_scale import GenericGridExtractor, eval_36
from exp_36bus_v2 import MarsGrid36EquivNet
from exp_close_w2_36bus_multiseason import build_action_specs, instantiate_actions


def eval_2ply_tree(env_name, actions, extractor, model, test_cases, max_steps=1000,
                   top_k=5, n_branch=3, calm_rho=0.78, rho_trig=0.90):
    """2-Ply Neural-Guided N-1 Contingency Tree Search using Mars-Grid Policy + Value Heads."""
    env = grid2op.make(env_name, test=True, backend=LightSimBackend())
    model.eval()
    ep_steps, ms_list, sim_counts = [], [], []

    for cid, sd in test_cases:
        obs = env.reset(seed=sd, options={"time serie id": cid})
        done, step = False, 0
        while not done and step < max_steps:
            rec = reconnect_action_if_possible(env, obs)
            if rec is not None:
                obs, _, done, _ = env.step(rec)
                step += 1
                continue

            max_r = float(obs.rho.max())
            # Calm-grid topology recovery (re-merge split buses when safe)
            if max_r < calm_rho and np.any(obs.topo_vect == 2):
                best_rec, best_r = None, max_r
                for s in range(env.n_sub):
                    sl = env.sub_info[s]
                    # Check if substation s is split
                    sub_pos = np.where(obs.sub_topology(s) == 2)[0]
                    if len(sub_pos) > 0:
                        cand = env.action_space({"set_bus": {"substations_id": [(s, np.ones(int(sl), dtype=int))]}})
                        so, _, sd_b, si_b = obs.simulate(cand)
                        if not sd_b and not si_b.get("exception") and float(so.rho.max()) < calm_rho + 0.04:
                            if float(so.rho.max()) < best_r + 0.03:
                                best_r = float(so.rho.max())
                                best_rec = cand
                                break
                act = best_rec if best_rec is not None else actions[0]
                obs, _, done, _ = env.step(act)
                step += 1
                continue

            if max_r < rho_trig:
                obs, _, done, _ = env.step(actions[0])
                step += 1
                continue

            # EMERGENCY: Run 2-Ply Neural-Guided Tree Search!
            t0 = time.perf_counter()
            sims_used = 0
            nf, ops, ph = extractor.extract(obs)
            with torch.no_grad():
                lg, _, _ = model(torch.from_numpy(nf)[None], torch.from_numpy(ops)[None], torch.from_numpy(ph)[None])

            cands = [0]
            for idx in torch.topk(lg[0], k=min(top_k + 2, len(actions))).indices.tolist():
                if idx not in cands:
                    cands.append(idx)
                if len(cands) >= top_k:
                    break

            # Ply 1: Verify Top-K candidates via AC power flow
            ply1_ok = []
            for idx in cands:
                so, _, sd_b, si_b = obs.simulate(actions[idx])
                sims_used += 1
                if not sd_b and not si_b.get("exception"):
                    ply1_ok.append((float(so.rho.max()), idx, so))

            if not ply1_ok:
                act = actions[0]
            else:
                ply1_ok.sort(key=lambda x: x[0])
                # Ply 2: For top n_branch candidates, simulate worst-case simultaneous N-1 hit
                # AND query Mars-Grid value head on the resulting stressed post-ply1 state!
                best_score, best_idx = 1e9, ply1_ok[0][1]
                for r1, idx, so1 in ply1_ok[:n_branch]:
                    # 2a. Neural value head forecast of post-move fragility (0 extra AC sims!)
                    nf1, ops1, ph1 = extractor.extract(so1)
                    with torch.no_grad():
                        _, val1, _ = model(torch.from_numpy(nf1)[None], torch.from_numpy(ops1)[None], torch.from_numpy(ph1)[None])
                    v_pred = float(val1.item())

                    # 2b. Check worst-case next line trip on the hottest live line after this move!
                    alive_lines = np.where(so1.line_status)[0]
                    hot_l = int(alive_lines[np.argmax(so1.rho[alive_lines])])
                    n1_act = actions[idx] + env.action_space({"set_line_status": [(hot_l, -1)]})
                    so2, _, sd2, si2 = obs.simulate(n1_act, time_step=0)
                    sims_used += 1
                    r2 = 2.50 if (sd2 or si2.get("exception")) else float(so2.rho.max())

                    # Check second-hottest line too if N-1 is tight
                    if len(alive_lines) > 1:
                        order = alive_lines[np.argsort(so1.rho[alive_lines])[::-1]]
                        hot_l2 = int(order[1])
                        n1_act2 = actions[idx] + env.action_space({"set_line_status": [(hot_l2, -1)]})
                        so2b, _, sd2b, si2b = obs.simulate(n1_act2, time_step=0)
                        sims_used += 1
                        r2b = 2.50 if (sd2b or si2b.get("exception")) else float(so2b.rho.max())
                    else:
                        r2b = r2

                    # Minimax tree score: immediate relief + N-1 resilience + neural value lookahead
                    score = r1 + 0.35 * max(r2, r2b) + 0.15 * v_pred
                    if score < best_score:
                        best_score, best_idx = score, idx
                act = actions[best_idx]

            ms_list.append(1e3 * (time.perf_counter() - t0))
            sim_counts.append(sims_used)
            obs, _, done, _ = env.step(act)
            step += 1
        ep_steps.append(step)

    return float(np.mean(ep_steps)), float(np.mean(ms_list)) if ms_list else 0.0, float(np.mean(sim_counts)) if sim_counts else 0.0


def main():
    t0 = time.perf_counter()
    torch.set_num_threads(4)
    seeds = [101, 202, 303]

    print("=" * 108)
    print("HIGH-IMPACT EXP #4: 2-PLY NEURAL-GUIDED TREE SEARCH (MCTS-LITE) ON 14-BUS AND 36-BUS GRIDS")
    print("=" * 108)

    # --- PART A: 14-BUS (12 unseen Chronic-1 episodes x 3 seeds = 36 rollouts) ---
    env14_name = "rte_case14_opponent"
    env14 = grid2op.make(env14_name, test=True, backend=LightSimBackend())
    acts14, subs14 = build_action_bank(env14)
    ext14 = GridFeatureExtractor(env14)
    d14 = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache_14bus.npz"))
    live14 = [(1, sd) for sd in range(300, 312)]

    p1_14, p2_14, ms2_14, sim2_14 = [], [], [], []
    for sd in seeds:
        m = train_fast(MarsGrid14EquivNet(env14.n_sub, subs14, ext14.sub_zone, H=16, K1=3, K2=3),
                       d14["tr_nf"], d14["tr_ops"], d14["tr_ph"], d14["tr_rho"], seed=sd, epochs=75)
        # 1-Ply Top-5 Safe
        from exp_close_gaps_14bus import eval_live_batch
        p1_14.append(eval_live_batch(env14_name, acts14, ext14, m, live14, max_steps=1000, top_k=5))
        # 2-Ply Tree Search
        s2, ms2, sc2 = eval_2ply_tree(env14_name, acts14, ext14, m, live14, max_steps=1000, top_k=5, n_branch=3, calm_rho=0.78, rho_trig=0.90)
        p2_14.append(s2); ms2_14.append(ms2); sim2_14.append(sc2)
    print(f"  [14-Bus, 12 Unseen C1 Eps x 3 Seeds | DoNothing=252.5 | 151-Sim AC BF=377.3]")
    print(f"    Mars-Grid-14 1-Ply Top-5 Safe     : {np.mean(p1_14):5.1f} +/- {np.std(p1_14):4.1f} steps (5.0 sims)")
    print(f"    Mars-Grid-14 2-Ply Tree + Recovery: {np.mean(p2_14):5.1f} +/- {np.std(p2_14):4.1f} steps ({np.mean(sim2_14):.1f} sims, {np.mean(ms2_14):.1f} ms)")

    # --- PART B: 36-BUS (12 unseen Winter episodes x 3 seeds = 36 rollouts, trained on 525 Apr+Aug states) ---
    env36_name = "l2rpn_neurips_2020_track1"
    env36 = grid2op.make(env36_name, test=True, backend=LightSimBackend())
    ext36 = GenericGridExtractor(env36)
    specs36, subs36 = build_action_specs(env36, max_per_sub=8, seed=2026)
    acts36 = instantiate_actions(env36, specs36)
    d36 = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache_36bus_multiseason.npz"))
    live36 = [(1, sd) for sd in range(42, 54)]

    t_nf, t_ops, t_ph, t_rho = torch.from_numpy(d36["tr_nf"]), torch.from_numpy(d36["tr_ops"]), torch.from_numpy(d36["tr_ph"]), torch.from_numpy(d36["tr_rho"])
    t_best = t_rho.min(dim=-1).values
    soft_t = F.softmax(-(t_rho - t_best[:, None]) / 0.03, dim=-1)

    p1_36, p2_36, ms2_36, sim2_36 = [], [], [], []
    for sd in seeds:
        torch.manual_seed(sd)
        m = MarsGrid36EquivNet(env36.n_sub, subs36, ext36.sub_zone, n_zones=4, H=16, K1=3, K2=3)
        opt = torch.optim.AdamW(m.parameters(), lr=2.5e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=90, eta_min=1e-4)
        m.train()
        for _ in range(90):
            perm = torch.randperm(len(t_nf))
            for i in range(0, len(t_nf), 64):
                idx = perm[i : i + 64]
                lg, pr, _ = m(t_nf[idx], t_ops[idx], t_ph[idx])
                loss = -(soft_t[idx] * F.log_softmax(lg, dim=-1)).sum(dim=-1).mean() + 2.0 * F.mse_loss(pr, t_best[idx])
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
            sched.step()
        m.eval()
        a1, _, _, _, _ = eval_36(env36_name, acts36, ext36, "neural_topk", m, live36, max_steps=864, top_k=8)
        s2, ms2, sc2 = eval_2ply_tree(env36_name, acts36, ext36, m, live36, max_steps=864, top_k=8, n_branch=3, calm_rho=0.76, rho_trig=0.88)
        p1_36.append(a1); p2_36.append(s2); ms2_36.append(ms2); sim2_36.append(sc2)
    print(f"\n  [36-Bus, 12 Unseen Winter Eps x 3 Seeds | DoNothing=144.8 | 147-Sim Curated BF=334.2]")
    print(f"    Mars-Grid-36 1-Ply Top-8 Safe     : {np.mean(p1_36):5.1f} +/- {np.std(p1_36):4.1f} steps (8.0 sims)")
    print(f"    Mars-Grid-36 2-Ply Tree + Recovery: {np.mean(p2_36):5.1f} +/- {np.std(p2_36):4.1f} steps ({np.mean(sim2_36):.1f} sims, {np.mean(ms2_36):.1f} ms)")
    print(f"\n  Done in {time.perf_counter()-t0:.1f}s")
    print("=" * 108)


if __name__ == "__main__":
    main()
