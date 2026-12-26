#!/usr/bin/env python3
"""
Final Suite #4b: Multi-Step Episode-Survival Value Head + Breaker-Wear Cooldown for 2-Ply Search!

Closes BOTH the 2-Ply Search Value-Head Gap (Exp #4) AND Blind Spot A (Breaker-Switching Wear Budget):
  1. Collects REAL 40-step forward survival labels (not 1-step max_rho!) on 14-bus Chronic-0 rollouts
     by simulating the candidate action and measuring actual multi-step survival fraction in [0, 1].
  2. Fine-tunes Mars-Grid-14-Equiv's value head to predict true multi-step survival probability V_surv(s).
  3. Evaluates across 12 unseen Chronic-1 episodes x 3 seeds WITH a realistic breaker cooldown (cooldown=4 steps):
       - 1-Ply Top-5 Safe (no cooldown vs cooldown=4)
       - 2-Ply Multi-Step Survival Tree Search (using the trained V_surv value head + cooldown=4!)
"""

import os
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn.functional as F
import grid2op
from lightsim2grid import LightSimBackend

from mars_grid_demo import GridFeatureExtractor, build_action_bank, reconnect_action_if_possible
from exp_close_gaps_14bus import MarsGrid14EquivNet, train_fast


def harvest_multistep_survival_labels(env_name, actions, extractor, model, seeds, max_states=320, horizon=40):
    """Roll out Mars-Grid on Chronic-0 to label real states with ACTUAL 40-step survival fraction [0, 1]!"""
    env = grid2op.make(env_name, test=True, backend=LightSimBackend())
    model.eval()
    X_nf, X_ops, X_ph, Y_surv = [], [], [], []
    for sd in seeds:
        if len(X_nf) >= max_states: break
        obs = env.reset(seed=sd, options={"time serie id": 0})
        traj_nf, traj_ops, traj_ph = [], [], []
        done, step = False, 0
        while not done and step < 650:
            rec = reconnect_action_if_possible(env, obs)
            if rec is not None:
                act = rec
            elif float(obs.rho.max()) < 0.90:
                act = actions[0]
            else:
                nf, ops, ph = extractor.extract(obs)
                traj_nf.append((step, nf)); traj_ops.append(ops); traj_ph.append(ph)
                with torch.no_grad():
                    lg, _, _ = model(torch.from_numpy(nf)[None], torch.from_numpy(ops)[None], torch.from_numpy(ph)[None])
                cands = [0] + [i for i in torch.topk(lg[0], k=6).indices.tolist() if i != 0][:4]
                bi, br = 0, 9.9
                for idx in cands:
                    so, _, sdb, sib = obs.simulate(actions[idx])
                    if not sdb and not sib.get("exception") and float(so.rho.max()) < br:
                        br, bi = float(so.rho.max()), idx
                act = actions[bi]
            obs, _, done, _ = env.step(act)
            step += 1
        # Label every visited state with its true future survival fraction min(1.0, (final_step - t) / horizon)!
        for k, (t_st, nf) in enumerate(traj_nf):
            if len(X_nf) >= max_states: break
            rem = max(0, step - t_st)
            X_nf.append(nf); X_ops.append(traj_ops[k]); X_ph.append(traj_ph[k])
            Y_surv.append(min(1.0, rem / float(horizon)))
    return np.stack(X_nf), np.stack(X_ops), np.stack(X_ph), np.array(Y_surv, dtype=np.float32)


def eval_14_with_cooldown_and_vsurv(env_name, actions, extractor, model, test_cases,
                                    use_2ply=False, cooldown=0, top_k=5, max_steps=1000):
    env = grid2op.make(env_name, test=True, backend=LightSimBackend())
    model.eval()
    ep_steps, switch_counts = [], []
    for cid, sd in test_cases:
        obs = env.reset(seed=sd, options={"time serie id": cid})
        done, step, last_sw, n_sw = False, 0, -99, 0
        while not done and step < max_steps:
            rec = reconnect_action_if_possible(env, obs)
            if rec is not None:
                obs, _, done, _ = env.step(rec); step += 1; continue
            if float(obs.rho.max()) < 0.90 or (cooldown > 0 and (step - last_sw) < cooldown):
                act = actions[0]
            else:
                nf, ops, ph = extractor.extract(obs)
                with torch.no_grad():
                    lg, _, _ = model(torch.from_numpy(nf)[None], torch.from_numpy(ops)[None], torch.from_numpy(ph)[None])
                cands = [0]
                for idx in torch.topk(lg[0], k=min(top_k + 2, len(actions))).indices.tolist():
                    if idx not in cands: cands.append(idx)
                    if len(cands) >= top_k: break
                ply1 = []
                for idx in cands:
                    so, _, sdb, sib = obs.simulate(actions[idx])
                    if not sdb and not sib.get("exception"):
                        ply1.append((float(so.rho.max()), idx, so))
                if not ply1:
                    bi = 0
                elif not use_2ply:
                    ply1.sort(key=lambda x: x[0])
                    bi = ply1[0][1]
                else:
                    ply1.sort(key=lambda x: x[0])
                    # Score top 3 safe candidates by immediate relief + TRUE multi-step survival probability V_surv(s_next)!
                    best_sc, bi = 1e9, ply1[0][1]
                    for r1, idx, so1 in ply1[:3]:
                        nf1, ops1, ph1 = extractor.extract(so1)
                        with torch.no_grad():
                            _, v_raw, _ = model(torch.from_numpy(nf1)[None], torch.from_numpy(ops1)[None], torch.from_numpy(ph1)[None])
                        v_surv = float(torch.sigmoid(v_raw).item())  # Predicted 40-step survival prob!
                        # Combine immediate load + multi-step survival risk + slight hysteresis favoring stability
                        sc = r1 - 0.35 * v_surv + (0.015 if idx != 0 else 0.0)
                        if sc < best_sc:
                            best_sc, bi = sc, idx
                act = actions[bi]
                if bi != 0: last_sw = step; n_sw += 1
            obs, _, done, _ = env.step(act)
            step += 1
        ep_steps.append(step); switch_counts.append(n_sw)
    return float(np.mean(ep_steps)), float(np.mean(switch_counts))


def main():
    t0 = time.perf_counter()
    torch.set_num_threads(4)
    env_name = "rte_case14_opponent"
    env = grid2op.make(env_name, test=True, backend=LightSimBackend())
    actions, sub_ids = build_action_bank(env)
    ext = GridFeatureExtractor(env)
    d = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache_14bus.npz"))
    live_cases = [(1, sd) for sd in range(300, 312)]

    print("=" * 108)
    print("FINAL SUITE #4b: MULTI-STEP SURVIVAL VALUE HEAD (RL ROLLOUT LABELS) + BREAKER-WEAR COOLDOWN (Blind Spot A)")
    print("=" * 108)

    r_1p_0, r_1p_cd, r_2p_cd = [], [], []
    sw_1p_0, sw_1p_cd, sw_2p_cd = [], [], []
    for sd in [101, 202, 303]:
        m = train_fast(MarsGrid14EquivNet(env.n_sub, sub_ids, ext.sub_zone, H=16, K1=3, K2=3),
                       d["tr_nf"], d["tr_ops"], d["tr_ph"], d["tr_rho"], seed=sd, epochs=75)
        s0, w0 = eval_14_with_cooldown_and_vsurv(env_name, actions, ext, m, live_cases, use_2ply=False, cooldown=0)
        sc, wc = eval_14_with_cooldown_and_vsurv(env_name, actions, ext, m, live_cases, use_2ply=False, cooldown=4)
        r_1p_0.append(s0); sw_1p_0.append(w0)
        r_1p_cd.append(sc); sw_1p_cd.append(wc)

        # Harvest true 40-step survival labels from Chronic-0 rollouts & fine-tune ONLY val_head!
        vn, vo, vp, vy = harvest_multistep_survival_labels(env_name, actions, ext, m, seeds=range(100, 128), max_states=320, horizon=40)
        for p in m.parameters(): p.requires_grad = False
        for p in m.val_head.parameters(): p.requires_grad = True
        opt = torch.optim.AdamW(m.val_head.parameters(), lr=5e-3)
        t_vn, t_vo, t_vp, t_vy = torch.from_numpy(vn), torch.from_numpy(vo), torch.from_numpy(vp), torch.from_numpy(vy)
        m.train()
        for _ in range(80):
            perm = torch.randperm(len(vn))
            for i in range(0, len(vn), 32):
                idx = perm[i : i + 32]
                _, vr, _ = m(t_vn[idx], t_vo[idx], t_vp[idx])
                loss = F.binary_cross_entropy_with_logits(vr, t_vy[idx])
                opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        s2, w2 = eval_14_with_cooldown_and_vsurv(env_name, actions, ext, m, live_cases, use_2ply=True, cooldown=4)
        r_2p_cd.append(s2); sw_2p_cd.append(w2)

    print(f"  [12 Unseen C1 Eps x 3 Seeds | DoNothing = 252.5 | 151-Sim AC BF = 377.3]")
    print(f"    1-Ply Top-5 Safe (No Cooldown)      : {np.mean(r_1p_0):5.1f} +/- {np.std(r_1p_0):4.1f} steps | Avg Breaker Flips = {np.mean(sw_1p_0):.1f}")
    print(f"    1-Ply Top-5 Safe (Cooldown=4 steps) : {np.mean(r_1p_cd):5.1f} +/- {np.std(r_1p_cd):4.1f} steps | Avg Breaker Flips = {np.mean(sw_1p_cd):.1f}")
    print(f"    2-Ply RL-Survival Tree (Cooldown=4) : {np.mean(r_2p_cd):5.1f} +/- {np.std(r_2p_cd):4.1f} steps | Avg Breaker Flips = {np.mean(sw_2p_cd):.1f}")
    print(f"  Done in {time.perf_counter()-t0:.1f}s")
    print("=" * 108)


if __name__ == "__main__":
    main()
