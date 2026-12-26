#!/usr/bin/env python3
"""
Final Suite #3: National-Scale 118-Substation Discrete AC Switching (l2rpn_wcci_2022 — 118 Substations, 186 Lines!)

Builds a curated ~200-action busbar-splitting bank on RTE France's built-in 118-substation grid
(ZERO external downloads!), harvests stressed N-1 emergency states, and compares across 3 seeds:
  - Mars-Grid-118-Equiv (S^2 LLG + Live 118x118 Green's + 6-Zone V-Cycle, ~28 KB INT8)
  - Std-GNN-118-Green   (LayerNorm + EXACT SAME 8 Live 118x118 Green's ops, ~29 KB INT8)
  - Plain-MLP-118       (LayerNorm flat MLP, ~68 KB INT8)
Evaluates held-out unseen emergencies (Offline Top-1 / Top-5 / Regret) AND Live Top-8 Safe AC survival
WITH a realistic breaker-switching cooldown budget (closing Blind Spot A)!
"""

import os
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import grid2op
from lightsim2grid import LightSimBackend

from mars_grid_demo import reconnect_action_if_possible
from exp_36bus_scale import GenericGridExtractor, clone_q, score_bank
from exp_36bus_v2 import MarsGrid36EquivNet
from exp_close_w2_36bus_multiseason import StandardGnn36GreenNet
from exp_ablation_14bus import eval_metrics


class PlainMlp118Net(nn.Module):
    def __init__(self, n_sub: int, n_actions: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_sub * 14 + 6, 40), nn.LayerNorm(40), nn.SiLU(),
            nn.Linear(40, 32), nn.LayerNorm(32), nn.SiLU(),
        )
        self.pol = nn.Linear(32, n_actions)
        self.val = nn.Linear(32, 1)

    def forward(self, nf, ops, ph):
        h = self.net(torch.cat([nf.reshape(nf.shape[0], -1), ph], dim=-1))
        return self.pol(h), F.softplus(self.val(h)).squeeze(-1), h


def build_curated_118_bank(env, max_subs_rank=36, max_per_sub=6, seed=2026):
    """Curate ~200 valid high-impact unitary bus splits on the 36 highest-degree substations of IEEE-118."""
    rng = np.random.default_rng(seed)
    obs0 = env.reset(seed=seed, options={"time serie id": 0})
    # Pick top substations by number of connected elements
    order = np.argsort(env.sub_info)[::-1][:max_subs_rank]
    actions = [env.action_space()]
    sub_ids = [-1]
    for s in order:
        s = int(s)
        n_el = int(env.sub_info[s])
        if n_el < 5:
            continue
        actions.append(env.action_space({"set_bus": {"substations_id": [(s, np.ones(n_el, dtype=int))]}}))
        sub_ids.append(s)
        seen = set()
        added, trials = 0, 0
        while added < max_per_sub and trials < 60:
            trials += 1
            vec = np.ones(n_el, dtype=int)
            k2 = int(rng.integers(2, max(3, n_el - 1)))
            pos = rng.choice(np.arange(1, n_el), size=min(k2, n_el - 1), replace=False)
            vec[pos] = 2
            key = tuple(vec.tolist())
            if key in seen:
                continue
            seen.add(key)
            cand = env.action_space({"set_bus": {"substations_id": [(s, vec)]}})
            so, _, sd, si = obs0.simulate(cand)
            if not sd and not si.get("exception") and float(so.rho.max()) < 1.25:
                actions.append(cand)
                sub_ids.append(s)
                added += 1
    return actions, np.array(sub_ids, dtype=np.int64)


def eval_118_live(env_name, actions, extractor, mode, model, seeds, max_steps=450, top_k=8, cooldown_steps=3):
    """Live 118-bus evaluation WITH realistic breaker-cooldown budget (Blind Spot A!)."""
    env = grid2op.make(env_name, test=True, backend=LightSimBackend())
    if model is not None:
        model.eval()
    ep_steps, ms_list, switch_counts = [], [], []
    for sd in seeds:
        obs = env.reset(seed=sd)
        max_ts = int(env.chronics_handler.max_timestep())
        eff_max = min(max_steps, max_ts - 2)
        rng = np.random.default_rng(sd + 5000)
        done, step, last_sw, n_sw = False, 0, -99, 0
        while not done and step < eff_max:
            rec = reconnect_action_if_possible(env, obs)
            if rec is not None:
                obs, _, done, _ = env.step(rec); step += 1; continue
            # Periodic realistic storm N-1 outage every 55 steps so episodes are genuine stress tests!
            if step > 10 and step % 55 == 0:
                hot_pool = np.argsort(obs.rho)[::-1][:15]
                cand_l = int(rng.choice(hot_pool))
                if obs.line_status[cand_l]:
                    obs, _, done, _ = env.step(env.action_space({"set_line_status": [(cand_l, -1)]}))
                    step += 1
                    continue

            if float(obs.rho.max()) < 0.88 or (step - last_sw < cooldown_steps) or mode == "donothing":
                act = actions[0]
            elif mode == "curated_bf":
                t0 = time.perf_counter()
                rhos = score_bank(obs, actions)
                ms_list.append(1e3 * (time.perf_counter() - t0))
                bi = int(np.argmin(rhos))
                act = actions[bi]
                if bi != 0: last_sw = step; n_sw += 1
            else:
                t0 = time.perf_counter()
                nf, ops, ph = extractor.extract(obs)
                with torch.no_grad():
                    lg, _, _ = model(torch.from_numpy(nf)[None], torch.from_numpy(ops)[None], torch.from_numpy(ph)[None])
                cands = [0]
                for idx in torch.topk(lg[0], k=min(top_k + 2, len(actions))).indices.tolist():
                    if idx not in cands: cands.append(idx)
                    if len(cands) >= top_k: break
                bi, br = 0, 9.9
                for idx in cands:
                    so, _, sdb, sib = obs.simulate(actions[idx])
                    if not sdb and not sib.get("exception") and float(so.rho.max()) < br:
                        br, bi = float(so.rho.max()), idx
                ms_list.append(1e3 * (time.perf_counter() - t0))
                act = actions[bi]
                if bi != 0: last_sw = step; n_sw += 1
            obs, _, done, _ = env.step(act)
            step += 1
        ep_steps.append(step); switch_counts.append(n_sw)
    return float(np.mean(ep_steps)), (float(np.mean(ms_list)) if ms_list else 0.0), float(np.mean(switch_counts))


def main():
    t0 = time.perf_counter()
    torch.set_num_threads(6)
    env_name = "l2rpn_wcci_2022"
    env = grid2op.make(env_name, test=True, backend=LightSimBackend())
    extractor = GenericGridExtractor(env)
    actions, sub_ids = build_curated_118_bank(env, max_subs_rank=36, max_per_sub=6, seed=2026)

    cache_p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache_118bus.npz")
    if os.path.exists(cache_p):
        d = np.load(cache_p)
        tr_nf, tr_ops, tr_ph, tr_rho = d["tr_nf"], d["tr_ops"], d["tr_ph"], d["tr_rho"]
        va_nf, va_ops, va_ph, va_rho = d["va_nf"], d["va_ops"], d["va_ph"], d["va_rho"]
    else:
        print(f"[Harvest] Building 118-substation (186-line) dataset (bank={len(actions)} actions)...")
        def collect(seeds_c, target_n, rng_s):
            rng = np.random.default_rng(rng_s)
            Xn, Xo, Xp, Yr = [], [], [], []
            for sd in seeds_c:
                if len(Xn) >= target_n: break
                obs = env.reset(seed=sd)
                max_ts = int(env.chronics_handler.max_timestep())
                max_ff = max(1, min(max_ts - 260, 500))
                ff = int(rng.integers(0, max_ff))
                if ff > 0:
                    env.fast_forward_chronics(ff)
                obs = env.get_obs()
                done, st = False, 0
                while not done and st < 320 and len(Xn) < target_n:
                    rec = reconnect_action_if_possible(env, obs)
                    if rec is not None:
                        obs, _, done, _ = env.step(rec); st += 1; continue
                    if float(obs.rho.max()) >= 0.85:
                        nf, ops, ph = extractor.extract(obs)
                        rhos = score_bank(obs, actions)
                        Xn.append(nf); Xo.append(ops); Xp.append(ph); Yr.append(rhos)
                        act = actions[int(np.argmin(rhos))]
                    elif st % 18 == 5:
                        hot = np.argsort(obs.rho)[::-1][:18]
                        cl = int(rng.choice(hot))
                        act = env.action_space({"set_line_status": [(cl, -1)]}) if obs.line_status[cl] else actions[0]
                    else:
                        act = actions[0]
                    obs, _, done, _ = env.step(act); st += 1
            return np.stack(Xn), np.stack(Xo), np.stack(Xp), np.stack(Yr)

        tr_nf, tr_ops, tr_ph, tr_rho = collect(range(100, 160), 420, 101)
        va_nf, va_ops, va_ph, va_rho = collect(range(500, 540), 120, 999)
        np.savez(cache_p, tr_nf=tr_nf, tr_ops=tr_ops, tr_ph=tr_ph, tr_rho=tr_rho,
                 va_nf=va_nf, va_ops=va_ops, va_ph=va_ph, va_rho=va_rho)
        print(f"[Harvest] Cached {len(tr_nf)} train | {len(va_nf)} unseen val 118-bus states in {time.perf_counter()-t0:.1f}s")

    print("=" * 112)
    print(f"FINAL SUITE #3: 118-SUBSTATION DISCRETE AC SWITCHING (l2rpn_wcci_2022, 186 Lines, Bank={len(actions)} Actions)")
    print(f"  Dataset: {len(tr_nf)} Train | {len(va_nf)} Held-Out Val | Live Test: 8 Unseen Storm Eps x 3 Seeds (Cooldown=3)")
    builders = [
        ("Mars-Grid-118 (S^2 + Live Green's)", lambda: MarsGrid36EquivNet(env.n_sub, sub_ids, extractor.sub_zone, n_zones=4, H=16, K1=3, K2=3)),
        ("Std-GNN-118   (LN  + Same Green's)", lambda: StandardGnn36GreenNet(env.n_sub, sub_ids, extractor.sub_zone, n_zones=4, d=32)),
        ("Plain-MLP-118 (LN, No Graph)",       lambda: PlainMlp118Net(env.n_sub, len(actions))),
    ]
    for nm, fn in builders:
        np_c = sum(p.numel() for p in fn().parameters())
        print(f"  {nm:<36}: {np_c:6,} params ({np_c/1024:4.1f} KB INT8 / {np_c/2048:4.1f} KB INT4)")
    print("=" * 112)

    test_seeds = list(range(42, 50))
    dn_s, _, _ = eval_118_live(env_name, actions, extractor, "donothing", None, test_seeds)
    bf_s, bf_ms, bf_sw = eval_118_live(env_name, actions, extractor, "curated_bf", None, test_seeds)
    print(f"  [118-Bus Baselines] DoNothing = {dn_s:.1f}/450 | Curated AC BF ({len(actions)} sims, {bf_ms:.1f} ms) = {bf_s:.1f}/450 (sw={bf_sw:.1f})\n")

    t_nf, t_ops, t_ph, t_rho = torch.from_numpy(tr_nf), torch.from_numpy(tr_ops), torch.from_numpy(tr_ph), torch.from_numpy(tr_rho)
    t_best = t_rho.min(dim=-1).values
    soft_t = F.softmax(-(t_rho - t_best[:, None]) / 0.03, dim=-1)

    for nm, fn in builders:
        t1s, t5s, regs, l32, l8, mss = [], [], [], [], [], []
        for sd in [101, 202, 303]:
            torch.manual_seed(sd)
            m = fn()
            opt = torch.optim.AdamW(m.parameters(), lr=2.5e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=70, eta_min=1e-4)
            m.train()
            for _ in range(70):
                perm = torch.randperm(len(tr_nf))
                for i in range(0, len(tr_nf), 32):
                    idx = perm[i : i + 32]
                    lg, pr, _ = m(t_nf[idx], t_ops[idx], t_ph[idx])
                    loss = -(soft_t[idx] * F.log_softmax(lg, dim=-1)).sum(dim=-1).mean() + 2.0 * F.mse_loss(pr, t_best[idx])
                    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
                sched.step()
            m.eval()
            r = eval_metrics(m, va_nf, va_ops, va_ph, va_rho)
            t1s.append(r[0]); t5s.append(r[1]); regs.append(r[3])
            s32, ms32, _ = eval_118_live(env_name, actions, extractor, "neural", m, test_seeds, top_k=8)
            s8, _, _ = eval_118_live(env_name, actions, extractor, "neural", clone_q(m, 8), test_seeds, top_k=8)
            l32.append(s32); l8.append(s8); mss.append(ms32)
        print(f"  {nm:<36} (Top-8 Safe, {np.mean(mss):5.1f} ms):")
        print(f"    Held-Out 118-Bus Val : T1={np.mean(t1s):5.1f}+/-{np.std(t1s):4.1f}% | T5={np.mean(t5s):5.1f}+/-{np.std(t5s):4.1f}% | Regret={np.mean(regs):.4f}+/-{np.std(regs):.4f}")
        print(f"    Live Cooldown Storm  : FP32={np.mean(l32):5.1f}+/-{np.std(l32):4.1f} | INT8={np.mean(l8):5.1f}+/-{np.std(l8):4.1f}")
    print(f"\n  Done in {time.perf_counter()-t0:.1f}s")
    print("=" * 112)


if __name__ == "__main__":
    main()
