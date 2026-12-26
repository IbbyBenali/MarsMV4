#!/usr/bin/env python3
"""
Follow-up Diagnostic on Final Suite #3 (118-Substation Discrete AC Switching, l2rpn_wcci_2022):
Reuses cached 420 train / 120 val 118-bus states (cache_118bus.npz) and compares:
  - Strict Emergency-Only Safety Guard: ONLY trigger switching when rho.max() >= 0.98 (actual thermal overload!),
    and ONLY commit a busbar split if it reduces peak line loading by at least 2% vs DoNothing (hysteresis margin),
    with breaker-wear cooldown=3 steps!
  - Tests DoNothing, Curated AC BF (251 sims), Mars-Grid-118 (31.0 KB INT8), Std-GNN-118 (30.4 KB INT8),
    and Plain-MLP-118 (74.3 KB INT8) across 3 seeds x 10 unseen storm episodes.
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

from mars_grid_demo import reconnect_action_if_possible
from exp_36bus_scale import GenericGridExtractor, clone_q, score_bank
from exp_36bus_v2 import MarsGrid36EquivNet
from exp_close_w2_36bus_multiseason import StandardGnn36GreenNet
from exp_118bus_discrete_grid2op import PlainMlp118Net, build_curated_118_bank


def eval_118_guarded(env_name, actions, extractor, mode, model, seeds, max_steps=450, top_k=8, cooldown_steps=3, rho_trig=0.98, margin=0.02):
    env = grid2op.make(env_name, test=True, backend=LightSimBackend())
    if model is not None:
        model.eval()
    ep_steps, ms_list, sw_list = [], [], []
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
            if step > 10 and step % 55 == 0:
                hot_pool = np.argsort(obs.rho)[::-1][:15]
                cand_l = int(rng.choice(hot_pool))
                if obs.line_status[cand_l]:
                    obs, _, done, _ = env.step(env.action_space({"set_line_status": [(cand_l, -1)]}))
                    step += 1; continue

            if float(obs.rho.max()) < rho_trig or (step - last_sw < cooldown_steps) or mode == "donothing":
                act = actions[0]
            elif mode == "curated_bf":
                t0 = time.perf_counter()
                rhos = score_bank(obs, actions)
                ms_list.append(1e3 * (time.perf_counter() - t0))
                bi = int(np.argmin(rhos))
                if bi != 0 and float(rhos[bi]) < float(rhos[0]) - margin:
                    act = actions[bi]; last_sw = step; n_sw += 1
                else:
                    act = actions[0]
            else:
                t0 = time.perf_counter()
                nf, ops, ph = extractor.extract(obs)
                with torch.no_grad():
                    lg, _, _ = model(torch.from_numpy(nf)[None], torch.from_numpy(ops)[None], torch.from_numpy(ph)[None])
                cands = [0]
                for idx in torch.topk(lg[0], k=min(top_k + 2, len(actions))).indices.tolist():
                    if idx not in cands: cands.append(idx)
                    if len(cands) >= top_k: break
                r0 = 9.9
                so0, _, sd0, si0 = obs.simulate(actions[0])
                if not sd0 and not si0.get("exception"):
                    r0 = float(so0.rho.max())
                bi, br = 0, r0
                for idx in cands[1:]:
                    so, _, sdb, sib = obs.simulate(actions[idx])
                    if not sdb and not sib.get("exception") and float(so.rho.max()) < br:
                        br, bi = float(so.rho.max()), idx
                ms_list.append(1e3 * (time.perf_counter() - t0))
                if bi != 0 and br < r0 - margin:
                    act = actions[bi]; last_sw = step; n_sw += 1
                else:
                    act = actions[0]
            obs, _, done, _ = env.step(act)
            step += 1
        ep_steps.append(step); sw_list.append(n_sw)
    return float(np.mean(ep_steps)), (float(np.mean(ms_list)) if ms_list else 0.0), float(np.mean(sw_list))


def main():
    t0 = time.perf_counter()
    torch.set_num_threads(6)
    env_name = "l2rpn_wcci_2022"
    env = grid2op.make(env_name, test=True, backend=LightSimBackend())
    extractor = GenericGridExtractor(env)
    actions, sub_ids = build_curated_118_bank(env, max_subs_rank=36, max_per_sub=6, seed=2026)

    cache_p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache_118bus.npz")
    d = np.load(cache_p)
    tr_nf, tr_ops, tr_ph, tr_rho = d["tr_nf"], d["tr_ops"], d["tr_ph"], d["tr_rho"]
    t_nf, t_ops, t_ph, t_rho = torch.from_numpy(tr_nf), torch.from_numpy(tr_ops), torch.from_numpy(tr_ph), torch.from_numpy(tr_rho)
    t_best = t_rho.min(dim=-1).values
    soft_t = F.softmax(-(t_rho - t_best[:, None]) / 0.03, dim=-1)

    test_seeds = list(range(42, 52))  # 10 unseen storm episodes
    print("=" * 108)
    print("SUITE #3 GUARDED DIAGNOSTIC: 118-BUS EMERGENCY-ONLY GUARD (rho>=0.98 + 2% Hysteresis + Cooldown=3)")
    print("=" * 108)
    dn_s, _, _ = eval_118_guarded(env_name, actions, extractor, "donothing", None, test_seeds)
    bf_s, bf_ms, bf_sw = eval_118_guarded(env_name, actions, extractor, "curated_bf", None, test_seeds)
    print(f"  [Baselines, 10 Eps] DoNothing = {dn_s:.1f}/450 | Curated AC BF ({len(actions)} sims, {bf_ms:.1f} ms) = {bf_s:.1f}/450 (sw={bf_sw:.1f})")

    builders = [
        ("Mars-Grid-118 (31.0 KB INT8, S^2+Green's)", lambda: MarsGrid36EquivNet(env.n_sub, sub_ids, extractor.sub_zone, n_zones=4, H=16, K1=3, K2=3)),
        ("Std-GNN-118   (30.4 KB INT8, LN +Green's)", lambda: StandardGnn36GreenNet(env.n_sub, sub_ids, extractor.sub_zone, n_zones=4, d=32)),
        ("Plain-MLP-118 (74.3 KB INT8, No Graph)",    lambda: PlainMlp118Net(env.n_sub, len(actions))),
    ]
    for nm, fn in builders:
        s32s, s8s, sws, mss = [], [], [], []
        for sd in [101, 202, 303]:
            torch.manual_seed(sd)
            m = fn()
            opt = torch.optim.AdamW(m.parameters(), lr=2.5e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=55, eta_min=1e-4)
            m.train()
            for _ in range(55):
                perm = torch.randperm(len(tr_nf))
                for i in range(0, len(tr_nf), 32):
                    idx = perm[i : i + 32]
                    lg, pr, _ = m(t_nf[idx], t_ops[idx], t_ph[idx])
                    loss = -(soft_t[idx] * F.log_softmax(lg, dim=-1)).sum(dim=-1).mean() + 2.0 * F.mse_loss(pr, t_best[idx])
                    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
                sched.step()
            m.eval()
            s32, ms32, sw32 = eval_118_guarded(env_name, actions, extractor, "neural", m, test_seeds, top_k=8)
            s8, _, _ = eval_118_guarded(env_name, actions, extractor, "neural", clone_q(m, 8), test_seeds, top_k=8)
            s32s.append(s32); s8s.append(s8); sws.append(sw32); mss.append(ms32)
        print(f"  {nm:<44}: FP32={np.mean(s32s):5.1f}+/-{np.std(s32s):4.1f} | INT8={np.mean(s8s):5.1f}+/-{np.std(s8s):4.1f} | sw={np.mean(sws):.1f} | {np.mean(mss):4.1f} ms")
    print(f"  Done in {time.perf_counter()-t0:.1f}s")
    print("=" * 108)


if __name__ == "__main__":
    main()
