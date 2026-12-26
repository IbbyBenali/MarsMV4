#!/usr/bin/env python3
"""
Closing Weakness #2: Multi-Season 36-Substation Grid Scaling (Zero-Download Reproducible Suite).

Harvests ~1,600-2,200 diverse Spring (April) + Summer (August) 36-bus emergencies across
THREE built-in RTE France 36-substation environments with identical topology & sub_info:
  - l2rpn_neurips_2020_track1 (Scenario_august_dummy, 864 steps + N-1 line-cut probing)
  - l2rpn_icaps_2021          (Scenario_april_17_wk1 + Scenario_august_21_wk1)
  - l2rpn_wcci_2020           (Scenario_april_000, 2,878 steps = 10 Spring days + N-1 probing)
STRICTLY ZERO Winter (February) states are ever seen during training!

Evaluates across 5 independent training seeds (101, 202, 303, 404, 505):
  1. Offline Zero-Shot Winter Held-Out Accuracy (Top-1, Top-5, SaveRate, Regret on February states)
  2. Live Zero-Shot Winter Rollouts (5 seeds x 12 unseen February episodes = 60 rollouts/model)
Comparing:
  - Mars-Grid-36-Equiv (S^2 LLG + Live Green's, 24.2 KB INT8)
  - Std-GNN-36-Green   (LayerNorm + EXACT SAME 8 Live Green's ops, ~25 KB INT8)
  - Std-GNN-36-1Hop    (LayerNorm + 1-Hop A_live, 24.1 KB INT8)
  - Plain-MLP-36       (LayerNorm, 30.6 KB INT8)
"""

import copy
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
from exp_36bus_scale import GenericGridExtractor, PlainMlp36Net, clone_q, score_bank, eval_36
from exp_36bus_v2 import MarsGrid36EquivNet, build_curated_36bus_with_subs
from exp_close_gap1_36bus import StandardGnn36EquivNet
from exp_close_w1_2x2_14bus import StdGnn14GreenLayer
from exp_ablation_14bus import eval_metrics


class StandardGnn36GreenNet(nn.Module):
    """Fair Standard GNN (LayerNorm) given the EXACT SAME 8 Live Green's ops on 36-bus (~25K params)."""
    def __init__(self, n_sub: int, action_sub_ids: np.ndarray, sub_zones: np.ndarray, n_zones: int = 4, d: int = 32):
        super().__init__()
        self.n_sub = n_sub
        self.n_actions = len(action_sub_ids)
        self.d = d
        self.n_zones = n_zones
        self.register_buffer("sub_zone", torch.tensor(sub_zones, dtype=torch.long))
        act_safe = np.where(action_sub_ids >= 0, action_sub_ids, n_sub)
        self.register_buffer("act_sub", torch.tensor(act_safe, dtype=torch.long))

        self.sub_emb = nn.Parameter(torch.randn(n_sub, d) * 0.1)
        self.feat_emb = nn.Linear(14, d)
        self.stage0 = StdGnn14GreenLayer(d, n_ops=8)
        self.stage1 = StdGnn14GreenLayer(d, n_ops=8)

        self.pol_dim = 28
        self.sub_pol = nn.Linear(3 * d + 6, self.pol_dim)
        self.act_emb = nn.Parameter(torch.randn(self.n_actions, self.pol_dim) * 0.15)
        self.act_bias = nn.Parameter(torch.zeros(self.n_actions))
        self.val_head = nn.Sequential(nn.Linear((n_zones + 1) * d + 6, 20), nn.SiLU(), nn.Linear(20, 1))

    def forward(self, nf, ops, ph):
        B, N, _ = nf.shape
        x = self.feat_emb(nf) + self.sub_emb[None]
        for _ in range(3):
            x = self.stage0(x, ops)
        for _ in range(3):
            x = self.stage1(x, ops)
        M_glb = x.mean(dim=1)
        z_feats = []
        for z in range(self.n_zones):
            zm = (self.sub_zone == z).float()
            zm = zm / zm.sum().clamp(min=1.0)
            z_feats.append(torch.einsum("n,bnd->bd", zm, x))
        M_own = torch.stack(z_feats, dim=1)[:, self.sub_zone]
        x_ext = torch.cat([x, M_glb[:, None, :]], dim=1)
        M_own_ext = torch.cat([M_own, M_glb[:, None, :]], dim=1)
        M_glb_ext = M_glb[:, None, :].expand(B, N + 1, self.d)
        ph_ext = ph[:, None, :].expand(B, N + 1, ph.shape[-1])
        sub_h = F.silu(self.sub_pol(torch.cat([x_ext, M_own_ext, M_glb_ext, ph_ext], dim=-1)))
        logits = (sub_h[:, self.act_sub] * self.act_emb[None]).sum(dim=-1) + self.act_bias[None]
        val = F.softplus(self.val_head(torch.cat(z_feats + [M_glb, ph], dim=-1))).squeeze(-1)
        return logits, val, x


def build_action_specs(env, max_per_sub: int = 8, seed: int = 2026):
    """Returns raw (sub_id, bus_vec) specs so identical actions can be instantiated in any 36-bus env."""
    rng = np.random.default_rng(seed)
    obs0 = env.reset(seed=seed, options={"time serie id": 0})
    specs = [None]  # DoNothing
    sub_ids = [-1]
    for s in range(env.n_sub):
        n_el = int(env.sub_info[s])
        if n_el < 4:
            continue
        specs.append((s, np.ones(n_el, dtype=int)))
        sub_ids.append(s)
        seen = set()
        added, trials = 0, 0
        while added < max_per_sub and trials < 80:
            trials += 1
            vec = np.ones(n_el, dtype=int)
            k_two = int(rng.integers(2, max(3, n_el - 1)))
            pos = rng.choice(np.arange(1, n_el), size=min(k_two, n_el - 1), replace=False)
            vec[pos] = 2
            key = tuple(vec.tolist())
            if key in seen:
                continue
            seen.add(key)
            cand = env.action_space({"set_bus": {"substations_id": [(s, vec)]}})
            so, _, sd, si = obs0.simulate(cand)
            if not sd and not si.get("exception") and float(so.rho.max()) < 1.30:
                specs.append((s, vec))
                sub_ids.append(s)
                added += 1
    return specs, np.array(sub_ids, dtype=np.int64)


def instantiate_actions(env, specs):
    acts = []
    for sp in specs:
        if sp is None:
            acts.append(env.action_space())
        else:
            s, vec = sp
            acts.append(env.action_space({"set_bus": {"substations_id": [(s, vec)]}}))
    return acts


def harvest_env_states(env_name, specs, extractor, cids, seeds, max_steps,
                       rho_trig=0.84, n1_probe_every=0, rng_seed=42, max_collect=800):
    rng = np.random.default_rng(rng_seed)
    env = grid2op.make(env_name, test=True, backend=LightSimBackend())
    actions = instantiate_actions(env, specs)
    X_nf, X_ops, X_ph, Y_rho = [], [], [], []
    for cid in cids:
        for sd in seeds:
            if len(X_nf) >= max_collect:
                break
            obs = env.reset(seed=sd, options={"time serie id": cid})
            done, step = False, 0
            while not done and step < max_steps and len(X_nf) < max_collect:
                rec = reconnect_action_if_possible(env, obs)
                if rec is not None:
                    obs, _, done, _ = env.step(rec)
                    step += 1
                    continue
                if float(obs.rho.max()) >= rho_trig:
                    nf, ops, ph = extractor.extract(obs)
                    rhos = score_bank(obs, actions)
                    X_nf.append(nf); X_ops.append(ops); X_ph.append(ph); Y_rho.append(rhos)
                    act = actions[int(np.argmin(rhos))]
                elif n1_probe_every > 0 and (step % n1_probe_every == 0) and step > 4:
                    # Synthetic N-1 line contingency probe (disconnect a top-12 loaded line to force realistic stress!)
                    top_lines = np.argsort(obs.rho)[::-1][:12]
                    cand_l = int(rng.choice(top_lines))
                    if obs.line_status[cand_l]:
                        act = env.action_space({"set_line_status": [(cand_l, -1)]})
                    else:
                        act = actions[0]
                else:
                    act = actions[0]
                obs, _, done, _ = env.step(act)
                step += 1
    return np.stack(X_nf), np.stack(X_ops), np.stack(X_ph), np.stack(Y_rho)


def fmt(arr):
    return f"{np.mean(arr):5.1f} +/- {np.std(arr):4.1f}"


def main():
    t0 = time.perf_counter()
    torch.set_num_threads(4)
    env_name = "l2rpn_neurips_2020_track1"
    env = grid2op.make(env_name, test=True, backend=LightSimBackend())
    extractor = GenericGridExtractor(env)
    specs, sub_ids = build_action_specs(env, max_per_sub=8, seed=2026)
    actions = instantiate_actions(env, specs)

    cache_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache_36bus_multiseason.npz")
    if os.path.exists(cache_path):
        d = np.load(cache_path)
        tr_nf, tr_ops, tr_ph, tr_rho = d["tr_nf"], d["tr_ops"], d["tr_ph"], d["tr_rho"]
        va_nf, va_ops, va_ph, va_rho = d["va_nf"], d["va_ops"], d["va_ph"], d["va_rho"]
        print(f"[Cache] Loaded {len(tr_nf)} Spring+Summer train | {len(va_nf)} Winter held-out states")
    else:
        print("[Harvest] Building multi-season Spring (April) + Summer (August) 36-bus dataset (ZERO February data)...")
        # 1. track1 August (natural opponent + N-1 probes)
        a_nf, a_ops, a_ph, a_rho = harvest_env_states(
            "l2rpn_neurips_2020_track1", specs, extractor, cids=[0], seeds=list(range(100, 124)),
            max_steps=864, rho_trig=0.84, n1_probe_every=28, rng_seed=101, max_collect=700,
        )
        print(f"  track1 August : {len(a_nf)} states ({time.perf_counter()-t0:.1f}s)")
        # 2. icaps_2021 April + August (with opponent)
        b_nf, b_ops, b_ph, b_rho = harvest_env_states(
            "l2rpn_icaps_2021", specs, extractor, cids=[0, 1], seeds=list(range(100, 120)),
            max_steps=287, rho_trig=0.82, n1_probe_every=20, rng_seed=202, max_collect=450,
        )
        print(f"  icaps Apr+Aug : {len(b_nf)} states ({time.perf_counter()-t0:.1f}s)")
        # 3. wcci_2020 April (2,878 steps = 10 Spring days, N-1 contingency probing)
        c_nf, c_ops, c_ph, c_rho = harvest_env_states(
            "l2rpn_wcci_2020", specs, extractor, cids=[0], seeds=list(range(100, 110)),
            max_steps=2878, rho_trig=0.84, n1_probe_every=22, rng_seed=303, max_collect=700,
        )
        print(f"  wcci April    : {len(c_nf)} states ({time.perf_counter()-t0:.1f}s)")

        tr_nf = np.concatenate([a_nf, b_nf, c_nf], axis=0)
        tr_ops = np.concatenate([a_ops, b_ops, c_ops], axis=0)
        tr_ph = np.concatenate([a_ph, b_ph, c_ph], axis=0)
        tr_rho = np.concatenate([a_rho, b_rho, c_rho], axis=0)

        # Strictly held-out ZERO-SHOT Winter offline val states (February, seeds 500..515, never used in live test seeds 42..53!)
        va_nf, va_ops, va_ph, va_rho = harvest_env_states(
            "l2rpn_neurips_2020_track1", specs, extractor, cids=[1], seeds=list(range(500, 516)),
            max_steps=864, rho_trig=0.86, n1_probe_every=0, rng_seed=999, max_collect=260,
        )
        np.savez(cache_path, tr_nf=tr_nf, tr_ops=tr_ops, tr_ph=tr_ph, tr_rho=tr_rho,
                 va_nf=va_nf, va_ops=va_ops, va_ph=va_ph, va_rho=va_rho)
        print(f"[Harvest] Cached {len(tr_nf)} Spring+Summer train | {len(va_nf)} Winter val in {time.perf_counter()-t0:.1f}s")

    print("=" * 110)
    print(f"CLOSING WEAKNESS #2: MULTI-SEASON 36-BUS SCALING ({len(tr_nf)} Spring+Summer Train -> Zero-Shot Winter Test)")
    builders = [
        ("Mars-Grid-36 (S^2 + Green's)", lambda: MarsGrid36EquivNet(env.n_sub, sub_ids, extractor.sub_zone, n_zones=4, H=16, K1=3, K2=3)),
        ("Std-GNN-36   (LN  + Green's)", lambda: StandardGnn36GreenNet(env.n_sub, sub_ids, extractor.sub_zone, n_zones=4, d=32)),
        ("Std-GNN-36   (LN  + 1-Hop)",   lambda: StandardGnn36EquivNet(env.n_sub, sub_ids, extractor.sub_zone, n_zones=4, d=32)),
        ("Plain-MLP-36 (LN, No Graph)",  lambda: PlainMlp36Net(env.n_sub, len(actions))),
    ]
    for nm, fn in builders:
        np_c = sum(p.numel() for p in fn().parameters())
        print(f"  {nm:<32}: {np_c:6,} params ({np_c/1024:4.1f} KB INT8 / {np_c/2048:4.1f} KB INT4)")
    print("=" * 110)

    winter_cases = [(1, sd) for sd in range(42, 54)]  # 12 unseen Winter episodes x 5 seeds = 60 rollouts/model!
    dn_avg, _, _, _, _ = eval_36(env_name, actions, extractor, "donothing", None, winter_cases, max_steps=864)
    bf_avg, _, bf_ms, _, _ = eval_36(env_name, actions, extractor, "curated_bf", None, winter_cases, max_steps=864)
    print(f"[12-Ep Unseen Winter Baselines] DoNothing = {dn_avg:.1f}/864 | Curated AC BF ({len(actions)} sims, {bf_ms:.1f} ms) = {bf_avg:.1f}/864\n")

    t_nf, t_ops, t_ph, t_rho = torch.from_numpy(tr_nf), torch.from_numpy(tr_ops), torch.from_numpy(tr_ph), torch.from_numpy(tr_rho)
    t_best = t_rho.min(dim=-1).values
    soft_t = F.softmax(-(t_rho - t_best[:, None]) / 0.03, dim=-1)

    seeds = [101, 202, 303, 404, 505]
    for nm, fn in builders:
        off_t1, off_t5, off_reg = [], [], []
        live_f32, live_i8, live_i4 = [], [], []
        ms_list = []
        for sd in seeds:
            torch.manual_seed(sd)
            mdl = fn()
            opt = torch.optim.AdamW(mdl.parameters(), lr=2.5e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=90, eta_min=1e-4)
            mdl.train()
            for _ in range(90):
                perm = torch.randperm(len(tr_nf))
                for i in range(0, len(tr_nf), 64):
                    idx = perm[i : i + 64]
                    lg, pr, _ = mdl(t_nf[idx], t_ops[idx], t_ph[idx])
                    loss = -(soft_t[idx] * F.log_softmax(lg, dim=-1)).sum(dim=-1).mean() + 2.0 * F.mse_loss(pr, t_best[idx])
                    opt.zero_grad(); loss.backward()
                    torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                    opt.step()
                sched.step()
            mdl.eval()
            r_off = eval_metrics(mdl, va_nf, va_ops, va_ph, va_rho)
            off_t1.append(r_off[0]); off_t5.append(r_off[1]); off_reg.append(r_off[3])

            a32, _, ms32, _, _ = eval_36(env_name, actions, extractor, "neural_topk", mdl, winter_cases, max_steps=864, top_k=8)
            a8,  _, _,    _, _ = eval_36(env_name, actions, extractor, "neural_topk", clone_q(mdl, 8), winter_cases, max_steps=864, top_k=8)
            a4,  _, _,    _, _ = eval_36(env_name, actions, extractor, "neural_topk", clone_q(mdl, 4), winter_cases, max_steps=864, top_k=8)
            live_f32.append(a32); live_i8.append(a8); live_i4.append(a4); ms_list.append(ms32)

        print(f"  {nm:<32} (Top-8 Safe, {np.mean(ms_list):4.1f} ms):")
        print(f"    Offline Zero-Shot Winter: T1={fmt(off_t1)}% | T5={fmt(off_t5)}% | Regret={np.mean(off_reg):.4f}+/-{np.std(off_reg):.4f}")
        print(f"    Live 60-Ep Winter       : FP32={fmt(live_f32)} | INT8={fmt(live_i8)} | INT4={fmt(live_i4)}")
    print(f"\n  Done in {time.perf_counter()-t0:.1f}s")
    print("=" * 110)


if __name__ == "__main__":
    main()
