#!/usr/bin/env python3
"""
Follow-Up Ablation for the 36-Substation Zero-Shot Winter Benchmark.

Isolates four factors that differed between MarsGrid36EquivNet and StandardGnn36GreenNet
in exp_close_w2_36bus_multiseason.py:
  1. Live Green's attention bias (`ops`) — tested via blanking ops=0 at eval AND training with ops=0.
  2. Regional V-cycle + hot-node pooling (`nf[:,:,2] > 0.85`).
  3. Channel width (`D = 48` vs `d = 32`).
  4. S^2 Cayley-Mobius spinor dynamics vs LayerNorm GNN.

Evaluates 3 seeds (seeded strictly BEFORE model initialization) in parallel across CPU cores on:
  - Offline held-out February states (n = 260)
  - 12 original February live episodes (seeds 42..53)
  - 12 brand-new unseen February live episodes (seeds 1042..1053)
Alongside DoNothing and Curated 147-Action AC Brute Force (~0.10 s/step).
"""

import concurrent.futures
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

from exp_36bus_scale import GenericGridExtractor, clone_q, eval_36
from exp_36bus_v2 import MarsGrid36EquivNet
from exp_close_w1_2x2_14bus import StdGnn14GreenLayer
from exp_close_w2_36bus_multiseason import (
    StandardGnn36GreenNet,
    build_action_specs,
    instantiate_actions,
    harvest_env_states,
)
from exp_ablation_14bus import eval_metrics


class MarsGrid36NoVCycleNet(MarsGrid36EquivNet):
    """Mars-Grid-36 with _vcycle / hot-node pooling completely bypassed (keeps S^2, D=48, ops)."""
    def forward(self, nf, ops, ph):
        B, N, _ = nf.shape
        e = (self.feat_emb(nf) + self.sub_emb[None]).reshape(B, N, self.H, 3)
        S0 = e * torch.rsqrt((e * e).sum(dim=-1, keepdim=True) + 1e-8)
        S = S0
        for _ in range(self.K1):
            S = self.stage0(S, S0, ops)
        for _ in range(self.K2):
            S = self.stage1(S, S0, ops)

        Sf = S.reshape(B, N, self.D)
        M_glb = Sf.mean(dim=1)
        z_feats = []
        for z in range(self.n_zones):
            zm = (self.sub_zone == z).float()
            zm = zm / zm.sum().clamp(min=1.0)
            z_feats.append(torch.einsum("n,bnd->bd", zm, Sf))
        Z_stack = torch.stack(z_feats, dim=1)
        M_own = Z_stack[:, self.sub_zone]
        Sf_ext = torch.cat([Sf, M_glb[:, None, :]], dim=1)
        M_own_ext = torch.cat([M_own, M_glb[:, None, :]], dim=1)
        M_glb_ext = M_glb[:, None, :].expand(B, N + 1, self.D)
        ph_ext = ph[:, None, :].expand(B, N + 1, ph.shape[-1])
        sub_h = F.silu(self.sub_pol(torch.cat([Sf_ext, M_own_ext, M_glb_ext, ph_ext], dim=-1)))
        act_ctx = sub_h[:, self.act_sub]
        logits = (act_ctx * self.act_emb[None]).sum(dim=-1) + self.act_bias[None]
        val = F.softplus(self.val_head(torch.cat(z_feats + [M_glb, ph], dim=-1))).squeeze(-1)
        return logits, val, S


class StandardGnn36MatchedVCycleNet(nn.Module):
    """
    Fair LayerNorm GNN matched to Mars-Grid-36's width (d=48) AND given an identical
    4-zone + hot-node-pooling (`nf[:,:,2] > 0.85`) + global V-cycle residual block.
    """
    def __init__(self, n_sub: int, action_sub_ids: np.ndarray, sub_zones: np.ndarray, n_zones: int = 4, d: int = 48):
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
        self.vc_proj = nn.Linear(3 * d, d)
        self.vc_ln = nn.LayerNorm(d)

        self.pol_dim = 28
        self.sub_pol = nn.Linear(3 * d + 6, self.pol_dim)
        self.act_emb = nn.Parameter(torch.randn(self.n_actions, self.pol_dim) * 0.15)
        self.act_bias = nn.Parameter(torch.zeros(self.n_actions))
        self.val_head = nn.Sequential(nn.Linear((n_zones + 1) * d + 6, 20), nn.SiLU(), nn.Linear(20, 1))

    def _vcycle_ln(self, x, hot_mask):
        zs = []
        for z in range(self.n_zones):
            zm = (self.sub_zone == z).float()
            zm = zm / zm.sum().clamp(min=1.0)
            zs.append(torch.einsum("n,bnd->bd", zm, x))
        M_own = torch.stack(zs, dim=1)[:, self.sub_zone]
        M_glb = x.mean(dim=1, keepdim=True).expand_as(x)
        hw = hot_mask / hot_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        M_hot = torch.einsum("bn,bnd->bd", hw, x)[:, None].expand_as(x)
        upd = F.silu(self.vc_proj(torch.cat([M_own, M_hot, M_glb], dim=-1)))
        return self.vc_ln(x + upd)

    def forward(self, nf, ops, ph):
        B, N, _ = nf.shape
        x = self.feat_emb(nf) + self.sub_emb[None]
        for _ in range(3):
            x = self.stage0(x, ops)
        x = self._vcycle_ln(x, (nf[:, :, 2] > 0.85).float())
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


class ZeroOpsWrapper(nn.Module):
    def __init__(self, inner: nn.Module):
        super().__init__()
        self.inner = inner

    def forward(self, nf, ops, ph):
        return self.inner(nf, torch.zeros_like(ops), ph)


def build_model_by_key(key, n_sub, sub_ids, sub_zone):
    if key in ("mars_full", "mars_train_zero"):
        return MarsGrid36EquivNet(n_sub, sub_ids, sub_zone, n_zones=4, H=16, K1=3, K2=3)
    if key == "mars_no_vc":
        return MarsGrid36NoVCycleNet(n_sub, sub_ids, sub_zone, n_zones=4, H=16, K1=3, K2=3)
    if key == "gnn_matched_vc":
        return StandardGnn36MatchedVCycleNet(n_sub, sub_ids, sub_zone, n_zones=4, d=48)
    if key == "gnn_orig":
        return StandardGnn36GreenNet(n_sub, sub_ids, sub_zone, n_zones=4, d=32)
    raise ValueError(key)


def run_one_seed(job):
    key, sd, cache_path, train_zero, check_blank = job
    t0 = time.perf_counter()
    torch.set_num_threads(1)
    env_name = "l2rpn_neurips_2020_track1"
    env = grid2op.make(env_name, test=True, backend=LightSimBackend())
    extractor = GenericGridExtractor(env)
    specs, sub_ids = build_action_specs(env, max_per_sub=8, seed=2026)
    actions = instantiate_actions(env, specs)
    d = np.load(cache_path)
    tr_nf, tr_ops, tr_ph, tr_rho = d["tr_nf"], d["tr_ops"], d["tr_ph"], d["tr_rho"]
    va_nf, va_ops, va_ph, va_rho = d["va_nf"], d["va_ops"], d["va_ph"], d["va_rho"]

    t_nf = torch.from_numpy(tr_nf)
    t_ops = torch.zeros_like(torch.from_numpy(tr_ops)) if train_zero else torch.from_numpy(tr_ops)
    t_ph = torch.from_numpy(tr_ph)
    t_rho = torch.from_numpy(tr_rho)
    t_best = t_rho.min(dim=-1).values
    soft_t = F.softmax(-(t_rho - t_best[:, None]) / 0.03, dim=-1)

    torch.manual_seed(sd)
    np.random.seed(sd)
    mdl = build_model_by_key(key, env.n_sub, sub_ids, extractor.sub_zone)
    n_params = sum(p.numel() for p in mdl.parameters())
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

    orig_winter = [(1, s) for s in range(42, 54)]
    fresh_winter = [(1, s) for s in range(1042, 1054)]
    va_ops_eval = np.zeros_like(va_ops) if train_zero else va_ops
    r_off = eval_metrics(mdl, va_nf, va_ops_eval, va_ph, va_rho)
    m8 = clone_q(mdl, 8)
    eval_m = ZeroOpsWrapper(m8) if train_zero else m8
    ao, _, _, _, _ = eval_36(env_name, actions, extractor, "neural_topk", eval_m, orig_winter, max_steps=864, top_k=8)
    af, _, _, _, _ = eval_36(env_name, actions, extractor, "neural_topk", eval_m, fresh_winter, max_steps=864, top_k=8)

    res = {
        "key": key, "seed": sd, "n_params": n_params,
        "off_t5": r_off[1], "off_reg": r_off[3], "orig": ao, "fresh": af,
        "elapsed": time.perf_counter() - t0,
    }
    if check_blank:
        rb = eval_metrics(mdl, va_nf, np.zeros_like(va_ops), va_ph, va_rho)
        bo, _, _, _, _ = eval_36(env_name, actions, extractor, "neural_topk", ZeroOpsWrapper(m8), orig_winter, max_steps=864, top_k=8)
        bf, _, _, _, _ = eval_36(env_name, actions, extractor, "neural_topk", ZeroOpsWrapper(m8), fresh_winter, max_steps=864, top_k=8)
        res["blank_t5"] = rb[1]; res["blank_orig"] = bo; res["blank_fresh"] = bf
    return res


def find_or_harvest_cache():
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(here, "cache_36bus_multiseason.npz"),
        os.path.abspath(os.path.join(here, "..", "..", "..", "grid_demo", "cache_36bus_multiseason.npz")),
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    env = grid2op.make("l2rpn_neurips_2020_track1", test=True, backend=LightSimBackend())
    extractor = GenericGridExtractor(env)
    specs, _ = build_action_specs(env, max_per_sub=8, seed=2026)
    a_nf, a_ops, a_ph, a_rho = harvest_env_states("l2rpn_neurips_2020_track1", specs, extractor, [0], list(range(100, 124)), 864, 0.84, 28, 101, 700)
    b_nf, b_ops, b_ph, b_rho = harvest_env_states("l2rpn_icaps_2021", specs, extractor, [0, 1], list(range(100, 120)), 287, 0.82, 20, 202, 450)
    c_nf, c_ops, c_ph, c_rho = harvest_env_states("l2rpn_wcci_2020", specs, extractor, [0], list(range(100, 110)), 2878, 0.84, 22, 303, 700)
    va_nf, va_ops, va_ph, va_rho = harvest_env_states("l2rpn_neurips_2020_track1", specs, extractor, [1], list(range(500, 516)), 864, 0.86, 0, 999, 260)
    out_p = candidates[0]
    np.savez(out_p, tr_nf=np.concatenate([a_nf, b_nf, c_nf]), tr_ops=np.concatenate([a_ops, b_ops, c_ops]),
             tr_ph=np.concatenate([a_ph, b_ph, c_ph]), tr_rho=np.concatenate([a_rho, b_rho, c_rho]),
             va_nf=va_nf, va_ops=va_ops, va_ph=va_ph, va_rho=va_rho)
    return out_p


def fmt(arr):
    return f"{np.mean(arr):5.1f} +/- {np.std(arr):4.1f}"


def main():
    t0 = time.perf_counter()
    cache_path = find_or_harvest_cache()
    env_name = "l2rpn_neurips_2020_track1"
    env = grid2op.make(env_name, test=True, backend=LightSimBackend())
    extractor = GenericGridExtractor(env)
    specs, _ = build_action_specs(env, max_per_sub=8, seed=2026)
    actions = instantiate_actions(env, specs)
    orig_winter = [(1, s) for s in range(42, 54)]
    fresh_winter = [(1, s) for s in range(1042, 1054)]

    dn_o, _, _, _, _ = eval_36(env_name, actions, extractor, "donothing", None, orig_winter, max_steps=864)
    bf_o, _, bf_ms_o, _, _ = eval_36(env_name, actions, extractor, "curated_bf", None, orig_winter, max_steps=864)
    dn_f, _, _, _, _ = eval_36(env_name, actions, extractor, "donothing", None, fresh_winter, max_steps=864)
    bf_f, _, bf_ms_f, _, _ = eval_36(env_name, actions, extractor, "curated_bf", None, fresh_winter, max_steps=864)

    print("=" * 116, flush=True)
    print("FOLLOW-UP ABLATION: 36-BUS WINTER CONTROLS (3 seeds, seeded BEFORE init, Top-8 Safe, INT8)", flush=True)
    print(f"  Orig  12 Winter Eps (42..53)    : DoNothing = {dn_o:5.1f} | Curated AC BF ({len(actions)} sims, {bf_ms_o:.1f} ms) = {bf_o:5.1f}", flush=True)
    print(f"  Fresh 12 Winter Eps (1042..1053): DoNothing = {dn_f:5.1f} | Curated AC BF ({len(actions)} sims, {bf_ms_f:.1f} ms) = {bf_f:5.1f}", flush=True)
    print("=" * 116, flush=True)

    configs = [
        ("mars_full",       "Mars-Grid-36 (Full: S^2+VC+ops)",          False, True),
        ("mars_train_zero", "Mars-Grid-36 (Trained with ops=0)",        True,  False),
        ("mars_no_vc",      "Mars-Grid-36 (No V-Cycle / No Hot-Pool)",  False, False),
        ("gnn_matched_vc",  "Std-GNN-36 (Matched d=48 + VC + HotPool)", False, True),
        ("gnn_orig",        "Std-GNN-36 (Orig d=32, No VC)",            False, False),
    ]
    seeds = [101, 202, 303]
    jobs = [(k, sd, cache_path, tz, cb) for (k, _, tz, cb) in configs for sd in seeds]
    by_key = {k: [] for k, _, _, _ in configs}
    with concurrent.futures.ProcessPoolExecutor(max_workers=5) as ex:
        for res in ex.map(run_one_seed, jobs):
            by_key[res["key"]].append(res)
            b_str = f" | blankOrig={res['blank_orig']:.1f} blankFresh={res['blank_fresh']:.1f}" if "blank_orig" in res else ""
            print(f"  [done {res['elapsed']:5.1f}s] {res['key']:<16} sd={res['seed']} | T5={res['off_t5']:4.1f}% | Orig={res['orig']:5.1f} Fresh={res['fresh']:5.1f}{b_str}", flush=True)

    print("-" * 116, flush=True)
    for k, label, _, cb in configs:
        rs = by_key[k]
        np_c = rs[0]["n_params"]
        print(
            f"  {label:<41} ({np_c/1024:4.1f} KB) | Off T5={fmt([r['off_t5'] for r in rs])}% Reg={np.mean([r['off_reg'] for r in rs]):.3f} "
            f"| Orig12={fmt([r['orig'] for r in rs])} | Fresh12={fmt([r['fresh'] for r in rs])}",
            flush=True,
        )
        if cb:
            print(
                f"    -> SAME trained weights w/ BLANK ops=0              | Off T5={fmt([r['blank_t5'] for r in rs])}%           "
                f"| Orig12={fmt([r['blank_orig'] for r in rs])} | Fresh12={fmt([r['blank_fresh'] for r in rs])}",
                flush=True,
            )
    print(f"\n  Done in {time.perf_counter()-t0:.1f}s", flush=True)
    print("=" * 116, flush=True)


if __name__ == "__main__":
    main()
