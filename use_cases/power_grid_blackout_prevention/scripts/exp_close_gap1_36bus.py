#!/usr/bin/env python3
"""
Closing Gap 1 on RTE 36-Substation Regional Grid (l2rpn_neurips_2020_track1):
  5 Independent Training Seeds (101, 202, 303, 404, 505) x 12 Unseen Winter Episodes
  (= 60 Winter rollouts per model!) comparing matched ~25-31K parameter models:
    1. Mars-Grid-36-Equiv (24.8K params: S^2 LLG + Live 36x36 Green's + Per-Sub Head)
    2. Std-GNN-36-Equiv   (25.2K params: LayerNorm GNN + 1-hop Adj + Per-Sub Head)
    3. Plain-MLP-36       (31.3K params: Flattened telemetry + LayerNorm)
  Trained STRICTLY on Summer (August), tested ZERO-SHOT on Winter (February) across
  FP32, INT8, and INT4 + Top-8 safety verification, reporting Mean +/- Std!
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
from exp_ablation_14bus import StandardGnnLayer
from exp_36bus_scale import GenericGridExtractor, PlainMlp36Net, clone_q, score_bank, eval_36
from exp_36bus_v2 import MarsGrid36EquivNet, build_curated_36bus_with_subs


class StandardGnn36EquivNet(nn.Module):
    """Fair matched ~25K-param Standard LayerNorm GNN with identical Per-Substation Equivariant Head."""

    def __init__(self, n_sub: int, action_sub_ids: np.ndarray, sub_zones: np.ndarray, n_zones: int = 4, d: int = 34):
        super().__init__()
        self.n_sub = n_sub
        self.n_actions = len(action_sub_ids)
        self.n_zones = n_zones
        self.d = d
        self.register_buffer("sub_zone", torch.tensor(sub_zones, dtype=torch.long))
        act_safe = np.where(action_sub_ids >= 0, action_sub_ids, n_sub)
        self.register_buffer("act_sub", torch.tensor(act_safe, dtype=torch.long))

        self.sub_emb = nn.Parameter(torch.randn(n_sub, d) * 0.1)
        self.feat_emb = nn.Linear(14, d)
        self.stage0 = StandardGnnLayer(d)
        self.stage1 = StandardGnnLayer(d)

        self.pol_dim = 28
        self.sub_pol = nn.Linear(3 * d + 6, self.pol_dim)
        self.act_emb = nn.Parameter(torch.randn(self.n_actions, self.pol_dim) * 0.15)
        self.act_bias = nn.Parameter(torch.zeros(self.n_actions))
        self.val_head = nn.Sequential(nn.Linear((n_zones + 1) * d + 6, 20), nn.SiLU(), nn.Linear(20, 1))

    def forward(self, nf, ops, ph):
        B, N, _ = nf.shape
        x = self.feat_emb(nf) + self.sub_emb[None]
        A_norm = ops[:, 1]
        A_hot = ops[:, 6] + ops[:, 7]
        for _ in range(3):
            x = self.stage0(x, A_norm, A_hot)
        for _ in range(3):
            x = self.stage1(x, A_norm, A_hot)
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


def train_36(mdl, X_nf, X_ops, X_ph, Y_rho, seed, epochs=80):
    torch.manual_seed(seed)
    t_nf, t_ops, t_ph, t_rho = torch.from_numpy(X_nf), torch.from_numpy(X_ops), torch.from_numpy(X_ph), torch.from_numpy(Y_rho)
    t_best = t_rho.min(dim=-1).values
    soft_t = F.softmax(-(t_rho - t_best[:, None]) / 0.03, dim=-1)
    opt = torch.optim.AdamW(mdl.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    mdl.train()
    for _ in range(epochs):
        perm = torch.randperm(len(X_nf))
        for i in range(0, len(X_nf), 32):
            idx = perm[i : i + 32]
            lg, pr, _ = mdl(t_nf[idx], t_ops[idx], t_ph[idx])
            loss = -(soft_t[idx] * F.log_softmax(lg, dim=-1)).sum(dim=-1).mean() + 2.0 * F.mse_loss(pr, t_best[idx])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            opt.step()
        sched.step()
    mdl.eval()
    return mdl


def fmt_ms(arr):
    return f"{np.mean(arr):5.1f} +/- {np.std(arr):4.1f}"


def main():
    torch.set_num_threads(6)
    env_name = "l2rpn_neurips_2020_track1"
    env = grid2op.make(env_name, test=True, backend=LightSimBackend())
    ext = GenericGridExtractor(env)
    actions, sub_ids = build_curated_36bus_with_subs(env, max_per_sub=8, seed=2026)

    # Harvest Summer emergencies once
    t0 = time.perf_counter()
    X_nf, X_ops, X_ph, Y_rho = [], [], [], []
    for sd in range(100, 114):
        obs = env.reset(seed=sd, options={"time serie id": 0})
        done, step = False, 0
        while not done and step < 864:
            rec = reconnect_action_if_possible(env, obs)
            if rec is not None:
                obs, _, done, _ = env.step(rec); step += 1; continue
            if float(obs.rho.max()) >= 0.86:
                nf, ops, ph = ext.extract(obs)
                rhos = score_bank(obs, actions)
                X_nf.append(nf); X_ops.append(ops); X_ph.append(ph); Y_rho.append(rhos)
                act = actions[int(np.argmin(rhos))]
            else:
                act = actions[0]
            obs, _, done, _ = env.step(act); step += 1
    X_nf, X_ops, X_ph, Y_rho = np.stack(X_nf), np.stack(X_ops), np.stack(X_ph), np.stack(Y_rho)
    print("=" * 102)
    print(f"CLOSING GAP 1 ON 36-BUS: 5 SEEDS x 12 UNSEEN WINTER EPISODES (= 60 ROLLOUTS / MODEL)")
    print(f"  Harvested {len(X_nf)} SUMMER states in {time.perf_counter()-t0:.1f}s | Action bank = {len(actions)}/66,810")
    print("=" * 102)

    builders = {
        "Mars-Grid-36-Equiv": lambda: MarsGrid36EquivNet(env.n_sub, sub_ids, ext.sub_zone, n_zones=4, H=16, K1=3, K2=3),
        "Std-GNN-36-Equiv":   lambda: StandardGnn36EquivNet(env.n_sub, sub_ids, ext.sub_zone, n_zones=4, d=34),
        "Plain-MLP-36":       lambda: PlainMlp36Net(env.n_sub, len(actions)),
    }
    for nm, fn in builders.items():
        p = sum(x.numel() for x in fn().parameters())
        print(f"  {nm:<20}: {p:,} params ({p*2/1024:.1f} KB Q1.15 / {p/1024:.1f} KB INT8 / {p/2048:.1f} KB INT4)")

    winter_cases = [(1, sd) for sd in range(42, 54)]  # 12 unseen Winter episodes!
    dn_avg, _, _, _, _ = eval_36(env_name, actions, ext, "donothing", None, winter_cases, max_steps=864)
    bf_avg, _, bf_ms, _, _ = eval_36(env_name, actions, ext, "curated_bf", None, winter_cases, max_steps=864)
    print(f"\n[12-Ep Winter Baselines] DoNothing = {dn_avg:.1f}/864 | Curated AC BF (147 sims, {bf_ms:.1f} ms) = {bf_avg:.1f}/864")

    seeds = [101, 202, 303, 404, 505]
    print("\n--- 5-Seed Zero-Shot Winter Results (Mean +/- Std across 5 seeds, each avg over 12 Winter episodes) ---")
    for nm, fn in builders.items():
        f32_s, i8_s, i4_s, ms_list = [], [], [], []
        for sd in seeds:
            m = train_36(fn(), X_nf, X_ops, X_ph, Y_rho, seed=sd, epochs=80)
            a32, _, ms32, _, _ = eval_36(env_name, actions, ext, "neural_topk", m, winter_cases, max_steps=864, top_k=8)
            a8, _, _, _, _ = eval_36(env_name, actions, ext, "neural_topk", clone_q(m, 8), winter_cases, max_steps=864, top_k=8)
            a4, _, _, _, _ = eval_36(env_name, actions, ext, "neural_topk", clone_q(m, 4), winter_cases, max_steps=864, top_k=8)
            f32_s.append(a32); i8_s.append(a8); i4_s.append(a4); ms_list.append(ms32)
        print(
            f"  {nm:<20} | Top-8 Safe ({np.mean(ms_list):4.1f} ms): "
            f"FP32 = {fmt_ms(f32_s)} | INT8 = {fmt_ms(i8_s)} | INT4 = {fmt_ms(i4_s)}"
        )
        print(f"    per-seed FP32={[round(x,1) for x in f32_s]} | INT8={[round(x,1) for x in i8_s]} | INT4={[round(x,1) for x in i4_s]}")
    print("=" * 102)


if __name__ == "__main__":
    main()
