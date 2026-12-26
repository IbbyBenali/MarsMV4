#!/usr/bin/env python3
import os
"""
Closing Weakness #1 (2x2 Factorial Ablation on 14-Bus Unseen Line-12 Outage, n = 153 x 5 = 765 evals):
Isolates S^2 Spinor LLG dynamics vs. Live Graph-Laplacian Green's Operators cleanly!
  1. Mars-Grid-14-Equiv (S^2 LLG + Live Green's, 8 ops)     [22,848 params]
  2. Mars-Grid-14-1Hop  (S^2 LLG + 1-Hop A_live + thermal)  [22,720 params]
  3. Std-GNN-14-Green   (LayerNorm + EXACT SAME 8 Green's!) [23,836 params]
  4. Std-GNN-14-1Hop    (LayerNorm + 1-Hop A_live + thermal)[25,148 params]
Uses cached scripts/cache_14bus.npz (instant load, ~2 min total!).
"""

import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import grid2op
from lightsim2grid import LightSimBackend

from mars_grid_demo import GridFeatureExtractor, SpinorGridBlock, build_action_bank, cayley_rot_mat, s2_llg_step
from exp_ablation_14bus import clone_quantized, eval_metrics
from exp_close_gaps_14bus import MarsGrid14EquivNet, StandardGnn14EquivNet, train_fast


class MarsGrid14NoGreenNet(MarsGrid14EquivNet):
    """Cell (S^2 LLG + 1-Hop ONLY): drops A^2 and both live Green's inverses (keeps [I, A_norm, 3 thermal masks])."""
    def __init__(self, n_sub, action_sub_ids, sub_zones, H=16, K1=3, K2=3):
        super().__init__(n_sub, action_sub_ids, sub_zones, H=H, K1=K1, K2=K2)
        self.stage0 = SpinorGridBlock(H=H, n_ops=5, r_ax=16, d_hid=48)
        self.stage1 = SpinorGridBlock(H=H, n_ops=5, r_ax=16, d_hid=48)

    def forward(self, nf, ops, ph):
        ops_nogreen = torch.cat([ops[:, :2], ops[:, 5:]], dim=1)  # drop indices 2 (A^2), 3 (G_0.5), 4 (G_1.0)
        return super().forward(nf, ops_nogreen, ph)


class StdGnn14GreenLayer(nn.Module):
    """Fair Standard GNN (LayerNorm + SiLU) given the EXACT SAME 8 live Green's + thermal ops as Mars-Grid!"""
    def __init__(self, d=32, n_ops=8):
        super().__init__()
        self.op_mix = nn.Parameter(torch.randn(d, n_ops) * 0.20)
        self.w_self = nn.Linear(d, d)
        self.w_msg = nn.Linear(d, d)
        self.ln1 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, d * 2), nn.SiLU(), nn.Linear(d * 2, d))
        self.ln2 = nn.LayerNorm(d)

    def forward(self, x, ops):
        agg = torch.einsum("bkij,bjd->bkid", ops, x)
        msg = torch.einsum("bkid,dk->bid", agg, self.op_mix)
        x = self.ln1(x + F.silu(self.w_self(x) + self.w_msg(msg)))
        return self.ln2(x + self.ffn(x))


class StandardGnn14GreenNet(nn.Module):
    """Cell (LayerNorm GNN + EXACT SAME 8 Live Green's ops + Equivariant Head) — ~23.8K params."""
    def __init__(self, n_sub, action_sub_ids, sub_zones, d=32):
        super().__init__()
        self.n_sub = n_sub
        self.n_actions = len(action_sub_ids)
        self.d = d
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
        self.val_head = nn.Sequential(nn.Linear(4 * d + 6, 20), nn.SiLU(), nn.Linear(20, 1))

    def forward(self, nf, ops, ph):
        B, N, _ = nf.shape
        x = self.feat_emb(nf) + self.sub_emb[None]
        for _ in range(3):
            x = self.stage0(x, ops)
        for _ in range(3):
            x = self.stage1(x, ops)
        M_glb = x.mean(dim=1)
        z_feats = []
        for z in range(3):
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


def fmt(arr):
    return f"{np.mean(arr):5.1f} +/- {np.std(arr):4.1f}"


def main():
    t0 = time.perf_counter()
    torch.set_num_threads(6)
    env = grid2op.make("rte_case14_opponent", test=True, backend=LightSimBackend())
    actions, sub_ids = build_action_bank(env)
    ext = GridFeatureExtractor(env)
    d = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache_14bus.npz"))
    tr_nf, tr_ops, tr_ph, tr_rho, tr_disc = d["tr_nf"], d["tr_ops"], d["tr_ph"], d["tr_rho"], d["tr_disc"]
    va_nf, va_ops, va_ph, va_rho, va_disc = d["va_nf"], d["va_ops"], d["va_ph"], d["va_rho"], d["va_disc"]

    keep_tr = ~tr_disc[:, 12]
    only_va = va_disc[:, 12]

    builders = [
        ("Mars-Grid (S^2 + Live Green's)", lambda: MarsGrid14EquivNet(env.n_sub, sub_ids, ext.sub_zone, H=16, K1=3, K2=3)),
        ("Mars-Grid (S^2 + 1-Hop Only)",   lambda: MarsGrid14NoGreenNet(env.n_sub, sub_ids, ext.sub_zone, H=16, K1=3, K2=3)),
        ("Std-GNN   (LN  + Live Green's)", lambda: StandardGnn14GreenNet(env.n_sub, sub_ids, ext.sub_zone, d=32)),
        ("Std-GNN   (LN  + 1-Hop Only)",   lambda: StandardGnn14EquivNet(env.n_sub, sub_ids, ext.sub_zone, d=36)),
    ]

    print("=" * 108)
    print(f"CLOSING WEAKNESS #1 (2x2 FACTORIAL ON 14-BUS): Val={len(va_nf)} C1 | Zero-Shot L12={int(only_va.sum())} x 5 seeds")
    for nm, fn in builders:
        np_c = sum(p.numel() for p in fn().parameters())
        print(f"  {nm:<34}: {np_c:6,} params ({np_c/1024:4.1f} KB INT8 / {np_c/2048:4.1f} KB INT4)")
    print("=" * 108)

    seeds = [101, 202, 303, 404, 505]
    for nm, fn in builders:
        v_t5_32, v_t5_4 = [], []
        z_t5_32, z_t5_4, z_reg = [], [], []
        for sd in seeds:
            m = train_fast(fn(), tr_nf, tr_ops, tr_ph, tr_rho, seed=sd, epochs=75)
            m4 = clone_quantized(m, 4)
            v_t5_32.append(eval_metrics(m, va_nf, va_ops, va_ph, va_rho)[1])
            v_t5_4.append(eval_metrics(m4, va_nf, va_ops, va_ph, va_rho)[1])

            mz = train_fast(fn(), tr_nf[keep_tr], tr_ops[keep_tr], tr_ph[keep_tr], tr_rho[keep_tr], seed=sd + 1000, epochs=75)
            mz4 = clone_quantized(mz, 4)
            r32 = eval_metrics(mz, va_nf[only_va], va_ops[only_va], va_ph[only_va], va_rho[only_va])
            r4 = eval_metrics(mz4, va_nf[only_va], va_ops[only_va], va_ph[only_va], va_rho[only_va])
            z_t5_32.append(r32[1]); z_t5_4.append(r4[1]); z_reg.append(r32[3])
        print(
            f"  {nm:<34} | Val T5: FP32={fmt(v_t5_32)}% INT4={fmt(v_t5_4)}% "
            f"| Zero-Shot L12 T5: FP32={fmt(z_t5_32)}% INT4={fmt(z_t5_4)}% | Regret={np.mean(z_reg):.4f}+/-{np.std(z_reg):.4f}"
        )
    print(f"  Done in {time.perf_counter()-t0:.1f}s")
    print("=" * 108)


if __name__ == "__main__":
    main()
