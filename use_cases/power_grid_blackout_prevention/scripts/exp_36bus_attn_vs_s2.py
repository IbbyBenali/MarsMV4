#!/usr/bin/env python3
"""
Controlled Causal Ablation (Part 2): Attention + V-Cycle + LayerNorm vs. S^2 Cayley-Mobius LLG
on the 36-Substation Zero-Shot Winter Benchmark.

Directly tests whether Mars-Grid-36's Winter gain over graph-convolution baselines comes from:
  (A) All-to-all multi-head self-attention + axial MLP + 4-zone/hot-node V-cycle, OR
  (B) The S^2 unit-sphere manifold + Cayley-Mobius LLG update itself.

Models compared on identical 525 Spring+Summer states, 3 seeds seeded strictly BEFORE init:
  1. Attn-LN-36 (Matched Block): Identical to MarsGrid36EquivNet (same bilinear Mqk attention,
     same Vmat, same axial reaction MLP, same 4-zone/hot-node V-cycle, same D=48, same policy head),
     replacing ONLY S^2 unit-sphere normalization + s2_llg_step with ordinary residual + LayerNorm.
  2. Transformer-LN-36: Standard multi-head QKV attention (4 heads x dim 12 = 48) + additive ops bias
     + LayerNorm + identical axial MLP + identical 4-zone/hot-node V-cycle + identical policy head.
Both models are evaluated with real `ops` AND with BLANK `ops = 0` on Orig 12 Winter (42..53)
and Fresh 12 Unseen Winter (1042..1053), using INT8 Top-8 AC safety verification.
"""

import concurrent.futures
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
from exp_close_w2_36bus_multiseason import build_action_specs, instantiate_actions
from exp_ablation_14bus import eval_metrics
from exp_36bus_followup_ablation import ZeroOpsWrapper, find_or_harvest_cache, fmt
from mars_grid_demo import cayley_rot_mat


class EuclideanMatchedAttnBlock(nn.Module):
    """
    1-for-1 matched counterpart to SpinorGridBlock:
      - Exact same bilinear Mqk attention + ops bias + Vmat
      - Exact same Axial Reaction MLP (2D -> 16 -> 48 SiLU -> 16 -> D)
      - Replaces S^2 unit-sphere LLG updates with ordinary residual + LayerNorm.
    """

    def __init__(self, H: int = 16, n_ops: int = 8, r_ax: int = 16, d_hid: int = 48):
        super().__init__()
        self.H = H
        self.D = 3 * H
        self.ln_in = nn.LayerNorm(self.D)
        self.mqk_abw = nn.Parameter(torch.zeros(H, 5))
        self.mqk_ang = nn.Parameter(torch.randn(H, 2) * 0.5)
        with torch.no_grad():
            self.mqk_abw[:, 0] = 0.5
        self.v_scale = nn.Parameter(torch.ones(H) * 0.5)
        self.r_V = nn.Parameter(torch.zeros(H, 3))
        self.U_e = nn.Parameter(torch.randn(H, n_ops) * 0.15)
        self.beta = nn.Parameter(torch.zeros(H))
        self.alpha_a = nn.Parameter(torch.full((H,), 0.5))
        self.ln_mid = nn.LayerNorm(self.D)

        self.pin = nn.Linear(2 * self.D, r_ax, bias=False)
        self.wup = nn.Linear(r_ax, d_hid)
        self.wdn = nn.Linear(d_hid, r_ax)
        self.qout = nn.Linear(r_ax, self.D)
        nn.init.zeros_(self.qout.weight)
        nn.init.zeros_(self.qout.bias)
        self.alpha_m = nn.Parameter(torch.full((H,), 0.5))
        self.ln_out = nn.LayerNorm(self.D)

    def _build_mqk(self):
        a = self.mqk_abw[:, 0]
        b = self.mqk_abw[:, 1]
        wx, wy, wz = self.mqk_abw[:, 2], self.mqk_abw[:, 3], self.mqk_abw[:, 4]
        th, ph = self.mqk_ang[:, 0], self.mqk_ang[:, 1]
        nx = torch.sin(th) * torch.cos(ph)
        ny = torch.sin(th) * torch.sin(ph)
        nz = torch.cos(th)
        row0 = torch.stack([a + b * nx * nx, b * nx * ny - wz, b * nx * nz + wy], dim=-1)
        row1 = torch.stack([b * ny * nx + wz, a + b * ny * ny, b * ny * nz - wx], dim=-1)
        row2 = torch.stack([b * nz * nx - wy, b * nz * ny + wx, a + b * nz * nz], dim=-1)
        return torch.stack([row0, row1, row2], dim=-2)

    def forward(self, X: torch.Tensor, X0: torch.Tensor, ops: torch.Tensor) -> torch.Tensor:
        B_sz, N, _ = X.shape
        Xn = self.ln_in(X).reshape(B_sz, N, self.H, 3)
        Mqk = self._build_mqk()
        beta = 0.1 + 9.9 * torch.sigmoid(self.beta)
        Q = torch.einsum("bnhc,hcd->bnhd", Xn, Mqk)
        qk = torch.einsum("bihc,bjhc->bhij", Q, Xn) * (beta[None, :, None, None] / 3.0)
        ebias = torch.einsum("hk,bkij->bhij", self.U_e, ops)
        attn = F.softmax(qk + ebias, dim=-1)
        U = torch.einsum("bhij,bjhc->bihc", attn, Xn)
        Vmat = cayley_rot_mat(self.r_V) * self.v_scale[:, None, None]
        B_attn = torch.einsum("bnhc,hdc->bnhd", U, Vmat) * self.alpha_a[None, None, :, None]
        X_mid = self.ln_mid(X + B_attn.reshape(B_sz, N, self.D))

        cat = torch.cat([X_mid, X0], dim=-1)
        ax = self.pin(cat)
        dn = ax + self.wdn(F.silu(self.wup(ax)))
        B_mix = self.qout(dn).reshape(B_sz, N, self.H, 3) * self.alpha_m[None, None, :, None]
        return self.ln_out(X_mid + B_mix.reshape(B_sz, N, self.D))


class StdTransformerBlock(nn.Module):
    """Standard QKV multi-head self-attention (4 heads x dim 12 = 48) + ops bias + axial MLP + LayerNorm."""

    def __init__(self, D: int = 48, n_heads: int = 4, n_ops: int = 8, r_ax: int = 16, d_hid: int = 48):
        super().__init__()
        self.D = D
        self.n_heads = n_heads
        self.dh = D // n_heads
        self.ln1 = nn.LayerNorm(D)
        self.qkv = nn.Linear(D, 3 * D, bias=False)
        self.out_proj = nn.Linear(D, D)
        self.U_e = nn.Parameter(torch.randn(n_heads, n_ops) * 0.15)
        self.ln2 = nn.LayerNorm(D)
        self.pin = nn.Linear(2 * D, r_ax, bias=False)
        self.wup = nn.Linear(r_ax, d_hid)
        self.wdn = nn.Linear(d_hid, r_ax)
        self.qout = nn.Linear(r_ax, D)
        nn.init.zeros_(self.qout.weight)
        nn.init.zeros_(self.qout.bias)

    def forward(self, X: torch.Tensor, X0: torch.Tensor, ops: torch.Tensor) -> torch.Tensor:
        B_sz, N, D = X.shape
        Xn = self.ln1(X)
        qkv = self.qkv(Xn).reshape(B_sz, N, 3, self.n_heads, self.dh)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        qk = torch.einsum("bihd,bjhd->bhij", q, k) * (self.dh ** -0.5)
        ebias = torch.einsum("hk,bkij->bhij", self.U_e, ops)
        attn = F.softmax(qk + ebias, dim=-1)
        u = torch.einsum("bhij,bjhd->bihd", attn, v).reshape(B_sz, N, D)
        X_mid = X + self.out_proj(u)

        cat = torch.cat([self.ln2(X_mid), X0], dim=-1)
        ax = self.pin(cat)
        dn = ax + self.wdn(F.silu(self.wup(ax)))
        return X_mid + self.qout(dn)


class EuclideanAttn36EquivNet(nn.Module):
    """Same architecture as MarsGrid36EquivNet, replacing S^2 unit-sphere math with LayerNorm."""

    def __init__(self, n_sub: int, action_sub_ids: np.ndarray, sub_zones: np.ndarray, block_kind: str = "matched", n_zones: int = 4, H: int = 16, K1: int = 3, K2: int = 3):
        super().__init__()
        self.n_sub = n_sub
        self.n_actions = len(action_sub_ids)
        self.H = H
        self.D = 3 * H
        self.K1 = K1
        self.K2 = K2
        self.n_zones = n_zones
        self.register_buffer("sub_zone", torch.tensor(sub_zones, dtype=torch.long))
        act_safe = np.where(action_sub_ids >= 0, action_sub_ids, n_sub)
        self.register_buffer("act_sub", torch.tensor(act_safe, dtype=torch.long))

        self.sub_emb = nn.Parameter(torch.randn(n_sub, self.D) * 0.1)
        self.feat_emb = nn.Linear(14, self.D, bias=False)
        self.ln0 = nn.LayerNorm(self.D)
        if block_kind == "matched":
            self.stage0 = EuclideanMatchedAttnBlock(H=H, n_ops=8, r_ax=16, d_hid=48)
            self.stage1 = EuclideanMatchedAttnBlock(H=H, n_ops=8, r_ax=16, d_hid=48)
        else:
            self.stage0 = StdTransformerBlock(D=self.D, n_heads=4, n_ops=8, r_ax=16, d_hid=48)
            self.stage1 = StdTransformerBlock(D=self.D, n_heads=4, n_ops=8, r_ax=16, d_hid=48)

        # Identical 4-zone + hot-node + global V-cycle with ordinary LayerNorm
        self.w_vc = nn.Parameter(torch.randn(H, 3) * 0.2)
        self.vc_ln = nn.LayerNorm(self.D)

        self.pol_dim = 28
        self.sub_pol = nn.Linear(3 * self.D + 6, self.pol_dim)
        self.act_emb = nn.Parameter(torch.randn(self.n_actions, self.pol_dim) * 0.15)
        self.act_bias = nn.Parameter(torch.zeros(self.n_actions))
        self.val_head = nn.Sequential(nn.Linear((n_zones + 1) * self.D + 6, 20), nn.SiLU(), nn.Linear(20, 1))

    def _vcycle(self, X, hot_mask):
        B, N, _ = X.shape
        Xh = X.reshape(B, N, self.H, 3)
        zs = []
        for z in range(self.n_zones):
            zm = (self.sub_zone == z).float()
            zm = zm / zm.sum().clamp(min=1.0)
            zs.append(torch.einsum("n,bnhc->bhc", zm, Xh))
        M_own = torch.stack(zs, dim=1)[:, self.sub_zone]
        M_glb = Xh.mean(dim=1, keepdim=True).expand_as(Xh)
        hw = hot_mask / hot_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        M_hot = torch.einsum("bn,bnhc->bhc", hw, Xh)[:, None].expand_as(Xh)
        B_vc = (
            self.w_vc[None, None, :, 0:1] * M_own
            + self.w_vc[None, None, :, 1:2] * M_hot
            + self.w_vc[None, None, :, 2:3] * M_glb
        ).reshape(B, N, self.D)
        return self.vc_ln(X + B_vc)

    def forward(self, nf, ops, ph):
        B, N, _ = nf.shape
        X0 = self.ln0(self.feat_emb(nf) + self.sub_emb[None])
        X = X0
        for _ in range(self.K1):
            X = self.stage0(X, X0, ops)
        X = self._vcycle(X, (nf[:, :, 2] > 0.85).float())
        for _ in range(self.K2):
            X = self.stage1(X, X0, ops)

        M_glb = X.mean(dim=1)
        z_feats = []
        for z in range(self.n_zones):
            zm = (self.sub_zone == z).float()
            zm = zm / zm.sum().clamp(min=1.0)
            z_feats.append(torch.einsum("n,bnd->bd", zm, X))
        M_own = torch.stack(z_feats, dim=1)[:, self.sub_zone]
        X_ext = torch.cat([X, M_glb[:, None, :]], dim=1)
        M_own_ext = torch.cat([M_own, M_glb[:, None, :]], dim=1)
        M_glb_ext = M_glb[:, None, :].expand(B, N + 1, self.D)
        ph_ext = ph[:, None, :].expand(B, N + 1, ph.shape[-1])
        sub_h = F.silu(self.sub_pol(torch.cat([X_ext, M_own_ext, M_glb_ext, ph_ext], dim=-1)))
        logits = (sub_h[:, self.act_sub] * self.act_emb[None]).sum(dim=-1) + self.act_bias[None]
        val = F.softplus(self.val_head(torch.cat(z_feats + [M_glb, ph], dim=-1))).squeeze(-1)
        return logits, val, X


def run_one(job):
    kind, sd, cache_path = job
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
    t_ops = torch.from_numpy(tr_ops)
    t_ph = torch.from_numpy(tr_ph)
    t_rho = torch.from_numpy(tr_rho)
    t_best = t_rho.min(dim=-1).values
    soft_t = F.softmax(-(t_rho - t_best[:, None]) / 0.03, dim=-1)

    torch.manual_seed(sd)
    np.random.seed(sd)
    mdl = EuclideanAttn36EquivNet(env.n_sub, sub_ids, extractor.sub_zone, block_kind=kind, n_zones=4, H=16, K1=3, K2=3)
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
    r_off = eval_metrics(mdl, va_nf, va_ops, va_ph, va_rho)
    rb = eval_metrics(mdl, va_nf, np.zeros_like(va_ops), va_ph, va_rho)
    m8 = clone_q(mdl, 8)
    m4 = clone_q(mdl, 4)
    ao, _, _, _, _ = eval_36(env_name, actions, extractor, "neural_topk", m8, orig_winter, max_steps=864, top_k=8)
    af, _, _, _, _ = eval_36(env_name, actions, extractor, "neural_topk", m8, fresh_winter, max_steps=864, top_k=8)
    bo, _, _, _, _ = eval_36(env_name, actions, extractor, "neural_topk", ZeroOpsWrapper(m8), orig_winter, max_steps=864, top_k=8)
    bf, _, _, _, _ = eval_36(env_name, actions, extractor, "neural_topk", ZeroOpsWrapper(m8), fresh_winter, max_steps=864, top_k=8)
    a4o, _, _, _, _ = eval_36(env_name, actions, extractor, "neural_topk", m4, orig_winter, max_steps=864, top_k=8)
    return {
        "kind": kind, "seed": sd, "n_params": n_params,
        "off_t5": r_off[1], "off_reg": r_off[3], "orig": ao, "fresh": af,
        "blank_t5": rb[1], "blank_orig": bo, "blank_fresh": bf, "int4_orig": a4o,
        "elapsed": time.perf_counter() - t0,
    }


def main():
    t0 = time.perf_counter()
    cache_path = find_or_harvest_cache()
    seeds = [101, 202, 303]
    jobs = [(k, sd, cache_path) for k in ("matched", "transformer") for sd in seeds]
    by_k = {"matched": [], "transformer": []}

    print("=" * 116, flush=True)
    print("FOLLOW-UP ABLATION: 36-BUS ATTENTION + LAYERNORM vs. S^2 LLG (3 seeds, seeded BEFORE init, INT8 Top-8)", flush=True)
    print("  Reference (exp_36bus_followup_ablation.py, same 525 states & seeds 101/202/303):", flush=True)
    print("    Mars-Grid-36 (S^2+VC+ops, 24.2 KB)  : Off T5=81.7+/-3.6% Reg=0.135 | Orig12=232.8+/-11.8 | Fresh12=256.8+/-12.7", flush=True)
    print("    Std-GNN-36 (Matched VC,   51.0 KB)  : Off T5=73.6+/-5.7% Reg=0.260 | Orig12=151.6+/- 3.1 | Fresh12=186.0+/-11.6", flush=True)
    print("    Curated 147-sim AC BF (0.11-0.14 s) : Orig12 = 334.2 | Fresh12 = 425.8  (DoNothing = 144.8 / 154.8)", flush=True)
    print("=" * 116, flush=True)

    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
        for res in ex.map(run_one, jobs):
            by_k[res["kind"]].append(res)
            print(
                f"  [done {res['elapsed']:5.1f}s] {res['kind']:<12} sd={res['seed']} | T5={res['off_t5']:4.1f}% Reg={res['off_reg']:.3f} "
                f"| Orig={res['orig']:5.1f} Fresh={res['fresh']:5.1f} | blankOrig={res['blank_orig']:5.1f} blankFresh={res['blank_fresh']:5.1f} | INT4={res['int4_orig']:5.1f}",
                flush=True,
            )

    print("-" * 116, flush=True)
    labels = {
        "matched": "Attn-LN-36 (Same Attn+MLP+VC, LayerNorm)",
        "transformer": "Transformer-LN-36 (Std QKV+MLP+VC, LN)",
    }
    for k in ("matched", "transformer"):
        rs = by_k[k]
        np_c = rs[0]["n_params"]
        print(
            f"  {labels[k]:<41} ({np_c/1024:4.1f} KB) | Off T5={fmt([r['off_t5'] for r in rs])}% Reg={np.mean([r['off_reg'] for r in rs]):.3f} "
            f"| Orig12={fmt([r['orig'] for r in rs])} | Fresh12={fmt([r['fresh'] for r in rs])} | INT4={fmt([r['int4_orig'] for r in rs])}",
            flush=True,
        )
        print(
            f"    -> SAME trained weights w/ BLANK ops=0              | Off T5={fmt([r['blank_t5'] for r in rs])}%           "
            f"| Orig12={fmt([r['blank_orig'] for r in rs])} | Fresh12={fmt([r['blank_fresh'] for r in rs])}",
            flush=True,
        )
    print(f"\n  Done in {time.perf_counter()-t0:.1f}s", flush=True)
    print("=" * 116, flush=True)


if __name__ == "__main__":
    main()
