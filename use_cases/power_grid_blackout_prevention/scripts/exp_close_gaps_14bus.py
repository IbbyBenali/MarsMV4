#!/usr/bin/env python3
"""
Closing Gaps 1, 5, and 6 on RTE France IEEE 14-Bus Grid (rte_case14_opponent):
  - Gap 6: Back-ports Mars v4's true Per-Substation Equivariant Policy Head to 14-bus
           AND gives the Standard GNN the EXACT same per-substation equivariant head
           (so the comparison isolates purely S^2 LLG + Live Green's vs LayerNorm + 1-hop GNN).
  - Gap 1: 5 independent training seeds (101, 202, 303, 404, 505) x 12 unseen Chronic-1
           live rollouts (= 60 episodes/model), reporting Mean +/- Std for FP32, INT8, INT4.
  - Gap 5: Large-sample Zero-Shot Unseen Line-12 Outage test (hold out ALL training states
           where Line 12 is down; test on n >= 100 Chronic-1 emergencies where Line 12 is down,
           averaged over 5 seeds!).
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

from mars_grid_demo import (
    GridFeatureExtractor,
    SpinorGridBlock,
    cayley_rot_mat,
    s2_llg_step,
    build_action_bank,
    reconnect_action_if_possible,
    teacher_score_all,
)
from exp_ablation_14bus import PlainMlpGridNet, StandardGnnLayer, clone_quantized, harvest_with_meta, eval_metrics


# =============================================================================
# 1. Fixed 14-Bus Per-Substation Equivariant Mars-Grid (~24K params)
# =============================================================================
class MarsGrid14EquivNet(nn.Module):
    def __init__(self, n_sub: int, action_sub_ids: np.ndarray, sub_zones: np.ndarray, H: int = 16, K1: int = 3, K2: int = 3):
        super().__init__()
        self.n_sub = n_sub
        self.n_actions = len(action_sub_ids)
        self.H = H
        self.D = 3 * H
        self.K1 = K1
        self.K2 = K2
        self.register_buffer("sub_zone", torch.tensor(sub_zones, dtype=torch.long))
        act_safe = np.where(action_sub_ids >= 0, action_sub_ids, n_sub)
        self.register_buffer("act_sub", torch.tensor(act_safe, dtype=torch.long))

        self.sub_emb = nn.Parameter(torch.randn(n_sub, self.D) * 0.1)
        self.feat_emb = nn.Linear(14, self.D, bias=False)
        self.stage0 = SpinorGridBlock(H=H, n_ops=8, r_ax=16, d_hid=48)
        self.stage1 = SpinorGridBlock(H=H, n_ops=8, r_ax=16, d_hid=48)

        self.vrot_vc = nn.Parameter(torch.zeros(3, H, 3))
        self.w_vc = nn.Parameter(torch.randn(H, 3) * 0.2)
        self.om_vc = nn.Parameter(torch.full((H,), -0.5))
        self.gam_vc = nn.Parameter(torch.full((H,), -0.5))

        # True Mars v4 Per-Substation Equivariant Policy Head!
        self.pol_dim = 28
        self.sub_pol = nn.Linear(3 * self.D + 6, self.pol_dim)
        self.act_emb = nn.Parameter(torch.randn(self.n_actions, self.pol_dim) * 0.15)
        self.act_bias = nn.Parameter(torch.zeros(self.n_actions))
        self.val_head = nn.Sequential(nn.Linear(4 * self.D + 6, 20), nn.SiLU(), nn.Linear(20, 1))

    def _vcycle(self, S, hot_mask):
        Rm = cayley_rot_mat(self.vrot_vc)
        S_rot = torch.einsum("bnhc,nhdc->bnhd", S, Rm[self.sub_zone])
        zs = []
        for z in range(3):
            zm = (self.sub_zone == z).float()
            zm = zm / zm.sum().clamp(min=1.0)
            zs.append(torch.einsum("n,bnhc->bhc", zm, S_rot))
        Z = torch.stack(zs, dim=1)
        M_own = Z[:, self.sub_zone]
        M_glb = S.mean(dim=1, keepdim=True).expand_as(S)
        hw = hot_mask / hot_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        M_hot = torch.einsum("bn,bnhc->bhc", hw, S)[:, None].expand_as(S)
        B_vc = (
            self.w_vc[None, None, :, 0:1] * M_own
            + self.w_vc[None, None, :, 1:2] * M_hot
            + self.w_vc[None, None, :, 2:3] * M_glb
        )
        return s2_llg_step(S, B_vc, 0.5 * F.softplus(self.om_vc)[None, None, :, None], 0.8 * torch.sigmoid(self.gam_vc)[None, None, :, None])

    def forward(self, nf, ops, ph):
        B, N, _ = nf.shape
        e = (self.feat_emb(nf) + self.sub_emb[None]).reshape(B, N, self.H, 3)
        S0 = e * torch.rsqrt((e * e).sum(dim=-1, keepdim=True) + 1e-8)
        S = S0
        for _ in range(self.K1):
            S = self.stage0(S, S0, ops)
        S = self._vcycle(S, (nf[:, :, 2] > 0.85).float())
        for _ in range(self.K2):
            S = self.stage1(S, S0, ops)

        Sf = S.reshape(B, N, self.D)
        M_glb = Sf.mean(dim=1)
        z_feats = []
        for z in range(3):
            zm = (self.sub_zone == z).float()
            zm = zm / zm.sum().clamp(min=1.0)
            z_feats.append(torch.einsum("n,bnd->bd", zm, Sf))
        M_own = torch.stack(z_feats, dim=1)[:, self.sub_zone]

        Sf_ext = torch.cat([Sf, M_glb[:, None, :]], dim=1)
        M_own_ext = torch.cat([M_own, M_glb[:, None, :]], dim=1)
        M_glb_ext = M_glb[:, None, :].expand(B, N + 1, self.D)
        ph_ext = ph[:, None, :].expand(B, N + 1, ph.shape[-1])
        sub_h = F.silu(self.sub_pol(torch.cat([Sf_ext, M_own_ext, M_glb_ext, ph_ext], dim=-1)))
        logits = (sub_h[:, self.act_sub] * self.act_emb[None]).sum(dim=-1) + self.act_bias[None]
        val = F.softplus(self.val_head(torch.cat(z_feats + [M_glb, ph], dim=-1))).squeeze(-1)
        return logits, val, S


# =============================================================================
# 2. Fair Matched Standard GNN WITH Identical Per-Substation Equivariant Head (~25K)
# =============================================================================
class StandardGnn14EquivNet(nn.Module):
    def __init__(self, n_sub: int, action_sub_ids: np.ndarray, sub_zones: np.ndarray, d: int = 36):
        super().__init__()
        self.n_sub = n_sub
        self.n_actions = len(action_sub_ids)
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
        self.val_head = nn.Sequential(nn.Linear(4 * d + 6, 20), nn.SiLU(), nn.Linear(20, 1))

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


def train_fast(model, X_nf, X_ops, X_ph, Y_rho, seed, epochs=75, lr=3e-3, bs=64):
    torch.manual_seed(seed)
    t_nf, t_ops, t_ph, t_rho = torch.from_numpy(X_nf), torch.from_numpy(X_ops), torch.from_numpy(X_ph), torch.from_numpy(Y_rho)
    t_best = t_rho.min(dim=-1).values
    soft_t = F.softmax(-(t_rho - t_best[:, None]) / 0.025, dim=-1)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    model.train()
    N = len(X_nf)
    for _ in range(epochs):
        perm = torch.randperm(N)
        for i in range(0, N, bs):
            idx = perm[i : i + bs]
            lg, pr, _ = model(t_nf[idx], t_ops[idx], t_ph[idx])
            loss = -(soft_t[idx] * F.log_softmax(lg, dim=-1)).sum(dim=-1).mean() + 2.0 * F.mse_loss(pr, t_best[idx])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
    model.eval()
    return model


def eval_live_batch(env_name, actions, extractor, model, test_cases, max_steps=1000, top_k=0):
    env = grid2op.make(env_name, test=True, backend=LightSimBackend())
    model.eval()
    ep_steps = []
    for cid, sd in test_cases:
        obs = env.reset(seed=sd, options={"time serie id": cid})
        done, step = False, 0
        while not done and step < max_steps:
            rec = reconnect_action_if_possible(env, obs)
            if rec is not None:
                act = rec
            elif float(obs.rho.max()) < 0.90:
                act = actions[0]
            else:
                nf, ops, ph = extractor.extract(obs)
                with torch.no_grad():
                    lg, _, _ = model(torch.from_numpy(nf)[None], torch.from_numpy(ops)[None], torch.from_numpy(ph)[None])
                if top_k <= 1:
                    act = actions[int(lg[0].argmax().item())]
                else:
                    cands = [0]
                    for idx in torch.topk(lg[0], k=min(top_k + 1, len(actions))).indices.tolist():
                        if idx not in cands:
                            cands.append(idx)
                        if len(cands) >= top_k:
                            break
                    best_idx, best_r = 0, 9.9
                    for idx in cands:
                        so, _, sd_b, si_b = obs.simulate(actions[idx])
                        if not sd_b and not si_b.get("exception"):
                            r = float(so.rho.max())
                            if r < best_r:
                                best_r, best_idx = r, idx
                    act = actions[best_idx]
            obs, _, done, _ = env.step(act)
            step += 1
        ep_steps.append(step)
    return float(np.mean(ep_steps))


def fmt_ms(arr):
    return f"{np.mean(arr):5.1f} +/- {np.std(arr):4.1f}"


def main():
    torch.set_num_threads(6)
    env_name = "rte_case14_opponent"
    env = grid2op.make(env_name, test=True, backend=LightSimBackend())
    actions, sub_ids = build_action_bank(env)
    ext = GridFeatureExtractor(env)

    cache_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache_14bus.npz")
    if os.path.exists(cache_path):
        d = np.load(cache_path)
        tr_nf, tr_ops, tr_ph, tr_rho, tr_disc = d["tr_nf"], d["tr_ops"], d["tr_ph"], d["tr_rho"], d["tr_disc"]
        va_nf, va_ops, va_ph, va_rho, va_disc = d["va_nf"], d["va_ops"], d["va_ph"], d["va_rho"], d["va_disc"]
    else:
        t0 = time.perf_counter()
        tr_nf, tr_ops, tr_ph, tr_rho, tr_disc = harvest_with_meta(env_name, actions, ext, cid=0, seeds=list(range(100, 114)), max_steps=900)
        va_nf, va_ops, va_ph, va_rho, va_disc = harvest_with_meta(env_name, actions, ext, cid=1, seeds=list(range(200, 212)), max_steps=900)
        np.savez(cache_path, tr_nf=tr_nf, tr_ops=tr_ops, tr_ph=tr_ph, tr_rho=tr_rho, tr_disc=tr_disc,
                 va_nf=va_nf, va_ops=va_ops, va_ph=va_ph, va_rho=va_rho, va_disc=va_disc)
        print(f"[Harvest] Cached 14-bus dataset in {time.perf_counter()-t0:.1f}s")

    print("=" * 102)
    print(f"CLOSING GAPS 1, 5 & 6: 5-SEED EQUIVARIANT 14-BUS ABLATION (Train={len(tr_nf)} C0 | Val={len(va_nf)} C1)")
    print("=" * 102)

    builders = {
        "Mars-Grid-14-Equiv": lambda: MarsGrid14EquivNet(env.n_sub, sub_ids, ext.sub_zone, H=16, K1=3, K2=3),
        "Std-GNN-14-Equiv":   lambda: StandardGnn14EquivNet(env.n_sub, sub_ids, ext.sub_zone, d=36),
        "Plain-MLP-14":       lambda: PlainMlpGridNet(env.n_sub, len(actions)),
    }
    for nm, fn in builders.items():
        m = fn()
        np_c = sum(p.numel() for p in m.parameters())
        print(f"  {nm:<20}: {np_c:,} params ({np_c*2/1024:.1f} KB Q1.15 / {np_c/1024:.1f} KB INT8 / {np_c/2048:.1f} KB INT4)")

    seeds = [101, 202, 303, 404, 505]
    live_cases = [(1, sd) for sd in range(300, 312)]  # 12 unseen Chronic-1 episodes x 5 seeds = 60 rollouts/model!

    # Baselines on the 12 unseen Chronic-1 episodes
    env_b = grid2op.make(env_name, test=True, backend=LightSimBackend())
    dn_eps, bf_eps = [], []
    for cid, sd in live_cases:
        obs = env_b.reset(seed=sd, options={"time serie id": cid})
        st = 0
        while st < 1000:
            obs, _, d_f, _ = env_b.step(actions[0]); st += 1
            if d_f: break
        dn_eps.append(st)
        obs = env_b.reset(seed=sd, options={"time serie id": cid})
        st = 0
        while st < 1000:
            rec = reconnect_action_if_possible(env_b, obs)
            act = rec if rec is not None else (actions[int(np.argmin(teacher_score_all(obs, actions)))] if float(obs.rho.max()) >= 0.90 else actions[0])
            obs, _, d_f, _ = env_b.step(act); st += 1
            if d_f: break
        bf_eps.append(st)
    print(f"\n[12-Ep Unseen C1 Baselines] DoNothing = {np.mean(dn_eps):.1f} | Brute-Force AC (151 sims) = {np.mean(bf_eps):.1f}")

    # 1. Multi-seed Offline + Live (FP32 / INT8 / INT4, Pure 0-sim & Top-5 Safety)
    print("\n--- PART 1: 5-Seed Held-Out Accuracy & 60-Episode Live Survival (Mean +/- Std across 5 seeds) ---")
    for nm, fn in builders.items():
        acc_f32_t1, acc_f32_t5, acc_i8_t1, acc_i4_t1, acc_i4_t5 = [], [], [], [], []
        live_p_f32, live_p_i8, live_p_i4, live_t5_f32, live_t5_i8 = [], [], [], [], []
        for sd in seeds:
            m = train_fast(fn(), tr_nf, tr_ops, tr_ph, tr_rho, seed=sd, epochs=75)
            m8 = clone_quantized(m, 8)
            m4 = clone_quantized(m, 4)
            r32 = eval_metrics(m, va_nf, va_ops, va_ph, va_rho)
            r8 = eval_metrics(m8, va_nf, va_ops, va_ph, va_rho)
            r4 = eval_metrics(m4, va_nf, va_ops, va_ph, va_rho)
            acc_f32_t1.append(r32[0]); acc_f32_t5.append(r32[1])
            acc_i8_t1.append(r8[0])
            acc_i4_t1.append(r4[0]); acc_i4_t5.append(r4[1])
            live_p_f32.append(eval_live_batch(env_name, actions, ext, m, live_cases, top_k=0))
            live_p_i8.append(eval_live_batch(env_name, actions, ext, m8, live_cases, top_k=0))
            live_p_i4.append(eval_live_batch(env_name, actions, ext, m4, live_cases, top_k=0))
            live_t5_f32.append(eval_live_batch(env_name, actions, ext, m, live_cases, top_k=5))
            live_t5_i8.append(eval_live_batch(env_name, actions, ext, m8, live_cases, top_k=5))
        print(f"\n  {nm}:")
        print(f"    Offline NearOpt : FP32 T1={fmt_ms(acc_f32_t1)}% T5={fmt_ms(acc_f32_t5)}% | INT8 T1={fmt_ms(acc_i8_t1)}% | INT4 T1={fmt_ms(acc_i4_t1)}% T5={fmt_ms(acc_i4_t5)}%")
        print(f"    Live 0-sim Pure : FP32={fmt_ms(live_p_f32)} | INT8={fmt_ms(live_p_i8)} | INT4={fmt_ms(live_p_i4)}")
        print(f"    Live Top-5 Safe : FP32={fmt_ms(live_t5_f32)} | INT8={fmt_ms(live_t5_i8)}")

    # 2. Gap 5: Large-Sample 5-Seed Zero-Shot Unseen Line-12 Outage (n >= 100 test states!)
    keep_tr = ~tr_disc[:, 12]
    only_va = va_disc[:, 12]
    print(f"\n--- PART 2 (Closing Gap 5): 5-Seed Zero-Shot Unseen Line-12 Outage ---")
    print(f"  Train (Line 12 NEVER down): {int(keep_tr.sum())} states | Test (Line 12 DOWN): {int(only_va.sum())} states (x5 seeds!)")
    for nm, fn in builders.items():
        z_t1, z_t5, z_save, z_reg = [], [], [], []
        for sd in seeds:
            m = train_fast(fn(), tr_nf[keep_tr], tr_ops[keep_tr], tr_ph[keep_tr], tr_rho[keep_tr], seed=sd + 1000, epochs=75)
            rz = eval_metrics(m, va_nf[only_va], va_ops[only_va], va_ph[only_va], va_rho[only_va])
            z_t1.append(rz[0]); z_t5.append(rz[1]); z_save.append(rz[2]); z_reg.append(rz[3])
        print(f"  {nm:<20} | Zero-Shot L12: T1={fmt_ms(z_t1)}% | T5={fmt_ms(z_t5)}% | Save={fmt_ms(z_save)}% | Regret={np.mean(z_reg):.4f}+/-{np.std(z_reg):.4f}")
    print("=" * 102)


if __name__ == "__main__":
    main()
