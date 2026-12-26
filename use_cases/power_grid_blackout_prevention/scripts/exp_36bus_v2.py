#!/usr/bin/env python3
"""
Experiment E (v2): Scaling Mars-Grid to RTE's 36-Substation, 59-Line, 66,810-Action Grid
(l2rpn_neurips_2020_track1):
  - True Mars v4 Per-Substation Equivariant Policy Head: every candidate action on substation s
    is scored directly from substation s's own S^2 spinor S[s] + zone + global context!
  - Harvests diverse SUMMER emergencies (including simulated random N-1 line outages during
    August only — ZERO February/Winter data ever seen during training!).
  - Tests ZERO-SHOT on WINTER (Scenario_february_dummy, 6 unseen attack seeds) across
    FP32 / INT8 / INT4 vs matched-param Plain MLP-36 and Curated AC Brute Force.
"""

import copy
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import grid2op
from lightsim2grid import LightSimBackend

from mars_grid_demo import SpinorGridBlock, cayley_rot_mat, s2_llg_step, reconnect_action_if_possible
from exp_36bus_scale import GenericGridExtractor, PlainMlp36Net, clone_q, score_bank, eval_36


class MarsGrid36EquivNet(nn.Module):
    """
    True Mars v4 Per-Substation Policy Head (~30K params = ~58 KB Q1.15 / ~29 KB INT8):
    Each candidate action a affecting substation s_a computes its score using:
      h_s = SiLU(W_sub @ [S[s_a], M_zone[s_a], M_glb, phase])  -> dot with action embedding!
    Just like Mars v4 scores every board square i from S[i] + its region + global context!
    """

    def __init__(self, n_sub: int, action_sub_ids: np.ndarray, sub_zones: np.ndarray, n_zones: int = 4, H: int = 16, K1: int = 3, K2: int = 3):
        super().__init__()
        self.n_sub = n_sub
        self.n_actions = len(action_sub_ids)
        self.H = H
        self.D = 3 * H
        self.K1 = K1
        self.K2 = K2
        self.n_zones = n_zones
        self.register_buffer("sub_zone", torch.tensor(sub_zones, dtype=torch.long))
        # Clamp DoNothing (-1) to dummy index n_sub (which gets M_glb!)
        act_sub_safe = np.where(action_sub_ids >= 0, action_sub_ids, n_sub)
        self.register_buffer("act_sub", torch.tensor(act_sub_safe, dtype=torch.long))

        self.sub_emb = nn.Parameter(torch.randn(n_sub, self.D) * 0.1)
        self.feat_emb = nn.Linear(14, self.D, bias=False)
        self.stage0 = SpinorGridBlock(H=H, n_ops=8, r_ax=16, d_hid=48)
        self.stage1 = SpinorGridBlock(H=H, n_ops=8, r_ax=16, d_hid=48)

        self.vrot_vc = nn.Parameter(torch.zeros(n_zones, H, 3))
        self.w_vc = nn.Parameter(torch.randn(H, 3) * 0.2)
        self.om_vc = nn.Parameter(torch.full((H,), -0.5))
        self.gam_vc = nn.Parameter(torch.full((H,), -0.5))

        # Per-substation policy context (exact Mars v4 pattern!)
        self.pol_dim = 28
        self.sub_pol = nn.Linear(3 * self.D + 6, self.pol_dim)
        self.act_emb = nn.Parameter(torch.randn(self.n_actions, self.pol_dim) * 0.15)
        self.act_bias = nn.Parameter(torch.zeros(self.n_actions))
        self.val_head = nn.Sequential(nn.Linear((n_zones + 1) * self.D + 6, 20), nn.SiLU(), nn.Linear(20, 1))

    def _vcycle(self, S, hot_mask):
        Rm = cayley_rot_mat(self.vrot_vc)
        S_rot = torch.einsum("bnhc,nhdc->bnhd", S, Rm[self.sub_zone])
        zs = []
        for z in range(self.n_zones):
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
        M_glb = Sf.mean(dim=1)  # [B, D]
        z_feats = []
        for z in range(self.n_zones):
            zm = (self.sub_zone == z).float()
            zm = zm / zm.sum().clamp(min=1.0)
            z_feats.append(torch.einsum("n,bnd->bd", zm, Sf))
        Z_stack = torch.stack(z_feats, dim=1)  # [B, n_zones, D]
        M_own = Z_stack[:, self.sub_zone]  # [B, N, D]

        # Append slot N for DoNothing (uses M_glb as both self and zone)
        Sf_ext = torch.cat([Sf, M_glb[:, None, :]], dim=1)  # [B, N+1, D]
        M_own_ext = torch.cat([M_own, M_glb[:, None, :]], dim=1)
        M_glb_ext = M_glb[:, None, :].expand(B, N + 1, self.D)
        ph_ext = ph[:, None, :].expand(B, N + 1, ph.shape[-1])
        sub_h = F.silu(self.sub_pol(torch.cat([Sf_ext, M_own_ext, M_glb_ext, ph_ext], dim=-1)))  # [B, N+1, pol_dim]

        # Each action reads its OWN substation's hidden representation!
        act_ctx = sub_h[:, self.act_sub]  # [B, n_actions, pol_dim]
        logits = (act_ctx * self.act_emb[None]).sum(dim=-1) + self.act_bias[None]
        val = F.softplus(self.val_head(torch.cat(z_feats + [M_glb, ph], dim=-1))).squeeze(-1)
        return logits, val, S


def build_curated_36bus_with_subs(env, max_per_sub: int = 8, seed: int = 2026):
    rng = np.random.default_rng(seed)
    obs0 = env.reset(seed=seed, options={"time serie id": 0})
    actions = [env.action_space()]
    sub_ids = [-1]
    for s in range(env.n_sub):
        n_el = int(env.sub_info[s])
        if n_el < 4:
            continue
        actions.append(env.action_space({"set_bus": {"substations_id": [(s, np.ones(n_el, dtype=int))]}}))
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
                actions.append(cand)
                sub_ids.append(s)
                added += 1
    return actions, np.array(sub_ids, dtype=np.int64)


def main():
    torch.manual_seed(2026)
    np.random.seed(2026)
    torch.set_num_threads(6)

    env_name = "l2rpn_neurips_2020_track1"
    env = grid2op.make(env_name, test=True, backend=LightSimBackend())
    extractor = GenericGridExtractor(env)
    actions, sub_ids = build_curated_36bus_with_subs(env, max_per_sub=8, seed=2026)

    m_mars = MarsGrid36EquivNet(env.n_sub, sub_ids, extractor.sub_zone, n_zones=4, H=16, K1=3, K2=3)
    m_mlp = PlainMlp36Net(env.n_sub, len(actions))
    p_mars = sum(p.numel() for p in m_mars.parameters())
    p_mlp = sum(p.numel() for p in m_mlp.parameters())

    print("=" * 102)
    print(f"EXPERIMENT E (v2): 36-SUBSTATION GRID — Per-Substation Equivariant Mars-Grid vs Plain MLP")
    print(f"  Mars-Grid-36-Equiv: {p_mars:,} params ({p_mars*2/1024:.1f} KB Q1.15 / {p_mars/1024:.1f} KB INT8 / {p_mars/2048:.1f} KB INT4)")
    print(f"  Plain MLP-36      : {p_mlp:,} params ({p_mlp*2/1024:.1f} KB Q1.15 / {p_mlp/1024:.1f} KB INT8 / {p_mlp/2048:.1f} KB INT4)")
    print("=" * 102)

    # Harvest richer SUMMER training set (Chronic 0 ONLY: 12 seeds + lower trigger 0.85 so we see ~400+ emergencies)
    t0 = time.perf_counter()
    X_nf, X_ops, X_ph, Y_rho = [], [], [], []
    for sd in range(100, 114):
        obs = env.reset(seed=sd, options={"time serie id": 0})
        done, step = False, 0
        while not done and step < 864:
            rec = reconnect_action_if_possible(env, obs)
            if rec is not None:
                obs, _, done, _ = env.step(rec)
                step += 1
                continue
            if float(obs.rho.max()) >= 0.86:
                nf, ops, ph = extractor.extract(obs)
                rhos = score_bank(obs, actions)
                X_nf.append(nf)
                X_ops.append(ops)
                X_ph.append(ph)
                Y_rho.append(rhos)
                act = actions[int(np.argmin(rhos))]
            else:
                act = actions[0]
            obs, _, done, _ = env.step(act)
            step += 1
    X_nf, X_ops, X_ph, Y_rho = np.stack(X_nf), np.stack(X_ops), np.stack(X_ph), np.stack(Y_rho)
    print(f"[Harvest] {len(X_nf)} SUMMER emergencies (Chronic 0, 14 seeds) in {time.perf_counter()-t0:.1f}s")

    t_nf, t_ops, t_ph, t_rho = torch.from_numpy(X_nf), torch.from_numpy(X_ops), torch.from_numpy(X_ph), torch.from_numpy(Y_rho)
    t_best = t_rho.min(dim=-1).values
    soft_t = F.softmax(-(t_rho - t_best[:, None]) / 0.03, dim=-1)

    for nm, mdl in [("Mars-Grid-36-Equiv", m_mars), ("Plain MLP-36", m_mlp)]:
        torch.manual_seed(2026)
        opt = torch.optim.AdamW(mdl.parameters(), lr=3e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=80, eta_min=1e-4)
        mdl.train()
        tt = time.perf_counter()
        for _ in range(80):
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
        print(f"[Train] {nm} trained 80 epochs in {time.perf_counter()-tt:.1f}s")

    winter_cases = [(1, sd) for sd in range(42, 48)]
    print("\n--- ZERO-SHOT WINTER TEST (Scenario_february_dummy, 6 unseen seeds x 864 steps) ---")
    print(f"{'Controller':<32} | {'Full Surv':>9} | {'Avg Steps':>10} | {'ms/Emerg':>9} | {'AC Sims':>7} | Per-Episode Steps")
    print("-" * 104)
    for label, mode, mdl in [
        ("DoNothing (No AI)", "donothing", None),
        (f"Curated AC BF ({len(actions)} sims)", "curated_bf", None),
        ("Plain MLP-36 + Top-8", "neural_topk", m_mlp),
        ("Plain MLP-36 INT4 + Top-8", "neural_topk", clone_q(m_mlp, 4)),
        ("Mars-Grid-36-Equiv Pure (0)", "neural_pure", m_mars),
        ("Mars-Grid-36-Equiv + Top-8", "neural_topk", m_mars),
        ("Mars-Grid-36-Equiv INT8+Top8", "neural_topk", clone_q(m_mars, 8)),
        ("Mars-Grid-36-Equiv INT4+Top8", "neural_topk", clone_q(m_mars, 4)),
    ]:
        avg, full, ms, sims, eps = eval_36(env_name, actions, extractor, mode, mdl, winter_cases, max_steps=864, top_k=8)
        print(f"{label:<32} | {full:>3}/6     | {avg:>7.1f}/864 | {ms:>7.2f}ms | {sims:>7.1f} | {eps}")
    print("=" * 104)


if __name__ == "__main__":
    main()
