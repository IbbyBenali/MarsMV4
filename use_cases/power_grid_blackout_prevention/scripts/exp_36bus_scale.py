#!/usr/bin/env python3
"""
Experiment E: Scaling Mars-Grid to RTE's 36-Substation, 59-Line, 66,810-Action Regional Grid
(l2rpn_neurips_2020_track1):
  - Train STRICTLY on SUMMER (Scenario_august_dummy)
  - Test ZERO-SHOT on WINTER (Scenario_february_dummy, unseen season + unseen attack seeds!)

On this 36-substation grid, brute-forcing all 66,810 topology actions takes ~40+ seconds per
emergency (completely impossible in real time). We build a curated 220-action topology bank
across all substations, train a ~35K-parameter Mars-Grid-36 (~70 KB Q1.15 / ~35 KB INT8)
with live 36x36 Graph-Laplacian Green's operators, and compare against DoNothing, Plain MLP,
and Curated Brute-Force AC (220 sims).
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


# =============================================================================
# 1. Generic N-Substation Feature & Live Graph-Laplacian Green's Extractor
# =============================================================================
class GenericGridExtractor:
    F_IN = 14
    N_OPS = 8
    PHASE_DIM = 6
    N_ZONES = 4

    def __init__(self, env):
        self.n_sub = env.n_sub
        self.n_line = env.n_line
        self.line_or = np.array(env.line_or_to_subid, dtype=np.int64)
        self.line_ex = np.array(env.line_ex_to_subid, dtype=np.int64)
        self.gen_sub = np.array(env.gen_to_subid, dtype=np.int64)
        self.load_sub = np.array(env.load_to_subid, dtype=np.int64)
        self.sub_info = np.array(env.sub_info, dtype=np.int64)
        self.sub_off = np.zeros(self.n_sub + 1, dtype=np.int64)
        self.sub_off[1:] = np.cumsum(self.sub_info)

        # Partition N substations into 4 contiguous spectral/index zones (zero hand-tuning!)
        self.sub_zone = np.array([(s * self.N_ZONES) // self.n_sub for s in range(self.n_sub)], dtype=np.int64)
        self.inc_lines = [[] for _ in range(self.n_sub)]
        for l in range(self.n_line):
            self.inc_lines[self.line_or[l]].append((l, 0))
            self.inc_lines[self.line_ex[l]].append((l, 1))

    def extract(self, obs):
        N = self.n_sub
        rho = np.asarray(obs.rho, dtype=np.float32)
        status = np.asarray(obs.line_status, dtype=np.float32)
        p_or, p_ex = np.asarray(obs.p_or, dtype=np.float32), np.asarray(obs.p_ex, dtype=np.float32)
        q_or, q_ex = np.asarray(obs.q_or, dtype=np.float32), np.asarray(obs.q_ex, dtype=np.float32)
        v_or, v_ex = np.asarray(obs.v_or, dtype=np.float32), np.asarray(obs.v_ex, dtype=np.float32)
        gen_p, load_p = np.asarray(obs.gen_p, dtype=np.float32), np.asarray(obs.load_p, dtype=np.float32)
        topo = np.asarray(obs.topo_vect, dtype=np.int64)
        cd_sub = np.asarray(obs.time_before_cooldown_sub, dtype=np.float32)

        nf = np.zeros((N, self.F_IN), dtype=np.float32)
        for g_idx, s in enumerate(self.gen_sub):
            nf[s, 0] += gen_p[g_idx] / 100.0
        for l_idx, s in enumerate(self.load_sub):
            nf[s, 1] += load_p[l_idx] / 100.0

        A = np.zeros((N, N), dtype=np.float32)
        G_norm = np.zeros((N, N), dtype=np.float32)
        G_hot = np.zeros((N, N), dtype=np.float32)
        G_over = np.zeros((N, N), dtype=np.float32)

        for l in range(self.n_line):
            u, v = self.line_or[l], self.line_ex[l]
            r = float(rho[l])
            if status[l] > 0.5:
                A[u, v] += 1.0
                A[v, u] += 1.0
                if r >= 0.98:
                    G_over[u, v] = G_over[v, u] = 1.0
                elif r >= 0.80:
                    G_hot[u, v] = G_hot[v, u] = 1.0
                else:
                    G_norm[u, v] = G_norm[v, u] = 1.0

        for s in range(N):
            inc = self.inc_lines[s]
            rhos, vs = [], []
            pinj, qinj, n_disc, n_hot = 0.0, 0.0, 0, 0
            for l, side in inc:
                if status[l] > 0.5:
                    rhos.append(rho[l])
                    vs.append(v_or[l] if side == 0 else v_ex[l])
                    pinj += p_or[l] if side == 0 else p_ex[l]
                    qinj += q_or[l] if side == 0 else q_ex[l]
                    if rho[l] > 0.85:
                        n_hot += 1
                else:
                    n_disc += 1
            sub_t = topo[self.sub_off[s] : self.sub_off[s + 1]]
            nf[s, 2] = max(rhos) if rhos else 0.0
            nf[s, 3] = float(np.mean(rhos)) if rhos else 0.0
            nf[s, 4] = float(np.sum([max(0.0, x - 0.85) for x in rhos]))
            nf[s, 5] = (float(np.mean(vs)) / 140.0 - 1.0) if vs else 0.0
            nf[s, 6] = pinj / 100.0
            nf[s, 7] = qinj / 100.0
            nf[s, 8] = float(n_disc) / 3.0
            nf[s, 9] = float(n_hot) / 4.0
            nf[s, 10] = 1.0 if (np.any(sub_t == 1) and np.any(sub_t == 2)) else 0.0
            nf[s, 11] = float(np.sum(sub_t == 2)) / max(1.0, float(self.sub_info[s]))
            nf[s, 12] = min(cd_sub[s], 3.0) / 3.0
            nf[s, 13] = float(len(inc)) / 12.0

        deg = A.sum(axis=1)
        inv_sd = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1e-6)), 0.0)
        A_norm = (A * inv_sd[:, None]) * inv_sd[None, :]
        A2_norm = A_norm @ A_norm
        I = np.eye(N, dtype=np.float32)
        L_norm = I - A_norm
        G_neum = np.linalg.inv(0.5 * I + L_norm).astype(np.float32)
        G_dir = np.linalg.inv(1.0 * I + L_norm).astype(np.float32)

        ops = np.stack([I, A_norm, A2_norm, G_neum, G_dir, G_norm, G_hot, G_over], axis=0)
        for k in range(5):
            ops[k] -= ops[k].mean(axis=1, keepdims=True)
            ops[k] /= float(np.sqrt(np.mean(ops[k] * ops[k]) + 1e-8))

        phase = np.array(
            [
                float(rho.max()),
                float(rho.mean()),
                float(np.sum(rho > 0.90)) / 10.0,
                float(np.sum(status < 0.5)) / 5.0,
                float(load_p.sum()) / 1200.0,
                float(gen_p.sum()) / 1200.0,
            ],
            dtype=np.float32,
        )
        return nf, ops, phase


# =============================================================================
# 2. Mars-Grid-36 (~33K params = ~64 KB Q1.15 / ~32 KB INT8, same size as Mars v4!)
# =============================================================================
class MarsGrid36Net(nn.Module):
    def __init__(self, n_sub: int, n_actions: int, sub_zones: np.ndarray, n_zones: int = 4, H: int = 16, K1: int = 3, K2: int = 3):
        super().__init__()
        self.H = H
        self.D = 3 * H
        self.K1 = K1
        self.K2 = K2
        self.n_zones = n_zones
        self.register_buffer("sub_zone", torch.tensor(sub_zones, dtype=torch.long))
        self.sub_emb = nn.Parameter(torch.randn(n_sub, self.D) * 0.1)
        self.feat_emb = nn.Linear(14, self.D, bias=False)
        self.stage0 = SpinorGridBlock(H=H, n_ops=8, r_ax=16, d_hid=48)
        self.stage1 = SpinorGridBlock(H=H, n_ops=8, r_ax=16, d_hid=48)

        self.vrot_vc = nn.Parameter(torch.zeros(n_zones, H, 3))
        self.w_vc = nn.Parameter(torch.randn(H, 3) * 0.2)
        self.om_vc = nn.Parameter(torch.full((H,), -0.5))
        self.gam_vc = nn.Parameter(torch.full((H,), -0.5))

        self.pol_proj = nn.Linear(3 * self.D + 6, 36)
        self.act_head = nn.Linear(36, n_actions)
        self.val_head = nn.Sequential(nn.Linear((n_zones + 1) * self.D + 6, 24), nn.SiLU(), nn.Linear(24, 1))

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
        M_glb = Sf.mean(dim=1)
        z_feats = []
        for z in range(self.n_zones):
            zm = (self.sub_zone == z).float()
            zm = zm / zm.sum().clamp(min=1.0)
            z_feats.append(torch.einsum("n,bnd->bd", zm, Sf))
        hot_idx = nf[:, :, 2].argmax(dim=1)
        S_hot = Sf[torch.arange(B, device=S.device), hot_idx]
        M_hz = torch.stack(z_feats, dim=1)[torch.arange(B, device=S.device), self.sub_zone[hot_idx]]
        logits = self.act_head(F.silu(self.pol_proj(torch.cat([S_hot, M_hz, M_glb, ph], dim=-1))))
        val = F.softplus(self.val_head(torch.cat(z_feats + [M_glb, ph], dim=-1))).squeeze(-1)
        return logits, val, S


class PlainMlp36Net(nn.Module):
    """Matched ~33K-param Plain MLP baseline on 36-substation grid."""

    def __init__(self, n_sub: int, n_actions: int):
        super().__init__()
        in_dim = n_sub * 14 + 6  # 510
        # 510*48 + 48*48 + 48*221 ~= 24480 + 2304 + 10608 = ~37K -> h=44 gives ~33.5K!
        h = 44
        self.net = nn.Sequential(nn.Linear(in_dim, h), nn.LayerNorm(h), nn.SiLU(), nn.Linear(h, h), nn.LayerNorm(h), nn.SiLU())
        self.act_head = nn.Linear(h, n_actions)
        self.val_head = nn.Linear(h, 1)

    def forward(self, nf, ops, ph):
        B = nf.shape[0]
        h = self.net(torch.cat([nf.reshape(B, -1), ph], dim=-1))
        return self.act_head(h), F.softplus(self.val_head(h)).squeeze(-1), h


def build_curated_36bus_actions(env, max_per_sub: int = 8, seed: int = 2026):
    """
    Build a practical ~220-action bank out of the 66,810 unitary actions on 36 substations:
    - Action 0 = DoNothing
    - For every substation with >= 4 elements, sample up to max_per_sub balanced, valid splits
      (verified non-disconnecting on the reference state) + reference bus-1 merge!
    """
    rng = np.random.default_rng(seed)
    obs0 = env.reset(seed=seed, options={"time serie id": 0})
    actions = [env.action_space()]
    for s in range(env.n_sub):
        n_el = int(env.sub_info[s])
        if n_el < 4:
            continue
        # Always include reference merge (all bus 1)
        ref_a = env.action_space({"set_bus": {"substations_id": [(s, np.ones(n_el, dtype=int))]}})
        actions.append(ref_a)
        # Generate balanced candidate bus-1/bus-2 splits (first element fixed to bus 1 for symmetry!)
        seen = set()
        added = 0
        trials = 0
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
                added += 1
    return actions


def clone_q(model, bits):
    m = copy.deepcopy(model)
    qmax = float((1 << (bits - 1)) - 1)
    with torch.no_grad():
        for p in m.parameters():
            amax = float(p.abs().max().item())
            if amax < 1e-8:
                continue
            sc = amax / qmax
            p.copy_(torch.clamp(torch.round(p / sc), -qmax, qmax) * sc)
    return m


def score_bank(obs, actions):
    rhos = np.full(len(actions), 9.9, dtype=np.float32)
    for idx, a in enumerate(actions):
        so, _, sd, si = obs.simulate(a)
        if not sd and not si.get("exception"):
            rhos[idx] = float(so.rho.max())
    return rhos


def eval_36(env_name, actions, extractor, mode, model, test_cases, max_steps=864, top_k=8):
    env = grid2op.make(env_name, test=True, backend=LightSimBackend())
    if model is not None:
        model.eval()
    ep_steps = []
    tot_ms, tot_em, tot_sims = 0.0, 0, 0
    for cid, sd in test_cases:
        obs = env.reset(seed=sd, options={"time serie id": cid})
        done, step = False, 0
        while not done and step < max_steps:
            if mode == "donothing":
                act = actions[0]
            else:
                rec = reconnect_action_if_possible(env, obs)
                if rec is not None:
                    act = rec
                elif float(obs.rho.max()) < 0.92:
                    act = actions[0]
                else:
                    t0 = time.perf_counter()
                    if mode == "curated_bf":
                        rhos = score_bank(obs, actions)
                        act = actions[int(np.argmin(rhos))]
                        tot_sims += len(actions)
                    elif mode == "neural_pure":
                        nf, ops, ph = extractor.extract(obs)
                        with torch.no_grad():
                            logits, _, _ = model(torch.from_numpy(nf)[None], torch.from_numpy(ops)[None], torch.from_numpy(ph)[None])
                        act = actions[int(logits[0].argmax().item())]
                    elif mode == "neural_topk":
                        nf, ops, ph = extractor.extract(obs)
                        with torch.no_grad():
                            logits, _, _ = model(torch.from_numpy(nf)[None], torch.from_numpy(ops)[None], torch.from_numpy(ph)[None])
                        cands = [0]
                        for idx in torch.topk(logits[0], k=min(top_k + 1, len(actions))).indices.tolist():
                            if idx not in cands:
                                cands.append(idx)
                            if len(cands) >= top_k:
                                break
                        best_idx, best_r = 0, 9.9
                        for idx in cands:
                            so, _, sdone, sinfo = obs.simulate(actions[idx])
                            tot_sims += 1
                            if not sdone and not sinfo.get("exception"):
                                r = float(so.rho.max())
                                if r < best_r:
                                    best_r, best_idx = r, idx
                        act = actions[best_idx]
                    tot_ms += (time.perf_counter() - t0) * 1000.0
                    tot_em += 1
            obs, _, done, _ = env.step(act)
            step += 1
        ep_steps.append(step)
    return float(np.mean(ep_steps)), sum(1 for s in ep_steps if s >= max_steps), tot_ms / max(1, tot_em), tot_sims / max(1, tot_em), ep_steps


def main():
    torch.manual_seed(2026)
    np.random.seed(2026)
    torch.set_num_threads(6)

    env_name = "l2rpn_neurips_2020_track1"
    env = grid2op.make(env_name, test=True, backend=LightSimBackend())
    extractor = GenericGridExtractor(env)
    actions = build_curated_36bus_actions(env, max_per_sub=8, seed=2026)

    # Measure single-sim latency to compute true 66,810-action brute-force wall time
    obs0 = env.reset(seed=42, options={"time serie id": 0})
    ts0 = time.perf_counter()
    for a in actions[:50]:
        obs0.simulate(a)
    ms_per_sim = (time.perf_counter() - ts0) * 1000.0 / 50.0
    full_bf_sec = (66810 * ms_per_sim) / 1000.0

    m_mars = MarsGrid36Net(env.n_sub, len(actions), extractor.sub_zone, n_zones=4, H=16, K1=3, K2=3)
    m_mlp = PlainMlp36Net(env.n_sub, len(actions))
    p_mars = sum(p.numel() for p in m_mars.parameters())
    p_mlp = sum(p.numel() for p in m_mlp.parameters())

    print("=" * 102)
    print(f"EXPERIMENT E: 36-SUBSTATION, 59-LINE REGIONAL GRID ({env_name})")
    print(f"  Full action space : 66,810 unitary bus splits -> Full Brute-Force AC = ~{full_bf_sec:.1f} SECONDS/emergency!")
    print(f"  Curated bank      : {len(actions)} valid splits ({len(actions)*ms_per_sim:.1f} ms for curated brute force)")
    print(f"  Mars-Grid-36      : {p_mars:,} params ({p_mars*2/1024:.1f} KB Q1.15 / {p_mars/1024:.1f} KB INT8)")
    print(f"  Plain MLP-36      : {p_mlp:,} params ({p_mlp*2/1024:.1f} KB Q1.15 / {p_mlp/1024:.1f} KB INT8)")
    print("=" * 102)

    # Harvest strictly from SUMMER (Chronic 0: Scenario_august_dummy, 8 seeds)
    t0 = time.perf_counter()
    X_nf, X_ops, X_ph, Y_rho = [], [], [], []
    for sd in range(100, 108):
        obs = env.reset(seed=sd, options={"time serie id": 0})
        done, step = False, 0
        while not done and step < 864:
            rec = reconnect_action_if_possible(env, obs)
            if rec is not None:
                obs, _, done, _ = env.step(rec)
                step += 1
                continue
            if float(obs.rho.max()) >= 0.90:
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
    print(f"[Harvest] {len(X_nf)} SUMMER emergency states (Chronic 0, 8 seeds) in {time.perf_counter()-t0:.1f}s")

    # Train Mars-Grid-36 and Plain MLP-36 identically on SUMMER data
    t_nf, t_ops, t_ph, t_rho = torch.from_numpy(X_nf), torch.from_numpy(X_ops), torch.from_numpy(X_ph), torch.from_numpy(Y_rho)
    t_best = t_rho.min(dim=-1).values
    soft_t = F.softmax(-(t_rho - t_best[:, None]) / 0.03, dim=-1)

    for nm, mdl in [("Mars-Grid-36", m_mars), ("Plain MLP-36", m_mlp)]:
        torch.manual_seed(2026)
        opt = torch.optim.AdamW(mdl.parameters(), lr=3e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=70, eta_min=1e-4)
        mdl.train()
        tt = time.perf_counter()
        for _ in range(70):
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
        print(f"[Train] {nm} trained 70 epochs in {time.perf_counter()-tt:.1f}s")

    # ZERO-SHOT TEST ON WINTER (Chronic 1: Scenario_february_dummy, 6 unseen attack seeds!)
    winter_cases = [(1, sd) for sd in range(42, 48)]
    print("\n--- ZERO-SHOT WINTER TEST (Scenario_february_dummy, 6 unseen seeds x 864 steps = 3 days each) ---")
    print(f"{'Controller':<30} | {'Full Surv':>9} | {'Avg Steps':>10} | {'ms/Emerg':>9} | {'AC Sims':>7} | Per-Episode Steps")
    print("-" * 102)
    for label, mode, mdl in [
        ("DoNothing (No AI)", "donothing", None),
        (f"Curated AC BF ({len(actions)} sims)", "curated_bf", None),
        ("Plain MLP-36 + Top-8", "neural_topk", m_mlp),
        ("Plain MLP-36 INT8 + Top-8", "neural_topk", clone_q(m_mlp, 8)),
        ("Mars-Grid-36 Pure (0 sims)", "neural_pure", m_mars),
        ("Mars-Grid-36 + Top-8 Safety", "neural_topk", m_mars),
        ("Mars-Grid-36 INT8 + Top-8", "neural_topk", clone_q(m_mars, 8)),
        ("Mars-Grid-36 INT4 + Top-8", "neural_topk", clone_q(m_mars, 4)),
    ]:
        avg, full, ms, sims, eps = eval_36(env_name, actions, extractor, mode, mdl, winter_cases, max_steps=864, top_k=8)
        print(f"{label:<30} | {full:>3}/6     | {avg:>7.1f}/864 | {ms:>7.2f}ms | {sims:>7.1f} | {eps}")
    print("=" * 102)


if __name__ == "__main__":
    main()
