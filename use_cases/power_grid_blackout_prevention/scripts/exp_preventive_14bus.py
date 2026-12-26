#!/usr/bin/env python3
import os
"""
Experiment D: Preventive N-1 Lookahead + Calm-Grid Recovery on RTE IEEE 14-Bus Grid.

Why did reactive controllers (even 151-sim Brute-Force AC!) fail at steps 98 & 578?
  1. Leaving substations split after an attack makes the grid fragile to the NEXT attack.
  2. Picking a switch solely by current max_rho can accidentally create a single-line
     bottleneck that disconnects the grid (N-1 islanding) when the next line drops.

Here we test Mars-Grid (24.9K params = 48.5 KB Q1.15 / 24.3 KB INT8) upgraded with:
  - Calm-grid topology recovery (safely re-merges split substations when max_rho < 0.78)
  - Fast N-1 contingency verification on Mars-Grid's Top-K proposals (checks both current
    max_rho AND whether the grid survives losing the hottest remaining line!).
"""

import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import torch
import grid2op
from lightsim2grid import LightSimBackend

from mars_grid_demo import (
    GridFeatureExtractor,
    MarsGridNet,
    build_action_bank,
    reconnect_action_if_possible,
    teacher_score_all,
    quantize_model_int8_inplace,
)


def try_recover_reference_topo(env, obs):
    """If any substation is split during calm operation, test reverting one back to bus-1."""
    if float(obs.rho.max()) >= 0.78:
        return None
    topo = obs.topo_vect
    if not np.any(topo == 2):
        return None
    off = 0
    for s in range(env.n_sub):
        n_el = int(env.sub_info[s])
        sub_t = topo[off : off + n_el]
        off += n_el
        if obs.time_before_cooldown_sub[s] == 0 and np.any(sub_t == 2):
            act = env.action_space({"set_bus": {"substations_id": [(s, np.ones(n_el, dtype=int))]}})
            sim_o, _, sim_d, sim_i = obs.simulate(act)
            if not sim_d and not sim_i.get("exception") and float(sim_o.rho.max()) < 0.84:
                return act
    return None


def n1_security_score(env, obs, cand_act, sim_obs, top_n1_lines: int = 2) -> float:
    """
    Fast N-1 security check on a candidate post-switch state:
    Base score = max(rho), plus penalty if simultaneously cutting any of the top-2 hottest
    live lines at the same timestep (time_step=0) causes AC divergence (islanding blackout)
    or extreme overload (>1.25).
    """
    base_rho = float(sim_obs.rho.max())
    live = np.where(sim_obs.line_status)[0]
    if len(live) == 0:
        return 9.9
    order = live[np.argsort(-sim_obs.rho[live])[:top_n1_lines]]
    worst_n1 = 0.0
    for l in order:
        # Combine topology switch + N-1 line outage in one exact same-step AC power flow
        n1_act = cand_act + env.action_space({"set_line_status": [(int(l), -1)]})
        o2, _, d2, i2 = obs.simulate(n1_act, time_step=0)
        if d2 or i2.get("exception"):
            worst_n1 = max(worst_n1, 2.5)  # heavy penalty for N-1 islanding fragility!
        else:
            worst_n1 = max(worst_n1, max(0.0, float(o2.rho.max()) - 1.05))
    return base_rho + 0.35 * worst_n1


def run_eval(env_name, actions, extractor, model, mode, test_cases, max_steps=1500, top_k=6):
    env = grid2op.make(env_name, test=True, backend=LightSimBackend())
    if model is not None:
        model.eval()
    ep_steps = []
    tot_ms = 0.0
    tot_emerg = 0
    tot_sims = 0

    for cid, sd in test_cases:
        obs = env.reset(seed=sd, options={"time serie id": cid})
        done = False
        step = 0
        while not done and step < max_steps:
            if mode == "donothing":
                act = actions[0]
            else:
                rec = reconnect_action_if_possible(env, obs)
                if rec is not None:
                    act = rec
                else:
                    # Also react immediately if ANY line was just attacked/disconnected!
                    n_disc = int(np.sum(~obs.line_status))
                    need_act = (float(obs.rho.max()) >= 0.85) or (mode.startswith("prev_") and n_disc > 0 and float(obs.rho.max()) >= 0.78)
                    if not need_act:
                        if mode.startswith("prev_"):
                            rec_topo = try_recover_reference_topo(env, obs)
                            act = rec_topo if rec_topo is not None else actions[0]
                        else:
                            act = actions[0]
                    else:
                        t0 = time.perf_counter()
                        if mode == "reactive_bf":
                            rhos = teacher_score_all(obs, actions)
                            act = actions[int(np.argmin(rhos))]
                            tot_sims += len(actions)
                        elif mode == "prev_bf":
                            best_idx, best_sc = 0, 99.0
                            for idx, a in enumerate(actions):
                                sim_o, _, sim_d, sim_i = obs.simulate(a)
                                tot_sims += 1
                                if not sim_d and not sim_i.get("exception"):
                                    sc = float(sim_o.rho.max())
                                    if sc < 1.15:
                                        sc = n1_security_score(env, obs, a, sim_o, top_n1_lines=2)
                                        tot_sims += 2
                                    if sc < best_sc:
                                        best_sc, best_idx = sc, idx
                            act = actions[best_idx]
                        elif mode in ("prev_mars", "prev_mars_int8"):
                            nf, ops, ph = extractor.extract(obs)
                            with torch.no_grad():
                                logits, _, _ = model(
                                    torch.from_numpy(nf)[None],
                                    torch.from_numpy(ops)[None],
                                    torch.from_numpy(ph)[None],
                                )
                            cands = [0]
                            for idx in torch.topk(logits[0], k=min(top_k + 1, len(actions))).indices.tolist():
                                if idx not in cands:
                                    cands.append(idx)
                                if len(cands) >= top_k:
                                    break
                            best_idx, best_sc = 0, 99.0
                            for idx in cands:
                                sim_o, _, sim_d, sim_i = obs.simulate(actions[idx])
                                tot_sims += 1
                                if not sim_d and not sim_i.get("exception"):
                                    sc = n1_security_score(env, obs, actions[idx], sim_o, top_n1_lines=2)
                                    tot_sims += 2
                                    if sc < best_sc:
                                        best_sc, best_idx = sc, idx
                            act = actions[best_idx]
                        else:
                            raise ValueError(mode)
                        tot_ms += (time.perf_counter() - t0) * 1000.0
                        tot_emerg += 1
            obs, _, done, _ = env.step(act)
            step += 1
        ep_steps.append(step)

    full = sum(1 for s in ep_steps if s >= max_steps)
    return float(np.mean(ep_steps)), full, tot_ms / max(1, tot_emerg), tot_sims / max(1, tot_emerg), ep_steps


def main():
    torch.set_num_threads(6)
    env_name = "rte_case14_opponent"
    env = grid2op.make(env_name, test=True, backend=LightSimBackend())
    actions, action_sub_ids = build_action_bank(env)
    extractor = GridFeatureExtractor(env)

    model = MarsGridNet(env.n_sub, len(actions), action_sub_ids, extractor.sub_zone, H=16, K1=3, K2=3)
    model.load_state_dict(torch.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "mars_grid_14bus.pt"), map_location="cpu"))
    model.eval()

    # 8 unseen Chronic 1 seeds, full 1,500-step (5.2-day) horizon
    test_cases = [(1, sd) for sd in range(300, 308)]
    max_steps = 1500
    print("=" * 102)
    print(f"EXPERIMENT D: PREVENTIVE N-1 LOOKAHEAD + RECOVERY (8 Unseen Chronic-1 Episodes x {max_steps} steps)")
    print("=" * 102)
    print(f"{'Controller':<30} | {'Full Surv':>9} | {'Avg Steps':>10} | {'ms/Emerg':>9} | {'AC Sims':>7} | Per-Episode Steps")
    print("-" * 102)

    for label, mode, m in [
        ("DoNothing (No AI)", "donothing", None),
        ("Reactive Brute-Force (151)", "reactive_bf", None),
        ("Preventive Brute-Force + N-1", "prev_bf", None),
        ("Preventive Mars-Grid + N-1", "prev_mars", model),
    ]:
        avg, full, ms, sims, eps = run_eval(env_name, actions, extractor, m, mode, test_cases, max_steps=max_steps, top_k=6)
        print(f"{label:<30} | {full:>3}/8     | {avg:>7.1f}/{max_steps} | {ms:>7.2f}ms | {sims:>7.1f} | {eps}")

    quantize_model_int8_inplace(model)
    avg, full, ms, sims, eps = run_eval(env_name, actions, extractor, model, "prev_mars_int8", test_cases, max_steps=max_steps, top_k=6)
    print(f"{'Preventive Mars-Grid INT8+N-1':<30} | {full:>3}/8     | {avg:>7.1f}/{max_steps} | {ms:>7.2f}ms | {sims:>7.1f} | {eps}")
    print("=" * 102)


if __name__ == "__main__":
    main()
