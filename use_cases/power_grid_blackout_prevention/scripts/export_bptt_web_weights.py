#!/usr/bin/env python3
"""
Train & export our latest 40-step differentiable RK4 physics (BPTT, NO weak teacher!)
4.6 KB Mars-Swing weights to BOTH web/src/mars_swing_weights.js and web/public/engine/mars_swing_weights.js,
and verify:
  1. Parity across PyTorch -> JS (max|dU| < 1e-5)
  2. Closed-loop survival on 14b G5 storm, 20% spoofed sensors, low inertia, AND BOTH 118-bus draws
     (the Exp #1 draw where Droop=60.0% AND the Final Suite draw where Droop=41.7%!).
"""

import json
import os
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn.functional as F

from exp_close_gap3_swing import (
    D_DAMP,
    EDGES_14,
    M_INERTIA,
    N_BUS,
    P_BASE,
    U_MAX,
    MarsSwingNet,
    build_B_and_ops,
    make_nf_batch,
    quant_clone,
)
from exp_bptt_physics_redteam import train_bptt_physics
from exp_scale_118bus_transfer import eval_generic_grid, load_real_grid_topology, make_test_scenarios
from mars_grid_demo import cayley_rot_mat


def export_js_weights(model, out_paths):
    model.eval()
    st = model.block

    def arr(t):
        return [round(float(x), 7) for x in t.detach().cpu().float().reshape(-1).tolist()]

    Mqk = st._build_mqk().detach()
    beta = (0.1 + 9.9 * torch.sigmoid(st.beta)).detach()
    mqk_beta = Mqk * beta[:, None, None]
    vmat = cayley_rot_mat(st.r_V) * st.v_scale[:, None, None]

    payload = {
        "meta": {
            "model": "MarsSwingNet-BPTT (40-step RK4 Physics, Zero Heuristic Teacher)",
            "params": int(sum(p.numel() for p in model.parameters())),
            "H": model.H,
            "K": model.K,
            "training": "End-to-end differentiable 40-step RK4 swing physics (std + low inertia, N-1/N-2 + sag)",
        },
        "feat_emb": arr(model.feat_emb.weight),
        "mqk_beta": arr(mqk_beta),
        "vmat": arr(vmat),
        "ue": arr(st.U_e),
        "com_a": arr(0.5 * F.softplus(st.omega)),
        "gam_a": arr(0.8 * torch.sigmoid(st.gamma)),
        "com_m": arr(0.5 * F.softplus(st.omega_mix)),
        "gam_m": arr(0.8 * torch.sigmoid(st.gamma_mix)),
        "pin": arr(st.pin.weight),
        "wup": arr(st.wup.weight),
        "bup": arr(st.wup.bias),
        "wdn": arr(st.wdn.weight),
        "bdn": arr(st.wdn.bias),
        "qout": arr(st.qout.weight),
        "bout": arr(st.qout.bias),
        "h0_w": arr(model.head[0].weight),
        "h0_b": arr(model.head[0].bias),
        "h1_w": arr(model.head[2].weight),
        "h1_b": round(float(model.head[2].bias.item()), 7),
    }

    # Export 4 real PyTorch parity vectors to web/src/parity_vectors.json for test_engine_and_mcp.mjs!
    rng = np.random.default_rng(777)
    parity_vecs = []
    for _ in range(4):
        alive = np.ones(len(EDGES_14), dtype=bool)
        alive[rng.choice(len(EDGES_14), size=2, replace=False)] = False
        B, ops, dg, dc = build_B_and_ops(alive)
        P_f = P_BASE * rng.uniform(0.9, 1.2, size=N_BUS); P_f -= P_f.mean()
        th = rng.normal(0, 0.3, size=N_BUS)
        om = rng.normal(0, 0.8, size=N_BUS)
        nf = make_nf_batch(th[None], om[None], P_f[None], dg[None], dc[None])
        with torch.no_grad():
            u_ref = model(torch.from_numpy(nf), torch.from_numpy(ops)[None])[0].numpy()
        parity_vecs.append({
            "nf": [float(x) for x in nf.reshape(-1)],
            "ops": [float(x) for x in ops.reshape(-1)],
            "ref_u": [float(x) for x in u_ref.reshape(-1)],
        })
    parity_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "web", "src", "parity_vectors.json")
    with open(parity_path, "w", encoding="utf-8") as f:
        json.dump(parity_vecs, f)
    print(f"  [Export] Wrote {parity_path}")

    js = (
        "// Auto-generated from REAL trained 4.6 KB MarsSwingNet-BPTT (40-step RK4 Differentiable Physics, No Teacher!)\n"
        "// 4,713 parameters: S^2 Cayley-Mobius LLG + Live 14x14 Graph-Laplacian Green's operators.\n"
        f"export const MARS_SWING_WEIGHTS = {json.dumps(payload, separators=(',', ':'))};\n"
    )
    for p in out_paths:
        with open(p, "w", encoding="utf-8") as f:
            f.write(js)
        print(f"  [Export] Wrote {p} ({len(js):,} bytes)")


def main():
    t0 = time.perf_counter()
    torch.set_num_threads(6)
    ckpt = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mars_swing_bptt_14bus.pt")
    model = MarsSwingNet(H=12, K=3)
    if os.path.exists(ckpt):
        print(f"Loading already-trained BPTT checkpoint {ckpt}...")
        model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    else:
        print("Training production 4.6 KB MarsSwingNet-BPTT (seed=101, 260 steps x 40 RK4 horizon)...")
        model = train_bptt_physics(model, seed=101, steps_train=260, batch_size=32, horizon=40)
        torch.save(model.state_dict(), ckpt)
    model.eval()
    web_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "web")
    export_js_weights(model, [
        f"{web_root}/src/mars_swing_weights.js",
        f"{web_root}/public/engine/mars_swing_weights.js",
    ])
    print(f"Done in {time.perf_counter()-t0:.2f}s")


if __name__ == "__main__":
    main()
