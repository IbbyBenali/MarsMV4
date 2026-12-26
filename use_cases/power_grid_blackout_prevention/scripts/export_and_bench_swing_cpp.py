#!/usr/bin/env python3
"""Export trained MarsSwingNet weights + 32 PyTorch ref states + 80 G5 storm scenarios -> run C++ INT4 kernel."""
import os
import struct
import subprocess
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
    MarsSwingNet,
    build_B_and_ops,
    make_nf_batch,
    optimal_physics_teacher_batch,
)
from exp_close_w1_w3a_swing import HV_CORRIDOR_EDGES
from mars_grid_demo import cayley_rot_mat


def main():
    base = os.path.dirname(os.path.abspath(__file__))
    ckpt = os.path.join(base, "mars_swing_14bus.pt")
    mdl = MarsSwingNet(H=12, K=3)
    if os.path.exists(ckpt):
        mdl.load_state_dict(torch.load(ckpt, map_location="cpu"))
    else:
        # Train quick 1-seed model if checkpoint not yet saved
        torch.manual_seed(101)
        rng = np.random.default_rng(1989)
        held = {0, 1, 3, 17}
        tr_l = [i for i in range(len(EDGES_14)) if i not in held]
        X_nf, X_ops, Y_u = [], [], []
        for _ in range(2400):
            alive = np.ones(len(EDGES_14), dtype=bool)
            alive[rng.choice(tr_l, size=int(rng.integers(1, 3)), replace=False)] = False
            B, ops, dg, dc = build_B_and_ops(alive)
            P_f = P_BASE * rng.uniform(0.80, 1.30, size=N_BUS); P_f -= P_f.mean()
            th = rng.normal(0, 0.55, size=N_BUS); om = rng.normal(0, 1.35, size=N_BUS)
            X_nf.append(make_nf_batch(th[None], om[None], P_f[None], dg[None], dc[None])[0])
            X_ops.append(ops)
            Y_u.append(optimal_physics_teacher_batch(th[None], om[None], B[None], P_f[None])[0])
        t_nf, t_ops, t_u = torch.from_numpy(np.stack(X_nf)), torch.from_numpy(np.stack(X_ops)), torch.from_numpy(np.stack(Y_u))
        opt = torch.optim.AdamW(mdl.parameters(), lr=4e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=55, eta_min=1e-4)
        mdl.train()
        for _ in range(55):
            perm = torch.randperm(len(t_nf))
            for i in range(0, len(t_nf), 64):
                idx = perm[i : i + 64]
                loss = F.mse_loss(mdl(t_nf[idx], t_ops[idx]), t_u[idx])
                opt.zero_grad(); loss.backward(); opt.step()
            sched.step()
        torch.save(mdl.state_dict(), ckpt)
    mdl.eval()

    st = mdl.block
    Mqk = st._build_mqk().detach()
    beta = (0.1 + 9.9 * torch.sigmoid(st.beta)).detach()
    mqk_beta = (Mqk * beta[:, None, None]).numpy().astype(np.float32)
    vmat = (cayley_rot_mat(st.r_V) * st.v_scale[:, None, None]).detach().numpy().astype(np.float32)
    blob = b"".join(
        p.tobytes()
        for p in [
            mdl.feat_emb.weight.detach().numpy().astype(np.float32),
            mqk_beta,
            vmat,
            st.U_e.detach().numpy().astype(np.float32),
            (0.5 * F.softplus(st.omega)).detach().numpy().astype(np.float32),
            (0.8 * torch.sigmoid(st.gamma)).detach().numpy().astype(np.float32),
            (0.5 * F.softplus(st.omega_mix)).detach().numpy().astype(np.float32),
            (0.8 * torch.sigmoid(st.gamma_mix)).detach().numpy().astype(np.float32),
            st.pin.weight.detach().numpy().astype(np.float32),
            st.wup.weight.detach().numpy().astype(np.float32),
            st.wup.bias.detach().numpy().astype(np.float32),
            st.wdn.weight.detach().numpy().astype(np.float32),
            st.wdn.bias.detach().numpy().astype(np.float32),
            st.qout.weight.detach().numpy().astype(np.float32),
            st.qout.bias.detach().numpy().astype(np.float32),
            mdl.head[0].weight.detach().numpy().astype(np.float32),
            mdl.head[0].bias.detach().numpy().astype(np.float32),
            mdl.head[2].weight.detach().numpy().astype(np.float32).reshape(-1),
            mdl.head[2].bias.detach().numpy().astype(np.float32).reshape(-1),
        ]
    )
    w_path = os.path.join(base, "mars_swing_14bus.bin")
    with open(w_path, "wb") as f:
        f.write(blob)

    # 32 PyTorch reference test cases
    rng = np.random.default_rng(1989)
    t_path = os.path.join(base, "mars_swing_tests.bin")
    with open(t_path, "wb") as f:
        f.write(struct.pack("<i", 32))
        for _ in range(32):
            alive = np.ones(len(EDGES_14), dtype=bool)
            alive[rng.choice(len(EDGES_14), size=2, replace=False)] = False
            B, ops, dg, dc = build_B_and_ops(alive)
            P_f = P_BASE * rng.uniform(0.9, 1.2, size=N_BUS); P_f -= P_f.mean()
            th = rng.normal(0, 0.4, size=N_BUS); om = rng.normal(0, 0.9, size=N_BUS)
            nf = make_nf_batch(th[None], om[None], P_f[None], dg[None], dc[None])[0]
            with torch.no_grad():
                u = mdl(torch.from_numpy(nf)[None], torch.from_numpy(ops)[None])[0].numpy().astype(np.float32)
            f.write(nf.astype(np.float32).tobytes())
            f.write(ops.astype(np.float32).tobytes())
            f.write(u.tobytes())

    # Export exact 80 G5 Solar Storm scenarios for true C++ closed-loop verification!
    held_lines = {0, 1, 3, 17}
    s_path = os.path.join(base, "g5_storm_80.bin")
    rng_s = np.random.default_rng(1989)
    # Advance rng_s past 2400 train draw? No, fresh deterministic 80 severe G5 storms!
    with open(s_path, "wb") as f:
        f.write(struct.pack("<iii", 80, N_BUS, len(EDGES_14)))
        f.write(np.array([e[0] for e in EDGES_14], dtype=np.int32).tobytes())
        f.write(np.array([e[1] for e in EDGES_14], dtype=np.int32).tobytes())
        f.write(M_INERTIA.astype(np.float64).tobytes())
        f.write(D_DAMP.astype(np.float64).tobytes())
        for _ in range(80):
            for _try in range(20):
                alive = np.ones(len(EDGES_14), dtype=bool)
                h_pick = int(rng_s.choice(list(held_lines)))
                alive[h_pick] = False
                n_extra = 2 if rng_s.random() < 0.50 else 1
                pool = [e for e in HV_CORRIDOR_EDGES if e != h_pick]
                for e in rng_s.choice(pool, size=n_extra, replace=False):
                    alive[int(e)] = False
                deg = np.zeros(N_BUS, dtype=int)
                for idx, (u, v, _) in enumerate(EDGES_14):
                    if alive[idx]:
                        deg[u] += 1; deg[v] += 1
                if deg.min() >= 1:
                    break
            B, ops, dg, dc = build_B_and_ops(alive)
            sag = rng_s.uniform(0.75, 0.85)
            for idx, (u, v, _) in enumerate(EDGES_14):
                if alive[idx] and idx in HV_CORRIDOR_EDGES:
                    B[u, v] *= sag; B[v, u] *= sag
            P_f = P_BASE * rng_s.uniform(0.95, 1.30, size=N_BUS)
            P_f[:9] += rng_s.normal(0, 0.25, size=9)
            P_f -= P_f.mean()
            th0 = rng_s.normal(0, 0.40, size=N_BUS)
            om0 = rng_s.normal(0, 0.95, size=N_BUS)
            f.write(B.astype(np.float64).tobytes())
            f.write(ops.astype(np.float32).tobytes())
            f.write(P_f.astype(np.float64).tobytes())
            f.write(dg.astype(np.float32).tobytes())
            f.write(dc.astype(np.float32).tobytes())
            f.write(th0.astype(np.float64).tobytes())
            f.write(om0.astype(np.float64).tobytes())
            f.write(alive.astype(np.uint8).tobytes())

    cpp_dir = os.path.join(os.path.dirname(base), "cpp")
    cpp_src = os.path.join(cpp_dir, "mars_swing_int4.cpp")
    if not os.path.exists(cpp_src):
        cpp_src = os.path.join(base, "mars_swing_int4.cpp")
    bin_p = os.path.join(cpp_dir if os.path.isdir(cpp_dir) else base, "mars_swing_int4")
    if not os.path.exists(bin_p):
        import platform
        cxx_flags = ["clang++", "-O3", "-std=c++20", "-fno-math-errno", "-fno-trapping-math", "-ffp-contract=fast"]
        if platform.machine().lower() in ("arm64", "aarch64"):
            cxx_flags.append("-march=armv8.2-a+dotprod")
        subprocess.check_call(cxx_flags + [cpp_src, "-o", bin_p])
    subprocess.check_call([bin_p, w_path, t_path, s_path])


if __name__ == "__main__":
    main()
