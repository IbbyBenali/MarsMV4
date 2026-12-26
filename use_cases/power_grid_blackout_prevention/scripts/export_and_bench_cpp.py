#!/usr/bin/env python3
"""Export trained MarsGridNet weights + PyTorch reference states for C++20/NEON & INT8/Q1.15 verification."""
import os
import struct
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn.functional as F
import grid2op
from lightsim2grid import LightSimBackend

from mars_grid_demo import GridFeatureExtractor, MarsGridNet, build_action_bank, cayley_rot_mat


def pack_stage(st):
    Mqk = st._build_mqk().detach()  # [H, 3, 3]
    beta = (0.1 + 9.9 * torch.sigmoid(st.beta)).detach()
    mqk_beta = (Mqk * beta[:, None, None]).numpy().astype(np.float32)  # [H, 3, 3]
    vmat = (cayley_rot_mat(st.r_V) * st.v_scale[:, None, None]).detach().numpy().astype(np.float32)
    ue = st.U_e.detach().numpy().astype(np.float32)
    com_a = (0.5 * F.softplus(st.omega)).detach().numpy().astype(np.float32)
    gam_a = (0.8 * torch.sigmoid(st.gamma)).detach().numpy().astype(np.float32)
    com_m = (0.5 * F.softplus(st.omega_mix)).detach().numpy().astype(np.float32)
    gam_m = (0.8 * torch.sigmoid(st.gamma_mix)).detach().numpy().astype(np.float32)
    parts = [
        mqk_beta,
        vmat,
        ue,
        com_a,
        gam_a,
        com_m,
        gam_m,
        st.pin.weight.detach().numpy().astype(np.float32),
        st.wup.weight.detach().numpy().astype(np.float32),
        st.wup.bias.detach().numpy().astype(np.float32),
        st.wdn.weight.detach().numpy().astype(np.float32),
        st.wdn.bias.detach().numpy().astype(np.float32),
        st.qout.weight.detach().numpy().astype(np.float32),
        st.qout.bias.detach().numpy().astype(np.float32),
    ]
    return b"".join(p.tobytes() for p in parts)


def main():
    env = grid2op.make("rte_case14_opponent", test=True, backend=LightSimBackend())
    actions, sub_ids = build_action_bank(env)
    ext = GridFeatureExtractor(env)

    m = MarsGridNet(env.n_sub, len(actions), sub_ids, ext.sub_zone, H=16, K1=3, K2=3)
    m.load_state_dict(torch.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "mars_grid_14bus.pt"), map_location="cpu"))
    m.eval()

    # Export pre-folded weights matching MarsGridWeights struct layout
    rmat_vc = cayley_rot_mat(m.vrot_vc).detach().numpy().astype(np.float32)  # [3, H, 3, 3]
    blob = b"".join(
        [
            m.sub_emb.detach().numpy().astype(np.float32).tobytes(),
            m.feat_emb.weight.detach().numpy().astype(np.float32).tobytes(),
            pack_stage(m.stage0),
            pack_stage(m.stage1),
            rmat_vc.tobytes(),
            m.w_vc.detach().numpy().astype(np.float32).tobytes(),
            (0.5 * F.softplus(m.om_vc)).detach().numpy().astype(np.float32).tobytes(),
            (0.8 * torch.sigmoid(m.gam_vc)).detach().numpy().astype(np.float32).tobytes(),
            m.pol_proj.weight.detach().numpy().astype(np.float32).tobytes(),
            m.pol_proj.bias.detach().numpy().astype(np.float32).tobytes(),
            m.act_head.weight.detach().numpy().astype(np.float32).tobytes(),
            m.act_head.bias.detach().numpy().astype(np.float32).tobytes(),
        ]
    )
    w_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mars_grid_14bus.bin")
    with open(w_path, "wb") as f:
        f.write(blob)

    # Generate 32 real grid states + PyTorch reference logits
    obs = env.reset(seed=42, options={"time serie id": 1})
    cases = []
    for _ in range(32):
        nf, ops, ph = ext.extract(obs)
        with torch.no_grad():
            lg, _, _ = m(torch.from_numpy(nf)[None], torch.from_numpy(ops)[None], torch.from_numpy(ph)[None])
        cases.append((nf, ops, ph, lg[0].numpy().astype(np.float32)))
        obs, _, done, _ = env.step(env.action_space())
        if done:
            obs = env.reset(seed=43, options={"time serie id": 1})

    t_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_states_14bus.bin")
    with open(t_path, "wb") as f:
        f.write(struct.pack("<i", len(cases)))
        for nf, ops, ph, lg in cases:
            f.write(nf.astype(np.float32).tobytes())
            f.write(ops.astype(np.float32).tobytes())
            f.write(ph.astype(np.float32).tobytes())
            f.write(lg.astype(np.float32).tobytes())

    print(f"[Export] Wrote {w_path} ({len(blob):,} bytes) and {t_path} ({len(cases)} reference states)")


if __name__ == "__main__":
    main()
