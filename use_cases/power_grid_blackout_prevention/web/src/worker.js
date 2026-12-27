// Cloudflare Worker for marsgrid.ibbybenali.ai
// Serves static website (public/) + Public Zero-AI-Cost Remote Streamable-HTTP MCP Server at /mcp.
// Runs trained 4.6 KB Mars-Swing S^2 LLG weights in pure JS (<1 ms/call, $0 server AI token cost).

import {
  build14BusOps,
  runSwingTransient,
  s2LlgStep,
  simulate14BusDcFault,
} from "./mars_swing_engine.js";

const EXPERIMENT_RESULTS = {
  status: "early_working_draft_exploratory",
  author: "Ibby Benali",
  ai_assistance_disclosure: "Independent exploration, experimental design, and analysis by Ibby Benali with coding, mathematical checking, and experimental automation support from Google Gemini (Neon / Antigravity).",
  original_engine_credit: "@cirnosad (Korobochka) / EVAC Corporation (github.com/evaccorp/MarsMV4, x.com/cirnosad). Licensed under MITNC-1.0 (MIT + No Claude License: standard MIT terms for non-Excluded Parties; Section 2 excludes Anthropic, PBC and Claude products/services).",
  simulators_credit: "RTE France Grid2Op v1.13.0 & LightSim2Grid v1.4.0 (real steady-state AC load flow); IEEE/Grid2Op wiring graphs paired with simplified custom synthetic ODE proxies for sub-second swing, storm, and cyber tests.",
  important_caveats: [
    "36-bus attribution (Attention vs S^2 sphere math): Replacing S^2 LLG with ordinary LayerNorm inside Mars v4's exact bilinear attention + axial MLP + V-cycle block (Attn-LN-36, 24.7 KB) already reached 220.6 +/- 18.8 Orig12 / 224.4 +/- 19.7 Fresh12 vs Mars-Grid-36's 232.8 +/- 11.8 / 256.8 +/- 12.7 (while standard QKV Transformer-LN-36 scored 159.0 / 213.8 and 51 KB Std-GNN-36 scored 151.6 / 186.0). Most of the jump over graph-convolution baselines comes from Mars's compact bilinear attention block, with S^2 LLG adding a smaller margin (+12 Orig12 within 1 sigma, +32 Fresh12, and 36-bus INT4 retention 193.8 vs 154.2).",
    "Blank-map ablation (ops=0): Both Mars-Grid-36 and Mars-Swing-BPTT barely read the unweighted Graph-Laplacian attention bias (`ops`). Zeroing `ops=0` keeps Mars-Grid-36 at 232.9 vs 232.8 steps (Orig12) and Mars-Swing-BPTT at 77.3% vs 76.7% (14b, 200 events) and 49.5% vs 49.3% (118b, 200 events).",
    "5-minute switching vs 0.1 s brute force: On the 36-substation Grid2Op benchmark (5-minute steps), a plain 147-action curated AC brute-force check takes ~0.106-0.145 s and survives much longer (334.2 Orig12 / 425.8 Fresh12) than every neural model tested.",
    "Simplified synthetic proxies: All sub-second swing, solar-storm proxy, voltage-collapse, and cyberattack suites use only wiring diagrams from IEEE/Grid2Op with synthetic line weights, inertia, damping, shocks, and full-bus batteries (except the sparse-5-bus check). There is no real quasi-DC GIC or 3-phase EMT transformer physics.",
    "Event counts, 2-ply spread & seeding: Earlier 80-event x 5-seed runs are 80 distinct events (1 event = 1.25%), not 400 independent events. On 14-bus RL 2-ply (436.9 vs 412.7), the gain is similar to the +/-19.7 3-seed spread (while 36-bus 2-ply hurt: 202.6 vs 232.3). Earlier scripts logged in verified_m5_max_logs.txt are preserved verbatim (note 7 called manual_seed inside train_* after model construction); all follow-up scripts in followup_ablations_m5_max.txt set seeds strictly before model construction."
  ],
  experiments: {
    followup_ablations_2026_12: {
      desc: "Dec 27, 2026 seed-fixed follow-up control suites (all models seeded strictly BEFORE initialization; logs in results/followup_ablations_m5_max.txt)",
      grid36_controls_3seeds_int8: {
        baselines: {
          orig12_winter_seeds_42_53: "DoNothing = 144.8 | Curated 147-Action AC Brute Force (106.1 ms) = 334.2",
          fresh12_winter_seeds_1042_1053: "DoNothing = 154.8 | Curated 147-Action AC Brute Force (144.5 ms) = 425.8",
        },
        mars_grid_36_full_24_2kb: "Orig12 = 232.8 +/- 11.8 | Fresh12 = 256.8 +/- 12.7 | Offline Winter T5 = 81.7 +/- 3.6% (regret 0.135) | 5-seed INT4 ref = 193.8 +/- 32.1",
        mars_grid_36_same_weights_blank_ops0: "Orig12 = 232.9 +/- 12.0 | Fresh12 = 250.5 +/- 3.7 (ops bias barely read)",
        mars_grid_36_trained_with_ops0: "Orig12 = 219.5 +/- 28.1 (3 seeds: ~239, ~239, ~180) | Fresh12 = 234.5 +/- 21.6",
        mars_grid_36_no_vcycle_no_hotpool: "Orig12 = 212.3 +/- 38.2 (3 seeds: ~239, ~239, ~158) | Fresh12 = 231.7 +/- 26.8",
        attn_ln_36_matched_bilinear_attn_layernorm_24_7kb: "Orig12 = 220.6 +/- 18.8 (seeds: 196.4, 242.2, 223.0) | Fresh12 = 224.4 +/- 19.7 | Blank ops=0: 188.6 / 200.5 | INT4 Orig12 = 154.2 +/- 4.0",
        transformer_ln_36_std_qkv_layernorm_42_0kb: "Orig12 = 159.0 +/- 8.4 | Fresh12 = 213.8 +/- 16.1 | Blank ops=0: 146.4 / 196.7 | INT4 Orig12 = 172.8 +/- 20.2",
        std_gnn_36_matched_d48_plus_vcycle_hotpool_51kb: "Orig12 = 151.6 +/- 3.1 | Fresh12 = 186.0 +/- 11.6 | Blank ops=0: 142.1 / 168.1",
        std_gnn_36_orig_d32_no_vcycle_24_9kb: "Orig12 = 160.5 +/- 8.4 | Fresh12 = 194.0 +/- 22.7",
        takeaway: "Swapping S^2 LLG for LayerNorm inside Mars's exact bilinear attention block (Attn-LN-36) recovers most of the jump over graph-convolution baselines (220.6 vs 232.8 Orig12; 224.4 vs 256.8 Fresh12), while standard QKV Transformer-LN-36 stalls on Orig12 (159.0). S^2 LLG adds a modest edge on INT8 survival and stronger 36-bus INT4 retention (193.8 vs 154.2), though 14-bus INT4 results are mixed. Plain 0.11-0.14 s curated 147-sim AC BF still beats every neural model overall (334.2 / 425.8).",
      },
      grid14_seedfixed_2x2_5seeds_153_l12_events: {
        mars_grid_s2_1hop_22_2kb: "Val T5 = 90.2 +/- 1.1% (INT4 86.8%) | Unseen L12 T5 = 93.7 +/- 1.2% (INT4 drops to 67.8 +/- 31.4%; BlankOps = 88.0%) | Regret = 0.1227 +/- 0.0189",
        mars_grid_s2_greens_22_3kb: "Val T5 = 89.7 +/- 1.5% (INT4 87.9%) | Unseen L12 T5 = 86.4 +/- 7.7% (INT4 = 87.7%, BlankOps = 84.1%) | Regret = 0.1416 +/- 0.0360",
        std_gnn_ln_greens_23_7kb: "Val T5 = 86.3 +/- 4.6% (INT4 80.3%) | Unseen L12 T5 = 75.4 +/- 25.9% (BlankOps = 91.6%) | Regret = 0.2606 +/- 0.1174",
        std_gnn_ln_1hop_24_6kb: "Val T5 = 80.0 +/- 4.4% (INT4 81.1%) | Unseen L12 T5 = 84.2 +/- 12.4% (INT4 = 90.5%, no 4-bit drop!) | Regret = 0.2837 +/- 0.2606",
      },
      swing_200event_118bus_and_spoofing_3seeds_int8: {
        note: "Simplified synthetic electromechanical proxy (Grid2Op wiring only; synthetic inertia, damping, line weights, full-bus batteries).",
        baselines_200_events: "14b: NoCtrl = 2.0%, Droop = 44.0% | 118b: NoCtrl = 16.0%, Droop = 50.0%",
        mars_swing_bptt_4_6kb: {
          grid14_200_events: "Clean = 76.7 +/- 0.5% | Blank ops=0 = 77.3 +/- 0.2% | ops-only 20% spoof = 76.8 +/- 0.6% | FULL (ops+dg/dc) 20% spoof = 77.2 +/- 0.2%",
          grid118_200_events: "Real ops = 49.3 +/- 0.8% | Blank ops=0 = 49.5 +/- 0.7% (ties Droop 50.0% rather than beating it)",
        },
        std_gnn_bptt_4_1kb: {
          grid14_200_events: "Clean = 79.2 +/- 0.2% (beats Mars!) | Blank ops=0 = 69.7 +/- 3.9% | ops-only 20% spoof = 78.7 +/- 0.8% | FULL 20% spoof = 78.8 +/- 0.6%",
          grid118_200_events: "Real ops = 42.0 +/- 12.7% across 3 seeds (47.5%, 54.0% [above Mars & Droop], 24.5%) | Blank ops=0 = 32.0 +/- 2.9%",
        },
        spoofing_explanation: "Mars-Swing-BPTT showed zero drop under 20% wire-status spoofing because it barely reads wire-status inputs (ops, dg, dc), relying on bus angles/frequencies/P.",
      },
    },
    grid36_multiseason: {
      desc: "36-substation RTE Grid2Op AC benchmark (5-minute steps, 525 Spring+Summer states -> 12 Winter episodes x 5 seeds = 60 runs/model)",
      donothing: 144.8,
      curated_bf_147sims: "334.2 steps in 104.9 ms (beats every neural model on 5-minute steps)",
      mars_grid_36_int8_24kb: "227.2 +/- 17.7 (FP32 227.6, INT4 193.8 +/- 32.1; 83.3% offline T5, 11.3 ms); follow-up 3-seed check: 232.8 Orig12 / 256.8 Fresh12 vs Attn-LN-36 220.6 / 224.4",
      std_gnn_36_same_greens: "151.9 +/- 10.6 (and 151.6 +/- 3.1 even when upgraded to d=48 + V-cycle + hot-pool at 51.0 KB)",
      plain_mlp_36: "146.1 +/- 2.4",
      two_ply_negative_result_3seeds: "1-Ply Top-8 = 232.3 +/- 21.0 vs 2-Ply Tree (1-step value head) = 202.6 +/- 29.0 (2-ply hurt on 36 buses)",
    },
    grid14_unseen_line12: {
      desc: "14-substation RTE Grid2Op switching (12 Chronic-1 episodes x 5 seeds; 153 Line-12 events x 5 seeds)",
      live_top5_safe_fp32_uncompressed: { donothing: 252.5, brute_force_151sims: 377.3, std_gnn_14: "423.9 +/- 35.7 (Std-GNN leads FP32!)", mars_grid_14_22kb: "414.7 +/- 15.8", plain_mlp_14: "398.5 +/- 19.2" },
      live_top5_safe_int8_compressed: { donothing: 252.5, brute_force_151sims: 377.3, mars_grid_14_22kb: "426.3 +/- 23.4 (Mars leads INT8)", std_gnn_14: "407.1 +/- 45.3", plain_mlp_14: "403.3 +/- 19.1" },
      rl_survival_2ply_cooldown4_3seeds: { one_ply_cd4: "412.7 +/- 19.7 (3.9 flips)", two_ply_rl_cd4: "436.9 +/- 19.7 (2.9 flips = -26% wear; note survival gain is similar to +/-19.7 3-seed spread, and 36-bus 2-ply hurt: 202.6 vs 232.3)" },
      seed_fixed_unseen_l12_153_events_5seeds: "Mars S^2+1Hop: 93.7 +/- 1.2% (INT4 67.8%, reg 0.123) | Mars S^2+Green's: 86.4 +/- 7.7% (INT4 87.7%, BlankOps 84.1%, reg 0.142) | Std-GNN 1Hop: 84.2 +/- 12.4% (INT4 90.5%, reg 0.284) | Std-GNN Green's: 75.4 +/- 25.9% (BlankOps 91.6%, reg 0.261)",
    },
    swing_solar_storm_proxy: {
      desc: "Simplified synthetic 2nd-order swing ODE proxy (80 events x 5 seeds; 1 event = 1.25%). No geomagnetic/GIC transformer physics — models 2-3 correlated line trips + 15-25% susceptance sag + synthetic inertia/batteries.",
      hv_faults_80_events_5seeds: { mars_swing_4_6kb: "74.2 +/- 0.6% (INT8), 68.5 +/- 2.9% (INT4 2.3 KB)", plain_mlp_10_5kb: "73.2% (INT8), 59.8 +/- 8.9% (INT4)", droop: "56.2%", pd_heuristic_teacher: "77.5% (hand-tuned PD formula, NOT physical maximum)" },
      storm_proxy_realistic_5bus_25ms_80_events_5seeds: { mars_swing_4_6kb: "20.0 +/- 0.0%", std_gnn_4_1kb: "18.8 +/- 0.8% (1-event margin = noise)", plain_mlp: "14.8 +/- 1.8%", droop: "7.5%", pd_heuristic_teacher: "22.5% (hand-tuned PD heuristic)" },
      low_inertia_80pct_renewables_5bus_25ms_80_events: { mars_swing: "13.5-14.2%", std_gnn: "15.8% (Std-GNN leads)", lqr_riccati: "11.2-12.5% (2-event gap = within noise)", droop: "2.5%" },
    },
    cpp_hardware_latency_m5_max: {
      note: "C++20 kernels use quantized INT4/INT8 linear weights + Q1.15 state rounding, while intermediate LLG, SiLU, softmax, and matrix inversion execute in FP32 float (not purely integer-only).",
      live_greens_inv_us: { bus14: 0.45, bus36: 16.73, bus118: 466.16 },
      mars_swing_packed_int4_2_12kb: { bus14_us: 49.25, bus36_us: 195.51, bus118_ms: 1.321, cpp_closed_loop_80_events: "42.5% Packed-INT4 vs 41.2% FP32/INT8", s2_norm_err: "3.04e-05" },
      mars_grid_14bus_e2e_int8_q15: { latency_us: "92.8-111.0", top5_parity: "32/32", s2_norm_err: "2.37e-05" },
      mars_v4_upstream_m5_max_metal4: { parameters: "32,666 (63.80 KB Q1.15 / 31.90 KB INT8)", status: "CPU + Metal tests PASS", parity_n400: "399/400 Top1 (mean|dV|=4.69e-04)", mma_forward_b256: "0.860 ms (297.7 K boards/sec)", cold_mcts_50ms_18t: "11,657 sims in 50.07 ms (232.8 K sims/sec)" },
    },
    final_bptt_and_118bus_discrete: {
      desc: "40-step differentiable RK4 BPTT on simplified synthetic swing proxy (80 events x 3 seeds, INT8) + 3rd-order voltage-collapse proxy + 118-bus discrete Grid2Op switching",
      bptt_14bus_storm_proxy_80_events: { lqr_riccati: "83.8%", std_gnn_bptt_int8: "83.8 +/- 0.0% (Std-GNN leads/ties LQR)", mars_swing_bptt_int8: "82.1 +/- 0.6%" },
      bptt_36bus_transfer_60_events: { droop_36: "43.3%", std_gnn_bptt_int8: "71.1 +/- 0.8% (Std-GNN leads)", mars_swing_bptt_int8: "69.4 +/- 1.6%" },
      bptt_118bus_transfer_200_events: { droop_118: "50.0%", mars_swing_bptt_int8: "49.3 +/- 0.8% (ties Droop; BlankOps=49.5%)", std_gnn_bptt_int8: "42.0 +/- 12.7% (3 seeds: 47.5%, 54.0%, 24.5%)" },
      voltage_collapse_proxy_v070_80_events: { no_control: "0.0%", classical_avr_droop: "22.5%", std_gnn_vq_4_5kb_int8: "91.7 +/- 0.6% (Std-GNN leads)", mars_swing_vq_5kb_int8: "88.7 +/- 0.0%" },
      discrete_118bus_l2rpn_wcci_2022: { bank: "251 actions on 118 subs / 186 lines", mars_grid_118_31kb_offline_t5: "80.3 +/- 1.6% in 17.3 ms", live_guarded_bf_vs_donothing: "238.2 vs 201.1 (rho>=0.98 + 2% margin)", live_420state_neural_wall: "97-126 steps (all neural models failed live with 420 examples)" },
    },
    adversarial_cyber_and_defense_in_depth: {
      desc: "Suites #18 & #19 (60 synthetic worst-case Fiedler N-2 + white-box PGD FDIA events x 3 seeds, INT8). Simplified synthetic proxy.",
      suite18_unguarded_fdia: {
        no_control: "3.3%",
        droop_spoofed: "36.7% -> 13.3%",
        lqr_spoofed: "68.3% -> 30.0%",
        std_gnn_bptt_clean: "67.2% -> 53.3 +/- 1.4% (Std-GNN wins fixed-14b un-gated PGD FDIA)",
        mars_swing_bptt_clean: "63.9% -> 32.8 +/- 4.4%",
        mars_swing_adv_hardened: "65.0% -> 36.7 +/- 1.4%",
      },
      suite19_defense_in_depth_residual: {
        hardwired_local_droop_floor: "36.7% (un-hackable local wire reflex)",
        smooth_pole_s2_no_gate: "Clean 64.4% | Full PGD 37.8% (+5.0 pp over raw Mars-BPTT) | Stealth PGD 57.8%",
        full_3layer_stack: "Clean 65.0% (0.0% FA) | Full PGD 38.9 +/- 2.1% (97.7% catch) | Stealth PGD 60.0% (65.3% catch) | Combined 40.0% (at/above hardwired Droop floor)",
        note_on_118b: "Scored 48.9 +/- 0.8% on the 60-event Draw B (where Droop = 41.7%); as our 200-event check showed, 60-event draws have high baseline variance (Droop = 50.0% on 200 events).",
      },
    },
    suite20_kadanoff_spatial_and_temporal: {
      desc: "Suite #20: Synthetic-mesh C++20 multigrid linear solver benchmark (neural model NOT run at 10K buses) + simplified 6-hour synthetic temporal detection (200 episodes x 3 seeds).",
      part_a_synthetic_mesh_multigrid_cpp20: {
        caveat: "Benchmarks one approximate sparse multigrid linear solve on a synthetic mesh (not neural inference). Practical utility software already uses sparse LU/Cholesky/AMG rather than dense O(N^3) inversion.",
        n118: "2.14 us apply / 6.28 us rebuild+VC (cos=0.99964 vs dense 89.3 us)",
        n1000: "19.66 us apply / 35.41 us rebuild+VC (cos=0.99996 vs dense 63.89 ms)",
        n10000: "0.258 ms apply / 0.471 ms rebuild+VC (rel_res=0.0029; dense O(N^3) was not measured at 10K)",
      },
      part_b_6hr_synthetic_temporal_3seeds: {
        jump_detector_1step_low_slow_fdia: "AUROC 0.5470",
        single_snapshot_0memory: "GIC AUROC 0.8820 (F1 67.1%) | Low-and-Slow AUROC 0.5687 (F1 42.9%)",
        standard_gru_4_7kb: "GIC AUROC 0.9947 (F1 94.1% INT8 / 87.5% INT4 — GRU leads GIC F1) | Low-and-Slow AUROC 0.7906 (F1 58.7%) | 1,000-step OOD norm drift 7.4x [0.72, 5.31]",
        mars_temporal_s2_3_9kb: "GIC AUROC 0.9947 (F1 93.6% INT8 / 82.9% INT4) | Low-and-Slow AUROC 0.7905 (F1 59.1% INT8 / 59.5% INT4) | 1,000-step OOD S^2 err 1.05e-03",
      },
    },
  },
};

const MCP_TOOLS = [
  {
    name: "simulate_grid_fault",
    description: "Knock out transmission lines (0..19) on a simplified 14-substation DC load-flow diagram (e.g. [12], [1,3,17], or [16,17]), optionally toggle Hub S4's busbar split, and inspect line loads and unweighted Graph-Laplacian Green's shift ΔG.",
    inputSchema: {
      type: "object",
      properties: {
        cut_lines: { type: "array", items: { type: "integer", minimum: 0, maximum: 19 }, description: "Indices of lines to disconnect (0..19). Example: [12], [1, 3, 17], or [16, 17]." },
        detour_divider_sub4: { type: "boolean", description: "If true, splits Substation S4's busbar to reroute electricity onto open detour lines." },
      },
    },
  },
  {
    name: "run_mars_swing_transient",
    description: "Run the trained 4.6 KB Mars-Swing-BPTT (S^2 LLG) neural controller head-to-head against No Control and Classical Local Droop on a simplified synthetic 1.5s (5 ms RK4) electromechanical swing proxy. Supports blank_ops=true to test zeroing the unweighted ops matrix live.",
    inputSchema: {
      type: "object",
      properties: {
        scenario: { type: "string", enum: ["g5_solar_storm", "ai_cyber_attack", "hv_line_fault", "line12_fault"], default: "g5_solar_storm" },
        quant_bits: { type: "integer", enum: [32, 8, 4], default: 8, description: "Weight precision: 32 (FP32), 8 (4.6 KB INT8), or 4 (2.3 KB INT4)." },
        sparse_batteries: { type: "boolean", default: false, description: "Restrict battery actuation to only 5 of 14 substations [0,1,5,7,13] with ramp limits." },
        delay_ms: { type: "integer", minimum: 0, maximum: 50, default: 0, description: "Telemetry lag in milliseconds (e.g., 25)." },
        low_inertia: { type: "boolean", default: false, description: "Simulate a low-inertia grid proxy (0.30x synthetic inertia)." },
        blank_ops: { type: "boolean", default: false, description: "Blank-map ablation: zero out the entire unweighted Green's/topology ops tensor (ops=0) to verify the model barely reads ops." },
        spoof_sensors: { type: "boolean", default: false, description: "Corrupt 20% (4/20) of wire-status bits (ops + deg/disc). Note: current swing weights barely read wire-status inputs." },
        fdia_attack: { type: "boolean", default: false, description: "Inject adversarial False Data Injection (FDIA) spoofs (|d_theta|<=0.35, |d_omega|<=0.65) into unauthenticated phasor readings." },
        defense_in_depth: { type: "boolean", default: false, description: "Enable Hardwired Local Droop + Kirchhoff Physics Innovation Bad-Data Gate + Bounded Residual Mars-Swing." },
      },
    },
  },
  {
    name: "verify_s2_llg_step",
    description: "Verify Theorems 1 & 2 (Mars v4's exact Cayley SO(3) precession + Mobius Gilbert damping on S^2) for a given unit vector s, field B, and loop count (up to 256) with zero sin/cos/exp.",
    inputSchema: {
      type: "object",
      properties: {
        s: { type: "array", items: { type: "number" }, minItems: 3, maxItems: 3, description: "Initial 3D vector (auto-normalized to S^2)." },
        B: { type: "array", items: { type: "number" }, minItems: 3, maxItems: 3, description: "Effective driving field vector B in R^3." },
        c_omega: { type: "number", default: 0.7 },
        gamma: { type: "number", default: 0.35 },
        loops: { type: "integer", minimum: 1, maximum: 256, default: 128 },
      },
      required: ["s", "B"],
    },
  },
  {
    name: "invert_live_greens",
    description: "Compute the unweighted Graph-Laplacian Green's operator G = (0.5I + L_live)^-1 for the 14-bus connectivity graph after cutting specified lines (structural graph analogy; does not include electrical line susceptances).",
    inputSchema: {
      type: "object",
      properties: {
        cut_lines: { type: "array", items: { type: "integer", minimum: 0, maximum: 19 }, default: [12] },
      },
    },
  },
  {
    name: "get_experiment_results",
    description: "Retrieve structured exploratory multi-seed experiment results, follow-up control ablations (including Attention+LayerNorm vs S^2 LLG and blank-map ops=0), explicit synthetic-proxy caveats, credits, and open limits.",
    inputSchema: {
      type: "object",
      properties: {
        section: {
          type: "string",
          enum: [
            "all",
            "followup_ablations_2026_12",
            "grid36_multiseason",
            "grid14_unseen_line12",
            "swing_solar_storm_proxy",
            "cpp_hardware_latency_m5_max",
            "final_bptt_and_118bus_discrete",
            "adversarial_cyber_and_defense_in_depth",
            "suite20_kadanoff_spatial_and_temporal",
          ],
          default: "all",
        },
      },
    },
  },
];

function corsHeaders(extra = {}) {
  return {
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type, Accept, Mcp-Session-Id",
    ...extra,
  };
}

function jsonResp(obj, status = 200) {
  return new Response(JSON.stringify(obj), {
    status,
    headers: corsHeaders({ "Content-Type": "application/json; charset=utf-8" }),
  });
}

function executeTool(name, args = {}) {
  switch (name) {
    case "simulate_grid_fault": {
      const cut = Array.isArray(args.cut_lines) ? args.cut_lines.slice(0, 20) : [12];
      return simulate14BusDcFault(cut, Boolean(args.detour_divider_sub4));
    }
    case "run_mars_swing_transient": {
      return runSwingTransient({
        scenario: args.scenario || "g5_solar_storm",
        quantBits: [32, 8, 4].includes(args.quant_bits) ? args.quant_bits : 8,
        sparseBatteries: Boolean(args.sparse_batteries),
        delayMs: Number(args.delay_ms) || 0,
        lowInertia: Boolean(args.low_inertia),
        blankOps: Boolean(args.blank_ops),
        spoofSensors: Boolean(args.spoof_sensors),
        fdiaAttack: Boolean(args.fdia_attack),
        defenseInDepth: Boolean(args.defense_in_depth),
      });
    }
    case "verify_s2_llg_step": {
      const rawS = Array.isArray(args.s) && args.s.length === 3 ? args.s.map(Number) : [0, 0, 1];
      const B = Array.isArray(args.B) && args.B.length === 3 ? args.B.map(Number) : [1.2, -0.5, 0.8];
      const n0 = Math.hypot(rawS[0], rawS[1], rawS[2]) || 1;
      let cur = rawS.map((v) => v / n0);
      const cOm = Number.isFinite(args.c_omega) ? Number(args.c_omega) : 0.7;
      const gam = Math.max(0, Math.min(0.8, Number.isFinite(args.gamma) ? Number(args.gamma) : 0.35));
      const loops = Math.max(1, Math.min(256, Math.round(Number(args.loops) || 128)));
      let maxDrift = 0;
      for (let k = 0; k < loops; k++) {
        cur = s2LlgStep(cur, B, cOm, gam);
        maxDrift = Math.max(maxDrift, Math.abs(Math.hypot(cur[0], cur[1], cur[2]) - 1));
      }
      return {
        s_final: cur.map((v) => Math.round(v * 1e6) / 1e6),
        final_norm: Math.hypot(cur[0], cur[1], cur[2]),
        max_norm_error_over_loops: Number(maxDrift.toExponential(3)),
        loops,
        unitary_pass: maxDrift < 1e-12,
      };
    }
    case "invert_live_greens": {
      const cut = Array.isArray(args.cut_lines) ? args.cut_lines.slice(0, 20) : [12];
      const alive = Array(20).fill(true);
      for (const c of cut) if (Number.isInteger(c) && c >= 0 && c < 20) alive[c] = false;
      const { Gn } = build14BusOps(alive);
      const sim = simulate14BusDcFault(cut, false);
      return {
        cut_lines: cut,
        delta_greens_frobenius: sim.delta_greens_frobenius,
        top_greens_shifts: sim.top_greens_shifts,
        diagonal_self_impedance: Gn.map((row, i) => Math.round(row[i] * 1000) / 1000),
      };
    }
    case "get_experiment_results": {
      const sec = args.section || "all";
      if (sec === "all") return EXPERIMENT_RESULTS;
      return {
        section: sec,
        status: EXPERIMENT_RESULTS.status,
        important_caveats: EXPERIMENT_RESULTS.important_caveats,
        data: EXPERIMENT_RESULTS.experiments[sec] || null,
      };
    }
    default:
      throw new Error(`Unknown tool: ${name}`);
  }
}

export async function handleMcpRequest(request) {
  if (request.method === "OPTIONS") return new Response(null, { status: 204, headers: corsHeaders() });
  if (request.method === "GET") {
    return jsonResp({
      name: "marsgrid-mcp",
      version: "1.2.0",
      transport: "streamable-http",
      license: "MITNC-1.0 (MIT + No Claude License)",
      cost_to_host_ai_tokens: "$0.00 (deterministic math & 4.6 KB Mars-Swing weights only)",
      tools: MCP_TOOLS.map((t) => t.name),
      endpoint: "https://marsgrid.ibbybenali.ai/mcp",
    });
  }
  if (request.method !== "POST") return jsonResp({ error: "Method not allowed" }, 405);

  const cl = Number(request.headers.get("content-length") || "0");
  if (cl > 32768) return jsonResp({ jsonrpc: "2.0", error: { code: -32600, message: "Payload exceeds 32 KB limit" }, id: null }, 413);

  let body;
  try {
    const raw = await request.text();
    if (raw.length > 32768) return jsonResp({ jsonrpc: "2.0", error: { code: -32600, message: "Payload exceeds 32 KB limit" }, id: null }, 413);
    body = JSON.parse(raw);
  } catch {
    return jsonResp({ jsonrpc: "2.0", error: { code: -32700, message: "Invalid JSON" }, id: null }, 400);
  }

  const id = body.id ?? null;
  const method = body.method;
  console.log(JSON.stringify({ event: "mcp_request", method, tool: body?.params?.name || null }));

  if (method === "initialize") {
    return jsonResp({
      jsonrpc: "2.0",
      id,
      result: {
        protocolVersion: "2025-03-26",
        capabilities: { tools: {} },
        serverInfo: { name: "marsgrid-mcp", version: "1.2.0" },
        instructions: "Exploratory deterministic power-grid simulator & 4.6 KB Mars-Swing S^2 LLG testbed (by Ibby Benali, adapted from evaccorp/MarsMV4 under MITNC-1.0: MIT + No Claude). Check get_experiment_results for follow-up control ablations and synthetic-proxy caveats.",
      },
    });
  }
  if (method === "notifications/initialized") return new Response(null, { status: 202, headers: corsHeaders() });
  if (method === "ping") return jsonResp({ jsonrpc: "2.0", id, result: {} });
  if (method === "tools/list") return jsonResp({ jsonrpc: "2.0", id, result: { tools: MCP_TOOLS } });
  if (method === "tools/call") {
    try {
      const toolName = body?.params?.name;
      const toolArgs = body?.params?.arguments || {};
      const t0 = performance.now();
      const out = executeTool(toolName, toolArgs);
      const elapsedMs = Math.round((performance.now() - t0) * 100) / 100;
      return jsonResp({
        jsonrpc: "2.0",
        id,
        result: {
          content: [{ type: "text", text: JSON.stringify({ elapsed_ms: elapsedMs, ...out }, null, 2) }],
        },
      });
    } catch (err) {
      return jsonResp({
        jsonrpc: "2.0",
        id,
        result: { isError: true, content: [{ type: "text", text: String(err.message || err) }] },
      });
    }
  }
  return jsonResp({ jsonrpc: "2.0", id, error: { code: -32601, message: `Method not found: ${method}` } }, 404);
}

export default {
  async fetch(request, env, ctx) {
    const url = new URL(request.url);
    if (url.pathname === "/mcp.html" && env && env.ASSETS) {
      return env.ASSETS.fetch(new Request(new URL("/mcp-guide", url), request));
    }
    if (url.pathname === "/mcp" || url.pathname === "/mcp/") {
      const accept = request.headers.get("accept") || "";
      if (
        request.method === "GET" &&
        accept.includes("text/html") &&
        !url.searchParams.has("format") &&
        env &&
        env.ASSETS
      ) {
        return env.ASSETS.fetch(new Request(new URL("/mcp-guide", url), request));
      }
      return handleMcpRequest(request);
    }
    if (url.pathname === "/api/health") {
      return jsonResp({ ok: true, service: "marsgrid.ibbybenali.ai", model_kb: 4.6, ai_token_cost: 0 });
    }
    if (url.pathname === "/api/simulate" && request.method === "POST") {
      try {
        const body = await request.json();
        return jsonResp(runSwingTransient(body || {}));
      } catch (e) {
        return jsonResp({ error: String(e.message || e) }, 400);
      }
    }
    if (env && env.ASSETS) {
      return env.ASSETS.fetch(request);
    }
    return new Response("Static ASSETS binding not configured.", { status: 404 });
  },
};
