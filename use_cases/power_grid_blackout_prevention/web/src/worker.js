// Cloudflare Worker for marsgrid.ibbybenali.ai
// Serves static website (public/) + Public Zero-AI-Cost Remote Streamable-HTTP MCP Server at /mcp!
// Runs REAL trained 4.6 KB Mars-Swing S^2 LLG + Live Green's weights in pure JS (<1 ms/call, $0 AI token cost).

import {
  build14BusOps,
  runSwingTransient,
  s2LlgStep,
  simulate14BusDcFault,
} from "./mars_swing_engine.js";

const VERIFIED_BENCHMARKS = {
  author: "Ibby Benali",
  ai_assistance_disclosure: "Independent audit, experimental design, and analysis by Ibby Benali with coding and mathematical verification support from Google Gemini (Neon / Antigravity).",
  original_engine_credit: "@cirnosad (Korobochka) / EVAC Corporation (github.com/evaccorp/MarsMV4, x.com/cirnosad, MITNC-1.0)",
  simulators_credit: "RTE France Grid2Op v1.13.0 & LightSim2Grid v1.4.0, Pandapower v3.5.6, IEEE 14/118 Test Cases",
  experiments: {
    grid36_multiseason: {
      desc: "36-substation regional grid (66,810 actions), 525 Spring+Summer states -> 60 zero-shot Winter rollouts (5 seeds)",
      donothing: 144.8,
      curated_bf_147sims: 334.2,
      mars_grid_36_int8_24kb: "227.2 +/- 17.7 (83.3% offline T5, 0.2% INT8 loss, 11.3 ms, >4.5 sigma breakout)",
      std_gnn_36_same_greens: "151.9 +/- 10.6 (72.6% offline T5, 2.3x worse regret)",
      plain_mlp_36: "146.1 +/- 2.4",
    },
    grid14_unseen_line12: {
      desc: "14-substation zero-shot unseen Line-12 outage (n=153 x 5 seeds = 765 evals) + 60 live rollouts",
      mars_grid_14_equiv_22kb: { live_top5_safe_int8: "426.3 +/- 23.4 (beats 151-sim BF 377.3)", unseen_l12_top5: "91.8 +/- 6.7%", regret: "0.122 +/- 0.015" },
      std_gnn_14_equiv: { live_top5_safe_int8: "407.1 +/- 45.3", unseen_l12_top5: "76.7 +/- 14.6%", regret: "0.413 +/- 0.314" },
      plain_mlp_14: { live_top5_safe_int8: "403.3 +/- 19.1", unseen_l12_top5: "55.9 +/- 23.9%", regret: "0.269 +/- 0.340" },
    },
    swing_solar_storm_realistic: {
      desc: "Sub-second 2nd-order swing equation + G5 Solar Storm (400 zero-shot runs/model)",
      hv_faults_int8_int4: { mars_swing_4_6kb: "74.2 +/- 0.6% (INT8), 68.5 +/- 2.9% (INT4 2.3 KB)", plain_mlp_10_5kb: "73.2% (INT8), 59.8 +/- 8.9% (INT4)", droop: "56.2%", oracle: "77.5%" },
      g5_storm_realistic_5bus_25ms: { mars_swing_4_6kb: "20.0 +/- 0.0% (89% of oracle, 2.67x droop)", std_gnn_4_1kb: "18.8 +/- 0.8%", plain_mlp: "14.8 +/- 1.8%", droop: "7.5%", oracle: "22.5%" },
      low_inertia_80pct_renewables_realistic: { mars_swing: "13.5-14.2%", std_gnn: "15.8%", lqr_riccati: "11.2-12.5%", droop: "2.5%" },
    },
    cross_grid_14_to_118: {
      desc: "Zero-shot cross-grid size transfer (trained strictly on 14 buses -> dropped cold on 36 & 118 buses, 300 runs/grid)",
      grid_36bus: { mars_swing_1step_int8: "49.3 +/- 2.5% (beats Droop 43.3%)", mars_swing_bptt_int8: "69.4 +/- 1.6% (+26.1 pp vs Droop!)", std_gnn_1step_same_greens: "35.7 +/- 15.0%", plain_mlp: "Cannot execute (fixed N=14)" },
      grid_118bus: { mars_swing_1step_int8: "34.7 +/- 5.7% (+25 pp vs GNN 9.7% on Draw A, Droop 60.0%)", mars_swing_bptt_int8: "46.1 +/- 0.8% on Draw B (BEATS Droop 41.7% while Std-GNN collapses 33.3 +/- 17.8%); 50.0% on Draw A (+15.3 pp over 1-step, vs Droop 60.0%)", plain_mlp: "Cannot execute (fixed N=14)" },
    },
    cpp_hardware_latency_m5_max: {
      live_greens_inv_us: { bus14: 0.45, bus36: 16.73, bus118: 466.16 },
      mars_swing_packed_int4_2_12kb: { bus14_us: 49.25, bus36_us: 195.51, bus118_ms: 1.321, true_cpp_g5_storm_survival: "42.5% (vs 41.2% FP32/INT8)", s2_norm_err: "3.04e-05" },
      mars_grid_14bus_e2e_true_int8_q15: { latency_us: "92.8-111.0", top5_parity: "32/32", s2_norm_err: "2.37e-05" },
      mars_v4_metal4_gpu_m5_max: { parameters: "32,666 (63.80 KB Q1.15 / 31.90 KB INT8)", status: "ALL PASS (CPU + METAL)", parity_n400: "399/400 Top1 (mean|dV|=4.69e-04)", mma_forward_b256: "0.860 ms (297.7 K boards/sec)", cold_mcts_50ms_18t: "11,657 sims in 50.07 ms (232.8 K sims/sec)" },
    },
    final_bptt_redteam_and_rl: {
      desc: "End-to-end 40-step differentiable RK4 physics BPTT (no heuristic teacher), 20% spoofed wire sensors, 3rd-order voltage collapse (V<0.70 pu), RL survival 2-ply tree with breaker cooldown, and 118-bus discrete AC switching",
      bptt_14bus_std_g5: { lqr_riccati: "83.8%", mars_swing_bptt_int8: "82.1 +/- 0.6%", std_gnn_bptt_int8: "83.8 +/- 0.0%" },
      bptt_20pct_lying_wire_sensors: { mars_swing_bptt_int8: "82.1 +/- 0.6% (0.0% degradation!)", std_gnn_bptt_int8: "83.8 +/- 0.0% (0.0% degradation!)" },
      bptt_low_inertia_realistic_5bus_25ms: { lqr_riccati: "11.2%", mars_swing_bptt_int8: "13.8 +/- 1.8% (beats LQR!)", std_gnn_bptt_int8: "13.8 +/- 0.0% (beats LQR!)" },
      bptt_zero_shot_14_to_118bus: { droop_118: "41.7%", mars_swing_bptt_int8: "46.1 +/- 0.8% (BEATS 118-Bus Droop zero-shot!)", std_gnn_bptt_same_greens: "33.3 +/- 17.8% (failed Droop, 22x worse variance!)" },
      bptt_zero_shot_14_to_36bus: { droop_36: "43.3%", mars_swing_bptt_int8: "69.4 +/- 1.6% (+26.1 pp vs Droop)", std_gnn_bptt_same_greens: "71.1 +/- 0.8%" },
      voltage_collapse_3rd_order_v070: { no_control: "0.0%", classical_avr_droop: "22.5%", mars_swing_vq_5kb_int8: "88.7 +/- 0.0% (3.94x AVR+Droop, 0% INT8 loss)", std_gnn_vq_4_5kb_int8: "91.7 +/- 0.6%" },
      rl_survival_2ply_breaker_cooldown4: { donothing: 252.5, bf_151sims: 377.3, one_ply_cooldown4: "412.7 +/- 19.7 (3.9 flips)", two_ply_rl_cooldown4: "436.9 +/- 19.7 (+24.2 steps, 2.9 flips = -26% breaker wear!)" },
      discrete_118bus_l2rpn_wcci_2022: { bank: "251 actions on 118 subs / 186 lines", mars_grid_118_31kb_offline_t5: "80.3 +/- 1.6% in 17.3 ms (16-20x faster than BF)", live_guarded_bf_vs_donothing: "238.2 vs 201.1 (rho>=0.98 + 2% margin)", live_420state_neural_wall: "97-126 steps (proves 10K+ states/RL needed for live 118-bus switching)" },
    },
    adversarial_ai_attack_defense: {
      desc: "Suite #18: Defensive benchmark against a malicious AI coordinating worst-case N-2 choke-point cuts (Threat 1) + white-box PGD FDIA PMU sensor spoofing (Threat 2: |d_theta|<=0.35, |d_omega|<=0.65) + 20% corrupted wire-status bits (Threat 3), 3 seeds INT8",
      no_control: { threat1: "3.3%", threat2_fdia: "3.3%" },
      classical_droop: { threat1: "36.7%", threat2_fdia: "13.3% (-23.3 pp)" },
      classical_riccati_lqr: { threat1: "68.3%", threat2_fdia: "30.0% (-38.3 pp)" },
      mars_swing_bptt_clean: { threat1: "63.9 +/- 1.6%", threat2_fdia: "32.8 +/- 4.4%", threat3_combined: "33.9 +/- 5.2% (0% wire-spoof loss)" },
      mars_swing_adv_minimax_hardened: { threat1: "65.0 +/- 0.0%", threat2_fdia: "36.7 +/- 1.4% (beats LQR & 2.8x Droop)", threat3_combined: "37.2 +/- 1.6% (0% wire-spoof loss)" },
      std_gnn_bptt_clean: { threat1: "67.2 +/- 0.8%", threat2_fdia: "53.3 +/- 1.4% (-13.9 pp; most FDIA-resistant on fixed 14-bus!)", threat3_combined: "49.4 +/- 1.6%" },
      honest_security_finding: "Both 4 KB graph defenders beat LQR (30.0%) and 2.8-3.7x beat Droop (13.3%) under active white-box AI attacks. Notably, LayerNorm Std-GNN resisted fixed-14b white-box PGD sensor spoofing better (53.3% vs 36.7%) because S^2 unit-normalization amplifies input Jacobians near zero-equilibrium, whereas S^2 dominates 14->118 scale transfer and 36-bus Winter. Cryptographic PMU authentication (IEC 62351) + physics state estimation remain mandatory against AI attackers.",
    },
    suite19_defense_in_depth_residual: {
      desc: "Suite #19: Empirical proof of 3-layer Defense-in-Depth (Hardwired Local Droop + Kirchhoff Physics Innovation Gate + Bounded Residual Smooth-Pole S^2 Mars-Swing, 4.6 KB INT8, 3 seeds) on exact Suite #18 attacks + 14->118 zero-shot transfer",
      smooth_pole_s2_clean_no_gate: { threat1: "64.4 +/- 0.8%", threat2_full_pgd: "37.8 +/- 3.4% (+5.0 pp over raw Mars-BPTT without adv training!)", threat2_stealth_pgd: "57.8 +/- 0.8%", zero_shot_118bus: "46.7 +/- 0.0%" },
      smooth_pole_s2_adv_no_gate: { threat1: "65.6 +/- 0.8%", threat2_full_pgd: "37.2 +/- 2.1%", threat2_stealth_pgd: "62.8 +/- 2.1%", zero_shot_118bus: "48.3 +/- 0.0%" },
      full_defense_in_depth_residual: {
        threat1_clean_n2: "65.0 +/- 0.0% (0.0% gate false-alarm rate!)",
        threat2a_full_pgd_035_065: "38.9 +/- 2.1% (97.7% FDIA catch rate! Strictly above hardwired Droop 36.7% floor & LQR 30.0%)",
        threat2b_stealth_sub_alarm_012_024: "60.0 +/- 0.0% (65.3% catch rate; +23.3 pp above hardwired Droop!)",
        threat3_full_pgd_plus_20pct_wires: "40.0 +/- 1.4% (0% extra wire-spoof drop!)",
        zero_shot_14_to_118bus: "48.9 +/- 0.8% (NEW ALL-TIME HIGH! +7.2 pp over 118b Droop 41.7% & +15.6 pp over Std-GNN 33.3%)",
      },
    },
    suite20_kadanoff_context_windows: {
      desc: "Suite #20: Demonstrating Mars v4's Kadanoff spatial O(N) scaling to 10,000 substations (C++20) and multi-hour S^2 temporal context window (6-hr GIC transformer heating + low-and-slow FDIA, 3 seeds)",
      part_a_cpp20_spatial_scaling_1core: {
        n118_buses: "Exact O(N^3)=89.3 us | Kadanoff O(N)=2.14 us apply / 6.28 us full rebuild+VC (14.2x faster, cos=0.99964)",
        n1000_buses: "Exact O(N^3)=63.89 ms | Kadanoff O(N)=19.66 us apply / 35.41 us full rebuild+VC (1,804x faster, cos=0.99996)",
        n10000_continental_buses: "Exact O(N^3)=~63.9 s | Kadanoff O(N)=0.258 ms apply / 0.471 ms full rebuild+VC (135,651x faster, rel_res=0.0029!)",
      },
      part_b_6hr_temporal_s2_context_3seeds: {
        jump_detector_1step_low_slow_fdia: "AUROC 0.5470 (blind to +0.007 rad/step stealth drift)",
        single_snapshot_0memory: "GIC Pre-Trip AUROC 0.8820 (F1 67.1%) | Low-and-Slow FDIA AUROC 0.5687 (F1 42.9%)",
        standard_gru_4_7kb: "GIC AUROC 0.9947 (F1 94.1% INT8 / 87.5% INT4) | Low-and-Slow AUROC 0.7906 (F1 58.7%) | 1,000-step OOD norm drift [0.72, 5.31] (7.4x swing)",
        mars_temporal_s2_3_9kb: "GIC AUROC 0.9947 (F1 93.6% INT8 / 82.9% INT4) | Low-and-Slow AUROC 0.7905 (F1 59.1% INT8 / 59.5% INT4, edges GRU!) | 1,000-step OOD S^2 err 1.05e-03!",
      },
    },
  },
};

const MCP_TOOLS = [
  {
    name: "simulate_grid_fault",
    description: "Knock out any transmission lines (0..19) on the 14-substation grid (e.g. [12] for storm fault, [1,3,17] for G5 Solar Storm, or [16,17] for Suite #18 worst-case Fiedler N-2 AI cyberattack), optionally toggle Hub S4's roundabout detour divider (busbar split), and inspect line loads, overloads, and live Green's matrix shift ΔG.",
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
    description: "Run the REAL trained 4.6 KB Mars-Swing-BPTT (S^2 LLG + Live Green's) neural controller head-to-head against No Control and Classical Local Droop on a 1.5s (5 ms RK4) post-fault electromechanical transient—including Suite #18's worst-case AI cyber-physical choke-point attack (ai_cyber_attack) and forged PMU sensor spoofing (fdia_attack).",
    inputSchema: {
      type: "object",
      properties: {
        scenario: { type: "string", enum: ["g5_solar_storm", "ai_cyber_attack", "hv_line_fault", "line12_fault"], default: "g5_solar_storm" },
        quant_bits: { type: "integer", enum: [32, 8, 4], default: 8, description: "Weight precision: 32 (FP32), 8 (4.6 KB INT8), or 4 (2.3 KB INT4)." },
        sparse_batteries: { type: "boolean", default: false, description: "Restrict battery actuation to only 5 of 14 substations [0,1,5,7,13] with ramp limits." },
        delay_ms: { type: "integer", minimum: 0, maximum: 50, default: 0, description: "SCADA/PMU communication lag in milliseconds (e.g., 25)." },
        low_inertia: { type: "boolean", default: false, description: "Simulate an 80% renewable low-inertia grid (0.30x spinning inertia)." },
        spoof_sensors: { type: "boolean", default: false, description: "Corrupt 20% (4/20) of live wire-status telemetry fed to Mars-Swing (cyber-spoofing red-team test)." },
        fdia_attack: { type: "boolean", default: false, description: "Suite #18 Threat 2: Inject adversarial False Data Injection (FDIA) spoofs (|d_theta|<=0.35, |d_omega|<=0.65) into unauthenticated PMU phasor readings." },
        defense_in_depth: { type: "boolean", default: false, description: "Suite #19: Enable Hardwired Local Droop + Kirchhoff Physics Innovation Bad-Data Gate + Bounded Residual Mars-Swing to catch FDIA spoofing live." },
      },
    },
  },
  {
    name: "verify_s2_llg_step",
    description: "Verify Theorem 1 & 2 (Mars v4's exact Cayley SO(3) precession + Mobius Gilbert damping on S^2) for a given unit vector s, field B, and loop count (up to 256) with zero sin/cos/exp.",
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
    description: "Compute the live Graph-Laplacian Green's operator G = (0.5I + L_live)^-1 for the 14-bus grid after cutting specified lines.",
    inputSchema: {
      type: "object",
      properties: {
        cut_lines: { type: "array", items: { type: "integer", minimum: 0, maximum: 19 }, default: [12] },
      },
    },
  },
  {
    name: "get_verified_benchmarks",
    description: "Retrieve structured multi-seed verified experimental benchmarks across all 20 suites, hardware latencies, credits, and honest limitations from Ibby Benali's Mars v4 -> Power Grid study.",
    inputSchema: {
      type: "object",
      properties: {
        section: { type: "string", enum: ["all", "grid36_multiseason", "grid14_unseen_line12", "swing_solar_storm_realistic", "cross_grid_14_to_118", "cpp_hardware_latency_m5_max", "final_bptt_redteam_and_rl", "adversarial_ai_attack_defense", "suite19_defense_in_depth_residual", "suite20_kadanoff_context_windows"], default: "all" },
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
    case "get_verified_benchmarks": {
      const sec = args.section || "all";
      if (sec === "all") return VERIFIED_BENCHMARKS;
      return { section: sec, data: VERIFIED_BENCHMARKS.experiments[sec] || null };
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
      version: "1.0.0",
      transport: "streamable-http",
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
        serverInfo: { name: "marsgrid-mcp", version: "1.0.0" },
        instructions: "Deterministic power-grid blackout & geomagnetic storm lab powered by real 4.6 KB Mars-Swing S^2 LLG + Live Green's weights (by Ibby Benali, based on evaccorp/MarsMV4).",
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
