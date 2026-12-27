#!/usr/bin/env node
// Automated Verification Test:
//   1. Exact PyTorch-to-JS numerical parity for REAL 4,713-param MarsSwingNet weights (n=4 states)
//   2. Full MCP JSON-RPC 2.0 protocol verification across all 5 tools + blank_ops check
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { forwardMarsSwing } from "./src/mars_swing_engine.js";
import { handleMcpRequest } from "./src/worker.js";

const __dir = path.dirname(fileURLToPath(import.meta.url));
for (const fname of ["mars_swing_engine.js", "mars_swing_weights.js"]) {
  const a = fs.readFileSync(path.join(__dir, "src", fname), "utf8");
  const b = fs.readFileSync(path.join(__dir, "public", "engine", fname), "utf8");
  assert.equal(a, b, `public/engine/${fname} is out of sync with src/${fname}!`);
}
const parity = JSON.parse(fs.readFileSync(path.join(__dir, "src", "parity_vectors.json"), "utf8"));

let maxErr = 0;
for (const c of parity) {
  const out = forwardMarsSwing(new Float32Array(c.nf), new Float32Array(c.ops), 14, 32);
  for (let i = 0; i < 14; i++) maxErr = Math.max(maxErr, Math.abs(out.u[i] - c.ref_u[i]));
  assert.ok(out.maxS2Err < 5e-6, `S^2 norm drift too high: ${out.maxS2Err}`);
}
assert.ok(maxErr < 2e-5, `PyTorch-to-JS parity failed: ${maxErr}`);
console.log(`[PASS] PyTorch-to-JS MarsSwingNet Parity (n=${parity.length}): max|dU| = ${maxErr.toExponential(2)}`);

async function rpc(method, params = {}) {
  const req = new Request("https://marsgrid.ibbybenali.ai/mcp", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ jsonrpc: "2.0", id: 1, method, params }),
  });
  const res = await handleMcpRequest(req);
  assert.equal(res.status, 200);
  return await res.json();
}

const init = await rpc("initialize");
assert.equal(init.result.serverInfo.name, "marsgrid-mcp");
const list = await rpc("tools/list");
assert.equal(list.result.tools.length, 5);
const names = list.result.tools.map((t) => t.name);
assert.ok(names.includes("get_experiment_results"), "Expected get_experiment_results tool!");
assert.ok(!names.includes("get_verified_benchmarks"), "Old get_verified_benchmarks tool must be removed!");

const t1 = JSON.parse((await rpc("tools/call", { name: "simulate_grid_fault", arguments: { cut_lines: [12], detour_divider_sub4: false } })).result.content[0].text);
assert.equal(t1.status, "OVERLOAD_DANGER");
const t1Fix = JSON.parse((await rpc("tools/call", { name: "simulate_grid_fault", arguments: { cut_lines: [12], detour_divider_sub4: true } })).result.content[0].text);
assert.equal(t1Fix.status, "STABLE");

const t2 = JSON.parse((await rpc("tools/call", { name: "run_mars_swing_transient", arguments: { scenario: "g5_solar_storm", quant_bits: 8 } })).result.content[0].text);
assert.ok(typeof t2.mars_swing.survived === "boolean");
const t2Blank = JSON.parse((await rpc("tools/call", { name: "run_mars_swing_transient", arguments: { scenario: "g5_solar_storm", quant_bits: 8, blank_ops: true } })).result.content[0].text);
assert.equal(t2Blank.config.blank_ops_ablation, true);

const t2Cyber = JSON.parse((await rpc("tools/call", { name: "run_mars_swing_transient", arguments: { scenario: "ai_cyber_attack", quant_bits: 8, fdia_attack: false } })).result.content[0].text);
assert.equal(t2Cyber.mars_swing.survived, true);
assert.equal(t2Cyber.classical_droop.survived, false);
const t2Fdia = JSON.parse((await rpc("tools/call", { name: "run_mars_swing_transient", arguments: { scenario: "ai_cyber_attack", quant_bits: 8, fdia_attack: true, defense_in_depth: false } })).result.content[0].text);
assert.equal(t2Fdia.mars_swing.survived, false);
assert.equal(t2Fdia.classical_droop.survived, false);
const t2Def = JSON.parse((await rpc("tools/call", { name: "run_mars_swing_transient", arguments: { scenario: "ai_cyber_attack", quant_bits: 8, fdia_attack: true, defense_in_depth: true } })).result.content[0].text);
assert.equal(t2Def.mars_swing.survived, true);
assert.ok(t2Def.mars_swing.physics_gate_catch_pct > 90);

const t3 = JSON.parse((await rpc("tools/call", { name: "verify_s2_llg_step", arguments: { s: [0, 0, 1], B: [1.3, -0.5, 0.8], loops: 128 } })).result.content[0].text);
assert.equal(t3.unitary_pass, true);

const t4 = JSON.parse((await rpc("tools/call", { name: "invert_live_greens", arguments: { cut_lines: [1, 3, 17] } })).result.content[0].text);
assert.ok(t4.delta_greens_frobenius > 0.1);

const t5Followup = JSON.parse((await rpc("tools/call", { name: "get_experiment_results", arguments: { section: "followup_ablations_2026_12" } })).result.content[0].text);
assert.ok(t5Followup.data.grid36_controls_3seeds_int8.mars_grid_36_full_24_2kb.includes("232.8"));
assert.ok(t5Followup.data.grid36_controls_3seeds_int8.attn_ln_36_matched_bilinear_attn_layernorm_24_7kb.includes("220.6"));
assert.ok(t5Followup.data.grid36_controls_3seeds_int8.std_gnn_36_matched_d48_plus_vcycle_hotpool_51kb.includes("151.6"));
assert.ok(t5Followup.data.swing_200event_118bus_and_spoofing_3seeds_int8.mars_swing_bptt_4_6kb.grid118_200_events.includes("49.3"));
assert.ok(Array.isArray(t5Followup.important_caveats) && t5Followup.important_caveats.length >= 4);

console.log(`[PASS] All 5 MCP JSON-RPC 2.0 Tools Verified (0 LLM calls, $0 AI cost):`);
console.log(`       simulate_grid_fault    : Line 12 cut -> ${t1.status} (${t1.max_load_pct}%) | Detour ON -> ${t1Fix.status} (${t1Fix.max_load_pct}%)`);
console.log(`       run_mars_swing         : Storm proxy peak angle Mars=${t2.mars_swing.peak_angle_spread_rad} (blank_ops=${t2Blank.mars_swing.peak_angle_spread_rad}) vs Droop=${t2.classical_droop.peak_angle_spread_rad}`);
console.log(`       defense_in_depth_19    : AI+FDIA unguarded=${t2Fdia.mars_swing.peak_angle_spread_rad} (BLK) -> Gate ON=${t2Def.mars_swing.peak_angle_spread_rad} (SURV, ${t2Def.mars_swing.physics_gate_catch_pct}% caught)`);
console.log(`       verify_s2_llg_step     : 128-loop unitarity err = ${t3.max_norm_error_over_loops}`);
console.log(`       get_experiment_results : 36b Mars=${t5Followup.data.grid36_controls_3seeds_int8.mars_grid_36_full_24_2kb}`);
