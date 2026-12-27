#!/usr/bin/env bash
set -euo pipefail

# One-command reproducible runner for the Mars v4 -> Power Grid benchmark package.
# Usage:
#   ./reproduce_all.sh --fast   # ~3 min: 14-bus prototype + all 4 C++20/NEON FP32/INT8/Packed-INT4/Kadanoff kernels
#   ./reproduce_all.sh --full   # ~3+ hours (~200 min on Apple M5 Max): ALL multi-seed, follow-up ablation, cyber-defense & context suites (zero external downloads!)

MODE="${1:---fast}"
ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
VENV_DIR="${ROOT_DIR}/.venv"

if [[ ! -d "${VENV_DIR}" ]]; then
  echo "[Setup] Creating Python venv in ${VENV_DIR}..."
  python3 -m venv "${VENV_DIR}"
  "${VENV_DIR}/bin/pip" install --upgrade pip
  "${VENV_DIR}/bin/pip" install -r "${ROOT_DIR}/requirements.txt"
fi

PY="${VENV_DIR}/bin/python"
export PYTHONPATH="${ROOT_DIR}/scripts"

echo "================================================================================"
echo "[1/3] Training 14-bus prototype & exporting weights for C++20/NEON parity..."
echo "================================================================================"
"${PY}" -u "${ROOT_DIR}/scripts/mars_grid_demo.py"
"${PY}" -u "${ROOT_DIR}/scripts/export_and_bench_cpp.py"

echo "================================================================================"
echo "[2/3] Compiling & running native C++20 FP32, INT8/Q1.15, and Packed-INT4 kernels..."
echo "================================================================================"
CXX_FLAGS=(-O3 -std=c++20 -fno-math-errno -fno-trapping-math -ffp-contract=fast)
if [[ "$(uname -m)" == "arm64" || "$(uname -m)" == "aarch64" ]]; then
  CXX_FLAGS+=(-march=armv8.2-a+dotprod)
fi
clang++ "${CXX_FLAGS[@]}" "${ROOT_DIR}/cpp/mars_grid_neon.cpp" -o "${ROOT_DIR}/cpp/mars_grid_neon"
clang++ "${CXX_FLAGS[@]}" "${ROOT_DIR}/cpp/mars_grid_e2e_int8.cpp" -o "${ROOT_DIR}/cpp/mars_grid_e2e_int8"
clang++ "${CXX_FLAGS[@]}" "${ROOT_DIR}/cpp/mars_swing_int4.cpp" -o "${ROOT_DIR}/cpp/mars_swing_int4"
clang++ "${CXX_FLAGS[@]}" "${ROOT_DIR}/cpp/kadanoff_spatial_bench.cpp" -o "${ROOT_DIR}/cpp/kadanoff_spatial_bench"
"${ROOT_DIR}/cpp/mars_grid_neon" "${ROOT_DIR}/scripts/mars_grid_14bus.bin" "${ROOT_DIR}/scripts/test_states_14bus.bin"
"${ROOT_DIR}/cpp/mars_grid_e2e_int8" "${ROOT_DIR}/scripts/mars_grid_14bus.bin" "${ROOT_DIR}/scripts/test_states_14bus.bin"
"${ROOT_DIR}/cpp/kadanoff_spatial_bench"

if [[ "${MODE}" == "--full" ]]; then
  echo "================================================================================"
  echo "[3/3] Running ALL 20 multi-seed, adversarial, defense-in-depth & context suites..."
  echo "================================================================================"
  "${PY}" -u "${ROOT_DIR}/scripts/exp_close_gaps_14bus.py"
  "${PY}" -u "${ROOT_DIR}/scripts/exp_close_w1_2x2_14bus.py"
  "${PY}" -u "${ROOT_DIR}/scripts/exp_preventive_14bus.py"
  "${PY}" -u "${ROOT_DIR}/scripts/exp_close_gap1_36bus.py"
  "${PY}" -u "${ROOT_DIR}/scripts/exp_close_w2_36bus_multiseason.py"
  "${PY}" -u "${ROOT_DIR}/scripts/exp_close_gap3_swing.py"
  "${PY}" -u "${ROOT_DIR}/scripts/exp_geomagnetic_storm.py"
  "${PY}" -u "${ROOT_DIR}/scripts/exp_close_w1_w3a_swing.py"
  "${PY}" -u "${ROOT_DIR}/scripts/exp_scale_118bus_transfer.py"
  "${PY}" -u "${ROOT_DIR}/scripts/export_and_bench_swing_cpp.py"
  "${PY}" -u "${ROOT_DIR}/scripts/exp_lqr_low_inertia.py"
  "${PY}" -u "${ROOT_DIR}/scripts/exp_mcts_2ply_grid2op.py"
  "${PY}" -u "${ROOT_DIR}/scripts/exp_bptt_physics_redteam.py"
  "${PY}" -u "${ROOT_DIR}/scripts/exp_rl_value_2ply.py"
  "${PY}" -u "${ROOT_DIR}/scripts/exp_118bus_discrete_grid2op.py"
  "${PY}" -u "${ROOT_DIR}/scripts/exp_118bus_emergency_only.py"
  "${PY}" -u "${ROOT_DIR}/scripts/exp_adversarial_grid_defense.py"
  "${PY}" -u "${ROOT_DIR}/scripts/exp_defense_in_depth_hybrid.py"
  "${PY}" -u "${ROOT_DIR}/scripts/exp_context_window_kadanoff.py"
  "${PY}" -u "${ROOT_DIR}/scripts/exp_36bus_followup_ablation.py"
  "${PY}" -u "${ROOT_DIR}/scripts/exp_36bus_attn_vs_s2.py"
  "${PY}" -u "${ROOT_DIR}/scripts/exp_118bus_200events_check.py"
else
  echo "[Done --fast] Run './reproduce_all.sh --full' to replicate all suites (~3+ hours)."
fi
