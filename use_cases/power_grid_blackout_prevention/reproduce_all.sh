#!/usr/bin/env bash
set -euo pipefail

# One-command reproducible runner for the Mars v4 -> Power Grid benchmark suite.
# Usage:
#   ./reproduce_all.sh --fast   # ~3 min: 14-bus prototype + C++20/NEON & INT8/Q1.15 kernel
#   ./reproduce_all.sh --full   # ~50 min: ALL 5-seed publication suites (zero external downloads!)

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
echo "[2/3] Compiling & running native C++20 FP32 + true INT8/Q1.15 integer kernels..."
echo "================================================================================"
CXX_FLAGS=(-O3 -std=c++20 -fno-math-errno -fno-trapping-math -ffp-contract=fast)
if [[ "$(uname -m)" == "arm64" || "$(uname -m)" == "aarch64" ]]; then
  CXX_FLAGS+=(-march=armv8.2-a+dotprod)
fi
clang++ "${CXX_FLAGS[@]}" "${ROOT_DIR}/cpp/mars_grid_neon.cpp" -o "${ROOT_DIR}/cpp/mars_grid_neon"
clang++ "${CXX_FLAGS[@]}" "${ROOT_DIR}/cpp/mars_grid_e2e_int8.cpp" -o "${ROOT_DIR}/cpp/mars_grid_e2e_int8"
"${ROOT_DIR}/cpp/mars_grid_neon" "${ROOT_DIR}/scripts/mars_grid_14bus.bin" "${ROOT_DIR}/scripts/test_states_14bus.bin"
"${ROOT_DIR}/cpp/mars_grid_e2e_int8" "${ROOT_DIR}/scripts/mars_grid_14bus.bin" "${ROOT_DIR}/scripts/test_states_14bus.bin"

if [[ "${MODE}" == "--full" ]]; then
  echo "================================================================================"
  echo "[3/3] Running FULL 5-seed multi-run publication suites..."
  echo "================================================================================"
  "${PY}" -u "${ROOT_DIR}/scripts/exp_close_gaps_14bus.py"
  "${PY}" -u "${ROOT_DIR}/scripts/exp_close_w1_2x2_14bus.py"
  "${PY}" -u "${ROOT_DIR}/scripts/exp_preventive_14bus.py"
  "${PY}" -u "${ROOT_DIR}/scripts/exp_close_gap1_36bus.py"
  "${PY}" -u "${ROOT_DIR}/scripts/exp_close_w2_36bus_multiseason.py"
  "${PY}" -u "${ROOT_DIR}/scripts/exp_close_gap3_swing.py"
  "${PY}" -u "${ROOT_DIR}/scripts/exp_geomagnetic_storm.py"
  "${PY}" -u "${ROOT_DIR}/scripts/exp_close_w1_w3a_swing.py"
else
  echo "[Done --fast] Run './reproduce_all.sh --full' to replicate all 5-seed suites."
fi
