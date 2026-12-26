# Real-Time Power-Grid Blackout & Geomagnetic Storm Stabilization with Mars v4's $S^2$ LLG + Graph-Laplacian Green's Math

> **Author & Acknowledgments:** Independent code audit, experimental design, and analysis conducted by **Ibby Benali** (`github.com/IbbyBenali`), with coding, mathematical verification, and experimental automation support from **Google Gemini (Neon / Antigravity)**. This use case translates the mathematical primitives of **Mars v4** (`MarsV4_H4_MasterV4_L26`, `32,666` params) authored by **`@cirnosad` (Korobochka)** (https://x.com/cirnosad) and published by **EVAC Corporation (`evaccorp/MarsMV4`)** under the repository's [LICENSE](../../LICENSE) (`MITNC-1.0`). Power-network AC simulations use **RTE France's** open-source **Grid2Op** (`v1.13.0`), **LightSim2Grid** (`v1.4.0`), **pandapower** (`v3.5.6`), **PyTorch**, **NumPy**, **SciPy**, and the **IEEE 14/118** open test cases with **zero external dataset downloads required**.

---

## 1. Why Mars v4's Equations Map Directly to Electrical Power Grids

While Large Language Models require gigabytes of RAM and seconds of latency, electrical power grids are governed by coupled phase oscillators on a live admittance graph—the exact mathematical structure inside [src/marsv4_cpu_ref.h](../../src/marsv4_cpu_ref.h):

| Mars v4 Primitive (`src/marsv4_cpu_ref.h`) | AC Power-Grid & GIC Physics | Clean-Room Grid Translation |
| :--- | :--- | :--- |
| Unit spinors $\mathbf{s}_{i,h} \in S^2$ + Cayley–Möbius LLG (`d_s2_llg`) | Coupled bus phase/frequency oscillators $(\theta_i, \omega_i, V_i)$ | `H = 12–16` unit spinors/substation, zero LayerNorm, `2.37e-05` Q1.15 norm error |
| Analytical Green's operators $(0.5I + L)^{-1}$ (`BuildCanonicalOperators`) | AC admittance matrix $Y_{\text{bus}}$ & quasi-DC GIC resistance Laplacian | **Dynamic** $G_{\text{live}} = (0.5I + L_{\text{live}})^{-1}$ recomputed in **`0.51 µs`** (`14×14`) / **`17.01 µs`** (`36×36`) on line trips |
| 3 matter-screened ray-gauge link masks | Line thermal loading regimes ($\rho = I / I_{\max}$) | 3 live edge-gauge masks (normal, hot $\rho \ge 0.80$, overloaded $\rho \ge 0.98$) |
| 2-Level Kadanoff V-Cycle (`64 -> 17 -> 64`) | Local substations $\leftrightarrow$ regional balancing zones | Regional $SO(3)$ V-Cycle (`N -> zones + hot-pool + global -> N`) |
| Per-square equivariant readout + exact alpha–beta solver | Substation busbar switching + AC / N-1 power-flow verifier | Per-substation equivariant head + Top-$K$ LightSim2Grid AC safety check |

See [PROOFS_AND_MATHEMATICS.md](PROOFS_AND_MATHEMATICS.md) for complete formal proofs (exact $S^2$ unitarity of Cayley–Möbius LLG, dyadic step-halving, Graph-Laplacian Green's isomorphism to AC DC-flow & quasi-DC GIC networks) and [REFERENCES.md](REFERENCES.md) for full literature citations.

---

## 2. Headline Reproducible Benchmarks (5 Independent Seeds, Apple M5 Max)

All scripts run deterministically across **5 seeds (`101, 202, 303, 404, 505`)** with zero external dataset downloads. Verbatim logs from our reference run are preserved in [results/verified_m5_max_logs.txt](results/verified_m5_max_logs.txt).

### A. 36-Substation Regional Grid Multi-Season Scaling (`525` Spring+Summer $\to$ `60` Zero-Shot Winter Rollouts)
`l2rpn_neurips_2020_track1` + `l2rpn_icaps_2021` + `l2rpn_wcci_2020` (identical 36-substation, 59-line grid, `66,810` unitary bus splits $\to$ `~44 s` exhaustive BF; **zero February data in training**). Baselines: `DoNothing = 144.8/864`, `Curated AC BF (147 sims, 104.9 ms) = 334.2/864`.

| Model (Top-8 Safe) | Params (`INT8`) | Latency | Offline Winter T5 / Regret | **Live 60-Ep Winter FP32** | **Live 60-Ep Winter INT8** | **Live 60-Ep Winter INT4** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Mars-Grid-36` ($S^2$ + Green's + V-Cycle)** | **`24.2 KB`** | `11.3 ms` | **`83.3 ± 4.1%` / `0.153 ± 0.027`** | **`227.6 ± 17.1`** | **`227.2 ± 17.7`** *(`0.2%` loss)* | **`193.8 ± 32.1`** |
| `Std-GNN-36` (LN + **Exact Same Green's**) | `24.9 KB` | `7.7 ms` | `72.6 ± 12.0%` / `0.355 ± 0.097` | `150.7 ± 11.2` | `151.9 ± 10.6` | `155.3 ± 17.9` |
| `Std-GNN-36` (LN + 1-Hop) | `22.3 KB` | `7.4 ms` | `67.0 ± 12.0%` / `0.376 ± 0.103` | `152.7 ± 6.2` | `151.7 ± 6.5` | `158.3 ± 10.3` |
| `Plain-MLP-36` (LN, No Graph) | `30.6 KB` | `6.3 ms` | `77.8 ± 3.2%` / `0.249 ± 0.084` | `146.8 ± 2.2` | `146.1 ± 2.4` | `151.1 ± 10.7` |

> **Note on Data Scale (`234` vs `525` states):** With only `234` August-only states (`scripts/exp_close_gap1_36bus.py`), *none* of the models broke out of `DoNothing` (`~144–159`). Scaling to `525` Spring+Summer states (`scripts/exp_close_w2_36bus_multiseason.py`) yielded a **`>4.5σ` breakout exclusively for `Mars-Grid-36`**, even when `Std-GNN-36` received the exact same 8 live Green's matrices.

### B. 14-Substation Equivariant Switching (`60` Live Rollouts) & Zero-Shot Unseen Line-12 (`765` Evals/Model)
`rte_case14_opponent` (`scripts/exp_close_gaps_14bus.py` & 2×2 ablation `scripts/exp_close_w1_2x2_14bus.py`). Baselines: `DoNothing = 252.5`, `151-sim AC BF = 377.3`.

| Model | Params (`INT8`) | Offline C1 T5 | **Live Top-5 Safe (INT8)** | **Zero-Shot Line-12 T5 (`n=153×5`)** | **Zero-Shot L12 Regret** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Mars-Grid-14-Equiv` ($S^2$ + Green's)** | **`22.3 KB`** | **`90.1 ± 0.4%`** | **`426.3 ± 23.4`** *(beats 151-sim BF!)* | **`91.8 ± 6.7%`** | **`0.1221 ± 0.0154`** |
| `Std-GNN-14-Equiv` (LN + 1-Hop) | `24.6 KB` | `78.0 ± 14.6%` | `407.1 ± 45.3` | `76.7 ± 14.6%` | `0.4129 ± 0.3135` |
| `Plain-MLP-14` (LN) | `25.9 KB` | `87.1 ± 4.8%` | `403.3 ± 19.1` | `55.9 ± 23.9%` | `0.2690 ± 0.3400` |

### C. Sub-Second IEEE-14 Swing-Equation & G5 Solar/Geomagnetic Storm Cascades (`400` Zero-Shot Runs/Model)
`scripts/exp_close_gap3_swing.py`, `scripts/exp_geomagnetic_storm.py`, and 2×2 + realistic hardware suite `scripts/exp_close_w1_w3a_swing.py` (5-bus sparse batteries `[0,1,5,7,13]`, `25 ms` PMU delay, Gaussian PMU noise, ramp-rate limits):

| Controller | Params (`INT8` / `INT4`) | Zero-Shot HV Faults (`INT8` / `INT4`) | Ideal G5 Solar Storm (`INT8`) | **Realistic 5-Bus + 25 ms + Noise G5 Storm (`INT8`)** |
| :--- | :---: | :---: | :---: | :---: |
| No Control / Classical Droop / Oracle | — | `10.0%` / `56.2%` / `77.5%` | `3.8%` / `33.8%` / `53.8%` | `3.8%` / **`7.5%`** / **`22.5%`** |
| **`Mars-Swing` ($S^2$ + Live Green's)** | **`4.6 KB` / `2.3 KB`** | **`74.2 ± 0.6%`** / **`68.5 ± 2.9%`** | `43.8 ± 1.1%` | **`20.0 ± 0.0%`** *(89% of Oracle!)* |
| `Std-GNN-Swing` (LN + Live Green's) | `4.1 KB` / `2.1 KB` | — | `44.5 ± 1.3%` | `18.8 ± 0.8%` |
| `Plain-MLP-Swing` (LN, No Graph) | `10.5 KB` / `5.2 KB` | `73.2 ± 1.0%` / `59.8 ± 8.9%` | `31.8 ± 1.9%` *(< Droop!)* | `14.8 ± 1.8%` |

### D. Native C++20 / ARM64 NEON, Packed-INT4 (`2.12 KB`) & Mars v4 M5 Max Metal 4 GPU
* **Mars v4 M5 Max 40-Core Metal 4 GPU (Compiled Fresh from Source):** **`TEST RESULT (CPU + METAL): ALL PASS`**, `399/400` Metal-vs-CPU Top-1 parity (`mean|dV| = 4.69e-04`), **`297.7 K boards/sec`** forward (`0.860 ms/batch` of 256), **`232.8 K MCTS sims/sec`** (`11,657` sims in `50.07 ms` on 18 solver threads).
* Live Green's inversion `(0.5I + L_live)^-1`: **`0.45 µs`** (`14×14`), **`16.73 µs`** (`36×36`), **`466.16 µs`** (`118×118`), **`0 µs`** cached between outages.
* End-to-End 14-Bus Fault FP32 / **True INT8-Weight + Q1.15 (`ARMv8.2 SDOT`)**: **`86.10 µs`** / **`92.8–110.95 µs`** (`32/32` RefTop1-in-Top5 parity, $S^2$ `|norm-1| = 2.37e-05`).
* **True Bit-Accurate Packed-INT4 (`2,170 bytes = 2.12 KB`) `Mars-Swing` (`cpp/mars_swing_int4.cpp`):** **`37.2 / 49.3 µs`** (14b), **`142 / 196 µs`** (36b), **`1.185 / 1.321 ms`** (118-bus, 186 lines); TRUE C++ closed-loop 80-event G5 storm = **`42.5%` Packed-INT4** vs. `41.2%` FP32/INT8 ($S^2$ err `3.04e-05`).

### E. End-to-End Differentiable Physics (`BPTT`), Red-Team Stress Suite, RL Survival 2-Ply Search & 118-Bus Discrete Switching
* **End-to-End 40-Step RK4 Physics `BPTT` (`scripts/exp_bptt_physics_redteam.py`, Zero Heuristic Teacher, 3 Seeds, INT8):**
  * **14-Bus G5 Storm (`LQR = 83.8%`):** `Mars-Swing-BPTT` (`4.6 KB`) = **`82.1 ± 0.6%`**, `Std-GNN-BPTT` (`4.1 KB`) = **`83.8 ± 0.0%`**. Under **Realistic Low-Inertia 5-Bus + 25 ms + Noise (`LQR = 11.2%`)**, BOTH beat `LQR` (`13.8 ± 1.8%` / `13.8 ± 0.0%`).
  * **Zero-Shot `14 → 36` & `14 → 118` Buses (Definitive $S^2$ Unitarity Proof):** `Mars-Swing-BPTT` hit **`69.4 ± 1.6%`** on 36-bus (`Droop = 43.3%`) and **`46.1 ± 0.8%`** on 118-bus—**beating 118-bus Local Droop (`41.7%`) zero-shot**—while `Std-GNN-BPTT` (LN + *same* Green's) **collapsed to `33.3 ± 17.8%`** (`22×` worse variance!).
  * **Red-Team Blind Spot B (20% Lying / Cyber-Spoofed Wire Sensors):** **`0.0%` degradation** (`82.1% → 82.1%`).
  * **Red-Team Blind Spot C (3rd-Order Coupled Voltage Collapse, $V_i < 0.70\text{ pu}$):** `NoCtrl = 0.0%`, `AVR + Droop = 22.5%`, **`Mars-Swing-VQ` (`5.0 KB` INT8) = `88.7 ± 0.0%`** (**`3.94×` AVR+Droop**, `0%` INT8 loss), `Std-GNN-VQ` (`4.5 KB` INT8) = `91.7 ± 0.6%`.
* **40-Step RL Survival Value Head + Breaker-Wear Cooldown=4 (`scripts/exp_rl_value_2ply.py`):** 14-bus survival jumped from `412.7 ± 19.7` (1-ply cooldown, `3.9` flips) to **`436.9 ± 19.7` steps** (**+24.2 steps**, **+59.6** over 151-sim AC BF `377.3`) while **cutting physical breaker flips by `26%` (`2.9` vs. `3.9`)**.
* **118-Bus Discrete AC Switching (`l2rpn_wcci_2022`, `251` Actions — `scripts/exp_118bus_discrete_grid2op.py` & `exp_118bus_emergency_only.py`):** `Mars-Grid-118` (`31.0 KB` INT8) hit **`80.3 ± 1.6%` offline Top-5** in `17.3 ms` (`16–20×` faster than `282–371 ms` BF); live cooldown tests proved an emergency-only guard (`rho >= 0.98 + 2% margin`) lifts BF to `238.2` vs. `201.1` DoNothing while confirming `420` supervised states are below the `10K+`/RL scaling threshold for live 118-bus discrete switching (`97–126` steps).
* **Suite #18 — Adversarial AI Cyber-Physical Grid Defense (`scripts/exp_adversarial_grid_defense.py`, 3 Seeds, INT8):** Pit an active malicious AI coordinating worst-case N-2 choke-point cuts (Threat 1) + white-box PGD False Data Injection sensor spoofing (Threat 2: `|Δθ| ≤ 0.35`, `|Δω| ≤ 0.65`) + 20% corrupted wire-status bits (Threat 3):
  * `No Control = 3.3%`, `Classical Droop`: `36.7% → 13.3%` (`-23.3 pp`), `Classical Riccati LQR`: `68.3% → 30.0%` (`-38.3 pp`).
  * **`Mars-Swing-Adv` (Minimax Hardened `4.6 KB` INT8):** `65.0 ± 0.0%` (Threat 1) → **`36.7 ± 1.4%`** (Threat 2) → **`37.2 ± 1.6%`** (Threat 3 — **beats `LQR`, `2.8×` Droop, `0%` extra wire-spoof loss**).
  * **`Std-GNN-BPTT` (`4.1 KB` INT8):** `67.2 ± 0.8%` → **`53.3 ± 1.4%`** (Threat 2) → **`49.4 ± 1.6%`** (Threat 3 — honestly discovering a sharp trade-off: LayerNorm smooths fixed-14b white-box PGD sensor attacks better because $S^2$ unit-normalization amplifies input Jacobians near zero-equilibrium, whereas $S^2$ dominates `14 → 118` scale transfer and 36-bus Winter; cryptographic PMU signing IEC 62351 + state estimation remain mandatory against AI attackers).
* **Suite #19 — Defense-in-Depth Residual Control + Kirchhoff Bad-Data Gate + Smooth-Pole $S^2$ (`scripts/exp_defense_in_depth_hybrid.py`, 3 Seeds, INT8):**
  * Singularity-free Cayley–Möbius North-Pole $S^2$ lift (`Mars-Swing-SmoothPole`, `4.6 KB`, `0` extra params) lifted raw un-gated white-box PGD survival by `+5.0 pp` (`32.8% → 37.8 ± 3.4%`) and zero-shot 118-bus transfer to `46.7 ± 0.0%` (`48.3 ± 0.0%` minimax hardened).
  * **Full 3-Layer Defense-in-Depth Stack (`Hardwired Local Droop + Kirchhoff Innovation Bad-Data Gate + Bounded Residual 4.6 KB Mars-Swing`):** **`65.0 ± 0.0%`** clean N-2 (`0.0%` false-alarm rate!), **`38.9 ± 2.1%`** under full `0.35/0.65` white-box PGD (**`97.7%` FDIA catch rate**, never falling below Hardwired Local Droop's `36.7%` floor!), **`60.0 ± 0.0%`** under stealthy sub-alarm PGD (`0.12/0.24`), **`40.0 ± 1.4%`** under combined full FDIA + `20%` wire spoofing, and a **new all-time high `48.9 ± 0.8%` zero-shot on 118-bus** (`+7.2 pp` above 118b Droop `41.7%`!).
* **Suite #20 — Kadanoff $O(N)$ Spatial Scaling to `10,000` Substations & Multi-Hour $S^2$ Temporal Context Window (`cpp/kadanoff_spatial_bench.cpp` & `scripts/exp_context_window_kadanoff.py`):**
  * **Part A (C++20 Continental Spatial Scaling, 1 CPU core):** Exact $O(N^3)$ Green's inversion explodes from `89.3 µs` (`118b`) to `63.89 ms` (`1,000b`) and `~63.9 s` (`10,000b`). A 3-level **Hierarchical Kadanoff $O(N)$ V-Cycle** runs **`1,000` substations in `19.66 µs` apply / `35.41 µs` full rebuild+VC (`1,804×` faster, `0.99996` cosine)** and **`10,000` continental substations in `0.258 ms` apply / `0.471 ms` full rebuild+VC (`135,651×` faster, `rel_res = 0.0029`)**!
  * **Part B (6-Hour Multi-Scale $S^2$ Temporal Context Window, `3` seeds):** While a 1-step jump detector (`AUROC 0.5470`) and Single-Snapshot AI (`AUROC 0.5687`, GIC `F1 67.1%`) fail on hidden cumulative buildup, a **`3.9 KB` `Mars-Temporal-S²`** context window hits **`0.9947` AUROC (`93.6%` F1)** on 15–30 min pre-trip GIC transformer heating (tying `4.7 KB` GRU) and **`0.7905` AUROC (`59.1–59.5%` F1, edging GRU)** on low-and-slow boiling-the-frog FDIA, while staying locked on $S^2$ over 1,000 continuous OOD steps (`1.05e-03` drift vs. GRU's `7.4×` norm swing `[0.72, 5.31]`).

---

## 3. One-Command Replication

```bash
cd use_cases/power_grid_blackout_prevention

# Quick verification (~3 min): C++20/NEON + INT8/Q1.15 kernel + 14-bus prototype + swing demo
./reproduce_all.sh --fast

# Full publication 5-seed replication (~50 min on modern multi-core CPU; zero external downloads)
./reproduce_all.sh --full
```

---

## 4. Repository Layout & Honest Scope Limitations

* `PROOFS_AND_MATHEMATICS.md` — Formal proofs, equations, and exact line references to `src/marsv4_cpu_ref.h`.
* `REFERENCES.md` — Complete bibliography (Mars v4, RTE France Grid2Op/LightSim2Grid, IEEE-14, 1989 Hydro-Québec GIC, Lie-group integrators).
* `reports/` — Full [Technical Report](reports/report_technical.md), [Plain-English Report](reports/report_average_joe.md), and [Complete Research Notes](reports/article_research_notes.md).
* `web/` — Full static website & interactive 20-suite lab (`web/public/index.html`, `article.html`, `whitepaper.html`, `mars-grid-whitepaper.pdf`, `mcp.html`) plus zero-AI-cost remote MCP server (`web/src/worker.js`, `web/local_dev_server.mjs`).
* `scripts/` & `cpp/` — Self-contained, portable Python & C++20 benchmarks (with scalar x86_64 fallback alongside ARM64 NEON/SDOT).
* `results/verified_m5_max_logs.txt` — Exact reference output logs from Apple M5 Max.

**Explicit Engineering Limits:** Grid2Op models 5-minute steady-state AC load flow, and our swing/G5 solar-storm suite is an electromechanical + susceptance-sag proxy—not a 3-phase harmonic transformer-saturation EMT simulation. Production grid deployment still requires multi-season regional datasets (`10K–100K+` states), RTDS/OPAL-RT/PSCAD hardware-in-the-loop certification, physical GIC neutral-blocking capacitors/batteries, and mandatory deterministic safety verification before any breaker action.
