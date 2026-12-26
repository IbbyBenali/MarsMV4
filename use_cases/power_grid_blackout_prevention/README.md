# Real-Time Power-Grid Blackout & Geomagnetic Storm Stabilization with Mars v4's $S^2$ LLG + Graph-Laplacian Green's Math

> **Attribution & License Compliance:** This use case translates the mathematical primitives of **Mars v4** (`MarsV4_H4_MasterV4_L26`, `32,666` params) authored by **`@cirnosad` (Korobochka)** and published by **EVAC Corporation (`evaccorp/MarsMV4`)** under the repository's [LICENSE](../../LICENSE) (`MITNC-1.0`). Power-network AC simulations use **RTE France's** open-source **Grid2Op** (`v1.13.0`) and **LightSim2Grid** (`v1.4.0`) packages with **zero external dataset downloads required** for full replication.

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

### D. Native C++20 / ARM64 NEON End-to-End & True Bit-Accurate INT8/Q1.15 Kernel (1 Apple M5 Max Core)
* Live Green's inversion `(0.5I + L_live)^-1`: **`0.51 µs`** (`14×14`), **`17.01 µs`** (`36×36`), **`0 µs`** cached between outages.
* End-to-End 14-Bus Fault FP32 (`2× inv14 + NEON forward`): **`86.10 µs`** (`32/32` PyTorch Top-1 parity, `max|dLogit| = 2.38e-06`).
* End-to-End 14-Bus Fault **True INT8-Weight + Q1.15-State (`ARMv8.2 SDOT`)**: **`110.95 µs`** (`9,013 states/s`, **`32/32` RefTop1-in-Top5 parity**, $S^2$ `|norm-1| = 2.37e-05`).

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
* `reports/` — Full [Technical Report](reports/report_technical.md), [Plain-English Report](reports/report_average_joe.md), and standalone [Interactive Explainer Dashboard](reports/mars_grid_interactive_explainer.html).
* `scripts/` & `cpp/` — Self-contained, portable Python & C++20 benchmarks (with scalar x86_64 fallback alongside ARM64 NEON/SDOT).
* `results/verified_m5_max_logs.txt` — Exact reference output logs from Apple M5 Max.

**Explicit Engineering Limits:** Grid2Op models 5-minute steady-state AC load flow, and our swing/G5 solar-storm suite is an electromechanical + susceptance-sag proxy—not a 3-phase harmonic transformer-saturation EMT simulation. Production grid deployment still requires multi-season regional datasets (`10K–100K+` states), RTDS/OPAL-RT/PSCAD hardware-in-the-loop certification, physical GIC neutral-blocking capacitors/batteries, and mandatory deterministic safety verification before any breaker action.
