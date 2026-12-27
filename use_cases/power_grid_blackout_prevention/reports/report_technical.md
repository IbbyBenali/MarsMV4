# Testing Mars v4's Native-$S^2$ Spinor Architecture on Power-Grid Simulators: Ablations, Controls, and Open Limits

> **Author, Disclosure & License:** Early exploratory research, experimental design, and analysis by **Ibby Benali** (`github.com/IbbyBenali`), with coding, mathematical checking, and experimental automation support from **Google Gemini (Neon / Antigravity)**. Adapts equations from **Mars v4** (`evaccorp/MarsMV4`, `32,666` params) by **[@cirnosad (Korobochka)](https://x.com/cirnosad)** / EVAC Corporation into fresh PyTorch and C++20 power-grid models (zero Othello weights reused). This derivative work remains subject to **`MITNC-1.0` (`MIT + No Claude License`)** — standard MIT terms for non-Excluded Parties, with Section 2 excluding Anthropic, PBC and Claude products/services. Tested on RTE France's `Grid2Op` (`v1.13.0`) / `LightSim2Grid` (`v1.4.0`) AC simulator and simplified custom synthetic ODE proxies on an Apple M5 Max.

---

## 1. Executive Summary: What Held Up, What Tied, and What Did Not

Following controlled follow-up ablations (`results/followup_ablations_m5_max.txt`) addressing blank-map behavior, attention vs. $S^2$ sphere controls, seed-before-init reproducibility, and 200-event 118-bus variance, our empirical findings are narrow and concrete:

1. **36-Substation Zero-Shot Winter Switching (RTE France `Grid2Op` — Real AC Load Flow):**
   Trained strictly on `525` Spring + Summer states (zero February data), `24.2 KB` INT8 `Mars-Grid-36` survived **`232.8 ± 11.8`** steps (Orig 12 Winter) and **`256.8 ± 12.7`** (Fresh 12 Unseen Winter) — far ahead of a `51.0 KB` (`2.1×` larger) matched-V-cycle `Std-GNN-36` (`151.6 / 186.0`) and a `42.0 KB` standard QKV `Transformer-LN-36` (`159.0 / 213.8`).
   * **Attention vs. $S^2$ Sphere Control (`exp_36bus_attn_vs_s2.py`):** Replacing ONLY the $S^2$ unit-sphere LLG updates with ordinary `LayerNorm` inside Mars v4's exact bilinear attention + axial MLP + V-cycle block (**`Attn-LN-36`, `24.7 KB`**) already reached **`220.6 ± 18.8`** (Orig 12) / **`224.4 ± 19.7`** (Fresh 12). Thus **most of the jump over graph-convolution baselines (`152 → 221`) comes from Mars's compact bilinear attention block**, while $S^2$ LLG contributes a smaller additional edge (`+12` Orig12 within `1σ`, `+32` Fresh12, and stronger 36-bus INT4 retention `193.8` vs `154.2`).
   * **Brute-Force Reality Check:** On 5-minute steps at 36 buses, checking all `147` curated switches by AC brute force takes **`0.106–0.145 s`** and beats every neural model overall (**`334.2`** Orig12 / **`425.8`** Fresh12).
2. **Blank-Map Ablation (`ops = 0`):** Zeroing the unweighted Graph-Laplacian attention bias (`ops = 0`) left `Mars-Grid-36` nearly unchanged (`232.8 → 232.9` Orig12; `256.8 → 250.5` Fresh12) and left `Mars-Swing-BPTT` unchanged (`76.7% → 77.3%` on 14b, `49.3% → 49.5%` on 118b). Both models barely read `ops` — explaining why 20% wire-status corruption caused no drop.
3. **14-Substation Switching (`rte_case14_opponent` — Real AC Load Flow):**
   * In our seed-fixed 5-seed 2×2 ablation (`153` unseen Line-12 events), `22.2–22.3 KB` `Mars-Grid-14` achieved lower regret (`0.123–0.142`) than `Std-GNN` (`0.261–0.284`), whereas at **4-bit**, `Mars S²+1Hop` dropped from `93.7%` to `67.8% ± 31.4%` while `Std-GNN (1-Hop)` stayed strong (`90.5%`).
   * In live Top-5 Safe rollouts (`12` C1 eps × `5` seeds; `DoNothing = 252.5`, `151-sim BF = 377.3`), **uncompressed FP32 `Std-GNN` led (`423.9 ± 35.7` vs `Mars 414.7 ± 15.8`)**, whereas **compressed INT8 `Mars` led (`426.3 ± 23.4` vs `Std-GNN 407.1 ± 45.3`)**.
   * On 2-ply lookahead, 14-bus RL 2-ply (`436.9 ± 19.7` vs `412.7 ± 19.7` across 3 seeds) cut breaker flips (`2.9` vs `3.9 = -26%`) while its survival gain was roughly the size of the `±19.7` spread; on **36 buses**, 2-ply with a 1-step value head **hurt (`202.6 ± 29.0` vs `232.3 ± 21.0`)**.
4. **Simplified Synthetic Swing Proxies & 200-Event 118-Bus Check:**
   On 200 distinct 118-bus synthetic events (`3` seeds, seed-fixed), `4.6 KB` `Mars-Swing-BPTT` (`49.3 ± 0.8%`) **tied** Local Droop (`50.0%`), while `Std-GNN-BPTT` (`42.0 ± 12.7%`) spanned `47.5%`, **`54.0%`** (above Mars & Droop), and `24.5%`. On fixed 14-bus synthetic proxies, `Std-GNN` beat Mars on 200-event storms (`79.2% vs 76.7%`), 3rd-order voltage collapse (`91.7% vs 88.7%`), 80% renewables (`15.8% vs 13.5–14.2%`), and un-gated PGD FDIA (`53.3% vs 36.7%`).

### Key Methodological Caveats & Seeding Reproducibility
* **Script-to-Log Parity & RNG Seeding:** Earlier suite scripts logged in `results/verified_m5_max_logs.txt` are preserved verbatim so every logged number matches its exact script. Note that seven of those earlier scripts (`exp_close_gaps_14bus.py`, `exp_close_gap1_36bus.py`, `exp_bptt_physics_redteam.py`, `exp_adversarial_grid_defense.py`, `exp_defense_in_depth_hybrid.py`, `exp_mcts_2ply_grid2op.py`, `exp_rl_value_2ply.py`) called `torch.manual_seed` inside `train_*` *after* constructing the model, making initial weights depend on prior RNG state. All four follow-up scripts in `results/followup_ablations_m5_max.txt` (`exp_close_w1_2x2_14bus.py`, `exp_36bus_followup_ablation.py`, `exp_36bus_attn_vs_s2.py`, `exp_118bus_200events_check.py`) call `torch.manual_seed` and `np.random.seed` strictly *before* model construction.
* **Synthetic Proxies vs. Real Simulators:** Only RTE `Grid2Op` / `LightSim2Grid` solves real steady-state AC power flow (5-min steps). All sub-second swing, storm-proxy, voltage-collapse, PGD, and 6-hr temporal scripts are simplified Python proxies using real wiring graphs with synthetic parameters (no quasi-DC GIC or 3-phase EMT physics).
* **Hand-Tuned PD Teacher ≠ Physical Maximum:** Our 1-step swing teacher (`exp_close_gap3_swing.py`) is a hand-tuned PD heuristic beaten by LQR (`83.8%` vs `75.0%` on clean storms), not a physical upper bound.
* **Event Counts:** `80 events × 5 seeds` is `80` distinct events (`1/80 = 1.25%`); `1–2` event differences are statistical noise.
* **4-Bit Quantization Is Mixed:** `Mars-Grid-36` retained `193.8` vs `Attn-LN-36` `154.2` at 4-bit on 36 buses, but `Mars S²+1Hop` dropped from `93.7%` to `67.8% ± 31.4%` at 4-bit on 14 buses while `Std-GNN (1-Hop)` scored `90.5%`.

---

## 2. Adaptation of Mars v4 Primitives & Upstream Build Check

Compiling upstream `evaccorp/MarsMV4` fresh from source on Apple M5 Max passed its built-in CPU/NEON checks (`Perft(1..5)` exact, `0/0/0` endgame solver, `2.22e-16` 128-loop $S^2$ drift, `0.00` $D_4$ error) and Metal 4 suite (`399/400` parity, `297.7K bd/s`, `232.8K MCTS/s`). Live Othello tournament Elo vs Egaroucid L20 remains author-reported.

Our PyTorch/C++20 adaptation trains fresh weights from scratch using:
1. **Bounded Cayley $SO(3)$ Precession + Exact Möbius Gilbert Damping** (`PROOFS_AND_MATHEMATICS.md`, Theorems 1–2; exact norm preservation).
2. **Compact Bilinear Attention + Axial Reaction MLP** (`SpinorGridBlock`: low-rank `Mqk`/`Vmat` attention with additive bias `U_e @ ops` + bottleneck MLP `2D → 16 → 48 → 16 → D`).
3. **Unweighted Binary Graph-Laplacian `ops` (Structural Analogy Only):** Built from binary adjacency `(0.5I + L_norm)^-1` without electrical susceptances $B_{ij}$ or grounding resistances $R_g$; barely read by trained Mars models (`ops = 0` invariant).
4. **Regional 4-Zone + Hot-Node V-Cycle & Per-Substation Equivariant Head.**

---

## 3. Multi-Seed Experimental Results (Best Model Bolded Fairly Per Metric)

### 3.1 36-Substation Zero-Shot Winter Controls (`exp_36bus_followup_ablation.py` & `exp_36bus_attn_vs_s2.py`)
Real RTE `Grid2Op` AC load flow (5-minute steps), trained on `525` Spring + Summer states (zero February data), 3 seeds seeded strictly before init, INT8 Top-8 AC safety check:
* **Baselines:** `Orig 12 Winter (42..53)`: `DoNothing = 144.8`, **`Curated 147-sim AC BF (106.1 ms) = 334.2`** | `Fresh 12 Winter (1042..1053)`: `DoNothing = 154.8`, **`Curated 147-sim AC BF (144.5 ms) = 425.8`**.

| Neural Model (Top-8 Safe, INT8, ~11 ms) | Size | Off T5 / Regret | **Orig 12 Winter** | **Fresh 12 Unseen** | Blank `ops=0` (Orig / Fresh) | INT4 Orig12 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Mars-Grid-36` (Full: $S^2$ + Bilinear Attn + VC)** | **24.2 KB** | `81.7 ± 3.6%` / `0.135` | **`232.8 ± 11.8`** | **`256.8 ± 12.7`** | `232.9 / 250.5` | **`193.8 ± 32.1`** *(5-seed ref)* |
| `Mars-Grid-36` (Trained with `ops = 0`) | 24.2 KB | `83.7 ± 6.5%` / `0.121` | `219.5 ± 28.1` *(~239, ~239, ~180)* | `234.5 ± 21.6` | — | — |
| `Mars-Grid-36` (No V-Cycle / No Hot-Pool) | 24.2 KB | `80.3 ± 4.8%` / `0.197` | `212.3 ± 38.2` *(~239, ~239, ~158)* | `231.7 ± 26.8` | — | — |
| **`Attn-LN-36` (Exact Same Bilinear Attn+MLP+VC, `LN`)** | 24.7 KB | `83.3 ± 4.3%` / **`0.113`** | `220.6 ± 18.8` *(196.4, 242.2, 223.0)* | `224.4 ± 19.7` | `188.6 / 200.5` | `154.2 ± 4.0` |
| `Transformer-LN-36` (Std QKV + MLP + VC, `LN`) | 42.0 KB | **`85.0 ± 1.4%`** / `0.139` | `159.0 ± 8.4` | `213.8 ± 16.1` | `146.4 / 196.7` | `172.8 ± 20.2` |
| `Std-GNN-36` (Matched `d=48` + VC + HotPool + Green's) | 51.0 KB | `73.6 ± 5.7%` / `0.260` | `151.6 ± 3.1` | `186.0 ± 11.6` | `142.1 / 168.1` | — |
| `Std-GNN-36` (Original `d=32`, No V-Cycle) | 24.9 KB | `69.4 ± 14.2%` / `0.322` | `160.5 ± 8.4` | `194.0 ± 22.7` | — | — |

* **Earlier 5-seed reference (`exp_close_w2_36bus_multiseason.py`):** `Mars-Grid-36` `227.6 FP32 / 227.2 INT8 / 193.8 INT4` vs `Std-GNN` `151.9`, `Plain-MLP` `146.1`. Single-season `234` August states failed for all models (`~144–159`).
* **36-Bus 2-Ply Negative Result (`exp_mcts_2ply_grid2op.py`, 3 seeds):** `1-Ply Top-8 = 232.3 ± 21.0` vs `2-Ply Tree (1-step value head) = 202.6 ± 29.0`.
* **Interpretation:** Swapping $S^2$ LLG for ordinary `LayerNorm` inside Mars's exact bilinear attention block (`Attn-LN-36`) already lifts survival from `151.6` (`Std-GNN-36`) to `220.6` (with one seed hitting `242.2`), whereas standard QKV attention (`Transformer-LN-36`) stalls on Orig12 (`159.0`). Note that unlike `Mars-Grid-36`, `Attn-LN-36` *did* drop on 2 of 3 seeds when `ops=0` (`220.6 → 188.6`) and collapsed to `154.2` at INT4. Both `Trained ops=0` and `No V-Cycle` exhibited the same 2-high / 1-low pattern across 3 seeds. All 36-bus Winter runs draw from one base scenario (`Scenario_february_dummy`) across opponent-attack seeds, and curated `0.11–0.14 s` AC BF still leads overall.

### 3.2 14-Substation Seed-Fixed 2×2 Ablation & Live Rollouts (Real RTE `Grid2Op` AC)
Seeded strictly before model init across 5 seeds (`exp_close_w1_2x2_14bus.py`; `Val = 212`, `Unseen L12 = 153` events):

| Model (~22–25 KB INT8) | Val T5 (FP32 / INT4) | Unseen L12 T5 (FP32 / INT4) | Blank `ops=0` L12 | L12 Regret |
| :--- | :---: | :---: | :---: | :---: |
| **`Mars-Grid-14` ($S^2$ + 1-Hop, 22.2 KB)** | **`90.2 ± 1.1%`** / `86.8%` | **`93.7 ± 1.2%`** / `67.8 ± 31.4%` | `88.0 ± 8.8%` | **`0.1227 ± 0.0189`** |
| `Mars-Grid-14` ($S^2$ + Live Green's, 22.3 KB) | `89.7 ± 1.5%` / **`87.9%`** | `86.4 ± 7.7%` / `87.7 ± 8.8%` | `84.1 ± 9.6%` | `0.1416 ± 0.0360` |
| `Std-GNN-14` (LN + Live Green's, 23.7 KB) | `86.3 ± 4.6%` / `80.3%` | `75.4 ± 25.9%` / `72.9 ± 30.8%` | **`91.6 ± 6.3%`** | `0.2606 ± 0.1174` |
| `Std-GNN-14` (LN + 1-Hop, 24.6 KB) | `80.0 ± 4.4%` / `81.1%` | `84.2 ± 12.4%` / **`90.5 ± 8.3%`** | `52.3 ± 33.7%` | `0.2837 ± 0.2606` |

* **Live 14-Bus Switching (`exp_close_gaps_14bus.py`, `12` C1 eps × `5` seeds; `DoNothing = 252.5`, `151-sim BF = 377.3`):**
  * **Uncompressed FP32 Top-5 Safe:** **`Std-GNN-14 = 423.9 ± 35.7`** > `Mars-Grid-14 = 414.7 ± 15.8` > `Plain-MLP = 398.5 ± 19.2`.
  * **Compressed INT8 Top-5 Safe:** **`Mars-Grid-14 = 426.3 ± 23.4`** > `Std-GNN-14 = 407.1 ± 45.3` > `Plain-MLP = 403.3 ± 19.1`.
* **40-Step RL Survival 2-Ply (`exp_rl_value_2ply.py`, 3 seeds, `CD = 4`):** `436.9 ± 19.7` (`2.9` flips) vs 1-ply `412.7 ± 19.7` (`3.9` flips = `-26%` wear; survival difference comparable to `±19.7` 3-seed spread).

### 3.3 Simplified Synthetic Sub-Second Swing & 200-Event 118-Bus Check (`exp_118bus_200events_check.py`)
Single 200-event synthetic swing draw (`3` seeds seeded before init, INT8; baselines: 14b `NoCtrl = 2.0%`, `Droop = 44.0%` | 118b `NoCtrl = 16.0%`, **`Droop = 50.0%`**):

| Model (Trained Strictly on 14b) | 14b Clean (200 ev) | 14b Blank `ops=0` | 14b FULL 20% Wire Spoof | **118b Real `ops` (200 ev)** | 118b Blank `ops=0` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Mars-Swing-BPTT` (`4.6 KB`, $S^2$) | `76.7 ± 0.5%` | **`77.3 ± 0.2%`** | `77.2 ± 0.2%` | **`49.3 ± 0.8%`** *(ties Droop)* | **`49.5 ± 0.7%`** |
| `Std-GNN-BPTT` (`4.1 KB`, LN) | **`79.2 ± 0.2%`** | `69.7 ± 3.9%` | **`78.8 ± 0.6%`** | `42.0 ± 12.7%` *(47.5%, **54.0%**, 24.5%)* | `32.0 ± 2.9%` |

### 3.4 Earlier 80- & 60-Event Synthetic Proxies, 118-Bus Discrete Limit & Cyber-Defense
* **Baseline Context:** **Local Droop (+ AVR)** is the universal deployed grid backbone (0 ms local reflex, map-blind); **Riccati LQR** is an idealized centralized ceiling (`13.74 ms` re-solve on 36b, `>150 ms` on 118b).
* **14b HV Faults (`80 ev × 5`, 1-step PD clone):** `Mars` **`74.2% INT8 / 68.5% INT4`** vs `MLP` `73.2% / 59.8%`, `Droop` `56.2%`, `PD Heuristic` `77.5%`.
* **5-Bus + 25 ms Storm Proxy (`80 ev × 5`):** `Mars` `20.0%` vs `Std-GNN` `18.8%` (1-event tie), `MLP` `14.8%`, `Droop` `7.5%`, `PD Heuristic` `22.5%`.
* **Low-Inertia 80% Renewables + 5-Bus + 25 ms (`80 ev × 5`):** **`Std-GNN` led (`15.8%`)**, `Mars` `13.5–14.2%`, `LQR` `11.2–12.5%` (2-event gap = noise), `Droop` `2.5%`.
* **3rd-Order Voltage Collapse Proxy (`80 ev × 3`, blackout `V < 0.70 pu`):** **`Std-GNN-VQ` led (`91.7%`)** > `Mars-VQ` `88.7%` > `AVR+Droop` `22.5%` > `NoCtrl` `0%`.
* **118-Bus Discrete AC Switching (`l2rpn_wcci_2022`, real Grid2Op, `420` train states):** Offline T5 `80.3%` in `17.3 ms`; all neural models failed live (`97–126` vs `201.1` DoNothing / **`238.2` guarded BF**).
* **Suites #18–#19 Synthetic PGD FDIA (`60 ev × 3`):** Un-gated, **`Std-GNN` led (`53.3%`)** > `SmoothPole` `37.8%` > `Mars-Adv` `36.7%` > `LQR` `30.0%` > `Droop` `13.3%`. Full 3-layer residual stack (hardwired Droop floor `36.7%` + Kirchhoff innovation gate + Smooth-Pole Mars) caught `97.7%` of aggressive spikes (`0%` FA), holding `65.0%` clean / `60.0%` stealth / `38.9–40.0%` full (`≥36.7%` floor; stealth null-space attacks still require `IEC 62351` signing).

### 3.5 C++20 Quantized-Weight Kernels, Synthetic-Mesh Multigrid & 6-Hr Temporal Proxy
* **Precision Note:** C++20 kernels store quantized INT8 or **Packed-INT4 (`2,170` B)** linear weights and round spinor states to Q1.15, while executing LLG rotations, `SiLU`, softmax, and matrix inversion in **FP32 `float`** (not purely integer-only hardware math). Single-core Apple M5 Max timings: `Mars-Swing` FP32 / Packed-INT4 `37.2 / 49.3 µs` (14b), `142 / 196 µs` (36b), `1.19 / 1.32 ms` (118b); 80-ev C++ storm proxy `42.5%` INT4 vs `41.2%` FP32; `Mars-Grid-14` (`SDOT`) `92.8–111.0 µs` (`32/32` Top-5 parity).
* **Synthetic-Mesh Multigrid Linear Solver (`kadanoff_spatial_bench.cpp`):** Benchmarks only a standalone 3-level Jacobi V-cycle linear solve on a synthetic mesh (`6.28 µs` at 118, `35.4 µs` at 1,000, `0.471 ms` at 10,000 nodes, rel res `0.0029`) — neural model NOT run at 10,000 buses; utility solvers already use sparse LU/Cholesky/AMG.
* **6-Hr Synthetic Temporal Proxy (`exp_context_window_kadanoff.py`, `200 eps × 3`):** `3.9 KB` `Mars-Temporal-S²` tied `4.7 KB` GRU on AUROC (`0.9947` / `0.7905`; **GRU led INT4 thermal F1 `87.5%` vs `82.9%`**; Mars edged slow-FDIA F1 `59.5%` vs `58.6%` and kept `1.05e-3` drift over 1,000 OOD steps vs GRU's `7.4×` swing).

---

## 4. Open Engineering Requirements
1. **Wiring Electrical Admittance $Y_{\text{bus}}$ Into Aggregation:** Making line susceptances genuinely load-bearing (so `ops = 0` degrades performance rather than leaving it invariant).
2. **Multi-Scenario Winter & 118+-Bus Discrete Switching Scale:** Testing beyond one February scenario and scaling 118-bus discrete switching past the `420`-state data wall.
3. **Industrial 3-Phase EMT, GIC & HIL Validation:** Validating on **RTDS / OPAL-RT / PSCAD / PowerWorld GIC** alongside `IEC 62351` signed PMUs, physical GIC blocking capacitors, and deterministic AC safety verifiers.
4. **License Compliance (`MITNC-1.0`):** `evaccorp/MarsMV4` and derivative works are licensed under **`MIT + No Claude License (MITNC-1.0)`** (MIT permissions for non-Excluded Parties; Section 2 excludes Anthropic, PBC and all Claude products/services).
