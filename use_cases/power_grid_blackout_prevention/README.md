# Use Case: Testing Mars v4's Native-$S^2$ Spinor Architecture on Power-Grid Simulators

> **Status, Credits & License:** Early exploratory research by **Ibby Benali** (`github.com/IbbyBenali`), with coding, mathematical checking, and experimental automation support from **Google Gemini (Neon / Antigravity)**. Adapts equations from **Mars v4** (`evaccorp/MarsMV4`, `32,666` params) by **[@cirnosad (Korobochka)](https://x.com/cirnosad)** / EVAC Corporation into fresh PyTorch and C++20 power-grid models (zero Othello weights reused). This derivative work remains subject to the repository's **`MITNC-1.0` (`MIT + No Claude License`)** — standard MIT terms for non-Excluded Parties, with Section 2 excluding Anthropic, PBC and Claude products/services. Tested on **RTE France's** open-source [Grid2Op](https://github.com/rte-france/Grid2Op) (`v1.13.0`) / [LightSim2Grid](https://github.com/BDonnot/lightsim2grid) (`v1.4.0`) AC simulator plus simplified custom Python synthetic ODE proxies.

---

## 1. Honest Headline: What Held Up, What Tied, and What Broke

Rather than overselling a microsecond blackout cure, here is what our controlled multi-seed experiments and follow-up ablations actually show:

1. **Strongest Replicated Result (RTE France 36-Substation Winter Switching — Real AC Load Flow):** Trained strictly on `525` Spring + Summer states (zero February data), `24.2 KB` INT8 `Mars-Grid-36` survived **`232.8 ± 11.8`** steps on the original 12 Winter episodes and **`256.8 ± 12.7`** on 12 unseen Winter episodes — substantially ahead of a **2.1× larger `51.0 KB` `Std-GNN-36`** (`151.6 / 186.0`) given identical width (`d=48`), V-cycle, and hot-node pool, and ahead of a standard QKV **`42.0 KB` `Transformer-LN-36`** (`159.0 / 213.8`). **Crucial follow-up controls:**
   * Swapping $S^2$ LLG for ordinary `LayerNorm` inside Mars v4's exact bilinear attention + axial MLP + V-cycle block (**`Attn-LN-36`, `24.7 KB`**) already recovered most of the jump over `Std-GNN-36` (**`220.6 ± 18.8`** Orig12 / **`224.4 ± 19.7`** Fresh12), showing **most of the gain over graph-convolution baselines comes from Mars's compact bilinear attention block**, with $S^2$ LLG adding a smaller further margin (`+12` Orig12 within `1σ`, `+32` Fresh12, and stronger 36-bus INT4 retention `193.8` vs `154.2`).
   * **Brute-force reality check:** On 5-minute steps at 36 buses, checking all `147` curated switches by plain AC brute force takes only **`0.106–0.145 s`** and beats *every* neural model overall (**`334.2`** Orig12 / **`425.8`** Fresh12).
2. **Blank-Map Ablation (`ops = 0`):** Zeroing the unweighted Graph-Laplacian attention bias (`ops = 0`) left `Mars-Grid-36` essentially unchanged (`232.8 → 232.9` Orig12, `256.8 → 250.5` Fresh12) and left `Mars-Swing-BPTT` unchanged (`76.7% → 77.3%` on 14b, `49.3% → 49.5%` on 118b). Our models barely read `ops` — which is also why corrupting 20% of wire-status bits caused no drop.
3. **14-Substation Switching (`rte_case14_opponent` — Real AC Load Flow):** In our seed-fixed 5-seed 2×2 ablation (`153` unseen Line-12 events), `22.2–22.3 KB` `Mars-Grid-14` had lower regret (`0.123–0.142` vs `0.261–0.284` for `Std-GNN`), while `Std-GNN (1-Hop)` outperformed `Mars (1-Hop)` at 4-bit (`90.5%` vs `67.8% ± 31.4%`). In live Top-5 Safe rollouts, **uncompressed FP32 `Std-GNN` led (`423.9` vs `Mars 414.7`)**, while **compressed INT8 `Mars` led (`426.3` vs `Std-GNN 407.1`)**. On 2-ply lookahead, 14-bus RL 2-ply (`436.9 ± 19.7` vs `412.7 ± 19.7` across 3 seeds) had a survival gain roughly the size of its `±19.7` spread (though breaker flips fell `3.9 → 2.9`), while **36-bus 2-ply hurt (`202.6` vs `232.3`)**.
4. **Simplified Synthetic Swing Proxies & 200-Event 118-Bus Check:** On a single 200-event 118-bus synthetic swing proxy, `4.6 KB` `Mars-Swing-BPTT` (`49.3 ± 0.8%`) **tied** Local Droop (`50.0%`), while `Std-GNN-BPTT` (`42.0 ± 12.7%`) varied widely across 3 seeds (`47.5%`, **`54.0%`** — above Mars & Droop — and `24.5%`). On fixed 14-bus synthetic proxies, `Std-GNN` tied or beat Mars on 200-event storms (`79.2% vs 76.7%`), voltage collapse (`91.7% vs 88.7%`), 80% renewables (`15.8% vs 13.5–14.2%`), and un-gated white-box PGD spoofing (`53.3% vs 36.7%`).

---

## 2. Complete Summary of Results (Best Model Bolded Fairly Per Metric)

All earlier reference logs live in [results/verified_m5_max_logs.txt](results/verified_m5_max_logs.txt), and all seed-fixed follow-up control logs live in [results/followup_ablations_m5_max.txt](results/followup_ablations_m5_max.txt).

> **Reproducibility & Seeding Note:** The earlier scripts logged in `results/verified_m5_max_logs.txt` are preserved verbatim so every logged number matches its exact script; note that seven of those earlier scripts (`exp_close_gaps_14bus.py`, `exp_close_gap1_36bus.py`, `exp_bptt_physics_redteam.py`, `exp_adversarial_grid_defense.py`, `exp_defense_in_depth_hybrid.py`, `exp_mcts_2ply_grid2op.py`, `exp_rl_value_2ply.py`) called `torch.manual_seed` inside `train_*` *after* model construction, so initial weights depended on prior RNG state. All four follow-up scripts logged in `results/followup_ablations_m5_max.txt` (`exp_close_w1_2x2_14bus.py`, `exp_36bus_followup_ablation.py`, `exp_36bus_attn_vs_s2.py`, `exp_118bus_200events_check.py`) call `torch.manual_seed` and `np.random.seed` strictly *before* model construction.

### A. 36-Substation Zero-Shot Winter Controls (RTE France Grid2Op — Real AC Load Flow)
Trained on `525` Spring (April) + Summer (August) states across `track1`, `icaps_2021`, `wcci_2020` (zero February data); evaluated on `Orig 12` (seeds `42..53`) and `Fresh 12` (seeds `1042..1053`) February episodes (3 seeds seeded strictly before init, INT8 Top-8 AC safety check; `exp_36bus_followup_ablation.py` & `exp_36bus_attn_vs_s2.py`).
* **Reference Baselines:**
  * `Orig 12 Winter`: `DoNothing = 144.8` | **`Curated 147-Action AC Brute Force (106.1 ms) = 334.2`**
  * `Fresh 12 Winter`: `DoNothing = 154.8` | **`Curated 147-Action AC Brute Force (144.5 ms) = 425.8`**

| Neural Model (Top-8 Safe, INT8, ~11 ms) | Size | Off Winter T5 / Reg | **Orig 12 Winter** | **Fresh 12 Unseen** | Blank `ops=0` (Orig / Fresh) | INT4 Orig12 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Mars-Grid-36` (Full: $S^2$ + Bilinear Attn + VC)** | **24.2 KB** | `81.7 ± 3.6%` / `0.135` | **`232.8 ± 11.8`** | **`256.8 ± 12.7`** | `232.9 / 250.5` | **`193.8 ± 32.1`** *(5-seed ref)* |
| `Mars-Grid-36` (Trained with `ops = 0`) | 24.2 KB | `83.7 ± 6.5%` / `0.121` | `219.5 ± 28.1` *(~239, ~239, ~180)* | `234.5 ± 21.6` | — | — |
| `Mars-Grid-36` (No V-Cycle / No Hot-Pool) | 24.2 KB | `80.3 ± 4.8%` / `0.197` | `212.3 ± 38.2` *(~239, ~239, ~158)* | `231.7 ± 26.8` | — | — |
| **`Attn-LN-36` (Same Bilinear Attn+MLP+VC, `LayerNorm`)** | 24.7 KB | `83.3 ± 4.3%` / **`0.113`** | `220.6 ± 18.8` *(196, 242, 223)* | `224.4 ± 19.7` | `188.6 / 200.5` | `154.2 ± 4.0` |
| `Transformer-LN-36` (Std QKV + MLP + VC, `LayerNorm`) | 42.0 KB | **`85.0 ± 1.4%`** / `0.139` | `159.0 ± 8.4` | `213.8 ± 16.1` | `146.4 / 196.7` | `172.8 ± 20.2` |
| `Std-GNN-36` (Matched `d=48` + VC + HotPool + Green's) | 51.0 KB | `73.6 ± 5.7%` / `0.260` | `151.6 ± 3.1` | `186.0 ± 11.6` | `142.1 / 168.1` | — |
| `Std-GNN-36` (Original `d=32`, No V-Cycle) | 24.9 KB | `69.4 ± 14.2%` / `0.322` | `160.5 ± 8.4` | `194.0 ± 22.7` | — | — |

* **Caveats:** (1) Plain `0.11–0.14 s` curated 147-sim AC brute force still beats every neural ranker on 5-minute steps; (2) all 36-bus Winter runs draw from one February scenario (`Scenario_february_dummy`) across opponent-attack seeds; (3) both `Trained ops=0` and `No V-Cycle` showed the same 2-high / 1-low seed pattern across 3 runs (`~239, ~239, 180` vs `~239, ~239, 158`); (4) on 36-bus 2-ply lookahead (`exp_mcts_2ply_grid2op.py`, 3 seeds), 2-ply with the 1-step value head **hurt** survival (`202.6 ± 29.0` vs `232.3 ± 21.0`).

### B. 14-Substation Seed-Fixed 2×2 Ablation & Live Rollouts (RTE France Grid2Op — Real AC Load Flow)
Seeded strictly before model initialization across 5 seeds (`exp_close_w1_2x2_14bus.py`; `Val = 212` Chronic-1 states, `Zero-Shot L12 = 153` unseen Line-12 events):

| Model (~22–25 KB INT8) | Val T5 (FP32 / INT4) | Unseen L12 T5 (FP32 / INT4) | Blank `ops=0` L12 | L12 Regret |
| :--- | :---: | :---: | :---: | :---: |
| **`Mars-Grid-14` ($S^2$ + 1-Hop, 22.2 KB)** | **`90.2 ± 1.1%`** / `86.8%` | **`93.7 ± 1.2%`** / `67.8 ± 31.4%` | `88.0 ± 8.8%` | **`0.1227 ± 0.0189`** |
| `Mars-Grid-14` ($S^2$ + Live Green's, 22.3 KB) | `89.7 ± 1.5%` / **`87.9%`** | `86.4 ± 7.7%` / `87.7 ± 8.8%` | `84.1 ± 9.6%` | `0.1416 ± 0.0360` |
| `Std-GNN-14` (LN + Live Green's, 23.7 KB) | `86.3 ± 4.6%` / `80.3%` | `75.4 ± 25.9%` / `72.9 ± 30.8%` | **`91.6 ± 6.3%`** | `0.2606 ± 0.1174` |
| `Std-GNN-14` (LN + 1-Hop, 24.6 KB) | `80.0 ± 4.4%` / `81.1%` | `84.2 ± 12.4%` / **`90.5 ± 8.3%`** | `52.3 ± 33.7%` | `0.2837 ± 0.2606` |

* **Live 14-Bus Switching (`exp_close_gaps_14bus.py`, `12` C1 eps × `5` seeds; `DoNothing = 252.5`, `151-sim AC BF = 377.3`):**
  * **Uncompressed FP32 Top-5 Safe:** **`Std-GNN-14 = 423.9 ± 35.7`** > `Mars-Grid-14 = 414.7 ± 15.8` > `Plain-MLP = 398.5 ± 19.2`.
  * **Compressed INT8 Top-5 Safe:** **`Mars-Grid-14 = 426.3 ± 23.4`** > `Std-GNN-14 = 407.1 ± 45.3` > `Plain-MLP = 403.3 ± 19.1`.
* **40-Step RL Survival 2-Ply (`exp_rl_value_2ply.py`, 3 seeds, 20-min cooldown):** `436.9 ± 19.7` (`2.9` flips) vs 1-ply `412.7 ± 19.7` (`3.9` flips) — breaker wear fell `-26%`, while the survival difference (`+24` steps) is roughly the size of the `±19.7` 3-seed spread.
* **4-Bit Quantization Note:** 4-bit robustness is **mixed across grids** — on 36-bus `Mars-Grid-36` held `193.8` vs `Attn-LN-36` `154.2`, whereas on 14-bus `Mars S²+1Hop` fell from `93.7%` to `67.8%` at 4-bit while `Std-GNN (1-Hop)` stayed at `90.5%`.

### C. Simplified Synthetic Sub-Second Swing, Storm Proxy & 200-Event 118-Bus Check
> **Important Scope Label:** All sub-second electromechanical, storm-proxy, voltage-collapse, and cyberattack scripts are **simplified synthetic ODE proxies**: only the wiring graph and normalized injection pattern come from IEEE/Grid2Op; line weights, inertia, damping, fault shocks, and full-bus batteries are invented (except the sparse 5-bus check), and the storm proxy models 2–3 random line trips plus 15–25% susceptance sag rather than real geomagnetic/GIC or 3-phase EMT transformer physics.

| Model (200 Distinct Events × 3 Seeds, Seed-Fixed, INT8) | 14b Clean | 14b Blank `ops=0` | 14b FULL 20% Wire Spoof | **118b Real `ops`** | 118b Blank `ops=0` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| *Baselines (200 events)* | *NoCtrl 2.0% / Droop 44.0%* | — | — | ***Droop 50.0%*** *(NoCtrl 16.0%)* | — |
| `Mars-Swing-BPTT` (`4.6 KB`, $S^2$) | `76.7 ± 0.5%` | **`77.3 ± 0.2%`** | `77.2 ± 0.2%` | **`49.3 ± 0.8%`** *(ties Droop)* | **`49.5 ± 0.7%`** |
| `Std-GNN-BPTT` (`4.1 KB`, LN) | **`79.2 ± 0.2%`** | `69.7 ± 3.9%` | **`78.8 ± 0.6%`** | `42.0 ± 12.7%` *(47.5%, **54.0%**, 24.5%)* | `32.0 ± 2.9%` |

* **Earlier 80- and 60-Event Synthetic Proxies (Explicit Event Counts; `1/80 = 1.25%`):**
  * **14b HV Faults (`80 ev × 5`, 1-step PD clone):** `Mars` **`74.2% INT8 / 68.5% INT4`** vs `MLP` `73.2% / 59.8%`, `Droop` `56.2%`, `Hand-Tuned PD Heuristic Teacher` `77.5%` *(not a physical max — LQR beat it `83.8%` vs `75.0%` on clean storms)*.
  * **5-Bus + 25 ms Storm Proxy (`80 ev × 5`):** `Mars` `20.0%` vs `Std-GNN` `18.8%` (1-event tie), `MLP` `14.8%`, `Droop` `7.5%`, `PD Heuristic` `22.5%`.
  * **Low-Inertia 80% Renewables + 5-Bus + 25 ms (`80 ev × 5`):** **`Std-GNN` led (`15.8%`)**, `Mars` `13.5–14.2%`, `LQR` `11.2–12.5%` (2-event gap = noise), `Droop` `2.5%`.
  * **3rd-Order Voltage Collapse Proxy (`80 ev × 3`, blackout `V < 0.70 pu`):** **`Std-GNN-VQ` led (`91.7%`)** > `Mars-VQ` `88.7%` > `AVR+Droop` `22.5%` > `NoCtrl` `0%`.
  * **Suites #18–#19 Synthetic PGD FDIA (`60 ev × 3`):** Un-gated, **`Std-GNN` led (`53.3%`)** > `SmoothPole` `37.8%` > `Mars-Adv` `36.7%` > `LQR` `30.0%` > `Droop` `13.3%`. Layering hardwired Droop (`36.7%` floor) + Kirchhoff innovation gate + bounded residual Mars caught `97.7%` of aggressive spikes (`0%` FA), holding `65.0%` clean / `60.0%` stealth / `38.9–40.0%` full (`≥36.7%` floor).
  * **118-Bus Discrete AC Switching (`l2rpn_wcci_2022`, real Grid2Op, `420` train states):** Offline T5 `80.3%` in `17.3 ms`, but all neural models failed live (`97–126` vs `201.1` DoNothing / **`238.2` guarded BF**).

### D. Native C++20 Kernels, Synthetic-Mesh Multigrid & 6-Hour Temporal Proxy
* **Precision note:** Our C++20 kernels store quantized INT8 or **Packed-INT4 (`2,170` bytes)** linear weights and round spinor states to Q1.15, while intermediate LLG rotations, `SiLU`, softmax, and matrix inversion execute in standard **FP32 `float`** (not purely integer-only hardware arithmetic).
* **Single-core Apple M5 Max timings:** `Mars-Swing` FP32 / Packed-INT4: `37.2 / 49.3 µs` (14b), `142 / 196 µs` (36b), `1.19 / 1.32 ms` (118b); closed-loop 80-event C++ storm proxy `42.5%` INT4 vs `41.2%` FP32. `Mars-Grid-14` (`SDOT`) `92.8–111.0 µs` (`32/32` Top-5 parity).
* **Synthetic-Mesh Multigrid Linear Solver (`kadanoff_spatial_bench.cpp`):** Benchmarks only a standalone 3-level Jacobi V-cycle linear solve on a synthetic mesh (`6.28 µs` at 118, `35.4 µs` at 1,000, `0.471 ms` at 10,000 nodes, rel residual `0.0029`) — **not** neural inference at 10,000 buses (and utilities already use fast sparse LU/Cholesky/AMG solvers).
* **6-Hour Synthetic Temporal Proxy (`exp_context_window_kadanoff.py`, `200 eps × 3`):** `3.9 KB` `Mars-Temporal-S²` tied `4.7 KB` GRU on AUROC (`0.9947` thermal / `0.7905` slow-drift; **GRU led INT4 thermal F1 `87.5%` vs `82.9%`**; Mars edged slow-drift F1 `59.5%` vs `58.6%` and kept `1.05e-3` sphere drift over 1,000 OOD steps vs GRU's `7.4×` norm swing).
* **Upstream Mars v4 Build Check (`evaccorp/MarsMV4`):** Compiling fresh from source on Apple M5 Max passed its built-in CPU/NEON checks and Metal 4 test (`399/400` parity, `297.7K bd/s`, `232.8K MCTS/s`). Live Othello tournament Elo vs Egaroucid L20 remains author-reported.

---

## 3. One-Command Local Reproduction & Directory Layout

```bash
cd use_cases/power_grid_blackout_prevention
./reproduce_all.sh --fast   # ~3 min: 14-bus prototype + all 4 C++20 kernels
./reproduce_all.sh --full   # ~3+ hours (~200 min on Apple M5 Max): ALL suites (zero external downloads!)
```

* `PROOFS_AND_MATHEMATICS.md` — Exact Cayley $SO(3)$ & Möbius Gilbert damping proofs + unweighted Graph-Laplacian caveat.
* `scripts/` — All Python experiment scripts, including seed-fixed follow-up scripts `exp_36bus_followup_ablation.py`, `exp_36bus_attn_vs_s2.py`, `exp_close_w1_2x2_14bus.py`, and `exp_118bus_200events_check.py`.
* `cpp/` — Standalone C++20/NEON kernels (`mars_grid_neon.cpp`, `mars_grid_e2e_int8.cpp`, `mars_swing_int4.cpp`, `kadanoff_spatial_bench.cpp`).
* `results/verified_m5_max_logs.txt` & `results/followup_ablations_m5_max.txt` — Verbatim earlier and follow-up Apple M5 Max logs.
* `reports/` — Plain-English report, technical report, and research notes.
* `web/` — Interactive browser lab, working draft whitepaper + PDF, and zero-AI-cost deterministic `/mcp` server (`test_engine_and_mcp.mjs`).

---

## 4. Licensing & Credits

* **Mars v4 (`evaccorp/MarsMV4`):** Authored by **[@cirnosad (Korobochka)](https://x.com/cirnosad)** / EVAC Corporation under **`MITNC-1.0` (`MIT + No Claude License`)**. Under Section 1 & Section 2 of `MITNC-1.0`, this derivative work remains subject to the No Claude Exclusion (Anthropic, PBC and Claude products/services are Excluded Parties; do not upload or connect this repository or its MCP endpoint to Claude / Anthropic services).
* **Open-Source Simulators & Libraries:** RTE France `Grid2Op` (`v1.13.0`), `LightSim2Grid` (`v1.4.0`), `pandapower` (`v3.5.6`), PyTorch, NumPy, SciPy, IEEE 14/118 wiring graphs.
