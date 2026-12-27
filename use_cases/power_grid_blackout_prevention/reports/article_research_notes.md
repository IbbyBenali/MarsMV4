# Research Notes & Revision Compendium: Mars v4 $\to$ Power-Grid Simulators

> **Author, Disclosure & License:** Exploratory research notes by **Ibby Benali** (`github.com/IbbyBenali`), with coding, mathematical checking, and automation support from **Google Gemini (Neon / Antigravity)**. Adapts equations from **Mars v4** (`evaccorp/MarsMV4`, `32,666` params) by **[@cirnosad](https://x.com/cirnosad)** / EVAC Corporation under **`MITNC-1.0` (`MIT + No Claude License`)**. Tested on **RTE France Grid2Op** (`v1.13.0`) / **LightSim2Grid** (`v1.4.0`) + simplified custom synthetic ODE proxies on Apple M5 Max.

---

## 1. Revision Log (Dec 27, 2026 — Corrections & Follow-Up Controls)

Following careful code review and controlled follow-up experiments (`results/followup_ablations_m5_max.txt`), every overclaim from our initial Dec 26 draft was corrected:

1. **Blank-Map Ablation (`ops = 0`):**
   * Zeroing unweighted Graph-Laplacian attention bias (`ops = 0`) kept `Mars-Grid-36` at `232.9` vs `232.8` (Orig12) and `Mars-Swing-BPTT` at `77.3%` vs `76.7%` (14b) and `49.5%` vs `49.3%` (118b).
   * Removed all claims that live Graph-Laplacian "ripple maps" drive results or explain `"0% drop under 20% lying wires"`.
2. **36-Bus Follow-Up Controls — Including Attention + LayerNorm vs. $S^2$ Sphere Math (`exp_36bus_followup_ablation.py` & `exp_36bus_attn_vs_s2.py`):**
   * Upgrading `Std-GNN-36` to `51.0 KB` (`2.1×` larger) with identical width (`d=48`), V-cycle, and hot-node pool still stalled at `151.6` (Orig12) / `186.0` (Fresh12).
   * **Crucial missing control (`Attn-LN-36`, `24.7 KB`):** Replacing ONLY $S^2$ LLG with ordinary `LayerNorm` inside Mars v4's exact bilinear attention + axial MLP + V-cycle block jumped to **`220.6 ± 18.8`** (Orig12: `196.4, 242.2, 223.0`) / **`224.4 ± 19.7`** (Fresh12), while a standard QKV `Transformer-LN-36` (`42.0 KB`) stalled on Orig12 (`159.0 ± 8.4`, Fresh12 `213.8`). Thus **most of the jump over `Std-GNN-36` comes from Mars's compact bilinear attention block**, with $S^2$ LLG adding a smaller extra edge (`+12` Orig12 within `1σ`, `+32` Fresh12, and 36-bus INT4 `193.8` vs `154.2`).
   * Curated `147`-action AC brute force (`0.106–0.145 s`) still beats every neural model overall (`334.2` Orig12 / `425.8` Fresh12).
   * Stopped spinning `Trained ops=0` (`~239, ~239, 180`) vs `No V-Cycle` (`~239, ~239, 158`) differently — same 2-high / 1-low pattern across 3 seeds.
3. **14-Bus FP32 vs INT8, 4-Bit Mixed Results & 2-Ply Spread:**
   * Reported **both** live 14-bus FP32 (**`Std-GNN 423.9` > `Mars 414.7`**) and INT8 (**`Mars 426.3` > `Std-GNN 407.1`**).
   * Dropped `"keeping 4-bit accuracy is the geometric benefit"`: on 14b L12, `Mars S²+1Hop` dropped `93.7% → 67.8% ± 31.4%` at INT4 while `Std-GNN (1-Hop)` scored `90.5%`.
   * Noted 14-bus RL 2-ply (`436.9 ± 19.7` vs `412.7 ± 19.7`) has a survival difference comparable to its `±19.7` spread across 3 seeds (while breaker flips fell `3.9 → 2.9`), and explicitly included the negative **36-bus 2-ply result (`202.6` vs `232.3`)** everywhere.
4. **200-Event 118-Bus Synthetic Transfer (`exp_118bus_200events_check.py`):**
   * Replaced noisy 60-event draws with a single 200-event test: `Mars-Swing-BPTT` (`49.3 ± 0.8%`) **ties** Local Droop (`50.0%`), while `Std-GNN-BPTT` (`42.0 ± 12.7%`) scored `47.5%`, **`54.0%`** (above both Mars and Droop), and `24.5%` across 3 seeds (dropped `"16× tighter"` ratio over `n=3`).
5. **Seeding Parity, Terminology, Proxies & License:**
   * Preserved earlier scripts verbatim matching `results/verified_m5_max_logs.txt` (transparently documenting the 7 scripts that called `manual_seed` after model construction), while all 4 follow-up scripts in `results/followup_ablations_m5_max.txt` set seeds strictly before model construction.
   * Corrected **`MITNC-1.0`** description everywhere to **`MIT + No Claude License`** (NOT `"non-commercial"`!), removed `"Claude Desktop"` from MCP client lists, removed `"clean-room"` (since we inspected upstream source), and removed `"independent audit"` / `"audited before publishing"`.
   * Renamed `"Oracle"` → `"Hand-Tuned PD Heuristic Teacher"`, dropped `"135,651×"`, `"400 tests"`, `"integer-only"`, `"definitive"`, `"all-time high"`, updated `reproduce_all.sh` runtime to `~3+ hours`, and renamed MCP tool `get_verified_benchmarks` → **`get_experiment_results`**.

---

## 2. Master Benchmark Ledger (Verbatim M5 Max Logs)

| Log File | Script | Key Result (Fair Winners Bolded) |
| :--- | :--- | :--- |
| `followup_ablations_m5_max.txt` | `exp_36bus_followup_ablation.py` & `exp_36bus_attn_vs_s2.py` | **36b Winter controls (3 seeds, INT8):** **Curated BF (0.11–0.14 s) = `334.2 / 425.8`** > `Mars-Grid-36` (`24.2 KB`) **`232.8 / 256.8`** (blank `ops=0`: `232.9 / 250.5`; 5-seed INT4 `193.8`) > `Attn-LN-36` (`24.7 KB`, same bilinear attn + LN) **`220.6 / 224.4`** (INT4 `154.2`) > `Transformer-LN-36` (`42 KB`, QKV) `159.0 / 213.8` > `Std-GNN-36` (`51 KB`, matched VC) `151.6 / 186.0` (DoNothing `144.8 / 154.8`). |
| `followup_ablations_m5_max.txt` | `exp_close_w1_2x2_14bus.py` | **Seed-fixed 14b 2×2 (5 seeds, 153 L12 ev):** `Mars S²+1Hop` **`90.2%` Val / `93.7%` L12** (INT4 `67.8%`, reg **`0.123`**); `Mars S²+Green` `89.7% / 86.4%` (INT4 `87.7%`, BlankOps `84.1%`, reg `0.142`); `Std-GNN` `80.0–86.3% / 75.4–84.2%` (INT4 **`90.5%`** 1-Hop, BlankOps **`91.6%`** Green, reg `0.261–0.284`). |
| `followup_ablations_m5_max.txt` | `exp_118bus_200events_check.py` | **200-ev synthetic swing (3 seeds, INT8):** 118b: **`Droop 50.0%`** ≈ `Mars` `49.3 ± 0.8%` (`ops=0`: `49.5%`) vs `Std-GNN` `42.0 ± 12.7%` (`47.5%, 54.0%, 24.5%`). 14b: **`Std-GNN 79.2%`** > `Mars` `76.7%` (`ops=0`: `77.3%`, full spoof `77.2%`). |
| `verified_m5_max_logs.txt` | `exp_close_gaps_14bus.py`, `exp_rl_value_2ply.py`, `exp_mcts_2ply_grid2op.py` | **14b live switching (Grid2Op):** DoNothing `252.5`, 151-sim BF `377.3`; **FP32: `Std-GNN 423.9` > `Mars 414.7`**; **INT8: `Mars 426.3` > `Std-GNN 407.1`**; 14b RL 2-ply (CD=4) `436.9 ± 19.7` (`2.9` flips) vs 1-ply `412.7 ± 19.7` (`3.9` flips); **36b 2-ply hurt (`202.6` vs `232.3`)**. |
| `verified_m5_max_logs.txt` | `exp_close_gap3_swing.py`, `exp_geomagnetic_storm.py`, `exp_lqr_low_inertia.py`, `exp_bptt_physics_redteam.py` | **Earlier 80-ev synthetic proxies:** 5-bus storm: `Mars 20.0%` vs `Std-GNN 18.8%` (1-ev tie) vs `PD Heuristic 22.5%` & `Droop 7.5%`. 80% renew 5-bus: **`Std-GNN 15.8%`** > `Mars 13.5–14.2%` vs `LQR 11.2–12.5%`. Voltage proxy: **`Std-GNN-VQ 91.7%`** > `Mars-VQ 88.7%` > `AVR+Droop 22.5%`. |
| `verified_m5_max_logs.txt` | `exp_118bus_discrete_grid2op.py` & `exp_118bus_emergency_only.py` | **118b discrete switching (Grid2Op, 420 train):** Offline T5 `80.3%` (`17.3 ms`); all neural models failed live (`97–126` vs `201.1` DoNothing / **`238.2` guarded BF**). |
| `verified_m5_max_logs.txt` | `exp_adversarial_grid_defense.py` & `exp_defense_in_depth_hybrid.py` | **60-ev synthetic PGD FDIA:** Un-gated: **`Std-GNN 53.3%`** > `SmoothPole 37.8%` > `Mars-Adv 36.7%` > `LQR 30%` > `Droop 13.3%`. 3-layer residual stack: `65.0%` clean (`0%` FA), `60.0%` stealth, `38.9–40.0%` full (`97.7%` catch, `≥36.7%` Droop floor). |
| `verified_m5_max_logs.txt` | `kadanoff_spatial_bench.cpp` & `exp_context_window_kadanoff.py` | **10K synthetic mesh solver & 6-hr proxy:** Standalone multigrid solve `0.471 ms` at 10K nodes (neural net NOT run at 10K); 6-hr AUROC tie (`0.9947 / 0.7905`; **GRU led INT4 thermal F1 `87.5% vs 82.9%`**; Mars 1K-step drift `1.05e-3` vs GRU `7.4×`). |
