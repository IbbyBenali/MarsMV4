# Can a 64-Kilobyte Game AI's Math Help on Power-Grid Simulators? (Plain-English Report)

> **Upfront Disclaimer:** This is an early work in progress by **Ibby Benali** (with coding, mathematical checking, and automation support from **Google Gemini / Antigravity**). I am not a power-systems engineer — I adapted the math from **[@cirnosad](https://x.com/cirnosad)'s** open-source 64 KB Othello engine (`evaccorp/MarsMV4`, `MITNC-1.0` = *MIT + No Claude License*) into fresh PyTorch and C++20 grid models (zero Othello weights reused) to see what holds up, what ties, and what breaks.

---

## Part 1: Why Power Grids Need Fast Reflexes (and Why Chatbots Can't Do It)

Think of a power grid like a city highway system where every cable is a bridge with a **100% weight limit**. When a storm knocks down one cable, electricity can't park and wait — it immediately floods neighboring bridges past 100%, tripping their safety breakers one by one in a **domino blackout**.

Inside every substation sits a switch that works like a **roundabout divider**. Flipping it routes half the traffic onto open detour bridges so overheating wires cool down — and **zero homes lose power**.

Giant cloud chatbots (LLMs) need gigabytes of memory, remote servers, and seconds to reply — far too big and slow for grid control. Today's real power grids rely on two proven tools instead:
1. **1960s Local Autopilot ("Droop"):** Every generator and battery reacts locally off the copper wire in milliseconds with zero internet. It is rock-solid and un-hackable, but **map-blind** — it doesn't know which wire broke 50 miles away.
2. **Control-Room Physics Simulators:** Exact AC power-flow checks test switch moves before flipping them. On a **36-city** grid, checking **147 curated switch moves** takes only **`0.11–0.14 seconds`** (plenty fast for 5-minute steps!). Checking all **`66,810`** moves takes ~`44 seconds`, and national grids have millions of combinations.

---

## Part 2: What We Tested — Including Important Follow-Up Checks

I built a PyTorch and C++20 adaptation of Mars v4's core building blocks (training brand-new weights from scratch) and tested it in two very different places:
1. **France's real open-source utility simulator (`Grid2Op` / `LightSim2Grid`)** — real steady-state AC power flow on 5-minute steps (14-, 36-, and 118-city grids).
2. **Simplified custom Python toy simulations** — 5-millisecond synthetic physics proxies built on IEEE wiring maps with **made-up electrical strengths, inertia, and batteries at every hub** (not real solar-storm geomagnetic physics or industrial utility testbeds).

### Two Big Reality Checks From Follow-Up Experiments
1. **The "live ripple map" wasn't doing the work:** Originally we passed an unweighted connectivity map (`G_live`) into the network as an attention hint. When we **blanked that map out completely (`ops = 0`)**, our 36-city Mars model stayed at **`233` steps** (from `233`) and our 14-city / 118-city swing model stayed at **`77%` / `49.5%`** (from `77%` / `49.3%`). That also explains why corrupting 20% of wire-status sensors caused no drop — the network barely read those wire flags!
2. **Attention vs. spinning-compass math on 36 cities:** When we first beat a standard graph network (`Std-GNN-36`, `152` steps), our Mars model had two extra ingredients: **self-attention** (letting every town talk to every other town) and **3D unit-sphere ("compass needle") math**. So we ran the missing control: we kept **Mars's exact compact bilinear attention + zoom-out layout** and swapped ONLY the sphere math for ordinary normalization (**`Attn-LN-36`, `24.7 KB`**). Result: **`Attn-LN-36` jumped to `220.6` steps (Orig12) / `224.4` (Fresh12)** — recovering most of the gain over `Std-GNN`! Meanwhile a standard off-the-shelf Transformer (`42 KB`) stalled on Orig12 (`159.0`). So most of the jump over plain graph nets came from **Mars v4's compact bilinear attention block**, with the $S^2$ sphere math adding a smaller extra margin (`232.8 / 256.8` INT8, plus stronger 36-city 4-bit retention `193.8 vs 154.2`).

---

## Part 3: What Actually Held Up — and Where Other Methods Won

### 1. Real RTE France `Grid2Op` AC Simulator (5-Minute Steps)
* **36-City Unseen Winter Emergencies (525 Spring+Summer states → zero February training data):**
  * **Plain 147-move AC Brute Force (`0.11–0.14 s`) STILL WINS OVERALL:** **`334.2`** steps (Orig 12) / **`425.8`** steps (Fresh 12 unseen). *(DoNothing = `144.8` / `154.8`.)*
  * **`24.2 KB` `Mars-Grid-36`:** **`232.8 ± 11.8`** (Orig 12) / **`256.8 ± 12.7`** (Fresh 12) — and **`232.9 / 250.5`** with a blank map (`ops = 0`).
  * **`24.7 KB` `Attn-LN-36` (Mars's exact bilinear attention, ordinary LayerNorm):** **`220.6 ± 18.8`** (Orig 12) / **`224.4 ± 19.7`** (Fresh 12) — close behind at INT8, but dropped to `154.2` at 4-bit (vs Mars's `193.8` in our 5-seed run).
  * **`42.0 KB` Standard QKV Transformer:** `159.0` (Orig 12) / `213.8` (Fresh 12).
  * **`51.0 KB` Matched-V-Cycle `Std-GNN-36` (`2.1×` bigger):** stalled at `151.6` / `186.0`.
  * **Caveat:** Every 36-city Winter test uses one February scenario with different opponent-attack seeds, and **2-step lookahead on 36 cities made things worse (`202.6` vs `232.3`)**.
* **14-Town Unseen Broken Line & Live Switching:**
  * After fixing a seeding bug (`153` unseen Line-12 breaks × 5 runs), `22 KB` `Mars-Grid-14` achieved **`90–94%`** Top-5 accuracy with half the error ("regret" `0.12–0.14` vs `0.26–0.28` for `Std-GNN`), though at **4-bit** our best Mars variant (`1-Hop`) dropped from `93.7%` to `67.8%` while `Std-GNN (1-Hop)` stayed strong (`90.5%`).
  * **Live 14-town rollouts (`DoNothing = 252.5`, `151-sim BF = 377.3`):** Uncompressed (FP32), **`Std-GNN` actually led (`423.9` vs Mars `414.7`)**; compressed (INT8), **`Mars` led (`426.3` vs `Std-GNN 407.1`)**.
  * **2-step RL lookahead (20-min cooldown, 3 seeds):** `436.9 ± 19.7` (`2.9` flips) vs 1-step `412.7 ± 19.7` (`3.9` flips) — breaker flips dropped **26%**, while the survival difference is about the same size as the `±19.7` spread across 3 runs.
* **118-City Discrete Switching (Honest Wall):** With only `420` training examples for `251` switches, *every* neural model failed live (`97–126` vs `201` DoNothing / **`238` guarded brute force**).

### 2. Simplified Custom Toy Physics Proxies (Not Real Utility EMT/GIC Simulators!)
* **Dropping a 14-Town Controller Cold Onto 118 Cities (200 synthetic shocks, 3 seeds):**
  * **1960s Local Autopilot (`Droop`):** **`50.0%`** survived.
  * **`4.6 KB` `Mars-Swing-BPTT`:** **`49.3 ± 0.8%`** (`49.5%` with blank map) — **essentially tied** with 1960s autopilot.
  * **`4.1 KB` `Std-GNN-BPTT`:** **`42.0 ± 12.7%`** across 3 seeds (`47.5%`, **`54.0%`** — *above both Mars and Droop!* — and `24.5%`).
* **Where Standard Tiny Graph AI Tied or Beat Mars on Fixed 14-Town Toy Checks:**
  * 200-event synthetic storms: **`Std-GNN 79.2%`** vs Mars `76.7%`.
  * Synthetic 3rd-order voltage drop: **`Std-GNN 91.7%`** vs Mars `88.7%` (both well above AVR+Droop `22.5%`).
  * Synthetic 80% renewables + 5 batteries (80 events; 1 event = `1.25%`): **`Std-GNN 15.8%`** > Mars `13.5–14.2%` vs LQR `11.2–12.5%` (2-event gap = noise) vs Droop `2.5%`.
  * Un-gated AI fake-sensor attack (60 events): **`Std-GNN 53.3%`** vs raw Mars `32.8–37.8%` (wrapping Mars in hardwired Droop + a physics tamper gate caught `97.7%` of aggressive spikes at `0%` false alarms and stayed at/above the `36.7%` mechanical floor; stealth attacks still require signed hardware sensors).
* **Speed, Multigrid Solver & 6-Hour Memory:**
  * Packed 4-bit C++20 weights (`2.1 KB`) ran 118 cities in `1.32 ms` on 1 CPU core (note: intermediate rotations, softmax, and activations run in standard 32-bit floating-point, not pure integer-only math).
  * A standalone 3-level multigrid linear solver solved a synthetic 10,000-node mesh in `0.47 ms` (the neural network was **not** run at 10,000 cities, and utilities already use fast sparse solvers).
  * In a simplified 6-hour heating/drift test, a `3.9 KB` Mars memory tied a `4.7 KB` GRU on AUROC (`0.995 / 0.79`), **lost on 4-bit thermal F1 (`82.9%` vs GRU `87.5%`)**, and kept `0.001` norm drift over 1,000 steps where GRU drifted `7.4×`.

---

## Part 4: Bottom Line & License Note

This early exploration does **not** prove we can "stop power-grid blackouts in 37 microseconds." What it *does* show — openly and reproducibly — is that **a 24 KB network adapted from Mars v4's compact bilinear attention and $S^2$ spinor blocks beat our graph-convolution and standard QKV Transformer baselines on RTE France's 36-city Winter task** (with Mars's bilinear attention doing most of the lift over `Std-GNN`, and $S^2$ adding a modest extra margin), while plain `0.11 s` brute force still wins overall at 36 cities and our fast storm/cyber checks remain simplified toy proxies.

**Credit & License:** Original Mars v4 engine by **[@cirnosad](https://x.com/cirnosad)** / EVAC Corporation (`github.com/evaccorp/MarsMV4`), released under **`MITNC-1.0` (`MIT + No Claude License`)** — standard MIT permissions for non-Excluded Parties, with Section 2 excluding Anthropic, PBC and Claude products/services.
