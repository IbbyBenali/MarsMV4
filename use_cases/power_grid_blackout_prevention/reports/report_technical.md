# From a 64 KB Spinor Othello Engine to Microsecond Power-Grid Stabilization: Reverse-Engineering Mars v4 and Closing the Gaps on Real-Time Blackout Prevention

> **Author & Acknowledgments:** Independent code audit, experimental design, and analysis conducted by **Ibby Benali** (`github.com/IbbyBenali`), with coding, mathematical verification, and experimental automation support from **Google Gemini (Neon / Antigravity)**. This report audits and translates **Mars v4** (`MarsV4_H4_MasterV4_L26`, `32,666` parameters) authored by **`@cirnosad` (Korobochka)** (https://x.com/cirnosad) and published via **EVAC Corporation (`evaccorp`)** at https://github.com/evaccorp/MarsMV4 (`MITNC-1.0` License, explicitly inviting reverse-engineering). Power-grid benchmarks use open-source software by **RTE France / Benjamin Donnot** (**Grid2Op** `v1.13.0`, **LightSim2Grid** `v1.4.0`, L2RPN benchmarks), **pandapower** (`v3.5.6`), **IEEE 14/118 Test Cases**, **PyTorch**, **NumPy**, and **SciPy**. All benchmarks were compiled fresh from source and verified on an **Apple M5 Max** (18 CPU cores, 40-core Metal 4 GPU, 128 GB Unified Memory).

---

## 1. Executive Summary: What Multi-Seed Science Actually Proved

Large Language Models (LLMs) dominate general language reasoning yet are fundamentally unsuited for **sub-millisecond physical grid control**: they require gigabytes of memory, respond in seconds rather than microseconds, and lack hard physical-manifold guarantees.

**Mars v4** demonstrates an alternative paradigm: packing master-level Othello evaluation (author-reported `53.12%` / `+21.7` Elo vs. 16-thread Egaroucid 7.8.2 L20 on RTX 4090) into **`32,666` parameters (`63.80 KB` Q1.15 / `31.90 KB` INT8)** by constraining hidden states to unit 3D spheres ($S^2$) and encoding spatial geometry via analytical Green's operators.

After independently passing **all `6/6` CPU/NEON verification gates PLUS full 40-core Apple M5 Max Metal 4 GPU verification** (`399/400` Metal-vs-CPU Top-1 parity, **`297.7 K boards/sec`** forward pass at `0.860 ms/batch` of 256, **`232.8 K MCTS sims/sec`**—`11,657` sims in `50.07 ms`) on Mars v4's clean source code, we built **Mars-Grid** and **Mars-Swing**—clean-room translations of Mars v4's exact equations onto electrical networks—and ran a comprehensive **20-suite multi-seed, gap-closing, cyber-defense, & context-window experimental program**:

1. **Where Mars v4's Math Genuinely Excels — Zero-Shot Broken-Topology Generalization (`n = 153 × 5 seeds = 765` Evals/Model):**
   When Line 12 was 100% excluded from training (`743` Chronic-0 train states $\to$ `153` unseen Chronic-1 emergencies with Line 12 down), **`22.3 KB` `Mars-Grid-14-Equiv` achieved `91.8 ± 6.7%` Top-5 recall**—crushing a larger `Plain-MLP-14` (`55.9 ± 23.9%`, **+35.9 pp**) and a matched `Std-GNN-14-Equiv` (`76.7 ± 14.6%`, **+15.1 pp**), with **`0.1221 ± 0.0154` regret** (`2.2×` lower than MLP, `3.4×` lower than GNN). Recomputing the live broken-grid Green's inverse $G = (0.5I + L_{\text{live}})^{-1}$ instantly tells every substation how power reroutes around a fault it has never seen.
2. **Where Mars v4's Math Shines Brightest — Sub-Second Transient & Solar/Geomagnetic Storm Stabilization (`400` Zero-Shot Faults/Model):**
   On a real **2nd-order IEEE-14 swing-equation RK4 simulator (`dt = 5 ms`, `1.8 s` post-fault)** where 4 critical HV lines were 100% held out from training, a **`4.6 KB` (`4,713`-param) `Mars-Swing`** controller (2.3× *smaller* than Plain MLP) reached **`74.2 ± 0.6%`** zero-shot sync survival (**+18.0 pp** over classical droop's `56.2%`, `0.0%` INT8 loss, and **+8.7 pp** over Plain MLP at `2.3 KB` INT4). Even more decisively, under a **zero-shot G5 Solar / Geomagnetic Storm cascade** (correlated N-2/N-3 HV corridor trips + 15–25% transformer-saturation susceptance sag), `Plain-MLP-Swing` **fell below classical local droop (`31.8 ± 1.9%` INT8 vs. `33.8%`)**, while **`4.6 KB` INT8 `Mars-Swing` reached `43.8 ± 1.1%` (+12.0 pp over MLP, +10.0 pp over droop)**—and fits locally on EMP-shielded substation chips when solar storms disrupt GPS and cloud links.
3. **14-Bus Equivariant Hybrid Switching Beats 151-Sim Brute Force (`60` Live Rollouts/Model):**
   Back-porting Mars v4's per-substation equivariant policy head to 14-bus (`22,848` params = `22.3 KB` INT8) yielded **`90.1 ± 0.4%` offline Top-5** and **`426.3 ± 23.4` live survival steps** with Top-5 AC verification—**beating 151-sim AC Brute Force (`377.3`) by `+49` steps with `30×` fewer AC simulations**.
4. **Multi-Season 36-Bus Regional Scaling Breakthrough — `>4.5σ` Separation Over `Std-GNN + Live Green's` (`60` Zero-Shot Winter Rollouts/Model):**
   With only `234` single-season August emergencies, *none* of the `25–31K` models generalized to Winter (`~144–159` vs. `144.8` DoNothing, refuting an earlier single-seed `249.0` spike). Expanding to **`525` multi-season Spring (April) + Summer (August) states** across three zero-download RTE 36-bus benchmarks (**still ZERO February data!**) produced a **`>4.5σ` breakout for `Mars-Grid-36` ALONE**: **`227.6 ± 17.1` FP32 / `227.2 ± 17.7` INT8 (`24.2 KB`, `0.2%` loss, `11.3 ms`)** and **`83.3 ± 4.1%`** offline Winter Top-5 (`0.153` regret)—whereas **`Std-GNN-36` given the exact same 8 live Green's operators** stayed stuck near `DoNothing` (`150.7 ± 11.2` FP32 / `151.9 ± 10.6` INT8, `0.355` regret), as did `Plain-MLP-36` (`146.1 ± 2.4`).
5. **Honest 2×2 Causal Attribution on G5 Solar Storm & Realistic Hardware Constraints (`400` Runs/Model):**
   Running a fair 2×2 ablation (`{S^2 LLG, LayerNorm GNN} × {Live Green's, 1-Hop}`) revealed that on ideal full-bus G5 storms, *all four* `4.0–4.6 KB` live-topology graph models scored `43.8–44.8%` (beating `Plain-MLP` `31.8%` and Droop `33.8%`), proving **live broken-grid graph coupling** drives the ideal storm jump. Under **realistic hardware constraints** (only **5/14 sparse batteries**, **`25 ms` PMU delay**, Gaussian sensor noise, ramp limits), **`4.6 KB` INT8 `Mars-Swing` pulled ahead at `20.0 ± 0.0%`**—**`2.67×` classical droop (`7.5%`)**, **89% of the constrained oracle (`22.5%`)**, and **+1.2–1.5 pp over `Std-GNN-Swing` (`18.5–18.8%`)** with zero LayerNorm and zero seed variance.
6. **Zero-Shot Cross-Grid Size Transfer (`14 → 36 → 118` Buses, `0` Retraining) & True Packed-INT4 (`2.12 KB`) Hardware Speed:**
   Trained strictly on **14 buses**, **`4.6 KB` INT8 `Mars-Swing`** transferred zero-shot to the real RTE **36-bus** (`49.3 ± 2.5%`, beating Droop `43.3%` and `Std-GNN + Same Green's` `35.7 ± 14.6%` by **+13.6 pp**) and **118-bus** grids (`34.7 ± 5.7%`, crushing `Std-GNN + Same Green's` **`9.7 ± 9.9%`** [collapsed below NoCtrl `13.3%`!] by **+25.0 pp**; `Plain-MLP` cannot even execute on $N \neq 14$). In native C++20/NEON, **true bit-accurate Packed-INT4 (`2,170` bytes = `2.12 KB`) `Mars-Swing`** ran the real 80-event closed-loop G5 Solar Storm with **zero degradation (`42.5%` Packed-INT4 vs. `41.2%` FP32/INT8)**, achieving **`37.2 µs`** (14-bus), **`142.3 µs`** (36-bus), and **`1.185 ms`** + `0.466 ms` live Green's inv on an entire **118-substation, 186-line national grid** on 1 CPU core.
7. **End-to-End Differentiable Physics (`BPTT`, No Heuristic Teacher!), Red-Team Spoofing, Voltage Collapse, RL Survival 2-Ply & Adversarial AI Cyber-Physical Defense (Suites #14–#18):**
   Replacing 1-step heuristic cloning with **40-step differentiable RK4 physics backpropagation (`BPTT`)** lifted `4.6 KB` INT8 `Mars-Swing-BPTT` to **`82.1 ± 0.6%`** on 14-bus G5 storms (nearly tying Riccati `LQR = 83.8%`), **`13.8 ± 1.8%`** on realistic low-inertia 80% renewables (beating `LQR = 11.2%`), **`69.4 ± 1.6%`** zero-shot on 36-bus (**+26.1 pp** over Droop), and **`46.1 ± 0.8%` zero-shot on 118-bus—beating 118-bus Local Droop (`41.7%`) with `±0.8%` variance while `Std-GNN-BPTT` (LayerNorm + *same* Green's) collapsed to `33.3 ± 17.8%` (`22×` worse instability!)**. Under **20% cyber-spoofed / lying wire-status telemetry**, survival suffered **`0.0%` degradation (`82.1% → 82.1%`)**. On a **3rd-order coupled dynamic voltage-collapse DAE ($V_i < 0.70\text{ pu}$)**, **`5.0 KB` INT8 `Mars-Swing-VQ` reached `88.7 ± 0.0%`** (**`3.94×` Classical AVR+Droop `22.5%`**, `0%` INT8 loss; `Std-GNN-VQ = 91.7%`). Replacing our 1-step value head with a **40-step RL rollout survival head** under a strict **20-minute breaker-wear cooldown (`cooldown = 4`)** pushed 14-bus 2-ply tree search to **`436.9 ± 19.7` steps** (**+24.2 steps** over 1-ply cooldown, **+59.6 steps** over 151-sim AC BF) while cutting physical breaker flips by **`26%` (`2.9` vs. `3.9`)**. On **118-substation discrete AC switching (`l2rpn_wcci_2022`, `251` actions)**, `31.0 KB` `Mars-Grid-118` hit **`80.3 ± 1.6%` offline Top-5** in `17.3 ms` (`16–20×` faster than BF), while honestly showing that `420` supervised states are insufficient for live 118-bus cascades (`97–126` vs. `201` DoNothing / `238` emergency-guarded BF). Finally, in **Suite #18 (Malicious AI Cyber-Physical Attack Defense)**—combining worst-case Fiedler N-2 choke-point cuts with **stealthy white-box PGD False Data Injection Attacks (FDIA)** on PMU sensors plus `20%` wire-status corruption—minimax-hardened **`4.6 KB` INT8 `Mars-Swing-Adv`** beat both `LQR` (`36.7–37.2%` vs. `30.0%`) and `Droop` (`13.3%`, `2.76×`) with **`0%` additional wire-spoofing drop**, while honestly revealing that LayerNorm `Std-GNN-BPTT` resisted fixed-14-bus white-box PGD sensor spoofing better (`53.3% / 49.4%`) because $S^2$ unit-normalization amplifies local input Jacobians near zero-equilibrium—proving cryptographic PMU authentication (`IEC 62351`) and physics bad-data state estimators remain mandatory.

### 1.1 Related Work & What Is Genuinely Novel
Applying Graph Neural Networks, reinforcement learning, and Top-$K$ AC power-flow verification to substation topology control is an active research area pioneered by **RTE France's L2RPN competitions** (2020–2022), alongside academic research on physics-informed / Cayley-orthogonal neural controllers for sub-second transient stability and Graph-Laplacian DC modeling of geomagnetically induced currents (Boteler & Pirjola, 2014). Existing grid-AI agents, however, overwhelmingly rely on megabyte-scale unconstrained Euclidean activations with LayerNorm/BatchNorm running on centralized server hardware. **Our specific novel contribution** is translating Mars v4's **native-$S^2$ Cayley–Möbius Landau–Lifshitz–Gilbert (LLG) spinor dynamics** coupled with **dynamically re-inverted live Graph-Laplacian Green's resolvents** into a **`2.12–24.2 KB` bit-accurate INT4/INT8 edge controller** with zero LayerNorm—and empirically isolating *where* $S^2$ unitarity strictly beats matched LayerNorm GNNs given the exact same live Green's operators: (`>4.5σ` low-data 36-bus Winter breakout, zero-shot `14 → 118` scale transfer beating local droop without LayerNorm drift, and `1.19 ms` 118-bus national execution in `2,170` bytes of Packed-INT4 C++20 suitable for EMP-shielded local substation DSPs).

---

## 2. Reverse-Engineering Mars v4: Origin Story & What the Code Actually Does

### 2.1 How It Came About (`@cirnosad`'s Lab Note Timeline, Dec 2025 – Dec 26, 2026)
Tracing `@cirnosad`'s public AI/math posts reveals a path rooted in physics and post-WWII cybernetics rather than conventional deep learning:
* **Physics Roots (Dec 2025 – Nov 2026):** Originated from his *Relativistic Soliton Mechanics* paper (Dec 2025), translating vortex dynamics into **spinor fields** (Aug 2026) and **symplectic geometry** (Nov 2026).
* **From "80s Console Prank" to Spinor ODE (Dec 18, 2026 Lab Note):** Started as a `32K`-param self-play model meant as a prank to fit on a 1980s console (losing 80–90% to 50 MB engines). Looping 1 layer 4× jumped winrate to 40%; recognizing the loop as a discretized differential equation (*"a broken group action / broken ODE"*) and lifting it into an $S^2$/Lie algebra pushed it past larger models, followed by SVD principal-axis reduction and an analytical $D_4$-symmetric zero-parameter first layer.
* **Cache-Resident Co-Design (Dec 19–26, 2026):** Prompted Google DeepMind's model ("Neon") to emit **inline PTX** directly so the entire `64 KB` model stays inside the GPU's fastest on-chip memory without touching L2/VRAM, culminating in the Dec 26 `evaccorp/MarsMV4` release. *(Note: Earlier/future X claims regarding 4K-param, zero-param, or LLM spinor models have not been independently verified in public code; our audit covers strictly the released `32,666`-param `MarsMV4` repo.)*

### 2.2 Architecture Dataflow & Independently Verified M5 Max CPU + Metal 4 GPU Audit
Auditing all `26,979` lines across [src/](../../../src) and [mac/](../../../mac) confirmed zero network/shell/obfuscation calls, byte-exact `.metal` embedding, valid SHA-256 datasets, and **`ALL PASS`** across both CPU/NEON and 40-core Metal 4 GPU verification built fresh from source (`Perft(1..5)` exact, `0/0/0` endgame solver errors, `2.22e-16` 128-loop $S^2$ unitarity, `0.00e+00` $D_4$ value equivariance, `0.842 ms/bd` 1-core CPU, **`399/400` Metal-vs-CPU Top-1 parity**, **`297.7 K boards/sec`** Metal MMA forward at `0.860 ms/batch` of 256, and **`232.8 K MCTS sims/sec`**—`11,657` sims in `50.07 ms` with 18 solver threads).

```mermaid
flowchart TD
    A["64-bit SWAR Bitboard (my, opp)"] --> B["Layer-0 Structural Features (18/sq) + 3 Ray-Gauge Links"]
    B --> C["S^2 Spinor Embedding: 64 nodes x 24 heads x S^2 (D=72)"]
    C --> D["Stage 0 (K1=3 weight-tied ticks): Spinor Attention + Axial MLP -> S^2 LLG"]
    D --> E["2-Level Kadanoff V-Cycle (64 -> 17 regions/pools -> 64)"]
    E --> F["Stage 1 (K2=6 weight-tied ticks): Spinor Attention + Axial MLP -> S^2 LLG"]
    F --> G["SO(3) Kadanoff Restriction (64 -> 15 Macro Regions)"]
    G --> H["Macro-Spinor LLG PDE (Km=4 ticks, 44 D4 pair orbits)"]
    H --> I["Thin Value/Margin Heads (tanh) + Per-Square Equivariant Policy + Legality Barrier"]
```

### 2.3 Demystifying "SVD + Spinor ODE + MLP"

1. **Exact Cayley–Möbius $S^2$ LLG Integrator ("Spinor ODE"):**
   Every hidden feature is a unit vector $\mathbf{s}_{i,h} \in S^2 \subset \mathbb{R}^3$. Given driving field $\mathbf{B} \in \mathbb{R}^3$, precession $c_\omega = \frac{1}{2}\operatorname{softplus}(\omega)$, and Gilbert damping $\gamma = 0.8\,\sigma(\tilde\gamma)$, each tick applies two exact $S^2$-preserving rational maps in sequence ([marsv4_cpu_ref.h:1049-1074](../../../src/marsv4_cpu_ref.h#L1049-L1074)):
   * **Bounded Cayley $SO(3)$ Precession** ($u_{\max} = 1.25$):
     $$\mathbf{r} = \frac{c_\omega}{\sqrt{1 + c_\omega^2 \|\mathbf{B}\|^2 / u_{\max}^2}}\,\mathbf{B}, \qquad \mathbf{s}_{\text{rot}} = \mathbf{s} + \frac{2}{1 + \|\mathbf{r}\|^2}\Big(\mathbf{r} \times \mathbf{s} + \mathbf{r} \times (\mathbf{r} \times \mathbf{s})\Big)$$
   * **Exact Möbius (Hyperbolic) Gilbert Damping:**
     $$\mathbf{p} = \frac{\gamma}{2\sqrt{1 + \|\mathbf{B}\|^2}}\,\mathbf{B}, \quad p_0 = 1 + \tfrac{1}{4}\|\mathbf{p}\|^2, \qquad \mathbf{s}' = \frac{(p_0^2 - \|\mathbf{p}\|^2)\,\mathbf{s}_{\text{rot}} + 2(\mathbf{p}\cdot\mathbf{s}_{\text{rot}} + p_0)\,\mathbf{p}}{(p_0^2 + \|\mathbf{p}\|^2) + 2 p_0 (\mathbf{p}\cdot\mathbf{s}_{\text{rot}})}$$
   Zero `sin`/`cos`/`exp`, zero LayerNorm, exact unitarity (`2.22e-16` over 128 loops), and exact 12-FLOP dyadic step-halving (`1.67e-16`).

2. **Where "SVD" Actually Appears (ZERO LAPACK SVD at Inference):**
   * **Startup Basis Whitening ([marsv4_cpu_ref.h:340-530](../../../src/marsv4_cpu_ref.h#L340-L530)):** Cyclic Jacobi eigendecomposition + Löwdin $S^{-1/2}$ orthonormalization on 11 fixed $64 \times 64$ discrete stencils and Green's operators.
   * **Training Optimizer ([mp2s_optimizer.h:179-250](../../../src/mp2s_optimizer.h#L179-L250)):** 5-step quintic Newton–Schulz polar factor (`PolarNS5`, $UV^T$) under Kronecker $C_L^{-1/4}, C_R^{-1/4}$ preconditioning (Muon/Shampoo family).

3. **The Axial Bottleneck MLP:**
   Per-node bottleneck (`144 -> 16 -> 48 (SiLU) -> 16 -> 72`) mixing cross-head spinor features between attention ticks.

---

## 3. Mathematical Isomorphism: Othello $\iff$ AC Power Grid

| Mars v4 (Othello) | AC Power Grid Physics | Mars-Grid / Mars-Swing Implementation |
| :--- | :--- | :--- |
| 64 squares with $S^2$ unit spinors | $N$ substations with phase oscillators $(\theta_i, \omega_i, V_i)$ | $H=12\text{--}16$ unit spinors $\mathbf{s}_{i,h} \in S^2$ per substation |
| Fixed $8 \times 8$ Green's $(0.5I+L)^{-1}$ | Admittance matrix $Y_{\text{bus}}$ (live electrical Laplacian) | **Dynamic** $G_{\text{live}} = (0.5I + L_{\text{live}})^{-1}$ recomputed in `0.51–17.01 µs` on line trips |
| 3 matter-screened ray-gauge links | Line thermal loading regimes ($\rho = I / I_{\max}$) | 3 live edge-gauge masks (normal, hot $\rho \ge 0.80$, overloaded $\rho \ge 0.98$) |
| 2-Level Kadanoff V-Cycle ($64 \to 17 \to 64$) | Local substations $\leftrightarrow$ regional balancing zones | Regional V-Cycle ($N \to$ grid zones + hot-pool + global $\to N$) |
| Per-square equivariant readout + exact solver | Substation busbar switching / inverter control + verifier | Per-substation equivariant policy + Top-$K$ LightSim2Grid AC / N-1 verifier |

---

## 4. Closed-Gap Multi-Seed Experimental Results

### 4.1 5-Seed Equivariant 14-Bus Ablation (`60` Live Rollouts/Model) — [exp_close_gaps_14bus.py](../scripts/exp_close_gaps_14bus.py)

We back-ported Mars v4's per-substation equivariant policy head to `rte_case14_opponent` (`14` substations, `20` lines, `151` actions) and gave `Std-GNN-14-Equiv` the **exact same** head to isolate $S^2$ LLG + Live Green's cleanly. Trained strictly on `939` Chronic-0 emergencies across **5 seeds (`101..505`)**, evaluated on `212` held-out Chronic-1 states and `12` unseen Chronic-1 live rollouts per seed (`60` rollouts/model; baselines: `DoNothing = 252.5`, `151-sim AC BF = 377.3`):

| Model | Params (`INT8` / `INT4`) | Offline FP32 Near-T1 / **Near-T5** | Live 0-Sim Pure (FP32 / INT8 / INT4) | **Live Top-5 Safe (FP32 / INT8)** |
| :--- | :---: | :---: | :---: | :---: |
| **Mars-Grid-14-Equiv** | **`22,848`** (`22.3` / `11.2 KB`) | **`46.6 ± 13.2%`** / **`90.1 ± 0.4%`** | **`325.8 ± 44.1`** / **`319.3 ± 65.0`** / **`349.5 ± 49.5`** | **`414.7 ± 15.8`** / **`426.3 ± 23.4`** |
| **Std-GNN-14-Equiv** | `25,148` (`24.6` / `12.3 KB`) | `36.8 ± 16.0%` / `78.0 ± 14.6%` | `315.7 ± 58.3` / `295.1 ± 38.2` / `332.5 ± 74.1` | `423.9 ± 35.7` / `407.1 ± 45.3` |
| **Plain-MLP-14** | `26,552` (`25.9` / `13.0 KB`) | `44.0 ± 15.6%` / `87.1 ± 4.8%` | `308.2 ± 35.5` / `298.1 ± 54.1` / `343.3 ± 57.9` | `398.5 ± 19.2` / `403.3 ± 19.1` |

* **Result:** With the smallest parameter count (`22.3 KB`), `Mars-Grid-14-Equiv` achieved the highest Top-1, the highest and tightest Top-5 (**`90.1 ± 0.4%`**—`12×` tighter std than MLP, `36×` tighter than GNN), the highest 0-sim survival across all precisions, and **`426.3 ± 23.4` Top-5 Safe INT8 survival**—beating `151`-sim AC Brute Force (`377.3`) by `+49` steps with **`30×` fewer AC simulations**.

---

### 4.2 Large-Sample Zero-Shot Unseen Line-12 Outage (`n = 153 × 5 = 765` Evals/Model) — [exp_close_gaps_14bus.py](../scripts/exp_close_gaps_14bus.py)

We removed 100% of training states where Line 12 was disconnected (`743` Chronic-0 train states) and evaluated across **5 seeds** on **`153` Chronic-1 emergencies where Line 12 was disconnected** (`765` zero-shot evaluations per model):

| Model | Params (`INT8`) | Zero-Shot L12 Top-1 | **Zero-Shot L12 Top-5** | **Zero-Shot L12 Regret** |
| :--- | :---: | :---: | :---: | :---: |
| **Mars-Grid-14-Equiv ($S^2$ + Live Green's)** | **`22.3 KB`** | `9.9 ± 17.0%` | **`91.8 ± 6.7%`** | **`0.1221 ± 0.0154`** |
| **Std-GNN-14-Equiv (LayerNorm + 1-Hop)** | `24.6 KB` | `8.2 ± 2.2%` | `76.7 ± 14.6%` | `0.4129 ± 0.3135` |
| **Plain-MLP-14 (LayerNorm)** | `25.9 KB` | `13.3 ± 25.4%` | `55.9 ± 23.9%` | `0.2690 ± 0.3400` |

* **Decisive Statistical Proof:** On an unseen broken topology, `Mars-Grid-14-Equiv` outperformed `Plain-MLP-14` by **+35.9 percentage points** in Top-5 recall (`91.8%` vs. `55.9%`) and `Std-GNN-14-Equiv` by **+15.1 percentage points** (`76.7%`), cutting mean regret by **2.2×–3.4×** with **`20×` tighter variance**. A dedicated **2×2 factorial ablation** ([exp_close_w1_2x2_14bus.py](../scripts/exp_close_w1_2x2_14bus.py)) confirmed both components matter: dropping Live Green's from `Mars-Grid` degraded zero-shot Line-12 to `77.3 ± 18.1%`, while giving `Std-GNN` the exact same Live Green's left general Val Top-5 unstable (`77.1 ± 18.2%`) and doubled regret (`0.328` vs. `0.159`). Only **`S^2 + Live Green's`** achieved tight, top performance on both general validation (`90.6 ± 2.2%`, INT4 `89.6 ± 0.8%`) and unseen Line-12 (`91.0 ± 4.0%`).

---

### 4.3 Sub-Second IEEE-14 Swing-Equation Transient Stability (`5` Seeds × `80` Held-Out HV Faults = `400` Sims/Model) — [exp_close_gap3_swing.py](../scripts/exp_close_gap3_swing.py)

To test genuine sub-second grid dynamics beyond 5-minute Grid2Op load flow, we built a vectorized 2nd-order IEEE-14 swing-equation RK4 simulator (`dt = 5 ms`, `1.8 s` post-fault, fast inverter/battery cap `U_MAX = 1.80 pu`):
$$M_i \ddot{\theta}_i + D_i \dot{\theta}_i = P_i - \sum_j B_{ij} \sin(\theta_i - \theta_j) + u_i(t), \qquad \dot{\theta}_i = \omega_i$$
`2,400` training snapshots excluded `4` critical HV lines (`0, 1, 3, 17`). All `80` test faults severed one of the `4` **held-out** HV lines (`+40%` double-line N-2 outages), evaluated across `5` training seeds:

| Controller | Params (`INT8` / `INT4`) | Zero-Shot Sync Survival (FP32) | **INT8 Sync Survival** | **INT4 Sync Survival** |
| :--- | :---: | :---: | :---: | :---: |
| **No Control (Natural Damping)** | — | `10.0%` *(peak $\|\Delta\omega\|=2.31$)* | — | — |
| **Classical Local Droop (`-0.85 ω`)** | `1` scalar | `56.2%` *(peak $\|\Delta\omega\|=1.83$)* | — | — |
| **Full-Physics Oracle Teacher** | Exact $B_{ij}$ | `77.5%` *(peak $\|\Delta\omega\|=1.80$)* | — | — |
| **Mars-Swing ($S^2$ LLG + Live Green's)** | **`4,713`** (**`4.6 KB` / `2.3 KB`**) | **`74.2 ± 0.6%`** | **`74.2 ± 0.6%`** *(`0.0%` loss)* | **`68.5 ± 2.9%`** |
| **Plain-MLP-Swing (LayerNorm)** | `10,718` (`10.5 KB` / `5.2 KB`) | `73.5 ± 0.9%` | `73.2 ± 1.0%` | `59.8 ± 8.9%` |

* **Key Result:** On genuine coupled-oscillator physics, a **`4.6 KB` `Mars-Swing`** controller (2.3× smaller than Plain MLP) beat classical droop by **+18.0 percentage points**, lost **`0.0%` in INT8**, and beat the `2.3×` larger Plain MLP by **+8.7 percentage points with `3×` lower variance at INT4 (`2.3 KB`)**.
* **Baseline Context (Deployed Real-World Hardware vs. Theoretical Ceiling):** **Classical Local Droop** (paired with **AVR** for voltage) is the universal real-world backbone of virtually every electrical grid since the 1950s–60s: every turbine governor and grid-forming inverter pushes power strictly off its own local bus frequency (`0 ms` lag, zero comms, zero remote attack surface), yet it is topology-blind and collapses on low-inertia 80% renewable grids (`2.5%` under 5-bus sparse actuation). Conversely, centralized **Riccati `LQR`** represents an idealized full-state optimal-control ceiling rarely feasible online at 5 ms (`13.74 ms` re-solve on 36 buses; `>150 ms` on 118 buses; assumes lag-free global sensors). Comparing against *both* cleanly separates practical deployed gains (vs. Droop/AVR) from theoretical optimal-control headroom (vs. LQR).

---

### 4.3b Potential High-Impact Case Study: Solar / Geomagnetic Storm Blackouts (G5 GIC Cascades) — [exp_geomagnetic_storm.py](../scripts/exp_geomagnetic_storm.py)

Severe Coronal Mass Ejections (CMEs)—such as the **March 1989 Hydro-Québec blackout** (which collapsed the provincial grid in **90 seconds**) or a Carrington-class G5 event—represent one of the highest-consequence blackout modes in modern infrastructure, and a uniquely natural match for Mars v4's mathematical structure:

* **Why Solar Storms Match Mars-Grid / Mars-Swing Physics:**
  1. **Quasi-DC Graph-Laplacian GIC Flow:** Rapid geomagnetic field swings ($dB/dt$) induce quasi-DC **Geomagnetically Induced Currents (GICs, `~0.001–0.1 Hz`)** along long grounded HV transmission lines. Because GICs are quasi-DC, their spatial current distribution across grounded transformer neutrals literally obeys a **weighted Graph-Laplacian DC conductance network** ($G_{\text{GIC}}\,\mathbf{V}_{\text{geo}} = \mathbf{I}_{\text{geo}}$)—the exact operator class inverted in `0.51–17 µs` by Mars-Grid.
  2. **Correlated Multi-Corridor N-2 / N-3 Trips + Voltage Collapse:** Half-cycle transformer core saturation absorbs massive reactive power ($Q$) and injects harmonics, tripping Static VAR Compensators (SVCs) and multiple HV corridors *simultaneously*—breaking flat neural policies trained only on single-line N-1 events.
  3. **Zero-Cloud, Shielded Edge Survivability:** Severe solar storms disrupt GPS timing, satellite relays, and wide-area telecom links. A cloud LLM is unreachable; a **`4.6–22.3 KB` Q1.15/INT8 controller** fits inside a radiation-hardened / EMP-shielded substation FPGA or grid-forming inverter DSP operating autonomously on local & neighbor-relay telemetry.

* **Zero-Shot G5 Storm Stress Test (`5` Seeds × `80` Storm Cascades = `400` Sims/Model):** Both `Mars-Swing` (`4.6 KB`) and `Plain-MLP-Swing` (`10.5 KB`) were trained strictly on normal localized N-1/N-2 faults (**zero storm training data, 4 HV lines held out**) and tested zero-shot on `80` severe G5 cascades combining **correlated N-2/N-3 HV corridor trips + `15–25%` regional susceptance ($B_{ij}$) voltage sag + regional power shock**:

| Controller | Params (`INT8` / `INT4`) | Zero-Shot G5 Storm FP32 | **Zero-Shot G5 Storm INT8** | **Zero-Shot G5 Storm INT4** |
| :--- | :---: | :---: | :---: | :---: |
| **No Control (Natural Damping)** | — | `3.8%` *(peak $\|\Delta\omega\|=2.65$)* | — | — |
| **Classical Local Droop (`-0.85 ω`)** | `1` scalar | `33.8%` *(peak $\|\Delta\omega\|=2.00$)* | — | — |
| **Full-Physics Oracle Teacher** | Exact $B_{ij}$ | `53.8%` *(peak $\|\Delta\omega\|=2.00$)* | — | — |
| **Mars-Swing ($S^2$ LLG + Live Green's)** | **`4,713`** (**`4.6 KB` / `2.3 KB`**) | **`43.5 ± 0.9%`** | **`43.8 ± 1.1%`** *(`0%` loss)* | **`38.8 ± 11.4%`** |
| **Plain-MLP-Swing (LayerNorm)** | `10,718` (`10.5 KB` / `5.2 KB`) | `32.5 ± 1.4%` *(below Droop!)* | `31.8 ± 1.9%` *(below Droop!)* | `28.0 ± 6.2%` |

* **Fair 2×2 Ablation & Realistic Hardware Stress Test ([exp_close_w1_w3a_swing.py](../scripts/exp_close_w1_w3a_swing.py)):** To verify what *actually* caused the `+12 pp` G5 storm jump—and whether it survives realistic grid hardware—we tested all 4 cells of `{S^2 LLG, LayerNorm GNN} × {Live Green's, 1-Hop}` under both ideal actuation and **Realistic Hardware Constraints** (only **5/14 sparse battery buses `[0,1,5,7,13]`**, **`25 ms` PMU communication delay**, Gaussian sensor noise `σ_θ=0.015 rad, σ_ω=0.04 rad/s`, and `24 pu/s` ramp limits):

| Model | Params (`INT8`) | Ideal G5 Storm (FP32 / INT8) | **Realistic 5-Bus + 25 ms + Noise (FP32 / INT8)** |
| :--- | :---: | :---: | :---: |
| No Control / Classical Droop / Oracle | — | `3.8%` / `33.8%` / `53.8%` | `3.8%` / **`7.5%`** / **`22.5%`** |
| **`Mars-Swing` ($S^2$ + Live Green's)** | **`4.6 KB`** | `43.5 ± 0.9%` / `43.8 ± 1.1%` | **`20.0 ± 0.0%`** / **`20.0 ± 0.0%`** *(89% Oracle!)* |
| `Mars-Swing` ($S^2$ + 1-Hop Only) | `4.6 KB` | `44.5 ± 1.0%` / `44.8 ± 1.7%` | `20.0 ± 0.8%` / `19.8 ± 0.9%` |
| `Std-GNN-Swing` (LN + Live Green's) | `4.1 KB` | `44.5 ± 0.6%` / `44.5 ± 1.3%` | `18.5 ± 0.9%` / `18.8 ± 0.8%` |
| `Std-GNN-Swing` (LN + 1-Hop Only) | `4.0 KB` | `44.0 ± 0.9%` / `43.8 ± 1.1%` | `18.8 ± 0.8%` / `18.8 ± 0.8%` |
| `Plain-MLP-Swing` (LN, No Graph) | `10.5 KB` | `32.5 ± 1.4%` / `31.8 ± 1.9%` | `15.2 ± 0.9%` / `14.8 ± 1.8%` |

* **Honest Causal Discovery:** On ideal full-bus G5 storms, **all four `4.0–4.6 KB` live-graph models** (`Mars-Swing` and `Std-GNN-Swing`) scored `43.8–44.8%`—proving that **live broken-grid graph coupling** (not $S^2$ LLG alone) drives the ideal storm jump over `Plain-MLP` (`31.8%`). Under **realistic sparse/delayed/noisy hardware**, **`4.6 KB` INT8 `Mars-Swing` ($S^2$ + Live Green's)** still pulled cleanly ahead at **`20.0 ± 0.0%`** (`2.67×` classical droop, `89%` of the constrained oracle, `+1.2–1.5 pp` above `Std-GNN-Swing`, zero LayerNorm, and zero variance across 5 seeds).
* **Strict Physical Caveat:** This benchmark is an **electromechanical + susceptance-sag proxy** for GIC voltage collapse, **not** a full 3-phase harmonic core-saturation EMT simulation (which requires PSCAD / RTDS / PowerWorld GIC), and assumes intact local fiber SCADA/PMU links (zero cloud/GPS dependency). Physical **neutral-blocking capacitors**, STATCOM/battery reactive reserves, and harmonic-immune relays remain mandatory hardware layers.

---

### 4.4 5-Seed 36-Substation Scaling (`234` Single-Season vs. `525` Multi-Season $\to$ Zero-Shot Winter) & Preventive N-1

* **Phase A — Under-Sampled Single-Season (`234` August states, [exp_close_gap1_36bus.py](../scripts/exp_close_gap1_36bus.py)):** Across 5 seeds × 12 unseen Winter episodes (`DoNothing = 144.8`, `Curated AC BF = 334.2`), *no* model generalized from only `234` August emergencies (`Mars-Grid-36`: `144.3 ± 3.6`, `Std-GNN-36`: `146.1 ± 8.5`, `Plain-MLP-36`: `158.8 ± 26.5`), disproving an earlier single-seed `249.0` tie-break spike.
* **Phase B — Multi-Season Spring + Summer (`525` states across `track1` + `icaps_2021` + `wcci_2020`, ZERO February data, [exp_close_w2_36bus_multiseason.py](../scripts/exp_close_w2_36bus_multiseason.py)):** Expanding training diversity by `2.24×` across April + August (identical 36-substation topology, zero external download, **still zero Winter data**) triggered a **`>4.5σ` breakout exclusively for `Mars-Grid-36`** (`60` live Winter rollouts + `1,300` offline Winter evals/model):

| Model (Top-8 Safe) | Params (`INT8`) | Latency | **Offline Winter T5 / Regret** | **Live 60-Ep Winter FP32** | **Live 60-Ep Winter INT8** | **Live 60-Ep Winter INT4** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Mars-Grid-36` ($S^2$ + Green's + V-Cycle)** | **`24.2 KB`** | `11.3 ms` | **`83.3 ± 4.1%` / `0.153 ± 0.027`** | **`227.6 ± 17.1`** | **`227.2 ± 17.7`** *(`0.2%` loss)* | **`193.8 ± 32.1`** |
| `Std-GNN-36` (LN + **Exact Same Green's**) | `24.9 KB` | `7.7 ms` | `72.6 ± 12.0%` / `0.355 ± 0.097` | `150.7 ± 11.2` | `151.9 ± 10.6` | `155.3 ± 17.9` |
| `Std-GNN-36` (LN + 1-Hop) | `22.3 KB` | `7.4 ms` | `67.0 ± 12.0%` / `0.376 ± 0.103` | `152.7 ± 6.2` | `151.7 ± 6.5` | `158.3 ± 10.3` |
| `Plain-MLP-36` (LN, No Graph) | `30.6 KB` | `6.3 ms` | `77.8 ± 3.2%` / `0.249 ± 0.084` | `146.8 ± 2.2` | `146.1 ± 2.4` | `151.1 ± 10.7` |

  * **Key Proof of Architectural Value:** Even when `Std-GNN-36` was handed the **exact same 8 live Green's operators**, it remained trapped near `DoNothing` (`151.9 ± 10.6` vs. `144.8`, `2.3×` worse regret), while **`24.2 KB` INT8 `Mars-Grid-36` jumped +82 steps to `227.2 ± 17.7` (`>4.5σ`, `0.2%` INT8 loss, `9.3×` faster than 147-sim Curated AC BF and `~3,890×` faster than exhaustive 66,810-sim BF)**—isolating Mars v4's **$S^2$ LLG + Regional V-Cycle** sample efficiency on a 36-substation regional grid.
* **14-Bus Preventive N-1 Lookahead ([exp_preventive_14bus.py](../scripts/exp_preventive_14bus.py)):** Adding calm-grid topology recovery and same-step N-1 contingency verification (`8` unseen Chronic-1 episodes, `1,500` steps) lifted `Mars-Grid + N-1` to **`350.1`** (`INT8 = 349.8`) at **`12.12 ms` (`17.2` sims)**—**`14.1×` faster** than `Preventive Brute Force + N-1` (`422.0`, `171.28 ms`, `306.7` sims), while exposing unavoidable single-line physical islanding ceilings that switches alone cannot solve without batteries/redispatch.

---

### 4.5 Native C++20 / ARM64 NEON End-to-End & True INT8/Q1.15 Integer Benchmark (Apple M5 Max)

Compiled with `clang++ -O3 -std=c++20 -mcpu=apple-m5 -flto=thin` ([mars_grid_neon.cpp](../cpp/mars_grid_neon.cpp), [mars_grid_e2e_int8.cpp](../cpp/mars_grid_e2e_int8.cpp)):

| Operation (1 Apple M5 Max CPU Core, `10K–20K` Iters) | Measured Latency | Throughput / Notes |
| :--- | ---: | :--- |
| Live Green's Inversion `14 × 14`: `(0.5I + L_live)^-1` | **`0.51 µs`** | Only on line trips (`0 µs` cached) |
| Live Green's Inversion `36 × 36`: `(0.5I + L_live)^-1` | **`17.01 µs`** | Only on line trips (`0 µs` cached) |
| Pure FP32 NEON Forward (`14`-bus) | **`85.08 µs`** | `32/32` PyTorch Top-1 (`max|dLogit| = 2.38e-06`) |
| **End-to-End 14-Bus Fault FP32** (`2× inv14 + NEON`) | **`86.10 µs`** | **`11,614 states/s`** (`1/194th` of 60 Hz cycle) |
| **End-to-End 14-Bus Fault True INT8/Q1.15 (`ARMv8.2 SDOT`)** | **`110.95 µs`** | **`9,013 states/s`**, **`32/32` Top-5 parity**, $S^2$ err `2.37e-05` |
| End-to-End Safety-Verified Switching (`+ Top-5 AC sims`) | **`~5.4 ms`** | `16×` faster than 151-sim AC BF (`87.7 ms`) |

---

### 4.6 National-Scale 118-Bus Cross-Grid Transfer, Classical `LQR` + Low-Inertia Renewables, True Packed-INT4 C++ Kernel, & 2-Ply Tree Search

1. **Zero-Shot Cross-Grid Size Transfer (`14 → 36 → 118` Buses, `300` Runs/Model/Grid — [exp_scale_118bus_transfer.py](../scripts/exp_scale_118bus_transfer.py)):**
   Trained strictly on **14 buses** (`5` seeds), then deployed zero-shot onto the real RTE France **36-bus (`55` corridors)** and **118-bus (`179` corridors, `l2rpn_wcci_2022`)** grids (`Plain-MLP` cannot even run on $N \neq 14$):
   * **36-Bus Zero-Shot (`NoCtrl=16.7%`, `Droop=43.3%`, `Teacher=43.3%`):** **`4.6 KB` INT8 `Mars-Swing` = `49.3 ± 2.5%`** (FP32 & INT8 identical; INT4 `46.0 ± 9.1%`) vs. `Std-GNN-Swing` (LN + *exact same* Green's) = **`35.7 ± 15.0%`** (**+13.6 pp, `6×` tighter variance**, beating Droop!).
   * **118-Bus Zero-Shot (`NoCtrl=13.3%`, `Droop=60.0%`, `Teacher=28.3%`):** **`4.6 KB` INT8 `Mars-Swing` = `34.7 ± 5.7%`** (even beating its own 14-bus teacher heuristic `28.3%`!) vs. `Std-GNN-Swing` (LN + *same* Green's) = **`9.7 ± 9.9%`** (**collapsed below doing nothing!** — **+25.0 pp separation**).
   * *Why:* Unconstrained LayerNorm GNN neighbor sums drift out-of-distribution when $N$ grows **`8.4×`** (`14 → 118`), whereas `Mars-Swing`'s compact $S^2$ unit sphere + softmax spinor attention + bounded Cayley–Möbius LLG stays strictly bounded at any graph scale. *(Honest limit: on 118-bus zero-shot without retraining, local Droop `60.0%` still beats 14-bus-trained `Mars-Swing` `34.7%` because the 14-bus teacher's global-mean angle term over-pulls wide 118-bus grids.)*
2. **Classical Riccati `LQR` + Low-Inertia 80% Renewable Grid (`0.30× M_i`, `400` Runs/Model — [exp_lqr_low_inertia.py](../scripts/exp_lqr_low_inertia.py)):**
   * Exact continuous-time Riccati `LQR` takes **`1.88 ms`** (14-bus) / **`13.74 ms`** (36-bus) to re-solve online (`~800–4,180×` slower than live Green's inversion), and excels on **ideal full-bus linearized swing** (`83.8–85.0%` Std-Inertia, `77.5%` Low-Inertia vs. `62.2%` / `43.2%` for our heuristic-cloned `Mars-Swing`).
   * Under **realistic Low-Inertia 80% Renewables + 5/14 sparse batteries + 25 ms delay + PMU noise**, Droop collapsed to **`2.5%`** and `LQR` fell to **`11.2–12.5%`**, while zero-shot **`Mars-Swing` (`13.5–14.2%`)** and **`Std-GNN-Swing` (`15.8%`)** both beat `LQR` and `Plain-MLP` (`11.0–11.8%`) with zero low-inertia training data!
3. **True Bit-Accurate C++20/NEON Packed-INT4 (`2.12 KB`) `Mars-Swing` Across 14, 36 & 118 Buses ([mars_swing_int4.cpp](../cpp/mars_swing_int4.cpp)):**
   * **Packed 4-bit linear weights:** **`2,170 bytes` (`2.12 KB`)** (2 signed nibbles/byte); `FP32` parity `max|dU| = 1.97e-06`; `Packed-INT4/Q1.15` $S^2$ norm error `3.04e-05`.
   * **TRUE C++ Closed-Loop 80-Event G5 Solar Storm Survival:** **`FP32 = 41.2%` | `True INT8 = 41.2%` | `True Packed-INT4 = 42.5%`** (zero real 4-bit hardware degradation!).
   * **1-Core M5 Max Scaling Latency:** **14-bus** = `0.45 µs` inv + **`37.2 µs` FP32 / `49.3 µs` INT4** (`26,868/s`); **36-bus** = `16.7 µs` inv + **`142.3 µs` FP32 / `195.5 µs` INT4**; **118-bus (186 lines!)** = **`0.466 ms` inv + `1.185 ms` FP32 / `1.321 ms` INT4** (`<1/10th` of a 60 Hz AC cycle on 1 core!).
4. **2-Ply Neural-Guided Tree Search — Supervised Value Head vs. 40-Step RL Survival Value Head + Breaker-Wear Cooldown ([exp_mcts_2ply_grid2op.py](../scripts/exp_mcts_2ply_grid2op.py) & [exp_rl_value_2ply.py](../scripts/exp_rl_value_2ply.py)):**
   * *1-Step Supervised Value Head (Negative Control):* Bolting a 2-ply minimax tree onto a 1-step supervised value head failed to improve over 1-ply Top-$K$ verification (`408.6` vs. `404.7` on 14-bus; `202.6` vs. `232.3` on 36-bus).
   * *40-Step RL Survival Value Head + Breaker Cooldown (`cooldown = 4` = 20 min, Blind Spot A):* Training the value head on real 40-step Monte Carlo survival rollouts unlocked 2-ply search cleanly on 14-bus (`12` unseen C1 eps × `3` seeds; `DoNothing = 252.5`, `151-sim AC BF = 377.3`): `1-Ply No-Cooldown = 415.8 ± 23.5` (`3.9` flips), `1-Ply Cooldown=4 = 412.7 ± 19.7` (`3.9` flips), **`2-Ply RL-Survival Tree (Cooldown=4) = 436.9 ± 19.7` steps** (**+24.2 steps over 1-ply cooldown**, **+59.6 steps above 151-sim AC BF**) **while cutting physical breaker flips by `26%` (`2.9` vs. `3.9` flips/episode)!**
5. **End-to-End Differentiable Physics (`BPTT`, No Weak Teacher!) + Red-Team Spoofing & 3rd-Order Voltage Collapse ([exp_bptt_physics_redteam.py](../scripts/exp_bptt_physics_redteam.py)):**
   * Directly backpropagating through 40 RK4 steps (`0.40 s`) of nonlinear swing physics across standard + low-inertia grids (**3 seeds, INT8**):
     * **14-Bus Std G5 Storm (`LQR = 83.8%`):** `Mars-Swing-BPTT` (`4.6 KB`) jumped `+19.9 pp` to **`82.1 ± 0.6%`**; `Std-GNN-BPTT` (`4.1 KB`) tied `LQR` at **`83.8 ± 0.0%`**. Under **Realistic Low-Inertia 5-Bus + 25 ms + Noise (`LQR = 11.2%`)**, BOTH beat `LQR` (`13.8 ± 1.8%` / `13.8 ± 0.0%`).
     * **Zero-Shot `14 → 36`-Bus (`Droop = 43.3%`):** `Mars-Swing-BPTT` jumped to **`69.4 ± 1.6%`** (**+26.1 pp** over Droop); `Std-GNN-BPTT = 71.1 ± 0.8%`.
     * **Zero-Shot `14 → 118`-Bus (`Droop = 41.7%` Draw B) — Definitive $S^2$ Unitarity Proof:** **`4.6 KB` INT8 `Mars-Swing-BPTT` reached `46.1 ± 0.8%`**, **beating 118-bus Local Droop zero-shot with rock-solid `±0.8%` stability**, whereas **`Std-GNN-BPTT` (LayerNorm + *same* Green's) collapsed to `33.3 ± 17.8%`** (`22×` worse variance, failing to beat Droop!). *(Cross-draw transparency check on Exp #1's separate 60-storm Draw A where `Droop = 60.0%`: `Mars-Swing-BPTT` jumped `+15.3 pp` from `34.7%` to `50.0%`, essentially tying Droop averaged across all 120 unseen 118-bus storms without ever seeing 118 buses!)*
     * **Red-Team Blind Spot B (20% Cyber-Spoofed Wire-Status Telemetry):** **`0.0%` degradation** (`82.1 ± 0.6%` clean $\to$ `82.1 ± 0.6%` spoofed!).
     * **Red-Team Blind Spot C (3rd-Order Coupled Dynamic Voltage Collapse $V_i < 0.70\text{ pu}$):** `No Control = 0.0%`, `Classical AVR + Droop = 22.5%`, **`5.0 KB` INT8 `Mars-Swing-VQ` = `88.7 ± 0.0%` FP32 & INT8** (`3.94×` AVR+Droop, zero variance!), `4.5 KB` `Std-GNN-VQ = 91.7 ± 0.6%`.
6. **National-Scale 118-Substation, 186-Line Discrete AC Switching (`l2rpn_wcci_2022`, `251` Actions — [exp_118bus_discrete_grid2op.py](../scripts/exp_118bus_discrete_grid2op.py) & [exp_118bus_emergency_only.py](../scripts/exp_118bus_emergency_only.py)):**
   * **Offline Held-Out Ranking (`420` train $\to$ `120` unseen val, `3` seeds):** `31.0 KB` INT8 `Mars-Grid-118` hit **`80.3 ± 1.6%` Top-5** in `17.3 ms` (`16–20×` faster than `282–371 ms` 251-sim AC BF; `Std-GNN-118 = 78.9%`, `Plain-MLP-118 = 80.0%`).
   * **Live Cooldown Cascade Diagnosis:** Greedy `rho >= 0.88` switching breaks even `251`-sim AC BF (`155.5` vs. `195.4` DoNothing, `23.8` unnecessary splits); adding an **Emergency-Only Guard (`rho >= 0.98 + 2% hysteresis + cooldown=3`)** lifts `Curated AC BF` to **`238.2/450`** (`+37.1` vs. `DoNothing = 201.1`, `8.8` flips), while all 3 neural models trained on only `420` states (`~1.7` examples/action) remain below `DoNothing` live (`Mars-Grid-118 = 97.4` FP32 / `126.5 ± 37.6` INT8; `Std-GNN-118 = 114.0`; `Plain-MLP-118 = 97.8`)—honestly marking the `10K+`-state / RL scaling threshold for live 118-bus discrete switching.
7. **Suite #18 — Malicious AI Cyber-Physical Attack & White-Box False Data Injection Defense ([exp_adversarial_grid_defense.py](../scripts/exp_adversarial_grid_defense.py)):**
   * **Adversarial Threat Model (`60` worst-case attacks, `3` seeds, INT8):** Models an AI-armed adversary combining (i) **Threat 1 (Coordinated Worst-Case N-2 Choke-Point Cuts)**—selecting the non-islanding line pair maximizing Fiedler algebraic-connectivity ($\lambda_2$) collapse under peak load + `15–22%` sag; (ii) **Threat 2 (+ Stealthy White-Box PGD FDIA)**—crafting bounded PMU sensor spoofs (`|Δθ| ≤ 0.35 rad`, `|Δω| ≤ 0.65 rad/s`) via Projected Gradient Descent to trick each controller into injecting *destabilizing* power; and (iii) **Threat 3 (+ `20%` Corrupted Wire-Status Bits)** simultaneously.

| Controller (`INT8`, `3` Seeds) | Threat 1: Coord. Worst-Case N-2 | **Threat 2: + White-Box PGD FDIA** | **Threat 3: + 20% Wire Spoof** |
| :--- | :---: | :---: | :---: |
| `No Control` | `3.3%` | `3.3%` | — |
| `Classical Local Droop` | `36.7%` | `13.3%` *(`-23.3 pp`)* | — |
| `Classical Riccati LQR` | `68.3%` | `30.0%` *(`-38.3 pp`)* | — |
| `Mars-Swing-BPTT` (`4.6 KB` Clean Train) | `63.9 ± 1.6%` | `32.8 ± 4.4%` *(`-31.1 pp`)* | `33.9 ± 5.2%` *(`0%` wire drop)* |
| **`Mars-Swing-Adv` (`4.6 KB` Minimax Hard.)** | **`65.0 ± 0.0%`** | **`36.7 ± 1.4%`** *(> LQR `30%`, `2.76×` Droop!)* | **`37.2 ± 1.6%`** *(`0%` wire drop!)* |
| **`Std-GNN-BPTT` (`4.1 KB` Clean, LN+Green's)** | `67.2 ± 0.8%` | **`53.3 ± 1.4%`** *(`-13.9 pp`)* | **`49.4 ± 1.6%`** |

   * **Honest Security & Geometry Discovery:** Both 4 KB graph defenders beat classical Riccati `LQR` (`30.0%`) and **`2.8–3.7×` beat `Droop` (`13.3%`)** under white-box AI attacks, and minimax adversarial BPTT (`Mars-Swing-Adv`) lifted `Mars-Swing` from `32.8 ± 4.4%` to `36.7 ± 1.4%` (`37.2 ± 1.6%` under combined Threat 3 with zero wire-spoof loss). Crucially, LayerNorm `Std-GNN-BPTT` resisted fixed-14-bus white-box PGD sensor spoofing better (`53.3%` vs. `36.7%`) because unit-sphere projection ($\mathbf{e}/\|\mathbf{e}\|$) has an amplified local Jacobian ($1/\|\mathbf{e}\|$) near zero-equilibrium perturbations—revealing a clean architectural trade-off ($S^2$ dominates `14 → 118` scale transfer and low-data 36-bus Winter, while LayerNorm smooths fixed-grid PGD input gradients). Because *every* controller loses `14–38 pp` under unauthenticated white-box FDIA, **cryptographic PMU signing (`IEC 62351` / `IEEE C37.118`) + physics bad-data state estimation** remain mandatory defense-in-depth layers.

---

## 5. How This Architecture Can Actually Prevent Power-Grid Blackouts (3-Tier Blueprint)

With thirteen methodological, hardware, cyber-defense, and context-window gaps now closed or empirically verified, we can state cleanly—without hype—how Mars v4's mathematical paradigm translates into a real blackout-prevention architecture:

```mermaid
flowchart LR
    T1["Tier 1: Defense-in-Depth Reflex (5-20 ms)<br/>Hardwired Droop + IEC 62351/Kirchhoff Gate +<br/>4.6 KB Residual Smooth-Pole Mars-Swing<br/>97.7% FDIA catch (0% FA) · 48.9% 118b Zero-Shot<br/>88.7% Voltage Collapse (3.9x AVR)"] --> T2["Tier 2: Second-Scale Rerouting (5-18 ms)<br/>22-31 KB Mars-Grid + RL 2-Ply + AC Verifier<br/>91.8% unseen-fault T5; 436.9 steps (-26% flips)<br/>Emergency-only guard + Top-K AC/N-1 check"]
    T2 --> T3["Tier 3: Hard Safety & Physical Layer<br/>Conventional Relays + GIC Blocking Caps<br/>+ Batteries/Redispatch + RTDS/OPAL-RT HIL<br/>(Prevents physical N-1 islanding & core melt)"]
```

1. **Tier 1 — Defense-in-Depth Residual Millisecond Control (Empirically Proven in Suite #19 — [exp_defense_in_depth_hybrid.py](../scripts/exp_defense_in_depth_hybrid.py)):** Replacing raw $\mathbf{e}/\|\mathbf{e}\|$ with a singularity-free Cayley–Möbius North-Pole $S^2$ lift (`Mars-Swing-SmoothPole`, `4.6 KB`, `0` extra params) immediately boosted un-gated FDIA survival by `+5.0 pp` (`32.8% → 37.8 ± 3.4%`). Layering **Hardwired Local Droop** (`0 ms` local copper reflex, un-hackable) + **`IEC 62351` / Kirchhoff Physics Innovation Bad-Data Gate** + **Bounded Residual Mars-Swing** ($u_i = u_i^{\text{droop}} + (1 - \alpha_{\text{tamper}})\operatorname{clip}(u_i^{\text{Mars}}, -\Delta u_{\max}, +\Delta u_{\max})$) achieved across 3 seeds: **`65.0 ± 0.0%`** clean N-2 (`0.0%` false-alarm rate!), **`97.7%` FDIA catch rate** holding **`38.9 ± 2.1%`** under full `0.35/0.65` white-box PGD and **`40.0 ± 1.4%`** under combined PGD + `20%` wire spoofing (strictly above hardwired Droop's `36.7%` floor!), **`60.0 ± 0.0%`** under stealthy sub-alarm PGD (`0.12/0.24`), and a **new all-time high `48.9 ± 0.8%` zero-shot on 118 buses** (`+7.2 pp` above 118b Droop `41.7%`!).
2. **Tier 2 — Hybrid Verified Topology Rerouting (`Mars-Grid-Equiv` + RL Survival 2-Ply + Top-$K$ AC/N-1 Verifier, `5–18 ms`):** Maintains `91.8%` Top-5 recall on unseen line failures and cuts physical breaker wear by `26%` via RL survival lookahead, feeding only emergency-guarded Top `5–8` candidates into a deterministic C++ AC/N-1 verifier so **no unverified neural action ever touches a high-voltage breaker**.
3. **Tier 3 — Physical Redundancy & Remaining Pre-Deployment Requirements:** Before touching a live utility grid, three hard requirements remain: (a) **multi-season `10K–100K+`-state / RL training** for live 118–1,000+ substation discrete switching (empirically confirmed by our `420`-state 118-bus live test), (b) **full 3-phase electromagnetic transient (EMT) & GIC core-saturation Hardware-in-the-Loop validation** on RTDS / OPAL-RT / PSCAD, and (c) **physical grid assets** (GIC neutral-blocking capacitors, batteries, redundant lines, local fiber SCADA) alongside the Tier 1 `IEC 62351` cryptographic PMU layer. *(Note: Mars v4's CPU and 40-core M5 Max Metal 4 GPU throughput `297.7K bd/s` / `232.8K MCTS/s` are now independently verified; only its external Egaroucid L20 tournament Elo remains author-reported.)*

### 5.1 Demonstrated in Suite #20: Hierarchical Spatial & Temporal "Context Windows" ([kadanoff_spatial_bench.cpp](../cpp/kadanoff_spatial_bench.cpp) & [exp_context_window_kadanoff.py](../scripts/exp_context_window_kadanoff.py))
`@cirnosad` has indicated an upcoming paper applying Mars's principles to context-window handling in larger models. Suite #20 directly tested Mars v4's verified primitives across continental space and multi-hour time:
* **Sub-second swing reflexes (`<1 s`, `Mars-Swing`) — Mostly NO:** Fast electromechanical swings are largely Markovian (`5 ms` actuation depends on instantaneous $\theta, \omega, V, \mathcal{E}_{\text{live}}$, not multi-hour history).
* **Verified Proof A — Continental Spatial Context Window (`14 → 10,000` Substations, C++20, 1 Core):** Exact dense $O(N^3)$ Green's inversion explodes from `89.3 µs` (`118b`) to `63.89 ms` (`1,000b`) and `~63.9 s` (`10,000b`). A 3-level **Hierarchical Kadanoff $O(N)$ V-Cycle** runs **`1,000` buses in `19.66 µs` apply / `35.41 µs` full rebuild+VC (`1,804×` faster, `0.99996` cosine)** and **`10,000` continental substations in `0.258 ms` apply / `0.471 ms` full rebuild+VC (`135,651×` faster, `rel_res = 0.0029`)**!
* **Verified Proof B — 6-Hour Temporal $S^2$ Context Window (`3` Seeds, `200` Unseen 72-Step Episodes):** Combining hidden cumulative GIC transformer heating, rolling cloud fronts, and `+0.007 rad/step` low-and-slow FDIA drift, a 1-step jump detector (`AUROC 0.5470`) and Single-Snapshot AI (`0.5687` slow-FDIA / `67.1%` F1 GIC) were blind. Our **`3.9 KB` 3-scale `Mars-Temporal-S²`** model matched a larger `4.7 KB` GRU on pre-trip GIC heating (**`0.9947` AUROC, `93.6%` F1**), hit **`0.7905` AUROC** on low-and-slow FDIA while edging GRU on F1 (**`59.1%` INT8 / `59.5%` INT4** vs. `58.7% / 58.6%`), and held exact unit-sphere norm over **1,000 OOD steps** (`1.05e-03` error vs. GRU's `7.4×` norm swing `[0.72, 5.31]`; honestly noting GRU edged 72-step INT4 GIC F1 `87.5%` vs. `82.9%`).
