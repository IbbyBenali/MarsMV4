# Mathematical Proofs, Derivations & Code Correspondence

This document provides self-contained proofs for the geometric primitives translated from **Mars v4** ([src/marsv4_cpu_ref.h](../../src/marsv4_cpu_ref.h)) to **Mars-Grid** and **Mars-Swing**, establishing exact $S^2$ unitarity, fixed-point stability, and the graph-Laplacian structural analogy to linearized AC power-network and quasi-DC Geomagnetically Induced Current (GIC) equations.

> **Important Empirical Caveat (Blank-Map Ablation):** While Section 2 below documents the structural analogy between Graph-Laplacian resolvents and linearized AC / GIC equations, our neural code builds `G_live = (0.5I + L_norm)^-1` from unweighted binary line connectivity (not electrical susceptance $B_{ij}$ or grounding resistance $R_g$) and passes it only as an additive scalar bias inside attention softmax (`ebias = U_e @ ops`). Blank-map ablations (`ops = 0`) showed that the trained Mars models barely read `ops`. Further follow-up controls (`exp_36bus_attn_vs_s2.py`) showed that on the 36-bus Winter task, replacing $S^2$ LLG with ordinary LayerNorm inside the same bilinear attention block (`Attn-LN-36`) already recovers most of the gain over graph-convolution baselines (`220.6` vs `232.8`), with $S^2$ LLG adding a smaller further margin.

---

## 1. Exact $S^2$ Unitarity of Mars v4's Cayley–Möbius LLG Integrator

In Mars v4 (`Rot3_64` & `S2Llg64`, [src/marsv4_cpu_ref.h:1049-1074](../../src/marsv4_cpu_ref.h#L1049-L1074)) and our PyTorch adaptation `s2_llg_step` ([scripts/mars_grid_demo.py](scripts/mars_grid_demo.py)), each hidden state $\mathbf{s} \in S^2 = \{\mathbf{x} \in \mathbb{R}^3 : \|\mathbf{x}\|_2 = 1\}$ is updated under an effective field $\mathbf{B} \in \mathbb{R}^3$, precession coefficient $c_\omega = \frac{1}{2}\operatorname{softplus}(\omega) > 0$, and Gilbert damping $\gamma = 0.8\,\sigma(\tilde{\gamma}) \in (0, 0.8)$ via two sequential rational maps:

### Theorem 1 (Bounded Cayley $SO(3)$ Precession Preserves $S^2$)
Let $\mathbf{r} = \alpha\,\mathbf{B} \in \mathbb{R}^3$ with bounded step $\alpha = c_\omega / \sqrt{1 + c_\omega^2 \|\mathbf{B}\|^2 / u_{\max}^2}$ ($u_{\max} = 1.25$), and define:
$$\mathbf{s}_{\text{rot}} = \mathbf{s} + \frac{2}{1 + \|\mathbf{r}\|^2}\Big(\mathbf{r} \times \mathbf{s} + \mathbf{r} \times (\mathbf{r} \times \mathbf{s})\Big).$$
Then $\|\mathbf{s}_{\text{rot}}\|_2 = \|\mathbf{s}\|_2 = 1$ identically for all $\mathbf{r} \in \mathbb{R}^3$.

**Proof.** Let $[\mathbf{r}]_\times \in \mathfrak{so}(3)$ denote the skew-symmetric cross-product matrix ($[\mathbf{r}]_\times \mathbf{v} = \mathbf{r} \times \mathbf{v}$). Using the Cayley transform $R(\mathbf{r}) = (I - [\mathbf{r}]_\times)^{-1}(I + [\mathbf{r}]_\times)$, expand via the minimal polynomial $[\mathbf{r}]_\times^3 = -\|\mathbf{r}\|^2 [\mathbf{r}]_\times$:
$$(I - [\mathbf{r}]_\times)^{-1} = I + \frac{1}{1 + \|\mathbf{r}\|^2}\big([\mathbf{r}]_\times + [\mathbf{r}]_\times^2\big),$$
so
$$R(\mathbf{r}) = I + \frac{2}{1 + \|\mathbf{r}\|^2}\big([\mathbf{r}]_\times + [\mathbf{r}]_\times^2\big).$$
Since $[\mathbf{r}]_\times^\top = -[\mathbf{r}]_\times$ commutes with $(I - [\mathbf{r}]_\times)^{-1}$,
$$R(\mathbf{r})^\top R(\mathbf{r}) = (I - [\mathbf{r}]_\times)(I + [\mathbf{r}]_\times)^{-1}(I - [\mathbf{r}]_\times)^{-1}(I + [\mathbf{r}]_\times) = I,$$
and $\det R(\mathbf{r}) = +1$. Thus $R(\mathbf{r}) \in SO(3)$ and $\|\mathbf{s}_{\text{rot}}\|_2 = \|R(\mathbf{r})\mathbf{s}\|_2 = \|\mathbf{s}\|_2 = 1$. $\square$

### Theorem 2 (Möbius / Hyperbolic Gilbert Damping Preserves $S^2$)
Let $\mathbf{p} = \frac{\gamma}{2\sqrt{1 + \|\mathbf{B}\|^2}}\,\mathbf{B}$ (note $\|\mathbf{p}\| < 0.4 < 1$), set $p_0 = 1 + \frac{1}{4}\|\mathbf{p}\|^2$, and define:
$$\mathbf{s}' = \frac{(p_0^2 - \|\mathbf{p}\|^2)\,\mathbf{s}_{\text{rot}} + 2(\mathbf{p}\cdot\mathbf{s}_{\text{rot}} + p_0)\,\mathbf{p}}{(p_0^2 + \|\mathbf{p}\|^2) + 2 p_0 (\mathbf{p}\cdot\mathbf{s}_{\text{rot}})}.$$
Then $\|\mathbf{s}'\|_2 = 1$ identically whenever $\|\mathbf{s}_{\text{rot}}\|_2 = 1$, and $\mathbf{s}' \to \hat{\mathbf{B}}$ monotonically as $\gamma$ increases (exact discrete-time Landau–Lifshitz–Gilbert damping).

**Proof.** Denote $u = \mathbf{p}\cdot\mathbf{s}_{\text{rot}}$, $q = \|\mathbf{p}\|^2$, $A = p_0^2 - q$, $C = 2(u + p_0)$, and denominator $D = p_0^2 + q + 2 p_0 u$. Using $\|\mathbf{s}_{\text{rot}}\|^2 = 1$, the squared norm of the numerator is:
$$\begin{aligned}
\|A\,\mathbf{s}_{\text{rot}} + C\,\mathbf{p}\|^2
&= A^2 + 2 A C u + C^2 q \\
&= (p_0^2 - q)^2 + 4(p_0^2 - q)(u + p_0)u + 4(u + p_0)^2 q \\
&= p_0^4 - 2 p_0^2 q + q^2 + 4 p_0^2 u^2 + 4 p_0^3 u - 4 q u^2 - 4 q p_0 u + 4 q u^2 + 8 q p_0 u + 4 q p_0^2 \\
&= p_0^4 + 2 p_0^2 q + q^2 + 4 p_0 u (p_0^2 + q) + 4 p_0^2 u^2 \\
&= (p_0^2 + q + 2 p_0 u)^2 = D^2.
\end{aligned}$$
Since $p_0 = 1 + q/4$ satisfies $p_0^2 - q = (1 + q/4)^2 - q = (1 - q/4)^2 > 0$ for all $q \in [0, 4)$ (and here $q = \|\mathbf{p}\|^2 < 0.16 \ll 4$), we have $p_0 > \sqrt{q}$ and hence $D \ge (p_0 - \sqrt{q})^2 > 0$. Dividing by $D^2$ yields $\|\mathbf{s}'\|_2^2 = 1$. In stereographic coordinates (the Poincaré ball / Möbius gyrogroup action), this is the exact Lorentz boost along $\hat{\mathbf{p}}$ in $SO^+(3,1)$ acting on the celestial sphere $S^2$, which integrates the Gilbert damping flow $\dot{\mathbf{s}} = -\mathbf{s} \times (\mathbf{s} \times \mathbf{B})$ without transcendental functions. $\square$

### Corollary 1 (Quantization & Depth Stability)
Because every intermediate representation $\mathbf{s}_{i,h} \in S^2$ satisfies $\max_c |s_{i,h,c}| \le 1$ across arbitrary weight-tied rollout depth $K$, activations can never diverge or collapse to zero, eliminating the need for `LayerNorm` and allowing direct fixed-point Q1.15 storage (`int16_t` with Newton–Schulz re-unitarization $\mathbf{s} \leftarrow \frac{1}{2}(3 - \|\mathbf{s}\|^2)\mathbf{s}$). Empirically verified:
* Mars v4 128-loop unitarity (FP64): `2.22e-16`; dyadic halving error: `1.67e-16`.
* Mars-Grid 128-loop unitarity (FP32): `3.58e-07`.
* Mars-Grid true C++20 INT8-weight + Q1.15-state (`cpp/mars_grid_e2e_int8.cpp`, FP32 intermediate math): `max |norm - 1| = 2.37e-05` with `32/32` RefTop1-in-Top5 parity.
* Mars-Swing true C++20 Packed-INT4 weights + Q1.15 state rounding (`2.12 KB` packed linear weights, FP32 intermediate arithmetic in `cpp/mars_swing_int4.cpp`): `max |norm - 1| = 3.04e-05`, surviving `42.5%` of closed-loop synthetic storm proxy events vs. `41.2%` FP32/INT8 (`0%` quantization loss).

---

## 2. Structural Analogy: Graph-Laplacian Green's Operators vs. AC Power Flow & Quasi-DC GIC Networks

### 2.1 AC Power-Flow Linearization & Line-Outage Sensitivity (LODF)
In a transmission network with bus susceptance matrix $B_{\text{bus}} = L_w$ (weighted Graph Laplacian of active transmission lines), the DC power-flow approximation satisfies:
$$L_w\,\boldsymbol{\theta} = \mathbf{P}_{\text{inj}}, \qquad \boldsymbol{\theta} = L_w^+\,\mathbf{P}_{\text{inj}}.$$
When transmission line $e = (u, v)$ trips, the new Laplacian is a rank-1 perturbation $L_w' = L_w - b_e \mathbf{a}_e \mathbf{a}_e^\top$. By the Sherman–Morrison formula, the post-outage inverse $(L_w')^+$ shifts globally across the entire graph—producing the classical **Line Outage Distribution Factors (LODFs)** that dictate which distant lines absorb the diverted power.

Mars-Grid replaces Mars v4's fixed $8 \times 8$ board Green's operators ([src/marsv4_cpu_ref.h:340-530](../../src/marsv4_cpu_ref.h#L340-L530)) with the **regularized live normalized Graph-Laplacian resolvents (Green's functions)**:
$$L_{\text{norm}} = I - D_{\text{live}}^{-1/2} A_{\text{live}} D_{\text{live}}^{-1/2}, \qquad G_\alpha = (\alpha I + L_{\text{norm}})^{-1}, \quad \alpha \in \{0.5, 1.0\}.$$
Because $L_{\text{norm}} \succeq 0$ and $\alpha > 0$, $(\alpha I + L_{\text{norm}})$ is **strictly symmetric positive definite (SPD)** even if an outage splits the grid into disconnected islands. Note that our implementation uses unweighted binary adjacency ($A_{uv} \in \{0,1\}$, not electrical susceptance $B_{ij}$), making this a structural graph analogy rather than an exact admittance matrix $Y_{\text{bus}}$; in native C++20, inverting $G_{\text{live}}$ takes `0.45–0.51 µs` ($N=14$), `16.7–17.0 µs` ($N=36$), and `466 µs` ($N=118$). As noted above, blank-map ablations show the trained attention layers largely ignore this additive bias in the current architecture.

### 2.2 Quasi-DC Geomagnetically Induced Currents (GICs)
During a G5 geomagnetic storm (CME), time-varying magnetospheric currents induce a horizontal geoelectric field $\mathbf{E}(t)$ along transmission corridors, creating quasi-DC voltage sources $V_{ij} = \int_{\ell_{ij}} \mathbf{E}\cdot d\boldsymbol{\ell}$ across lines of resistance $R_{ij}$ connected to substations with grounding resistance $R_{g,i}$ (Boteler & Pirjola, 2014). By Kirchhoff's Current Law, substation neutral potentials $\mathbf{v}_g$ satisfy:
$$\big(\operatorname{diag}(R_g^{-1}) + L_{\text{DC}}\big)\,\mathbf{v}_g = \mathbf{J}_{\text{geo}},$$
which is mathematically identical in form to the regularized Graph-Laplacian Green's operator $(\alpha I + L_{\text{live}})^{-1}$.

### 2.3 Simplified Electromechanical Swing & 3rd-Order Coupled Voltage-Collapse Proxy Dynamics
Sub-second generator rotor experiments (`scripts/exp_close_gap3_swing.py`, `exp_geomagnetic_storm.py`, `exp_close_w1_w3a_swing.py`, `exp_bptt_physics_redteam.py`) integrate a simplified synthetic 2nd-order swing (Kuramoto-with-inertia) ODE via 4th-order Runge–Kutta (`dt = 5–10 ms`, `1.5–1.8 s`), using IEEE/Grid2Op wiring graphs paired with synthetic line weights, inertia, damping, shocks, and full-bus `±1.80 pu` batteries (except in the sparse 5-bus sub-test):
$$M_i \frac{d\omega_i}{dt} + D_i \omega_i = P_i - \sum_{j=1}^N B_{ij}(t)\sin(\theta_i - \theta_j) + u_i(t), \qquad \frac{d\theta_i}{dt} = \omega_i,$$
where $\sum_i u_i(t) = 0$ enforces zero-sum active-power balance across controlled inverters/batteries (or strictly restricted to sparse buses $i \in \{0,1,5,7,13\}$ with `25 ms` telemetry ring-buffer lag, PMU Gaussian noise, and ramp-rate clamping). In our Red-Team Blind Spot C suite (`scripts/exp_bptt_physics_redteam.py`), this is coupled to a **3rd-order dynamic bus-voltage collapse DAE** with reactive power $Q_{\text{elec}}(\theta, V)$ and GIC transformer saturation drain $Q_{\text{GIC}}$:
$$\tau_V \frac{dV_i}{dt} = E_f - V_i - 0.18\,\big(Q_{\text{elec},i}(\theta, V) + Q_{\text{GIC},i}\big) + 0.35\,u_{Q,i}, \qquad \text{blackout if } \min_i V_i(t) < 0.70\text{ pu}.$$

---

## 3. Per-Substation Equivariant Policy Readout
Mirroring Mars v4's per-square equivariant readout (`src/marsv4_cpu_ref.h`), `MarsGrid14EquivNet` and `MarsGrid36EquivNet` score every candidate busbar switching action $a$ acting on substation $s(a)$ from that substation's own final spinor state, its regional zone aggregate, and the global state:
$$\mathbf{h}_s = \operatorname{SiLU}\!\Big(W_{\text{sub}}\big[\mathbf{S}_s \,\|\, \mathbf{M}_{\text{zone}(s)} \,\|\, \mathbf{M}_{\text{glb}} \,\|\, \boldsymbol{\phi}\big] + \mathbf{b}_{\text{sub}}\Big), \qquad z_a = \langle \mathbf{h}_{s(a)}, \mathbf{e}_a \rangle + b_a.$$
This decouples parameter count from the quadratic $N \times |\mathcal{A}|$ flat-MLP bottleneck (keeping `Mars-Grid-36` at `24,796` params = `24.2 KB` INT8 vs. `31,300` params for `Plain-MLP-36`) and lets every action read its own substation's local hidden state alongside zone and global context.

---

## 4. Singularity-Free North-Pole $S^2$ Lifting & Kadanoff $O(N)$ / Multi-Scale Context Extensions (Suites #19–#20)

### Proposition 4 (Singularity-Free $S^2$ Embedding via Cayley–Möbius North-Pole Lift)
In raw radial normalization $\mathbf{s}_0 = \mathbf{e} / \sqrt{\|\mathbf{e}\|^2 + \epsilon}$, the local Jacobian $\partial \mathbf{s}_0 / \partial \mathbf{e} = \|\mathbf{e}\|^{-1}(I - \mathbf{s}_0 \mathbf{s}_0^\top)$ diverges as $\|\mathbf{e}\| \to 0$, giving white-box PGD adversaries extra directional leverage near zero-equilibrium (observed empirically in Suite #18: `32.8%` clean Mars vs. `53.3%` LayerNorm GNN). Replacing radial normalization with Mars v4's exact Cayley–Möbius update anchored at the North Pole $\mathbf{n} = (0,0,1)^\top$,
$$\mathbf{s}_0 = \operatorname{d\_s2\_llg}(\mathbf{n}, \mathbf{e}, c_\omega = 0.75, \gamma = 0.65),$$
preserves $\|\mathbf{s}_0\|_2 = 1$ identically everywhere in $\mathbb{R}^3$ (by Theorems 1–2) while maintaining a smooth, globally bounded Lipschitz Jacobian at $\mathbf{e} = \mathbf{0}$ and across all of $\mathbb{R}^3$ (`0` extra parameters; lifted un-gated FDIA survival `+5.0 pp` to `37.8%` on the 60-event synthetic suite).

### Proposition 5 (Hierarchical Kadanoff $O(N)$ Resolvent & Multi-Scale $S^2$ Temporal Recurrence)
1. **Spatial $O(N)$ Scaling (`cpp/kadanoff_spatial_bench.cpp`):** Because $M = 0.5I + L_{\text{norm}}$ is strictly diagonally dominant and sparse ($\bar{d} \approx 3.4$ edges/node on a synthetic mesh), coarsening $N$ nodes hierarchically by factor $16$ per level ($N \to N/16 \to N/256$) with damped Jacobi smoothing ($\nu = 4$) and an exact dense coarse solve at $N_c \le 48$ evaluates an approximate linear solve $M^{-1}\mathbf{b}$ in $O(N)$ work (`0.471 ms` full rebuild+V-cycle / `0.258 ms` apply at $N = 10{,}000$, `rel_res = 0.0029`, `0.99996` cosine vs. exact at $N = 1{,}000$). *Note:* This benchmarks the sparse linear solver alone on a synthetic mesh (not a neural network running at $N = 10{,}000$), and practical utility tools already use sparse LU / Cholesky / AMG rather than dense $O(N^3)$ inversion.
2. **Multi-Scale $S^2$ Temporal Memory (`scripts/exp_context_window_kadanoff.py`):** Partitioning $H = 12$ unit spinors across 3 geometric timescales (fast 5-min, medium 30-min, slow 3-hr damping/precession rates) and updating $\mathbf{s}(t) = \operatorname{d\_s2\_llg}(\mathbf{s}(t-1), \mathbf{B}(t))$ guarantees $\|\mathbf{s}(t)\|_2 = 1$ across arbitrary continuous horizons (`max |norm - 1| = 1.05e-03` over 1,000 OOD steps vs. `7.4×` Euclidean norm drift in a matched GRU).
