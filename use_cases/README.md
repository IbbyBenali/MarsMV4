# Mars v4 Community Use Cases

This directory collects independent, reproducible real-world translations of **Mars v4**'s core mathematical primitives—native-$S^2$ Cayley–Möbius LLG spinor dynamics, discrete Graph-Laplacian Green's operators, weight-tied Kadanoff V-cycles, and cache-resident Q1.15/INT8 inference—beyond Othello.

> **Licensing & Attribution:** All contributions in `use_cases/` are governed by the repository's root [LICENSE](../LICENSE) (`MITNC-1.0`, EVAC Corporation / `@cirnosad`). The core Othello engine in `src/` and `mac/` is untouched.

## Available Use Cases

| Directory | Domain | Model Footprint | Key Verified Result (5-Seed Multi-Run) |
| :--- | :--- | :---: | :--- |
| [power_grid_blackout_prevention/](power_grid_blackout_prevention/) | Real-time AC power-grid cascading blackout & solar/geomagnetic storm stabilization (RTE France Grid2Op + 2nd-order IEEE-14 swing dynamics) | `4.6 KB` (`Mars-Swing`) – `24.2 KB` (`Mars-Grid-36`) INT8 | **36-bus zero-shot Winter `>4.5σ` breakout** (`227.2 ± 17.7` vs. `151.9 ± 10.6` Std-GNN w/ exact same Green's); **14-bus unseen Line-12 `91.8%` Top-5**; **`4.6 KB` realistic sparse/noisy G5 solar storm `20.0 ± 0.0%`** (`2.67×` droop); **`86.1 µs` FP32 / `111.0 µs` true INT8/Q1.15** C++20/NEON end-to-end fault latency |
