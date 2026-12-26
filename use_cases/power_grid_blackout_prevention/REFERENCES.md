# References & Provenance

## 1. Original Architecture & Creator Attribution
1. **`@cirnosad` (Korobochka) / EVAC Corporation (2026).** *Mars v4 (`MarsV4_H4_MasterV4_L26`) — 64 KB Native-$S^2$ Spinor Othello Engine.* GitHub repository: https://github.com/evaccorp/MarsMV4 (commit `420e29b5`, Dec 25, 2026; `MITNC-1.0` License).
2. **`@cirnosad` (Dec 2026).** Public engineering lab notes & release thread inviting reverse-engineering (`x.com/cirnosad/status/2133913027875635691`, `status/2135400430343762151`, `status/2136609816579912117`).

## 2. Power-Grid Simulators, Benchmarks & Control Literature
3. **Donnot, B. / RTE France (2020–2026).** *Grid2Op: A Testbed Platform to Model Sequential Decision Making in Power Systems.* Open-source library (`v1.13.0`), https://github.com/rte-france/Grid2Op.
4. **Donnot, B. / RTE France (2020–2026).** *LightSim2Grid: Fast C++ AC Power-Flow Backend for Grid2Op.* (`v1.4.0`), https://github.com/BDonnot/lightsim2grid.
5. **Marot, A., Donnot, B., Dulout, G., et al. (2020–2022).** *Learning to Run a Power Network Challenge for Training Topology Controllers (L2RPN NeurIPS 2020 Track 1, WCCI 2020, ICAPS 2021, WCCI 2022 118-Substation Grid).* NeurIPS / WCCI Competition Tracks / Electric Power Systems Research.
6. **Thurner, L., Scheidler, A., Schäfer, F., et al. (2018).** *pandapower — An Open-Source Python Tool for Convenient Modeling, Analysis, and Optimization of Electric Power Systems.* IEEE Transactions on Power Systems, 33(6), 6510–6521.
7. **Christie, R. D. (1993).** *Power Systems Test Case Archive: IEEE 14-Bus & IEEE 118-Bus Test Systems.* University of Washington, Department of Electrical Engineering.
8. **Kundur, P. (1994).** *Power System Stability and Control.* McGraw-Hill. (Classical 2nd-order swing equation, electromechanical rotor synchronization, and N-1 contingency security.)
9. **Dörfler, F., & Bullo, F. (2012).** *Synchronization and Transient Stability in Power Networks and Nonuniform Kuramoto Oscillators.* SIAM Journal on Control and Optimization, 50(3), 1616–1642.

## 3. Solar / Geomagnetic Storm (GIC) Blackout Literature
10. **Bolduc, L. (2002).** *GIC Observations and Studies in the Hydro-Québec Power System.* Journal of Atmospheric and Solar-Terrestrial Physics, 64(16), 1793–1802. (Analysis of the March 13, 1989 90-second geomagnetic blackout.)
11. **Boteler, D. H., & Pirjola, R. J. (2014).** *Comparison of Methods for Modelling Geomagnetically Induced Currents.* Annales Geophysicae, 32(9), 1177–1187. (Weighted Graph-Laplacian DC nodal network formulation for GIC distribution.)
12. **NERC (2013–2024).** *TPL-007 Transmission System Planned Performance for Geomagnetic Disturbance Events.* North American Electric Reliability Corporation Reliability Standards.

## 4. Geometric Integrators, Graph Operators & Matrix Optimizers
13. **Landau, L. D., & Lifshitz, E. M. (1935); Gilbert, T. L. (2004).** *A Phenomenological Theory of Damping in Ferromagnetic Materials.* IEEE Transactions on Magnetics, 40(6), 3443–3449. (LLG dynamics on $S^2$.)
14. **Lewis, D., & Nigam, N. (2003).** *Geometric Integration on Spheres and Some Interesting Applications.* Journal of Computational and Applied Mathematics, 151(1), 141–170. (Cayley transform $SO(3)$ integrators.)
15. **Löwdin, P.-O. (1950).** *On the Non-Orthogonality Problem Connected with the Use of Atomic Wave Functions in the Theory of Molecules and Crystals.* Journal of Chemical Physics, 18(3), 365–375. (Symmetric $S^{-1/2}$ basis orthonormalization used in Mars v4 startup.)
16. **Gupta, V., Koren, T., & Singer, Y. (2018); Jordan, K. et al. (2024).** *Shampoo: Preconditioned Stochastic Tensor Optimization* / *Muon: MomentUm Orthogonalized by Newton–Schulz.* (Family of matrix-orthogonalized optimizers related to Mars v4's `MP-2S` in `src/mp2s_optimizer.h`.)

## 5. Adversarial Cyber-Physical Grid Attacks & Telemetry Authentication
17. **Liu, Y., Ning, P., & Reiter, M. K. (2011).** *False Data Injection Attacks against State Estimation in Electric Power Grids.* ACM Transactions on Information and System Security (TISSEC), 14(1), 1–33.
18. **Madry, A., Makelov, A., Schmidt, L., Tsipras, D., & Vladu, A. (2018).** *Towards Deep Learning Models Resistant to Adversarial Attacks.* ICLR 2018. (Projected Gradient Descent white-box attacks & minimax adversarial training applied in Suite #18.)
19. **IEC 62351 & IEEE C37.118 (2011–2024).** *Power Systems Management and Associated Information Exchange — Data and Communications Security* & *Standard for Synchrophasor Measurements for Power Systems.* (Cryptographic PMU message authentication required alongside neural grid defenders.)
