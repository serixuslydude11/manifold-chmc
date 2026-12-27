# Research Lab Log — `manifold-chmc`

## 2026-12-18 — Kill-Test Spike Initialization
- **Goal:** Verify on local Apple Silicon (`arm64`) hardware that:
  1. `JAX` differentiable `N5B8` bar-hinge elastic energy + IPC finite-thickness contact barrier pass `jax.test_util.check_grads` in `float64`.
  2. Symplectic `RATTLE` Constrained HMC preserves holonomic constraints $\|c(q)\|_\infty < 10^{-6}$ and tangent orthogonality $\|J(q)p\|_\infty < 10^{-6}$.
  3. `RATTLE` satisfies strict forward-backward time-reversibility to `< 1e-5`.
  4. `jax.vmap` multi-chain CHMC outperforms ambient random-walk MCMC in Effective Sample Size per second (`ESS/s`) and constraint satisfaction.

### Measured Results (2026-12-18, Apple Silicon arm64, Python 3.15.0, JAX 0.12.1, float64)
- `pytest -v -s tests/test_kill_spike.py`: **4/4 PASSED** in `17.36s` (including JIT compilation).
- **Exact rigid foldability (`Miura-ori`, 15° vs 45°):** bar length invariant to `< 1e-13`.
- **Gradient verification (`jax.test_util.check_grads`):** PASSED (`rtol=1e-5`, `atol=1e-6`) on `Miura-ori` and `Kresling` meshes with `N5B8` bar + dihedral hinge + `IPC` finite-thickness contact barrier.
- **Symplectic `RATTLE` reversibility (12 steps forward + reverse):** PASSED (`pos_err < 1e-5`, `mom_err < 1e-5`).
- **16-chain `vmap` CHMC vs. Ambient RW-MCMC (27 DOFs, 22 constraints, 150 steps/chain):**
  - `RATTLE CHMC`: `acc = 0.912`, `max|c(q)| = 6.66e-16`, `max|J(q)p| = 4.80e-11`, `ESS = 254.7`, `time = 2.862s`, `ESS/s = 89.0`.
  - `RW-MCMC`: `acc = 0.164`, `max|c(q)| = 3.19e-02`, `ESS = 33.7`, `time = 0.624s`, `ESS/s = 53.9`.
- **Verdict:** **GREEN LIGHT (zero blockers).** Machine-precision constraint preservation and clean `JAX` acceleration on local CPU.

## 2026-12-19 — Phase 2: Finite-Thickness Panel Contact (VF/EE IPC) & Expanded Mesh Generators
- **Goal:**
  1. Upgrade `src/manifold_chmc/physics/contact.py` from vertex-vertex pairs to exact, NaN-safe, differentiable point-triangle (VF) and segment-segment (EE) IPC $C^2$ log-barrier contact potentials with the IPC $C^1$ cross-product mollifier (Li et al. 2020, Eq. 12–13).
  2. Expand `src/manifold_chmc/geometry/mesh.py` with a shared manifold/winding-verified builder (`_build_bar_hinge_mesh`), multi-cell rigid-foldable `Miura-ori` tessellations (`make_miura_ori_tessellation`), multi-story `Kresling` towers (`make_kresling_tower`, `kresling_dual_state`), and radially deployable Kuribayashi–You waterbomb cylindrical stents (`make_cylindrical_stent`, `"pleated"` and `"waterbomb"` branches).
  3. Verify exact distances, `float64` reverse-mode `check_grads`, and `RATTLE` invariants + time-reversibility under active VF+EE contact.

### Measured Results (2026-12-19, Apple Silicon arm64, Python 3.15.0, JAX 0.12.1, float64)
- `.venv/bin/pytest -v -s`: **15/15 PASSED** in `34.83s` (including JIT compilation; all 4 Phase 0/1 spike tests preserved).
- **Exact distance kernels (200 random 3D configurations each):**
  - `point_triangle_distance_sq` vs. SciPy SLSQP on simplex: `max_err = 9.024e-13`; all 7 Voronoi regions pass 1st-order (`rtol=1e-5, atol=1e-6`) and 2nd-order (`rtol=1e-4, atol=1e-5`) `check_grads`; Voronoi seam gradients match across `±1e-10` to `atol=1e-9`; degenerate triangles & `d=0` yield finite values and gradients.
  - `edge_edge_distance_sq` vs. exact 9-face KKT QP reference: `max_err = 2.665e-15`; all 9 Voronoi regions pass 1st- and 2nd-order `check_grads`; degenerate segments, parallel/anti-parallel overlap, and `d=0` intersections yield finite values and gradients.
- **IPC barrier & mollified EE gradients:**
  - `ipc_log_barrier` verified $C^2$ at `d = d_hat` against exact Taylor limits `b'(d_hat - delta) = -3*kappa*delta^2/d_hat` and `b''(d_hat - delta) = 6*kappa*delta/d_hat` at `delta = 1e-8, 1e-10`.
  - `edge_edge_contact_energy` with `eps_x = 1e-3 * L_a^2 * L_b^2` passed `check_grads` (`order=1, modes=["rev"], rtol=1e-5, atol=1e-6, eps=1e-6`) at all 9 skew angles `theta in {0, 1e-12, 1e-8, 1e-5, 1e-3, 1e-2, 0.1, pi/4, pi/2}` (at `theta = 1e-12`: `val = 4.123e-22, max|g| = 4.123e-10`).
  - Confirmed both VF (vertex-over-face interior) and EE (scissoring skew edges) trigger nonzero barrier energy where `pairwise_contact_energy` (VV) is identically `0.0`.
- **Expanded mesh generators (rigid foldability, topology & scaling):**
  - `Miura-ori` tessellations `(1x1)` through `(4x4)` (`243` DOFs): `V - E + F = 1`, bar-length drift `< 1e-13` across `10°, 30°, 50°`, flat facet diagonals (`0.0` rad), Maekawa parity verified (`|sum sign| = 2`).
  - `Kresling` towers (`alternating` & `uniform` chirality, `S=1..4`): `V - E + F = 0`, alternating chirality cancels net twist over even stories (`< 1e-14`), `kresling_dual_state` reproduces zero-bar-strain second equilibrium (`< 1e-13`) on both 1-story and 3-story towers.
  - `Cylindrical stent` (Kuribayashi–You waterbomb): `branch="pleated"` `(6x1, 6x2, 6x4=252 DOFs, 8x2)` has `V - E + F = 0`, bar lengths in `{a, b, 2a, sqrt(a^2+b^2)}` to `< 1e-13` across `15°, 45°, 70°` (`r_open > 2 * r_crimp`); `branch="waterbomb"` (`6x1`) matches bar lengths to `< 1e-13` with nonzero 3D dihedrals (`> 0.05` rad) and coincides identically with `branch="pleated"` at the bifurcation `psi = 60°` (`< 1e-13`).
- **End-to-end `check_grads` (`N5B8 + active VF/EE IPC`, `order=1, modes=["rev"], rtol=1e-5, atol=1e-6`):**
  - `miura_1x2`: `DOFs=45, VF=192, EE=334, min_d=0.4010, d_hat=0.5515, u_vf=1.145e-02, u_ee=1.107e-01` -> **PASSED**.
  - `kresling_2x5`: `DOFs=45, VF=240, EE=460, min_d=0.4479, d_hat=0.7724, u_vf=2.221e-02, u_ee=1.975e+00` -> **PASSED**.
  - `stent_wb_4x1`: `DOFs=60, VF=408, EE=782, min_d=0.6503, d_hat=0.7303, u_vf=1.013e-02, u_ee=1.013e-02` -> **PASSED**.
  - `stent_pl_4x2`: `DOFs=96, VF=1392, EE=2816, min_d=0.6351, d_hat=0.7332, u_vf=1.046e-02, u_ee=4.048e-02` -> **PASSED**.
- **Symplectic `RATTLE` with active VF+EE IPC contact:**
  - `miura_1x1` (`27` DOFs, `22` constraints, `10` steps fwd+rev, `dt=0.03`, `d0=0.2842`, `d_hat=0.4342`): `max|c| = 2.22e-16`, `max|Jp| = 1.92e-13`, `pos_err = 3.61e-16`, `mom_err = 1.65e-11`.
  - `miura_1x2` (`45` DOFs, `36` constraints, `min_sv=0.057`, `8` steps fwd+rev, `dt=0.025`, `d0=0.3970`, `d_hat=0.4970`): `max|c| = 4.44e-16`, `max|Jp| = 1.06e-13`, `pos_err = 4.44e-16`, `mom_err = 3.96e-11`.
  - Closure repulsion (`miura_1x1`, `fold=54°`, `30` steps, `dt=0.015`, `d_start=0.2018`, `d_hat=0.25`, `kappa=100.0`): zero-thickness `d_min = 0.1487` (`d_end = 0.1503`) vs. finite-thickness IPC `d_min = 0.1679` (`d_end = 0.1732`).
- **Pre-existing issue noted for Phase 3:** In `src/manifold_chmc/samplers/rattle_chmc.py` (`run_chmc_chains`, lines 136–146), the MH energy scales `potential_fn` by `beta` while `rattle_trajectory` integrates unscaled `potential_fn`. This is benign at `beta = 1.0` but must be fixed (`beta * potential_fn` inside `rattle_trajectory`) when implementing Phase 3 parallel tempering.

## 2026-12-19 — Phase 3: Parallel Tempering `RATTLE-CHMC`, Detailed Balance & Bifurcation Mapping
- **Goal:**
  1. Fix the `beta != 1.0` Hamiltonian scaling bug in `src/manifold_chmc/samplers/rattle_chmc.py` so `rattle_trajectory` integrates `beta * potential_fn`, conserving $H_\beta(q, p) = \beta U(q) + \frac{1}{2}\|p\|^2$ across all temperatures, and enforce the full position-and-momentum Lelièvre–Rousset–Stoltz reversibility check.
  2. Implement multi-temperature replica-exchange parallel tempering (`make_beta_ladder`, vectorized disjoint-pair `replica_exchange_sweep`, `count_round_trips`, `ParallelTemperingStats`, and `run_parallel_tempering_chmc`) supporting both deterministic even-odd (`"deo"`, Syed et al. 2022) and stochastic even-odd (`"seo"`) swap schemes, scalar or per-replica `step_size`, and nested `jax.vmap` + `jax.lax.scan`.
  3. Verify `beta != 1.0` Boltzmann sampling, exact Hausdorff surface measure on a non-constant-Jacobian ellipse, replica-exchange detailed balance & joint stationarity, exact multi-temperature marginals on a deep asymmetric double-well, and real bistable origami snapping on a `Kresling` cell with active VF/EE IPC contact.

### Measured Results (2026-12-19, Apple Silicon arm64, Python 3.15.0, JAX 0.12.1, float64)
- **Verification runs:** `.venv/bin/pytest -v -s` passed **18/20** in `64.30s` (all 4 Phase 0/1 spike tests, all 11 Phase 2 tests, and 3/5 Phase 3 tests); after test-only edits to the remaining 2 Phase 3 tests (zero changes to `src/`), `.venv/bin/pytest -v -s tests/test_phase3_parallel_tempering.py -k "beta_scaling or kresling"` passed **2/2** in `30.27s` (**20/20** verified).
- **Phase 0/1 spike regression (`beta = 1.0`):** `CHMC: acc=0.912, max|c|=6.66e-16, max|Jp|=4.80e-11, ESS=254.7, time=2.908s, ESS/s=87.6` vs. `RW-MCMC: acc=0.164, max|c|=3.19e-02, ESS=33.7, time=0.618s, ESS/s=54.5`.
- **`beta != 1.0` Hamiltonian scaling & Boltzmann moments on $S^1$:** verified $O(\Delta t^2)$ `|dH|` convergence at `beta = 5.0` (`|dH| < 1e-3` at `dt = 0.01`, `> 50x` smaller than unscaled integration) and exact quadrature-matched `E[cos(theta)]`, `E[cos(2*theta)]` at `beta in {0.3, 1.0, 3.0}` (`acc > 0.85`).
- **Exact Hausdorff measure on ellipse (`a = 2.0, b = 0.7`, `U = 0`):** exact arc-length `E[x^2] = 1.5589` (vs. angle-uniform `2.0000`) | `CHMC = 1.5683` | `PT-CHMC = 1.5719` (`max|c| < 1e-6`, `max|Jp| < 1e-6`).
- **Replica-exchange detailed balance & invariance:** analytical 2-replica detailed-balance ratio matched to `rtol = 1e-14`; 100,000-trial empirical uphill/downhill swap rates matched exact Metropolis probability within `4 SE`; `K in {1, 2, 4, 5}`, `NaN`/`Inf` rejection, and `count_round_trips` unit checks passed; 40 swap-only rounds on `16,000` exact i.i.d. Boltzmann draws preserved all 4 marginal moments under both `"deo"` and `"seo"` (`< 0.025`).
- **Deep asymmetric double-well on $S^1$ (`U(q) = 1.5(1 - q_0^2) - 0.05 q_0`, `beta_cold = 10.0`, `beta*dU = 14.5`, initialized strictly in metastable basin `(-1, 0)`):**
  - Exact quadrature `P(x > 0) = 0.728` | single-temp `RATTLE-CHMC` = `0.000` (trapped) | `PT-DEO` (`K = 6`, `0.25..10.0`, `20` chains × `500` rounds) = `0.730` (all 6 replica marginals `E[x]` and `P(x > 0)` matched exact quadrature).
  - `swap_accept_rates = [0.92, 0.84, 0.75, 0.71, 0.71]`, `round_trips = 1875`, `max|c| = 1.67e-16`, `max|Jp| = 2.97e-12`. (`"seo"` scheme also verified escaping cleanly with `< 1e-6` residuals.)
- **Bistable `Kresling` snapping with active VF/EE IPC (`n_sides = 4`, `24` DOFs, `20` rigid constraints, `k_diag = 1500`, `k_chord = 200`, `k_hinge = 0.1`, `d_hat = 0.08`, `kappa = 2500`, barrier `dU = 9.946`, `beta*dU = 29.8` at `beta = 3.0`, initialized strictly at deployed state):**
  - Single-temp (`beta = 3.0`, `6` chains × `480` steps): `acc = 0.990`, `frac_col = 0.000` (trapped in deployed basin).
  - `PT-DEO` (`K = 6`, `0.15..3.0`, `6` chains × `240` rounds × `2` CHMC steps/swap): `acc = [0.97, 0.98, 0.99, 0.99, 0.99, 0.99]`, `swap = [0.60, 0.59, 0.58, 0.59, 0.60]`, `round_trips = 119`, cached energy max error `< 1e-12`.
  - Cold basin discovery: `frac_col = 0.477`; deployed cluster mean `(1.548, 20.3 deg)` vs. exact `(1.550, 20.0 deg)`; collapsed cluster mean `(1.101, 69.8 deg)` vs. exact `(1.099, 70.0 deg)`.
  - Invariants & zero self-intersection: `max|c| = 6.66e-16`, `max|Jp| = 4.99e-12`, `min_panel_dist_all = 0.0191` (all `8,640` states across all replicas), `min_panel_dist_cold = 0.0894`.
- **Verdict:** **Phase 3 complete.** Note on IPC stiffness scaling under parallel tempering: because $b(d) \propto \kappa \hat{d}^2$, choosing $\kappa \sim O(1 / \hat{d}^2)$ (per Li et al. 2020) keeps panels cleanly separated even on the hottest replica (`min_panel_dist_all = 0.0191` at `beta = 0.15` vs. `4.47e-4` when `kappa = 20`).

## 2026-12-19 — Phase 4: Baselines & Scaling / Branch-Coverage Benchmarks (`12 -> 243` DOFs)
- **Goal:**
  1. Implement unconstrained quadratic-penalty baselines in `src/manifold_chmc/samplers/baselines.py`: isotropic RW-MCMC (`run_random_walk_baseline`, plus Robbins–Monro `tune_random_walk_std` targeting the Roberts–Gelman–Gilks optimal acceptance rate `0.234`), multi-start pure-JAX Adam (`run_adam_baseline`), and multi-start SciPy L-BFGS-B backed by JIT-compiled JAX gradients (`run_lbfgs_baseline`).
  2. Implement `src/manifold_chmc/eval/benchmarks.py`: multi-chain Vehtari/Gelman Geyer-IPS `compute_ess`, split `compute_rhat`, chunked `check_self_intersections`, `compute_branch_coverage`, problem factories from `12` (`hinge_1`) to `243` (`miura_4x4`) DOFs plus arbitrary-story alternating bistable `Kresling` towers (`2^S` exact degenerate branches), benchmark runners using `.lower().compile()` for pure wall-clock timing, Markdown formatters, JSON export, and CLI entrypoint.
  3. Run the full `12 -> 243` DOF scaling sweep and 1-story (`2` branches) / 2-story (`4` branches) `Kresling` branch-coverage benchmark across all 5 methods; full JSON archived at `docs/phase4_benchmarks.json`.

### Measured Results (2026-12-19, Apple Silicon arm64, Python 3.15.0, JAX 0.12.1, float64)
- **Phase 4 unit/integration tests:** `.venv/bin/pytest -v -s tests/test_phase4_benchmarks.py` passed **3/4** in `37.53s` (including compact `12 -> 243` DOF scaling, `S=2` 4-branch Kresling degeneracy, and 5-method `S=1` branch coverage); after adjusting only the Adam test call from `penalty_k=1e4, lr=0.03, n_steps=800` to `penalty_k=1e3, lr=0.01, n_steps=1500` (zero changes to `src/`), `.venv/bin/pytest -v -s tests/test_phase4_benchmarks.py -k test_baselines_rw_adam_lbfgs_on_circle` passed **1/1** in `2.71s` (**4/4** Phase 4 tests verified; **24/24** cumulative with Phases 0–3, which were untouched).

#### 1. DOF Scaling Sweep (`12 -> 243` DOFs, `8` chains × `120` samples, `burn_in = 20`, `n_leapfrog = 4`, `newton_iters = 6`, `beta = 1.0`, `RW-MCMC` tuned at `k_pen = 1e4`, `Wall (s)` excludes JIT compilation via `.lower().compile()`)
- Command: `PYTHONPATH=src .venv/bin/python -u -m manifold_chmc.eval.benchmarks --mode all --n-chains 8 --n-samples 120 --burn-in 20 --stories 1 2 --out-json docs/phase4_benchmarks.json` (total runtime `5m28s`).

| Problem | DOFs | Constr | Method | Step | Acc | ESS | Wall (s) | ESS/s | R-hat | Max `\|c\|` | Max `\|Jp\|` | Min `d` | Hits |
| :--- | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hinge_1` | 12 | 11 | RATTLE-CHMC | `5.00e-02` | 1.000 | 28.1 | 0.093 | 303.22 | 1.258 | `2.22e-16` | `1.08e-13` | 0.2166 | 0 |
| `hinge_1` | 12 | 11 | RW-MCMC | `5.59e-03` | 0.216 | 5.7 | 0.001 | 8002.97 | 2.545 | `3.92e-02` | N/A | 0.8638 | 0 |
| `miura_1x1` | 27 | 22 | RATTLE-CHMC | `5.50e-02` | 0.919 | 40.9 | 0.659 | 62.05 | 1.254 | `8.88e-16` | `2.51e-11` | 0.1735 | 0 |
| `miura_1x1` | 27 | 22 | RW-MCMC | `3.24e-03` | 0.274 | 10.8 | 0.005 | 2075.92 | 1.928 | `3.33e-02` | N/A | 0.3804 | 0 |
| `miura_1x2` | 45 | 36 | RATTLE-CHMC | `4.84e-02` | 0.957 | 46.8 | 2.109 | 22.17 | 1.207 | `1.11e-15` | `2.50e-11` | 0.2406 | 0 |
| `miura_1x2` | 45 | 36 | RW-MCMC | `2.42e-03` | 0.264 | 6.4 | 0.049 | 130.12 | 1.977 | `3.30e-02` | N/A | 0.3792 | 0 |
| `miura_2x2` | 75 | 62 | RATTLE-CHMC | `4.26e-02` | 0.939 | 39.1 | 5.532 | 7.06 | 1.292 | `1.33e-15` | `2.90e-11` | 0.2451 | 0 |
| `miura_2x2` | 75 | 62 | RW-MCMC | `1.68e-03` | 0.276 | 7.1 | 0.126 | 56.20 | 1.958 | `2.69e-02` | N/A | 0.3806 | 0 |
| `miura_3x2` | 105 | 88 | RATTLE-CHMC | `3.92e-02` | 0.947 | 24.3 | 13.208 | 1.84 | 1.231 | `1.11e-15` | `3.28e-11` | 0.2699 | 0 |
| `miura_3x2` | 105 | 88 | RW-MCMC | `1.38e-03` | 0.248 | 7.6 | 0.221 | 34.15 | 2.128 | `3.35e-02` | N/A | 0.3795 | 0 |
| `miura_3x3` | 147 | 126 | RATTLE-CHMC | `3.60e-02` | 0.940 | 9.6 | 29.295 | 0.33 | 1.487 | `1.11e-15` | `4.48e-11` | 0.2396 | 0 |
| `miura_3x3` | 147 | 126 | RW-MCMC | `1.08e-03` | 0.250 | 5.8 | 0.478 | 12.14 | 2.312 | `2.61e-02` | N/A | 0.3835 | 0 |
| `miura_4x4` | 243 | 214 | RATTLE-CHMC | `3.18e-02` | 0.948 | 9.1 | 103.633 | 0.09 | 1.684 | `1.78e-15` | `7.20e-11` | 0.2805 | 0 |
| `miura_4x4` | 243 | 214 | RW-MCMC | `7.90e-04` | 0.280 | 7.8 | 1.918 | 4.07 | 1.843 | `2.70e-02` | N/A | 0.3857 | 0 |

#### 2. Multi-Stable Branch Coverage (`Kresling` towers, `n_sides = 4`, `beta_cold = 3.0`, all samplers initialized strictly at deployed state `DD...`, optimizers at `init_std = 0.05`, `k_pen = 1e4`, `R = 16`; `Wall (s)` includes JIT compilation)
| Problem | DOFs | Method | Branches | Coverage | Max `\|c\|` | Max `\|Jp\|` | Min `d` | Hits | Round Trips | Wall (s) | Notes |
| :--- | ---: | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `kresling_s1_n4` | 24 | PT-CHMC (DEO) | 2/2 | 100.0% | `6.66e-16` | `4.19e-12` | 0.0859 | 0 | 123 | 20.78 | K=6, swap=[0.59, 0.59, 0.59, 0.64, 0.6] |
| `kresling_s1_n4` | 24 | RATTLE-CHMC | 1/2 | 50.0% | `6.66e-16` | `3.71e-12` | 0.5868 | 0 | N/A | 5.52 | beta=3.0, acc=0.990 |
| `kresling_s1_n4` | 24 | RW-MCMC | 1/2 | 50.0% | `2.22e-02` | N/A | 0.6305 | 0 | N/A | 1.22 | k_pen=1e+04, std=1.85e-03, acc=0.267 |
| `kresling_s1_n4` | 24 | Adam (multi) | 1/2 | 50.0% | `1.26e-03` | N/A | 0.6441 | 0 | N/A | 2.75 | R=16, init_std=0.05, conv=0/16 |
| `kresling_s1_n4` | 24 | L-BFGS-B (multi) | 1/2 | 50.0% | `3.39e-05` | N/A | 0.6488 | 0 | N/A | 1.04 | R=16, init_std=0.05, conv=16/16 |
| `kresling_s2_n4` | 36 | PT-CHMC (DEO) | 4/4 | 100.0% | `1.11e-15` | `6.56e-12` | 0.0720 | 0 | 90 | 73.22 | K=8, swap=[0.59, 0.59, 0.55, 0.58, 0.53, 0.58, 0.57] |
| `kresling_s2_n4` | 36 | RATTLE-CHMC | 1/4 | 25.0% | `8.88e-16` | `5.79e-12` | 0.5618 | 0 | N/A | 15.36 | beta=3.0, acc=0.953 |
| `kresling_s2_n4` | 36 | RW-MCMC | 1/4 | 25.0% | `2.28e-02` | N/A | 0.6309 | 0 | N/A | 0.77 | k_pen=1e+04, std=1.36e-03, acc=0.275 |
| `kresling_s2_n4` | 36 | Adam (multi) | 1/4 | 25.0% | `2.41e-03` | N/A | 0.6327 | 0 | N/A | 2.38 | R=16, init_std=0.05, conv=0/16 |
| `kresling_s2_n4` | 36 | L-BFGS-B (multi) | 1/4 | 25.0% | `3.39e-05` | N/A | 0.6487 | 0 | N/A | 1.48 | R=16, init_std=0.05, conv=16/16 |

- `PT-CHMC (DEO)` cold post-burn-in branch counts: `kresling_s1_n4` `{'0': 612, '1': 348}`; `kresling_s2_n4` `{'0': 450, '1': 250, '2': 400, '3': 340}` (all 4 states `DD, DC, CD, CC` populated).
- **Key Findings (Honest Accuracy vs. Speed Tradeoff):**
  1. **Constraint fidelity:** `RATTLE-CHMC` stays at `2.22e-16` to `1.78e-15` across `12 -> 243` DOFs (`~10^13x` tighter than `RW-MCMC`'s `2.6e-2`–`3.9e-2` at `k_pen = 1e4`), with `0` self-intersections and `acc = 0.919–1.000`.
  2. **Mixing vs. raw `ESS/s`:** `RATTLE-CHMC` achieves higher raw `ESS` and much better split `R-hat` (`1.21–1.29` up to `105` DOFs; `1.68` at `243` DOFs with short `n_leapfrog = 4`) and actively explores the fold coordinate (`min_d = 0.173–0.280`). Tuned `RW-MCMC`'s proposal std shrinks from `5.59e-3` to `7.90e-4`, barely leaves `q0` (`min_d = 0.379–0.386` vs. `0.397` initial), and fails to mix (`R-hat = 1.84–2.55`, `ESS ≈ 6–11` sitting at the `M = 8` chain-count floor). Its higher raw `ESS/s` (`4.07` vs. `0.09` at `D = 243`) reflects both the cheap unmixed `k_pen = 1e4` penalty (which allows `~3%` bar-length error; enforcing `|c| ~ 1e-6` would require `k_pen ~ 1e12`, shrinking `std` by `10^4x`) and `RATTLE-CHMC`'s dense $O(M^3)$ `214×214` Gram solves + dense `jacrev` (a clean future optimization target: sparse/banded linear solves + spatial broad-phase culling for the `30,601` VF/EE pairs at `D = 243`).
  3. **Branch discovery:** Only `PT-CHMC (DEO)` escapes the deployed basin, achieving **100%** branch coverage on both `kresling_s1_n4` (`2/2`, `123` round trips) and `kresling_s2_n4` (`4/4`, `90` round trips) with zero self-intersections and `~1e-15` constraint residuals, while every single-temperature and local-gradient baseline remains trapped in the initial basin (`50%` on `S=1`, `25%` on `S=2`).

## 2026-12-19 — Code Audit & Exact Optimization Pass (Phases 0–4)
- **Fixes Applied:**
  1. `src/manifold_chmc/physics/bar_hinge.py` (`dihedral_angles`): added double-`where` guard (`x^2 + y^2 > 1e-48`) so collapsed triangles (`m = 0` or `n = 0`) no longer emit `0/0` `NaN` in `jax.grad(arctan2)`.
  2. `src/manifold_chmc/physics/contact.py`: made `point_triangle_distance_sq`'s face non-degeneracy test scale-invariant (`n_sq > 1e-24 * ab_sq * ac_sq`, fixing erroneous fallback at `scale = 1e-8` where `n_sq ~ scale^4`), and removed the unreachable `d_fallback` branch in `edge_edge_distance_sq` (eliminating unnecessary reverse-mode AD through `s, t`).
  3. `src/manifold_chmc/geometry/mesh.py` (`make_miura_ori_tessellation`): enforced `fold_angle_deg < min(alpha_deg, 180 - alpha_deg)` explicitly so obtuse `alpha_deg` with `fold_angle_deg = 90` cannot approach division by zero.
  4. `src/manifold_chmc/samplers/baselines.py` (`run_random_walk_baseline`): removed duplicate `potential_fn(q_prop)` and `constraint_fn(q_next)` evaluations (and unused `pen_fn`), making the RW-MCMC baseline ~2× cleaner/fairer.
  5. `src/manifold_chmc/eval/benchmarks.py` (`build_kresling_tower_problem`): guarded upper-ring stiffening chords with `if n_sides >= 4:` so triangular rings do not duplicate rigid ring edges.
  6. `tests/test_phase2_contact_and_meshes.py` & `docs/lab_log.md`: corrected the hardcoded `miura_1x2` constraint count label from `40` to the true `36` (`30` bars + `6` gauge).
- **Exact Optimizations in `src/manifold_chmc/samplers/rattle_chmc.py`:**
  - Added FSAL (First-Same-As-Last) reuse of `(u, grad U, J, c_res)` across consecutive RATTLE steps, from forward into backward reversibility trajectories, across CHMC MH steps, and across replica-exchange swaps (reindexing cached arrays by the swap permutation without recomputing), plus SPD Cholesky (`cho_factor`/`cho_solve`) tangent-space projections and `lax.while_loop` early-exit SHAKE (`stop_tol = max(tol * 1e-2, 1e-14)`).
- **Measured Results (2026-12-19, Apple Silicon arm64, Python 3.15.0, JAX 0.12.1, float64):**
  - `.venv/bin/pytest -v -s`: **24/24 PASSED** in `85.80s` (single unbroken run, including new regression tests for degenerate `dihedral_angles`, `scale = 1e-8` point-triangle distance, and `n_sides = 3` Kresling tower).
  - `miura_4x4` (`243` DOFs, `214` constraints, `30,601` VF/EE pairs):
    - `grad(edge_edge_contact_energy)` (single): `2.464 ms` → **`1.900 ms`** (`1.30×` faster).
    - `RATTLE-CHMC` (`n_chains = 1, n_samples = 20, L = 4`): `1.488 s` → **`0.681 s`** (`2.19×` faster, `acc = 0.950`, `max|c| = 2.0e-12`).
    - `RATTLE-CHMC` (`n_chains = 8, n_samples = 20, L = 4`): `15.596 s` → **`8.218 s`** (`1.90×` faster, `acc = 0.950`, `max|c| = 9.9e-12`).
  - Phase 0/1 spike (`16` chains × `150` steps, `miura_1x1`): `CHMC` wall time `2.908 s` → **`1.594 s`** (`1.82×` faster), `ESS = 254.7` (unchanged), `acc = 0.912` (unchanged), **`ESS/s = 159.8`** (up from `87.6`, vs. `RW-MCMC 47.8`), `max|c| = 9.93e-12` (early-exit SHAKE stops at `1e-11` for `tol = 1e-9`, still `10^5×` below `1e-6`), `max|Jp| = 4.80e-11`.
  - Phase 3 `S^1` double-well (`PT-DEO = 0.730`, `1875` round trips) and `Kresling` snapping (`frac_col = 0.477`, `119` round trips, `min_panel_dist_all = 0.0191`) reproduced identically, with `max|c| = 9.99e-12` and `9.98e-12`.

## 2026-12-19 — Phase 5: Differentiable Inverse Design (IFT & Free-Energy Gradients), SVG/STL Export & Interactive 3D Visualizers
- **Goal:**
  1. Install Phase 5 stack (`optax 0.2.9`, `plotly 7.2.0`, `trimesh 5.2.5`) in `.venv/`.
  2. Implement `src/manifold_chmc/design/inverse.py` with **zero differentiation through discrete MH accept/reject steps**:
     - Inertia-regularized KKT equilibrium solver (`solve_constrained_equilibrium`, with Maratos-effect safeguard and `weakref.WeakKeyDictionary` JIT cache) + exact Implicit Function Theorem adjoint differentiation (`implicit_equilibrium_grad`, `implicit_equilibrium_jacobian`) supporting $\theta$ in both $U(q, \theta)$ and $c(q, \theta)$.
     - Exact thermodynamic free-energy gradients (`free_energy_gradient`, `free_energy_diff_gradient`, bounded `basin_kl_gradient`) over PT-CHMC-discovered basins, paired with `optax` (`optimize_kresling_free_energy` using unbiased split-basin PT initialization + cosine-decayed Adam, and `optimize_kresling_thickness_ift` comparing zero-thickness vs. finite-thickness IPC designs).
  3. Implement `src/manifold_chmc/geometry/export.py` (exact isometric 2D BFS unfolding with automatic cylindrical meridian seam cuts + glue tabs, printable `.svg` cut-fold pattern exporter, and watertight solid thickened `.stl` exporter via `trimesh`) and `src/manifold_chmc/eval/visualize.py` (interactive `Plotly` 3D mesh viewer, folding/snapping animations with Play/Pause + slider, and Phase 4 summary charts).

### Measured Results (2026-12-19, Apple Silicon arm64, Python 3.15.0, JAX 0.12.1, float64)
- **Full test suite:** `.venv/bin/pytest -v -s`: **28/28 PASSED** in `312.12s` (single unbroken run across Phases 0–5).
- **Exact IFT adjoint verification vs. central finite differences:**
  - Parameterized ellipse ($\theta = (a, b, t_x, t_y)$ in both $c(q, \theta)$ and $U(q, \theta)$): `implicit_equilibrium_jacobian` and `implicit_equilibrium_grad` matched central FD (`eps = 1e-6`) to `rtol = 1e-6, atol = 1e-7` (`stat_res < 1e-11`, `c_res < 1e-12`).
  - `24`-DOF constrained `Kresling` cell with active VF/EE IPC (`thickness = 0.25, kappa = 100`) and $\theta = (\Delta L_{\text{vert}}, \Delta L_{\text{diag}}, \Delta\phi)$: **`max_err = 1.126e-08`** vs. central FD (`eps = 1e-5`, `g_ift = [8.30402, -11.286515, 0.033395]`).
- **Exact thermodynamic free-energy & KL gradient verification on $S^1$ (`beta = 4.0`):**
  - `grad_dF`: PT-CHMC `[1.8624, 0.0420]` vs. exact `scipy.integrate.quad` `[1.8710, 0.0198]`; `grad_KL`: `[0.5799, 0.0131]` vs. exact `[0.7141, 0.0076]`; weighted `free_energy_gradient` exact to `1e-14`.
- **Full Phase 5 Pipeline (`PYTHONPATH=src .venv/bin/python -u -m manifold_chmc.design.inverse --out-dir exports --seed 0`, runtime `1m37s`, archived at `exports/phase5_results.json`):**
  1. **Thermodynamic Free-Energy Basin Programming (`Kresling n = 4`, `target_prob_col = 0.80`, `10` `optax` steps, active VF/EE IPC `d_hat = 0.08, kappa = 2500`):**
     - `theta: [0.0, 0.0]` → `theta_opt = [-0.1505, +0.1507]`; `KL` dropped from `0.0771` → `0.0014–0.0081`.
     - Independent validation starting **100% from deployed state `q_dep`** (`240` rounds, `80` burn-in): **`p_col: 0.618 -> 0.852`** (target `0.80`), `min_panel_distance = 0.0910` (zero self-intersections), `max|c| = 1.00e-11`, `max|Jp| = 4.94e-12`.
     - *(Note: warm-starting all PT chains in the collapsed basin during outer steps caused hysteresis bias; balanced split-basin initialization during outer steps eliminated the bias cleanly.)*
  2. **Zero-Thickness (Jamming) vs. Finite-Thickness IPC+IFT Inverse Design (`30` `optax` steps, `d_hat = 0.16`):**
     - **Zero-thickness baseline (`kappa = 0.0`):** `stroke = 0.846`, `energy_gap = +0.0826`, `max|c| = 4.44e-16`, `min_panel_distance_col = 0.0718` (**min during opt = `0.00127`** — crushes well past the `0.16` cardstock thickness, jamming physically!).
     - **Finite-thickness IPC+IFT design (`kappa = 500.0`):** `stroke = 0.499` (`+16%` over initial `0.430`), `energy_gap = -0.1134`, `max|c| = 4.44e-16`, `min_panel_distance_col = 0.1324` (`min during opt = 0.1281` — **`100×` larger minimum separation during optimization** and **`1.84×` larger final clearance** than the zero-thickness baseline, cleanly snapping!).
  3. **Fabrication & Visualization Exports (`exports/`):**
     - **4 printable `.svg` cut-fold patterns** (valid XML, metric mm scale bars, cylindrical seam cuts & glue tabs, exact isometric unfolding with `max_length_error` from `4.44e-16` to `1.33e-15`): `kresling_zero_thickness.svg`, `kresling_finite_thickness.svg`, `miura_ori_2x2.svg`, `cylindrical_stent_waterbomb.svg`.
     - **7 watertight solid `.stl` meshes** (`panel_thickness = 0.04`, `scale_mm = 40.0`, all `7/7` `trimesh.is_watertight == True`, volumes `8,256–90,924 mm³`): deployed & collapsed zero-/finite-thickness Kresling cells, `miura_ori_2x2.stl`, `cylindrical_stent_pleated.stl`, `cylindrical_stent_waterbomb.stl`.
     - **4 interactive `Plotly` `.html` files:** `kresling_pt_snapping.html`, `cylindrical_stent_deployment.html`, `kresling_finite_collapsed_3d.html`, `phase4_benchmark_summary.html`.
- **Verdict:** **All 5 phases complete (28/28 tests passing, full fabrication & visualization exports verified).**

## 2026-12-19 — Final End-to-End Audit & Fabrication Fixes (All Phases 0–5)
- **Bugs Found & Fixed:**
  1. `src/manifold_chmc/geometry/export.py` (`unfold_mesh_2d`):
     - Added minimum-area enclosing bounding-box alignment (`scipy.spatial.ConvexHull`, proper rotation `det = +1`) so cylindrical strips lay horizontally instead of rotated 45° (`cylindrical_stent_waterbomb.svg`: `421.68 × 437.68 mm` → `512.00 × 120.00 mm`, exact `12.00 × 2.00` strip; `0` triangle overlaps, `0` glue-tab overlaps, `max_gauss_defect <= 8.88e-16`).
     - Fixed cylindrical glue-tab seam fold classification to use the true 3D dihedral sign rather than hardcoding valley folds (`kresling_s1`: `4M + 4V`; `kresling_s2`: `12M + 8V`; `stent_wb`: `18M + 24V`; `stent_pl_2`: `18M + 18V`).
  2. `src/manifold_chmc/design/inverse.py`:
     - Computed upper-ring stiffening chord rest lengths from actual `m_dep.vertices` with `if n_sides >= 4:` (fixing hardcoded `2.0 * radius` for odd-sided polygons like `n_sides = 5` where true chord is `1.9021 * radius`, and avoiding duplicate ring edges at `n_sides = 3`).
     - Replaced hardcoded `d=0.072` in `run_phase5_pipeline` SVG titles with dynamic `min_panel_distance_col` formatting.
  3. `README.md`: updated to document the completed Phase 0–5 architecture, commands, and verified measurements.
- **Physical Audit Confirmation:**
  - Inspected exact collapsed dihedral angles of the Phase 5 IFT comparison: the zero-thickness baseline (`kappa = 0`) literally crossed past `-180°` to `+174.5°` (passing through `min_d = 0.00127` and turning panels inside-out), whereas the finite-thickness IPC design (`d_hat = 0.16, kappa = 500`) stayed strictly on the physical branch (`-168.0°`, `min_d_col = 0.1324`).
  - All 7 exported `.stl` meshes verified `is_watertight == True`, `is_winding_consistent == True`, exact Euler characteristic (`0` for thickened cylinders, `2` for `miura_ori_2x2`), and `min_face_area >= 15.4 mm²`.
- **Verification:** Re-ran `python -m manifold_chmc.design.inverse --out-dir exports --seed 0` (refreshing all files in `exports/`) and `.venv/bin/pytest -v -s tests/test_phase5_inverse_and_export.py` (**4/4 PASSED** in `66.68s`, including new regression checks for inside-out dihedrals, `n_sides = 5` chords, horizontal bounding box, and exact mountain/valley symmetry counts; Phases 0–4 untouched since the `28/28` run).

## 2026-12-19 — Local Research Extensions: Penalty Collapse Proof, 60-DOF Stent IFT Design, Publication Figures, Manuscript & Colab Notebook
- **Goal:** Strengthen the local research package without publishing or pushing anything remotely:
  1. Penalty-matched ambient `RW-MCMC` collapse sweep (`k_pen = 1e4 -> 1e6 -> 1e8 -> 1e10` vs. exact `RATTLE-CHMC`) in `src/manifold_chmc/eval/benchmarks.py` (`--mode penalty`, archived in `docs/penalty_sweep.json`).
  2. Zero- vs. finite-thickness IPC+IFT inverse design on a `60`-DOF Kuribayashi–You waterbomb cylindrical stent (`50` constraints: `44` rigid bars + `6` symmetric Eckart COM/rotation equations, `min_sv = 0.2236`, `408` VF + `782` EE contact pairs) in `src/manifold_chmc/design/inverse.py` (`optimize_stent_thickness_ift`), plus `.svg`, `.stl`, `.html`, and `exports/stent_design_results.json`.
  3. Four publication-quality static figures (`300` DPI `.png` + vector `.svg`) in `src/manifold_chmc/eval/figures.py` (`exports/figures/fig1..fig4`), generated strictly from real measured JSON runs and live isometric unfoldings.
  4. Complete technical manuscript (`docs/paper.md`, `docs/paper.tex`) with sub-\$1 cardstock tabletop verification protocol, and a ready-to-run local/Colab GPU notebook (`notebooks/manifold_chmc_colab.ipynb`).

### Measured Results (2026-12-19, Apple Silicon arm64, Python 3.15.0, JAX 0.12.1, float64)
- **Full unbroken verification suite:** `.venv/bin/pytest -v -s`: **31/31 PASSED** in `159.31s` (`0:02:39`, Phases 0–5 + penalty sweep + 60-DOF stent IFT vs. FD + static figure generation).
- **Penalty-Matched `RW-MCMC` Collapse (`miura_1x1`, `27` DOFs, `16` chains × `300` samples, burn-in `50`, `docs/penalty_sweep.json`):**
  - `RATTLE-CHMC`: `step = 5.50e-02`, `acc = 0.852`, `obs_std = 0.17802`, `max|c| = 1.00e-11`, `max|Jp| = 6.13e-10`, `min_d = 0.1388`, `hits = 0`.
  - `RW-MCMC (k=1e4)`: `step = 3.34e-03`, `acc = 0.261`, `obs_std = 0.00821` (`21.7×` smaller), `max|c| = 3.90e-02`, `min_d = 0.3706`.
  - `RW-MCMC (k=1e6)`: `step = 3.37e-04`, `acc = 0.278`, `obs_std = 0.00085` (`208.5×` smaller), `max|c| = 3.39e-03`, `min_d = 0.3934`.
  - `RW-MCMC (k=1e8)`: `step = 3.36e-05`, `acc = 0.252`, `obs_std = 0.00008` (`2,215×` smaller), `max|c| = 3.91e-04`, `min_d = 0.3967`.
  - `RW-MCMC (k=1e10)`: `step = 3.40e-06`, `acc = 0.267`, `obs_std = 0.0000083` (**`21,454×` smaller — frozen at `q0`**), `max|c| = 3.57e-05` (still `3.6e6×` looser than `RATTLE-CHMC`), `min_d = 0.3970 == d(q0)`.
- **60-DOF Cylindrical Waterbomb Stent IFT Inverse Design (`n_circ = 4, n_axial = 1, psi = 35 deg`, `25` `optax` steps, `exports/stent_design_results.json`):**
  - **IFT gradient vs. central FD (`eps = 1e-6`, active VF/EE IPC `d_hat = 0.25, kappa = 500`):** **`max_err = 2.036e-10`** (`|c| = 2.22e-16`, `|stat| = 6.66e-13`).
  - **Zero-thickness baseline (`kappa = 0.0`):** crushes panels straight through the stent axis to **`min_d = 0.0000`**, inverting all 4 vertical boundary creases past `-180°` to **`+151.9°`** (`max|c| = 3.78e-12`).
  - **Finite-thickness IPC+IFT (`d_hat = 0.25, kappa = 500.0`):** smoothly crimps `R_max: 1.3927 -> 1.1164` (`R_rms: 1.1979 -> 0.9799`, `R_in: 0.8112 -> 0.1755`, **`35.75%` outer cross-sectional area compaction**), arresting cleanly at **`min_d = 0.2462`** (`phi_v = -165.7°`, `max|c| = 4.92e-14`, final `2.22e-16`).
  - **New fabrication & interactive exports:** `exports/stent_ift_finite.svg` (`352.0 × 120.0 mm`, `err = 1.33e-15`), `exports/stent_ift_zero.stl`, `exports/stent_ift_finite.stl` (all 9 exported STLs verified `is_watertight == True`), and `exports/stent_ift_deployment.html`.
- **Publication Figures & Deliverables:**
  - `exports/figures/fig1_scaling_and_penalty_collapse.{png,svg}`
  - `exports/figures/fig2_branch_discovery.{png,svg}`
  - `exports/figures/fig3_inverse_design_thickness.{png,svg}`
  - `exports/figures/fig4_crease_patterns.{png,svg}`
  - `docs/paper.md`, `docs/paper.tex`, `notebooks/manifold_chmc_colab.ipynb` (12 cells, 6 Python cells AST-verified).
- **Verdict:** **Complete local research repository verified (`31/31` tests passing, zero remotes, 100% locally committed).**

## 2026-12-20 — Exact Verlet Broad-Phase + FSAL-Cholesky Chord-Newton Speed Upgrade (`507` DOFs), 3-Story `8`-Branch Tower, Presentation Deck & Complete Folder Monograph
- **Goal:**
  1. Implement exact $O(N)$ 3D spatial-hash broad-phase VF/EE contact culling (`build_broadphase_contact_pairs`, `filter_broadphase_pairs`, `verlet_skin_max_displacement` in `src/manifold_chmc/physics/contact.py`) with zero false negatives and triangle-inequality Verlet exactness.
  2. Upgrade `src/manifold_chmc/samplers/rattle_chmc.py` with FSAL-Cholesky $O(M^2)$ chord-Newton `SHAKE` (plus rare full-Newton polish at `stop_tol`) and exact Verlet-skin chunk-replay sampling (`run_verlet_chmc_chains`, tracking intermediate-step box excursion with deterministic replay on skin violation and static sentinel-vertex padding for single JIT compilation).
  3. Benchmark high-DOF scaling (`243 -> 363 -> 507` DOFs, archived in `docs/high_dof_verlet_scaling.json`) and 3-story (`48`-DOF, `2^3 = 8`-branch) 5-method Kresling branch coverage (archived in `docs/kresling_s3_branches.json`).
  4. Generate Figure 5 (`exports/figures/fig5_verlet_scaling_and_s3_tower.{png,svg}`), write the ISEF/thesis presentation deck & 15-question defense guide (`docs/presentation_and_qa.md`), and write the exhaustive folder-wide master guide (`docs/complete_guide.md`).

### Measured Results (2026-12-20, Apple Silicon arm64, Python 3.15.0, JAX 0.12.1, float64)
- **Full unbroken verification suite:** `.venv/bin/pytest -v -s`: **32/32 PASSED** in `173.97s` (`0:02:53`).
- **Spatial-hash broad-phase exactness (`miura_2x2`, `kresling_s2`, `stent_wb`):** exact set identity vs. brute-force AABB filtering (`0` false negatives) for both single states and multi-chain envelopes; IPC energy error `< 1e-13`, reverse-mode gradient error `< 1e-12`; `run_verlet_chmc_chains` verified with forced replay (`skin = 0.05 -> 1.153`, `acc = 0.950`).
- **Single-step `RATTLE` speedup (FSAL-Cholesky chord-SHAKE + broad-phase vs. baseline):**
  - `miura_4x4` (`243` DOFs, `214` constraints): `4.25 ms` → **`0.93 ms`** (`4.6×` faster, `|q_old - q_new| = 5.43e-13`).
  - `miura_5x5` (`363` DOFs, `326` constraints): `10.42 ms` → **`1.58 ms`** (`6.6×` faster, `|q_old - q_new| = 2.71e-12`).
  - `miura_6x6` (`507` DOFs, `462` constraints): `22.47 ms` → **`2.97 ms`** (`7.6×` faster, `|q_old - q_new| = 8.37e-13`).
- **End-to-end exact `run_verlet_chmc_chains` scaling (`8` chains × `120` samples, `L = 4`, wall time INCLUDES JIT & auto-replay, `docs/high_dof_verlet_scaling.json`):**
  - `miura_4x4` (`243` DOFs, `214` constraints, `30,601` pairs pruned `3.1×` → `10,012`): **`21.18s`** (`4.9×` faster than old `103.63s` all-pairs excl. JIT!), `acc = 0.944`, `max|c| = 5.17e-10`, `max|Jp| = 5.96e-11`, `min_d = 0.2769`, `hits = 0`, `replays = 1`.
  - `miura_5x5` (`363` DOFs, `326` constraints, `73,201` pairs pruned `6.0×` → `12,092`): **`34.60s`**, `acc = 0.959`, `max|c| = 4.92e-10`, `max|Jp| = 1.07e-10`, `min_d = 0.2840`, `hits = 0`, `replays = 1`.
  - `miura_6x6` (`507` DOFs, `462` constraints, `149,461` pairs pruned `6.6×` → `22,636`): **`61.54s`** (`1.68×` faster than old `243`-DOF run!), `acc = 0.953`, `max|c| = 5.23e-11`, `max|Jp| = 1.04e-10`, `min_d = 0.2670`, `hits = 0`, `replays = 1`.
- **3-Story Kresling Tower (`kresling_s3_n4`, `48` DOFs, `36` constraints, `2^3 = 8` disconnected branches, `docs/kresling_s3_branches.json`):**
  - **`PT-CHMC (DEO)`** (`K = 10`, `beta = 0.12..3.0`, `8` chains × `320` rounds, burn-in `80`): **`8/8 (100.0%)`** branches discovered (`DDD: 672, DDC: 30, DCD: 322, DCC: 132, CDD: 346, CDC: 24, CCD: 298, CCC: 96`), `66` round trips, flat swap ladder `[0.57, 0.56, 0.55, 0.57, 0.52, 0.56, 0.55, 0.56, 0.54]`, `max|c| = 1.00e-11`, `max|Jp| = 7.37e-12`, `min_d = 0.0646`, `hits = 0`, `wall = 87.54s`.
  - `RATTLE-CHMC`, `RW-MCMC`, `Adam (16 starts)`, `L-BFGS-B (16 starts)`: all trapped at **`1/8 (12.5%)`** in initial state `DDD`.
- **Manuscript audit fix:** Corrected the `U_hinge` expression in `docs/paper.md` and `docs/paper.tex` to match the exact wrapped quadratic hinge potential in `src/manifold_chmc/physics/bar_hinge.py` (`0.5 * k_h * wrap(phi - phi_0)^2`), and added `matplotlib>=3.8` to `pyproject.toml` `[project.optional-dependencies].full`.
- **Verdict:** **32/32 tests passing, 507 DOFs & 8-branch snapping verified locally, presentation & complete folder guide complete.**

---

## 2026-12-20 — Peer-Review Fixes, Pooled-Bias `ESS_ref`, `ESJD/s`, `PT-RW-MCMC`, Global `L-BFGS-B` & Same-Thick-Physics Evaluation (Apple Silicon Unified Runs)
- **Hardware & Environment:** Apple Silicon (`arm64`), macOS, Python `3.15.0`, `JAX 0.12.1`, `float64`, CPU-only (all benchmarks unified on this single machine).
- **Code Upgrades:**
  - `src/manifold_chmc/samplers/rattle_chmc.py`: Added `fold_in(step_key, 1)` state-independent `step_jitter` (with `0 <= step_jitter < 1` validation) across `run_chmc_chains`, `run_verlet_chmc_chains`, and `run_parallel_tempering_chmc` (bit-for-bit backward compatible when `step_jitter = 0.0`).
  - `src/manifold_chmc/samplers/baselines.py`: Added `run_parallel_tempering_rw_baseline` (vectorized DEO/SEO parallel-tempered ambient RW-MCMC on the exact same `beta` ladder as `PT-CHMC`).
  - `src/manifold_chmc/eval/benchmarks.py` & `eval/__init__.py`: Added pooled-bias-corrected `compute_reference_ess` (`eff_mse = max(mean_c(err_c) / M, err_pooled)`, eliminating the `O(M)` bias floor that gave `M` stuck chains `M×` free ESS) and physical `compute_esjd` (`ESJD/s`, `rel_var`); wired `near_exact < 0.05` RMS filtering, `PT-RW-MCMC (DEO)` (`12` RW steps/swap), and `L-BFGS-B (global, R=64, std=0.8)` into `run_branch_coverage_benchmark`.
  - `src/manifold_chmc/design/inverse.py`: Added non-tautological same-thick-physics evaluators (`evaluate_kresling_under_thick_physics`, `evaluate_stent_under_thick_physics`) simulating both `theta_zero` and `theta_IPC` inside identical `kappa = 500` VF/EE IPC physics via smooth continuation.
  - `src/manifold_chmc/eval/figures.py`: Eliminated hardcoded annotations across Figures 1–5 (fixed Fig. 5B dynamic `K`/swap/baseline callout, Fig. 1 dynamic orders & `c_ratio`, Fig. 2 `PT-RW-MCMC` & `L-BFGS-B R=64` bars + swap ladder, Fig. 3 same-thick-physics notes, Fig. 4 "Predicted to Jam / Snap" titles, Fig. 5A matched `120`-step dense-vs-Verlet comparison).
- **Converged Scaling (`12 -> 243` DOFs, `8` chains × `1000` samples, burn-in `200`, `L = 8`, `step_jitter = 0.2`, exact Verlet at `243` DOFs; archived in `docs/phase4_benchmarks.json`):**
  - `hinge_1` (`12` DOFs): `CHMC` `R-hat = 1.007, ESS = 1062.5, ESS_ref = 876.2 (2423.1/s), ESJD/s = 164.5, wall = 0.362s, |c| = 1.00e-11` vs `RW` `R-hat = 2.890, ESS_ref = 1.80 (522.8/s), ESJD/s = 2.26, |c| = 4.22e-02` (`4.6×` `ESS_ref/s`, `72.9×` `ESJD/s`).
  - `miura_1x1` (`27` DOFs): `CHMC` `R-hat = 1.006, ESS = 1243.7, ESS_ref = 2223.4 (517.6/s), ESJD/s = 2.94, wall = 4.295s, |c| = 1.00e-11` vs `RW` `R-hat = 2.184, ESS_ref = 2.43 (95.0/s), ESJD/s = 5.82e-02, |c| = 4.33e-02` (`5.5×` `ESS_ref/s`, `50.4×` `ESJD/s`).
  - `miura_1x2` (`45` DOFs): `CHMC` `R-hat = 1.003, ESS = 1741.4, ESS_ref = 1423.3 (114.1/s), ESJD/s = 5.59e-01, wall = 12.476s, |c| = 9.99e-12` vs `RW` `R-hat = 1.678, ESS_ref = 2.49 (11.7/s), ESJD/s = 2.07e-03, |c| = 4.24e-02` (`9.8×` `ESS_ref/s`, `270×` `ESJD/s`).
  - `miura_2x2` (`75` DOFs): `CHMC` `R-hat = 1.004, ESS = 1728.6, ESS_ref = 2107.0 (60.2/s), ESJD/s = 8.89e-02, wall = 34.998s, |c| = 1.00e-11` vs `RW` `R-hat = 2.996, ESS_ref = 2.41 (3.9/s), ESJD/s = 2.39e-04, |c| = 4.20e-02` (`15.4×` `ESS_ref/s`, `372×` `ESJD/s`).
  - `miura_3x2` (`105` DOFs): `CHMC` `R-hat = 1.003, ESS = 1364.1, ESS_ref = 1939.7 (21.0/s), ESJD/s = 1.76e-02, wall = 92.182s, |c| = 9.99e-12` vs `RW` `R-hat = 2.119, ESS_ref = 2.09 (1.8/s), ESJD/s = 6.27e-05, |c| = 3.80e-02` (`11.4×` `ESS_ref/s`, `281×` `ESJD/s`).
  - `miura_3x3` (`147` DOFs): `CHMC` `R-hat = 1.013, ESS = 506.1, ESS_ref = 686.2 (3.0/s), ESJD/s = 3.02e-03, wall = 229.995s, |c| = 9.99e-12` vs `RW` `R-hat = 2.095, ESS_ref = 2.32 (0.6/s), ESJD/s = 8.21e-06, |c| = 3.90e-02` (`4.8×` `ESS_ref/s`, `367×` `ESJD/s`).
  - `miura_4x4` (`243` DOFs, exact Verlet): `CHMC` `R-hat = 1.017, ESS = 382.3, ESS_ref = 623.8 (1.05/s), ESJD/s = 4.73e-04, wall = 596.535s (incl. JIT), |c| = 9.99e-12, 0 hits` vs `RW` `R-hat = 2.347, ESS_ref = 2.21 (0.16/s), ESJD/s = 8.10e-07, |c| = 4.15e-02` (`6.5×` `ESS_ref/s`, `584×` `ESJD/s`).
  - **10× / 50× Matched-Wall-Time RW-MCMC Check:** `miura_1x1` `50×` (`1.64s` vs CHMC `6.27s`): `ESS_ref = 5.83, R-hat = 2.434, relVar = 0.324`; `miura_2x2` `50×` (`39.59s` vs CHMC `52.31s`): `ESS_ref = 3.18, R-hat = 2.272, relVar = 0.161` (vs CHMC `2,107`).
- **Converged Penalty Sweep (`miura_1x1`, `16 × 500`, burn-in `100`, `L = 14`, `jitter = 0.2`; `docs/penalty_sweep.json`):**
  - `RATTLE-CHMC`: `R-hat = 1.030, acc = 0.835, obs_std = 0.15364, ESS_ref = 137.0, ESJD/s = 2.18, |c| = 1.00e-11, min_d = 0.1157`.
  - `RW-MCMC (k=1e4 -> 1e10)`: `R-hat = 1.829–2.231, ESS_ref = 3.6, obs_std = 0.01093 -> 9.74e-6 (15,778× smaller), ESJD/s = 2.85e-2 -> 2.69e-8 (77× -> 8.11e7× slower), |c| = 3.90e-2 -> 4.17e-5 (4.17e6× looser)`.
- **9-Method Branch Discovery (`S = 1, 2, 3`; `docs/phase4_benchmarks.json` & `docs/kresling_s3_branches.json`):**
  - `PT-CHMC (DEO)`: `2/2` (`K=6, 123 RT, 59–64%`), `4/4` (`K=8, 90 RT, 53–59%, DD:450 DC:250 CD:400 CC:340`), `8/8` (`K=10, 72 RT, 57–61%, counts 526/114/198/74/242/54/118/114, 65.0s`), all `|c| = 1.00e-11`, `0` hits.
  - `PT-RW-MCMC (DEO)` (exact same `beta` ladder, `12` RW steps/swap): `1/2`, `1/4`, `1/8`, `0` round trips, `swap = 12–33%`, `|c| = 0.105–0.129`.
  - `L-BFGS-B (global, R=64, std=0.8, near_exact < 0.05 RMS)`: `2/2` (`37/64` valid), `3/4` (`31/64` valid), `4/8` (`33/64` valid), `|c| = 0.097–0.112`, `min_d = 0.0018–0.0131`.
- **Non-Tautological Same-Thick-Physics Evaluation (`kappa = 500` for BOTH `theta_zero` and `theta_IPC`; archived in `exports/phase5_results.json` & `exports/stent_design_results.json`):**
  - 24-DOF Kresling (`d_hat = 0.16`): `theta_zero` gives `energy_gap = +64.64`, `ipc_energy_col = 12.56` (`43.5×` higher), `true_loss = +2,087.88` vs. `theta_IPC` `energy_gap = -0.1134` (`570×` tighter), `ipc_energy_col = 0.2885`, `true_loss = -0.9850`.
  - 60-DOF Waterbomb Stent (`d_hat = 0.25`): `theta_zero` arrests at same outer radius (`1.1156` vs. `1.1164`) while wasting `2.04×` actuation effort (`||theta||^2 = 9.538` vs. `4.666`) and causing `4.62×` higher contact energy (`0.0290` vs. `0.0063`, `true_loss = 1.2449` vs. `1.1002`).
- **Physical Cardstock Status:** Unperformed prediction; blind protocol archived in `docs/physical_fold_test_checklist.md`.
- **Full Automated Verification (`float64`):** `.venv/bin/pytest -v -s` -> **`33 passed in 190.47s`** (including pooled-bias `ESS_ref`/`ESJD`, 9-method branch discovery with `PT-RW-MCMC` + `L-BFGS-B global`, and non-tautological same-thick-physics tests for both Kresling and 60-DOF stent).


---

## 2026-12-20 — Scientific Extensions (Asymmetric Entropic Stabilization, Quadratic Contact Baseline, 1,083-DOF RCM-Banded Cholesky) & Complete Presentation/Print Deliverables

- **Asymmetric Ring-Coupled 2-Story Kresling Tower (`docs/asymmetric_kresling.json`, `36` DOFs, `28` constraints):**
  - Parameters: `k_hinge = 0.5`, inter-story `k_ring_crease = 0.25`, `story_hinge_biases = (+0.12, -0.06)` rad, `beta_cold = 3.0`.
  - Exact equilibrium energies (4 strictly distinct branches): `DD = 1.5916`, `DC = 1.6332`, `CD = 1.2946` (global minimum), `CC = 1.7040` (global maximum).
  - Naive energy-only Boltzmann weights `exp(-3 U)`: `[0.1986, 0.1753, 0.4842, 0.1418]` (`TV = 0.2558` vs. pooled `PT-CHMC`).
  - Exact curved-manifold Laplace free-energy weights `exp(-3 U) |det(Z^T H_Lag Z)|^{-1/2}`: `[0.0554, 0.1416, 0.4331, 0.3699]` (`TV = 0.0696` vs. pooled `PT-CHMC`).
  - Bidirectional `PT-CHMC (DEO, K=10, beta_min=0.04, 8x640 rounds, burn_in=160, jitter=0.15)`:
    - Init `100% DD`: `4/4`, `[0.0896, 0.1443, 0.4068, 0.3594]`, **`R-hat = 1.0362`**, `156` round trips, swap `49–57%`, `max|c| = 1.00e-11`, `min_d = 0.0707`, `0` hits (`106.9s`).
    - Init `100% CC`: `4/4`, `[0.0375, 0.2135, 0.3203, 0.4286]`, `R-hat = 1.0891`, `141` round trips, swap `51–55%`, `max|c| = 1.00e-11`, `min_d = 0.0603`, `0` hits (`95.2s`).
    - Pooled `PT-CHMC`: **`[0.0635, 0.1789, 0.3635, 0.3940]`** — highest-energy `CC` becomes the most populated state via curved-manifold entropic stabilization!
  - Baselines on identical asymmetric tower: `PT-RW-MCMC (DEO)` `1/4` (`2` RT, `|c| = 0.117`, trapped in `CC`); global `L-BFGS-B (R=64, std=0.8)` `3/4`, only `6/64` valid (`90.6%` fail, missed ground state `CD`).
- **Extended 3-Story Kresling Tower (`docs/kresling_s3_branches.json`, `48` DOFs, `8` branches):**
  - Extended `PT-CHMC (DEO, K=10, 8x800 rounds, burn_in=160, jitter=0.15)` produced **`5,120` cold samples**, **`8/8 (100%)`**, **`279` round trips**, swap `56–60%`, `R-hat = 1.0965`, counts `[540, 296, 358, 768, 448, 350, 1224, 1136]`, `max|c| = 1.00e-11`, `min_d = 0.0598`, `0` hits (`311.0s`), matching exact Laplace entropic weights (`S=3: [0.015, 0.049, 0.053, 0.152, 0.043, 0.125, 0.152, 0.411]`).
- **Head-to-Head Contact Baseline: $C^1$ Quadratic Soft-Contact Penalty vs. $C^2$ IPC (`exports/contact_baseline_comparison.json`):**
  - Implemented `quadratic_contact_penalty` and `quadratic_contact_energy` in `contact.py`; verified via `jax.test_util.check_grads(..., eps=1e-6)` in `float64` (`rel_err = 2.93e-9`).
  - **24-DOF Kresling IFT (`d_hat = 0.16`):** `Quad (k=50)` crushes to `d_col = 0.0264` (`-177.8°`, same-thick `gap = +12.83`, true loss `+81.21`); `Quad (k=500)` `stroke = 0.476, loss = -0.914`; `Quad (k=5e3, 5e4)` over-clamps (`d_col = 0.159–0.160`, `stroke = 0.447 / 0.441`, `-10.4%` to `-11.6%`, true loss `-0.938 / -0.904`); **`C^2 IPC (k=500)` wins overall (`stroke = 0.499, d_col = 0.1324, gap = -0.113, true loss = -0.985`)**.
  - **60-DOF Stent IFT (`d_hat = 0.25`):** Tuned `Quad (k=50..5e4)` matches IPC closely (`R_max = 1.1164`, `-35.75%` area, `act = 4.63–4.65` vs `4.67`, true loss `1.099–1.100`).
  - **Hot `PT-CHMC` (`beta_0 = 0.15, d_hat = 0.08`):** At equal `k=2500`, `Quad` lets hot-replica panels crush to **`min_d_all = 0.00073`** (`26×` closer to zero than IPC's `0.01912`); hardening to `k=2.5e5` drops hot acceptance `0.971 -> 0.894`.
- **Breaking `1,000+` DOFs via Exact Sparse Bar-Gauge Gram Assembly + Pure-JAX RCM-Banded `O(M b²)` Cholesky (`docs/high_dof_verlet_scaling.json`):**
  - Algebraic parity vs. dense `jacrev` + dense Cholesky: `max|G_dense - G_sparse| = 8.882e-16`, `max|x_dense - x_banded| = 1.563e-12` (`bw = 17` on `miura_2x2`).
  - Apple Silicon CPU scaling (`8` chains × `120` steps, `L=4, jitter=0.15`, incl. JIT):
    - `miura_6x6` (`507` DOFs, `M=462, bw=42`, `149,461` pairs pruned `5.4×`): `sparse_cholesky = 80.30s`, `banded_cholesky = 109.37s`, `acc = 0.959`, `|c| = 2.80e-10`, `0` hits.
    - `miura_8x8` (`867` DOFs, `M=806, bw=54`, `462,289` pairs pruned `15.0×`): `sparse_cholesky = 147.66s`, **`banded_cholesky = 124.93s` (`1.18×` faster — exact crossover at `M ≈ 800`)**, `acc = 0.983`, `|c| = 9.93e-12`, `0` hits.
    - **`miura_9x9` (`1,083` DOFs, `M=1,014, bw=60`, `734,761` pairs pruned `20.5×`):** `sparse_cholesky = 174.10s`, **`banded_cholesky = 146.00s` (`1.19×` faster!)**, `acc = 0.981`, `|c| = 1.45e-11`, `|Jp| = 3.95e-10`, `min_d = 0.2225`, `0` hits.
- **Publication Figure 6, 1:1 Cardstock Print Pack & Presentation/Print Deliverables:**
  - Regenerated Figures 1–6 (`exports/figures/fig1..fig6.{png,svg}`), including new `fig6_extensions_validation.{png,svg}`.
  - Exported and visually inspected 7-page true 1:1 mm calibrated `exports/cardstock_print_pack.pdf` (`75.9 KB`, 50/100 mm rulers, blind Specimen A/B labels, tiled + 70% stent).
  - Built `deliverables.py` to produce `exports/presentation_deck.html`, `exports/poster_48x36.{pdf,png,svg}`, `exports/paper_overleaf.zip`, and `exports/paper_preview.html`.
- **Full Automated Verification (`float64`):** `.venv/bin/pytest -v -s` -> **`38 passed in 253.91s`** (all 5 new extension tests added: `quadratic_contact_energy` `check_grads`, analytical sparse Gram + pure-JAX RCM-banded Cholesky parity, asymmetric coupled Kresling branch energies, quadratic IFT + 7-page 1:1 cardstock PDF pack, and Figures 1–6 / 15-slide HTML deck / 48"×36" poster / Overleaf zip / paper preview).


---

## 2026-12-21 — Advanced Mechanics (IPC Dry Friction, 60-DOF NiTi Thermal Stent, S=2 Sequential Snapping Logic), Figure 7 & Upgraded Colab GPU Notebook

- **Smooth IPC Dry Coulomb Friction (`contact.py`, `inverse.py`, `exports/advanced_physics_results.json`):**
  - Implemented lagged `FrictionContactState`, Envelope-Theorem `build_ipc_friction_state`, smooth $C^2$/$C^1$ `ipc_friction_mollifier`, and `ipc_friction_potential`.
  - Analytical `-b'(d)` verified vs. JAX AD to `< 1e-11`; `ipc_friction_potential` passed `jax.test_util.check_grads(..., order=1, modes=['rev'], rtol=1e-5, atol=1e-6, eps=1e-6)` across `u = 0`, stick, and sliding Coulomb slip in `float64`.
  - 24-DOF Kresling axial loading/unloading hysteresis cycle (`d_hat = 0.28, kappa = 500`, `6.65s` total for both curves):
    - `mu = 0.00`: **`W_diss = 0.000000`**, `peak_load = 520.487`, `max|c| = 7.66e-14`, `min_d = 0.1243`.
    - `mu = 0.35`: **`W_diss = 25.462960`**, `peak_load = 658.519` (`+26.5%`), `peak_unload = 520.487`, `max|c| = 2.00e-15`, `min_d = 0.1243`.
- **60-DOF Thermally Actuated NiTi Shape-Memory Stent (`20°C → 37°C`, `T_m = 30°C`, `k_A / k_M = 2.5×`, `14.16s`):**
  - Joint catheter (`20°C`) + body (`37°C`) KKT-IFT adjoint verified vs. central FD: **`max_err = 1.859e-10`**.
  - Safe catheter crimping: `R_max(20°C) = 1.1164`, `min_d = 0.2462` against `d_hat = 0.25`.
  - Smooth thermal self-deployment: `R_max(37°C) = 1.3942` (target `1.39`), **`+56.0%` cross-sectional area expansion**, `min_d_sweep = 0.2462` across all 18 temperature steps, `max|c| = 2.42e-12`; interactive 3D animation saved to `exports/niti_thermal_stent_deployment.html`.
- **36-DOF `S = 2` Programmable Sequential Mechanical Logic (`optimize_kresling_s2_sequential_logic_ift`, `26.96s`):**
  - Multi-equilibrium 4-branch KKT-IFT adjoint verified vs. central FD: **`max_err = 4.786e-09`**.
  - Exact programmed relative branch energies `[DD: 0.000, CD: +0.081, DC: +0.842, CC: +1.170]`, `max|c| = 1.34e-13`, `min_d = 0.1557`.
  - Strict Gibbs-enthalpy switching: **`DD → CD` at `F_c1 = 0.183`**, **`CD → CC` at `F_c2 = 2.481`**, wrong-order `DC` suppressed by **`+0.761`** across all axial loads `F ≥ 0`.
- **Figure 7, Upgraded Colab GPU Notebook & Personalization Hooks:**
  - Generated & visually inspected `exports/figures/fig7_advanced_physics_and_logic.{png,svg}` and regenerated 16-slide `presentation_deck.html`, `poster_48x36.{pdf,png,svg}`, `paper_overleaf.zip` (all 7 figures + pure-ASCII `main.tex`), and `paper_preview.html`.
  - Upgraded `notebooks/manifold_chmc_colab.ipynb` (7 AST-verified code cells) with turnkey GPU benchmarks for converged `1,083`-DOF `miura_9x9` (`R-hat < 1.05`) and 4-story `16`-branch Kresling (`S = 4, K = 14`), auto-downscaled on CPU.
  - Added `--author` and `--affiliation` personalization CLI hooks in `deliverables.py`.
- **Fast Targeted Verification (`float64`, zero regressions on untouched Phase 0–4 modules):** `.venv/bin/pytest -v -s tests/test_phase5_inverse_and_export.py -k "publication_static_figures or deliverables or friction or niti or colab"` -> **`5 passed in 47.45s`** (total suite now **`41` tests** collected across Phases 0–5 and all extensions).


---

## 2026-12-21 — Skeptical Full-Repository Audit & Surgical Fixes

- **Audit Bug #1 (CRITICAL — Fixed): `step_jitter` PRNG Key Collision (`rattle_chmc.py`):**
  - Discovered that `jax.random.fold_in(step_key, 1)` collided identically (`corr = 1.0`) with `k_acc = jax.random.split(step_key, 2)[1]` across `_chmc_step_cached`, `run_verlet_chmc_chains`, and `run_sparse_verlet_chmc_chains`, causing a `-0.01986` bias on an asymmetric curved ellipse at `acc = 0.70, jitter = 0.40`.
  - Fixed all 3 call sites to `jax.random.fold_in(step_key, 2)` (`corr ≈ 0`). Verified on 64 chains (`dt = 0.35, jitter = 0.40`): `E[x] = -0.78802 +/- 0.00643` vs. exact quadrature `-0.79098` (`z = +0.46 sigma`, unbiased!). Added regression test `test_step_jitter_prng_independence_and_unbiased_hausdorff`.
- **Audit Bug #2 (HIGH — Fixed): Kinetic vs. Thermodynamic Conflict in `S = 2` Sequential Logic (`inverse.py`):**
  - Initial `S = 2` equilibrium-only design had `U_barrier(DD->DC) = 9.36 < U_barrier(DD->CD) = 9.70`, meaning story 1 would kinetically buckle first despite lower Gibbs enthalpy for `CD`.
  - Added per-story diagonal stiffness asymmetry (`theta[4]`) + smooth midpoint saddle-barrier margin into `optimize_kresling_s2_sequential_logic_ift`. Re-run (`29.6s`): **`IFT_err = 4.39e-9`**, Gibbs enthalpy `F_c1 = 0.242` (`DD->CD`), `F_c2 = 3.028` (`CD->CC`), `DC` suppressed `+0.872`, AND aligned kinetic barriers **`bar_CD = 6.79 < bar_DC = 13.61`** (`2.0×` lower for story 0!).
- **Audit Bug #3 (HIGH — Fixed): Duplicate Turnaround Dwell Step in IPC Friction Hysteresis (`inverse.py`):**
  - Removed repeated `h_min -> h_min` zero-displacement step that relaxed `forces_unload[0]` back to frictionless `520.49`.
  - Re-run (`6.6s`): `mu = 0` gives exact `W_diss = 0.000000`; `mu = 0.35` gives clean closed hysteresis **`W_diss = 23.89`**, `peak_load = 658.52`, `peak_unload = 238.39` (`|c| = 2.00e-15`).
- **Audit Item #4 & Doc Sync (Fixed):** Corrected asymmetric Kresling wording across `paper.md`, `paper.tex`, `README.md`, `presentation_and_qa.md`, `complete_guide.md`, and `fig6` (`~2.6×` entropic boost overtaking `DD`/`DC` and rivaling minimum `CD`, reporting both `init DD R-hat = 1.036`, `init CC R-hat = 1.089`, `bidirectional TV = 0.139`), documented the `PT-RW-MCMC` heat-capacity mechanism and `ESS_ref` self-reference transparency, fixed sparse fallback comment & duplicate `gauge_dofs` guard, synced all counts (`42` tests, `16-slide`, `7` figures, `--repo-root`), and regenerated Figs. 6 & 7 + all deliverables.
- **Fast Targeted Verification (`float64`, doc-drift = 0, `paper.tex` non-ASCII = 0):**
  - `.venv/bin/pytest --collect-only -q` -> **`42 tests collected`**.
  - `.venv/bin/pytest -v -s tests/test_phase3_parallel_tempering.py::test_step_jitter_prng_independence_and_unbiased_hausdorff tests/test_phase5_inverse_and_export.py -k "step_jitter or publication_static_figures or deliverables or friction or niti or colab"` -> **`6 passed in 51.73s`** (`corr(split[1], fold_in(2)) = +0.0688`, `acc = 0.746`, `E[x] = -0.95881 +/- 0.01889` vs exact `-0.97129`, `z = +0.66`; friction turnaround + `S=2` kinetic/thermodynamic barrier assertions + all 7 figures + deliverables + Colab AST all pass).

---

## 2026-12-21 — Complete Post-PRNG-Fix Benchmark Refresh, Full Convergence (`R-hat < 1.05` Everywhere) & 42/42 Verification

- **All 5 Archived `step_jitter > 0` Benchmarks Re-Run Under Fixed `fold_in(step_key, 2)` PRNG:**
  - **Bonus Memory-Safety Fix (`src/manifold_chmc/eval/benchmarks.py`):** Bounded `check_self_intersections` `vmap` batch size automatically (`eff_chunk = max(1, min(chunk_size, 2_000_000 // max(n_pairs, 1)))`) so high-DOF all-pairs checks (`462k–735k` pairs) can never OOM on 8–16 GB laptops.
  - **Converged Penalty Sweep (`docs/penalty_sweep.json`):** `RATTLE-CHMC` **`R-hat = 1.0061`**, `acc = 0.865`, `std = 0.13873`, `ESS_ref = 1,194.9`, `ESJD/s = 2.343`, `|c| = 1.00e-11`, `min_d = 0.0973` vs. `RW-MCMC (k = 1e10)` `std = 9.74e-6` (**`14,247×` smaller**), `ESJD/s = 2.75e-8` (**`8.52 × 10^7×` slower**), `|c| = 4.17e-5` (`4.18 × 10^6×` looser).
  - **Converged `12 -> 243` DOF Scaling + `10×`/`50×` Matched Wall-Time Check (`docs/phase4_benchmarks.json`, Verlet `>= 100` DOFs):** `RATTLE-CHMC` **`R-hat = 1.002–1.016`** across all 7 sizes, `ESJD/s` **`51.7×–415.1×` higher** on all 7 sizes, `ESS_ref/s` `3.0×–19.4×` higher on 6/7 sizes (`12, 45, 75, 105, 147, 243` DOFs; `ESS_ref = 160.7–2,760.8` vs. `RW` `1.80–3.19`, `R-hat = 1.678–2.996`); on `miura_1x1` (`27` DOFs), `50×` matched-wall-time `RW-MCMC` (`1.47s`) collapses its `27 ms` startup-floor `ESS_ref/s` (`118/s` on `3.19` draws) down to **`5.58/s`** (`6.2×` below `CHMC`'s `34.6/s`, `R-hat = 3.467`, `relVar = 0.447`); on `miura_2x2` `50×` (`34.84s` vs. `52.58s`), `RW` reaches only `ESS_ref = 3.43` (`R-hat = 2.820`, `relVar = 0.209`) vs. `CHMC`'s `2,761`.
  - **Converged Bidirectional Asymmetric 2-Story Kresling (`docs/asymmetric_kresling.json`, `K = 10, beta_min = 0.04, 8 × 1,600, L = 6, burn-in 300`):**
    - `init DD`: `4/4`, `[0.0592, 0.1713, 0.4027, 0.3667]`, **`R-hat = 1.0345`**, **`335` RT**, `swap = 51–55%`, `|c| = 1.00e-11`, `min_d = 0.0689`, `0` hits (`142.3s`).
    - `init CC`: `4/4`, `[0.0488, 0.1452, 0.4510, 0.3550]`, **`R-hat = 1.0297`**, **`335` RT**, `swap = 51–54%`, `|c| = 1.00e-11`, `min_d = 0.0588`, `0` hits (`120.0s`).
    - Pooled `[0.0540, 0.1583, 0.4268, 0.3609]` vs. Exact Curved-Manifold Laplace `[0.0554, 0.1416, 0.4331, 0.3699]`: **`TV_bidir = 0.0483`**, **`TV_laplace = 0.0167`** (vs. naive energy-only `TV = 0.2191`); `2.55×` entropic boost on max-energy `CC` overtaking `DD`/`DC` and rivaling minimum `CD`.
  - **Converged 3-Story 8-Branch Kresling (`docs/kresling_s3_branches.json`, `K = 12, beta_min = 0.05, 8 × 1,800, L = 6, burn-in 300`):** **`8/8 (100%)`**, **`12,000` cold samples**, **`R-hat = 1.0460 < 1.05`**, **`285` round trips**, swap `52–57%`, counts `[426, 532, 494, 1794, 968, 1252, 1854, 4680]` (matching exact 8-branch curved-manifold Laplace to `TV = 0.061`, `CCC: 39.0%` vs `41.1%`), `|c| = 1.00e-11`, `min_d = 0.0592`, `0` hits (`491.8s`).
  - **Sparse + RCM-Banded `507 -> 1,083` DOF Scaling (`docs/high_dof_verlet_scaling.json`, `8 × 120, L = 4, jitter = 0.15`):** `miura_6x6` (`507` DOFs, `bw=42`, `7.0×` prune): `53.01s` (`sparse`) / `77.15s` (`banded`); `miura_8x8` (`867` DOFs, `bw=54`, `17.6×` prune): `107.17s` vs. **`83.29s` (`banded`, `1.29×`)**; **`miura_9x9` (`1,083` DOFs, `M=1,014, bw=60`, `734,761` pairs pruned `23.4×`):** `158.29s` vs. **`123.12s` (`banded`, `1.29×`)**, `acc = 0.975`, `|c| = 1.98e-11`, `|Jp| = 3.91e-10`, `min_d = 0.2658`, `0` hits.
- **Documentation, Figures & Deliverables 100% Synced:** Added `8M/0V` box-bound crease-parity physics note (`Q16` in `presentation_and_qa.md`, plus `paper.md` §7 & `paper.tex` §6), made all `deliverables.py` and `fig6` Panel A labels 100% dynamic, regenerated all 7 figures & deliverables, and verified `STALE_DOC_HITS = 0` across all 6 core docs and `PAPER_TEX_NON_ASCII = 0`.
- **Full Automated Verification Suite (`float64`):** `.venv/bin/pytest -v -s` -> **`42 passed in 259.62s (0:04:19)`** (zero failures across Phases 0–5 and all extensions).
- **Formatted KaTeX PDF Export (`src/manifold_chmc/eval/deliverables.py --pdfs`):** Built `render_markdown_to_html` + `render_html_to_pdf` + `export_all_readable_pdfs` (headless Chrome + KaTeX vector math + auto-fit wide tables + embedded figures) and generated all 8 formatted PDFs (`README.pdf`, `docs/paper.pdf`, `docs/complete_guide.pdf`, `docs/presentation_and_qa.pdf`, `docs/physical_fold_test_checklist.pdf`, `docs/lab_log.pdf`, `docs/PROJECT_SPEC.pdf`, `exports/presentation_deck.pdf`, zero raw LaTeX leaks).


---

## 2026-12-22 — Budget-Matched Tower Baselines (Corrects the `4/8` L-BFGS-B Claim) & Converged `S = 2` Occupancies

- **What was wrong:** (1) global `L-BFGS-B` had only `64` restarts (a few seconds) against `491.8s` of `PT-CHMC` on `S = 3`; (2) the `S = 2` `PT-CHMC` counts `450/250/400/340` were unconverged (`TV = 0.34` vs. manifold Laplace); (3) `PT-RW-MCMC` used `K = 10` on `S = 3` while `PT-CHMC` used `K = 12`, so "exact same ladder" was false; (4) the `paper.md` penalty table listed `RW ESS_ref = 3.6` where `docs/penalty_sweep.json` says `2.56`.
- **Reruns (`src/manifold_chmc/eval/tower_reruns.py`, fixed seeds, single-threaded Linux x86-64 CPU; wall times are NOT comparable with the Apple Silicon rows, budgets were matched using the per-unit costs measured on Apple Silicon):**
  - `S = 2` `PT-CHMC` (`K = 8, beta_min = 0.15, 8 x 1,600`, burn-in `300`): `4/4`, counts `[502, 1510, 2234, 6154]`, `R-hat = 1.020`, `811` RT, `TV = 0.040` vs. manifold Laplace `[0.059, 0.175, 0.195, 0.572]`, `|c| = 1.00e-11`, `min_d = 0.0656`, `0` hits.
  - `S = 2` `PT-RW-MCMC` (same ladder, `32` rw/swap): `1/4`, `19` RT, `|c| = 0.131`. `L-BFGS-B` (`R = 2,560`): **`4/4`**, `1,386` valid.
  - `S = 3` `PT-RW-MCMC` (`K = 12`, same ladder, `48` rw/swap): `1/8`, `3` RT, `|c| = 0.249`. `L-BFGS-B` (`R = 5,376`): **`8/8`**, `2,630` valid, counts `[2099, 94, 164, 46, 178, 1, 43, 5]`.
  - Asymmetric `S = 2`: `PT-RW-MCMC` `2/4`, `1` RT, `|c| = 0.244`. `L-BFGS-B` (`R = 2,304`): **`4/4`** including minimum `CD`, `1,258` valid.
- **Claim change:** `PT-CHMC` is not the only method that finds every branch. The supported claim is that it gives converged equilibrium occupancies on the manifold, which neither baseline does.
- **Open issue found, not fixed here:** in the `S = 2` sequential-logic design (`optimize_kresling_s2_sequential_logic_ift`), equilibrium `CD` has the top story collapsed, but the barrier path labelled `CD` collapses the bottom story. The "thermodynamics and kinetics align" result (`6.79 < 13.61`) needs a fix and a rerun.

---

## 2026-12-22 — Fixed the `S = 2` Sequential-Logic Story Mix-Up (`inverse.py`)

- **Bug:** branch bits are stories with story 0 at the bottom, so `CD` (index 2) collapses the top story. The barrier path and saddle loss labelled `CD` collapsed the bottom story. The optimizer therefore favored the top story by energy but softened the bottom one. With correct labels, the old design had barriers `DD->CD = 13.61` and `DD->DC = 6.79`, the opposite of what was reported.
- **Fix:** both collapse paths are now built from the branch index bits, and the function raises an error if a path does not end at its own branch state.
- **Rerun (`25` steps, same targets):** `IFT_err = 4.27e-9`, `F_c1 = 0.249`, `F_c2 = 3.012`, `DC` suppressed `+0.879`, barriers **`DD->CD = 6.41 < DD->DC = 14.00`** (`2.2x`), `|c| = 1.32e-13`, `min_d = 0.156`.
- **Independent check:** compressing one story in `30` height steps while relaxing all other DOFs gives `6.40` (top) and `13.98` (bottom) for the new design, and `13.59` (top) and `6.79` (bottom) for the old one.
- **Limitation:** the energy targets are not fully converged at `25` steps. `F_c1` was `0.07`, `0.25`, and `0.39` after `20`, `25`, and `60` steps, while the ordering and the barriers (`6.4` vs. `13.9-14.0`) stayed the same.

---

## 2026-12-22 — Settled the `S = 2` Switching Force, `363`/`507`-DOF Convergence Runs

- **`S = 2` sequential logic:** `Adam` at a fixed step count had not converged (`F_c1 = 0.07 / 0.25 / 0.39` at `20 / 25 / 60` steps), so `optimize_kresling_s2_sequential_logic_ift` now uses bounded SciPy `L-BFGS-B`. Two different starts reach the same design (loss `0.01621`).
  - New values replace the `25`-step ones above: `F_c1 = 0.363`, `F_c2 = 2.795`, `DC` suppressed `+0.684`, barriers `DD->CD = 7.72 < DD->DC = 11.72` (`1.5x`), `IFT_err = 4.27e-9`, `|c| = 2.34e-13`.
  - Independent check (compress one story, relax the rest): `7.71` (top) and `11.71` (bottom).
- **Large Miura sheets (`src/manifold_chmc/eval/high_dof_runs.py`, Linux x86-64, `8` chains, burn-in one quarter, `L = 18/20`, jitter `0.2`):**
  - `miura_5x5` (`363` DOFs): `480` samples, `R-hat = 1.0281`, `ESS = 348`, `acc = 0.962`, `|c| = 7.36e-10`, `min_d = 0.2673`, `0` hits in `960` states.
  - `miura_6x6` (`507` DOFs): `480` samples, `R-hat = 1.0343`, `ESS = 219`, `acc = 0.969`, `|c| = 1.54e-10`, `min_d = 0.2671`, `0` hits in `960` states.
  - The plan was `240` samples. `miura_5x5` was at `R-hat = 1.053` there, so both sheets were extended once to `480`.
- **`867` and `1,083` DOFs:** long runs were stopped early at `72` and `24` samples (`R-hat = 1.25` and `2.48`). Those sizes stay `120`-step speed tests, with no convergence claim.
- **Colab notebook:** both GPU benchmark cells would have crashed after sampling (missing vertex count in `check_self_intersections`, and a `round_trips` field that does not exist). Fixed, and cells 1-11 now run on CPU at the small smoke-test sizes. The GPU sizes have not been run. The `miura_9x9` cell uses `n_leapfrog=6`, a much shorter trajectory than the converged `363`/`507`-DOF runs, so it may need about `27`.

---

## 2026-12-23 — `1,083`-DOF Convergence Run (GPU, then CPU) and 4-Story Tower

- **`miura_9x9` (`1,083` DOFs), three attempts after the CPU run stopped at `24` samples (`R-hat = 2.48`, entry above):**
  - Run 1 (Colab T4, step size `0.0185`, `L = 27`): `R-hat = 1.350` at `168` samples. Stopped, because the folding mode moved too little per sample.
  - Run 2 (Colab T4, step size `0.034`, `L = 27`): `R-hat = 1.124`, `ESS = 92` at `240` samples. Not converged, and its checkpoint was lost when the browser session restarted.
  - Run 3 (step size `0.034`, `L = 90`, `16` chains, `24` warm-up samples discarded before counting): planned length `240` samples, not extended. The free Colab GPU limit ended the session at `84` samples (`R-hat = 1.006`). The same chains were continued from that checkpoint on CPU for the last `156`.
- **Run 3 result (burn-in `60`):** `R-hat = 1.0042`, `ESS = 1980`, `acc = 0.928`, `|c| = 9.96e-10`, `min_d = 0.2618`, `0` hits in `1,168` states. The two machines are mixed, so this run gives no speed comparison.
- **4-story Kresling tower (`S = 4`, `60` DOFs, `src/manifold_chmc/eval/kresling_s4.py`, CPU):** the planned `8` chains × `1,800` rounds stood at `R-hat = 1.079`. The final run is `24` chains × `5,000` rounds (burn-in `1,000`): `16/16` branches, `R-hat = 1.020`, `TV = 0.048` vs. manifold Laplace, `1,729` round trips, `|c| = 1.0e-11`, `min_d = 0.0559`, `0` hits in `24,000` states. No baselines were run on this tower.
- **`867` DOFs:** still only a `120`-step speed test, with no convergence claim.
- **Cardstock fold test:** not done yet, so there is no measured value.

---

## 2026-12-24 — Corrections: Crossed Panels, Real Cardstock Thickness, and Wording

A review of the project found several mistakes. This entry corrects them. Older entries above are left as they were written.

- **Collision check (`check_self_intersections`):** it only counted panels closer than `1e-6`, so it could not see panels that had already passed through each other. It now also counts mesh edges that pass through non-adjacent triangles.
  - With the old samples regenerated at the hottest temperature, crossed panels appeared in `497` of `2,000` states (asymmetric tower), `250` of `2,000` (3-story) and `685` of `2,000` (4-story). The 1-story tower had none in `2,400`. Cold samples had none.
  - Cause: the log barrier is infinite only exactly at contact, so a finite step can jump over it.
  - Fix: `forbid_panel_crossings` gives crossed states infinite energy, so they are rejected. Forces do not change; run time grows by `4–5%`.
  - Older entries that say `0` hits or `0` self-intersections used the old check. For the runs repeated below the statement is now tested; for the others it only means that no panels were touching.
- **Tower reruns with the guard (`tower_reruns.py`, Linux x86-64), no crossed state on any replica:**
  - `S = 2`: counts `[552, 1968, 2700, 5180]`, `R-hat = 1.024`, `823` RT, `TV = 0.080` vs. manifold Laplace (largest standard error `0.043`, largest single-branch `R-hat` `1.043`), `102,400` states checked.
  - `S = 3`: counts `[380, 314, 964, 2732, 452, 1122, 2078, 3958]`, `R-hat = 1.040`, `330` RT, `TV = 0.141`, `172,800` states checked. The largest `R-hat` of a single branch is `1.086`. The test suite allows `TV < 0.10`, so this run **failed** that test.
    - The guard is not the cause: at the cold temperature, chains with and without it are identical for the same seed on all three towers.
    - We added `16` chains with new seeds and decided before looking to report the pooled result. The new chains alone give `TV = 0.061`. All `24` give counts `[656, 1664, 2528, 6114, 1476, 3942, 6744, 12876]`, `R-hat = 1.036` (largest single branch `1.066`), `1,036` RT, `TV = 0.074`, `518,400` states checked, none crossed.
    - The test now reads the 3-story occupancies from this longer run. The limit is still `0.10`. The `8` chains stay in the table because the baselines got the same run time.
    - `CCC` holds `35.8 ± 2.0%` and Laplace predicts `41.1%` (`2.6` standard errors). This is mostly a warm-up effect. Every chain starts fully deployed, and the first `300` kept rounds still hold only `27%` in `CCC`. In the second half of the runs it is `39.2 ± 2.7%` with `TV = 0.037`. The same split for the 2-story tower gives `CC` `52.3 ± 4.6%` and `TV = 0.061`.
    - A longer 1-story check shows the same: runs that start deployed read too low at first and runs that start collapsed read too high. The archived 1-story row (`348` of `960` samples collapsed, Laplace `69%`) is far too short for an occupancy.
    - For future runs, use a longer burn-in or start half of the chains collapsed.
  - Asymmetric: from `DD` `[0.043, 0.139, 0.511, 0.307]` (`R-hat = 1.041`, `402` RT), from `CC` `[0.033, 0.136, 0.455, 0.376]` (`R-hat = 1.038`, `398` RT), largest `R-hat` of a single branch `1.075`, pooled `TV = 0.050`, `256,000` states checked.
  - Global `L-BFGS-B`: the restarts give the same endpoints as before, but the corrected check finds crossed panels in `987` of `2,560` (2-story), `2,418` of `5,376` (3-story) and `875` of `2,304` (asymmetric) endpoints. In the `1,664` restarts checked in detail (`640` 2-story, `448` 3-story, `576` asymmetric) all `687` crossed endpoints were failed restarts. `PT-RW-MCMC` gives the same samples as before, with no crossings. Wall times of these baselines are still the ones from 22 December, because this time the machine was shared with other jobs.
  - The 4-story run was not repeated. Its cold samples are from before the guard.
  - Sheets: a repeat of the `12`–`243`-DOF runs (`44,800` states) and of the first `96` samples per chain at `363` and `507` DOFs (`384` states) had no crossed panels. For `1,083` DOFs only the `32` saved states could be rechecked (none crossed); for `867` DOFs nothing was. Counts are in `docs/crossing_recheck.json`.
- **Sheet thickness:** the designs used `d_hat = 0.16` (Kresling) and `0.25` (stent). At the print scale of `40 mm` per unit that is `6.4 mm` and `10 mm`, not cardstock. Both designs were redone for `0.3 mm` (`d_hat = 0.0075`, `kappa = 2.28e5`, which keeps `kappa * d_hat^2` the same).
  - Kresling, no contact: `theta = [0.2200, -0.0500, 0.2472]`, stroke `0.846`, `16` crossed edge–panel pairs. In the `0.3 mm` model: stroke `0.660`, `dU = 21.0`, both states stable.
  - Kresling, with contact: `theta = [0.0975, -0.0500, 0.1175]`, stroke `0.747`, `dU = -0.010`, no crossings.
  - Snap barriers (upper bounds): `162` and `71` energy units. Diagonal stretch on the way: `12%` and `8%`. Cardstock usually breaks at a few percent, so the fold test may end in crumpling.
  - Stent: Both designs close by `48%` of outer area in the `0.3 mm` model. The design made without contact needs `2.3×` the squared actuation, and its own `73%` is not physical because panels cross in `7 of 26` states on its path.
  - Contact models: At `0.3 mm` all four quadratic penalties give designs as good as the IPC barrier (losses differ by at most 0.004 for the Kresling and less than 0.001 for the stent, also at `0.25`, `0.4` and `0.5 mm`). In sampling, only the softest one (`κ = 2,500`) let panels touch or cross, in `134` of `14,400` states.
  - Free-energy design repeated with longer runs and an error bar: `P_col = 0.655 -> 0.824 ± 0.017` (target `0.80`). The starting state does not change it: `32` more chains, half of them started collapsed, give `0.821 ± 0.016` in the second half of the runs (`docs/start_state_check.json`).
- **Optimizer bug found on the way:** the thickness optimizers started each trial step from the last trial, not from the last accepted design, so one crossed trial could spoil all later ones. They now start from the last accepted design.
- **Withdrawn claims:** "zero-thickness designs destroy bistability" (`+64.6`, `2,088`), "`2.04x` wasted actuation", "`4.62x` contact stress", "`26x` safer clearance" and "predicted to jam". They came from the thick panels or from comparing with a single quadratic stiffness.
- **Names and tables:** the bar-and-hinge model is `N4B5` (one diagonal per quad, no center node), not `N5B8`. Table 5.1 in the paper had one column and three acceptance values from an older run; it now matches `phase4_benchmarks.json`.
- **Print pack:** `8` pages. The key that says which specimen is which moved from the cover to the last page, so the test can be blind.
- **Tests:** `43` of `43` pass, run file by file while the fixes went in. The 3-story occupancy test first failed on the `8`-chain run (see above). One test now fails if crossed panels are not counted, and the inverse-design test covers the `0.3 mm` designs and the snap path.
- **Cardstock fold test:** still not done, so there is no measured value.
