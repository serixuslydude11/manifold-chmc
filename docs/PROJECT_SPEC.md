# Project Specification: `manifold-chmc` — JAX Differentiable Bar-Joint & Constrained HMC Configuration-Space Solver

## 1. Mission & Differentiation (2025–2026 SOTA & ISEF Overlap Guard)
- **Critical Differentiation:** Plain random-walk MCMC on zero-thickness origami/linkages already won a top prize at Regeneron ISEF 2026. Moreover, random-walk MCMC acceptance collapses (`O(d^2)+`) as Degrees of Freedom $d$ increase because rigid panels confine valid states to a thin, curved nonlinear constraint manifold $\mathcal{M} = \{q \in \mathbb{R}^{3N} : c(q) = 0\}$, and zero-thickness kinematic math jams when fabricated.
- **Core Contributions:**
  1. **Vectorized `JAX` Differentiable `N4B5` Mechanics:** Bar-and-hinge elastic energy ($U_{\text{bar}} + U_{\text{crease}} + U_{\text{facet}}$) in JIT-compiled `JAX` with `vmap` across 16–256+ parallel chains, adding **IPC-style smooth $C^2$ log-barrier collision potentials** for **finite panel thickness**.
  2. **Symplectic `RATTLE` Constrained HMC (CHMC):** Sample $\pi(q) \propto \exp(-\beta U(q))$ directly on the constraint manifold $\mathcal{M}$ and tangent bundle $T_q\mathcal{M} = \{p : J(q)p = 0\}$ using reversible `RATTLE` projection steps + parallel tempering across $\beta$ to jump cleanly across snapping bifurcations.
  3. **Inverse Multi-Stable Design & Fabrication Export:** Optimize crease geometry/stiffness via **thermodynamic free-energy gradients** ($\nabla_\theta F_k(\theta) = \mathbb{E}_{\pi_\theta^{(k)}}[\nabla_\theta U_\theta(q)]$) or **implicit differentiation** at CHMC-discovered constrained equilibria for programmable multi-stable mechanical metamaterials or deployable cylindrical stents, exporting printable `.svg` fold patterns and `.stl` meshes for <\$1 cardstock physical verification.

## 2. Hard Constraints & Stack
- **Budget:** \$0. Zero external datasets (`0 MB`). Runs locally on Apple Silicon CPU or free Colab T4 GPU.
- **Core Stack (Installed in `.venv`):** Python 3.15.0, `jax`, `jaxlib`, `numpy`, `scipy`, `pytest`.
- **Phase 5 Optional Stack:** `optax`, `plotly`, `trimesh`.

## 3. Target Full Repository Layout
```text
manifold-chmc/
├── pyproject.toml
├── README.md
├── docs/
│   ├── PROJECT_SPEC.md
│   └── lab_log.md
├── src/manifold_chmc/
│   ├── geometry/
│   │   ├── mesh.py             # Parametric generators: Miura-ori, Kresling tower, cylindrical stent, bistable unit cells
│   │   └── export.py           # SVG laser/cardstock cut-fold pattern + STL 3D mesh exporter
│   ├── physics/
│   │   ├── bar_hinge.py        # JAX differentiable N4B5 elastic energy (bar + crease + facet bending)
│   │   └── contact.py          # Smooth IPC-style finite-thickness self-intersection log-barrier
│   ├── samplers/
│   │   ├── rattle_chmc.py      # Symplectic RATTLE Constrained HMC + Jacobian Newton projection + parallel tempering
│   │   └── baselines.py        # Isotropic random-walk MCMC & pure Adam/L-BFGS baselines
│   ├── design/
│   │   └── inverse.py          # Differentiable inverse optimization of multi-stable energy landscapes
│   └── eval/
│       └── benchmarks.py       # ESS/sec scaling (10 -> 200+ DOFs), branch coverage, collision checks, 3D plots
└── tests/
```

## 4. Phased Execution Plan
- **Phase 1 — Mesh Generators & Differentiable `N4B5` Physics:** *(Core complete in spike; expand to multi-cell tessellations & towers.)*
- **Phase 2 — Finite-Thickness Contact Barriers:** Upgrade `contact.py` to smooth vertex-triangle and edge-edge IPC distance barriers without NaN gradients.
- **Phase 3 — `RATTLE` Constrained HMC & Parallel Tempering:** Add replica-exchange parallel tempering across $\beta$, detailed-balance checks, and multi-basin snapping tests.
- **Phase 4 — Scaling Benchmarks vs. Baselines:** Implement `baselines.py` and `benchmarks.py` from `10` to `200+` DOFs measuring `ESS/s`, % multi-stable branches discovered, max `|c(q)|`, and zero self-intersections.
- **Phase 5 — Inverse Design, 3D Visualizer & SVG/STL Export:** Optimize a novel programmable multi-stable metamaterial/stent in `inverse.py`, generate interactive `Plotly` 3D folding animations, and export printable `.svg`/`.stl` files.

## 5. Verification Invariants
1. **Precision & Environment:** Always enable `jax.config.update("jax_enable_x64", True)` (`float64`) for physics, gradient checks, and `RATTLE` integration. Run tests with `.venv/bin/pytest -v -s`.
2. **Gradient Fidelity:** Every energy term (bar, crease, facet, vertex-face / edge-edge IPC contact, friction) must pass `jax.test_util.check_grads(..., order=1, modes=["rev"], rtol=1e-5, atol=1e-6)` in `float64`.
3. **Manifold & Tangent Invariants:** Every `RATTLE` step must satisfy $\|c(q)\|_\infty < 10^{-6}$ and $\|J(q)p\|_\infty < 10^{-6}$. Never hide drift by loosening tolerances; report exact max residuals.
4. **Symplectic Time-Reversibility:** Integrating forward $L$ steps, negating $p \to -p$, and integrating $L$ steps must return to $(q_0, -p_0)$ within $< 10^{-5}$, and CHMC proposals must include the Lelièvre–Rousset–Stoltz reversibility check.
5. **Inverse-Design Differentiation:** Never differentiate through discrete Metropolis–Hastings accept/reject steps. Formulate `inverse.py` using thermodynamic free-energy gradients ($\nabla_\theta F_k(\theta) = \mathbb{E}_{\pi_\theta^{(k)}}[\nabla_\theta U_\theta(q)]$) over CHMC-discovered basins or implicit differentiation (KKT-IFT) at constrained equilibria/saddles.

## 6. Current Status & Reporting Guardrails
All core phases (Phases 0–5), peer-review extensions, high-DOF banded scaling, advanced physics, warm-tower validation, and deliverables are implemented (`44` tests across `tests/`, including `test_warm_towers.py`). Key reference notes when reading or extending the codebase:

- **Model naming:** The bar-and-hinge formulation is `N4B5` (one diagonal per quad, no center node), not `N5B8`.
- **Panel-crossing guard:** Smooth IPC log-barriers alone can be jumped by finite steps; samplers and evaluators require `forbid_panel_crossings` in addition to the contact barrier.
- **High-DOF scaling (`eval/high_dof_runs.py`):** Converged runs cover `363`, `507`, and `1,083` DOFs (`R-hat = 1.028 / 1.034 / 1.004`). The `1,083`-DOF run executed `84` samples/chain on a Colab T4 and `156` on CPU, so do not quote a GPU speedup. `867` DOFs is a `120`-step speed test only (not converged).
- **Tower branch discovery (`eval/tower_reruns.py`, `eval/kresling_s4.py`, `eval/warm_towers.py`):** Budget-matched global `L-BFGS-B` also discovers `2/2`, `4/4`, and `8/8` branches (with `42–51%` failed restarts), so frame `PT-CHMC`'s advantage as converged equilibrium occupancies with error bars (and warm-temperature accuracy where the harmonic Laplace formula breaks down), not unique branch discovery. The `S = 4` `16`-branch run predates the crossing guard and has no baselines.
- **Cardstock designs (`design/inverse.py`, `eval/contact_baselines.py`):** Current Kresling and 60-DOF stent designs target `0.3 mm` cardstock (`d_hat = 0.0075` at `40 mm` per unit); do not quote earlier thick-panel (`d_hat = 0.16` / `0.25`) numbers as cardstock. Physical fold testing (`exports/cardstock_print_pack.pdf`, `exports/fold_test_pack.pdf`, `docs/physical_fold_test_checklist.md`) is pending, and Kresling diagonal stretch is `8–12%`, so do not promise a clean snap in cardstock. Contact beside shared creases is unmodelled, making balanced Kresling and `48%` stent closure best cases.
- **`S = 2` sequential-logic bit convention (`design/inverse.py`):** Rightmost letter = bottom story (`story 0`), so `CD` collapses the top story (`DD -> CD -> CC`; kinetic barriers `7.72 < 11.72`).
- **Lab notebook discipline:** Record every new experiment or benchmark run with exact measured values (never estimates) in `docs/lab_log.md`. Full file-by-file documentation lives in `docs/complete_guide.md`.
