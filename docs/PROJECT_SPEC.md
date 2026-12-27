# Project Specification: `manifold-chmc` — JAX Differentiable Bar-Joint & Constrained HMC Configuration-Space Solver

## 1. Mission & Differentiation (2025–2026 SOTA & ISEF Overlap Guard)
- **Critical Differentiation:** Plain random-walk MCMC on zero-thickness origami/linkages already won a top prize at Regeneron ISEF 2026. Moreover, random-walk MCMC acceptance collapses (`O(d^2)+`) as Degrees of Freedom $d$ increase because rigid panels confine valid states to a thin, curved nonlinear constraint manifold $\mathcal{M} = \{q \in \mathbb{R}^{3N} : c(q) = 0\}$, and zero-thickness kinematic math jams when fabricated.
- **Leapfrog Innovation:**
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
│   │   ├── bar_hinge.py        # JAX differentiable N5B8 elastic energy (bar + crease + facet bending)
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

## 5. Verification Rules
- Every physics energy term must pass `jax.test_util.check_grads` in `float64`.
- `rattle_chmc.py` must pass strict time-reversibility: integrating forward $L$ steps, negating $p \to -p$, and integrating $L$ steps must return to $(q_0, -p_0)$ within `< 1e-5`.
- Never hide constraint violations by loosening tolerances; report exact max constraint residual $\|c(q)\|_\infty$.
