# `manifold-chmc`

**Differentiable Inverse Design of Finite-Thickness Multi-Stable Mechanical Metamaterials via Symplectic Manifold Sampling (`RATTLE-CHMC`)**

A \$0-budgetpure-math/simulation engine in **JAX** (`float64`) combining differentiable finite-thickness bar-and-hinge (`N5B8`) mechanicssmooth $C^2$ vertex-face / edge-edge IPC contact barrierssymplectic `RATTLE` Constrained Hamiltonian Monte Carlo with replica-exchange parallel tempering (`PT-CHMC`) on curved holonomic constraint manifolds $\mathcal{M} = \{q \in \mathbb{R}^{3N} : c(q) = 0\}$thermodynamic free-energy & Implicit Function Theorem (IFT) inverse designand printable `.svg` / watertight `.stl` fabrication export.

## Quick Start
```bash
# Run the full 32-test verification suite (Phases 0-5 + Verlet + stent + figures)
.venv/bin/pytest -v -s

# Run Phase 4 scaling (12 -> 243 DOFs) & multi-stable branch-coverage benchmarks
PYTHONPATH=src .venv/bin/python -u -m manifold_chmc.eval.benchmarks --mode all --out-json docs/phase4_benchmarks.json

# Run penalty-matched RW-MCMC collapse sweep (k_pen = 1e4 -> 1e10 vs RATTLE-CHMC)
PYTHONPATH=src .venv/bin/python -u -m manifold_chmc.eval.benchmarks --mode penalty --out-json docs/penalty_sweep.json

# Run Phase 5 Kresling + 60-DOF stent inverse design & generate .svg.stland Plotly .html exports
PYTHONPATH=src .venv/bin/python -u -m manifold_chmc.design.inverse --out-dir exports

# Regenerate all 4 publication-quality static figures (300 DPI PNG + vector SVG)
PYTHONPATH=src .venv/bin/python -u -m manifold_chmc.eval.figures --out-dir exports/figures
```

## Key Verified Results (Apple Silicon `arm64`Python 3.15.0JAX 0.12.1`float64`)

### 1. Multi-Stable Branch Coverage (`Kresling` TowersAll Initialized Strictly in Deployed State)
| Problem | DOFs | Method | Branches | Coverage | Max `\|c(q)\|` | Max `\|J(q)p\|` | Min Panel `d` | Hits | Round Trips |
| :--- | ---: | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `kresling_s1_n4` | 24 | **`PT-CHMC (DEO)`** | **2/2** | **100.0%** | `6.66e-16` | `4.19e-12` | `0.0859` | **0** | 123 |
| `kresling_s1_n4` | 24 | `RATTLE-CHMC` / `RW-MCMC` / `Adam` / `L-BFGS-B` | 1/2 | 50.0% | `6.66e-16`–`2.22e-02` | `3.71e-12` / N/A | `0.5868`–`0.6488` | 0 | N/A |
| `kresling_s2_n4` | 36 | **`PT-CHMC (DEO)`** | **4/4** | **100.0%** | `1.11e-15` | `6.56e-12` | `0.0720` | **0** | 90 |
| `kresling_s2_n4` | 36 | `RATTLE-CHMC` / `RW-MCMC` / `Adam` / `L-BFGS-B` | 1/4 | 25.0% | `8.88e-16`–`2.28e-02` | `5.79e-12` / N/A | `0.5618`–`0.6487` | 0 | N/A |
| `kresling_s3_n4` | 48 | **`PT-CHMC (DEO)`** | **8/8** | **100.0%** | `1.00e-11` | `7.37e-12` | `0.0646` | **0** | 66 |
| `kresling_s3_n4` | 48 | `RATTLE-CHMC` / `RW-MCMC` / `Adam` / `L-BFGS-B` | 1/8 | 12.5% | `9.99e-12`–`2.72e-02` | `6.14e-12` / N/A | `0.5711`–`0.6487` | 0 | N/A |

### 2. Constraint FidelityHigh-DOF Verlet Scaling (`12 -> 507` DOFs) & Penalty Collapse
- **Baseline Scaling (`12 -> 243` DOFs):** `RATTLE-CHMC` preserves `max|c(q)|` between `2.22e-16` and `1.78e-15` (`acc = 0.919–1.000``0` self-intersections`~10¹³×` tighter than tuned `RW-MCMC`).
- **Exact Verlet Broad-Phase + FSAL-Cholesky Chord-Newton `RATTLE` (`243 -> 507` DOFs):** Cuts `243`-DOF runtime **`4.9×`** (`103.63s → 21.18s`incl. JIT) and scales cleanly to **`miura_6x6` (`507` DOFs`462` constraints`149,461` contact pairs pruned `6.6×`)** in **`61.54s`** on CPU (`acc = 0.953``max|c| = 5.23e-11``0` collisions) with mathematically guaranteed triangle-inequality replay exactness.
- **Penalty-matched collapse (`miura_1x1`27 DOFs`k_pen = 1e4 -> 1e10`):** Raising `k_pen` forces tuned `RW-MCMC` exploration spread `std(z)` down strictly as $O(k_{\mathrm{pen}}^{-1/2})$ from `0.00821` → `0.0000083` (**21,454× smaller** than `RATTLE-CHMC`'s `0.17802`frozen at `q0`)while still remaining **`3.6 × 10⁶×` looser** off-manifold (`3.57e-5` vs. `1.00e-11`).
- After FSAL + Cholesky + early-exit SHAKE optimizationsthe Phase 0/1 `Miura-ori` spike achieves `acc = 0.912``ESS = 254.7``ESS/s = 159.8` vs. ambient `RW-MCMC`'s `ESS = 33.7``ESS/s = 47.8`.

### 3. Differentiable Inverse Design & Finite-Thickness Physical Feasibility
- **IFT Adjoint Fidelity (vs. central finite differences in `float64`):**
  - `24`-DOF `Kresling` with active VF/EE IPC: **`max_err = 1.126e-08`**.
  - `60`-DOF `Waterbomb` cylindrical stent (`50` constraints`408` VF + `782` EE active pairs): **`max_err = 2.036e-10`**.
- **Thermodynamic Free-Energy Programming (`PT-CHMC` + `optax`target `P_col = 0.80`):** shifts collapsed occupancy from `0.618` → **`0.852`** (independently validated from 100% deployed initialization) with `min_d_cold = 0.0910` and `max|c| = 1.00e-11`.
- **Kresling Zero- vs. Finite-Thickness IPC+IFT (`d_hat = 0.16`):**
  - Zero-thickness baseline (`kappa = 0`) crosses past `-180°` (vertical dihedral `+174.5°``min_d = 0.00127` during optimization`0.0718` final) — turning panels inside-out and jamming.
  - Finite-thickness IPC design (`kappa = 500`) stays cleanly on the physical branch (`-168.0°``min_d_col = 0.1324``stroke = 0.499``max|c| = 2.22e-16`).
- **60-DOF Waterbomb Cylindrical Stent Zero- vs. Finite-Thickness IPC+IFT (`d_hat = 0.25`):**
  - Zero-thickness baseline (`kappa = 0`) crushes panels straight through the stent axis (`min_d = 0.0000`vertical boundary crease inverted past `-180°` to `+151.9°`).
  - Finite-thickness IPC+IFT (`kappa = 500`) achieves **`35.75%` outer cross-sectional area compaction** (`R_max: 1.3927 → 1.1164``R_in: 0.8112 → 0.1755`) while arresting cleanly at **`min_d = 0.2462`** (`-165.7°``max|c| = 4.92e-14`).

## Repository Layout
```text
manifold-chmc/
├── pyproject.toml
├── README.md
├── docs/
│   ├── PROJECT_SPEC.md             # Full research specification
│   ├── lab_log.md                  # Chronological lab notebook (exact measured runs)
│   ├── complete_guide.md           # Exhaustive folder-wide monograph & future tasks guide
│   ├── presentation_and_qa.md      # 12-slide deck blueprintposter layout & 15 judge Q&A answers
│   ├── paper.md                    # Complete technical manuscript (Markdown)
│   ├── paper.tex                   # Publication-ready two-column LaTeX paper
│   ├── phase4_benchmarks.json      # Archived Phase 4 scaling & branch data
│   ├── penalty_sweep.json          # Archived penalty-matched RW-MCMC collapse data
│   ├── high_dof_verlet_scaling.json# Archived 243 -> 507 DOF exact Verlet scaling data
│   └── kresling_s3_branches.json   # Archived 3-story (48 DOFs8 branches) branch coverage data
├── notebooks/
│   └── manifold_chmc_colab.ipynb   # Ready-to-run Colab GPU / local interactive notebook
├── exports/                        # Printable .svgwatertight .stlPlotly .html & JSON results
│   └── figures/                    # 5 publication-grade 300 DPI PNG + vector SVG figures
├── src/manifold_chmc/
│   ├── geometry/
│   │   ├── mesh.py                 # Miura-ori tessellationsKresling towerscylindrical stents
│   │   └── export.py               # Isometric 2D SVG cut-fold patterns + watertight STL exporter
│   ├── physics/
│   │   ├── bar_hinge.py            # JAX differentiable N5B8 elastic energy (NaN-guarded)
│   │   └── contact.py              # Exact VF/EE IPC C2 log-barrier + C1 edge-edge mollifier
│   ├── samplers/
│   │   ├── rattle_chmc.py          # Symplectic FSAL RATTLE-CHMC + DEO/SEO parallel tempering
│   │   └── baselines.py            # Tuned ambient RW-MCMCpure-JAX Adam & SciPy L-BFGS-B
│   ├── design/
│   │   └── inverse.py              # KKT IFT adjoint (Kresling & stent) & free-energy design
│   └── eval/
│       ├── benchmarks.py           # ESS/R-hatcollision checksscalingbranch & penalty suites
│       ├── visualize.py            # Interactive Plotly 3D mesh viewers & folding animations
│       └── figures.py              # Publication matplotlib 300 DPI PNG & vector SVG generator
└── tests/                          # 32 verification tests across Phases 0-5 & extensions
```
