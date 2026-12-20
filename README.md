# `manifold-chmc`

**Differentiable Inverse Design of Finite-Thickness Multi-Stable Mechanical Metamaterials via Symplectic Manifold Sampling (`RATTLE-CHMC`)**

A \$0-budgetpure-math/simulation engine in **JAX** (`float64`) combining differentiable finite-thickness bar-and-hinge (`N5B8`) mechanicssmooth $C^2$ vertex-face / edge-edge IPC contact barrierssymplectic `RATTLE` Constrained Hamiltonian Monte Carlo with replica-exchange parallel tempering (`PT-CHMC`) on curved holonomic constraint manifolds $\mathcal{M} = \{q \in \mathbb{R}^{3N} : c(q) = 0\}$thermodynamic free-energy & Implicit Function Theorem (IFT) inverse designand printable `.svg` / watertight `.stl` fabrication export.

## Quick Start
```bash
# Run the full 33-test verification suite (Phases 0-5 + Verlet + stent + figures + reference ESS/ESJD + thick-physics eval)
.venv/bin/pytest -v -s

# Run converged Phase 4 scaling (12 -> 243 DOFs) & 9-method multi-stable branch-coverage benchmarks
PYTHONPATH=src .venv/bin/python -u -m manifold_chmc.eval.benchmarks --mode all --out-json docs/phase4_benchmarks.json

# Run converged penalty-matched RW-MCMC collapse sweep (k_pen = 1e4 -> 1e10 vs RATTLE-CHMC)
PYTHONPATH=src .venv/bin/python -u -m manifold_chmc.eval.benchmarks --mode penalty --out-json docs/penalty_sweep.json

# Run Phase 5 Kresling + 60-DOF stent inverse designsame-thick-physics eval & .svg/.stl/.html exports
PYTHONPATH=src .venv/bin/python -u -m manifold_chmc.design.inverse --out-dir exports

# Regenerate all 5 publication-quality static figures (300 DPI PNG + vector SVG)
PYTHONPATH=src .venv/bin/python -u -m manifold_chmc.eval.figures --out-dir exports/figures
```

## Key Verified Results (Apple Silicon `arm64`Python 3.15.0JAX 0.12.1`float64`)

### 1. Multi-Stable Branch Coverage (`Kresling` Towers9 Methods Including Tempered & Global Baselines)
| Problem | DOFs | Method | Branches visited | Round Trips | Notes |
| :--- | ---: | :--- | :---: | ---: | :--- |
| `kresling_s1_n4` | 24 | **`PT-CHMC (DEOK=6)`** | **2/2 (100%)** | **123** | swap `59–64%``max\|c\| = 1.0e-11``0` hits |
| `kresling_s1_n4` | 24 | `PT-RW-MCMC (DEOK=6)` | 1/2 (50%) | 0 | `12` rw/swapswap `12–19%``max\|c\| = 0.105` |
| `kresling_s1_n4` | 24 | `L-BFGS-B (globalR=64std=0.8)` | 2/2 (100%) | N/A | `37/64` valid (`42%` fail)`max\|c\| = 0.097` |
| `kresling_s1_n4` | 24 | `RATTLE-CHMC` / `RW-MCMC` / local & wide opt | 1/2 (50%) | N/A | trapped in deployed state |
| `kresling_s2_n4` | 36 | **`PT-CHMC (DEOK=8)`** | **4/4 (100%)** | **90** | swap `53–59%``DD:450 DC:250 CD:400 CC:340` |
| `kresling_s2_n4` | 36 | `PT-RW-MCMC (DEOK=8)` | 1/4 (25%) | 0 | `12` rw/swapswap `21–26%``max\|c\| = 0.129` |
| `kresling_s2_n4` | 36 | `L-BFGS-B (globalR=64std=0.8)` | 3/4 (75%) | N/A | `31/64` valid (`52%` fail)`max\|c\| = 0.112` |
| `kresling_s2_n4` | 36 | `RATTLE-CHMC` / `RW-MCMC` / local & wide opt | ≤1/4 (≤25%) | N/A | wide Adam `0/4`; rest trapped at `DD` |
| `kresling_s3_n4` | 48 | **`PT-CHMC (DEOK=10)`** | **8/8 (100%)** | **72** | swap `57–61%`counts `54–526` of `1,440` |
| `kresling_s3_n4` | 48 | `PT-RW-MCMC (DEOK=10)` | 1/8 (12.5%) | 0 | `12` rw/swapswap `27–33%``max\|c\| = 0.112` |
| `kresling_s3_n4` | 48 | `L-BFGS-B (globalR=64std=0.8)` | 4/8 (50%) | N/A | `33/64` valid (`48%` fail)`min_d = 0.0018` |
| `kresling_s3_n4` | 48 | `RATTLE-CHMC` / `RW-MCMC` / local & wide opt | ≤1/8 (≤12.5%) | N/A | wide Adam `0/8`; rest trapped at `DDD` |

All `PT-CHMC` runs maintain `max|c| <= 1e-11` and `0` self-intersections. Optimizer endpoints are credited only if within `0.05` RMS vertex distance of an exact branch equilibrium. Caveats: towers have degenerate (equal-energy) branchesand `S=3` counts measure complete visitation rather than converged equilibrium occupancies.

### 2. Converged Manifold Scaling (`12 -> 243` DOFs)Exact Verlet (`507` DOFs) & Penalty Collapse
- **Converged Scaling (`12 -> 243` DOFs8 chains × 1000 samplesburn-in 200L=8±20% step jitter):** `RATTLE-CHMC` converges across all 7 sizes (**`R-hat = 1.003–1.017`**) with `max|c(q)| <= 1e-11` (`acc = 0.87–1.00``0` self-intersections`~9.6` orders of magnitude tighter than tuned `RW-MCMC`)while no `RW-MCMC` run converges (`R-hat = 1.68–3.00`recovering only `0.28–2.21%` of exact-manifold variance).
- **Fair exact-target metrics (`ESS_ref``ESS_ref/s`and `ESJD/s`):** Raw Geyer ESS flatters frozen chains by normalizing against their own tiny variance. Using pooled-bias-corrected `ESS_ref` (which scores exact-manifold mean & variance recovery without giving `M` stuck chains `M×` credit) and physical `ESJD/s`**`RATTLE-CHMC` beats `RW-MCMC` on all 7 sizes**: `ESS_ref = 624–2,223` vs. `1.8–2.5` (**`4.6–15.4×` higher `ESS_ref/s`**) and **`50–584×` higher `ESJD/s`** (up to `584×` at 243 DOFs). Even running `RW-MCMC` `50×` longer at nearly matched wall time on `miura_2x2` (`39.6s` vs. `52.3s`) lifts its `ESS_ref` only to `3.2` (`R-hat = 2.27``relVar = 0.161`) vs. `RATTLE-CHMC`'s `2,107`.
- **Exact Verlet Broad-Phase + FSAL-Cholesky Chord-Newton `RATTLE` (`243 -> 507` DOFs):** Cuts `243`-DOF `120`-step runtime **`4.9×`** (`103.63s → 21.18s`incl. JIT) and scales cleanly to **`miura_6x6` (`507` DOFs`462` constraints`149,461` contact pairs pruned `6.6×`)** in **`61.54s`** on CPU (`acc = 0.953``max|c| = 5.23e-11``0` collisions) with exact triangle-inequality replay. (These short `120`-step runs measure throughput; the converged `1000`-step Verlet `miura_4x4` run achieves `R-hat = 1.017` in `596.5s`.)
- **Converged Penalty-Matched Collapse (`miura_1x1`27 DOFs`k_pen = 1e4 -> 1e10`):** Converged `RATTLE-CHMC` (`R-hat = 1.030``std(z) = 0.15364``ESJD/s = 2.18`) vs. tuned `RW-MCMC`whose exploration spread collapses as $O(k_{\mathrm{pen}}^{-1/2})$ from `0.01093` → `0.0000097` (**`15,778×` smaller**) and `ESJD/s` collapses **`8.11 × 10⁷×`** (`2.85e-2 → 2.69e-8`)while remaining **`4.17 × 10⁶×` looser** off-manifold (`4.17e-5` vs. `1.00e-11`).

### 3. Differentiable Inverse Design & Non-Tautological Same-Thick-Physics Comparison

> **Physical test status:** not yet performed. The cardstock jam-vs-snap outcome is a model prediction until measured; see [`docs/physical_fold_test_checklist.md`](docs/physical_fold_test_checklist.md).
- **IFT Adjoint Fidelity (vs. central finite differences in `float64`):**
  - `24`-DOF `Kresling` with active VF/EE IPC: **`max_err = 1.126e-08`**.
  - `60`-DOF `Waterbomb` cylindrical stent (`50` constraints`408` VF + `782` EE active pairs): **`max_err = 2.036e-10`**.
- **Thermodynamic Free-Energy Programming (`PT-CHMC` + `optax`target `P_col = 0.80`):** shifts collapsed occupancy from `0.618` → **`0.852`** (independently validated from 100% deployed initialization) with `min_d_cold = 0.0910` and `max|c| = 1.00e-11`.
- **Kresling Zero- vs. Finite-Thickness IPC+IFT (`d_hat = 0.16`):**
  - *During optimization:* Zero-thickness (`kappa = 0`) crosses past `-180°` (`+174.5°``min_d = 0.00127`)whereas IPC+IFT (`kappa = 500`) stays non-intersecting (`-168.0°``min_d_col = 0.1324``stroke = 0.499``max|c| = 2.22e-16`).
  - *Same-thick-physics test (`kappa = 500` for both `theta_zero` and `theta_IPC`):* `theta_zero` destroys bistability (`energy_gap = +64.64``43.5×` higher contact energytrue loss `+2,087.88`) vs. `theta_IPC` (`energy_gap = -0.1134`**`570×` tighter balance**true loss `-0.9850`).
- **60-DOF Waterbomb Cylindrical Stent Zero- vs. Finite-Thickness IPC+IFT (`d_hat = 0.25`):**
  - *During optimization:* Zero-thickness (`kappa = 0`) crushes through the axis (`min_d = 0.0000``+151.9°`)whereas IPC+IFT (`kappa = 500`) achieves **`35.75%` outer cross-sectional area compaction** (`R_max: 1.3927 → 1.1164``R_in: 0.8112 → 0.1755`) halting at **`min_d = 0.2462`** (`-165.7°``max|c| = 4.92e-14`).
  - *Same-thick-physics test (`kappa = 500` for both `theta_zero` and `theta_IPC`):* `theta_zero` arrests at the same wall radius (`1.1156` vs. `1.1164`) while wasting **`2.04×` actuation effort** (`||theta||^2 = 9.538` vs. `4.666``-51.1%` lower for `theta_IPC`) and generating **`4.62×` higher contact stress** (`E_IPC = 0.0290` vs. `0.0063`true loss `1.2449` vs. `1.1002`).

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
│   ├── physical_fold_test_checklist.md # Blind tabletop cardstock measurement checklist
│   ├── paper.md                    # Complete technical manuscript (Markdown)
│   ├── paper.tex                   # Publication-ready two-column LaTeX paper
│   ├── phase4_benchmarks.json      # Archived converged scalingmatched wall-time & S=1/2 branch data
│   ├── penalty_sweep.json          # Archived converged penalty-matched RW-MCMC collapse data
│   ├── high_dof_verlet_scaling.json# Archived 243 -> 507 DOF exact Verlet scaling data
│   └── kresling_s3_branches.json   # Archived 3-story (48 DOFs8 branches9 methods) coverage data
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
│   │   └── contact.py              # Exact VF/EE IPC C2 log-barrier + C1 mollifier + broad-phase
│   ├── samplers/
│   │   ├── rattle_chmc.py          # Symplectic FSAL RATTLE-CHMCVerlet replay & DEO/SEO PT-CHMC
│   │   └── baselines.py            # Tuned RW-MCMCPT-RW-MCMCpure-JAX Adam & SciPy L-BFGS-B
│   ├── design/
│   │   └── inverse.py              # KKT IFT adjointfree-energy design & same-thick-physics eval
│   └── eval/
│       ├── benchmarks.py           # ESSpooled ESS_refESJDR-hatscalingbranch & penalty suites
│       ├── visualize.py            # Interactive Plotly 3D mesh viewers & folding animations
│       └── figures.py              # Publication matplotlib 300 DPI PNG & vector SVG generator
└── tests/                          # 33 verification tests across Phases 0-5 & extensions
```
