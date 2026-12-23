# `manifold-chmc`

**Differentiable Inverse Design of Finite-Thickness Multi-Stable Mechanical Metamaterials via Symplectic Manifold Sampling (`RATTLE-CHMC`)**

A \$0-budgetpure-math/simulation engine in **JAX** (`float64`) combining differentiable finite-thickness bar-and-hinge (`N5B8`) mechanicssmooth $C^2$ vertex-face / edge-edge IPC contact barrierssymplectic `RATTLE` Constrained Hamiltonian Monte Carlo with replica-exchange parallel tempering (`PT-CHMC`) on curved holonomic constraint manifolds $\mathcal{M} = \{q \in \mathbb{R}^{3N} : c(q) = 0\}$thermodynamic free-energy & Implicit Function Theorem (IFT) inverse designand printable `.svg` / watertight `.stl` fabrication export.

## Quick Start
```bash
# Run the full 43-test verification suite (Phases 0-5 + Verlet + RCM banded 1083-DOF + quadratic contact + IPC friction + NiTi stent + S=2 logic + deliverables)
.venv/bin/pytest -v -s

# Run converged Phase 4 scaling (12 -> 243 DOFs) & 9-method multi-stable branch-coverage benchmarks
PYTHONPATH=src .venv/bin/python -u -m manifold_chmc.eval.benchmarks --mode all --out-json docs/phase4_benchmarks.json

# Run converged penalty-matched RW-MCMC collapse sweep (k_pen = 1e4 -> 1e10 vs RATTLE-CHMC)
PYTHONPATH=src .venv/bin/python -u -m manifold_chmc.eval.benchmarks --mode penalty --out-json docs/penalty_sweep.json

# Run Phase 5 Kresling + 60-DOF stent inverse designsame-thick-physics eval & .svg/.stl/.html exports
PYTHONPATH=src .venv/bin/python -u -m manifold_chmc.design.inverse --out-dir exports

# Regenerate all 7 publication-quality static figures (300 DPI PNG + vector SVG)
PYTHONPATH=src .venv/bin/python -u -m manifold_chmc.eval.figures --out-dir exports/figures

# Regenerate interactive 16-slide HTML deck48"x36" ISEF posterOverleaf bundle & styled paper preview
PYTHONPATH=src .venv/bin/python -u -m manifold_chmc.eval.deliverables --repo-root .
```

## Key Verified Results (Apple Silicon `arm64`Python 3.15.0JAX 0.12.1`float64`)

### 1. Multi-Stable Branch Coverage (`Kresling` Towers9 Methods Including Tempered & Global Baselines)
| Problem | DOFs | Method | Branches visited | Round Trips | Notes |
| :--- | ---: | :--- | :---: | ---: | :--- |
| `kresling_s1_n4` | 24 | **`PT-CHMC (DEOK=6)`** | **2/2 (100%)** | **123** | swap `59–64%``max\|c\| = 1.0e-11``0` hits |
| `kresling_s1_n4` | 24 | `PT-RW-MCMC (DEOK=6)` | 1/2 (50%) | 0 | `12` rw/swapswap `12–19%``max\|c\| = 0.105` |
| `kresling_s1_n4` | 24 | `L-BFGS-B (globalR=64std=0.8)` | 2/2 (100%) | N/A | `37/64` valid (`42%` fail)`max\|c\| = 0.097` |
| `kresling_s1_n4` | 24 | `RATTLE-CHMC` / `RW-MCMC` / local & wide opt | 1/2 (50%) | N/A | trapped in deployed state |
| `kresling_s2_n4` | 36 | **`PT-CHMC (DEOK=8)`** | **4/4 (100%)** | **811** | swap `55–59%``10,400` samples (**`R-hat = 1.020`**`TV = 0.040` vs. Laplace) |
| `kresling_s2_n4` | 36 | `PT-RW-MCMC (DEOK=8)` | 1/4 (25%) | 19 | `32` rw/swapswap `20–23%``max\|c\| = 0.131` |
| `kresling_s2_n4` | 36 | `L-BFGS-B (globalR=2,560std=0.8)` | 4/4 (100%) | N/A | `1,386/2,560` valid (`46%` fail)`max\|c\| = 0.207` |
| `kresling_s2_n4` | 36 | `RATTLE-CHMC` / `RW-MCMC` / local & wide opt | ≤1/4 (≤25%) | N/A | wide Adam `0/4`; rest trapped at `DD` |
| `kresling_s3_n4` | 48 | **`PT-CHMC (DEOK=12)`** | **8/8 (100%)** | **285** | swap `52–57%``12,000` samples (**`R-hat = 1.046`**) |
| `kresling_s3_n4` | 48 | `PT-RW-MCMC (DEOK=12)` | 1/8 (12.5%) | 3 | `48` rw/swapswap `20–23%``max\|c\| = 0.249` |
| `kresling_s3_n4` | 48 | `L-BFGS-B (globalR=5,376std=0.8)` | 8/8 (100%) | N/A | `2,630/5,376` valid (`51%` fail)one state hit only once`min_d = 0.0016` |
| `kresling_s3_n4` | 48 | `RATTLE-CHMC` / `RW-MCMC` / local & wide opt | ≤1/8 (≤12.5%) | N/A | wide Adam `0/8`; rest trapped at `DDD` |
| `kresling_s2_asym` | 36 | **`PT-CHMC (DEOK=10bi-dir)`** | **4/4 (100%)** | **335 / 335** | **`R-hat = 1.035 / 1.030`** (`TV_bidir = 0.048`)matches Laplace (**`TV = 0.017`**)`2.55×` entropic `CC` boost |
| `kresling_s2_asym` | 36 | `PT-RW-MCMC` / `L-BFGS-B (R=2,304)` | 2/4 · 4/4 | 1 · N/A | `PT-RW` stays `98.6%` in `DD`; `L-BFGS-B` finds all four (`45%` fail) |

**4-story tower (`60` DOFs`16` branches):** `PT-CHMC` (`K = 14``24` chains × `5,000` roundsburn-in `1,000`) visits `16/16` branches with `R-hat = 1.020``1,729` round trips`TV = 0.048` vs. manifold Laplace`max|c| = 1.0e-11`and `0` self-intersections in `24,000` states checked (`eval/kresling_s4.py`). No baseline was run on this tower.

On the 2- and 3-story towers`PT-RW-MCMC` uses the same temperature ladder as `PT-CHMC`and `PT-RW-MCMC` and global `L-BFGS-B` get the same wall-clock budget (`eval/tower_reruns.py`). A well-funded `L-BFGS-B` search finds every branch too; what `PT-CHMC` adds is the converged equilibrium probability of each branch.

All `PT-CHMC` runs maintain `max|c| <= 1e-11` and `0` self-intersections. Optimizer endpoints are credited only if within `0.05` RMS vertex distance of an exact branch equilibrium. The **asymmetric ring-coupled 2-story tower** (`docs/asymmetric_kresling.json``k_ring=0.25``U ∈ [1.2951.704]`) closes the equal-energy caveat and proves **curved-manifold entropic stabilization**: highest-energy `CC` gets a `2.55×` entropic boost (`14.2% -> 36.1%`matching manifold Laplace `37.0%` to **`TV = 0.017`**)overtaking both lower-energy `DD` (`5.4%`) and `DC` (`15.8%`) to rival ground-state `CD` (`42.7%`Laplace `43.3%`)while energy-only `exp(-3U)` fails (`TV = 0.219`).

### 2. Converged Manifold Scaling (`12 -> 243` DOFs)RCM-Banded Speed Tests (to `1,083` DOFs) & Penalty Collapse
- **Converged Scaling (`12 -> 243` DOFs8 chains × 1000 samplesburn-in 200L=8±20% step jitter):** `RATTLE-CHMC` converges across all 7 sizes (**`R-hat = 1.002–1.016`**) with `max|c(q)| <= 1.6e-10` (`<= 1e-11` on 6/7 sizes`acc = 0.89–1.00``0` self-intersections`~9.6` orders tighter than tuned `RW-MCMC`)while no `RW-MCMC` run converges (`R-hat = 1.68–3.00`recovering only `0.28–2.22%` of exact-manifold variance).
- **Fair exact-target metrics (`ESS_ref``ESS_ref/s`and `ESJD/s`):** Raw Geyer ESS flatters frozen chains by normalizing against their own tiny variance. Using pooled-bias-corrected `ESS_ref` (which scores exact-manifold mean & variance recovery without giving `M` stuck chains `M×` credit) and physical `ESJD/s`**`RATTLE-CHMC` delivers `51.7–415.1×` higher `ESJD/s` across all 7 sizes** (up to `415.1×` at 243 DOFs) and **`3.0–19.4×` higher `ESS_ref/s` on 6 of 7 sizes** (`ESS_ref = 161–2,761` vs. `1.8–3.2`). Running `RW-MCMC` `50×` longer exposes its `27 ms` startup-floor artifact on `miura_1x1` (`ESS_ref/s` collapses to `5.58/s``6.2×` below `RATTLE-CHMC``R-hat = 3.47`)and at nearly matched wall time on `miura_2x2` (`34.8s` vs. `52.6s`) lifts its `ESS_ref` only to `3.4` (`R-hat = 2.82``relVar = 0.209`) vs. `RATTLE-CHMC`'s `2,761`.
- **Exact Verlet Broad-Phase + Analytical Sparse Gram + Pure-JAX RCM-Banded `O(M b²)` Cholesky (`243 -> 1,083` DOFs):** Cuts `243`-DOF `120`-step runtime **`4.9×`** (`103.63s → 21.18s`incl. JIT) and scales via `run_verlet_chmc_chains` to `miura_6x6` (`507` DOFs`149,461` pairs pruned `6.6×`) in `61.54s`. Replacing `jacrev` + dense $O(M^3)$ Gram Cholesky with exact sparse bar-gauge Gram assembly (`max|G_dense - G_sparse| = 8.88e-16`) + Reverse Cuthill–McKee banded Cholesky (`run_sparse_verlet_chmc_chains`) overtakes dense Cholesky right at `M = 806` (`miura_8x8`: `83.3s` vs. `107.2s``1.29×`) and breaks **`1,000+` DOFs** on CPU at **`miura_9x9` (`1,083` DOFs`1,014` constraints`bw = 60``734,761` pairs pruned `23.4×`)** in **`123.12s`** (`1.29×` faster than dense `158.29s``acc = 0.975``max|c| = 1.98e-11``0` collisions). Separate long runs (`8` chains × `480` samplesburn-in `120`trajectory length about `0.5`) converge at `363` DOFs (**`R-hat = 1.028`**`ESS = 348`) and `507` DOFs (**`R-hat = 1.034`**`ESS = 219`)with `max|c| <= 7.4e-10` and `0` self-intersections in the `1,920` states checked. `miura_9x9` (`1,083` DOFs) also converges in a separate run of `16` chains × `240` samples with `90` leapfrog steps (**`R-hat = 1.004`**`ESS = 1980``max|c| <= 1.0e-09``0` self-intersections in `1,168` states). Its first `84` samples per chain ran on a Colab T4 GPU and the rest on CPUbecause the free GPU limit was reached. The `867`-DOF sheet has only the `120`-step speed test.
- **Converged Penalty-Matched Collapse (`miura_1x1`27 DOFs`k_pen = 1e4 -> 1e10`):** Converged `RATTLE-CHMC` (`R-hat = 1.006``std(z) = 0.13873``ESJD/s = 2.34`) vs. tuned `RW-MCMC`whose exploration spread collapses as $O(k_{\mathrm{pen}}^{-1/2})$ from `0.01093` → `0.0000097` (**`14,247×` smaller**) and `ESJD/s` collapses **`8.52 × 10⁷×`** (`2.85e-2 → 2.75e-8`)while remaining **`4.18 × 10⁶×` looser** off-manifold (`4.17e-5` vs. `1.00e-11`).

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
- **Head-to-Head Contact Baseline ($C^1$ Quadratic Soft-Contact Penalty vs. $C^2$ IPC`exports/contact_baseline_comparison.json`):** Tuned quadratic penalties (`k = 50..5e4`) match IPC closely under gentle quasi-static stent crimpingbut suffer a stiffness dilemma on Kresling IFT (soft `k=50` crushes to `d=0.0264` / `ΔU=+12.83`; stiff `k≥5e3` sacrifices `10–12%` stroke vs. IPC's winning `loss = -0.985stroke = 0.499`)and in hot `PT-CHMC` (`k=2500`) let panels crush **`26×` closer to zero** (`0.00073` vs. IPC `0.0191`) while hardening to `k=2.5e5` drops hot acceptance (`0.971 → 0.894`).
- **Advanced Mechanics & Programmable Sequential Logic (`exports/advanced_physics_results.json`Figure 7):**
  - *Smooth IPC Dry Coulomb Friction (`contact.py``check_grads` passed across `u=0`stick & slip):* 24-DOF Kresling loading/unloading gives exact `W_diss = 0.000000` at `mu = 0` and **`W_diss = 23.89`** (`+26.5%` peak compressive force`max|c| = 2.00e-15`) at `mu = 0.35`.
  - *60-DOF Thermally Actuated NiTi Stent (`20°C → 37°C``T_m = 30°C``k_A/k_M = 2.5×`):* KKT-IFT adjoint (`max_err = 1.86e-10`) holds collision-free catheter crimping (`R_max = 1.1164min_d = 0.2462`) and self-deploys **`+56.0%` in area** to `R_max = 1.3942` (target `1.39`interactive 3D [`exports/niti_thermal_stent_deployment.html`](exports/niti_thermal_stent_deployment.html)).
  - *36-DOF `S = 2` Programmable Sequential Mechanical Logic:* Multi-equilibrium KKT-IFT + saddle-barrier programming (`max_err = 4.27e-9`) aligns both thermodynamics (Gibbs enthalpy switches `DD → CD` at `F_c1 = 0.363` and `CD → CC` at `F_c2 = 2.795`suppressing `DC` by `ΔU = +0.684`) and kinetics (`ΔU_b(DD→CD) = 7.72` vs. `ΔU_b(DD→DC) = 11.72``1.5×` lower for the top storywhich `CD` collapses).

## Repository Layout
```text
manifold-chmc/
├── pyproject.toml
├── README.md
├── docs/
│   ├── PROJECT_SPEC.md             # Full research specification
│   ├── lab_log.md                  # Chronological lab notebook (exact measured runs)
│   ├── complete_guide.md           # Exhaustive folder-wide monograph & future tasks guide
│   ├── presentation_and_qa.md      # Deck blueprintposter layout & 15 judge Q&A answers
│   ├── physical_fold_test_checklist.md # Blind tabletop cardstock measurement checklist
│   ├── paper.md                    # Complete technical manuscript (Markdown)
│   ├── paper.tex                   # Publication-ready two-column LaTeX paper
│   ├── phase4_benchmarks.json      # Archived converged scalingmatched wall-time & S=1/2 branch data
│   ├── penalty_sweep.json          # Archived converged penalty-matched RW-MCMC collapse data
│   ├── high_dof_verlet_scaling.json# Archived 243 -> 1,083 DOF timings + 363/507/1,083 DOF convergence runs
│   ├── kresling_s3_branches.json   # Archived 3-story (48 DOFs8 branches12,000 samples285 RTR-hat=1.046) data
│   ├── kresling_s4_branches.json   # Archived 4-story (60 DOFs16 branches96,000 samples1,729 RTR-hat=1.020) data
│   └── asymmetric_kresling.json    # Archived asymmetric ring-coupled 2-story entropic stabilization data
├── notebooks/
│   └── manifold_chmc_colab.ipynb   # Ready-to-run Colab GPU / local interactive notebook
├── exports/                        # Printable .svg1:1 cardstock PDF.stlPlotly .htmldeckposter & Overleaf zip
│   ├── cardstock_print_pack.pdf    # 7-page true 1:1 mm US Letter cardstock print pack (rulers + A/B labels)
│   ├── presentation_deck.html      # Offline 16-slide interactive HTML5 deck (print-to-PDF ready)
│   ├── poster_48x36.{pdf,png,svg}  # Print-ready 48"x36" ISEF tri-fold scientific poster
│   ├── paper_overleaf.zip          # One-click Overleaf upload bundle (main.tex + figures/)
│   ├── paper_preview.html          # Standalone styled academic HTML preview of docs/paper.md
│   └── figures/                    # 7 publication-grade 300 DPI PNG + vector SVG figures
├── src/manifold_chmc/
│   ├── geometry/
│   │   ├── mesh.py                 # Miura-ori tessellationsKresling towerscylindrical stents
│   │   └── export.py               # Isometric 2D SVG patterns1:1 cardstock PDF pack & watertight STL
│   ├── physics/
│   │   ├── bar_hinge.py            # JAX differentiable N5B8 elastic energy (NaN-guarded)
│   │   └── contact.py              # Exact VF/EE IPC C2 log-barrierquadratic baseline + O(N) spatial hash
│   ├── samplers/
│   │   ├── rattle_chmc.py          # Symplectic FSAL RATTLE-CHMCVerlet replayRCM-banded Cholesky & DEO PT-CHMC
│   │   └── baselines.py            # Tuned RW-MCMCPT-RW-MCMCpure-JAX Adam & SciPy L-BFGS-B
│   ├── design/
│   │   └── inverse.py              # KKT IFT adjoint (IPC & quadratic)free-energy design & thick-physics eval
│   └── eval/
│       ├── benchmarks.py           # ESSpooled ESS_refESJDR-hatscalingbranchasymmetric & penalty suites
│       ├── high_dof_runs.py       # Long 363/507-DOF convergence runs (resumable run / merge)
│       ├── tower_reruns.py        # Budget-matched PT-RW / L-BFGS-B tower reruns + manifold-Laplace weights
│       ├── kresling_s4.py         # 4-story 16-branch PT-CHMC run (resumable run / merge)
│       ├── visualize.py            # Interactive Plotly 3D mesh viewers & folding animations
│       ├── figures.py              # Publication matplotlib 300 DPI PNG & vector SVG generator (Figs 1–7)
│       └── deliverables.py         # 16-slide HTML deck48"x36" posterOverleaf zip & paper preview builder
└── tests/                          # 43 verification tests across Phases 0-5 & all extensions
```
