# Complete Technical Monograph & Repository Guide: `manifold-chmc`

> **Differentiable Inverse Design of Finite-Thickness Multi-Stable Mechanical Metamaterials via Symplectic Constrained Hamiltonian Monte Carlo (`RATTLE-CHMC`)**

This document explains **everything inside the `manifold-chmc/` folder**: the scientific motivation, every mathematical derivation, every source module and function, every verification test, every benchmark dataset, every exported `.svg`/`.stl`/`.html`/`.png` artifact, every CLI command, and a detailed roadmap of **all further tasks and future research directions**.

---

## Table of Contents
1. [Part I — Scientific Mission, Positioning & Invariants](#part-i--scientific-mission-positioning--invariants)
2. [Part II — Complete Folder Tree & File-by-File Map](#part-ii--complete-folder-tree--file-by-file-map)
3. [Part III — Deep Walkthrough of Every Source Module (`src/manifold_chmc/`)](#part-iii--deep-walkthrough-of-every-source-module-srcmanifold_chmc)
4. [Part IV — Complete Verification Suite (`tests/` — 43 Automated Tests)](#part-iv--complete-verification-suite-tests--43-automated-tests)
5. [Part V — Documentation, Datasets, Exports & Colab Notebook](#part-v--documentation-datasets-exports--colab-notebook)
6. [Part VI — Master Verified Quantitative Results Compendium](#part-vi--master-verified-quantitative-results-compendium)
7. [Part VII — Complete Reproducibility Command Playbook](#part-vii--complete-reproducibility-command-playbook)
8. [Part VIII — Further Tasks & Future Research Roadmap](#part-viii--further-tasks--future-research-roadmap)

---

## Part I — Scientific Mission, Positioning & Invariants

### 1.1 Why `manifold-chmc` Exists
Deployable origami metamaterials (Miura-ori auxetic sheets, multi-stable Kresling towers, Kuribayashi–You cylindrical waterbomb stents) convert inexpensive flat sheets into programmable 3D actuators and biomedical devices. Simulating and inverse-designing them faces **four coupled challenges**:
1. **Curved, High-Codimension Constraint Manifolds:** Rigid or inextensible panels confine realizable vertex positions $q \in \mathbb{R}^{3N}$ to a thin nonlinear manifold $\mathcal{M} = \{q \in \mathbb{R}^{3N} : c(q) = 0\}$ where codimension $M \approx 0.8\text{–}0.9 \times 3N$. Ambient penalty random-walk MCMC suffers exact $O(k_{\mathrm{pen}}^{-1/2})$ exploration collapse when forced onto $\mathcal{M}$ (proven quantitatively in [docs/penalty_sweep.json](penalty_sweep.json): **`14,247×`** spread collapse and **`8.52 × 10⁷×`** `ESJD/s` collapse at $k_{\mathrm{pen}} = 10^{10}$ against converged `RATTLE-CHMC` with $\hat{R} = 1.006$).
2. **Finite-Thickness Self-Intersection Physics:** Zero-thickness kinematic models admit physically impossible inside-out folding branches that real sheet cannot reach. In a model with contact such designs have a different energy balance; how much depends on the sheet thickness relative to the cell size (tested at `0.25` to `0.5 mm` on Kresling cells and 60-DOF cylindrical stents).
3. **Disconnected Multi-Stable Snapping Basins:** Multi-story Kresling towers have $2^S$ disconnected topological equilibria separated by deep elastic buckling barriers ($\approx 30\,k_B T$ per story). Single-temperature samplers, local/wide gradient optimizers, and even parallel-tempered ambient `PT-RW-MCMC` stay trapped in the initial basin ($1/2^S$ coverage), while global multi-start `L-BFGS-B` ($\sigma=0.8$) needs thousands of restarts to find every branch on $S=2, 3$ ($42\text{–}51\%$ of restarts fail) and gives no equilibrium probabilities.
4. **Valid Differentiable Inverse Design:** Naive backpropagation through discrete Metropolis–Hastings accept/reject steps yields broken gradients. Valid inverse design requires either **thermodynamic free-energy gradients** over discovered basins or **KKT Implicit Function Theorem (IFT) adjoint differentiation** at constrained equilibria.

### 1.2 Academic Positioning (ISEF / Thesis Differentiation)
Plain random-walk MCMC on zero-thickness origami/linkages already won a top prize at Regeneron ISEF 2026. Therefore, `manifold-chmc` is **never** positioned as "faster MCMC for origami." It leads with the **physics + geometry + differentiable inverse-design breakthrough**:
- Exact manifold sampling on $T^*\mathcal{M}$ preserving Hausdorff surface measure,
- Smooth finite-thickness VF/EE IPC panel contact with a guard against crossed panels,
- Non-reversible parallel tempering (`PT-CHMC`) mapping $100\%$ of disconnected snapping branches ($2/2$, $4/4$, $8/8$),
- Exact accept/reject-free inverse design with printable sub-\$1 cardstock templates and a blind tabletop verification checklist ([physical_fold_test_checklist.md](physical_fold_test_checklist.md), physical testing not yet performed).

### 1.3 Hard Engineering Stack & Four Non-Negotiable Invariants
- **Hardware & Budget:** \$0 budget, `0 MB` external datasets; built and benchmarked locally on Apple Silicon (`arm64`, macOS) CPU-only with optional free Google Colab GPU support.
- **Virtual Environment (`.venv/`):** Python `3.15.0`, `jax 0.12.1`, `numpy 2.5.5`, `scipy 1.18.1`, `pytest 9.2.0`, `optax 0.2.9`, `plotly 7.2.0`, `trimesh 5.2.5`, `matplotlib 3.11.2`.
- **Precision:** Strict `jax.config.update("jax_enable_x64", True)` everywhere (`float64`).
- **Four Non-Negotiable Verification Rules:**
  1. **Gradient Fidelity:** Every physics energy term passes `jax.test_util.check_grads(..., order=1, modes=["rev"], rtol=1e-5, atol=1e-6)` in `float64`.
  2. **Manifold & Tangent Invariants:** Every `RATTLE` step satisfies $\|c(q)\|_\infty < 10^{-6}$ and $\|J(q)p\|_\infty < 10^{-6}$ (in practice achieved at $10^{-16}\text{–}10^{-10}$).
  3. **Symplectic Time-Reversibility:** Integrating forward $L$ steps, negating $p \to -p$, and integrating backward $L$ steps returns to $(q_0, -p_0)$ within $< 10^{-5}$, and every CHMC proposal enforces the Lelièvre–Rousset–Stoltz reversibility check.
  4. **No Differentiating Through MH Accept/Reject:** Inverse design uses strictly thermodynamic free-energy expectations or exact KKT-IFT adjoints.

---

## Part II — Complete Folder Tree & File-by-File Map

```text
manifold-chmc/
├── .gitignore                              # Excludes .venv/, __pycache__/, *.pyc, .pytest_cache/, .DS_Store, build artifacts
├── README.md                               # Concise repository overview, quick-start commands & headline results
├── pyproject.toml                          # Setuptools package metadata, dependencies & pytest configuration
│
├── src/manifold_chmc/                      # Core installable Python package (10 implementation modules)
│   ├── __init__.py                         # Package root (__version__ = "0.1.0")
│   ├── geometry/
│   │   ├── __init__.py                     # Re-exports mesh generators and SVG/STL exporters
│   │   ├── mesh.py                         # BarHingeMesh + Miura-ori, Kresling towers, waterbomb cylindrical stents
│   │   └── export.py                       # Exact isometric 2D BFS unfolding, SVG patterns, 1:1 cardstock PDF pack & watertight STL
│   ├── physics/
│   │   ├── __init__.py                     # Re-exports N4B5 elastic terms, IPC VF/EE, quadratic contact baseline & spatial hash
│   │   ├── bar_hinge.py                    # NaN-guarded N4B5 axial bar & wrapped quadratic dihedral hinge energies
│   │   └── contact.py                      # Exact 7-region VF & 9-region EE distances, C1 mollifier, C2 IPC & quadratic baseline, O(N) hash
│   ├── samplers/
│   │   ├── __init__.py                     # Re-exports RATTLE-CHMC, Verlet-CHMC, RCM-banded Sparse-Verlet, PT-CHMC & baselines
│   │   ├── rattle_chmc.py                  # FSAL-Cholesky chord-Newton RATTLE, Verlet replay, RCM-banded O(M b^2) Cholesky & DEO PT-CHMC
│   │   └── baselines.py                    # Tuned RW-MCMC, PT-RW-MCMC (DEO), pure-JAX Adam & SciPy L-BFGS-B
│   ├── design/
│   │   ├── __init__.py                     # Re-exports KKT solver, IFT adjoint, free-energy gradients & thick-physics evaluators
│   │   └── inverse.py                      # KKT Newton + IFT adjoint (IPC & quadratic), free-energy opt, Kresling/stent & thick-physics eval
│   └── eval/
│       ├── __init__.py                     # Re-exports metrics, benchmarks, Plotly visualizers, figures & deliverables
│       ├── benchmarks.py                   # Geyer ESS, pooled ESS_ref, ESJD, R-hat, scaling, 9-method branch, asymmetric & penalty suites
│       ├── visualize.py                    # Interactive Plotly 3D mesh viewers, folding animations & Phase 4 summary HTML
│       ├── figures.py                      # Publication-grade 300 DPI PNG + vector SVG figure generator (Figures 1–7)
│       └── deliverables.py                 # Offline 16-slide HTML deck, 48"x36" poster, Overleaf zip & styled paper preview
│
├── tests/                                  # Complete automated verification suite (43 tests)
│   ├── test_kill_spike.py                  # Phase 0/1: rigid foldability, check_grads, RATTLE reversibility, CHMC vs RW-MCMC (4 tests)
│   ├── test_phase2_contact_and_meshes.py   # Phase 2 + Verlet + Sparse/Banded: VF/EE QP, C2/quad grads, meshes, Verlet & RCM-banded (14 tests)
│   ├── test_phase3_parallel_tempering.py   # Phase 3: beta scaling, ellipse Hausdorff & jitter unbiasedness, detailed balance, PT (6 tests)
│   ├── test_phase4_benchmarks.py           # Phase 4 + Penalty + Asym: baselines, ESS_ref/ESJD/R-hat, scaling, 9-method, asym, penalty, tower reruns (8 tests)
│   └── test_phase5_inverse_and_export.py   # Phase 5 + Stent + Adv Physics + Deliverables: IFT, FE/quad/friction/NiTi/S=2, deck/zip (11 tests)
│
├── docs/                                   # Specifications, lab notebook, papers, guides & archived JSON benchmarks
│   ├── PROJECT_SPEC.md                     # Original Phase 1–5 engineering specification
│   ├── lab_log.md                          # Chronological lab notebook with exact dated measurements (zero estimates)
│   ├── paper.md                            # Publication-style technical research paper (Markdown)
│   ├── paper.tex                           # Self-contained two-column LaTeX research manuscript
│   ├── physical_fold_test_checklist.md     # Step-by-step blind cardstock folding & measurement checklist (unperformed)
│   ├── presentation_and_qa.md              # Deck blueprint, 48x36" poster layout, demo script & 16 judge Q&A answers
│   ├── complete_guide.md                   # THIS FILE: exhaustive guide to literally everything in the folder & further tasks
│   ├── phase4_benchmarks.json              # Verified converged 12->243 DOF scaling, 50x matched check & S=1/2 9-method branches
│   ├── penalty_sweep.json                  # Verified converged k_pen = 1e4 -> 1e10 RW-MCMC collapse sweep vs RATTLE-CHMC
│   ├── high_dof_verlet_scaling.json        # 243 -> 1,083 DOF timings + 363/507/1,083 DOF convergence runs
│   ├── kresling_s3_branches.json           # Verified 3-story (48 DOFs, 8 branches, 12,000 samples, 330 RT, R-hat=1.040) coverage
│   ├── kresling_s4_branches.json           # Verified 4-story (60 DOFs, 16 branches, 96,000 samples, 1,729 RT, R-hat=1.020) coverage
│   ├── crossing_recheck.json              # Repeated Miura sheet runs checked for crossed panels
│   ├── start_state_check.json             # Free-energy design sampled from both starting states
│   └── asymmetric_kresling.json            # Verified asymmetric ring-coupled 2-story Kresling entropic stabilization benchmark
│
├── notebooks/
│   └── manifold_chmc_colab.ipynb           # 14-cell interactive notebook (AST-verified) for local CPU or free Google Colab GPU
│
└── exports/                                # Fabrication templates, 1:1 print pack, .stl, HTMLs, deck, poster, Overleaf zip & figures
    ├── phase5_results.json                 # Full Kresling FE + Kresling IFT + Stent IFT + SVG/STL metadata & step histories
    ├── stent_design_results.json           # Full 60-DOF zero- vs finite-thickness waterbomb stent IFT traces & metrics
    ├── contact_baseline_comparison.json    # Contact models (none, quadratic, IPC) at 0.3 mm and held-out thicknesses
    ├── advanced_physics_results.json       # IPC dry friction hysteresis, 60-DOF NiTi thermal stent & S=2 sequential logic
    ├── cardstock_print_pack.pdf            # 8-page true 1:1 mm US Letter landscape cardstock pack (rulers + A/B labels, key on last page)
    ├── presentation_deck.html              # Self-contained 16-slide interactive HTML5 deck (offline + print-to-PDF)
    ├── poster_48x36.{pdf,png,svg}          # Print-ready 48" x 36" ISEF tri-fold scientific poster board
    ├── paper_overleaf.zip                  # One-click Overleaf upload bundle (main.tex + figures/fig1..fig7.png)
    ├── paper_preview.html                  # Standalone styled academic HTML preview of docs/paper.md
    ├── kresling_zero_thickness.svg         # Cardstock pattern: Kresling designed without contact (8M/0V)
    ├── kresling_finite_thickness.svg       # Cardstock pattern: Kresling designed for 0.3 mm cardstock (4M/4V)
    ├── miura_ori_2x2.svg                   # Cardstock pattern: 75-DOF rigid-foldable Miura-ori 2x2 tessellation
    ├── cylindrical_stent_waterbomb.svg     # Cardstock pattern: 6-cell cylindrical waterbomb stent (512 x 120 mm strip)
    ├── stent_ift_finite.svg                # Cardstock pattern: 4-cell finite-thickness IPC+IFT waterbomb stent (352 x 120 mm)
    ├── kresling_zero_deployed.stl          # Watertight solid STL: zero-thickness Kresling (deployed)
    ├── kresling_zero_collapsed.stl         # Watertight solid STL: zero-thickness Kresling (collapsed, panels cross)
    ├── kresling_finite_deployed.stl        # Watertight solid STL: finite-thickness IPC+IFT Kresling (deployed)
    ├── kresling_finite_collapsed.stl       # Watertight solid STL: finite-thickness IPC+IFT Kresling (collapsed)
    ├── miura_ori_2x2.stl                   # Watertight solid STL: Miura-ori 2x2 sheet
    ├── cylindrical_stent_pleated.stl       # Watertight solid STL: 6x2 pleated Kuribayashi-You stent
    ├── cylindrical_stent_waterbomb.stl     # Watertight solid STL: 6x1 popped 3D waterbomb stent
    ├── stent_ift_zero.stl                  # Watertight solid STL: 4x1 zero-thickness crushed/inverted stent
    ├── stent_ift_finite.stl                # Watertight solid STL: 4x1 finite-thickness IPC+IFT crimped stent
    ├── kresling_pt_snapping.html           # Interactive Plotly 3D animation: PT-CHMC snapping trajectory (P_col target 0.80)
    ├── kresling_finite_collapsed_3d.html   # Interactive Plotly 3D viewer: finite-thickness Kresling collapsed equilibrium
    ├── cylindrical_stent_deployment.html   # Interactive Plotly 3D animation: 6x2 pleated stent deployment (15 -> 75 deg)
    ├── stent_ift_deployment.html           # Interactive Plotly 3D animation: 4x1 finite-thickness IPC+IFT stent crimping
    ├── niti_thermal_stent_deployment.html  # Interactive Plotly 3D animation: 60-DOF NiTi stent thermal self-deployment (20->37 C)
    ├── phase4_benchmark_summary.html       # Interactive Plotly summary of Phase 4 DOF scaling & branch coverage
    └── figures/                            # 7 publication-grade figures (300 DPI PNG + vector SVG pairs)
        ├── fig1_scaling_and_penalty_collapse.{png,svg}
        ├── fig2_branch_discovery.{png,svg}
        ├── fig3_inverse_design_thickness.{png,svg}
        ├── fig4_crease_patterns.{png,svg}
        ├── fig5_verlet_scaling_and_s3_tower.{png,svg}
        ├── fig6_extensions_validation.{png,svg}
        └── fig7_advanced_physics_and_logic.{png,svg}
```

---

## Part III — Deep Walkthrough of Every Source Module (`src/manifold_chmc/`)

### 3.1 `geometry/mesh.py` — Parametric Origami & Metamaterial Mesh Generators
**Core Data Structure:** `BarHingeMesh` (frozen dataclass) stores:
- `vertices (N, 3)`, `triangles (F, 3)` (verified outward/consistent manifold winding),
- `bars (E, 2)`, `bar_rest_lengths (E,)`, `bar_stiffness (E,)`,
- `hinges (H, 4)` as `(i, j, k, l)` where `(j, k)` is the shared interior edge and `(i, l)` are opposite triangle vertices, `hinge_rest_angles (H,)`, `hinge_stiffness (H,)`, `hinge_is_crease (H,)` (distinguishing fold creases from triangulated facet diagonals),
- `non_adjacent_pairs (P, 2)` (legacy Phase 0/1 vertex–vertex pairs).

**Key Builders & Mathematics:**
1. **`_build_bar_hinge_mesh(...)`**: Validates every triangle is non-degenerate, checks every interior edge is shared by at most 2 triangles with opposite half-edge orientations (guaranteed consistent manifold orientation!), extracts all bars and interior hinge quadruples, computes analytical signed rest dihedral angles `_compute_dihedral_np`, and assigns crease vs. facet stiffnesses.
2. **`make_miura_ori_tessellation(n_rows, n_cols, a, b, alpha_deg, fold_angle_deg, ...)`** (and `make_miura_ori_cell` for `1×1`):
   - Generates exact 1-DOF rigid-foldable Miura-ori zig-zag parallelogram sheets with $(2n_{\mathrm{rows}}+1)\times(2n_{\mathrm{cols}}+1)$ vertices (ranging from `27` DOFs at `1×1` to `507` DOFs at `6×6` and beyond).
   - Enforces the exact geometric domain bound `fold_angle_deg < min(alpha_deg, 180 - alpha_deg)` (audited & fixed so obtuse `alpha_deg` cannot approach division by zero).
   - Every bar length is invariant to `< 1e-13` across all fold angles; facet diagonals remain identically flat (`0.0` rad); Euler characteristic $V - E + F = 1$; interior vertices satisfy Maekawa's theorem ($|M - V| = 2$).
3. **`make_kresling_tower(n_stories, n_sides, radius, story_height, twist_deg, chirality, ...)`** (plus `make_kresling_cell` and `kresling_dual_state`):
   - Builds $S$-story cylindrical chiral Kresling towers ($V - E + F = 0$) supporting `"alternating"` (canceling net end-to-end twist over even stories) and `"uniform"` chirality.
   - **`kresling_dual_state(n_sides, radius, height, twist_deg)`** computes the exact second zero-bar-strain bistable twin:
     $$\theta_{\mathrm{dual}} = \pi - \frac{2\pi}{n} - \theta, \qquad h_{\mathrm{dual}} = \sqrt{h^2 + 4R^2\!\left(\sin^2\!\tfrac{\theta}{2} - \sin^2\!\tfrac{\theta_{\mathrm{dual}}}{2}\right)}.$$
   - Because each story can sit independently in Deployed (`D`) or Collapsed (`C`), an $S$-story tower has $2^S$ exact degenerate zero-bar-strain equilibria (`S=1`: 2, `S=2`: 4, `S=3`: 8).
4. **`make_cylindrical_stent(n_circ, n_axial, a, b, deployment_angle_deg, branch, ...)`**:
   - Generates Kuribayashi–You waterbomb cylindrical stents where each flat $2b \times 2a$ unit cell is triangulated into 6 triangles around a central degree-6 waterbomb vertex. Every bar has exact length in $\{a, b, 2a, \sqrt{a^2+b^2}\}$ to `< 1e-13` across deployment angle $\psi \in (0, 180^\circ - 180^\circ/n_{\mathrm{circ}})$.
   - `branch="pleated"`: arbitrary-`n_axial` staggered star-pleated cylinder.
   - `branch="waterbomb"`: single-ring popped 3D symmetric waterbomb branch (Chen et al., 2016) with nonzero dihedral angles on all 6 creases around every vertex, coinciding identically with `"pleated"` at the bifurcation $\psi = 90^\circ - 180^\circ/n_{\mathrm{circ}}$.

### 3.2 `geometry/export.py` — Isometric 2D SVG Patterns & Watertight 3D STL Meshes
1. **`unfold_mesh_2d(mesh, q, angle_tol, glue_tab_width, include_facet_diagonals)`**:
   - Unfolds any developable 3D triangulated mesh into 2D using BFS triangulation (`_place_third_vertex_2d`), preserving all 3D triangle edge lengths to **`< 1.8e-15`** (`max_length_error`).
   - Detects topological cylinders automatically via Euler characteristic `V - E + F == 0` and introduces a clean longitudinal seam cut along the $\theta = \pm\pi$ meridian so the tube unrolls into a single contiguous flat strip.
   - Computes the exact **minimum-area enclosing bounding box** via `scipy.spatial.ConvexHull` and applies a proper 2D rotation (`det = +1`) so strips lie horizontally (e.g., `cylindrical_stent_waterbomb.svg`: `512 × 120 mm` instead of tilted 45°).
   - Attaches outward trapezoidal **glue tabs** along cylindrical cut seams and classifies the seam hinge fold sign using the **true 3D dihedral angle** (audited & fixed so zero- vs. finite-thickness crease signs are 100% faithful).
2. **`export_svg_pattern(...)`**: Writes clean, standalone metric-mm XML `.svg` files with color-coded semantic layers (`panels`, `cut_lines` red solid, `mountain_folds` blue dashed, `valley_folds` green dash-dot, `glue_tabs`, `annotations` including a `50 mm` physical calibration scale bar).
3. **`build_thickened_trimesh(...)` & `export_stl_mesh(...)`**: Extrudes each triangle symmetrically by $\pm \frac{1}{2}t$ along its outward face normal (with edge-bridged side quads and clean vertex offsets) to produce **100% `trimesh`-verified watertight, consistently-wound solid `.stl` meshes** ready for 3D printing or CAD inspection.

### 3.3 `physics/bar_hinge.py` — Differentiable `N4B5` Elastic Energy
- **`bar_energy(q, bars, rest_lengths, stiffness)`**:
  $$U_{\mathrm{bar}}(q) = \frac{1}{2}\sum_{e=(u,v)} k_e \left(\sqrt{\|q_v - q_u\|_2^2 + 10^{-18}} - L_e^0\right)^2.$$
- **`dihedral_angles(q, hinges)`**: Computes signed dihedrals $\phi \in [-\pi, \pi]$ via $\operatorname{atan2}(\langle m \times n, \hat{b}\rangle, \langle m, n\rangle)$ with a **double-`where` guard** (`x^2 + y^2 > 1e-48`) that prevents `0/0` `NaN` reverse-mode gradients even if a triangle collapses to zero area.
- **`hinge_energy(q, hinges, rest_angles, stiffness)`**: Uses branch-cut-free angle wrapping $\Delta\phi = \operatorname{atan2}(\sin(\phi - \phi^0), \cos(\phi - \phi^0))$ inside the quadratic potential $U_{\mathrm{hinge}} = \frac{1}{2}\sum k_h (\Delta\phi_h)^2$.
- **`total_elastic_energy(q, mesh)`**: Returns $U_{\mathrm{bar}} + U_{\mathrm{hinge}}$ (combining fold creases and triangulated facet bending).

### 3.4 `physics/contact.py` — IPC VF/EE Contact, Crossing Guard & $O(N)$ Spatial-Hash Broad-Phase
- **`ipc_log_barrier(d, d_hat, kappa)`**: Smooth $C^2$ barrier $b(d) = -\kappa(d-\hat{d})^2\ln(d/\hat{d})$ for $0 < d < \hat{d}$ and $0$ for $d \ge \hat{d}$, with double-`where` clamping at `1e-18` so reverse-mode AD never hits `log(0)` or `1/0`. Verified against analytical Taylor limits $b'(\hat{d}-\delta) = -3\kappa\delta^2/\hat{d}$ and $b''(\hat{d}-\delta) = 6\kappa\delta/\hat{d}$.
- **`point_triangle_distance_sq(p, a, b, c)`**: Exact 7-Voronoi-region Euclidean distance squared (3 vertices, 3 edges, 1 interior face; Ericson 2005), using a **scale-invariant** face non-degeneracy predicate $\|n\|^2 > 10^{-24}\|b-a\|^2\|c-a\|^2$ (verified to `9.024e-13` vs. SciPy SLSQP and down to scale `1e-8`).
- **`edge_edge_distance_sq(a0, a1, b0, b1)`**: Exact 9-Voronoi-region segment–segment squared distance (4 endpoint–endpoint, 4 endpoint–segment, 1 skew interior), verified to **`2.665e-15`** vs. an exact 9-face KKT QP solver, with dead fallback code removed (`1.30×` faster reverse-mode `grad`).
- **`edge_edge_mollifier(cross_sq, eps_x)`**: Smooth $C^1$ IPC cross-product mollifier $e_m(c) = (-c/\varepsilon_x + 2)(c/\varepsilon_x)$ for $c < \varepsilon_x = 10^{-3}(L_a^0)^2(L_b^0)^2$, guaranteeing smooth finite gradients across parallel and collinear edge alignments ($\theta \in [0, \pi/2]$).
- **`count_panel_crossings(q, pairs)`** and **`forbid_panel_crossings(potential_fn, pairs)`**: The barrier is infinite only exactly at contact, so a finite step can jump over it. The first function counts mesh edges that pass through non-adjacent triangles; the second gives such states infinite energy, so Metropolis and swap steps reject them. Forces are unchanged and the run time grows by `4–5%`.
- **`ContactPairs`** (registered JAX pytree) + **`build_contact_pairs(mesh)`**: Enumerates all non-incident VF and disjoint EE primitive pairs.
- **`build_broadphase_contact_pairs(mesh, q, cutoff, ...)`**, **`filter_broadphase_pairs(...)`**, and **`verlet_skin_max_displacement(...)`**:
  - $O(N)$ 3D integer-grid spatial hash over AABBs padded by $\frac{1}{2}\text{cutoff}$. Proven **zero false negatives** (exact set identity with brute-force AABB filtering across Miura-ori, Kresling, and Stent meshes, for both single states and multi-chain bounding envelopes).
  - **Triangle-Inequality Verlet Exactness Guarantee:** With `cutoff = thickness + skin`, any state whose max per-vertex displacement outside the reference bounding envelope satisfies $2\Delta_{\max} < \text{skin}$ ensures every excluded pair has $d(q) > \text{thickness}$, making broad-phase IPC energy and gradients **bit-for-bit identical (`0.0` error)** to all-pairs IPC while pruning `6.6×` of pairs (`149,461 → 22,636`) at `507` DOFs!

### 3.5 `samplers/rattle_chmc.py` — Symplectic `RATTLE-CHMC`, Exact `Verlet-CHMC` & `PT-CHMC`
- **Core Symplectic Integrator (`_rattle_step_fsal`, `rattle_step`, `rattle_trajectory`):**
  - Integrates $H_\beta(q, p) = \beta U(q) + \frac{1}{2}\|p\|_2^2$ on $T^*\mathcal{M}$ with **First-Same-As-Last (FSAL)** caching of `(u, grad U, J, L, c_res)`, where `L` is the lower-triangular SPD Cholesky factor of $JJ^\top + \text{reg}\,I$.
  - **FSAL-Cholesky Chord-Newton `SHAKE`:** Solves the nonlinear position constraint $c(q_{\mathrm{trial}} - \Delta t J_0^\top \lambda) = 0$ in $O(M^2)$ per iteration via `cho_solve((L0, True), c_val / step_size)` with early exit (`stop_tol = max(10^-2 * tol, 10^-14)`), eliminating `n_shake` Jacobian evaluations, matrix products, and $O(M^3)$ LU factorizations—backed by an automatic 4-iteration full-Newton fallback if chord-Newton ever fails to reach `tol`.
  - **Tangent Velocity Projection (`_project_with_cho`):** Reuses the newly factored `L1` of $J_1 J_1^\top$ so $\|J(q_{n+1})p_{n+1}\|_\infty \sim 10^{-11}\text{–}10^{-13}$.
- **Reversible Constrained HMC (`_chmc_step_cached`, `chmc_step`, `run_chmc_chains`):**
  - Samples projected tangent momentum $p_0 \sim \Pi_{T_{q_0}\mathcal{M}}\mathcal{N}(0, I_D)$, integrates $L$ steps forward and $L$ steps backward (with $-p_L$), enforces the **Lelièvre–Rousset–Stoltz reversibility check** on both position and momentum (`< rev_tol = 1e-5`), and applies the exact Metropolis criterion on $H_\beta$. Vectorized across chains via `jax.jit(jax.vmap(...))` + `jax.lax.scan`.
- **Exact Verlet-Skin Broad-Phase CHMC (`run_verlet_chmc_chains` -> `VerletCHMCStats`):**
  - Runs `RATTLE-CHMC` in chunks over an $O(N)$ spatial-hash contact list padded to static bucket sizes using **5 far-away sentinel vertices** (`x = 1e6, 2e6`) so JAX compiles **only once** across rebuilds.
  - Tracks exact per-vertex box excursion across **every single intermediate leapfrog and reversed-trajectory step**; if $2\Delta_{\max} \ge \text{skin}$, automatically widens `skin` and replays that exact chunk with the identical PRNG key—preserving 100% exact detailed balance and zero approximation while accelerating `243` DOFs by **`4.9×`** (`103.6s → 21.2s`) and scaling smoothly to **`507` DOFs in `61.5s`** on CPU!
- **Parallel Tempering (`make_beta_ladder`, `replica_exchange_sweep`, `count_round_trips`, `run_parallel_tempering_chmc`):**
  - Runs $K$ temperature replicas in parallel via nested `vmap` + `scan` with per-replica step sizes $\Delta t_k \propto (\beta_k/\beta_0)^{-1/2}$.
  - Supports **Deterministic Even–Odd (`"deo"`, Syed et al. 2022)** ballistic replica transport and **Stochastic Even–Odd (`"seo"`)** swaps.
  - Reindexes cached `(gs, Js, Ls, cs)` via swap permutation with zero redundant recomputation!

### 3.6 `samplers/baselines.py` — Fairly Tuned Ambient Baselines
- **`make_penalized_potential(U, c, penalty_k)`**: Constructs $U_{\mathrm{pen}}(q) = U(q) + \frac{1}{2}k_{\mathrm{pen}}\|c(q)\|_2^2$.
- **`tune_random_walk_std(...)`**: Robbins–Monro log-scale pilot adaptation targeting the Roberts–Gelman–Gilks optimal `0.234` acceptance rate (clipped cleanly down to `1e-10` so extreme penalties like $k_{\mathrm{pen}} = 10^{10}$ tune accurately).
- **`run_random_walk_baseline(...)`**: Deduplicated vectorized `jax.vmap` isotropic random-walk MH returning `RandomWalkStats`.
- **`run_adam_baseline(...)`**: Multi-start pure-JAX Adam optimizer (`n_restarts` in parallel via `vmap`, NaN-safe update masking).
- **`run_lbfgs_baseline(...)`**: Multi-start SciPy `L-BFGS-B` backed by JIT-compiled `jax.value_and_grad`.

### 3.7 `design/inverse.py` — Accept/Reject-Free Differentiable Inverse Design
1. **Constrained KKT Equilibrium Solver (`solve_constrained_equilibrium` -> `ConstrainedEquilibrium`):**
   - Uses a `weakref.WeakKeyDictionary` JIT cache (`_get_kkt_fns`) for `(U, grad U, jac c, hess L_lag)`.
   - Solves $\nabla_q U + J_q^\top \lambda = 0, c(q, \theta) = 0$ via second-order symmetric KKT Newton with reduced-Hessian nullspace inertia control ($Z^\top H Z \succ 0$), an exact $L_1$ merit line search, and a **Maratos-effect KKT-contraction safeguard** (accepting full Newton steps when KKT residual strictly contracts by `0.8×`).
2. **Exact IFT Adjoint Differentiation (`implicit_equilibrium_grad`, `implicit_equilibrium_jacobian`):**
   - Solves one symmetric KKT adjoint system $K[v_q; v_\lambda] = [\nabla_q \mathcal{L}; 0]$ and returns $\nabla_\theta \mathcal{L} - \nabla_\theta(\langle v_q, \nabla_q\mathcal{L}_{\mathrm{Lag}}\rangle + \langle v_\lambda, c\rangle)$, supporting $\theta$ inside **both** $U(q,\theta)$ and $c(q,\theta)$ (verified to `1.13e-8` on 24-DOF Kresling and `2.04e-10` on 60-DOF stent).
3. **Thermodynamic Free-Energy Gradients (`free_energy_gradient`, `free_energy_diff_gradient`, `basin_kl_gradient`):**
   - Computes $\nabla_\theta F_k = \mathbb{E}_{\pi_\theta^{(k)}}[\nabla_\theta U_\theta]$ and the bounded Bernoulli KL gradient $\beta(p_B^* - p_B(\theta))(\nabla F_B - \nabla F_A)$ without touching discrete MH accept/reject steps.
4. **End-to-End Design Pipelines:**
   - **`optimize_kresling_free_energy`**: Programs bistable Kresling basin occupancy via balanced split-basin `PT-CHMC` + cosine-decayed `optax.adam`, followed by an independent 100%-deployed validation run.
   - **`optimize_kresling_thickness_ift`**: Maximizes axial stroke while balancing both bistable wells using exact IFT with basin-preservation step backtracking (bounded L-BFGS-B; the defaults are `0.3 mm` cardstock, `d_hat = 0.0075`). With `kappa = 0` the collapsed panels cross; with the barrier they do not (`stroke = 0.747`). `kresling_snap_path` gives the snap barrier and the panel stretch between the two states.
   - **`optimize_stent_thickness_ift`**: Optimizes the 60-DOF Kuribayashi–You waterbomb stent (`n_circ = 4, n_axial = 1`, `44` bars + `6` symmetric Eckart COM/rotation constraints = `50` constraints, topologically partitioned into 3 symmetric crease families) for radial crimping. With `kappa = 0` panels cross on the actuation path; for `0.3 mm` sheet the contact-aware design reduces the outer cross-section by at most `48.1%` without crossings (contact right beside a crease is not modelled).
   - **`run_phase5_pipeline`**: Executes all three designs and exports all `.svg`, `.stl`, `.html`, and `.json` files in `exports/`.

### 3.8 `eval/benchmarks.py`, `eval/visualize.py` & `eval/figures.py`
- **`benchmarks.py`**: Multi-chain Vehtari/Gelman Geyer-IPS `compute_ess`, pooled-bias-corrected `compute_reference_ess`, physical `compute_esjd`, split `compute_rhat`, chunked `check_self_intersections`, `compute_branch_coverage`, problem factories (`hinge_1` 12 DOFs → `miura_4x4` 243 DOFs and arbitrary `miura_RxC`, arbitrary-story alternating Kresling towers), `.lower().compile()` timing + Verlet dispatch in `run_scaling_benchmark`, 9-method `run_branch_coverage_benchmark` (with `near_exact < 0.05` RMS filtering, `PT-RW-MCMC`, and `L-BFGS-B` global `R=64`; `tower_reruns.py` replaces the `S=2`, `S=3`, and asymmetric tempered/global baselines with budget-matched runs), `run_penalty_sweep_benchmark`, Markdown/JSON formatters, and CLI (`--mode scaling|branches|penalty|all`).
- **`visualize.py`**: `plot_origami_mesh_3d` (panels + colored boundary/mountain/valley creases), `plot_folding_animation_3d` (global bounding box preventing camera jump, Play/Pause + frame slider), and `plot_benchmark_summary`.
- **`figures.py`**: Generates 7 colorblind-safe (Okabe–Ito palette) 300 DPI `.png` + vector `.svg` figures strictly from archived JSON measurements and live isometric unfoldings (`generate_all_figures`).
- **`deliverables.py`**: Generates the offline 16-slide HTML5 presentation deck (`exports/presentation_deck.html`), print-ready 48"×36" ISEF tri-fold poster (`exports/poster_48x36.{pdf,png,svg}`, only with `--poster`), one-click Overleaf bundle (`exports/paper_overleaf.zip`), and styled HTML manuscript preview (`exports/paper_preview.html`) with optional `--author` / `--affiliation` personalization.

---

## Part IV — Complete Verification Suite (`tests/` — 43 Automated Tests)

Run anytime with `.venv/bin/pytest -v -s` (strict `float64`):

| Test File | Tests | What Each Test Mathematically Proves |
| :--- | :---: | :--- |
| [`test_kill_spike.py`](../tests/test_kill_spike.py) | 4 | (1) Exact Miura-ori rigid foldability (`< 1e-13`); (2) `check_grads` on Miura & Kresling elastic + VV contact; (3) `RATTLE` 12-step forward-backward reversibility (`< 1e-5`) & manifold/tangent invariants (`< 1e-6`); (4) 16-chain `vmap` CHMC vs. ambient RW-MCMC (`ESS/s` & `max|c|`). |
| [`test_phase2_contact_and_meshes.py`](../tests/test_phase2_contact_and_meshes.py) | 14 | (1–4) Exact VF (7-region) & EE (9-region) squared distances vs. SciPy SLSQP (`9.0e-13`) & 9-face KKT QP (`2.7e-15`), 1st/2nd-order `check_grads`, scale `1e-8` & degenerate NaN safety; (5) $C^2$ IPC Taylor limits & mollified parallel EE grads ($\theta = 0..\pi/2$); (6) VF/EE catching collisions invisible to VV; (7–9) Miura tessellations (`1×1..4×4`), Kresling towers (`S=1..4` + dual state), cylindrical stents (`pleated` + `waterbomb` + bifurcation); (10) End-to-end `check_grads` up to `96` DOFs; (11) Active-IPC `RATTLE` reversibility & closure repulsion; (12) Exact zero-false-negative spatial-hash broad-phase + `run_verlet_chmc_chains` with forced automatic replay; (13) $C^1$ quadratic contact baseline `check_grads` (`float64`, `eps=1e-6`); (14) Analytical sparse Gram (`< 1e-13`) & RCM-banded Cholesky solve (`< 1e-11`) + `run_sparse_verlet_chmc_chains` parity & invariants. |
| [`test_phase3_parallel_tempering.py`](../tests/test_phase3_parallel_tempering.py) | 6 | (1) `beta != 1` $O(\Delta t^2)$ Hamiltonian conservation & exact Boltzmann moments on $S^1$; (2) Exact Hausdorff surface measure on curved ellipse (`1.563–1.578` vs exact `1.559`); (3) Replica-exchange detailed balance (analytical `1e-14`, 100k empirical, DEO/SEO invariance, round trips); (4) Deep double-well on $S^1$ (`beta*dU = 14.5`, PT matches exact quadrature `0.730` vs `0.728`); (5) Real Kresling bistable snapping (`29.8 k_BT`, active VF/EE IPC, `0` hits); (6) `step_jitter` PRNG independence (`fold_in(step_key, 2)`) & unbiased Hausdorff-Boltzmann sampling on a curved ellipse (`step_jitter = 0.40`). |
| [`test_phase4_benchmarks.py`](../tests/test_phase4_benchmarks.py) | 8 | (1) Tuned RW-MCMC, pure-JAX Adam, SciPy L-BFGS-B baselines; (2) ESS, split R-hat, collision (touching and crossed panels) & branch coverage metrics; (3) `12 → 243` DOF factories, Jacobian rank, `check_grads`, compact scaling runner; (4) `S=2` 4-branch degeneracy (`n=3, 4`) & compact 9-method branch runner (`PT-RW-MCMC` + `L-BFGS-B global`); (5) Pooled-bias `compute_reference_ess` (verifying `M=64` frozen chains stay `< 3.0`) & `compute_esjd`; (6) Penalty-matched `RW-MCMC` collapse monotonic test; (7) Asymmetric ring-coupled 2-story Kresling distinct branch energies (`CD` min, `CC` max); (8) Manifold-Laplace branch weights and archived tower rows (same ladder, matched budgets, `S=2` occupancies vs. Laplace). |
| [`test_phase5_inverse_and_export.py`](../tests/test_phase5_inverse_and_export.py) | 11 | (1) KKT equilibrium + IFT Jacobian & adjoint vs. central FD on ellipse & 24-DOF active-IPC Kresling (`1.13e-8`); (2) Free-energy & KL gradients vs. exact SciPy quadrature on $S^1$; (3) Kresling free-energy programming, designs with and without contact at `0.3 mm`, crossing-free scoring of both, snap path & `n_sides=5` regression; (4) Isometric SVG (`< 1e-12`, horizontal `ConvexHull` box, exact M/V counts), watertight STL (`trimesh`), Plotly HTMLs; (5) 60-DOF stent IFT vs. central FD (`2.04e-10`), crimping & scoring in one thick-panel model; (6) All 7 publication static figures generation check; (7) Quadratic-contact IFT inverse design & 8-page 1:1 `cardstock_print_pack.pdf` export check; (8) Presentation deck, 48"×36" poster, Overleaf zip & HTML paper preview generation check; (9) Smooth IPC dry Coulomb friction `check_grads` (`float64`) & hysteresis turnaround verification (`W_diss = 0` at `mu=0`, `23.89` at `mu=0.35`); (10) 60-DOF NiTi thermal self-deploying stent IFT (`1.86e-10`, `+56.0%` area) & 36-DOF `S=2` sequential logic IFT (`4.27e-9`, aligned Gibbs enthalpy + kinetic barriers `7.72 < 11.72`); (11) Upgraded Colab GPU notebook schema & AST verification. |

---

## Part V — Documentation, Datasets, Exports & Colab Notebook

- **Research Manuscripts & Guides (`docs/`):**
  - [`docs/paper.md`](paper.md) & [`docs/paper.tex`](paper.tex): Publication-ready research paper (Markdown + self-contained two-column LaTeX) citing Figures 1–7 and the sub-\$1 cardstock verification protocol.
  - [`docs/physical_fold_test_checklist.md`](physical_fold_test_checklist.md): Blind physical folding protocol & measurement table (status: not yet performed).
  - [`docs/presentation_and_qa.md`](presentation_and_qa.md): Presentation blueprint, 48"×36" tri-fold ISEF poster layout, 2-minute live demo script, and 16 tough judge Q&A answers.
  - [`docs/lab_log.md`](lab_log.md): Chronological scientific lab notebook recording every measured experiment, bug audit, optimization speedup, and pytest run with exact dates and zero fabricated numbers.
  - [`docs/PROJECT_SPEC.md`](PROJECT_SPEC.md): Original phased specification preserved for traceability.
- **Archived Experimental JSONs (`docs/` & `exports/`):**
  - [`docs/phase4_benchmarks.json`](phase4_benchmarks.json): Full converged `12 → 243` DOF scaling sweep (`8 × 1000`, `R-hat <= 1.016`), `10×`/`50×` matched-wall-time `RW-MCMC` check, `scaling_120step_timing` baseline, and `S=1`/`S=2` 9-method branch coverage.
  - [`docs/penalty_sweep.json`](penalty_sweep.json): Converged penalty-matched `RW-MCMC` collapse (`k_pen = 1e4..1e10`, `R-hat = 1.006`) vs. `RATTLE-CHMC`.
  - [`docs/high_dof_verlet_scaling.json`](high_dof_verlet_scaling.json): Exact Verlet (`243 → 507` DOFs) plus analytical sparse Gram + RCM-banded Cholesky timings (`507 → 867 → 1,083` DOFs), and the `363`/`507`/`1,083`-DOF convergence runs. The `867`-DOF sheet has only a speed test.
  - [`docs/kresling_s3_branches.json`](kresling_s3_branches.json): 9-method branch coverage on the 3-story (`48`-DOF, `8`-branch) Kresling tower (`PT-CHMC K=12`: `8/8`, `330` round trips across `12,000` cold samples, `R-hat = 1.040`; the occupancies come from `pt_chmc_long_run` with `24` chains, `36,000` samples, `R-hat = 1.036`, `TV = 0.074`).
  - [`docs/kresling_s4_branches.json`](kresling_s4_branches.json): `PT-CHMC` on the 4-story (`60`-DOF, `16`-branch) Kresling tower (`K=14`: `16/16`, `1,729` round trips, `96,000` cold samples, `R-hat = 1.020`, `TV = 0.048` vs. manifold Laplace). No baselines were run on this tower.
  - [`docs/crossing_recheck.json`](crossing_recheck.json): repeated Miura sheet runs checked for crossed panels (all `7` sizes from `12` to `243` DOFs, and the first `96` samples per chain at `363` and `507` DOFs).
  - [`docs/start_state_check.json`](start_state_check.json): the free-energy design sampled again from both starting states.
  - [`docs/asymmetric_kresling.json`](asymmetric_kresling.json): Asymmetric ring-coupled 2-story Kresling tower that shows curved-manifold entropic stabilization (`R-hat = 1.041 / 1.038` from the two starts, `TV = 0.050` vs. manifold Laplace).
  - [`exports/phase5_results.json`](../exports/phase5_results.json), [`exports/stent_design_results.json`](../exports/stent_design_results.json), [`exports/contact_baseline_comparison.json`](../exports/contact_baseline_comparison.json), & [`exports/advanced_physics_results.json`](../exports/advanced_physics_results.json): Full per-iteration optimization traces, scores of every design in one cardstock model and at held-out thicknesses, snap paths, quadratic vs. IPC contact sweeps, IPC dry Coulomb friction hysteresis, 60-DOF NiTi thermal stent, `S=2` sequential logic, and SVG/STL export metadata.
- **Fabrication, Presentation & Visualization Outputs (`exports/`):**
  - **5 printable `.svg` cardstock templates** (`max_length_error <= 1.33e-15`), **8-page 1:1 calibrated `cardstock_print_pack.pdf`**, **9 watertight `.stl` meshes** (all verified `is_watertight == True`), **6 interactive Plotly `.html` animations/viewers** (incl. `niti_thermal_stent_deployment.html`), **7 publication figures** (`exports/figures/fig1..fig7.{png,svg}`), **offline 16-slide HTML deck (`presentation_deck.html`)**, **48"×36" tri-fold ISEF poster (`poster_48x36.{pdf,png,svg}`)**, **Overleaf bundle (`paper_overleaf.zip`)**, and **styled paper preview (`paper_preview.html`)**.
- **Interactive GPU Notebook (`notebooks/`):**
  - [`notebooks/manifold_chmc_colab.ipynb`](../notebooks/manifold_chmc_colab.ipynb): 14-cell notebook (7 AST-verified Python cells) supporting both local CPU and free Google Colab GPU (auto-enabling the long `1,083`-DOF `miura_9x9` convergence test and the `S=4` `16`-branch Kresling run plus zip-downloading `exports/`).

---

## Part VI — Master Verified Quantitative Results Compendium

| Experiment / Benchmark | Headline Verified Metric | Exact Invariants & Safety | Source File |
| :--- | :--- | :--- | :--- |
| **Phase 0/1 Spike (`miura_1x1`, 27 DOFs)** | `RATTLE-CHMC`: `ESS/s = 168.5` (`ESS=254.7`) vs. `RW-MCMC`: `51.7` (`ESS=33.7`) | `max\|c\| = 9.93e-12`, `max\|Jp\| = 4.80e-11` | `tests/test_kill_spike.py` |
| **Phase 2 Exact Distance Kernels (200 trials)** | VF vs. SLSQP: `9.024e-13`; EE vs. 9-face KKT QP: `2.665e-15` | `check_grads` passed up to `96` DOFs (`stent_pl_4x2`) | `tests/test_phase2_contact_and_meshes.py` |
| **Phase 3 Hausdorff Measure (Ellipse)** | `CHMC = 1.5683`, `PT = 1.5719` vs. exact `1.5589` (angle-unif `2.0000`) | `max\|c\| < 1e-6`, `max\|Jp\| < 1e-6` | `tests/test_phase3_parallel_tempering.py` |
| **Converged Scaling (`12 → 243` DOFs)** | **`R-hat = 1.002–1.016`** (`RW`: `1.68–3.00`); `ESJD/s` **`51.7–415.1×`** higher on all 7 sizes; `ESS_ref/s` **`3.0–19.4×`** higher on 6/7 (`6.2×` at `50×` matched `miura_1x1`) | `max\|c\| ≤ 1.6e-10` (`≤1e-11` on 6/7), no crossed panels | `docs/phase4_benchmarks.json` |
| **Long Runs (`363` and `507` DOFs)** | **`R-hat = 1.028` / `1.034`**, `ESS = 348` / `219` (`8` chains × `480` samples, burn-in `120`) | `max\|c\| ≤ 7.4e-10`, no touching panels in the `1,920` states checked (a repeat of the first `96` samples of each chain, `384` states, had no crossed panels either) | `docs/high_dof_verlet_scaling.json` |
| **Long Run (`1,083` DOFs)** | **`R-hat = 1.004`**, `ESS = 1980` (`16` chains × `240` samples, burn-in `60`, `L = 90`; `84` samples per chain on a T4 GPU, `156` on CPU) | `max\|c\| ≤ 1.0e-09`, no touching panels in `1,168` states | `docs/high_dof_verlet_scaling.json` |
| **Converged Penalty-Matched Collapse** | `RW` spread collapses **`14,247×`**, `ESJD/s` **`8.52×10⁷×`** at `k=1e10` vs. `CHMC` (`R-hat = 1.006`) | `RW` drift `4.17e-5` still `4.18e6×` looser than CHMC | `docs/penalty_sweep.json` |
| **RCM-Banded Sparse-Verlet speed test (`507 → 1,083` DOFs, `120` steps)** | Slower than dense `O(M³)` at `M = 462`, faster at `M = 806` (`1.29×`); **`1,083` DOFs (`734,761` pairs pruned `23.4×`): `123.1s` (`1.29×`)** | `acc = 0.975`, `max\|c\| = 1.98e-11`, `0` hits | `docs/high_dof_verlet_scaling.json` |
| **9-Method Branch Discovery (`S=1, 2, 3`)** | **`PT-CHMC (DEO)`:** `2/2`, `4/4`, **`8/8 (100%)`** (`12,000` cold samples, **`R-hat = 1.040`** on `S=3`) vs. budget-matched `PT-RW-MCMC` `1/2, 1/4, 1/8` (`0 / 19 / 3` RT). Budget-matched global `L-BFGS-B` also finds `2/2, 4/4, 8/8` (`42–51%` fail) but gives no occupancies; `PT-CHMC` matches Laplace to `TV = 0.080` (`S=2`) and `0.074` (`S=3`, `24` chains) | `123 / 823 / 330` round trips, `max\|c\| ≤ 1.0e-11`, no crossed panels on any replica | `docs/phase4_benchmarks.json`, `docs/kresling_s3_branches.json` |
| **4-Story Tower (`S=4`, 60 DOFs)** | **`PT-CHMC (DEO)`:** **`16/16`**, `R-hat = 1.020`, `TV = 0.048` vs. Laplace (`24` chains × `5,000` rounds, burn-in `1,000`) | `1,729` round trips, `max\|c\| = 1.0e-11`, no touching panels in `24,000` cold states (run predates the crossing guard) | `docs/kresling_s4_branches.json` |
| **Asymmetric Coupled 2-Story Kresling** | Bidirectional `PT-CHMC` (**`init DD R-hat = 1.041`, `init CC R-hat = 1.038`**, `402/398` RT, `TV_bidir = 0.069`) matches manifold Laplace to **`TV = 0.050`**, giving max-energy `CC` a `2.41×` entropic boost (`34.2%` vs Laplace `37.0%`), above `DD`/`DC` and below only minimum `CD` (`48.3%`) | Energy-only does not match (`TV = 0.200`); budget-matched `PT-RW-MCMC` `2/4`, `L-BFGS-B` `4/4` (`45%` fail) | `docs/asymmetric_kresling.json` |
| **Kresling Free-Energy Programming** | Separate validation run `P_col: 0.655 → 0.824 ± 0.017` (target `0.80`) | `min_d = 0.0711`, no crossed panels | `exports/phase5_results.json` |
| **Kresling IFT at `0.3 mm`** | Without contact panels cross; scored in the cardstock model that design has `ΔU = 21.0` and stroke `0.660`, the contact-aware one `ΔU = -0.010` and stroke `0.747`. Both states of both designs are stable. The `-0.010` is a best case that needs panels to fold flat at the creases. Snap barriers `162` vs. `71`, diagonal stretch `12%` vs. `8%` | IFT vs. FD `max_err = 1.126e-08` | `exports/phase5_results.json` |
| **60-DOF Stent IFT at `0.3 mm`** | Both designs close by at most `48%` of outer area in the `0.3 mm` model. The design made without contact needs `2.3×` the squared actuation, and its own `73%` is not physical because panels cross in `7 of 26` states on its path. | IFT vs. FD `max_err = 2.036e-10` | `exports/stent_design_results.json` |
| **Quadratic Penalty vs. IPC** | At `0.3 mm` all four quadratic penalties give designs as good as the IPC barrier (losses differ by at most 0.004 for the Kresling and less than 0.001 for the stent, also at `0.25`, `0.4` and `0.5 mm`). In sampling, only the softest one (`κ = 2,500`) let panels touch or cross, in `134` of `14,400` states. | `check_grads` rel err `2.93e-9` (`float64`) | `exports/contact_baseline_comparison.json` |
| **IPC Dry Coulomb Friction Hysteresis** | Smooth `C¹` IPC friction on 24-DOF Kresling: `mu=0` gives `W_diss = 0.0000` (conservative); `mu=0.35` gives `W_diss = 23.89` (`peak_load = 658.52`, `peak_unload = 238.39`) | `check_grads` passed across stick/slip; `max\|c\| = 2.00e-15` | `exports/advanced_physics_results.json` |
| **60-DOF Thermal Stent (simplified NiTi law, thick panels)** | Coupled 2-temperature KKT-IFT (`20°C → 37°C`): `R_max(37°C) = 1.3942` (**`+56.0%`** outer cross-section), `min_d = 0.2462` across all 18 temperatures | IFT vs. FD `max_err = 1.860e-10`; `max\|c\| = 2.42e-12` | `exports/advanced_physics_results.json` |
| **36-DOF `S=2` Sequential Mechanical Logic** | Multi-equilibrium + saddle-barrier KKT-IFT: `DD → CD` (`F_c1 = 0.363`), `CD → CC` (`F_c2 = 2.795`), `DC` suppressed `+0.684` & aligned kinetic barriers **`7.72 < 11.72`** (upper bounds; `1.5×` lower for the top story, which `CD` collapses) | IFT vs. FD `max_err = 4.274e-09`; `max\|c\| = 2.34e-13` | `exports/advanced_physics_results.json` |

---

## Part VII — Complete Reproducibility Command Playbook

Run every command from the repository root:

```bash
# 1. Run all 43 automated mathematical & integration tests (Phases 0-5 + all extensions)
.venv/bin/pytest -v -s

# 2. Run converged Phase 4 scaling (12 -> 243 DOFs) and S=1, S=2 9-method branch coverage
PYTHONPATH=src .venv/bin/python -u -m manifold_chmc.eval.benchmarks --mode all --out-json my_benchmarks.json  # must be a new file

# 2a. Long 363/507-DOF convergence runs: see the usage notes at the top of src/manifold_chmc/eval/high_dof_runs.py
# 2b. Budget-matched S=2, S=3 and asymmetric tower reruns: see the usage notes at the top of src/manifold_chmc/eval/tower_reruns.py
# 2c. 4-story 16-branch run: see the usage notes at the top of src/manifold_chmc/eval/kresling_s4.py

# 3. Run converged penalty-matched RW-MCMC collapse sweep (k_pen = 1e4 -> 1e10)
PYTHONPATH=src .venv/bin/python -u -m manifold_chmc.eval.benchmarks --mode penalty --out-json my_penalty_sweep.json

# 4. Run Phase 5 Kresling FE + Kresling IFT + 60-DOF Stent IFT for 0.3 mm cardstock & export all files
PYTHONPATH=src .venv/bin/python -u -m manifold_chmc.design.inverse --out-dir exports --seed 0

# 4a. Compare contact models (none, quadratic penalties, IPC) on the cardstock designs
PYTHONPATH=src .venv/bin/python -u -m manifold_chmc.eval.contact_baselines --out exports/contact_baseline_comparison.json

# 5. Regenerate all 7 publication figures (300 DPI PNG + vector SVG)
PYTHONPATH=src .venv/bin/python -u -m manifold_chmc.eval.figures --out-dir exports/figures

# 6. Regenerate print pack, 16-slide HTML deck, Overleaf zip & styled HTML paper preview (--poster also rebuilds the poster)
PYTHONPATH=src .venv/bin/python -u -m manifold_chmc.eval.deliverables --repo-root .
```

---

## Part VIII — Further Tasks & Future Research Roadmap

The computational part is complete; the physical fold test is not. Below is the structured roadmap of **all meaningful next tasks**, ordered from immediate physical/presentation impact to advanced follow-on research:

### Track 1 — Immediate Physical Verification (<\$1 Cardstock Build & Metrology)
- **Print & Cut:** Print [`exports/cardstock_print_pack.pdf`](../exports/cardstock_print_pack.pdf) (8-page true 1:1 mm US Letter landscape PDF with 50/100 mm rulers & blind Specimen A/B labels; the key is on the last page) or individual `.svg` templates at **100% / Actual Size** on 200–300 gsm cardstock (~0.25–0.35 mm thickness), verifying the printed calibration ruler with a physical ruler.
- **Score & Assemble:** Score blue dashed creases on the printed exterior, green dash-dot creases on the reverse interior, roll cylindrical templates, and bond glue tabs with PVA craft glue.
- **Measure & Document:** Record deployed vs. collapsed heights ($h_{\mathrm{dep}}, h_{\mathrm{col}}$), crimped vs. deployed stent outer diameters, and side-by-side photos/videos of Specimen A vs. Specimen B inside [`docs/physical_fold_test_checklist.md`](physical_fold_test_checklist.md), then add a **Tabletop Experimental Validation** photo grid to [`docs/paper.md`](paper.md) and [`docs/paper.tex`](paper.tex).
- **Optional 3D-Printed Rigid Comparison:** Slice any of the 9 watertight `.stl` meshes in `exports/` (e.g. `stent_ift_finite.stl` vs. `stent_ift_zero.stl`, `kresling_finite_collapsed.stl` vs. `kresling_zero_collapsed.stl`) on a desktop FDM/SLA printer.

### Track 2 — Manuscript PDF Compilation & Presentation Assets (Ready to Use!)
- **Overleaf 1-Click PDF:** Upload [`exports/paper_overleaf.zip`](../exports/paper_overleaf.zip) directly to Overleaf (`main.tex` + `figures/fig1..fig7.png`); the author block already has your name and school, or open [`exports/paper_preview.html`](../exports/paper_preview.html) locally in any browser (`Cmd+P -> Save as PDF`).
- **Slides & Poster:** Open [`exports/presentation_deck.html`](../exports/presentation_deck.html) (offline 16-slide HTML5 deck with keyboard nav & print-to-PDF) and send [`exports/poster_48x36.pdf`](../exports/poster_48x36.pdf) (48"×36" ISEF tri-fold poster) directly to a print shop.

### Track 3 — GPU Scaling Sweeps via Free Google Colab
- Upload the local folder to Google Colab (T4/L4 GPU) and run [`notebooks/manifold_chmc_colab.ipynb`](../notebooks/manifold_chmc_colab.ipynb) to push:
  - **Long `1,083`-DOF run (`miura_9x9`)**: done (`R-hat = 1.004`), partly on a free Colab T4 and partly on CPU. The full run needs about `4.5` hours on a T4, which is more than the free limit gave us. The `867`-DOF sheet (`miura_8x8`) still has no long run.
  - **4-story Kresling tower (`S = 4`, `60` DOFs, `2^4 = 16` disconnected topological branches)** with `PT-CHMC (DEO, K = 14)`: done on CPU (`16/16` branches, `R-hat = 1.020`), so the GPU cell is an optional repeat.

### Track 4 — Next-Generation Linear Algebra (`2,000–10,000+` DOFs)
- Analytical sparse bar-gauge Gram assembly + Reverse Cuthill–McKee (RCM) pure-JAX banded $O(M b^2)$ Cholesky is **already implemented and timed up to `1,083` DOFs** (`miura_9x9`, `1,014` constraints, `bw = 60`, `734,761` pairs pruned `23.4×` in `123.1s`, `1.29×` faster than dense Cholesky, `|c| = 1.98e-11`, no touching panels).
- **Next Upgrade Past `2,000+` DOFs:** Extend sparse analytical Gram assembly to arbitrary Eckart-frame cylindrical gauges and explore multigrid or domain-decomposition preconditioned Conjugate Gradients (`jax.scipy.sparse.linalg.cg`) to break below $O(M b^2)$ for ultra-fine 3D shells!

### Track 5 — Richer Constitutive Mechanics & Realistic Materials
- **Already Completed (`exports/advanced_physics_results.json`, Figure 7):** Smooth IPC dry Coulomb panel friction hysteresis (`W_diss = 23.89` at `mu = 0.35`, `0.00` at `mu = 0`) and 60-DOF thermally actuated stent with a simplified NiTi stiffness law (`20°C → 37°C`, `+56.0%` outer cross-section, IFT `1.86e-10`).
- **Remaining Frontier — Panel Stretch Limit:** Both Kresling designs need `8–12%` diagonal stretch to snap, more than cardstock usually gives. Add a stretch limit to the design objective, or use a thicker, softer sheet.
- **Remaining Frontier — Crease Plasticity & Fatigue:** Model permanent crease rest-angle drift and visco-plastic hysteresis in cardstock/polymers under cyclic snapping.

### Track 6 — Multi-Story Metamaterial Logic, Waveguides & Multi-Ring Stents
- **Already Completed (`S = 2` Sequential Logic):** 36-DOF `S = 2` multi-equilibrium + saddle-barrier KKT-IFT (`DD → CD` at `F_c1 = 0.363`, `CD → CC` at `F_c2 = 2.795`, `DC` suppressed `+0.684`, aligned kinetic barriers `7.72 < 11.72`).
- **Next Extensions:** Scale sequential logic optimization to `S = 3, 4` Kresling mechanical-memory waveguides (`DDD → CDD → CCD → CCC`) and multi-ring `n_axial = 2, 3` waterbomb stents with flared vessel-anchoring profiles.

### Track 7 — Optional Archival / Release Checklist (Only When User Decides)
- Set explicit git identity (`git config user.name` / `user.email`) if publishing later.
- Add an open-source license (`MIT` or `Apache-2.0`), verify clean install inside a fresh venv (`pip install -e ".[full]"`), and optionally add a CI workflow running `pytest` on every commit.
