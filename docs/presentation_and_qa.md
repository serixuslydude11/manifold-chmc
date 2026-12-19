# Presentation Deck Blueprint, Poster Layout & Judge Q&A Defense Guide

**Project Title:** *Differentiable Inverse Design of Finite-Thickness Multi-Stable Mechanical Metamaterials via Symplectic Constrained Hamiltonian Monte Carlo (`RATTLE-CHMC`)*  
**Core Rule:** **Never** frame this project as "faster MCMC for origami." Always lead with the **four-part physics & applied-math breakthrough**: curved constraint manifolds, finite-thickness panel contact, symplectic `PT-CHMC` across snapping bifurcations, and accept/reject-free differentiable inverse design verified on <\$1 cardstock.

---

## 1. Elevator Pitches

### 30-Second Hook (Opening a Judge Conversation)
> "Origami metamaterials—like snap-through Kresling towers and deployable medical stents—promise flat-sheet robotics and implants, but existing simulators fail in three ways: random-walk MCMC freezes on their curved constraint manifolds, zero-thickness kinematic models create inside-out designs that jam when built, and gradient optimizers get trapped in a single stable state. I built `manifold-chmc`, a pure-JAX physics and inverse-design engine that samples directly on the curved constraint manifold with smooth finite-thickness panel contact, discovers 100% of multi-stable snapping states up to 8-branch towers, and differentiates through constrained equilibria to optimize physically realizable metamaterials and stents—verified on \$1 cardstock."

### 3-Minute Structured Walkthrough
1. **The 3 Failure Modes (30s):** Point to [Figure 1](../exports/figures/fig1_scaling_and_penalty_collapse.png) (penalty collapse `21,454×`) and the zero-thickness Kresling cardstock model (which flips inside-out and jams).
2. **Exact Manifold & Finite-Thickness Physics (45s):** Explain `N5B8` bar–hinge elasticity + smooth $C^2$ VF/EE IPC log-barriers (zero self-intersection, exact `float64` gradients) + symplectic `RATTLE-CHMC` with FSAL-Cholesky chord-Newton `SHAKE` and exact Verlet spatial-hash culling (`507` DOFs in `61.5s`, `max|c| = 5.2e-11`, `0` collisions).
3. **Crossing Snapping Bifurcations (45s):** Show [Figure 2](../exports/figures/fig2_branch_discovery.png) & [Figure 5B](../exports/figures/fig5_verlet_scaling_and_s3_tower.png)—only `PT-CHMC (DEO)` finds `100%` of multi-stable states across 1-story (`2/2`), 2-story (`4/4`), and 3-story (`8/8`) Kresling towers, while all 4 baselines stay trapped at `1/2`, `1/4`, and `1/8`.
4. **Accept/Reject-Free Inverse Design + Stent + Cardstock Proof (60s):** Show [Figure 3](../exports/figures/fig3_inverse_design_thickness.png) & [Figure 4](../exports/figures/fig4_crease_patterns.png)—exact thermodynamic free-energy gradients (`P_col: 0.618 → 0.852`) and exact KKT-IFT adjoints (`max_err = 2.04e-10` on the 60-DOF waterbomb stent). Zero-thickness crushes both Kresling (`+174.5°`, `d = 0.0013`) and stent (`+151.9°`, `d = 0.0000`) inside-out; finite-thickness IPC+IFT produces a cleanly snapping Kresling (`d = 0.1324`) and a stent with `35.8%` area compaction (`d = 0.2462`, `|c| <= 4.9e-14`).

---

## 2. 12-Slide Presentation Deck Blueprint

| Slide | Title | Core Visual / Asset | Key Talking Point (1-Line Takeaway) |
| :---: | :--- | :--- | :--- |
| **1** | Title & Mission | 3D stent + Kresling render (`exports/*.html` screenshot) | Differentiable inverse design of finite-thickness multi-stable metamaterials on curved manifolds (`\$0`, `float64` JAX). |
| **2** | Why Existing Origami Simulators Fail | 3-box failure diagram: Manifold Collapse · Zero-Thickness Jamming · Basin Trapping | Plain penalty RW-MCMC freezes; zero-thickness models invert panels; local optimizers miss disconnected snapping states. |
| **3** | Differentiable Finite-Thickness Physics | Equations for `N5B8` + $C^2$ IPC VF/EE barrier & $C^1$ mollifier | Exact 7-region VF (`9.0e-13`) & 9-region EE (`2.7e-15`) distances; passes `float64 check_grads` up to `96` DOFs. |
| **4** | Symplectic `RATTLE-CHMC` on $T^*\mathcal{M}$ | Tangent-bundle projection schematic + ellipse Hausdorff check | Integrates $H_\beta = \beta U + \frac{1}{2}\|p\|^2$ on $T^*\mathcal{M}$ with Lelièvre–Rousset–Stoltz reversibility; recovers exact Hausdorff measure (`1.568` vs `1.559`, not `2.000`). |
| **5** | Penalty Collapse Proof (`21,454×`) | [Fig. 1](../exports/figures/fig1_scaling_and_penalty_collapse.png) | Tightening $k_{\mathrm{pen}} \to 10^{10}$ freezes `RW-MCMC` as $O(k_{\mathrm{pen}}^{-1/2})$ while remaining $3.6\times 10^6\times$ looser than `RATTLE-CHMC`. |
| **6** | Exact Acceleration to `507` DOFs on CPU | [Fig. 5A](../exports/figures/fig5_verlet_scaling_and_s3_tower.png) | FSAL-Cholesky chord-Newton `SHAKE` + $O(N)$ spatial-hash Verlet culling (`6.6×` pair prune) runs `507` DOFs (`149k` pairs) in `61.5s`, `max\|c\| = 5.2e-11`, `0` hits. |
| **7** | Jumping Snapping Bifurcations (`PT-CHMC`) | [Fig. 2](../exports/figures/fig2_branch_discovery.png) + [Fig. 5B](../exports/figures/fig5_verlet_scaling_and_s3_tower.png) | Non-reversible DEO parallel tempering discovers `2/2` (`S=1`), `4/4` (`S=2`), and **`8/8` (`S=3`)** branches (`100%`) vs. `50% / 25% / 12.5%` for every baseline. |
| **8** | Accept/Reject-Free Inverse Design Math | Two-column equation card: Free-Energy Grad vs. KKT-IFT Adjoint | Never differentiates MH accept/reject: $\nabla_\theta F_k = \mathbb{E}_k[\nabla_\theta U]$ + 1-solve KKT-IFT adjoint verified to `1.13e-8` (Kresling) & `2.04e-10` (stent). |
| **9** | Programming Multi-Stable Energy Landscapes | [Fig. 3A & 3B](../exports/figures/fig3_inverse_design_thickness.png) | Kresling `P_col: 0.618 → 0.852` (target `0.80`); zero-thickness IFT inverts (`+174.5°`, `d=0.0013`) vs. finite-thickness clean snap (`-168.0°`, `d=0.1324`). |
| **10** | 60-DOF Deployable Waterbomb Stent Design | [Fig. 3C](../exports/figures/fig3_inverse_design_thickness.png) + live [stent_ift_deployment.html](../exports/stent_ift_deployment.html) | Zero-thickness crushes through axis (`d=0.0000`, `+151.9°`); IPC+IFT crimps `-35.8%` outer area smoothly (`d=0.2462`, `\|c\| ≤ 4.9e-14`). |
| **11** | Sub-\$1 Cardstock Fabrication & Verification | [Fig. 4](../exports/figures/fig4_crease_patterns.png) + physical cardstock models on table | Exact isometric unfolding (`err ≤ 1.3e-15`), 9 watertight `.stl` meshes, side-by-side jamming vs. clean snapping demo. |
| **12** | Limitations, Verification & Future Work | `32/32` test matrix + sparse/GPU/friction roadmap | Honest $O(M^3)$ dense Gram boundary at `1,000+` DOFs; direct roadmap to matrix-free CG, dry friction, and nitinol stents. |

---

## 3. Tri-Fold Poster Layout (48" × 36" Standard ISEF Board)

- **Top Header Banner (Full 48" width):** Title + Subtitle + 4 Metric Callout Badges:
  - `max |c(q)| <= 1.8e-15` (`13` orders tighter) · `21,454×` penalty collapse proved · `100%` branch discovery (`8/8` 3-story tower) · `35.8%` collision-free stent compaction (`IFT err = 2.0e-10`).
- **Left Panel (12" — Problem & Mathematical Formulation):**
  - *1. Motivation & Gap:* Curved constraint manifolds, zero-thickness jamming, disconnected snapping basins.
  - *2. Differentiable Physics (`N5B8` + $C^2$ IPC VF/EE):* Compact equations + `check_grads` table (`9.0e-13` VF, `2.7e-15` EE).
  - *3. Symplectic `RATTLE-CHMC` + `PT-CHMC (DEO)`:* Cotangent bundle $T^*\mathcal{M}$, FSAL-Cholesky chord-Newton SHAKE, Verlet skin exactness proof.
- **Center Panel (24" — Core Quantitative Proofs & Visual Centerpiece):**
  - *Top:* [Figure 1](../exports/figures/fig1_scaling_and_penalty_collapse.png) (Scaling `12→243` DOFs + `21,454×` Penalty Collapse) + [Figure 5A](../exports/figures/fig5_verlet_scaling_and_s3_tower.png) (Verlet Speedup to `507` DOFs).
  - *Middle:* [Figure 2](../exports/figures/fig2_branch_discovery.png) + [Figure 5B](../exports/figures/fig5_verlet_scaling_and_s3_tower.png) (`100%` Branch Discovery across `S=1, 2, 3`).
  - *Bottom:* [Figure 3](../exports/figures/fig3_inverse_design_thickness.png) (Free-Energy Programming + Zero vs. Finite Thickness Kresling & 60-DOF Stent).
- **Right Panel (12" — Inverse Design, Fabrication & Conclusions):**
  - *4. Accept/Reject-Free Inverse Design:* Free-energy KL gradient + KKT-IFT adjoint equations & FD error verification.
  - *5. Sub-\$1 Physical Cardstock Verification:* [Figure 4](../exports/figures/fig4_crease_patterns.png) + photos of folded zero- vs. finite-thickness models (with physical prototypes sitting directly on the display table!).
  - *6. Limitations, Reproducibility & References:* `32/32` automated `pytest` checks, `$0` budget, key citations.

---

## 4. Live Laptop + Tabletop Demo Script (2 Minutes)

1. Open [kresling_pt_snapping.html](../exports/kresling_pt_snapping.html) → hit **Play** to show `PT-CHMC` jumping cleanly between deployed and collapsed basins without self-intersection.
2. Open [stent_ift_deployment.html](../exports/stent_ift_deployment.html) → drag slider from `deployed` → `crimped` showing the 60-DOF waterbomb stent arresting cleanly against its finite wall thickness.
3. Hand the judge the two folded cardstock Kresling cells (`kresling_zero_thickness.svg` vs. `kresling_finite_thickness.svg`) and let them compress both by hand to physically feel jamming vs. clean bistable snapping.

---

## 5. 15 Toughest Judge & Thesis Defense Q&A

1. **Q: Didn't a previous ISEF project already apply MCMC to origami?**  
   *A:* Yes—ambient random-walk MCMC on zero-thickness linkages. Our work attacks the three unsolved physics and math failures beyond that: (1) ambient penalty RW-MCMC collapses by **`21,454×`** as constraints tighten ([Fig. 1B](../exports/figures/fig1_scaling_and_penalty_collapse.png)), which we solve with symplectic `RATTLE-CHMC` on $T^*\mathcal{M}$; (2) zero-thickness kinematics produce inside-out self-intersecting optima (`+174.5°` Kresling, `+151.9°` stent), which we eliminate with $C^2$ VF/EE IPC barriers; and (3) we turn sampling into **differentiable inverse design** via exact free-energy gradients and KKT-IFT adjoints verified on cardstock.

2. **Q: Why not just increase the quadratic penalty stiffness $k_{\mathrm{pen}}$ in plain RW-MCMC?**  
   *A:* We tested that exact hypothesis ([penalty_sweep.json](penalty_sweep.json)). Raising $k_{\mathrm{pen}}$ from $10^4$ to $10^{10}$ shrinks the tuned step size strictly as $O(k_{\mathrm{pen}}^{-1/2})$ from `3.34e-3` to `3.40e-6`, collapsing folding exploration by **`21,454×`** (completely frozen at $q_0$), while its drift (`3.57e-5`) is still **`3.6 × 10⁶×`** worse than `RATTLE-CHMC`'s `1.00e-11`.

3. **Q: Wait—in your Phase 4 scaling table, why did `RW-MCMC` show a higher raw `ESS/s` than `RATTLE-CHMC` at 243 DOFs?**  
   *A:* Great catch—and we highlight this honestly in the paper! At `k_pen = 1e4`, `RW-MCMC` violates bar lengths by `2.7–3.9%` (sampling the wrong off-manifold distribution) and sits unmixed at the `M = 8` chain-count ESS floor (`ESS ≈ 6–8, R-hat = 1.84–2.55`, barely leaving `q0`). Once you match manifold accuracy via `k_pen`, `RW-MCMC` freezes completely. Meanwhile, our new Verlet + chord-Newton `RATTLE-CHMC` cut `243`-DOF runtime `4.9×` (`103.6s → 21.2s`) and unlocked `507` DOFs in `61.5s`.

4. **Q: How do you guarantee `RATTLE-CHMC` samples the true Hausdorff surface measure $\sigma_{\mathcal{M}}$ without curvature bias?**  
   *A:* By theorem (Lelièvre, Rousset & Stoltz, 2019), `RATTLE` preserves the symplectic 2-form on the cotangent bundle $T^*\mathcal{M}$, so its marginal over isotropic projected tangent momenta $p \sim \Pi_{T_q\mathcal{M}}\mathcal{N}(0, I)$ is **exact** with respect to Hausdorff measure $\sigma_{\mathcal{M}}$—provided we enforce the forward-backward reversibility check on both $q$ and $p$ to handle finite Newton tolerances. We verified this quantitatively on an anisotropic ellipse ($a=2.0, b=0.7, U \equiv 0$): `RATTLE-CHMC` gives $\mathbb{E}[x^2] = 1.5683$ matching exact arc-length quadrature `1.5589` (and rejecting angle-uniform `2.0000`).

5. **Q: Doesn't your Verlet broad-phase contact pruning introduce approximation error or break MCMC detailed balance?**  
   *A:* **Zero approximation and zero bias.** By the triangle inequality, if every pair with AABB separation $\le \hat{d} + \mathrm{skin}$ around the chunk's bounding envelope is included, then whenever every intermediate leapfrog and reversed-trajectory state stays within $\Delta_{\max} < \mathrm{skin}/2$ of that envelope, every excluded pair has exact distance $> \hat{d}$—so its IPC energy and gradient are **identically `0.0`**. We monitor $\Delta_{\max}$ at **every single intermediate leapfrog step**; if $2\Delta_{\max} \ge \mathrm{skin}$, we widen `skin` and replay the exact chunk with the identical PRNG key. Thus every trajectory sees the exact all-pairs Hamiltonian.

6. **Q: Does replacing full-Newton `SHAKE` with FSAL-Cholesky chord-Newton break symplecticity or reversibility?**  
   *A:* No. Symplecticity and time-reversibility of `RATTLE` depend only on solving the nonlinear equation $c(q_{\mathrm{trial}} - \Delta t\,J(q_0)^\top \lambda) = 0$ to tolerance, not on which root-finding iteration converges to $\lambda$. Reusing the already-computed Cholesky factor $L_0$ of $J_0 J_0^\top$ reduces each `SHAKE` iteration from $O(M^3)$ LU + Jacobian re-evaluation to $O(M^2)$ triangular back-substitution, with an automatic 4-step full-Newton fallback if chord-Newton ever stalls.

7. **Q: Why use non-reversible DEO parallel tempering instead of standard reversible swaps?**  
   *A:* Reversible random-pair swaps diffuse diffusively across temperatures ($O(K^2)$ round-trip scaling). Deterministic Even–Odd (DEO, Syed et al. 2022) creates ballistic temperature transport ($O(K)$ scaling), yielding flat `52–64%` swap ladders and `123` (`S=1`), `90` (`S=2`), and `66` (`S=3`) full cold-to-hot-to-cold round trips that populate 100% of branches (`2/2`, `4/4`, `8/8`).

8. **Q: Why did you need $\kappa \sim O(1/\hat{d}^2)$ in parallel tempering?**  
   *A:* Because the IPC barrier peak scales as $b(d) = -\kappa(d-\hat{d})^2\ln(d/\hat{d}) \propto \kappa \hat{d}^2$. At small $\hat{d} = 0.08$ and hot replica $\beta_0 = 0.15$, small $\kappa = 20$ gives only $\beta_0 \kappa \hat{d}^2 \approx 0.02$, letting hot replicas press panels to `4.5e-4`. Scaling $\kappa = 2500$ per Li et al. (2020) keeps `min_d >= 0.0191` even on the hottest replica and `0.0894` on the cold replica.

9. **Q: Why can't you just differentiate through `run_parallel_tempering_chmc` with `jax.grad` to optimize design parameters?**  
   *A:* Metropolis–Hastings accept/reject uses a discontinuous indicator $\mathbf{1}_{u < e^{-\Delta H}}$ whose derivative is zero almost everywhere and undefined at the jump—producing completely wrong gradients. Instead, we use the exact analytical identity $\nabla_\theta F_k(\theta) = \mathbb{E}_{\pi_\theta^{(k)}}[\nabla_\theta U_\theta(q)]$ (which only differentiates the smooth energy $U_\theta$ at sampled states) and the exact KKT Implicit Function Theorem adjoint at converged equilibria.

10. **Q: How did you verify your KKT-IFT adjoint when $\theta$ enters BOTH the energy $U$ AND the holonomic constraint $c(q, \theta)$?**  
    *A:* Against central finite differences in `float64` (re-solving the KKT equilibrium at $\theta \pm \varepsilon e_j$): we achieved `rtol < 1e-6` on an analytical ellipse, **`max_err = 1.126e-8`** on the 24-DOF Kresling cell (where $\theta_0 = \Delta L_{\mathrm{vert}}$ explicitly changes $c(q,\theta)$ while active VF/EE IPC is differentiated), and **`max_err = 2.036e-10`** on the 60-DOF waterbomb stent!

11. **Q: What is the Maratos safeguard in your KKT solver, and why did you need it?**  
    *A:* Near a curved constraint manifold solution, a pure $L_1$ merit-function line search can reject a quadratically convergent full Newton step because stepping tangentially momentarily increases $\|c(q)\|_1$ at $O(\|\Delta q\|^2)$—the classic Maratos effect. Allowing a full Newton step whenever $\max(\|\nabla_q\mathcal{L}_{\mathrm{Lag}}\|_\infty, \|c\|_\infty)$ strictly contracts by $0.8\times$ restored quadratic convergence to $10^{-12}\text{–}10^{-16}$.

12. **Q: How did you avoid warm-start bias during free-energy occupancy optimization?**  
    *A:* Initializing all PT chains inside one basin creates finite-sample hysteresis that biases $p_{\mathrm{col}}$ estimates. During outer `optax` iterations we use balanced split-basin initialization (half deployed, half collapsed), then run a completely independent final validation initialized **100% in the deployed state**, confirming $P_{\mathrm{col}}: 0.618 \to 0.852$ (target `0.80`).

13. **Q: What exactly happens physically in the zero-thickness Kresling and stent failures?**  
    *A:* In both structures, maximizing stroke or minimizing radius with $\kappa = 0$ pushes vertical fold creases straight through $-180^\circ$ (zero separation: $d = 0.0013$ on Kresling, $d = 0.0000$ on the stent) onto an inverted inside-out branch ($+174.5^\circ$ and $+151.9^\circ$). Because real cardstock or metal foil cannot pass through itself, the zero-thickness optimum physically locks and buckles before reaching its simulated state.

14. **Q: How do you handle rigid-body motions on the cylindrical waterbomb stent without breaking 4-fold symmetry?**  
    *A:* Instead of pinning an asymmetric corner triangle, we impose the **6 symmetric Eckart-frame gauge constraints**: zero net center-of-mass translation $\frac{1}{N}\sum(q_i - q_i^{\mathrm{ref}}) = 0$ and zero net linearized rotation $\frac{1}{N}\sum(q_i^{\mathrm{ref}} - \bar{q}^{\mathrm{ref}})\times(q_i - q_i^{\mathrm{ref}}) = 0$. Combined with the 44 rigid bars, this gives a perfectly symmetric, well-conditioned 50-constraint manifold (`min_sv = 0.2236`).

15. **Q: What are the biggest honest limitations of `manifold-chmc` right now?**  
    *A:* Three clear ones: (1) For `1,000+` DOFs, our dense $O(M^3)$ `cho_factor(J J^T)` Gram solve will eventually dominate even after broad-phase contact pruning—replacing it with sparse/banded Cholesky or preconditioned matrix-free CG is the next algorithmic step; (2) our physics omits dry panel friction and plastic crease fatigue/hysteresis; and (3) cardstock physical testing is scripted and pattern-ready, awaiting tabletop build measurements to complete experimental-vs-simulation comparison.
