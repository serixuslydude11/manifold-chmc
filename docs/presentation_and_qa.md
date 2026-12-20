# Presentation Deck Blueprint, Poster Layout & Judge Q&A Defense Guide

**Project Title:** *Differentiable Inverse Design of Finite-Thickness Multi-Stable Mechanical Metamaterials via Symplectic Constrained Hamiltonian Monte Carlo (`RATTLE-CHMC`)*  
**Core Rule:** **Never** frame this project as "faster MCMC for origami." Always lead with the **four-part physics & applied-math breakthrough**: curved constraint manifolds, finite-thickness panel contact, symplectic `PT-CHMC` across snapping bifurcations, and accept/reject-free differentiable inverse design with printable <\$1 cardstock test patterns (note: physical fold tests are scripted in [physical_fold_test_checklist.md](physical_fold_test_checklist.md) and not yet performed).

---

## 1. Elevator Pitches

### 30-Second Hook (Opening a Judge Conversation)
> "Origami metamaterials—like snap-through Kresling towers and deployable medical stents—promise flat-sheet robotics and implants, but existing simulators fail in three ways: random-walk MCMC freezes on their curved constraint manifolds, zero-thickness kinematic models create inside-out designs that degrade or jam in real thick sheets, and gradient optimizers or even tempered random-walk samplers struggle to map disconnected snapping states. I built `manifold-chmc`, a pure-JAX physics and inverse-design engine that samples directly on the curved constraint manifold with smooth finite-thickness panel contact (`R-hat <= 1.017`, `50–584×` faster physical exploration than RW-MCMC), discovers 100% of multi-stable snapping states up to 8-branch towers, and differentiates through constrained equilibria to optimize physically realizable metamaterials and stents with ready-to-fold <\$1 cardstock patterns."

### 3-Minute Structured Walkthrough
1. **The 3 Failure Modes (30s):** Point to [Figure 1](../exports/figures/fig1_scaling_and_penalty_collapse.png) (converged penalty collapse: `15,778×` smaller spread and `8.1 × 10⁷×` lower `ESJD/s`) and the zero-thickness Kresling / stent failures under real thick-panel physics.
2. **Exact Manifold & Finite-Thickness Physics (45s):** Explain `N5B8` bar–hinge elasticity + smooth $C^2$ VF/EE IPC log-barriers (plus head-to-head quadratic penalty comparison in [Figure 6B](../exports/figures/fig6_extensions_validation.png)) + symplectic `RATTLE-CHMC` with FSAL-Cholesky chord-Newton `SHAKE`, exact Verlet spatial-hash culling, and analytical sparse Gram + RCM-banded `O(M b²)` Cholesky (`R-hat = 1.003–1.017` from `12 → 243` DOFs; breaks past **`1,083` DOFs / `734,761` pairs** in `146.0s`, `max|c| = 1.45e-11`, `0` hits in [Figure 6C](../exports/figures/fig6_extensions_validation.png)).
3. **Crossing Snapping Bifurcations & Entropic Stabilization (45s):** Show [Figure 2](../exports/figures/fig2_branch_discovery.png), [Figure 5B](../exports/figures/fig5_verlet_scaling_and_s3_tower.png), & [Figure 6A](../exports/figures/fig6_extensions_validation.png)—`PT-CHMC (DEO)` visits `100%` of states across 1-, 2-, and 3-story towers (`2/2`, `4/4`, `8/8` with **`279` round trips / `5,120` samples**), and on an **asymmetric coupled 2-story tower** (`R-hat = 1.036 / 1.089`) matches curved-manifold Laplace free energy (`TV = 0.070`), showing a `~2.6×` entropic boost on highest-energy `CC` that overtakes `DD`/`DC` and rivals minimum `CD`, while `PT-RW-MCMC` (`0–2` RT) traps and global `L-BFGS-B` misses `CD` (`90.6%` fail).
4. **Accept/Reject-Free Inverse Design + Same-Thick-Physics Proof (60s):** Show [Figure 3](../exports/figures/fig3_inverse_design_thickness.png) & [Figure 4](../exports/figures/fig4_crease_patterns.png)—exact thermodynamic free-energy gradients (`P_col: 0.618 → 0.852`) and exact KKT-IFT adjoints (`max_err = 1.13e-8` on Kresling, `2.04e-10` on the 60-DOF stent). Evaluated inside the **exact same thick-panel simulator (`kappa = 500`)**, zero-thickness optima destroy Kresling bistability (`ΔU = +64.6` vs. `-0.11`, `570×` worse balance) and waste `2.04×` stent actuation effort with `4.62×` higher contact stress. Ready-to-print 1:1 calibrated templates are bundled in [`exports/cardstock_print_pack.pdf`](../exports/cardstock_print_pack.pdf).

---

## 2. 16-Slide Presentation Deck Blueprint (13 Main + 3 Q&A in `exports/presentation_deck.html`)

| Slide | Title | Core Visual / Asset | Key Talking Point (1-Line Takeaway) |
| :---: | :--- | :--- | :--- |
| **1** | Title & Mission | 3D stent + Kresling render (`exports/*.html` screenshot) | Differentiable inverse design of finite-thickness multi-stable metamaterials on curved manifolds (`\$0`, `float64` JAX). |
| **2** | Why Existing Origami Simulators Fail | 3-box failure diagram: Manifold Collapse · Zero-Thickness Jamming · Basin Trapping | Plain penalty RW-MCMC freezes; zero-thickness models invert panels; local optimizers & ambient PT miss disconnected states. |
| **3** | Differentiable Finite-Thickness Physics | Equations for `N5B8` + $C^2$ IPC VF/EE barrier & $C^1$ mollifier | Exact 7-region VF (`9.0e-13`) & 9-region EE (`2.7e-15`) distances; passes `float64 check_grads` up to `96` DOFs. |
| **4** | Symplectic `RATTLE-CHMC` on $T^*\mathcal{M}$ | Tangent-bundle projection schematic + ellipse Hausdorff check | Integrates $H_\beta = \beta U + \frac{1}{2}\|p\|^2$ on $T^*\mathcal{M}$ with Lelièvre–Rousset–Stoltz reversibility; recovers exact Hausdorff measure (`1.568` vs `1.559`, not `2.000`). |
| **5** | Converged Scaling & Penalty Collapse (`15,778×`) | [Fig. 1](../exports/figures/fig1_scaling_and_penalty_collapse.png) | `R-hat = 1.003–1.017` across `12 → 243` DOFs; `4.6–15.4×` higher `ESS_ref/s` & `50–584×` higher `ESJD/s`; tightening $k_{\mathrm{pen}} \to 10^{10}$ collapses `RW-MCMC` spread `15,778×` and `ESJD/s` `8.1 × 10⁷×`. |
| **6** | Exact Acceleration to `507` DOFs on CPU | [Fig. 5A](../exports/figures/fig5_verlet_scaling_and_s3_tower.png) | FSAL-Cholesky chord-Newton `SHAKE` + $O(N)$ spatial-hash Verlet culling (`6.6×` pair prune) runs `507` DOFs (`149k` pairs) in `61.5s`, `max\|c\| = 5.2e-11`, `0` hits. |
| **7** | Jumping Snapping Bifurcations (`PT-CHMC`) | [Fig. 2](../exports/figures/fig2_branch_discovery.png) + [Fig. 5B](../exports/figures/fig5_verlet_scaling_and_s3_tower.png) | Non-reversible DEO parallel tempering visits `2/2`, `4/4`, and **`8/8`** branches (`123 / 90 / 72` RT) vs. `PT-RW-MCMC` (`1/2, 1/4, 1/8`, `0` RT) & global `L-BFGS-B R=64` (`2/2, 3/4, 4/8`, `42–52%` fail). |
| **8** | Accept/Reject-Free Inverse Design Math | Two-column equation card: Free-Energy Grad vs. KKT-IFT Adjoint | Never differentiates MH accept/reject: $\nabla_\theta F_k = \mathbb{E}_k[\nabla_\theta U]$ + 1-solve KKT-IFT adjoint verified to `1.13e-8` (Kresling) & `2.04e-10` (stent). |
| **9** | Programming Energy Landscapes & Thick Physics | [Fig. 3A & 3B](../exports/figures/fig3_inverse_design_thickness.png) | Kresling `P_col: 0.618 → 0.852` (target `0.80`); in identical thick physics (`kappa=500`), `theta_zero` suffers `ΔU = +64.6` vs. `theta_IPC` `-0.11` (`570×` tighter balance). |
| **10** | 60-DOF Deployable Waterbomb Stent Design | [Fig. 3C](../exports/figures/fig3_inverse_design_thickness.png) + live [stent_ift_deployment.html](../exports/stent_ift_deployment.html) | IPC+IFT crimps `-35.8%` outer area smoothly (`d=0.2462`, `\|c\| ≤ 4.9e-14`); in identical thick physics, `theta_zero` wastes `2.04×` actuation & causes `4.62×` higher contact stress. |
| **11** | Sub-\$1 Cardstock Fabrication Protocol | [Fig. 4](../exports/figures/fig4_crease_patterns.png) + [physical_fold_test_checklist.md](physical_fold_test_checklist.md) | Exact isometric unfolding (`err ≤ 1.3e-15`), 9 watertight `.stl` meshes, blind tabletop test protocol (predicted jam vs. snap; physical test pending). |
| **12** | Limitations, Verification & Future Work | `42/42` test matrix + GPU/plasticity/metrology roadmap | All major computational caveats resolved (asymmetric entropic stabilization, quadratic contact baseline, `1,083`-DOF RCM-banded Cholesky, IPC dry friction, 60-DOF NiTi thermal stent, kinetic+thermodynamic `S=2` logic); ready-to-present 16-slide HTML deck [`exports/presentation_deck.html`](../exports/presentation_deck.html) & 48"×36" poster [`exports/poster_48x36.pdf`](../exports/poster_48x36.pdf). |

---

## 3. Tri-Fold Poster Layout (48" × 36" Standard ISEF Board)

- **Top Header Banner (Full 48" width):** Title + Subtitle + 4 Metric Callout Badges:
  - `R-hat ≤ 1.017`, `50–584×` faster `ESJD/s` · `15,778×` penalty collapse proved · `100%` branch discovery (`8/8` vs. `1/8` PT-RW & `4/8` L-BFGS-B `R=64`) · `35.8%` collision-free stent compaction (`2.04×` less actuation in thick physics).
- **Left Panel (12" — Problem & Mathematical Formulation):**
  - *1. Motivation & Gap:* Curved constraint manifolds, zero-thickness failure under thick-panel physics, disconnected snapping basins.
  - *2. Differentiable Physics (`N5B8` + $C^2$ IPC VF/EE):* Compact equations + `check_grads` table (`9.0e-13` VF, `2.7e-15` EE).
  - *3. Symplectic `RATTLE-CHMC` + `PT-CHMC (DEO)`:* Cotangent bundle $T^*\mathcal{M}$, FSAL-Cholesky chord-Newton SHAKE, Verlet skin exactness proof.
- **Center Panel (24" — Core Quantitative Proofs & Visual Centerpiece):**
  - *Top:* [Figure 1](../exports/figures/fig1_scaling_and_penalty_collapse.png) (Converged Scaling `12→243` DOFs + `15,778×` Penalty Collapse) + [Figure 5A](../exports/figures/fig5_verlet_scaling_and_s3_tower.png) (Verlet Speedup to `507` DOFs).
  - *Middle:* [Figure 2](../exports/figures/fig2_branch_discovery.png) + [Figure 5B](../exports/figures/fig5_verlet_scaling_and_s3_tower.png) (`100%` Branch Discovery across `S=1, 2, 3` vs. `PT-RW-MCMC` & global `L-BFGS-B`).
  - *Bottom:* [Figure 3](../exports/figures/fig3_inverse_design_thickness.png) (Free-Energy Programming + Same-Thick-Physics Kresling & 60-DOF Stent).
- **Right Panel (12" — Inverse Design, Fabrication & Conclusions):**
  - *4. Accept/Reject-Free Inverse Design:* Free-energy KL gradient + KKT-IFT adjoint equations & FD error verification.
  - *5. Sub-\$1 Cardstock Fabrication Protocol:* [Figure 4](../exports/figures/fig4_crease_patterns.png) + blind test checklist (add tabletop build photos once folded!).
  - *6. Limitations, Reproducibility & References:* `33/33` automated `pytest` checks, `\$0` budget, key citations.

---

## 4. Live Laptop Demo Script (2 Minutes)

1. Open [kresling_pt_snapping.html](../exports/kresling_pt_snapping.html) → hit **Play** to show `PT-CHMC` jumping cleanly between deployed and collapsed basins without self-intersection.
2. Open [stent_ift_deployment.html](../exports/stent_ift_deployment.html) → drag slider from `deployed` → `crimped` showing the 60-DOF waterbomb stent arresting cleanly against its finite wall thickness.
3. Show [Figure 4](../exports/figures/fig4_crease_patterns.png) (and once printed/folded via [physical_fold_test_checklist.md](physical_fold_test_checklist.md), hand the judge the two cardstock Kresling cells to compare predicted jamming vs. snapping firsthand).

---

## 5. 15 Toughest Judge & Thesis Defense Q&A

1. **Q: Didn't a previous ISEF project already apply MCMC to origami?**  
   *A:* Yes—ambient random-walk MCMC on zero-thickness linkages. Our work attacks the three unsolved physics and math failures beyond that: (1) ambient penalty RW-MCMC collapses by **`15,778×`** in spread and **`8.1 × 10⁷×`** in `ESJD/s` as constraints tighten ([Fig. 1B](../exports/figures/fig1_scaling_and_penalty_collapse.png)), which we solve with symplectic `RATTLE-CHMC` on $T^*\mathcal{M}$; (2) zero-thickness optima fail sharply under real thick-panel contact (`570×` worse Kresling well balance, `2.04×` wasted stent actuation), which we solve with $C^2$ VF/EE IPC barriers; and (3) we turn sampling into **differentiable inverse design** via exact free-energy gradients and KKT-IFT adjoints.

2. **Q: Why not just increase the quadratic penalty stiffness $k_{\mathrm{pen}}$ in plain RW-MCMC?**  
   *A:* We tested that exact hypothesis in a converged sweep ([penalty_sweep.json](penalty_sweep.json), `CHMC R-hat = 1.030`). Raising $k_{\mathrm{pen}}$ from $10^4$ to $10^{10}$ shrinks the tuned step size strictly as $O(k_{\mathrm{pen}}^{-1/2})$ from `3.34e-3` to `3.40e-6`, collapsing folding exploration by **`15,778×`** and `ESJD/s` by **`8.11 × 10⁷×`** (completely frozen at $q_0$), while its drift (`4.17e-5`) is still **`4.17 × 10⁶×`** worse than `RATTLE-CHMC`'s `1.00e-11`.

3. **Q: Wait—how do you compare wall-clock sampling speed fairly when `RW-MCMC` is cheaper per step and targets a penalty-relaxed distribution?**  
   *A:* Raw Geyer ESS normalizes against a sampler's *own* empirical variance, so a frozen `RW-MCMC` chain that covers only `0.3–2.2%` of the true folding variance still gets an artificial `O(M)` ESS floor. We therefore measure **both** pooled-bias-corrected `ESS_ref` (scoring recovery of the exact-manifold mean and variance without giving `M` stuck chains `M×` credit) and physical **`ESJD/s`**. With converged `8 × 1000` chains (`R-hat = 1.003–1.017`), `RATTLE-CHMC` beats `RW-MCMC` on **every single size from 12 to 243 DOFs**: `4.6–15.4×` higher `ESS_ref/s` and **`50–584×` higher `ESJD/s`**. Even running `RW-MCMC` `50×` longer at nearly matched wall time on `miura_2x2` (`39.6s` vs. `52.3s`) lifts its `ESS_ref` only to `3.2` vs. `RATTLE-CHMC`'s `2,107`.

4. **Q: Aren't your multi-stable branch baselines set up to lose if they start near the deployed state?**  
   *A:* That's why we added two strong non-strawman baselines: (1) **`PT-RW-MCMC (DEO)`** on the *exact same* temperature ladder with `12` RW steps per swap—even with parallel tempering, ambient penalty RW-MCMC gets **`0` round trips** and stays trapped at `1/2, 1/4, 1/8`; and (2) **global multi-start `L-BFGS-B` (`R = 64, std = 0.8`)**—which genuinely discovers `2/2` (`S=1`), `3/4` (`S=2`), and `4/8` (`S=3`), showing it is NOT hobbled, while exposing a `42–52%` restart failure rate, `10–11%` constraint violations, and inability to supply equilibrium Boltzmann occupancies.

5. **Q: Isn't the zero-thickness self-intersection result true by construction since you turned contact off (`kappa = 0`)?**  
   *A:* Seeing panels cross *during* a `kappa = 0` run only shows that the unconstrained optimum sits in the self-intersecting region. To make the comparison strictly **non-tautological**, we take both optimized parameter vectors (`theta_zero` and `theta_IPC`) and evaluate **both** inside the **exact same real thick-panel simulator (`kappa = 500`)**: on Kresling, `theta_zero` destroys bistability (`ΔU = +64.64` vs. `-0.1134`, `43.5×` higher contact energy, true loss `+2,088` vs. `-0.985`); on the 60-DOF stent, `theta_zero` hits the exact same physical wall radius while wasting **`2.04×` actuation effort** and causing **`4.62×` higher internal contact stress**.

6. **Q: How do you guarantee `RATTLE-CHMC` samples the true Hausdorff surface measure $\sigma_{\mathcal{M}}$ without curvature bias?**  
   *A:* By theorem (Lelièvre, Rousset & Stoltz, 2019), `RATTLE` preserves the symplectic 2-form on $T^*\mathcal{M}$, so its marginal over isotropic projected tangent momenta $p \sim \Pi_{T_q\mathcal{M}}\mathcal{N}(0, I)$ is **exact** with respect to Hausdorff measure $\sigma_{\mathcal{M}}$—provided we enforce the forward-backward reversibility check on both $q$ and $p$ (and state-independent step-size jitter preserves detailed balance). On an anisotropic ellipse ($a=2.0, b=0.7, U \equiv 0$), `RATTLE-CHMC` gives $\mathbb{E}[x^2] = 1.5683$ matching exact arc-length quadrature `1.5589` (rejecting angle-uniform `2.0000`).

7. **Q: Doesn't your Verlet broad-phase contact pruning introduce approximation error or break MCMC detailed balance?**  
   *A:* **Zero approximation and zero bias.** By the triangle inequality, if every pair with AABB separation $\le \hat{d} + \mathrm{skin}$ around the chunk's bounding envelope is included, then whenever every intermediate leapfrog and reversed-trajectory state stays within $\Delta_{\max} < \mathrm{skin}/2$ of that envelope, every excluded pair has exact distance $> \hat{d}$—so its IPC energy and gradient are **identically `0.0`**. We monitor $\Delta_{\max}$ at every single intermediate leapfrog step; if $2\Delta_{\max} \ge \mathrm{skin}$, we widen `skin` and replay the exact chunk with the identical PRNG key.

8. **Q: Does replacing full-Newton `SHAKE` with FSAL-Cholesky chord-Newton break symplecticity or reversibility?**  
   *A:* No. Symplecticity and time-reversibility of `RATTLE` depend only on solving the nonlinear equation $c(q_{\mathrm{trial}} - \Delta t\,J(q_0)^\top \lambda) = 0$ to tolerance, not on which root-finding iteration converges to $\lambda$. Reusing the already-computed Cholesky factor $L_0$ of $J_0 J_0^\top$ reduces each `SHAKE` iteration from $O(M^3)$ LU + Jacobian re-evaluation to $O(M^2)$ triangular back-substitution, with an automatic 4-step full-Newton fallback if chord-Newton ever stalls.

9. **Q: Why use non-reversible DEO parallel tempering instead of standard reversible swaps?**  
   *A:* Reversible random-pair swaps diffuse across temperatures at $O(K^2)$ round-trip scaling. Deterministic Even–Odd (DEO, Syed et al. 2022) creates ballistic transport ($O(K)$ scaling), yielding flat `53–64%` (`S=1, 2`) and `56–60%` (`S=3`) swap ladders and `123`, `90`, and `279` full cold-to-hot-to-cold round trips that visit 100% of branches (`2/2`, `4/4`, `8/8`).

10. **Q: Why did you need $\kappa \sim O(1/\hat{d}^2)$ in parallel tempering?**  
    *A:* Because the IPC barrier peak scales as $b(d) = -\kappa(d-\hat{d})^2\ln(d/\hat{d}) \propto \kappa \hat{d}^2$. At small $\hat{d} = 0.08$ and hot replica $\beta_0 = 0.15$, small $\kappa = 20$ gives only $\beta_0 \kappa \hat{d}^2 \approx 0.02$, letting hot replicas press panels to `4.5e-4`. Scaling $\kappa = 2500$ per Li et al. (2020) keeps panels cleanly separated even on the hottest replica (`min_d >= 0.0191`) and `0.072–0.089` on the cold replica.

11. **Q: Why can't you just differentiate through `run_parallel_tempering_chmc` with `jax.grad` to optimize design parameters?**  
    *A:* Metropolis–Hastings accept/reject uses a discontinuous indicator $\mathbf{1}_{u < e^{-\Delta H}}$ whose derivative is zero almost everywhere and undefined at the jump—producing completely wrong gradients. Instead, we use the exact analytical identity $\nabla_\theta F_k(\theta) = \mathbb{E}_{\pi_\theta^{(k)}}[\nabla_\theta U_\theta(q)]$ (differentiating only the smooth energy $U_\theta$ at sampled states) and the exact KKT Implicit Function Theorem adjoint at converged equilibria.

12. **Q: How did you verify your KKT-IFT adjoint when $\theta$ enters BOTH the energy $U$ AND the holonomic constraint $c(q, \theta)$?**  
    *A:* Against central finite differences in `float64` (re-solving the KKT equilibrium at $\theta \pm \varepsilon e_j$): we achieved `rtol < 1e-6` on an analytical ellipse, **`max_err = 1.126e-8`** on the 24-DOF Kresling cell (where $\theta_0 = \Delta L_{\mathrm{vert}}$ explicitly changes $c(q,\theta)$ while active VF/EE IPC is differentiated), and **`max_err = 2.036e-10`** on the 60-DOF waterbomb stent!

13. **Q: What is the Maratos safeguard in your KKT solver, and why did you need it?**  
    *A:* Near a curved constraint manifold solution, a pure $L_1$ merit-function line search can reject a quadratically convergent full Newton step because stepping tangentially momentarily increases $\|c(q)\|_1$ at $O(\|\Delta q\|^2)$—the classic Maratos effect. Allowing a full Newton step whenever $\max(\|\nabla_q\mathcal{L}_{\mathrm{Lag}}\|_\infty, \|c\|_\infty)$ strictly contracts by $0.8\times$ restored quadratic convergence to $10^{-12}\text{–}10^{-16}$.

14. **Q: How do you handle rigid-body motions on the cylindrical waterbomb stent without breaking 4-fold symmetry?**  
    *A:* Instead of pinning an asymmetric corner triangle, we impose the **6 symmetric Eckart-frame gauge constraints**: zero net center-of-mass translation $\frac{1}{N}\sum(q_i - q_i^{\mathrm{ref}}) = 0$ and zero net linearized rotation $\frac{1}{N}\sum(q_i^{\mathrm{ref}} - \bar{q}^{\mathrm{ref}})\times(q_i - q_i^{\mathrm{ref}}) = 0$. Combined with the 44 rigid bars, this gives a perfectly symmetric, well-conditioned 50-constraint manifold (`min_sv = 0.2236`).

15. **Q: What are the biggest honest limitations of `manifold-chmc` right now?**  
    *A:* We closed our biggest computational caveats—adding an asymmetric coupled 2-story Kresling benchmark (`TV = 0.070` vs. manifold Laplace), a head-to-head $C^1$ quadratic contact sweep, RCM-banded `O(M b²)` Cholesky reaching **`1,083` DOFs**, smooth IPC dry friction hysteresis (`W_diss = 23.89`), a 60-DOF NiTi thermal stent (`20°C → 37°C`, `+56.0%` area), and kinetic+thermodynamic `S = 2` sequential logic (`ΔU_b = 6.79 < 13.61`). Three honest frontiers remain: (1) the cardstock jam-versus-snap prediction has a ready-to-print 1:1 calibrated PDF ([`exports/cardstock_print_pack.pdf`](../exports/cardstock_print_pack.pdf)) and blind checklist ([physical_fold_test_checklist.md](physical_fold_test_checklist.md)) but has not yet been physically measured; (2) full long-chain equilibrium convergence at `1,083` DOFs (`R-hat < 1.05`) and `S = 4` (`16` branches) is scripted for GPU in our upgraded Colab notebook; and (3) cyclic crease plasticity / visco-plastic fatigue remains future work.
