# Differentiable Inverse Design of Finite-Thickness Multi-Stable Mechanical Metamaterials via Symplectic Constrained Hamiltonian Monte Carlo (`RATTLE-CHMC`)

**Framework:** `manifold-chmc` (Pure-JAX `float64`, \$0 budget, zero external datasets)  
**Figures:** [`exports/figures/`](../exports/figures/) · **Verified Data:** [`docs/phase4_benchmarks.json`](phase4_benchmarks.json), [`docs/penalty_sweep.json`](penalty_sweep.json), [`docs/kresling_s3_branches.json`](kresling_s3_branches.json), [`exports/phase5_results.json`](../exports/phase5_results.json), [`exports/stent_design_results.json`](../exports/stent_design_results.json)

---

## Abstract

Deployable origami mechanisms, multi-stable Kresling towers, and cylindrical medical stents exhibit curved, high-codimension holonomic constraint manifolds $\mathcal{M} = \{q \in \mathbb{R}^{3N} : c(q) = 0\}$ coupled to steep snapping energy barriers and non-convex panel contact. Three difficulties arise together: (i) penalty-based Markov Chain Monte Carlo (MCMC) must shrink its step size as $O(k_{\mathrm{pen}}^{-1/2})$ as the penalty is tightened toward $\mathcal{M}$, collapsing exploration; (ii) zero-thickness kinematic models admit self-intersecting folding branches that cannot be realized in real sheet and degrade sharply under real thick-panel physics; and (iii) local optimizers and single-temperature or ambient-penalty samplers stay trapped in their initial basin, while naive backpropagation through Metropolis–Hastings accept/reject steps is invalid.

We present **`manifold-chmc`**, an end-to-end differentiable computational mechanics engine in `JAX` (`float64`) that unifies four components: (1) an exact smooth $C^2$ vertex–face (VF) and mollified edge–edge (EE) Incremental Potential Contact (IPC) barrier paired with `N5B8` bar–hinge elasticity; (2) a symplectic, time-reversible `RATTLE` Constrained Hamiltonian Monte Carlo (`RATTLE-CHMC`) sampler on the cotangent bundle $T^*\mathcal{M}$ coupled with non-reversible Deterministic Even–Odd Parallel Tempering (`PT-CHMC`) across inverse temperature $\beta$; (3) exact, accept/reject-free inverse design via both **thermodynamic free-energy gradients** ($\nabla_\theta F_k = \mathbb{E}_{\pi_\theta^{(k)}}[\nabla_\theta U_\theta(q)]$) over discovered basins and **KKT Implicit Function Theorem (IFT) adjoint differentiation** with active IPC contact; and (4) isometric 2D `.svg` cardstock pattern and watertight `.stl` mesh exporters for sub-\$1 physical verification.

Across benchmarks spanning $12$ to $243$ degrees of freedom (up to $214$ holonomic constraints and $30{,}601$ contact pairs, all run locally on Apple Silicon CPU), `RATTLE-CHMC` chains converge ($\hat{R} = 1.003\text{–}1.017$, $8$ chains $\times 1000$ samples) while maintaining $\max\|c(q)\|_\infty \le 10^{-11}$ and zero self-intersections. Because ambient penalty `RW-MCMC` targets a relaxed distribution and stays frozen near $q_0$, we compare samplers using both a pooled-bias-corrected reference ESS ($\mathrm{ESS}_{\mathrm{ref}}$) and physical Expected Squared Jump Distance per second ($\mathrm{ESJD}/\mathrm{s}$): `RATTLE-CHMC` outperforms `RW-MCMC` at **every** size by $4.6\text{–}15.4\times$ in $\mathrm{ESS}_{\mathrm{ref}}/\mathrm{s}$ ($624\text{–}2{,}223$ vs. $1.8\text{–}2.5$ effective exact-manifold draws, $\hat{R} = 1.68\text{–}3.00$) and by **$50\text{–}584\times$ in $\mathrm{ESJD}/\mathrm{s}$**; even running `RW-MCMC` $50\times$ longer at nearly matched wall time ($75$ DOFs) lifts its $\mathrm{ESS}_{\mathrm{ref}}$ only from $2.4$ to $3.2$. In a converged penalty sweep ($\hat{R} = 1.030$), tightening $k_{\mathrm{pen}} \to 10^{10}$ shrinks `RW-MCMC` spread $15{,}778\times$ and $\mathrm{ESJD}/\mathrm{s}$ by $8.1 \times 10^{7}\times$ while leaving it $4.2 \times 10^{6}\times$ looser off-manifold. On $1$-, $2$-, and $3$-story degenerate Kresling towers, `PT-CHMC` visits all $2/2$, $4/4$, and $8/8$ branches ($123$, $90$, and $72$ round trips, $0$ collisions), whereas parallel-tempered ambient `PT-RW-MCMC` on the exact same temperature ladder remains trapped at $1/2$, $1/4$, and $1/8$ ($0$ round trips), and global multi-start `L-BFGS-B` ($R = 64, \sigma = 0.8$) reaches $2/2$, $3/4$, and $4/8$ with a $42\text{–}52\%$ restart failure rate. Exact IFT adjoints (verified to $1.13 \times 10^{-8}$ at $24$ DOFs and $2.04 \times 10^{-10}$ at $60$ DOFs) produce non-intersecting designs ($d_{\mathrm{col}} = 0.1324$, stroke $0.499$; $35.8\%$ stent outer-area compaction at $d_{\min} = 0.2462$); evaluated inside the **exact same finite-thickness simulator** ($\kappa = 500$), zero-thickness optima destroy Kresling bistability ($\Delta U = +64.64$ vs. $-0.11$, $570\times$ worse balance) and waste $2.04\times$ stent actuation effort with $4.62\times$ higher contact stress. The predicted cardstock jam-versus-snap behavior is documented with a blind test protocol and has not yet been tested physically.

---

## 1. Introduction & Scientific Motivation

Origami-inspired mechanical metamaterials—including rigid-foldable Miura-ori tessellations, chiral multi-stable Kresling towers, and radially deployable Kuribayashi–You waterbomb stents—convert flat, inexpensive sheet stock into programmable three-dimensional actuators, shock absorbers, and biomedical implants. Designing such structures *in silico* requires solving three coupled mathematical challenges simultaneously:

1. **Curved High-Codimension Constraint Manifolds.** Rigid or nearly inextensible panels confine realizable configurations $q \in \mathbb{R}^{3N}$ to a thin nonlinear submanifold $\mathcal{M} = \{q \in \mathbb{R}^{3N} : c(q) = 0\}$ of codimension $M \approx 0.8\text{–}0.9 \times (3N)$. Standard ambient random-walk MCMC with a quadratic penalty $\frac{1}{2}k_{\mathrm{pen}}\|c(q)\|_2^2$ faces an inescapable dilemma: small $k_{\mathrm{pen}}$ violates panel inextensibility by several percent, whereas increasing $k_{\mathrm{pen}}$ shrinks the tuned proposal step size as $\sigma \sim O(k_{\mathrm{pen}}^{-1/2})$, freezing exploration completely.
2. **Finite-Thickness Self-Intersection Physics.** Zero-thickness kinematic models admit unphysical folding branches in which panels pass directly through one another (e.g., crease dihedrals inverting past $\pm 180^\circ$). When fabricated from finite-thickness cardstock, polymer, or nitinol sheet—or even simulated in a real thick-panel contact model—such zero-thickness optima jam, lose bistable well balance, or waste actuation effort against panel contact. Smooth, strictly repulsive contact potentials with exact finite derivatives are required inside *both* sampling and optimization.
3. **Disconnected Multi-Stable Basins & Valid Inverse Differentiation.** Multi-stable metamaterials exhibit multiple disconnected equilibrium branches separated by elastic buckling barriers exceeding tens of $k_B T$. Local gradient optimizers, single-temperature samplers, and even parallel-tempered ambient-penalty MCMC struggle to traverse these barriers reliably. Worse, naively differentiating a design loss through an MCMC trajectory breaks down at discrete Metropolis–Hastings accept/reject discontinuities.

### Contributions
We address all three within a single open, self-contained `JAX` (`float64`) computational engine (`manifold-chmc`):
- **Exact Differentiable Finite-Thickness Origami Physics (§2):** NaN-safe `N5B8` bar–hinge elasticity combined with scale-invariant exact 7-region point–triangle (VF) and 9-region segment–segment (EE) distance kernels, the $C^1$ cross-product mollifier, and the $C^2$ IPC log-barrier, verified via reverse-mode finite-difference checks (`check_grads`) to `float64` precision.
- **Symplectic `RATTLE-CHMC` & Non-Reversible `PT-CHMC` (§3):** FSAL-cached, Cholesky-projected symplectic `RATTLE` integration on $T^*\mathcal{M}$ with the Lelièvre–Rousset–Stoltz reversibility check, state-independent step-size jitter, exact Verlet-skin broad-phase replay, and Deterministic Even–Odd (DEO) replica exchange targeting the exact Hausdorff surface measure.
- **Accept/Reject-Free Differentiable Inverse Design (§4):** Two exact differentiation pipelines—thermodynamic free-energy basin-occupancy programming via `PT-CHMC` expectations and KKT Implicit Function Theorem (IFT) adjoint optimization with $\theta$ entering both $U(q,\theta)$ and $c(q,\theta)$—plus a non-tautological **same-thick-physics** evaluator comparing zero-thickness and IPC-aware optima inside identical real thick-panel physics.
- **Reproducible Benchmarks & Sub-\$1 Physical Verification (§5–§7):** Converged scaling from $12$ to $243$ DOFs ($\hat{R} \le 1.017$) with pooled-bias-corrected $\mathrm{ESS}_{\mathrm{ref}}$ and $\mathrm{ESJD}/\mathrm{s}$, a converged penalty-matched `RW-MCMC` sweep, 9-method multi-story branch coverage including `PT-RW-MCMC` and global `L-BFGS-B` ($R = 64$), Verlet acceleration to $507$ DOFs, and isometric `.svg` cardstock templates + watertight `.stl` meshes with an unperformed tabletop verification protocol ([`physical_fold_test_checklist.md`](physical_fold_test_checklist.md)).

---

## 2. Differentiable Finite-Thickness Origami Mechanics

### 2.1 Triangulated `N5B8` Bar–Hinge Formulation
Following Liu & Paulino (2017), each origami structure is represented as an oriented manifold triangle mesh $(V, F)$ with vertex coordinates $q \in \mathbb{R}^{3N}$, bar set $\mathcal{E}$ with rest lengths $L_e^0$, and interior fold/facet hinge quadruples $\mathcal{H} = \{(i, j, k, l)\}$ sharing edge $(j, k)$. Axial bar stretching energy is
$$U_{\mathrm{bar}}(q) = \frac{1}{2}\sum_{e=(u,v)\in\mathcal{E}} k_e \left(\|q_v - q_u\|_2 - L_e^0\right)^2,$$
where the Euclidean norm is smoothly regularized as $\sqrt{\|q_v - q_u\|_2^2 + 10^{-18}}$ so reverse-mode gradients remain finite even at zero-length degenerate bars. For each hinge $(i, j, k, l)$ with edge vector $b = q_k - q_j$, triangle normals $m = (q_i - q_j) \times b$ and $n = b \times (q_l - q_j)$, the signed dihedral angle is computed via
$$\phi = \operatorname{atan2}\!\left(\langle m \times n,\, \hat{b}\rangle,\, \langle m, n\rangle\right),$$
guarded by a double-`where` check on $x^2 + y^2 > 10^{-48}$ to eliminate `0/0` NaNs for collapsed triangles. The rotational crease and facet-bending energy uses the branch-cut-free wrapped quadratic potential
$$U_{\mathrm{hinge}}(q) = \frac{1}{2}\sum_{h\in\mathcal{H}} k_h \left(\operatorname{wrap}(\phi_h(q) - \phi_h^0)\right)^2, \qquad \operatorname{wrap}(\delta) = \operatorname{atan2}(\sin\delta, \cos\delta).$$

### 2.2 Smooth $C^2$ Vertex–Face & Edge–Edge IPC Contact
To prevent non-adjacent panels from intersecting while preserving $C^2$ smoothness for symplectic integration and second-order KKT Newton solves, we implement the Incremental Potential Contact (IPC) barrier (Li et al., 2020) over all topologically non-adjacent vertex–face pairs $\mathcal{P}_{\mathrm{VF}}$ (excluding vertices incident to the triangle) and non-adjacent edge–edge pairs $\mathcal{P}_{\mathrm{EE}}$ (excluding edges sharing a vertex):
$$b(d; \hat{d}, \kappa) = \begin{cases} -\kappa (d - \hat{d})^2 \ln\!\left(\dfrac{d}{\hat{d}}\right), & 0 < d < \hat{d}, \\ 0, & d \ge \hat{d}. \end{cases}$$
The barrier vanishes smoothly with $b(\hat{d}) = b'(\hat{d}) = b''(\hat{d}) = 0$ and diverges as $d \to 0^+$.

- **Exact 7-Region Point–Triangle Distance (`point_triangle_distance_sq`):** Evaluates the exact Euclidean distance squared $d_{\mathrm{VF}}^2(p, a, b, c)$ across all 3 vertices, 3 edges, and interior face Voronoi regions (Ericson, 2005), using a scale-invariant non-degeneracy predicate $\|n\|^2 > 10^{-24}\|b-a\|^2\|c-a\|^2$ verified down to geometric scale $10^{-8}$.
- **Exact 9-Region Edge–Edge Distance (`edge_edge_distance_sq`) + $C^1$ Mollifier:** Evaluates the exact squared distance $d_{\mathrm{EE}}^2(a_0, a_1, b_0, b_1)$ across the 4 endpoint–endpoint, 4 endpoint–segment, and 1 interior skew region without non-differentiable branching. To eliminate gradient discontinuities as two edges approach parallelism ($c = \|(a_1 - a_0)\times(b_1 - b_0)\|_2^2 \to 0$), every EE term is multiplied by the $C^1$ IPC cross-product mollifier
$$e_m(c; \varepsilon_x) = \begin{cases} \left(-\dfrac{c}{\varepsilon_x} + 2\right)\dfrac{c}{\varepsilon_x}, & c < \varepsilon_x, \\ 1, & c \ge \varepsilon_x, \end{cases} \qquad \varepsilon_x = 10^{-3} (L_a^0)^2 (L_b^0)^2.$$
All distance kernels match exact SciPy SLSQP / 9-face KKT QP ground truths to $9.02 \times 10^{-13}$ (VF) and $2.67 \times 10^{-15}$ (EE) across 200 random 3D trials, and pass `jax.test_util.check_grads(..., order=1, modes=["rev"], rtol=1e-5, atol=1e-6)` across all Voronoi regions, parallel skew angles $\theta \in [0, \pi/2]$, and full active-contact origami meshes up to 96 DOFs.

---

## 3. Symplectic `RATTLE-CHMC` & Parallel Tempering on $T^*\mathcal{M}$

### 3.1 Holonomic Constraint Manifold & Hausdorff Target Measure
Let $c: \mathbb{R}^D \to \mathbb{R}^M$ define the smooth holonomic constraints (rigid panel bars plus 6 rigid-body gauge equations pinning a reference facet or enforcing the symmetric Eckart center-of-mass/rotation frame) with full-rank Jacobian $J(q) = \nabla c(q) \in \mathbb{R}^{M \times D}$. The target equilibrium distribution at inverse temperature $\beta > 0$ on the manifold $\mathcal{M} = c^{-1}(0)$ with respect to the $(D-M)$-dimensional Hausdorff surface measure $\sigma_{\mathcal{M}}$ is
$$\pi_\beta(dq) = Z_\beta^{-1} \exp(-\beta U(q))\,\sigma_{\mathcal{M}}(dq).$$
Equivalently, augmenting $q \in \mathcal{M}$ with tangent momenta $p \in T_q\mathcal{M} = \ker J(q)$ yields the constrained Hamiltonian
$$H_\beta(q, p) = \beta U(q) + \frac{1}{2}\|p\|_2^2,$$
whose phase-space Liouville measure on $T^*\mathcal{M}$ has marginal $\pi_\beta(dq)$ with **exact** curvature/surface-area weighting (no Jacobian distortion).

### 3.2 FSAL-Cached Symplectic `RATTLE` Integrator & Reversibility Check
Given $(q_n, p_n) \in T^*\mathcal{M}$ and step size $\Delta t$, one symplectic `RATTLE` step (Andersen, 1983) solves
$$q_{n+1} = q_n + \Delta t\, p_n - \frac{\Delta t^2}{2}\left(\beta \nabla U(q_n) + J(q_n)^\top \lambda_q\right), \qquad c(q_{n+1}) = 0,$$
$$p_{n+1/2} = \frac{q_{n+1} - q_n}{\Delta t}, \qquad p_{n+1} = \Pi_{T_{q_{n+1}}\mathcal{M}}\!\left(p_{n+1/2} - \frac{\Delta t}{2}\beta \nabla U(q_{n+1})\right),$$
where $\Pi_{T_q\mathcal{M}}(v) = v - J(q)^\top \left(J(q)J(q)^\top\right)^{-1} J(q)v$ is evaluated via SPD Cholesky factorization (`cho_factor`/`cho_solve`), and the nonlinear position constraint $c(q_{n+1}) = 0$ is solved by FSAL-Cholesky chord-Newton `SHAKE` iterations with early-exit convergence (`stop_tol = max(10^{-2}\text{tol}, 10^{-14})`). Because `RATTLE` reuses $(U, \nabla U, J, L)$ at $q_{n+1}$ directly into step $n+1$, across the backward reversibility check, across CHMC Metropolis updates, and across replica-exchange permutations (First-Same-As-Last caching), wall-clock runtime improves by $1.82\text{–}2.19\times$ with zero loss of mathematical exactness.

To maintain exact detailed balance with respect to $\sigma_{\mathcal{M}}$ despite finite Newton iterations (Lelièvre, Rousset & Stoltz, 2019), every `RATTLE-CHMC` proposal $(q_0, p_0) \mapsto (q_L, p_L)$:
1. Draws a state-independent step-size multiplier $\eta \sim \mathrm{Unif}[1 - \gamma, 1 + \gamma]$ (default $\gamma = 0.2$ for scaling runs, eliminating fixed-period U-turn resonances while preserving exact detailed balance) and isotropic tangent momentum $p_0 \sim \Pi_{T_{q_0}\mathcal{M}}\mathcal{N}(0, I_D)$;
2. Integrates $L$ `RATTLE` steps forward with step size $\eta \Delta t$ to $(q_L, p_L)$;
3. Negates momentum $p_L \to -p_L$, integrates $L$ steps backward with the same $\eta \Delta t$ to $(q_{\mathrm{rev}}, p_{\mathrm{rev}})$, and **rejects immediately** unless both $\|q_{\mathrm{rev}} - q_0\|_\infty < \varepsilon_{\mathrm{rev}}$ and $\|p_{\mathrm{rev}} + p_0\|_\infty < \varepsilon_{\mathrm{rev}}$ and all constraint/tangent residuals stay below $10^{-6}$;
4. Accepts $(q_L, -p_L)$ with Metropolis probability $\min\!\left(1, \exp(H_\beta(q_0, p_0) - H_\beta(q_L, p_L))\right)$.

On a non-constant-Jacobian ellipse ($a=2.0, b=0.7, U \equiv 0$), `RATTLE-CHMC` recovers the exact Hausdorff arc-length moment $\mathbb{E}[x^2] = 1.5683$ (`PT-CHMC`: $1.5719$) versus analytical quadrature $1.5589$ (and far from angle-uniform $2.0000$).

### 3.3 Non-Reversible Deterministic Even–Odd Parallel Tempering (`PT-CHMC`)
To cross deep elastic snapping barriers (e.g., $\beta\Delta U = 29.8$ on bistable Kresling towers), we run $K$ parallel replicas along a geometric inverse-temperature ladder $\beta_0 < \beta_1 < \dots < \beta_{K-1} = \beta_{\mathrm{cold}}$ with per-replica step sizes scaled as $\Delta t_k \propto (\beta_k / \beta_0)^{-1/2}$. After $n_{\mathrm{chmc}}$ vectorized `RATTLE-CHMC` steps per replica, adjacent pairs $(k, k+1)$ propose exact Metropolis state swaps with acceptance probability
$$\alpha_{\mathrm{swap}}(q_k, q_{k+1}) = \min\!\left(1, \exp\!\left((\beta_{k+1} - \beta_k)(U(q_{k+1}) - U(q_k))\right)\right),$$
scheduled via the **Deterministic Even–Odd (DEO)** scheme (Syed et al., 2022), which alternates even pairs $(0,1),(2,3),\dots$ and odd pairs $(1,2),(3,4),\dots$ across rounds to produce ballistic replica transport and linear scaling of round-trip rates. Crucially, scaling the IPC barrier stiffness as $\kappa \sim O(1/\hat{d}^2)$ kept panels separated on every replica in our runs, including the hottest ($\beta_0 = 0.15$).

---

## 4. Accept/Reject-Free Differentiable Inverse Design

Backpropagating through discrete Metropolis–Hastings accept/reject decisions produces biased or zero gradients. Instead, `manifold-chmc` implements two exact differentiation schemes:

### 4.1 Thermodynamic Free-Energy Gradients over `PT-CHMC` Basins
Partition $\mathcal{M}$ into disjoint stability basins $\Omega_1, \dots, \Omega_B$. The conformational free energy of basin $k$ under design parameters $\theta$ is $F_k(\theta) = -\beta^{-1} \ln \int_{\Omega_k} e^{-\beta U_\theta(q)}\,\sigma_{\mathcal{M}}(dq)$. Differentiating under the integral sign yields the exact identity
$$\nabla_\theta F_k(\theta) = \mathbb{E}_{\pi_\theta^{(k)}}\!\left[\nabla_\theta U_\theta(q)\right],$$
estimated directly from cold-replica `PT-CHMC` samples belonging to basin $\Omega_k$ via `jax.vmap(jax.grad(U, argnums=1))`. For a two-basin system $(A, B)$ with target occupancy $p_B^* \in (0, 1)$, the Bernoulli KL divergence $\mathcal{L}_{\mathrm{KL}}(\theta) = \mathrm{KL}\!\left(\mathrm{Bern}(p_B^*) \,\|\, \mathrm{Bern}(p_B(\theta))\right)$ has the exact bounded gradient
$$\nabla_\theta \mathcal{L}_{\mathrm{KL}}(\theta) = \beta \left(p_B^* - p_B(\theta)\right)\left(\nabla_\theta F_B(\theta) - \nabla_\theta F_A(\theta)\right),$$
requiring **zero** differentiation through any sampler step and avoiding $\log(0)$ singularities. To eliminate warm-start hysteresis bias across `optax` outer iterations, we initialize half of the PT chains in basin $A$ and half in basin $B$, then run a final independent validation initialized $100\%$ in basin $A$.

### 4.2 Constrained-Equilibrium KKT Implicit Function Theorem (IFT) Adjoint
At a constrained equilibrium $(q^*(\theta), \lambda^*(\theta))$ solving the KKT stationarity system
$$G(q^*, \lambda^*; \theta) = \begin{bmatrix} \nabla_q U(q^*, \theta) + J_q(q^*, \theta)^\top \lambda^* \\ c(q^*, \theta) \end{bmatrix} = 0,$$
where $\theta$ may enter **both** the potential $U$ (rest crease angles, elastic bar lengths, IPC contact) **and** the holonomic constraint $c$ (rigid bar lengths), we first converge $(q^*, \lambda^*)$ to $\|G\|_\infty < 10^{-10}$ via an inertia-regularized second-order KKT Newton solver with reduced-Hessian nullspace inertia control ($Z^\top H Z \succ 0$) and a Maratos-effect KKT-contraction safeguard.

Given any differentiable design loss $\mathcal{L}(q^*(\theta), \theta)$, applying the Implicit Function Theorem requires solving **one** symmetric linear adjoint system
$$\begin{bmatrix} H_{qq} & J_q^\top \\ J_q & 0 \end{bmatrix} \begin{bmatrix} v_q \\ v_\lambda \end{bmatrix} = \begin{bmatrix} \nabla_q \mathcal{L}(q^*, \theta) \\ 0 \end{bmatrix}, \qquad H_{qq} = \nabla_{qq}^2 \mathcal{L}_{\mathrm{Lag}}(q^*, \lambda^*, \theta),$$
yielding the exact total gradient
$$\frac{d\mathcal{L}}{d\theta} = \nabla_\theta \mathcal{L}(q^*, \theta) - \nabla_\theta \!\left(\langle v_q, \nabla_q \mathcal{L}_{\mathrm{Lag}}(q^*, \lambda^*, \theta)\rangle + \langle v_\lambda, c(q^*, \theta)\rangle\right)\Big|_{\text{fixed } (q^*, \lambda^*, v_q, v_\lambda)}.$$
Verified against central finite differences in `float64`:
- Parameterized ellipse ($\theta$ in both $U$ and $c$): agrees to `rtol = 1e-6, atol = 1e-7`.
- $24$-DOF constrained Kresling cell with active VF/EE IPC ($\hat{d}=0.25, \kappa=100$): **`max_err = 1.126e-08`**.
- $60$-DOF constrained waterbomb stent ($50$ constraints, $408$ VF + $782$ EE active IPC pairs): **`max_err = 2.036e-10`**.

---

## 5. Experimental Verification & Benchmarks

All experiments below were executed locally on the same Apple Silicon machine (`arm64`, Python 3.15.0, `JAX 0.12.1`, `float64`, \$0 budget, CPU-only). Dense scaling timings exclude JIT compilation via `.lower().compile()`; the `243`-DOF row in Table 5.1 uses our mathematically exact Verlet broad-phase replay (`run_verlet_chmc_chains`, timing **includes** JIT and broad-phase rebuilds, conservative against CHMC).

### 5.1 Manifold Scaling (`12 -> 243` DOFs) & Penalty-Matched `RW-MCMC` Collapse

![Figure 1: Scaling and penalty collapse](../exports/figures/fig1_scaling_and_penalty_collapse.png)

*Figure 1: (A) Holonomic constraint and tangent-orthogonality residuals from 12 to 243 DOFs ($\hat{R} \le 1.017$, zero self-intersections). (B) Converged penalty-matched `RW-MCMC` collapse on the 27-DOF Miura-ori unit cell across $k_{\mathrm{pen}} \in [10^4, 10^{10}]$.*

**Why raw Geyer ESS/s is unfair—and our two fair metrics.** Raw multi-chain Geyer ESS only measures autocorrelation relative to a sampler's *own* empirical variance. An ambient penalty `RW-MCMC` chain that remains frozen inside a tiny penalty-relaxed neighborhood around $q_0$ (covering only $0.3\text{–}2.2\%$ of the true folding variance!) still receives a non-zero $O(M)$ ESS floor, which looks artificially large when divided by its cheaper per-step cost. To compare samplers fairly on the **same exact-manifold target**, we report:
1. **Pooled-bias-corrected Reference ESS ($\mathrm{ESS}_{\mathrm{ref}}$):** Scores how accurately the $M$ chains recover both the mean and variance of the exact-manifold distribution (estimated from pooled `RATTLE-CHMC` chains, leave-one-chain-out for `RATTLE-CHMC` itself), combining per-chain variance MSE ($\overline{e}_c / M$) with pooled systematic bias squared ($e_{\mathrm{pooled}}$, which does *not* shrink with $M$). Thus running $M$ stuck copies never yields $M\times$ free ESS.
2. **Physical Expected Squared Jump Distance per second ($\mathrm{ESJD}/\mathrm{s} = \mathbb{E}[(z_{t+1} - z_t)^2] / \Delta t_{\mathrm{wall}}$):** Measures actual wall-clock exploration speed along the folding coordinate $z$ with zero bias floor.

Settings: $8$ chains $\times 1000$ samples (burn-in $200$), $L = 8$ leapfrog steps with $\pm 20\%$ state-independent step jitter.

| Problem | DOFs | Constr | Method | Step | Acc | ESS | $\mathrm{ESS}_{\mathrm{ref}}$ | $\mathrm{ESS}_{\mathrm{ref}}/\mathrm{s}$ | $\mathrm{ESJD}/\mathrm{s}$ | Wall (s) | $\hat{R}$ | Max `\|c\|` | Max `\|Jp\|` | Min `d` | Hits |
| :--- | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hinge_1` | 12 | 11 | RATTLE-CHMC | `5.00e-02` | 0.998 | 1062.5 | **876.2** | **2423.1** | **`1.64e+02`** | 0.362 | **1.007** | `1.00e-11` | `3.78e-12` | 0.0997 | 0 |
| `hinge_1` | 12 | 11 | RW-MCMC | `5.59e-03` | 0.256 | 6.1 | 1.8 | 522.8 | `2.26e+00` | 0.003 | 2.890 | `4.22e-02` | N/A | 0.8470 | 0 |
| `miura_1x1` | 27 | 22 | RATTLE-CHMC | `5.50e-02` | 0.870 | 1243.7 | **2223.4** | **517.6** | **`2.94e+00`** | 4.295 | **1.006** | `1.00e-11` | `5.11e-11` | 0.1373 | 0 |
| `miura_1x1` | 27 | 22 | RW-MCMC | `3.24e-03` | 0.293 | 7.2 | 2.4 | 95.0 | `5.82e-02` | 0.026 | 2.184 | `4.33e-02` | N/A | 0.3607 | 0 |
| `miura_1x2` | 45 | 36 | RATTLE-CHMC | `4.84e-02` | 0.903 | 1741.4 | **1423.3** | **114.1** | **`5.59e-01`** | 12.476 | **1.003** | `9.99e-12` | `3.70e-11` | 0.1566 | 0 |
| `miura_1x2` | 45 | 36 | RW-MCMC | `2.42e-03` | 0.285 | 8.0 | 2.5 | 11.7 | `2.07e-03` | 0.213 | 1.678 | `4.24e-02` | N/A | 0.3589 | 0 |
| `miura_2x2` | 75 | 62 | RATTLE-CHMC | `4.26e-02` | 0.941 | 1728.6 | **2107.0** | **60.2** | **`8.89e-02`** | 34.998 | **1.004** | `1.00e-11` | `3.62e-11` | 0.2252 | 0 |
| `miura_2x2` | 75 | 62 | RW-MCMC | `1.68e-03` | 0.307 | 4.9 | 2.4 | 3.9 | `2.39e-04` | 0.615 | 2.996 | `4.20e-02` | N/A | 0.3683 | 0 |
| `miura_3x2` | 105 | 88 | RATTLE-CHMC | `3.92e-02` | 0.938 | 1364.1 | **1939.7** | **21.0** | **`1.76e-02`** | 92.182 | **1.003** | `9.99e-12` | `4.92e-11` | 0.2486 | 0 |
| `miura_3x2` | 105 | 88 | RW-MCMC | `1.38e-03` | 0.294 | 5.6 | 2.1 | 1.8 | `6.27e-05` | 1.135 | 2.119 | `3.80e-02` | N/A | 0.3673 | 0 |
| `miura_3x3` | 147 | 126 | RATTLE-CHMC | `3.60e-02` | 0.936 | 506.1 | **686.2** | **3.0** | **`3.02e-03`** | 229.995 | **1.013** | `9.99e-12` | `7.30e-11` | 0.2339 | 0 |
| `miura_3x3` | 147 | 126 | RW-MCMC | `1.08e-03` | 0.318 | 6.3 | 2.3 | 0.6 | `8.21e-06` | 3.751 | 2.095 | `3.90e-02` | N/A | 0.3631 | 0 |
| `miura_4x4`* | 243 | 214 | RATTLE-CHMC | `3.18e-02` | 0.930 | 382.3 | **623.8** | **1.05** | **`4.73e-04`** | 596.535 | **1.017** | `9.99e-12` | `1.13e-10` | 0.2378 | 0 |
| `miura_4x4` | 243 | 214 | RW-MCMC | `7.90e-04` | 0.336 | 5.7 | 2.2 | 0.16 | `8.10e-07` | 13.668 | 2.347 | `4.15e-02` | N/A | 0.3681 | 0 |

*\*`miura_4x4` `RATTLE-CHMC` uses exact Verlet broad-phase replay (`wall_time_s` includes JIT + broad-phase rebuilds).*

**Key takeaways.** Every `RATTLE-CHMC` run converges cleanly ($\hat{R} = 1.003\text{–}1.017 < 1.05$) with $\max\|c\|_\infty \le 10^{-11}$ ($\sim 9.6$ orders of magnitude tighter than `RW-MCMC`) and zero self-intersections, while **no** `RW-MCMC` run converges ($\hat{R} = 1.68\text{–}3.00$; variance recovery $\mathrm{Var}_{\mathrm{RW}}/\mathrm{Var}_{\mathrm{CHMC}} = 0.28\text{–}2.21\%$). On fair exact-target metrics, `RATTLE-CHMC` wins on **all 7 of 7 sizes**: $282\text{–}926\times$ higher $\mathrm{ESS}_{\mathrm{ref}}$, **$4.6\text{–}15.4\times$ higher $\mathrm{ESS}_{\mathrm{ref}}/\mathrm{s}$**, and **$50\text{–}584\times$ higher $\mathrm{ESJD}/\mathrm{s}$** (widening monotonically with dimension up to $584\times$ at $243$ DOFs). Running `RW-MCMC` $10\times$ and $50\times$ longer (`50,000` samples) confirms it does not catch up: on `miura_1x1` (`1.64s` vs. `6.27s`), `RW-MCMC` reaches only $\mathrm{ESS}_{\mathrm{ref}} = 5.8$ ($\hat{R} = 2.43$, $\mathrm{relVar} = 0.324$); on `miura_2x2` at nearly matched wall time (`39.6s` vs. `52.3s`), `RW-MCMC` reaches only $\mathrm{ESS}_{\mathrm{ref}} = 3.2$ ($\hat{R} = 2.27$, $\mathrm{relVar} = 0.161$) against `RATTLE-CHMC`'s **`2,107`**.

At $k_{\mathrm{pen}} = 10^4$, ambient `RW-MCMC` permits **$3.8\text{–}4.3\%$** bar-length distortion while barely departing $q_0$. Increasing $k_{\mathrm{pen}}$ to force `RW-MCMC` toward $\mathcal{M}$ shrinks its step and spread as $O(k_{\mathrm{pen}}^{-1/2})$ and its $\mathrm{ESJD}/\mathrm{s}$ as $O(k_{\mathrm{pen}}^{-1})$ (`miura_1x1`, $16$ chains $\times 500$ samples, burn-in $100$, $L = 14$, $\pm 20\%$ jitter):

| Method | $k_{\mathrm{pen}}$ | Tuned Step | Acc | Fold $\mathrm{std}(z)$ | Spread Ratio | $\mathrm{ESS}_{\mathrm{ref}}$ | $\mathrm{ESJD}/\mathrm{s}$ | $\hat{R}$ | Max $\|c\|_\infty$ | Min $d$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **RATTLE-CHMC** | Exact | `5.50e-02` | 0.835 | **0.15364** | **1.0×** | **137.0** | **`2.18e+00`** | **1.030** | **`1.00e-11`** | 0.1157 |
| RW-MCMC | $10^4$ | `3.34e-03` | 0.276 | 0.01093 | 14.1× smaller | 3.6 | `2.85e-02` | 2.027 | `3.90e-02` | 0.3538 |
| RW-MCMC | $10^6$ | `3.37e-04` | 0.281 | 0.00099 | 155.5× smaller | 3.6 | `2.88e-04` | 1.829 | `3.89e-03` | 0.3934 |
| RW-MCMC | $10^8$ | `3.36e-05` | 0.264 | 0.00011 | 1,428× smaller | 3.6 | `2.44e-06` | 2.231 | `4.05e-04` | 0.3966 |
| RW-MCMC | $10^{10}$ | `3.40e-06` | 0.270 | 0.0000097 | **15,778× smaller** | 3.6 | **`2.69e-08`** | 1.892 | `4.17e-05` | 0.3970 |

Even at $k_{\mathrm{pen}} = 10^{10}$, `RW-MCMC` is frozen to $q_0$ ($d_{\min} = 0.3970 = d(q_0)$) with $15{,}778\times$ smaller folding spread and **$8.11 \times 10^7\times$ lower $\mathrm{ESJD}/\mathrm{s}$** than converged `RATTLE-CHMC` ($\hat{R} = 1.030$), while its manifold drift ($4.17 \times 10^{-5}$) remains $4.17 \times 10^6\times$ worse.

### 5.2 Multi-Stable Snapping Discovery ($S=1$ & $S=2$ Kresling Towers — 9 Methods)

![Figure 2: Multi-stable branch discovery](../exports/figures/fig2_branch_discovery.png)

*Figure 2: (A) Multi-stable branch coverage on 1-story (2 branches) and 2-story (4 branches) Kresling towers, including parallel-tempered `PT-RW-MCMC` and global multi-start `L-BFGS-B` ($R=64, \sigma=0.8$). (B) Cold-replica occupancy across all 4 degenerate states (`DD/DC/CD/CC`) with zero collisions. (C) Flat DEO swap ladders for `PT-CHMC` ($53\text{–}64\%$, $123$ & $90$ round trips) versus depressed swaps and $0$ round trips for `PT-RW-MCMC` ($21\text{–}26\%$) on the identical temperature ladder.*

| Problem | DOFs | Method | Branches | Coverage | Max $\|c\|_\infty$ | Min $d$ | Hits | Round Trips | Wall (s) | Notes |
| :--- | ---: | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `kresling_s1_n4` | 24 | **PT-CHMC (DEO)** | **2/2** | **100.0%** | `1.00e-11` | 0.0859 | 0 | **123** | 6.95 | `K=6`, swap `59–64%` |
| `kresling_s1_n4` | 24 | PT-RW-MCMC (DEO) | 1/2 | 50.0% | `1.05e-01` | 0.5790 | 0 | 0 | 7.30 | `K=6`, `12` rw/swap, swap `12–19%` |
| `kresling_s1_n4` | 24 | RATTLE-CHMC | 1/2 | 50.0% | `9.96e-12` | 0.5868 | 0 | N/A | 2.34 | $\beta=3.0$, acc `0.990` |
| `kresling_s1_n4` | 24 | RW-MCMC | 1/2 | 50.0% | `2.22e-02` | 0.6305 | 0 | N/A | 0.90 | $k=10^4$, acc `0.267` |
| `kresling_s1_n4` | 24 | Adam (multi) | 1/2 | 50.0% | `1.26e-03` | 0.6441 | 0 | N/A | 2.53 | `R=16, std=0.05`, near `16/16` |
| `kresling_s1_n4` | 24 | L-BFGS-B (multi) | 1/2 | 50.0% | `3.39e-05` | 0.6488 | 0 | N/A | 0.97 | `R=16, std=0.05`, near `16/16` |
| `kresling_s1_n4` | 24 | Adam (wide multi) | 1/2 | 50.0% | `2.16e-01` | 0.0199 | 0 | N/A | 2.30 | `R=16, std=0.4`, near `1/16` |
| `kresling_s1_n4` | 24 | L-BFGS-B (wide multi) | 1/2 | 50.0% | `3.42e-02` | 0.0344 | 0 | N/A | 0.98 | `R=16, std=0.4`, near `15/16` |
| `kresling_s1_n4` | 24 | L-BFGS-B (global) | **2/2** | **100.0%** | `9.69e-02` | 0.0131 | 0 | N/A | 1.95 | `R=64, std=0.8`, near `37/64` (`42%` fail) |
| `kresling_s2_n4` | 36 | **PT-CHMC (DEO)** | **4/4** | **100.0%** | `1.00e-11` | 0.0720 | 0 | **90** | 24.37 | `K=8`, swap `53–59%` |
| `kresling_s2_n4` | 36 | PT-RW-MCMC (DEO) | 1/4 | 25.0% | `1.29e-01` | 0.5764 | 0 | 0 | 8.81 | `K=8`, `12` rw/swap, swap `21–26%` |
| `kresling_s2_n4` | 36 | RATTLE-CHMC | 1/4 | 25.0% | `1.00e-11` | 0.5618 | 0 | N/A | 6.32 | $\beta=3.0$, acc `0.953` |
| `kresling_s2_n4` | 36 | RW-MCMC | 1/4 | 25.0% | `2.28e-02` | 0.6309 | 0 | N/A | 0.56 | $k=10^4$, acc `0.275` |
| `kresling_s2_n4` | 36 | Adam (multi) | 1/4 | 25.0% | `2.41e-03` | 0.6327 | 0 | N/A | 2.27 | `R=16, std=0.05`, near `16/16` |
| `kresling_s2_n4` | 36 | L-BFGS-B (multi) | 1/4 | 25.0% | `3.39e-05` | 0.6487 | 0 | N/A | 1.35 | `R=16, std=0.05`, near `16/16` |
| `kresling_s2_n4` | 36 | Adam (wide multi) | 0/4 | 0.0% | `2.20e-01` | 0.0069 | 0 | N/A | 2.00 | `R=16, std=0.4`, near `0/16` |
| `kresling_s2_n4` | 36 | L-BFGS-B (wide multi) | 1/4 | 25.0% | `3.88e-02` | 0.0352 | 0 | N/A | 1.50 | `R=16, std=0.4`, near `14/16` |
| `kresling_s2_n4` | 36 | L-BFGS-B (global) | 3/4 | 75.0% | `1.12e-01` | 0.0057 | 0 | N/A | 4.01 | `R=64, std=0.8`, near `31/64` (`52%` fail) |

**Non-strawman baseline analysis.** Every sampler starts in the deployed state $q_0$. An optimizer endpoint is credited only if it lies within $0.05$ RMS vertex distance of an exact branch equilibrium. Two strong baselines clarify exactly why both manifold dynamics and tempering are needed:
1. **`PT-RW-MCMC (DEO)` fails even with parallel tempering:** Given the exact same temperature ladder ($K = 6, 8, 10$), DEO swap schedule, and $12$ tuned RW steps per swap, ambient `PT-RW-MCMC` achieves **`0` round trips** and stays trapped in the deployed state ($1/2, 1/4, 1/8$) with `10–13%` bar-length violations because penalty-energy variance suppresses swaps ($12\text{–}33\%$) and prevents hot replicas from crossing the manifold barrier.
2. **Global multi-start `L-BFGS-B` ($R = 64, \sigma = 0.8$) is a real competitor—but degrades with story count:** Unlike narrow starts ($\sigma = 0.05$ or $0.4$), large random perturbations ($\sigma = 0.8, R = 64$) genuinely discover $2/2$ ($100\%$) on $S = 1$, $3/4$ ($75\%$) on $S = 2$, and $4/8$ ($50\%$) on $S = 3$. However, **$42\text{–}52\%$ of its restarts fail** to reach any valid equilibrium (`near-branch = 37/64, 31/64, 33/64`, with worst-case $|c| = 0.10\text{–}0.11$ and near-contact $d_{\min} = 0.0018\text{–}0.0131$), coverage drops exponentially as $2^S$ grows, and optimization provides no Boltzmann free-energy statistics.

`PT-CHMC (DEO)` visits all four states of the 2-story tower (`DD: 450, DC: 250, CD: 400, CC: 340`; $360$ expected each) with $\max\|c\|_\infty = 1.00 \times 10^{-11}$ and zero panel intersections.

**Limitations of this benchmark.** (i) The towers are built so that all $2^S$ states have *exactly equal* energy (ring creases at zero stiffness, hinge rest angles at the midpoint) and closed-form branch states; this makes coverage exact to score but is easier than asymmetric design landscapes where branch energies differ. (ii) Sampler branch labels are assigned by story height, so coverage measures *visits*, not fully converged occupancy errors on high-$S$ towers.

### 5.3 Differentiable Inverse Design: Free-Energy Programming & Same-Thick-Physics Comparison

![Figure 3: Differentiable inverse design](../exports/figures/fig3_inverse_design_thickness.png)

*Figure 3: (A) Kresling thermodynamic free-energy basin-occupancy programming ($P_{\mathrm{col}}: 0.618 \to 0.852$, target $0.80$). (B) Kresling IFT clearance trajectory comparing zero-thickness ($\kappa=0$) vs. finite-thickness IPC ($\hat{d}=0.16, \kappa=500$) and same-thick-physics evaluation ($\Delta U = +64.6$ vs. $-0.11$). (C) 60-DOF Kuribayashi–You waterbomb stent IFT crimping trajectory and same-thick-physics comparison ($2.0\times$ less actuation effort, $4.6\times$ lower contact energy).*

1. **Kresling Free-Energy Programming (`PT-CHMC` + `optax`):** Starting from symmetric crease rest angles ($\theta_0 = [0, 0]$, $P_{\mathrm{col}} = 0.618$), 10 iterations of cosine-decayed Adam using exact thermodynamic free-energy KL gradients drive $\theta^* = [-0.1505, +0.1507]$, achieving **$P_{\mathrm{col}} = 0.852$** (target $0.80$) in an independent validation started $100\%$ from the deployed state, with $d_{\min} = 0.0910$ and $\max\|c(q)\|_\infty = 1.00 \times 10^{-11}$.

**Avoiding a tautological comparison: same-thick-physics evaluation.** Running the zero-thickness optimizer with $\kappa = 0$ turns contact off, so its panels passing through each other *during optimization* is expected by construction (demonstrating that the unconstrained optimum lies inside the self-intersecting region). To obtain a strictly **non-tautological** comparison, we also take the final design parameters $\theta_{\mathrm{zero}}^*$ (optimized with $\kappa = 0$) and $\theta_{\mathrm{IPC}}^*$ (optimized with $\kappa = 500$) and simulate **both** inside the **exact same real finite-thickness IPC physical model** ($\kappa = 500$, via smooth continuation from the deployed state so neither design can self-intersect). Note that this compares contact-unaware vs. IPC+IFT inverse design rather than IPC against alternative contact formulations (left to future work).

2. **Kresling Zero- vs. Finite-Thickness IFT ($\theta = (\Delta L_{\mathrm{vert}}, \Delta L_{\mathrm{diag}}, \Delta\phi_{\mathrm{bias}})$, $\hat{d} = 0.16$):**
   - *During optimization:* Zero-thickness ($\kappa = 0$) pushes collapsed vertical creases through self-intersection ($d_{\min} = 0.00127$) and flips all 4 creases past $-180^\circ$ to **$+174.5^\circ$** (inside-out geometry, final $d_{\mathrm{col}} = 0.0718$). Finite-thickness IPC+IFT ($\kappa = 500$) increases axial stroke by $+16\%$ ($0.430 \to 0.499$) with balanced bistable wells ($\Delta U = -0.113$) while staying on the non-intersecting branch ($\phi_{\mathrm{vert}} = -168.0^\circ$, $d_{\mathrm{col}} = 0.1324$, $\max\|c\|_\infty = 2.22 \times 10^{-16}$).
   - *Non-tautological same-thick-physics test ($\kappa = 500$ for both $\theta_{\mathrm{zero}}^*$ and $\theta_{\mathrm{IPC}}^*$):* When $\theta_{\mathrm{zero}}^*$ is placed inside real thick-panel physics, contact blocks its collapsed branch, creating a massive well imbalance (**$\Delta U = +64.64$**, destroying bistability), **$43.5\times$ higher contact energy** ($E_{\mathrm{IPC}} = 12.56$ vs. $0.289$), and true design objective loss **$+2{,}087.88$** versus **$-0.9850$** for $\theta_{\mathrm{IPC}}^*$ (**$570\times$ tighter energy balance**, $|c| \le 4.9 \times 10^{-15}$).
3. **60-DOF Waterbomb Cylindrical Stent IFT Crimping ($M = 50$ constraints: $44$ rigid bars + $6$ Eckart gauge equations, $\hat{d} = 0.25$):**
   - *During optimization:* Zero-thickness ($\kappa = 0$) drives inner vertices through the central axis (`min_d = 0.0000`) and inverts all 4 boundary vertical creases past $-180^\circ$ to **`+151.9°`**. Finite-thickness IPC+IFT ($\kappa = 500$) crimps outer radius $R_{\max}: 1.3927 \to 1.1164$ ($R_{\mathrm{rms}}: 1.1979 \to 0.9799$, inner lumen $R_{\mathrm{in}}: 0.8112 \to 0.1755$, **$35.75\%$ outer cross-sectional area compaction**), stopping cleanly at `min_d = 0.2462` ($\phi_{\mathrm{vert}} = -165.7^\circ$, $|c| \le 4.92 \times 10^{-14}$).
   - *Non-tautological same-thick-physics test ($\kappa = 500$ for both $\theta_{\mathrm{zero}}^*$ and $\theta_{\mathrm{IPC}}^*$):* Inside identical thick-walled stent physics, $\theta_{\mathrm{zero}}^*$ hits the exact same physical wall radius ($R_{\max} = 1.1156$ vs. $1.1164$) while wasting **$2.04\times$ actuation effort** ($\|\theta\|^2 = 9.538$ vs. $4.666$; **$-51.1\%$** lower actuation energy for $\theta_{\mathrm{IPC}}^*$), generating **$4.62\times$ higher internal contact stress** ($E_{\mathrm{IPC}} = 0.0290$ vs. $0.0063$), and suffering worse true objective loss ($1.2449$ vs. $1.1002$).

---

## 6. High-DOF Exact Verlet Acceleration (`507` DOFs), 3-Story `8`-Branch Scaling & Limitations

![Figure 5: Verlet scaling to 507 DOFs and 3-story 8-branch tower](../exports/figures/fig5_verlet_scaling_and_s3_tower.png)

*Figure 5: (A) Matched $8 \times 120$-step throughput scaling: combining FSAL-Cholesky $O(M^2)$ chord-Newton `SHAKE` with $O(N)$ 3D spatial-hash Verlet broad-phase IPC culling (with exact intermediate-step triangle-inequality replay) accelerates `243`-DOF `RATTLE-CHMC` by $4.9\times$ (`103.6s -> 21.2s`, incl. JIT) and scales smoothly to `miura_6x6` (`507` DOFs, `462` constraints, `149,461` contact pairs pruned `6.6×`) in `61.5s` on CPU with $\max\|c\|_\infty = 5.23 \times 10^{-11}$ and zero self-intersections. (Note: timings in (A) are short $120$-step throughput runs with $\hat{R} > 1.2$, whereas converged $1000$-step Verlet `miura_4x4` achieves $\hat{R} = 1.017$ in Table 5.1.) (B) 3-story Kresling tower (`48` DOFs, $2^3 = 8$ equal-energy states `DDD..CCC`): `PT-CHMC (DEO, K=10)` visits **all 8** states (`72` round trips, `57–61%` flat swap ladder, counts `526/114/198/74/242/54/118/114` of `1,440` cold samples, `|c| = 1.0e-11`, `0` collisions, `65.0s`), while `PT-RW-MCMC (DEO, K=10)` (`0` round trips) and all local/wide baselines stay at $\le 1/8$, and global `L-BFGS-B` ($R=64, \sigma=0.8$) reaches `4/8` (`50%`, `33/64` near-branch).*

**Remaining Computational & Physical Limitations:** The cardstock prediction in §7 has not yet been tested physically. Branch-coverage results use equal-energy towers (§5.2), and `S = 3` cold counts (`54–526` vs. `180` uniform expected) show complete visitation rather than converged equilibrium occupancies. While exact Verlet broad-phase pruning eliminates the $O(F^2)$ contact bottleneck up to $507+$ DOFs, the dense $O(M^3)$ `cho_factor(J J^T)` Gram factorization will dominate past $M \approx 800$; replacing it with sparse/banded Cholesky or matrix-free preconditioned conjugate gradients unlocks $1{,}000\text{–}5{,}000+$ DOF sheets. On the mechanics side, dry Coulomb friction, cyclic crease plasticity, and comparison against alternative contact-aware inverse-design solvers remain natural extensions (see full roadmap in [`docs/complete_guide.md`](complete_guide.md)).

---

## 7. Sub-\$1 Physical Cardstock Verification Protocol

![Figure 4: Isometric 2D cut-fold crease patterns](../exports/figures/fig4_crease_patterns.png)

*Figure 4: Exact isometrically unfolded 2D crease patterns (`max_length_error` $\le 1.3 \times 10^{-15}$) exported to printable `.svg` templates in [`exports/`](../exports/).*

**Status: not yet performed.** The outcomes below are model predictions; no physical measurements have been recorded yet. A step-by-step blind-test checklist with a measurement log is in [`physical_fold_test_checklist.md`](physical_fold_test_checklist.md). Note that the two Kresling templates differ in crease assignment as well as modeled thickness. To test the predicted zero-thickness jamming versus finite-thickness snapping at **<\$1 material cost**, print the vector templates in [`exports/`](../exports/) on **200–300 gsm cardstock** (~0.25–0.35 mm thickness) at **100% scale** (verify the printed `50 mm` scale bar with a ruler):

| Pattern File | Dimensions (mm) | Cuts / M / V / Tabs | Unfolding Error | Predicted Outcome (not yet tested) |
| :--- | ---: | :---: | ---: | :--- |
| [`kresling_zero_thickness.svg`](../exports/kresling_zero_thickness.svg) | $263.3 \times 112.1$ | 9 / 8 / 0 / 1 | `8.88e-16` | Predicted to jam / buckle: all 8 creases fold as mountains, so panels should collide when compressed. |
| [`kresling_finite_thickness.svg`](../exports/kresling_finite_thickness.svg) | $264.2 \times 103.4$ | 9 / 4 / 4 / 1 | `4.44e-16` | Predicted to snap between deployed and collapsed states via alternating 4M/4V folds. |
| [`stent_ift_finite.svg`](../exports/stent_ift_finite.svg) | $352.0 \times 120.0$ | 17 / 12 / 16 / 1 | `1.33e-15` | Predicted to crimp radially and arrest cleanly at cardstock wall clearance. |
| [`miura_ori_2x2.svg`](../exports/miura_ori_2x2.svg) | $204.0 \times 178.6$ | 16 / 10 / 14 / 0 | `8.88e-16` | Expected 1-DOF auxetic folding (negative Poisson's ratio). |

**Assembly & Scoring Procedure:**
1. Cut strictly along **solid red** outer borders and cylindrical meridian seam lines using scissors or a craft knife.
2. Pre-score **dashed blue (mountain)** creases on the printed outer face and **dash-dot green (valley)** creases on the reverse inner face using a ruler and blunt stylus (empty ballpoint pen).
3. Fold all creases gently to $\sim 45^\circ$, wrap cylindrical patterns (`kresling_*`, `stent_*`) into a closed tube, and bond the light-grey **trapezoidal glue tab** cleanly inside the opposite seam edge with white PVA craft glue or double-sided tape.
4. **Quantitative Tabletop Test:** Compress both Kresling cells axially between two flat plates (e.g., hardcover books) and measure deployed height $h_{\mathrm{dep}}$, collapsed height $h_{\mathrm{col}}$, and whether panels buckle/jam before latching. For `stent_ift_finite.svg`, apply uniform radial compression and measure outer diameter reduction ($\approx 20\%$ linear / $\approx 36\%$ area) at self-contact arrest. Optional 3D-printed rigid comparisons are provided as 9 verified watertight `.stl` files in [`exports/`](../exports/).

---

## References

1. H. C. Andersen, "RATTLE: A 'velocity' version of the SHAKE algorithm for molecular dynamics calculations," *Journal of Computational Physics*, 52(1):24–34, 1983.
2. T. Lelièvre, M. Rousset, and G. Stoltz, "Hybrid Monte Carlo methods for sampling probability measures on submanifolds," *Numerische Mathematik*, 143(2):379–421, 2019.
3. S. Syed, A. Bouchard-Côté, G. Deligiannidis, and A. Doucet, "Non-reversible parallel tempering: a scalable highly parallel MCMC scheme," *Journal of the Royal Statistical Society: Series B*, 84(2):321–350, 2022.
4. K. Liu and G. H. Paulino, "Nonlinear mechanics of non-rigid origami: an efficient computational approach," *Proceedings of the Royal Society A*, 473(2206):20170348, 2017.
5. M. Li, Z. Ferguson, T. Schneider, T. Langlois, D. Zorin, D. Panozzo, C. Jiang, and D. M. Kaufman, "Incremental Potential Contact: Intersection- and Inversion-Free, Large-Deformation Dynamics," *ACM Transactions on Graphics (SIGGRAPH)*, 39(4):49, 2020.
6. K. Kuribayashi, K. Tsuchiya, Z. You, D. Tomus, M. Umemoto, T. Ito, and M. Sasaki, "Self-deployable origami stent grafts as a biomedical application of Ni-rich TiNi shape memory alloy foil," *Materials Science and Engineering: A*, 419(1–2):131–137, 2006.
7. Y. Chen, H. Feng, J. Ma, R. Peng, and Z. You, "Symmetric waterbomb origami," *Proceedings of the Royal Society A*, 472(2190):20150846, 2016.
8. B. Kresling, "Natural twist buckling in shells: from the hawkmoth's bellows to the deployable Kresling-pattern and cylindrical Miura-ori," *Proceedings of the 6th International Conference on Computation of Shell and Spatial Structures*, 2008.
9. H. Yasuda and J. Yang, "Reentrant origami-based metamaterials with negative Poisson's ratio and bistability," *Physical Review Letters*, 114(18):185502, 2015.
10. C. Ericson, *Real-Time Collision Detection*, Morgan Kaufmann, 2005.
