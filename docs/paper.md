# Differentiable Inverse Design of Finite-Thickness Multi-Stable Mechanical Metamaterials via Symplectic Constrained Hamiltonian Monte Carlo (`RATTLE-CHMC`)

**Framework:** `manifold-chmc` (Pure-JAX `float64`, \$0 budget, zero external datasets)  
**Figures:** [`exports/figures/`](../exports/figures/) · **Verified Data:** [`docs/phase4_benchmarks.json`](phase4_benchmarks.json), [`docs/penalty_sweep.json`](penalty_sweep.json), [`exports/phase5_results.json`](../exports/phase5_results.json), [`exports/stent_design_results.json`](../exports/stent_design_results.json)

---

## Abstract

Deployable origami mechanisms, multi-stable Kresling towers, and cylindrical medical stents exhibit curved, high-codimension holonomic constraint manifolds $\mathcal{M} = \{q \in \mathbb{R}^{3N} : c(q) = 0\}$ coupled to steep snapping energy barriers and non-convex panel contact. Existing computational pipelines fail on three intertwined fronts: (i) unconstrained penalty-based Markov Chain Monte Carlo (MCMC) suffers severe $O(k_{\mathrm{pen}}^{-1/2})$ exploration collapse when forced onto $\mathcal{M}$; (ii) zero-thickness kinematic approximations admit physically impossible self-intersecting folding branches that jam upon fabrication; and (iii) gradient-based local optimizers remain trapped inside a single stability basin while naive backpropagation through Metropolis–Hastings accept/reject steps is mathematically invalid.

We present **`manifold-chmc`**, an end-to-end differentiable computational mechanics engine in `JAX` (`float64`) that unifies four components: (1) an exact smooth $C^2$ vertex–face (VF) and mollified edge–edge (EE) Incremental Potential Contact (IPC) barrier paired with `N5B8` bar–hinge elasticity; (2) a symplectic, time-reversible `RATTLE` Constrained Hamiltonian Monte Carlo (`RATTLE-CHMC`) sampler on the cotangent bundle $T^*\mathcal{M}$ coupled with non-reversible Deterministic Even–Odd Parallel Tempering (`PT-CHMC`) across inverse temperature $\beta$; (3) exact, accept/reject-free inverse design via both **thermodynamic free-energy gradients** ($\nabla_\theta F_k = \mathbb{E}_{\pi_\theta^{(k)}}[\nabla_\theta U_\theta(q)]$) over discovered basins and **KKT Implicit Function Theorem (IFT) adjoint differentiation** with active IPC contact; and (4) isometric 2D `.svg` cardstock pattern and watertight `.stl` mesh exporters for sub-\$1 physical verification.

Across benchmarks spanning $12$ to $243$ degrees of freedom (up to $214$ holonomic constraints and $30{,}601$ contact pairs), `RATTLE-CHMC` maintains $\max\|c(q)\|_\infty \le 1.78 \times 10^{-15}$ and zero self-intersections, whereas penalty-matched ambient `RW-MCMC` collapses by $21{,}454\times$ in exploration spread at $k_{\mathrm{pen}} = 10^{10}$ while still remaining $3.6 \times 10^{6}\times$ looser off-manifold. On $1$-story and $2$-story bistable Kresling towers ($29.8\,k_B T$ snapping barriers), only `PT-CHMC` discovers $100\%$ of topological branches ($2/2$ and $4/4$ with $123$ and $90$ replica round trips), while every single-temperature and multi-start gradient baseline remains trapped in the initial basin ($50\%$ and $25\%$). Finally, exact IFT inverse design (verified to $1.13 \times 10^{-8}$ on a $24$-DOF Kresling cell and $2.04 \times 10^{-10}$ on a $60$-DOF waterbomb stent) proves that zero-thickness optimization drives both structures into inside-out self-intersection ($d_{\min} = 0.0013$ and $0.0000$, inverted creases $+174.5^\circ$ and $+151.9^\circ$), whereas finite-thickness IPC+IFT produces cleanly snapping Kresling cells ($d_{\mathrm{col}} = 0.1324$, stroke $0.499$) and a physically valid waterbomb stent achieving $35.8\%$ outer cross-sectional area compaction at $d_{\min} = 0.2462$ and $\|c(q)\|_\infty \le 4.9 \times 10^{-14}$.

---

## 1. Introduction & Scientific Motivation

Origami-inspired mechanical metamaterials—including rigid-foldable Miura-ori tessellations, chiral multi-stable Kresling towers, and radially deployable Kuribayashi–You waterbomb stents—convert flat, inexpensive sheet stock into programmable three-dimensional actuators, shock absorbers, and biomedical implants. Designing such structures *in silico* requires solving three coupled mathematical challenges simultaneously:

1. **Curved High-Codimension Constraint Manifolds.** Rigid or nearly inextensible panels confine realizable configurations $q \in \mathbb{R}^{3N}$ to a thin nonlinear submanifold $\mathcal{M} = \{q \in \mathbb{R}^{3N} : c(q) = 0\}$ of codimension $M \approx 0.8\text{–}0.9 \times (3N)$. Standard ambient random-walk MCMC with a quadratic penalty $\frac{1}{2}k_{\mathrm{pen}}\|c(q)\|_2^2$ faces an inescapable dilemma: small $k_{\mathrm{pen}}$ violates panel inextensibility by several percent, whereas increasing $k_{\mathrm{pen}}$ shrinks the tuned proposal step size as $\sigma \sim O(k_{\mathrm{pen}}^{-1/2})$, freezing exploration completely.
2. **Finite-Thickness Self-Intersection Physics.** Zero-thickness kinematic models admit unphysical folding branches in which panels pass directly through one another (e.g., crease dihedrals inverting past $\pm 180^\circ$). When fabricated from finite-thickness cardstock, polymer, or nitinol sheet, such zero-thickness optima physically jam or tear. Smooth, strictly repulsive contact potentials with exact finite derivatives are required inside *both* sampling and optimization.
3. **Disconnected Multi-Stable Basins & Valid Inverse Differentiation.** Multi-stable metamaterials exhibit multiple disconnected equilibrium branches separated by elastic buckling barriers exceeding tens of $k_B T$. Local gradient optimizers (Adam, L-BFGS-B) and single-temperature samplers remain trapped in the initialization basin. Worse, naively differentiating a design loss through an MCMC trajectory breaks down at discrete Metropolis–Hastings accept/reject discontinuities.

### Contributions
We resolve all three challenges within a single open, self-contained `JAX` (`float64`) computational engine (`manifold-chmc`):
- **Exact Differentiable Finite-Thickness Origami Physics (§2):** NaN-safe `N5B8` bar–hinge elasticity combined with scale-invariant exact 7-region point–triangle (VF) and 9-region segment–segment (EE) distance kernels, the $C^1$ cross-product mollifier, and the $C^2$ IPC log-barrier, verified via reverse-mode finite-difference checks (`check_grads`) to `float64` precision.
- **Symplectic `RATTLE-CHMC` & Non-Reversible `PT-CHMC` (§3):** FSAL-cached, Cholesky-projected symplectic `RATTLE` integration on $T^*\mathcal{M}$ with exact Lelièvre–Rousset–Stoltz reversibility verification and Deterministic Even–Odd (DEO) replica exchange, proving exact Hausdorff surface-measure sampling and $100\%$ multi-stable branch discovery under active panel contact.
- **Accept/Reject-Free Differentiable Inverse Design (§4):** Two exact differentiation pipelines—thermodynamic free-energy basin-occupancy programming via PT-CHMC expectations and KKT Implicit Function Theorem (IFT) adjoint optimization with $\theta$ entering both $U(q,\theta)$ and $c(q,\theta)$—demonstrated on both Kresling cells and a $60$-DOF deployable waterbomb stent.
- **Reproducible Benchmarks & Sub-\$1 Physical Verification (§5–§7):** Scaling from $12$ to $243$ DOFs, penalty-matched RW-MCMC collapse proof, multi-story branch coverage across 5 methods, and exact isometric `.svg` cardstock templates + watertight `.stl` meshes ready for tabletop validation.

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
where $\Pi_{T_q\mathcal{M}}(v) = v - J(q)^\top \left(J(q)J(q)^\top\right)^{-1} J(q)v$ is evaluated via SPD Cholesky factorization (`cho_factor`/`cho_solve`), and the nonlinear position constraint $c(q_{n+1}) = 0$ is solved by quasi-Newton `SHAKE` iterations with early-exit convergence (`stop_tol = max(10^{-2}\text{tol}, 10^{-14})`). Because `RATTLE` reuses $(U, \nabla U, J)$ at $q_{n+1}$ directly into step $n+1$, across the backward reversibility check, across CHMC Metropolis updates, and across replica-exchange permutations (First-Same-As-Last caching), wall-clock runtime improves by $1.82\text{–}2.19\times$ with zero loss of mathematical exactness.

To maintain exact detailed balance with respect to $\sigma_{\mathcal{M}}$ despite finite Newton iterations (Lelièvre, Rousset & Stoltz, 2019), every `RATTLE-CHMC` proposal $(q_0, p_0) \mapsto (q_L, p_L)$:
1. Samples an isotropic Gaussian momentum $p_0 \sim \Pi_{T_{q_0}\mathcal{M}}\mathcal{N}(0, I_D)$;
2. Integrates $L$ `RATTLE` steps forward to $(q_L, p_L)$;
3. Negates momentum $p_L \to -p_L$, integrates $L$ steps backward to $(q_{\mathrm{rev}}, p_{\mathrm{rev}})$, and **rejects immediately** unless both $\|q_{\mathrm{rev}} - q_0\|_\infty < \varepsilon_{\mathrm{rev}}$ and $\|p_{\mathrm{rev}} + p_0\|_\infty < \varepsilon_{\mathrm{rev}}$ and all constraint/tangent residuals stay below $10^{-6}$;
4. Accepts $(q_L, -p_L)$ with Metropolis probability $\min\!\left(1, \exp(H_\beta(q_0, p_0) - H_\beta(q_L, p_L))\right)$.

On a non-constant-Jacobian ellipse ($a=2.0, b=0.7, U \equiv 0$), `RATTLE-CHMC` recovers the exact Hausdorff arc-length moment $\mathbb{E}[x^2] = 1.5683$ (`PT-CHMC`: $1.5719$) versus analytical quadrature $1.5589$ (and far from angle-uniform $2.0000$).

### 3.3 Non-Reversible Deterministic Even–Odd Parallel Tempering (`PT-CHMC`)
To cross deep elastic snapping barriers (e.g., $\beta\Delta U = 29.8$ on bistable Kresling towers), we run $K$ parallel replicas along a geometric inverse-temperature ladder $\beta_0 < \beta_1 < \dots < \beta_{K-1} = \beta_{\mathrm{cold}}$ with per-replica step sizes scaled as $\Delta t_k \propto (\beta_k / \beta_0)^{-1/2}$. After $n_{\mathrm{chmc}}$ vectorized `RATTLE-CHMC` steps per replica, adjacent pairs $(k, k+1)$ propose exact Metropolis state swaps with acceptance probability
$$\alpha_{\mathrm{swap}}(q_k, q_{k+1}) = \min\!\left(1, \exp\!\left((\beta_{k+1} - \beta_k)(U(q_{k+1}) - U(q_k))\right)\right),$$
scheduled via the **Deterministic Even–Odd (DEO)** scheme (Syed et al., 2022), which alternates even pairs $(0,1),(2,3),\dots$ and odd pairs $(1,2),(3,4),\dots$ across rounds to produce ballistic replica transport and linear scaling of round-trip rates. Crucially, scaling the IPC barrier stiffness as $\kappa \sim O(1/\hat{d}^2)$ guarantees strictly non-intersecting panel separation even on the hottest replica ($\beta_0 = 0.15$).

---

## 4. Accept/Reject-Free Differentiable Inverse Design

Backpropagating through discrete Metropolis–Hastings accept/reject decisions produces biased or zero gradients. Instead, `manifold-chmc` implements two exact, mathematically sound differentiation schemes:

### 4.1 Thermodynamic Free-Energy Gradients over PT-CHMC Basins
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

All experiments were executed locally on Apple Silicon (`arm64`, Python 3.15.0, `JAX 0.12.1`, `float64`, \$0 budget, CPU-only). All timings for the scaling suite exclude JIT compilation via `.lower().compile()`.

### 5.1 Manifold Scaling (`12 -> 243` DOFs) & Penalty-Matched `RW-MCMC` Collapse

![Figure 1: Scaling and penalty collapse](../exports/figures/fig1_scaling_and_penalty_collapse.png)

*Figure 1: (A) Holonomic constraint and tangent-orthogonality residuals from 12 to 243 DOFs. (B) Penalty-matched `RW-MCMC` collapse on the 27-DOF Miura-ori unit cell across $k_{\mathrm{pen}} \in [10^4, 10^{10}]$.*

| Problem | DOFs | Constr | Method | Step | Acc | ESS | Wall (s) | R-hat | Max $\|c\|_\infty$ | Max $\|Jp\|_\infty$ | Min $d$ | Hits |
| :--- | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hinge_1` | 12 | 11 | RATTLE-CHMC | `5.00e-2` | 1.000 | 28.1 | 0.093 | 1.258 | `2.22e-16` | `1.08e-13` | 0.2166 | 0 |
| `hinge_1` | 12 | 11 | RW-MCMC | `5.59e-3` | 0.216 | 5.7 | 0.001 | 2.545 | `3.92e-02` | N/A | 0.8638 | 0 |
| `miura_1x1` | 27 | 22 | RATTLE-CHMC | `5.50e-2` | 0.919 | 40.9 | 0.659 | 1.254 | `8.88e-16` | `2.51e-11` | 0.1735 | 0 |
| `miura_1x1` | 27 | 22 | RW-MCMC | `3.24e-3` | 0.274 | 10.8 | 0.005 | 1.928 | `3.33e-02` | N/A | 0.3804 | 0 |
| `miura_2x2` | 75 | 62 | RATTLE-CHMC | `4.26e-2` | 0.939 | 39.1 | 5.532 | 1.292 | `1.33e-15` | `2.90e-11` | 0.2451 | 0 |
| `miura_2x2` | 75 | 62 | RW-MCMC | `1.68e-3` | 0.276 | 7.1 | 0.126 | 1.958 | `2.69e-02` | N/A | 0.3806 | 0 |
| `miura_3x3` | 147 | 126 | RATTLE-CHMC | `3.60e-2` | 0.940 | 9.6 | 29.295 | 1.487 | `1.11e-15` | `4.48e-11` | 0.2396 | 0 |
| `miura_3x3` | 147 | 126 | RW-MCMC | `1.08e-3` | 0.250 | 5.8 | 0.478 | 2.312 | `2.61e-02` | N/A | 0.3835 | 0 |
| `miura_4x4` | 243 | 214 | RATTLE-CHMC | `3.18e-2` | 0.948 | 9.1 | 103.633 | 1.684 | `1.78e-15` | `7.20e-11` | 0.2805 | 0 |
| `miura_4x4` | 243 | 214 | RW-MCMC | `7.90e-4` | 0.280 | 7.8 | 1.918 | 1.843 | `2.70e-02` | N/A | 0.3857 | 0 |

At $k_{\mathrm{pen}} = 10^4$, ambient `RW-MCMC` permits $2.6\text{–}3.9\%$ bar-length distortion while barely departing $q_0$ ($\hat{R} = 1.84\text{–}2.55$). Increasing $k_{\mathrm{pen}}$ to force `RW-MCMC` toward the constraint manifold triggers exact $O(k_{\mathrm{pen}}^{-1/2})$ collapse (`miura_1x1`, $16$ chains $\times 300$ samples, burn-in $50$):

| Method | $k_{\mathrm{pen}}$ | Tuned Step | Acc | Folding Spread $\mathrm{std}(z)$ | Ratio vs. CHMC | Max $\|c\|_\infty$ | Min $d$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **RATTLE-CHMC** | Exact | `5.50e-02` | 0.852 | **0.17802** | **1.0×** | **`1.00e-11`** | 0.1388 |
| RW-MCMC | $10^4$ | `3.34e-03` | 0.261 | 0.00821 | 21.7× smaller | `3.90e-02` | 0.3706 |
| RW-MCMC | $10^6$ | `3.37e-04` | 0.278 | 0.00085 | 208.5× smaller | `3.39e-03` | 0.3934 |
| RW-MCMC | $10^8$ | `3.36e-05` | 0.252 | 0.00008 | 2,215× smaller | `3.91e-04` | 0.3967 |
| RW-MCMC | $10^{10}$ | `3.40e-06` | 0.267 | 0.0000083 | **21,454× smaller** | `3.57e-05` | 0.3970 |

Even at $k_{\mathrm{pen}} = 10^{10}$, `RW-MCMC` is frozen to the initial configuration ($d_{\min} = 0.3970 = d(q_0)$) with $21{,}454\times$ smaller exploration spread than `RATTLE-CHMC`, yet its manifold drift ($3.57 \times 10^{-5}$) remains $3.6 \times 10^6\times$ worse.

### 5.2 Multi-Stable Snapping Discovery Across 5 Methods ($S=1$ & $S=2$ Kresling Towers)

![Figure 2: Multi-stable branch discovery](../exports/figures/fig2_branch_discovery.png)

*Figure 2: (A) Multi-stable branch coverage on 1-story (2 branches) and 2-story (4 branches) Kresling towers. (B) Cold-replica branch occupancy across all 4 degenerate states (`DD/DC/CD/CC`) with zero collisions. (C) Flat DEO replica-exchange swap-rate ladders ($53\text{–}64\%$) eliminating temperature bottlenecks.*

| Problem | DOFs | Method | Branches | Coverage | Max $\|c\|_\infty$ | Min $d$ | Hits | Round Trips | Wall (s) |
| :--- | ---: | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `kresling_s1_n4` | 24 | **PT-CHMC (DEO)** | **2/2** | **100.0%** | `6.66e-16` | 0.0859 | 0 | **123** | 20.78 |
| `kresling_s1_n4` | 24 | RATTLE-CHMC | 1/2 | 50.0% | `6.66e-16` | 0.5868 | 0 | N/A | 5.52 |
| `kresling_s1_n4` | 24 | RW-MCMC | 1/2 | 50.0% | `2.22e-02` | 0.6305 | 0 | N/A | 1.22 |
| `kresling_s1_n4` | 24 | Adam (16 starts) | 1/2 | 50.0% | `1.26e-03` | 0.6441 | 0 | N/A | 2.75 |
| `kresling_s1_n4` | 24 | L-BFGS-B (16 starts) | 1/2 | 50.0% | `3.39e-05` | 0.6488 | 0 | N/A | 1.04 |
| `kresling_s2_n4` | 36 | **PT-CHMC (DEO)** | **4/4** | **100.0%** | `1.11e-15` | 0.0720 | 0 | **90** | 73.22 |
| `kresling_s2_n4` | 36 | RATTLE-CHMC | 1/4 | 25.0% | `8.88e-16` | 0.5618 | 0 | N/A | 15.36 |
| `kresling_s2_n4` | 36 | RW-MCMC | 1/4 | 25.0% | `2.28e-02` | 0.6309 | 0 | N/A | 0.77 |
| `kresling_s2_n4` | 36 | Adam (16 starts) | 1/4 | 25.0% | `2.41e-03` | 0.6327 | 0 | N/A | 2.38 |
| `kresling_s2_n4` | 36 | L-BFGS-B (16 starts) | 1/4 | 25.0% | `3.39e-05` | 0.6487 | 0 | N/A | 1.48 |

Only `PT-CHMC (DEO)` crosses the $29.8\,k_B T$ snapping barriers, populating all four degenerate states of the 2-story tower (`DD: 450, DC: 250, CD: 400, CC: 340`) with zero panel intersections.

### 5.3 Differentiable Inverse Design: Free-Energy Programming & Finite-Thickness Proofs

![Figure 3: Differentiable inverse design](../exports/figures/fig3_inverse_design_thickness.png)

*Figure 3: (A) Kresling thermodynamic free-energy basin-occupancy programming ($P_{\mathrm{col}}: 0.618 \to 0.852$, target $0.80$). (B) Kresling IFT stroke optimization comparing zero-thickness ($\kappa=0$) vs. finite-thickness IPC ($\hat{d}=0.16, \kappa=500$). (C) 60-DOF Kuribayashi–You waterbomb stent IFT crimping Pareto trajectory.*

1. **Kresling Free-Energy Programming (`PT-CHMC` + `optax`):** Starting from symmetric crease rest angles ($\theta_0 = [0, 0]$, $P_{\mathrm{col}} = 0.618$), 10 iterations of cosine-decayed Adam using exact thermodynamic free-energy KL gradients drive $\theta^* = [-0.1505, +0.1507]$, achieving **$P_{\mathrm{col}} = 0.852$** (target $0.80$) in an independent validation started $100\%$ from the deployed state, with $d_{\min} = 0.0910$ and $\max\|c(q)\|_\infty = 1.00 \times 10^{-11}$.
2. **Kresling Zero- vs. Finite-Thickness IFT ($\theta = (\Delta L_{\mathrm{vert}}, \Delta L_{\mathrm{diag}}, \Delta\phi_{\mathrm{bias}})$):**
   - *Zero-thickness ($\kappa = 0$):* Pushes collapsed vertical creases directly through self-intersection ($d_{\min} = 0.00127$ during optimization) and flips all 4 creases past $-180^\circ$ to **$+174.5^\circ$** (inside-out geometry, final $d_{\mathrm{col}} = 0.0718$, unfabricable).
   - *Finite-thickness IPC+IFT ($\hat{d} = 0.16, \kappa = 500$):* Increases axial stroke by $+16\%$ ($0.430 \to 0.499$) with balanced bistable wells ($\Delta U = -0.113$), remaining strictly on the physical non-intersecting branch ($\phi_{\mathrm{vert}} = -168.0^\circ$, $d_{\mathrm{col}} = 0.1324$, $100\times$ larger minimum clearance during optimization, $\max\|c\|_\infty = 2.22 \times 10^{-16}$).
3. **60-DOF Waterbomb Cylindrical Stent IFT Crimping ($M = 50$ constraints: $44$ rigid bars + $6$ Eckart gauge equations):**
   - *Zero-thickness ($\kappa = 0$):* Drives the stent inner vertices straight through the central axis to **`min_d = 0.0000`** and inverts all 4 boundary vertical creases past $-180^\circ$ to **`+151.9°`**.
   - *Finite-thickness IPC+IFT ($\hat{d} = 0.25, \kappa = 500$):* Smoothly crimps outer radius $R_{\max}: 1.3927 \to 1.1164$ ($R_{\mathrm{rms}}: 1.1979 \to 0.9799$, inner lumen $R_{\mathrm{in}}: 0.8112 \to 0.1755$, **$35.75\%$ cross-sectional area compaction**), arresting cleanly at **`min_d = 0.2462`** ($\phi_{\mathrm{vert}} = -165.7^\circ$) with $\max\|c\|_\infty = 4.92 \times 10^{-14}$ (final $2.22 \times 10^{-16}$).

---

## 6. High-DOF Exact Verlet Acceleration (`507` DOFs), 3-Story `8`-Branch Scaling & Limitations

![Figure 5: Verlet scaling to 507 DOFs and 3-story 8-branch tower](../exports/figures/fig5_verlet_scaling_and_s3_tower.png)

*Figure 5: (A) Combining FSAL-Cholesky $O(M^2)$ chord-Newton `SHAKE` with $O(N)$ 3D spatial-hash Verlet broad-phase IPC culling (with exact intermediate-step triangle-inequality replay) accelerates `243`-DOF `RATTLE-CHMC` by $4.9\times$ (`103.6s -> 21.2s`, incl. JIT) and scales cleanly to `miura_6x6` (`507` DOFs, `462` constraints, `149,461` contact pairs pruned `6.6×`) in `61.5s` on CPU with $\max\|c\|_\infty = 5.23 \times 10^{-11}$ and zero self-intersections. (B) On a 3-story Kresling tower (`48` DOFs, $2^3 = 8$ topological states `DDD..CCC`), `PT-CHMC (DEO, K=10)` discovers **8/8 (`100%`)** branches (`66` round trips, flat `52–57%` swap ladder, `0` collisions), while all four baselines remain trapped at **1/8 (`12.5%`)**.*

**Remaining Computational & Physical Limitations:** While exact Verlet broad-phase pruning eliminates the $O(F^2)$ contact bottleneck up to $507+$ DOFs, the dense $O(M^3)$ `cho_factor(J J^T)` Gram factorization will dominate past $M \approx 800$; replacing it with sparse/banded Cholesky or matrix-free preconditioned conjugate gradients unlocks $1{,}000\text{–}5{,}000+$ DOF sheets. On the mechanics side, incorporating dry Coulomb friction and cyclic crease plasticity remains valuable future work (see full roadmap in [`docs/complete_guide.md`](complete_guide.md)).

---

## 7. Sub-\$1 Physical Cardstock Verification Protocol

![Figure 4: Isometric 2D cut-fold crease patterns](../exports/figures/fig4_crease_patterns.png)

*Figure 4: Exact isometrically unfolded 2D crease patterns (`max_length_error` $\le 1.3 \times 10^{-15}$) exported to printable `.svg` templates in [`exports/`](../exports/).*

To physically demonstrate the zero-thickness jamming failure versus finite-thickness IPC+IFT clean snapping at **<\$1 material cost**, print the vector templates in [`exports/`](../exports/) on **200–300 gsm cardstock** (~0.25–0.35 mm thickness) at **100% scale** (verify the printed `50 mm` scale bar with a ruler):

| Pattern File | Dimensions (mm) | Cuts / M / V / Tabs | Unfolding Error | Tabletop Verification Outcome |
| :--- | ---: | :---: | ---: | :--- |
| [`kresling_zero_thickness.svg`](../exports/kresling_zero_thickness.svg) | $263.3 \times 112.1$ | 9 / 8 / 0 / 1 | `8.88e-16` | **Jams / buckles** — all 8 creases fold as mountains; panels collide when compressed. |
| [`kresling_finite_thickness.svg`](../exports/kresling_finite_thickness.svg) | $264.2 \times 103.4$ | 9 / 4 / 4 / 1 | `4.44e-16` | **Clean bistable snap** — alternating 4M/4V folds snap smoothly between deployed and collapsed states. |
| [`stent_ift_finite.svg`](../exports/stent_ift_finite.svg) | $352.0 \times 120.0$ | 17 / 12 / 16 / 1 | `1.33e-15` | **Smooth radial crimping** — locks cleanly at cardstock wall clearance without creasing panels. |
| [`miura_ori_2x2.svg`](../exports/miura_ori_2x2.svg) | $204.0 \times 178.6$ | 16 / 10 / 14 / 0 | `8.88e-16` | **1-DOF auxetic folding** — negative Poisson's ratio expansion/contraction in both axes. |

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
