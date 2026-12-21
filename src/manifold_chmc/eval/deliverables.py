"""Generate ready-to-present & ready-to-print deliverables from verified JSON & figure assets.

Produces:
  1. ``exports/presentation_deck.html`` — Self-contained 15-slide (12 main + 3 Q&A) interactive
     HTML5 presentation deck with embedded Figures 1-6 and clean PDF print styles.
  2. ``exports/poster_48x36.{pdf,png,svg}`` — Tri-fold 48" x 36" ISEF scientific poster board.
  3. ``exports/paper_overleaf.zip`` — One-click Overleaf upload bundle (paper.tex + figures/).
  4. ``exports/paper_preview.html`` — Standalone styled academic HTML preview of docs/paper.md.
"""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path
import re
from typing import Dict, List, Tuple
import zipfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt


def _img_data_uri(path: Path) -> str:
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _load_metrics(root: Path) -> Dict[str, object]:
    p4 = json.loads((root / "docs/phase4_benchmarks.json").read_text(encoding="utf-8"))
    pen = json.loads((root / "docs/penalty_sweep.json").read_text(encoding="utf-8"))
    vj = json.loads((root / "docs/high_dof_verlet_scaling.json").read_text(encoding="utf-8"))
    s3 = json.loads((root / "docs/kresling_s3_branches.json").read_text(encoding="utf-8"))
    asym = json.loads((root / "docs/asymmetric_kresling.json").read_text(encoding="utf-8"))
    cb = json.loads((root / "exports/contact_baseline_comparison.json").read_text(encoding="utf-8"))
    p5 = json.loads((root / "exports/phase5_results.json").read_text(encoding="utf-8"))
    st = json.loads((root / "exports/stent_design_results.json").read_text(encoding="utf-8"))
    return {
        "p4": p4,
        "pen": pen,
        "vj": vj,
        "s3": s3,
        "asym": asym,
        "cb": cb,
        "p5": p5,
        "st": st,
    }


def build_presentation_deck_html(
    out_path: str | Path = "exports/presentation_deck.html",
    repo_root: str | Path = ".",
    author: str | None = None,
    affiliation: str | None = None,
) -> Path:
    """Build a self-contained 15-slide interactive HTML5 presentation deck (offline + print-to-PDF)."""
    root = Path(repo_root)
    m = _load_metrics(root)
    figs_dir = root / "exports/figures"
    f1 = _img_data_uri(figs_dir / "fig1_scaling_and_penalty_collapse.png")
    f2 = _img_data_uri(figs_dir / "fig2_branch_discovery.png")
    f3 = _img_data_uri(figs_dir / "fig3_inverse_design_thickness.png")
    f4 = _img_data_uri(figs_dir / "fig4_crease_patterns.png")
    f5 = _img_data_uri(figs_dir / "fig5_verlet_scaling_and_s3_tower.png")
    f6 = _img_data_uri(figs_dir / "fig6_extensions_validation.png")
    f7_p = figs_dir / "fig7_advanced_physics_and_logic.png"
    f7 = _img_data_uri(f7_p) if f7_p.exists() else ""
    adv_p = root / "exports/advanced_physics_results.json"
    adv = json.loads(adv_p.read_text(encoding="utf-8")) if adv_p.exists() else None
    author_line = ""
    if author or affiliation:
        parts = [html.escape(p) for p in (author, affiliation) if p]
        author_line = f'<p class="author-line">{" · ".join(parts)}</p>'

    # Dynamic headline metrics from real JSONs
    scaling = m["p4"]["scaling"]
    ch_rows = [r for r in scaling if r["method"] == "RATTLE-CHMC"]
    rw_rows = [r for r in scaling if r["method"] == "RW-MCMC"]
    min_rhat = min(r["rhat"] for r in ch_rows)
    max_rhat = max(r["rhat"] for r in ch_rows)
    esjd_ratios = [c["esjd_per_sec"] / r["esjd_per_sec"] for c, r in zip(ch_rows, rw_rows)]
    eref_ratios = [c["ess_ref_per_sec"] / r["ess_ref_per_sec"] for c, r in zip(ch_rows, rw_rows)]
    eref_wins = [x for x in eref_ratios if x >= 1.0]

    pen_ch = m["pen"]["penalty_sweep"][0]
    pen_rw10 = m["pen"]["penalty_sweep"][-1]
    pen_spread = pen_ch["obs_std"] / pen_rw10["obs_std"]
    pen_esjd = pen_ch["esjd_per_sec"] / pen_rw10["esjd_per_sec"]

    pt_s3 = m["s3"]["branches_s3"][0]
    sp_rows = [r for r in m["vj"].get("sparse_1000dof_scaling", []) if r["gram_solver"] == "banded_cholesky"]
    top_sp = max(sp_rows, key=lambda r: r["n_dofs"]) if sp_rows else m["vj"]["verlet_scaling"][-1]
    top_dofs = top_sp["n_dofs"]
    top_constr = top_sp["n_constraints"]
    top_pairs = top_sp["total_vf_pairs"] + top_sp["total_ee_pairs"]
    top_wall = top_sp["wall_time_incl_jit_s"]
    top_prune = top_sp["pair_reduction_factor"]

    k_same = m["p5"]["kresling_same_thick_physics_eval"]
    s_same = m["st"]["same_thick_physics_eval"]
    k_bal_ratio = abs(k_same["theta_zero_in_thick_physics"]["energy_gap"] / k_same["theta_ipc_in_thick_physics"]["energy_gap"])
    s_act_ratio = s_same["theta_zero_in_thick_physics"]["actuation_norm_sq"] / s_same["theta_ipc_in_thick_physics"]["actuation_norm_sq"]
    s_ipc_ratio = s_same["theta_zero_in_thick_physics"]["ipc_contact_energy"] / s_same["theta_ipc_in_thick_physics"]["ipc_contact_energy"]

    asym = m["asym"]
    asym_pool = [round(100 * p, 1) for p in asym["pooled_pt_chmc_probs"]]
    asym_lap = [round(100 * p, 1) for p in asym["manifold_laplace_free_energy_probs"]]

    slides_html = [
        # Slide 1: Title
        f"""
        <section class="slide title-slide active">
          <div class="pill">PURE-JAX (FLOAT64) · $0 BUDGET · ZERO EXTERNAL DATASETS</div>
          <h1>Differentiable Inverse Design of Finite-Thickness Multi-Stable Mechanical Metamaterials via Symplectic <code>RATTLE-CHMC</code></h1>
          <p class="subtitle">Curved Holonomic Constraint Manifolds · Smooth C² Panel Contact · Non-Reversible Parallel Tempering · Accept/Reject-Free Inverse Design</p>
          {author_line}
          <div class="badge-grid">
            <div class="badge"><div class="val">R&#770; ≤ {max_rhat:.3f}</div><div class="lbl">Converged 12→243 DOFs<br>{min(esjd_ratios):.0f}–{max(esjd_ratios):.0f}× faster ESJD/s</div></div>
            <div class="badge"><div class="val">{top_dofs:,} DOFs</div><div class="lbl">RCM-Banded Exact Verlet<br>{top_pairs//1000:,}k pairs · 0 collisions</div></div>
            <div class="badge"><div class="val">8/8 (100%)</div><div class="lbl">3-Story Kresling Snapping<br>vs. 1/8 PT-RW &amp; 4/8 L-BFGS-B</div></div>
            <div class="badge"><div class="val">{s_act_ratio:.2f}× Less Act.</div><div class="lbl">60-DOF Stent IPC+IFT<br>IFT err = 2.04×10⁻¹⁰</div></div>
          </div>
          <div class="footer-hint">Use ← / → arrow keys or buttons below to navigate · Press P for Print / PDF view</div>
        </section>""",
        # Slide 2: Motivation & 3 Failure Modes
        f"""
        <section class="slide">
          <h2>1. Why Existing Origami Metamaterial Simulators Fail</h2>
          <div class="three-col">
            <div class="card accent-red">
              <h3>Failure 1: Curved Manifold Collapse</h3>
              <p>Inextensible panels confine states to a nonlinear submanifold <b>M = {{q ∈ ℝ³ᴺ : c(q) = 0}}</b> of codimension ~85–90%.</p>
              <p>Ambient penalty RW-MCMC either violates bar lengths by <b>3.8–4.3%</b> or collapses step size as <b>O(k<sub>pen</sub><sup>−1/2</sup>)</b>—freezing exploration by <b>{pen_spread:,.0f}×</b> at k=10¹⁰.</p>
            </div>
            <div class="card accent-orange">
              <h3>Failure 2: Zero-Thickness Inversion</h3>
              <p>Zero-thickness kinematic models let panels pass through each other (creases inverting past −180° to +174.5° / +151.9°).</p>
              <p>Evaluated in real thick-panel physics, zero-thickness optima destroy Kresling bistability (<b>ΔU = +64.6</b>) and waste <b>{s_act_ratio:.2f}×</b> stent actuation effort.</p>
            </div>
            <div class="card accent-blue">
              <h3>Failure 3: Trapped Basins &amp; Broken Grads</h3>
              <p>Snapping barriers (~30 k<sub>B</sub>T per story) trap local optimizers, single-temp samplers, and even tempered ambient <code>PT-RW-MCMC</code>.</p>
              <p>Naive backpropagation through discrete Metropolis–Hastings accept/reject steps yields biased or zero gradients.</p>
            </div>
          </div>
          <div class="callout"><b>Core Breakthrough:</b> Unify exact C² finite-thickness contact, symplectic cotangent-bundle sampling (<code>RATTLE-CHMC</code> + <code>PT-CHMC</code>), and accept/reject-free inverse design in one pure-JAX <code>float64</code> engine.</div>
        </section>""",
        # Slide 3: Physics
        """
        <section class="slide">
          <h2>2. Differentiable Finite-Thickness Origami Mechanics</h2>
          <div class="two-col">
            <div class="card">
              <h3>NaN-Safe N5B8 Bar–Hinge Elasticity</h3>
              <div class="eq">U<sub>el</sub>(q) = ½ Σ k<sub>e</sub>(√(‖q<sub>v</sub>−q<sub>u</sub>‖² + 10⁻¹⁸) − L<sub>e</sub>⁰)² + ½ Σ k<sub>h</sub> wrap(φ<sub>h</sub>(q) − φ<sub>h</sub>⁰)²</div>
              <ul>
                <li>Branch-cut-free wrapped dihedral angle via <code>atan2(sin δ, cos δ)</code>.</li>
                <li>Double-<code>where</code> predicate (<code>x²+y² &gt; 10⁻⁴⁸</code>) eliminates degenerate-triangle NaNs.</li>
                <li>Parameterized Miura-ori tessellations, multi-story Kresling towers, and Kuribayashi–You waterbomb stents.</li>
              </ul>
            </div>
            <div class="card">
              <h3>Smooth C² VF/EE IPC Contact Barrier</h3>
              <div class="eq">b(d; d&#770;, κ) = −κ (d − d&#770;)² ln(d / d&#770;) &nbsp; (0 &lt; d &lt; d&#770;)</div>
              <ul>
                <li>Exact 7-region point–triangle (VF) &amp; 9-region segment–segment (EE) distances: match exact QP to <b>9.02×10⁻¹³</b> (VF) &amp; <b>2.67×10⁻¹⁵</b> (EE).</li>
                <li>C¹ cross-product edge–edge mollifier removes parallel-edge kinks.</li>
                <li>Passes <code>jax.test_util.check_grads</code> (<code>float64</code>, rtol=10⁻⁵) across active meshes up to 96 DOFs.</li>
              </ul>
            </div>
          </div>
        </section>""",
        # Slide 4: Symplectic RATTLE-CHMC
        """
        <section class="slide">
          <h2>3. Symplectic <code>RATTLE-CHMC</code> &amp; Exact Hausdorff Measure on T*M</h2>
          <div class="two-col">
            <div class="card">
              <h3>Cotangent-Bundle Hamiltonian Dynamics</h3>
              <div class="eq">H<sub>β</sub>(q, p) = β U(q) + ½ ‖p‖², &nbsp; c(q) = 0, &nbsp; J(q)p = 0</div>
              <ul>
                <li><b>FSAL-Cholesky Chord-Newton SHAKE:</b> reuses (U, ∇U, J, L) across leapfrog steps, backward checks, MH steps &amp; swaps (<b>1.82–2.19×</b> exact speedup).</li>
                <li><b>Lelièvre–Rousset–Stoltz reversibility check:</b> rejects unless forward-backward (q, p) match within 10⁻⁵, ensuring exact detailed balance.</li>
                <li><b>State-independent ±20% step jitter:</b> eliminates fixed-period U-turn resonances while preserving detailed balance.</li>
              </ul>
            </div>
            <div class="card accent-blue">
              <h3>Curved-Manifold Exactness Proof (Ellipse)</h3>
              <p>On an anisotropic ellipse (a=2.0, b=0.7, U ≡ 0), exact arc-length Hausdorff measure gives <b>E[x²] = 1.5589</b> (naive angle-uniform gives <b>2.0000</b>).</p>
              <table class="mini-tbl">
                <tr><th>Sampler</th><th>E[x²]</th><th>Max |c(q)|</th></tr>
                <tr><td>Exact Quadrature</td><td><b>1.5589</b></td><td>0</td></tr>
                <tr><td>RATTLE-CHMC</td><td><b>1.5683</b></td><td>&lt; 10⁻¹¹</td></tr>
                <tr><td>PT-CHMC (DEO)</td><td><b>1.5719</b></td><td>&lt; 10⁻¹¹</td></tr>
                <tr><td>Angle-Uniform (wrong)</td><td>2.0000</td><td>0</td></tr>
              </table>
            </div>
          </div>
        </section>""",
        # Slide 5: Figure 1
        f"""
        <section class="slide">
          <h2>4. Converged Scaling (12→243 DOFs) &amp; Penalty-Matched Collapse</h2>
          <img class="fig-img" src="{f1}" alt="Figure 1: Scaling and penalty collapse"/>
          <div class="takeaway-row">
            <span><b>All 7 sizes converged:</b> R&#770; = {min_rhat:.3f}–{max_rhat:.3f} (RW: 1.68–3.00)</span>
            <span><b>Fair exact-target wins:</b> {min(esjd_ratios):.0f}–{max(esjd_ratios):.0f}× ESJD/s (all 7) · {min(eref_wins):.1f}–{max(eref_wins):.1f}× ESS<sub>ref</sub>/s (6/7; 6.2× at 50× matched 27-DOF)</span>
            <span><b>Penalty collapse (k=10¹⁰):</b> {pen_spread:,.0f}× spread · {pen_esjd:.1e}× ESJD/s</span>
          </div>
        </section>""",
        # Slide 6: Figure 5
        f"""
        <section class="slide">
          <h2>5. Exact Verlet Broad-Phase &amp; 3-Story 8-Branch Snapping Discovery</h2>
          <img class="fig-img" src="{f5}" alt="Figure 5: Verlet scaling and 3-story tower"/>
          <div class="takeaway-row">
            <span><b>Triangle-inequality exact Verlet replay:</b> 4.9× faster at 243 DOFs · 507 DOFs in 61.5s</span>
            <span><b>3-Story Kresling (8 branches):</b> PT-CHMC visits 8/8 ({pt_s3['round_trips']} RT, 0 hits) vs. 1/8 PT-RW &amp; 4/8 L-BFGS-B (R=64)</span>
          </div>
        </section>""",
        # Slide 7: Figure 2
        f"""
        <section class="slide">
          <h2>6. Non-Strawman 9-Method Multi-Stable Branch Discovery</h2>
          <img class="fig-img" src="{f2}" alt="Figure 2: Branch discovery"/>
          <div class="takeaway-row">
            <span><b>PT-CHMC (DEO):</b> 2/2 &amp; 4/4 (100%, 123 &amp; 90 RT, 53–64% flat swaps, |c|=1.0×10⁻¹¹)</span>
            <span><b>PT-RW-MCMC (same β ladder, 12 rw/swap):</b> trapped 1/2 &amp; 1/4 (0 RT)</span>
            <span><b>Global L-BFGS-B (R=64, σ=0.8):</b> 2/2, 3/4, 4/8 with 42–52% restart failure</span>
          </div>
        </section>""",
        # Slide 8: Inverse Design Math
        """
        <section class="slide">
          <h2>7. Accept/Reject-Free Differentiable Inverse Design</h2>
          <div class="two-col">
            <div class="card accent-blue">
              <h3>A. Thermodynamic Free-Energy Gradients</h3>
              <div class="eq">∇<sub>θ</sub> F<sub>k</sub>(θ) = E<sub>π<sub>θ</sub><sup>(k)</sup></sub>[∇<sub>θ</sub> U<sub>θ</sub>(q)]</div>
              <div class="eq">∇<sub>θ</sub> KL(p* ‖ p(θ)) = β (p* − p(θ)) (∇<sub>θ</sub> F<sub>B</sub> − ∇<sub>θ</sub> F<sub>A</sub>)</div>
              <ul>
                <li><b>Zero differentiation</b> through any MCMC accept/reject step.</li>
                <li>Balanced split-basin initialization prevents warm-start hysteresis.</li>
                <li>Independent validation (100% deployed start): <b>P<sub>col</sub>: 0.618 → 0.852</b> (target 0.80, 0 collisions).</li>
              </ul>
            </div>
            <div class="card accent-green">
              <h3>B. Constrained KKT-IFT Adjoint</h3>
              <div class="eq">[H<sub>qq</sub> &nbsp; J<sub>q</sub><sup>T</sup>; &nbsp; J<sub>q</sub> &nbsp; 0] [v<sub>q</sub>; v<sub>λ</sub>] = [∇<sub>q</sub>L; 0]</div>
              <div class="eq">dL/dθ = ∇<sub>θ</sub>L − ∇<sub>θ</sub>(⟨v<sub>q</sub>, ∇<sub>q</sub>L<sub>Lag</sub>⟩ + ⟨v<sub>λ</sub>, c⟩)</div>
              <ul>
                <li>Handles design parameters θ entering <b>both</b> U(q, θ) and c(q, θ).</li>
                <li>Inertia-regularized KKT Newton + Maratos contraction safeguard.</li>
                <li>Verified vs. central FD (<code>float64</code>): <b>1.13×10⁻⁸</b> (24-DOF Kresling) &amp; <b>2.04×10⁻¹⁰</b> (60-DOF stent).</li>
              </ul>
            </div>
          </div>
        </section>""",
        # Slide 9: Figure 3
        f"""
        <section class="slide">
          <h2>8. Free-Energy Programming &amp; Non-Tautological Thick-Physics Evaluation</h2>
          <img class="fig-img" src="{f3}" alt="Figure 3: Inverse design"/>
          <div class="takeaway-row">
            <span><b>Same-thick-physics Kresling (κ=500 for both):</b> θ<sub>zero</sub> gives ΔU=+64.6 (loss +2,088) vs. θ<sub>IPC</sub> ΔU=−0.11 ({k_bal_ratio:.0f}× tighter)</span>
            <span><b>Same-thick-physics 60-DOF Stent:</b> θ<sub>zero</sub> wastes {s_act_ratio:.2f}× actuation &amp; {s_ipc_ratio:.2f}× contact stress at same crimped radius</span>
          </div>
        </section>""",
        # Slide 10: Figure 6 (New Scientific Extensions!)
        f"""
        <section class="slide">
          <h2>9. Extensions: Entropic Stabilization, Contact Baselines &amp; {top_dofs:,} DOFs</h2>
          <img class="fig-img" src="{f6}" alt="Figure 6: Scientific extensions"/>
          <div class="takeaway-row">
            <span><b>Asymmetric 2-story Kresling:</b> PT-CHMC ({asym_pool}%) matches Laplace ({asym_lap}%, TV={asym['pooled_vs_laplace_tv_distance']:.3f}, R&#770;≤{max(asym['pt_chmc_from_deployed']['rhat_height'], asym['pt_chmc_from_highest']['rhat_height']):.3f})</span>
            <span><b>Quad vs. C² IPC:</b> IPC beats quadratic penalty sweep on Kresling stroke &amp; 26× safer hot PT-CHMC clearance</span>
            <span><b>RCM-Banded O(M b²) RATTLE:</b> beats dense O(M³) past M≈800 → <b>{top_dofs:,} DOFs ({top_pairs//1000:,}k pairs)</b> in {top_wall:.0f}s ({top_prune:.0f}× prune)</span>
          </div>
        </section>""",
        # Slide 11: Figure 7 (Advanced Physics & Programmable Logic)
        (f"""
        <section class="slide">
          <h2>10. Advanced Physics: IPC Dry Friction, 60-DOF NiTi Stent &amp; S=2 Logic</h2>
          <img class="fig-img" src="{f7}" alt="Figure 7: Advanced physics and programmable logic"/>
          <div class="takeaway-row">
            <span><b>IPC Dry Friction (μ=0.35):</b> W<sub>diss</sub>={adv['friction_hysteresis']['mu_035']['dissipated_energy']:.1f} (μ=0: 0.00), |c|=2.0×10⁻¹⁵</span>
            <span><b>NiTi Thermal Stent (20→37°C):</b> +{adv['niti_thermal_stent']['area_expansion_pct']:.1f}% area, d<sub>min</sub>={adv['niti_thermal_stent']['min_d_sweep']:.3f} (IFT err {adv['niti_thermal_stent']['ift_vs_fd_max_err']:.1e})</span>
            <span><b>S=2 Sequential Logic:</b> DD→CD (F<sub>c1</sub>={adv['s2_sequential_logic']['f_crit_dd_to_cd']:.2f}) → CC (F<sub>c2</sub>={adv['s2_sequential_logic']['f_crit_cd_to_cc']:.2f}), DC suppressed +{adv['s2_sequential_logic']['selectivity_gap_dc_minus_cd']:.2f} · barriers {adv['s2_sequential_logic']['barrier_dd_to_cd']:.1f} &lt; {adv['s2_sequential_logic']['barrier_dd_to_dc']:.1f}</span>
          </div>
        </section>""" if (f7 and adv) else ""),
        # Slide 12: Figure 4 + Live Links
        f"""
        <section class="slide">
          <h2>11. Sub-$1 Cardstock Print Pack &amp; Interactive 3D Models</h2>
          <img class="fig-img" src="{f4}" alt="Figure 4: Isometric crease patterns"/>
          <div class="takeaway-row">
            <span><b>Exact isometric unfolding:</b> err ≤ 1.3×10⁻¹⁵ · 9 watertight <code>.stl</code> meshes · 7-page 1:1 calibrated <code>cardstock_print_pack.pdf</code></span>
            <span><b>Status:</b> Physical fold test scripted (blind A/B protocol), not yet performed.</span>
            <span><a class="demo-btn" href="kresling_pt_snapping.html" target="_blank">▶ 3D Kresling PT</a> <a class="demo-btn" href="stent_ift_deployment.html" target="_blank">▶ 3D Stent Crimp</a> <a class="demo-btn" href="niti_thermal_stent_deployment.html" target="_blank">▶ 3D NiTi (20→37°C)</a></span>
          </div>
        </section>""",
        # Slide 13: Limitations & Roadmap
        f"""
        <section class="slide">
          <h2>12. Verification Summary, Honest Limitations &amp; Next Steps</h2>
          <div class="two-col">
            <div class="card accent-green">
              <h3>Verified Mathematical Guarantees</h3>
              <ul>
                <li><b>Automated pytest suite (42/42):</b> 100% passing in strict <code>float64</code> (check_grads, QP distances, IPC friction, RATTLE reversibility, Hausdorff &amp; jitter unbiasedness, DEO detailed balance, KKT-IFT, Verlet &amp; RCM-banded Cholesky).</li>
                <li><b>Zero external datasets · $0 budget:</b> All experiments run locally on Apple Silicon CPU (with turnkey Colab GPU notebook for converged 1,083-DOF &amp; S=4 16-branch sweeps).</li>
                <li><b>Full transparency:</b> Every figure reads strictly from archived JSON outputs.</li>
              </ul>
            </div>
            <div class="card accent-orange">
              <h3>Honest Limitations &amp; Roadmap</h3>
              <ul>
                <li><b>Physical tabletop test:</b> Ready-to-print 1:1 calibrated PDF &amp; blind checklist prepared; measurements pending build.</li>
                <li><b>Further mechanics:</b> Cyclic crease visco-plastic fatigue &amp; multi-ring flared stents.</li>
                <li><b>Scaling beyond 1,083 DOFs:</b> GPU execution via Colab notebook + multigrid/domain-decomposition Gram solvers for 5,000+ DOF shells.</li>
              </ul>
            </div>
          </div>
        </section>""",
        # Backup Slide 13: Q&A 1 (ESS_ref & ESJD/s)
        f"""
        <section class="slide">
          <div class="pill">BACKUP Q&amp;A 1</div>
          <h2>Q: Why Is Raw ESS/s Unfair, and How Do You Compare Samplers Fairly?</h2>
          <div class="card">
            <p><b>Raw Geyer ESS</b> normalizes autocorrelation against a chain's <i>own</i> empirical variance. A frozen ambient <code>RW-MCMC</code> chain stuck near q₀ (covering only <b>0.3–2.2%</b> of the true folding variance) still gets a constant O(M) ESS floor, which looks artificially high when divided by its tiny runtime.</p>
            <p><b>Our two fair exact-target metrics:</b></p>
            <ul>
              <li><b>Pooled-bias-corrected ESS<sub>ref</sub>:</b> combines per-chain variance MSE (e&#772;<sub>c</sub>/M) with pooled systematic bias squared (e<sub>pooled</sub>), so M stuck copies never get M× free credit. <code>RATTLE-CHMC</code> wins on all 7 sizes by <b>{min(eref_ratios):.1f}–{max(eref_ratios):.1f}×</b> in ESS<sub>ref</sub>/s (624–2,223 vs. 1.8–2.5 draws; even 50× longer RW on <code>miura_2x2</code> only reaches 3.2 vs. 2,107).</li>
              <li><b>Physical ESJD/s:</b> measures squared displacement along the folding coordinate per wall-clock second with zero bias floor—<code>RATTLE-CHMC</code> wins by <b>{min(esjd_ratios):.0f}–{max(esjd_ratios):.0f}×</b> across 12→243 DOFs.</li>
            </ul>
          </div>
        </section>""",
        # Backup Slide 14: Q&A 2 (Non-strawman branches & Contact)
        """
        <section class="slide">
          <div class="pill">BACKUP Q&amp;A 2</div>
          <h2>Q: Were Your Baselines Set Up to Lose—and What About Other Contact Models?</h2>
          <div class="two-col">
            <div class="card">
              <h3>Non-Strawman Branch Baselines</h3>
              <ul>
                <li><b>PT-RW-MCMC (DEO):</b> given the exact same β ladder &amp; 12 tuned RW steps/swap—still trapped at 1/2, 1/4, 1/8 with 0 round trips (10–13% bar violations).</li>
                <li><b>Global L-BFGS-B (R=64, σ=0.8):</b> genuinely discovers 2/2, 3/4, 4/8—but 42–52% of restarts fail, misses 50% of S=3 branches, and misses the ground state on the asymmetric coupled tower (91% fail).</li>
              </ul>
            </div>
            <div class="card">
              <h3>Quadratic Contact Penalty vs. C² IPC</h3>
              <ul>
                <li><b>Same-thick-physics test:</b> eliminates zero-thickness tautology by simulating both θ<sub>zero</sub> &amp; θ<sub>IPC</sub> in identical κ=500 physics.</li>
                <li><b>Quadratic penalty sweep (k=50..5e4):</b> matches IPC on gentle stent crimping, but on Kresling either crushes (k=50, d=0.026) or loses 11.6% stroke (k≥5e3), and in hot PT-CHMC crushes to d=0.00073 vs. IPC's 0.0191.</li>
              </ul>
            </div>
          </div>
        </section>""",
        # Backup Slide 15: Q&A 3 (Verlet & Banded Cholesky Exactness)
        f"""
        <section class="slide">
          <div class="pill">BACKUP Q&amp;A 3</div>
          <h2>Q: Does Verlet Culling or Banded Cholesky Introduce Any Approximation?</h2>
          <div class="card">
            <ul>
              <li><b>Exact Verlet Broad-Phase Replay:</b> By the triangle inequality, if the spatial-hash list includes every pair within cutoff <code>d&#770; + skin</code> around the chunk bounding envelope and every intermediate leapfrog &amp; reversed-trajectory vertex excursion satisfies <code>2 Δ<sub>max</sub> &lt; skin</code>, every excluded pair has distance strictly <code>&gt; d&#770;</code> (exact zero IPC energy &amp; gradient). Any excursion trigger widens <code>skin</code> and deterministically replays the chunk with the identical PRNG key.</li>
              <li><b>Exact Analytical Sparse Gram + RCM-Banded Cholesky:</b> Replaces O(M) reverse-mode <code>jacrev</code> and O(M²D) <code>J Jᵀ</code> with O(M) bar-gauge assembly (matches dense <code>G</code> to <b>8.88×10⁻¹⁶</b>) and Reverse Cuthill–McKee O(M b²) banded Cholesky (matches dense solve to <b>1.56×10⁻¹²</b>), overtaking dense O(M³) Cholesky past M ≈ 800 and scaling cleanly to <b>{top_dofs:,} DOFs ({top_constr} constraints, {top_pairs//1000:,}k pairs)</b> with zero collisions.</li>
            </ul>
          </div>
        </section>""",
    ]

    slides_html = [s for s in slides_html if s.strip()]
    doc_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>manifold-chmc — Research Presentation Deck</title>
<style>
  :root {{
    --navy: #0f2942; --blue: #0072B2; --sky: #56B4E9; --green: #009E73;
    --orange: #E69F00; --red: #D55E00; --bg: #f6f8fb; --text: #1c2430;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; background: #141c27; color: var(--text); overflow: hidden; }}
  .deck {{ width: 100vw; height: 100vh; display: flex; align-items: center; justify-content: center; padding: 20px 28px 56px; }}
  .slide {{ display: none; width: 100%; max-width: 1280px; height: 100%; max-height: 760px; background: #ffffff; border-radius: 14px; box-shadow: 0 20px 60px rgba(0,0,0,0.45); padding: 34px 44px; flex-direction: column; justify-content: space-between; overflow: hidden; }}
  .slide.active {{ display: flex; }}
  .title-slide {{ background: linear-gradient(135deg, #0b1f33 0%, #143a5c 60%, #0d2b45 100%); color: #ffffff; justify-content: center; gap: 22px; }}
  .title-slide h1 {{ font-size: 2.05rem; line-height: 1.22; margin: 0; color: #ffffff; }}
  .title-slide code {{ background: rgba(255,255,255,0.16); color: #8be0ff; padding: 2px 8px; border-radius: 6px; }}
  .subtitle {{ font-size: 1.05rem; color: #cce4f7; margin: 0; }}
  .author-line {{ font-size: 0.96rem; font-weight: 600; color: #8be0ff; margin: 2px 0 0; }}
  .pill {{ display: inline-block; align-self: flex-start; font-size: 0.74rem; font-weight: 700; letter-spacing: 0.08em; background: rgba(86,180,233,0.22); color: #0072B2; padding: 5px 12px; border-radius: 999px; }}
  .title-slide .pill {{ color: #8be0ff; }}
  h2 {{ margin: 0 0 12px; font-size: 1.48rem; color: var(--navy); border-bottom: 2.5px solid var(--blue); padding-bottom: 6px; }}
  h3 {{ margin: 0 0 8px; font-size: 1.05rem; color: var(--navy); }}
  p, li {{ font-size: 0.94rem; line-height: 1.46; }}
  ul {{ margin: 6px 0; padding-left: 20px; }}
  li {{ margin-bottom: 6px; }}
  .badge-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-top: 8px; }}
  .badge {{ background: rgba(255,255,255,0.10); border: 1px solid rgba(255,255,255,0.22); border-radius: 10px; padding: 14px 16px; }}
  .badge .val {{ font-size: 1.55rem; font-weight: 800; color: #7cd8ff; }}
  .badge .lbl {{ font-size: 0.80rem; color: #dcebf8; margin-top: 4px; line-height: 1.35; }}
  .two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 20px; flex: 1; align-items: stretch; }}
  .three-col {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 18px; flex: 1; }}
  .card {{ background: var(--bg); border: 1px solid #dde4ee; border-top: 4px solid var(--navy); border-radius: 10px; padding: 18px 20px; }}
  .card.accent-blue {{ border-top-color: var(--blue); }}
  .card.accent-green {{ border-top-color: var(--green); }}
  .card.accent-orange {{ border-top-color: var(--orange); }}
  .card.accent-red {{ border-top-color: var(--red); }}
  .eq {{ background: #ffffff; border: 1px solid #d7e2f0; border-radius: 7px; padding: 9px 12px; font-family: "Cambria Math", Georgia, serif; font-size: 0.98rem; text-align: center; margin: 8px 0 12px; color: var(--navy); }}
  .callout {{ background: #eef6fc; border-left: 4px solid var(--blue); padding: 11px 16px; border-radius: 6px; font-size: 0.92rem; margin-top: 12px; }}
  .fig-img {{ width: 100%; max-height: 525px; object-fit: contain; margin: auto 0; border-radius: 6px; }}
  .takeaway-row {{ display: flex; flex-wrap: wrap; gap: 10px 18px; background: #f3f7fb; border: 1px solid #d9e5f2; border-radius: 8px; padding: 9px 14px; font-size: 0.83rem; align-items: center; }}
  .mini-tbl {{ width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 0.88rem; }}
  .mini-tbl th, .mini-tbl td {{ border-bottom: 1px solid #d5dfea; padding: 6px 8px; text-align: left; }}
  .mini-tbl th {{ background: #e8f1fa; color: var(--navy); }}
  .demo-btn {{ display: inline-block; background: var(--blue); color: #fff; text-decoration: none; padding: 4px 10px; border-radius: 5px; font-weight: 600; font-size: 0.80rem; margin-right: 6px; }}
  .footer-hint {{ font-size: 0.80rem; color: #9fc5e8; margin-top: 8px; }}
  .nav {{ position: fixed; bottom: 0; left: 0; right: 0; height: 44px; background: #0d1520; color: #cbd6e2; display: flex; align-items: center; justify-content: space-between; padding: 0 24px; font-size: 0.85rem; }}
  .nav button {{ background: #1e334a; color: #fff; border: 1px solid #355475; border-radius: 6px; padding: 5px 14px; cursor: pointer; font-weight: 600; margin-left: 6px; }}
  .nav button:hover {{ background: var(--blue); }}
  .prog {{ position: fixed; bottom: 44px; left: 0; height: 3px; background: var(--sky); transition: width 0.2s; }}
  @media print {{
    body {{ background: #fff; overflow: visible; }}
    .nav, .prog {{ display: none; }}
    .deck {{ display: block; height: auto; padding: 0; }}
    .slide {{ display: flex !important; width: 11in; height: 6.8in; max-width: none; max-height: none; box-shadow: none; border-radius: 0; page-break-after: always; margin: 0 auto; }}
  }}
</style>
</head>
<body>
<div class="deck">
{''.join(slides_html)}
</div>
<div class="prog" id="prog"></div>
<div class="nav">
  <div><b>manifold-chmc</b> · Differentiable Finite-Thickness Metamaterial Inverse Design</div>
  <div>
    <span id="counter">1 / {len(slides_html)}</span>
    <button onclick="go(-1)">← Prev</button>
    <button onclick="go(1)">Next →</button>
    <button onclick="window.print()">Print / PDF</button>
  </div>
</div>
<script>
  const slides = Array.from(document.querySelectorAll('.slide'));
  let cur = 0;
  function show(i) {{
    cur = Math.max(0, Math.min(slides.length - 1, i));
    slides.forEach((s, idx) => s.classList.toggle('active', idx === cur));
    document.getElementById('counter').textContent = (cur + 1) + ' / ' + slides.length;
    document.getElementById('prog').style.width = ((cur + 1) / slides.length * 100) + '%';
  }}
  function go(d) {{ show(cur + d); }}
  document.addEventListener('keydown', e => {{
    if (e.key === 'ArrowRight' || e.key === ' ' || e.key === 'PageDown') {{ e.preventDefault(); go(1); }}
    if (e.key === 'ArrowLeft' || e.key === 'PageUp') {{ e.preventDefault(); go(-1); }}
    if (e.key === 'Home') show(0);
    if (e.key === 'End') show(slides.length - 1);
    if (e.key === 'p' || e.key === 'P') window.print();
  }});
  show(0);
</script>
</body>
</html>
"""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(doc_html, encoding="utf-8")
    return out


def build_poster_48x36(
    out_stem: str | Path = "exports/poster_48x36",
    repo_root: str | Path = ".",
    author: str | None = None,
    affiliation: str | None = None,
) -> Tuple[Path, Path, Path]:
    """Build a print-ready 48\" x 36\" tri-fold ISEF poster board (.pdf, .png, .svg)."""
    root = Path(repo_root)
    m = _load_metrics(root)
    figs_dir = root / "exports/figures"

    scaling = m["p4"]["scaling"]
    ch_rows = [r for r in scaling if r["method"] == "RATTLE-CHMC"]
    rw_rows = [r for r in scaling if r["method"] == "RW-MCMC"]
    min_rhat = min(r["rhat"] for r in ch_rows)
    max_rhat = max(r["rhat"] for r in ch_rows)
    esjd_ratios = [c["esjd_per_sec"] / r["esjd_per_sec"] for c, r in zip(ch_rows, rw_rows)]
    eref_ratios = [c["ess_ref_per_sec"] / r["ess_ref_per_sec"] for c, r in zip(ch_rows, rw_rows)]
    eref_wins = [x for x in eref_ratios if x >= 1.0]
    pt_s3 = m["s3"]["branches_s3"][0]
    s3_tot = sum(int(v) for v in pt_s3["branch_counts"].values())
    pen_ch = m["pen"]["penalty_sweep"][0]
    pen_rw10 = m["pen"]["penalty_sweep"][-1]
    pen_spread = pen_ch["obs_std"] / pen_rw10["obs_std"]
    sp_rows = [r for r in m["vj"].get("sparse_1000dof_scaling", []) if r["gram_solver"] == "banded_cholesky"]
    top_sp = max(sp_rows, key=lambda r: r["n_dofs"]) if sp_rows else m["vj"]["verlet_scaling"][-1]
    k_same = m["p5"]["kresling_same_thick_physics_eval"]
    s_same = m["st"]["same_thick_physics_eval"]
    k_bal = abs(k_same["theta_zero_in_thick_physics"]["energy_gap"] / k_same["theta_ipc_in_thick_physics"]["energy_gap"])
    s_act = s_same["theta_zero_in_thick_physics"]["actuation_norm_sq"] / s_same["theta_ipc_in_thick_physics"]["actuation_norm_sq"]

    # Render at 24 x 18 in (exact 48:36 aspect ratio, 150 DPI -> 3600 x 2700 px crisp PNG + vector PDF/SVG!)
    fig = plt.figure(figsize=(24.0, 18.0), dpi=150)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 48.0)
    ax.set_ylim(0.0, 36.0)
    ax.set_facecolor("#F4F7FB")
    ax.axis("off")

    # Subtle tri-fold panel guide lines at x = 12" and x = 36"
    for fx in (12.0, 36.0):
        ax.plot([fx, fx], [0.4, 31.2], color="#CBD5E1", lw=1.0, ls="--", zorder=1)

    # Top Header Banner (full 48" width, y = 31.4 .. 35.8)
    ax.add_patch(mpatches.FancyBboxPatch((0.4, 31.4), 47.2, 4.2, boxstyle="round,pad=0.15,rounding_size=0.35",
                                         facecolor="#0E2944", edgecolor="none", zorder=2))
    ax.text(24.0, 34.75,
            "Differentiable Inverse Design of Finite-Thickness Multi-Stable Mechanical Metamaterials",
            fontsize=24.0, fontweight="bold", color="#FFFFFF", ha="center", va="center", zorder=3)
    poster_sub = "via Symplectic Constrained Hamiltonian Monte Carlo (RATTLE-CHMC)  ·  manifold-chmc (Pure-JAX float64, $0 Budget)"
    if author or affiliation:
        byline = " · ".join(p for p in (author, affiliation) if p)
        poster_sub = f"via Symplectic Constrained Hamiltonian Monte Carlo (RATTLE-CHMC)  ·  {byline}"
    ax.text(24.0, 33.75,
            poster_sub,
            fontsize=13.5, color="#BCE0FD", ha="center", va="center", zorder=3)

    badges = [
        (f"R-hat ≤ {max_rhat:.3f} · {min(esjd_ratios):.0f}–{max(esjd_ratios):.0f}× ESJD/s", "Converged 12→243 DOFs (0 hits)"),
        (f"{top_sp['n_dofs']:,} DOFs ({top_sp['n_constraints']} constr)", f"RCM-Banded Exact Verlet ({top_sp['pair_reduction_factor']:.0f}× prune)"),
        ("100% Branches (2/2, 4/4, 8/8)", "vs. 1/8 PT-RW & 4/8 Global L-BFGS-B"),
        (f"{k_bal:.0f}× Balance · {s_act:.2f}× Less Act.", "Same-Thick-Physics IPC+IFT (err 2e-10)"),
    ]
    for i, (bv, bl) in enumerate(badges):
        bx = 1.2 + i * 11.6
        ax.add_patch(mpatches.FancyBboxPatch((bx, 31.65), 10.8, 1.45, boxstyle="round,pad=0.06,rounding_size=0.20",
                                             facecolor="#18426B", edgecolor="#56B4E9", lw=1.2, zorder=3))
        ax.text(bx + 5.4, 32.65, bv, fontsize=11.5, fontweight="bold", color="#7CD8FF", ha="center", va="center", zorder=4)
        ax.text(bx + 5.4, 32.02, bl, fontsize=8.8, color="#E4F1FC", ha="center", va="center", zorder=4)

    def _box(x, y, w, h, title, color="#0072B2"):
        ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.25",
                                             facecolor="#FFFFFF", edgecolor="#D3DFEC", lw=1.1, zorder=2))
        ax.add_patch(mpatches.FancyBboxPatch((x, y + h - 0.85), w, 0.85, boxstyle="round,pad=0.04,rounding_size=0.20",
                                             facecolor=color, edgecolor="none", zorder=3))
        ax.text(x + 0.35, y + h - 0.43, title, fontsize=11.2, fontweight="bold", color="#FFFFFF", ha="left", va="center", zorder=4)

    def _place_img(img_path: Path, x, y, w, h):
        img = mpimg.imread(str(img_path))
        ih, iw = img.shape[:2]
        aspect_img = iw / float(ih)
        aspect_box = w / float(h)
        if aspect_img > aspect_box:
            dw = w
            dh = w / aspect_img
        else:
            dh = h
            dw = h * aspect_img
        x0 = x + 0.5 * (w - dw)
        y0 = y + 0.5 * (h - dh)
        ax.imshow(img, extent=(x0, x0 + dw, y0, y0 + dh), aspect="auto", zorder=4)

    # --- LEFT PANEL (x = 0.5 .. 11.6) ---
    _box(0.5, 22.8, 11.1, 8.1, "1. Motivation & Mathematical Gap", "#D55E00")
    t1 = (
        "Origami metamaterials (Miura-ori, Kresling towers, deployable\n"
        "medical stents) face three coupled computational bottlenecks:\n\n"
        "• Curved High-Codimension Manifolds: Rigid panels confine states\n"
        "  to M = {q ∈ R^3N : c(q)=0} (codimension ~85–90%). Penalty\n"
        f"  RW-MCMC collapses step size as O(k^-1/2): {pen_spread:,.0f}× less spread\n"
        "  at k=10^10 while still 4.2×10^6× looser off-manifold.\n\n"
        "• Finite-Thickness Panel Contact: Zero-thickness kinematics invert\n"
        "  creases past −180° (+174.5° Kresling, +151.9° stent); in real\n"
        "  thick physics they lose bistability and waste 2.04× actuation.\n\n"
        "• Disconnected Basins & Broken Gradients: ~30 k_BT snapping\n"
        "  barriers trap local/tempered-RW baselines, and MH accept/reject\n"
        "  steps cannot be naively backpropagated."
    )
    ax.text(0.85, 29.8, t1, fontsize=9.3, color="#1D2733", va="top", linespacing=1.35, zorder=4)

    _box(0.5, 13.0, 11.1, 9.3, "2. Differentiable Physics (N5B8 + C² IPC)", "#0072B2")
    t2 = (
        "NaN-Safe N5B8 Bar–Hinge Elasticity:\n"
        "  U_el(q) = ½ Σ k_e (||q_v - q_u|| - L_e^0)² + ½ Σ k_h wrap(φ_h - φ_h^0)²\n"
        "  Double-where guarded atan2 eliminates 0/0 NaNs at collapsed faces.\n\n"
        "Smooth C² Incremental Potential Contact (IPC) Log-Barrier:\n"
        "  b(d; d_hat, κ) = -κ (d - d_hat)² ln(d / d_hat)   for 0 < d < d_hat\n"
        "  • Exact 7-region VF (err 9.02e-13 vs SLSQP) & 9-region EE\n"
        "    (err 2.67e-15 vs 9-face KKT QP) + C¹ parallel-edge mollifier.\n"
        "  • Diverges smoothly to +∞ as d → 0+ (strictly zero penetration)\n"
        "    with continuous Hessian b''(d_hat) = 0.\n"
        "  • Passes float64 jax.test_util.check_grads up to 96 DOFs.\n\n"
        "Head-to-Head vs. Quadratic Soft-Contact Penalty:\n"
        "  • Soft quad (k=50) crushes Kresling to d=0.026; stiff quad\n"
        "    (k≥5e3) loses 11.6% stroke. In hot PT-CHMC, quad (k=2500)\n"
        "    crushes 26× closer to collision (0.00073 vs IPC 0.0191)."
    )
    ax.text(0.85, 21.3, t2, fontsize=9.0, color="#1D2733", va="top", linespacing=1.33, zorder=4)

    _box(0.5, 0.7, 11.1, 11.8, "3. Symplectic RATTLE-CHMC, PT-CHMC & Banded Scaling", "#0072B2")
    t3 = (
        "Constrained Cotangent-Bundle Hamiltonian (T*M):\n"
        "  H_β(q, p) = β U(q) + ½ ||p||²,   c(q) = 0,   J(q)p = 0\n"
        "  Preserves exact Hausdorff surface measure σ_M(dq) (verified on\n"
        "  ellipse: E[x²] = 1.5683 vs exact 1.5589, rejecting 2.0000).\n\n"
        "Exact Algorithmic Accelerations (Zero Approximation):\n"
        "  • FSAL-Cholesky Chord-Newton SHAKE (1.82–2.19× exact speedup)\n"
        "    + Lelièvre–Rousset–Stoltz reversibility check + ±20% step jitter.\n"
        "  • O(N) 3D Spatial-Hash Verlet Broad-Phase Replay: tracks max\n"
        "    per-vertex excursion on every intermediate leapfrog step;\n"
        "    if 2 Δ_max ≥ skin, doubles skin and replays identically.\n"
        "  • Exact Analytical Sparse Gram + Pure-JAX RCM-Banded O(M b²)\n"
        "    Cholesky (matches dense G to 8.88e-16): overtakes O(M³) past\n"
        f"    M ≈ 800, scaling to {top_sp['n_dofs']:,} DOFs ({top_sp['n_constraints']} constr, {(top_sp['total_vf_pairs']+top_sp['total_ee_pairs'])//1000:,}k pairs).\n\n"
        "Non-Reversible DEO Parallel Tempering (PT-CHMC):\n"
        "  Alternating even/odd swaps give ballistic O(K) round-trip rates\n"
        f"  (123 / 90 / {pt_s3['round_trips']} RT) and uncover curved-manifold entropic\n"
        "  stabilization on coupled asymmetric Kresling towers."
    )
    ax.text(0.85, 11.5, t3, fontsize=8.9, color="#1D2733", va="top", linespacing=1.33, zorder=4)

    # --- CENTER PANEL (x = 12.4 .. 35.6) ---
    _box(12.4, 23.2, 23.2, 7.7, "4. Converged Scaling (12→243 DOFs), Penalty Collapse, Verlet (507 DOFs) & 3-Story Tower", "#0E2944")
    _place_img(figs_dir / "fig1_scaling_and_penalty_collapse.png", 12.55, 24.35, 11.45, 5.55)
    _place_img(figs_dir / "fig5_verlet_scaling_and_s3_tower.png", 24.05, 24.35, 11.40, 5.55)
    ax.text(
        24.0, 23.80,
        f"Converged 12→243 DOFs (R-hat = {min_rhat:.3f}–{max_rhat:.3f}): {min(esjd_ratios):.0f}–{max(esjd_ratios):.0f}× ESJD/s (all 7) & {min(eref_wins):.1f}–{max(eref_wins):.1f}× ESS_ref/s (6/7; 6.2× matched 50×)\n"
        f"3-Story Kresling (48 DOFs): PT-CHMC visits 8/8 ({pt_s3['round_trips']} RT, {s3_tot:,} cold samples, R-hat={pt_s3['rhat_height']:.3f}) vs 1/8 PT-RW & 4/8 L-BFGS-B",
        fontsize=8.3, color="#1E3A5F", ha="center", va="center", fontweight="bold", linespacing=1.35, zorder=4,
    )

    _box(12.4, 11.1, 23.2, 11.6, "5. Multi-Stable Branch Discovery (9 Methods) & Scientific Extensions (Entropic / Contact / 1,083 DOFs)", "#0E2944")
    _place_img(figs_dir / "fig2_branch_discovery.png", 12.55, 16.75, 22.9, 4.95)
    _place_img(figs_dir / "fig6_extensions_validation.png", 12.55, 11.35, 22.9, 5.30)

    _box(12.4, 0.7, 23.2, 9.9, "6. Differentiable Inverse Design: Free-Energy Programming & Same-Thick-Physics Kresling / 60-DOF Stent", "#009E73")
    _place_img(figs_dir / "fig3_inverse_design_thickness.png", 12.55, 0.95, 22.9, 8.65)

    # --- RIGHT PANEL (x = 36.4 .. 47.5) ---
    _box(36.4, 21.4, 11.1, 9.5, "7. Accept/Reject-Free Inverse Design", "#009E73")
    t7 = (
        "1. Thermodynamic Free-Energy Gradients (PT-CHMC):\n"
        "   ∇_θ F_k(θ) = E_{π^(k)}[∇_θ U_θ(q)]\n"
        "   ∇_θ KL(p* || p) = β (p* - p)(∇_θ F_B - ∇_θ F_A)\n"
        "   • Independent validation (100% deployed start):\n"
        "     P_col: 0.618 → 0.852 (target 0.80, 0 hits).\n\n"
        "2. KKT Implicit Function Theorem (IFT) Adjoint:\n"
        "   [H_qq  J_q^T; J_q  0] [v_q; v_λ] = [∇_q L; 0]\n"
        "   • Verified vs. central FD (float64):\n"
        "     24-DOF Kresling: max_err = 1.126e-08\n"
        "     60-DOF Stent:    max_err = 2.036e-10\n\n"
        "3. Non-Tautological Same-Thick-Physics Eval (κ=500):\n"
        f"   • Kresling: θ_zero ΔU=+64.6 vs θ_IPC −0.11 ({k_bal:.0f}×)\n"
        f"   • Stent: θ_zero wastes {s_act:.2f}× actuation & 4.62× contact E"
    )
    ax.text(36.75, 29.85, t7, fontsize=9.1, color="#1D2733", va="top", linespacing=1.35, zorder=4)

    _box(36.4, 9.3, 11.1, 11.6, "8. Sub-$1 Cardstock Fabrication Protocol", "#0072B2")
    _place_img(figs_dir / "fig4_crease_patterns.png", 36.6, 12.1, 10.7, 7.8)
    t8 = (
        "• Isometric unfolding error ≤ 1.3×10^-15 · 9 watertight .stl meshes.\n"
        "• 7-page 1:1 calibrated print pack (cardstock_print_pack.pdf).\n"
        "• Status: Predicted jam (A, 8M/0V) vs. snap (B, 4M/4V) & stent\n"
        "  radial arrest (-35.8% area); blind tabletop test pending build."
    )
    ax.text(36.75, 11.8, t8, fontsize=8.65, color="#1D2733", va="top", linespacing=1.34, zorder=4)

    _box(36.4, 0.7, 11.1, 8.1, "9. Verification, Limitations & References", "#0E2944")
    t9 = (
        "Automated Verification: 42/42 float64 pytest checks passing (exact\n"
        "grads, QP distances, IPC friction, RATTLE reversibility, Hausdorff,\n"
        "jitter unbiasedness, KKT-IFT, NiTi stent, S=2 logic & RCM banded).\n\n"
        "Extensions & Limitations: IPC dry friction (W_diss=23.9), 60-DOF\n"
        "NiTi stent (20→37°C, +56% area) & S=2 logic (barriers 6.8 < 13.6);\n"
        "tabletop cardstock measurements & crease plasticity pending.\n\n"
        "Key References: [1] Andersen (1983) RATTLE · [2] Lelièvre et al.\n"
        "(2019) Constrained HMC · [3] Syed et al. (2022) Non-Reversible PT\n"
        "[4] Liu & Paulino (2017) N5B8 · [5] Li et al. (2020) IPC ·\n"
        "[6] Kuribayashi et al. (2006) Waterbomb Stent."
    )
    ax.text(36.75, 7.8, t9, fontsize=8.8, color="#1D2733", va="top", linespacing=1.35, zorder=4)

    stem = Path(out_stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    pdf_p = stem.with_suffix(".pdf")
    png_p = stem.with_suffix(".png")
    svg_p = stem.with_suffix(".svg")
    fig.savefig(pdf_p)
    fig.savefig(png_p, dpi=150)
    fig.savefig(svg_p)
    plt.close(fig)
    return pdf_p, png_p, svg_p


def build_overleaf_bundle_zip(
    out_path: str | Path = "exports/paper_overleaf.zip",
    repo_root: str | Path = ".",
    author: str | None = None,
    affiliation: str | None = None,
) -> Path:
    """Create a self-contained Overleaf-ready .zip containing paper.tex + figures/."""
    root = Path(repo_root)
    tex_src = (root / "docs/paper.tex").read_text(encoding="utf-8")
    tex_fixed = tex_src.replace("../exports/figures/", "figures/")
    if author or affiliation:
        auth_tex = author or r"\texttt{manifold-chmc} Research Codebase"
        aff_tex = affiliation or r"Pure-JAX (\texttt{float64}) Computational Mechanics \& Symplectic Sampling Engine"
        tex_fixed = re.sub(
            r"\\author\{.*?\}",
            lambda _m: f"\\author{{\n  {auth_tex} \\\\\n  \\small {aff_tex}\n}}",
            tex_fixed,
            count=1,
            flags=re.DOTALL,
        )

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("main.tex", tex_fixed)
        for fig_p in sorted((root / "exports/figures").glob("fig*.png")):
            zf.write(fig_p, arcname=f"figures/{fig_p.name}")
    return out


def build_paper_preview_html(
    out_path: str | Path = "exports/paper_preview.html",
    repo_root: str | Path = ".",
) -> Path:
    """Render docs/paper.md into a styled, offline, print-to-PDF academic HTML preview."""
    root = Path(repo_root)
    md = (root / "docs/paper.md").read_text(encoding="utf-8")
    figs_dir = root / "exports/figures"

    # Minimal clean Markdown -> HTML converter (handles headings, tables, images, lists, code, bold/italic)
    lines = md.splitlines()
    html_parts: List[str] = []
    in_ul = False
    in_ol = False
    in_table = False

    def _inline(text: str) -> str:
        t = html.escape(text)
        t = re.sub(r"`([^`]+)`", r"<code>\1</code>", t)
        t = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", t)
        t = re.sub(r"\*([^*]+)\*", r"<i>\1</i>", t)
        t = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', t)
        t = t.replace(r"\$", "$")
        return t

    def _close_lists():
        nonlocal in_ul, in_ol
        if in_ul:
            html_parts.append("</ul>")
            in_ul = False
        if in_ol:
            html_parts.append("</ol>")
            in_ol = False

    i = 0
    while i < len(lines):
        ln = lines[i]
        stripped = ln.strip()

        if not stripped:
            _close_lists()
            if in_table:
                html_parts.append("</tbody></table></div>")
                in_table = False
            i += 1
            continue

        if stripped == "---":
            _close_lists()
            html_parts.append("<hr/>")
            i += 1
            continue

        # Image line ![alt](../exports/figures/figX.png)
        img_m = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", stripped)
        if img_m:
            _close_lists()
            alt, rel = img_m.group(1), img_m.group(2)
            fname = Path(rel).name
            fp = figs_dir / fname
            src = _img_data_uri(fp) if fp.exists() else rel
            html_parts.append(f'<figure><img src="{src}" alt="{html.escape(alt)}"/></figure>')
            i += 1
            continue

        # Headings
        hm = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if hm:
            _close_lists()
            lvl = len(hm.group(1))
            html_parts.append(f"<h{lvl}>{_inline(hm.group(2))}</h{lvl}>")
            i += 1
            continue

        # Display math $$...$$
        if stripped.startswith("$$") and stripped.endswith("$$") and len(stripped) > 4:
            _close_lists()
            html_parts.append(f'<div class="eq-block">{html.escape(stripped[2:-2].strip())}</div>')
            i += 1
            continue

        # Markdown table
        if stripped.startswith("|") and stripped.endswith("|"):
            _close_lists()
            cells = [c.strip() for c in stripped.strip("|").split("|")]
            if not in_table:
                html_parts.append('<div class="tbl-wrap"><table><thead><tr>' + "".join(f"<th>{_inline(c)}</th>" for c in cells) + "</tr></thead><tbody>")
                in_table = True
                if i + 1 < len(lines) and set(lines[i + 1].replace("|", "").replace(":", "").replace("-", "").strip()) == set():
                    i += 2
                    continue
            else:
                html_parts.append("<tr>" + "".join(f"<td>{_inline(c)}</td>" for c in cells) + "</tr>")
            i += 1
            continue
        elif in_table:
            html_parts.append("</tbody></table></div>")
            in_table = False

        # Bullet / numbered lists
        if stripped.startswith("- "):
            if in_ol:
                html_parts.append("</ol>")
                in_ol = False
            if not in_ul:
                html_parts.append("<ul>")
                in_ul = True
            html_parts.append(f"<li>{_inline(stripped[2:])}</li>")
            i += 1
            continue

        olm = re.match(r"^\d+\.\s+(.*)$", stripped)
        if olm:
            if in_ul:
                html_parts.append("</ul>")
                in_ul = False
            if not in_ol:
                html_parts.append("<ol>")
                in_ol = True
            html_parts.append(f"<li>{_inline(olm.group(1))}</li>")
            i += 1
            continue

        _close_lists()
        html_parts.append(f"<p>{_inline(stripped)}</p>")
        i += 1

    _close_lists()
    if in_table:
        html_parts.append("</tbody></table></div>")

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>manifold-chmc — Paper Preview</title>
<style>
  body {{ font-family: Georgia, "Times New Roman", serif; max-width: 960px; margin: 32px auto; padding: 0 28px 60px; color: #1b222c; line-height: 1.62; background: #fff; }}
  h1 {{ font-size: 1.75rem; line-height: 1.25; color: #0e2944; margin-bottom: 10px; }}
  h2 {{ font-size: 1.32rem; color: #0e2944; border-bottom: 1.5px solid #cbd7e6; padding-bottom: 4px; margin-top: 28px; }}
  h3 {{ font-size: 1.08rem; color: #123c66; margin-top: 20px; }}
  code {{ font-family: Menlo, Consolas, monospace; font-size: 0.86em; background: #f1f5f9; padding: 1px 4px; border-radius: 3px; }}
  figure {{ margin: 18px 0 8px; text-align: center; }}
  figure img {{ max-width: 100%; border: 1px solid #e2e8f0; border-radius: 4px; }}
  .eq-block {{ background: #f8fafc; border-left: 3px solid #0072B2; padding: 10px 14px; font-family: Menlo, monospace; font-size: 0.86em; overflow-x: auto; margin: 12px 0; }}
  .tbl-wrap {{ overflow-x: auto; margin: 14px 0; }}
  table {{ width: 100%; border-collapse: collapse; font-family: -apple-system, sans-serif; font-size: 0.78rem; }}
  th, td {{ border-bottom: 1px solid #d9e2ec; padding: 5px 7px; text-align: left; white-space: nowrap; }}
  th {{ background: #edf3f9; color: #0e2944; }}
  hr {{ border: none; border-top: 1px solid #dce4ee; margin: 22px 0; }}
  @media print {{ body {{ max-width: none; margin: 0; font-size: 10pt; }} figure {{ page-break-inside: avoid; }} }}
</style>
</head>
<body>
{''.join(html_parts)}
</body>
</html>
"""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    return out


def generate_all_deliverables(
    repo_root: str | Path = ".",
    author: str | None = None,
    affiliation: str | None = None,
) -> Dict[str, Path]:
    """Generate cardstock print pack PDF, 15-slide HTML deck, 48x36 poster, Overleaf zip & paper preview."""
    from manifold_chmc.geometry import export_cardstock_print_pack_pdf

    root = Path(repo_root)
    print_pack = export_cardstock_print_pack_pdf(
        root / "exports/cardstock_print_pack.pdf",
        phase5_json=root / "exports/phase5_results.json",
    )
    deck = build_presentation_deck_html(
        root / "exports/presentation_deck.html", repo_root=root, author=author, affiliation=affiliation
    )
    p_pdf, p_png, p_svg = build_poster_48x36(
        root / "exports/poster_48x36", repo_root=root, author=author, affiliation=affiliation
    )
    zip_p = build_overleaf_bundle_zip(
        root / "exports/paper_overleaf.zip", repo_root=root, author=author, affiliation=affiliation
    )
    preview = build_paper_preview_html(root / "exports/paper_preview.html", repo_root=root)
    return {
        "cardstock_print_pack_pdf": print_pack,
        "presentation_deck_html": deck,
        "poster_pdf": p_pdf,
        "poster_png": p_png,
        "poster_svg": p_svg,
        "overleaf_zip": zip_p,
        "paper_preview_html": preview,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate manifold-chmc presentation & print deliverables.")
    parser.add_argument("--repo-root", type=str, default=".")
    parser.add_argument("--author", type=str, default=None, help="Optional author name for deck, poster & Overleaf tex.")
    parser.add_argument("--affiliation", type=str, default=None, help="Optional school/lab/advisor line.")
    cli = parser.parse_args()
    outs = generate_all_deliverables(cli.repo_root, author=cli.author, affiliation=cli.affiliation)
    for k, p in outs.items():
        print(f"Saved {k}: {p} ({p.stat().st_size:,} B)")
