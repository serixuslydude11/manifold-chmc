"""Generate ready-to-present & ready-to-print deliverables from verified JSON & figure assets.

Produces:
  1. ``exports/presentation_deck.html`` — Self-contained 16-slide (13 main + 3 Q&A) interactive
     HTML5 presentation deck with embedded Figures 1-7 and clean PDF print styles.
  2. ``exports/poster_48x36.{pdf,png,svg}`` — Tri-fold 48" x 36" ISEF poster board (only with ``--poster``).
  3. ``exports/paper_overleaf.zip`` — One-click Overleaf upload bundle (paper.tex + figures/).
  4. ``exports/paper_preview.html`` — Standalone styled academic HTML preview of docs/paper.md.
  5. Formatted vector PDFs for every readable Markdown document + presentation deck via headless Chrome + KaTeX.
"""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Dict, List, Tuple
import zipfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

AUTHOR = "Aldiyar Adilbek"
AFFILIATION = "Ziyatker Turan"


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


def _tower_facts(m: Dict[str, object]) -> Dict[str, str]:
    """Branch-coverage strings for S = 1, 2, 3, read from the archived benchmark rows."""
    rows = {(r["problem_name"], r["method"]): r for r in m["p4"]["branches"] + m["s3"]["branches_s3"]}
    names = [f"kresling_s{s}_n4" for s in (1, 2, 3)]

    def cov(method: str) -> List[str]:
        return [f"{rows[n, method]['n_branches_found']}/{rows[n, method]['n_branches_total']}" for n in names]

    pt = [rows[n, "PT-CHMC (DEO)"] for n in names]
    rw = [rows[n, "PT-RW-MCMC (DEO)"] for n in names]
    lb = [rows[n, "L-BFGS-B (global)"] for n in names]
    valid = [re.search(r"near-branch=(\d+)/(\d+)", r["notes"]).groups() for r in lb]
    fail = [100.0 * (1.0 - int(a) / int(b)) for a, b in valid]
    return {
        "pt_cov": ", ".join(cov("PT-CHMC (DEO)")),
        "rw_cov": ", ".join(cov("PT-RW-MCMC (DEO)")),
        "lb_cov": ", ".join(cov("L-BFGS-B (global)")),
        "rw_s3": cov("PT-RW-MCMC (DEO)")[2],
        "lb_s3": cov("L-BFGS-B (global)")[2],
        "lb_r": ", ".join(f"{int(b):,}" for _, b in valid),
        "lb_r_s3": f"{int(valid[2][1]):,}",
        "lb_fail": f"{min(fail):.0f}–{max(fail):.0f}%",
        "pt_rt": " / ".join(f"{r['round_trips']:,}" for r in pt),
        "rw_rt": " / ".join(str(r["round_trips"]) for r in rw),
        "rw_viol": f"{100 * min(r['max_constraint_residual'] for r in rw):.0f}–{100 * max(r['max_constraint_residual'] for r in rw):.0f}%",
        "s2_tv": f"{pt[1]['tv_vs_laplace']:.3f}",
    }


def build_presentation_deck_html(
    out_path: str | Path = "exports/presentation_deck.html",
    repo_root: str | Path = ".",
    author: str | None = AUTHOR,
    affiliation: str | None = AFFILIATION,
) -> Path:
    """Build a self-contained 16-slide interactive HTML5 presentation deck (offline + print-to-PDF)."""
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

    tw = _tower_facts(m)
    asym_lb = m["asym"]["lbfgs_global"]
    pt_s3 = m["s3"]["branches_s3"][0]
    sp_rows = [r for r in m["vj"].get("sparse_1000dof_scaling", []) if r["gram_solver"] == "banded_cholesky"]
    top_sp = max(sp_rows, key=lambda r: r["n_dofs"]) if sp_rows else m["vj"]["verlet_scaling"][-1]
    top_dofs = top_sp["n_dofs"]
    conv = {r["n_dofs"]: r["rhat"] for r in m["vj"]["convergence_runs"]}
    top_constr = top_sp["n_constraints"]
    top_pairs = top_sp["total_vf_pairs"] + top_sp["total_ee_pairs"]
    top_wall = top_sp["wall_time_incl_jit_s"]
    top_prune = top_sp["pair_reduction_factor"]

    fe = m["p5"]["free_energy_design"]
    kz, ki = (m["p5"]["kresling_same_thick_physics_eval"][k] for k in ("theta_zero_in_thick_physics", "theta_ipc_in_thick_physics"))
    snap_z, snap_i = (m["p5"]["kresling_snap_paths"][k] for k in ("theta_zero_in_thick_physics", "theta_ipc_in_thick_physics"))
    sz, si = (m["st"]["same_thick_physics_eval"][k] for k in ("theta_zero_in_thick_physics", "theta_ipc_in_thick_physics"))
    st_zero = m["st"]["stent_ift_zero"]
    k_quad = [r for r in m["cb"]["kresling"] if r.get("contact_model") == "quadratic"]
    k_ipc = m["cb"]["kresling"][-1]
    quad_loss = [r["same_thick_eval"]["true_objective_loss"] for r in k_quad]
    pt_ipc = m["cb"]["pt_chmc_sampling"][-1]
    pt_quad = [r for r in m["cb"]["pt_chmc_sampling"] if r["contact_model"] == "quadratic"]

    asym = m["asym"]
    asym_pool = [round(100 * p, 1) for p in asym["pooled_pt_chmc_probs"]]
    asym_lap = [round(100 * p, 1) for p in asym["manifold_laplace_free_energy_probs"]]

    slides_html = [
        # Slide 1: Title
        f"""
        <section class="slide title-slide active">
          <div class="pill">PURE-JAX (FLOAT64) · $0 BUDGET · ZERO EXTERNAL DATASETS</div>
          <h1>Differentiable Inverse Design of Finite-Thickness Multi-Stable Mechanical Metamaterials via Symplectic <code>RATTLE-CHMC</code></h1>
          <p class="subtitle">Curved Holonomic Constraint Manifolds · Smooth Panel Contact · Non-Reversible Parallel Tempering · Accept/Reject-Free Inverse Design</p>
          {author_line}
          <div class="badge-grid">
            <div class="badge"><div class="val">R&#770; ≤ {max_rhat:.3f}</div><div class="lbl">Converged 12→243 DOFs<br>{min(esjd_ratios):.0f}–{max(esjd_ratios):.0f}× faster ESJD/s</div></div>
            <div class="badge"><div class="val">{top_dofs:,} DOFs</div><div class="lbl">Speed Test, RCM-Banded Verlet<br>{top_pairs//1000:,}k contact pairs</div></div>
            <div class="badge"><div class="val">8/8 (100%)</div><div class="lbl">3-Story Kresling Snapping<br>vs. {tw['rw_s3']} PT-RW &amp; {tw['lb_s3']} L-BFGS-B</div></div>
            <div class="badge"><div class="val">0.3 mm</div><div class="lbl">Kresling and Stent Designs for Cardstock<br>IFT err = 2.04×10⁻¹⁰</div></div>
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
              <h3>Failure 2: Crossed Panels</h3>
              <p>Zero-thickness kinematic models let panels pass through each other, so the best design can be one that no real sheet can fold.</p>
              <p>In a model of 0.3 mm cardstock, the Kresling designed without contact has a collapsed state <b>{kz["energy_gap"]:.0f}</b> energy units above the deployed one.</p>
            </div>
            <div class="card accent-blue">
              <h3>Failure 3: Trapped Basins &amp; Broken Grads</h3>
              <p>Snapping barriers (~30 k<sub>B</sub>T per story) trap local optimizers, single-temp samplers, and even tempered ambient <code>PT-RW-MCMC</code>.</p>
              <p>Naive backpropagation through discrete Metropolis–Hastings accept/reject steps yields biased or zero gradients.</p>
            </div>
          </div>
          <div class="callout"><b>Approach:</b> Combine finite-thickness contact with a crossing guard, symplectic cotangent-bundle sampling (<code>RATTLE-CHMC</code> + <code>PT-CHMC</code>), and accept/reject-free inverse design in one pure-JAX <code>float64</code> engine.</div>
        </section>""",
        # Slide 3: Physics
        """
        <section class="slide">
          <h2>2. Differentiable Finite-Thickness Origami Mechanics</h2>
          <div class="two-col">
            <div class="card">
              <h3>NaN-Safe N4B5 Bar–Hinge Elasticity</h3>
              <div class="eq">U<sub>el</sub>(q) = ½ Σ k<sub>e</sub>(√(‖q<sub>v</sub>−q<sub>u</sub>‖² + 10⁻¹⁸) − L<sub>e</sub>⁰)² + ½ Σ k<sub>h</sub> wrap(φ<sub>h</sub>(q) − φ<sub>h</sub>⁰)²</div>
              <ul>
                <li>Branch-cut-free wrapped dihedral angle via <code>atan2(sin δ, cos δ)</code>.</li>
                <li>Double-<code>where</code> predicate (<code>x²+y² &gt; 10⁻⁴⁸</code>) eliminates degenerate-triangle NaNs.</li>
                <li>Parameterized Miura-ori tessellations, multi-story Kresling towers, and Kuribayashi–You waterbomb stents.</li>
              </ul>
            </div>
            <div class="card">
              <h3>Smooth VF/EE IPC Contact Barrier</h3>
              <div class="eq">b(d; d&#770;, κ) = −κ (d − d&#770;)² ln(d / d&#770;) &nbsp; (0 &lt; d &lt; d&#770;)</div>
              <ul>
                <li>Exact 7-region point–triangle (VF) &amp; 9-region segment–segment (EE) distances: match exact QP to <b>9.02×10⁻¹³</b> (VF) &amp; <b>2.67×10⁻¹⁵</b> (EE).</li>
                <li>C¹ cross-product edge–edge mollifier removes parallel-edge kinks.</li>
                <li>Finite steps can jump over the barrier, so states with crossed panels get infinite energy and are rejected.</li>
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
            <span><b>Triangle-inequality exact Verlet replay:</b> 4.9× faster at 243 DOFs · 507 DOFs in 61.5s · long runs converge at 363/507/1,083 DOFs (R&#770; = {conv[363]:.3f}/{conv[507]:.3f}/{conv[1083]:.3f})</span>
            <span><b>3-Story Kresling (8 branches):</b> PT-CHMC visits 8/8 ({pt_s3['round_trips']} RT, no crossed panels) vs. {tw['rw_s3']} PT-RW &amp; {tw['lb_s3']} L-BFGS-B at matched run time (R={tw['lb_r_s3']}) · occupancy from 24 chains: TV={m['s3']['pt_chmc_long_run']['tv_vs_laplace']:.3f} to Laplace</span>
          </div>
        </section>""",
        # Slide 7: Figure 2
        f"""
        <section class="slide">
          <h2>6. Multi-Stable Branch Discovery With 9 Methods</h2>
          <img class="fig-img" src="{f2}" alt="Figure 2: Branch discovery"/>
          <div class="takeaway-row">
            <span><b>PT-CHMC (DEO):</b> {tw['pt_cov']} ({tw['pt_rt']} RT, |c|=1.0×10⁻¹¹); 2-story occupancy matches Laplace to TV={tw['s2_tv']}</span>
            <span><b>PT-RW-MCMC (same β ladder &amp; run time):</b> {tw['rw_cov']} ({tw['rw_rt']} RT)</span>
            <span><b>Global L-BFGS-B (R={tw['lb_r']}, σ=0.8):</b> {tw['lb_cov']} with {tw['lb_fail']} restart failure</span>
          </div>
        </section>""",
        # Slide 8: Inverse Design Math
        f"""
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
                <li>Separate validation run (100% deployed start): <b>P<sub>col</sub>: {fe["init_prob_col"]:.3f} → {fe["final_prob_col"]:.3f} ± {fe["final_prob_col_std_err"]:.3f}</b> (target 0.80).</li>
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
          <h2>8. Free-Energy Programming &amp; Designs for 0.3 mm Cardstock</h2>
          <img class="fig-img" src="{f3}" alt="Figure 3: Inverse design"/>
          <div class="takeaway-row">
            <span><b>Kresling, both scored in the 0.3 mm model:</b> designed without contact ΔU={kz["energy_gap"]:+.1f}, stroke {kz["stroke"]:.3f}; designed with contact ΔU={ki["energy_gap"]:+.2f}, stroke {ki["stroke"]:.3f}. All four states are stable.</span>
            <span><b>60-DOF stent, same model:</b> without contact {sz["area_compaction_pct"]:.1f}% smaller outer area with |θ|²={sz["actuation_norm_sq"]:.1f}; with contact {si["area_compaction_pct"]:.1f}% with |θ|²={si["actuation_norm_sq"]:.1f}</span>
            <span><b>Limit:</b> to snap, the diagonals must stretch {100 * snap_z["max_diagonal_stretch"]:.0f}% and {100 * snap_i["max_diagonal_stretch"]:.0f}%, more than cardstock usually gives. ΔU near 0 and the {si["area_compaction_pct"]:.0f}% are best cases that need panels to fold flat at the creases.</span>
          </div>
        </section>""",
        # Slide 10: Figure 6 (New Scientific Extensions!)
        f"""
        <section class="slide">
          <h2>9. Extensions: Entropic Stabilization, Contact Baselines &amp; {top_dofs:,}-DOF Speed Test</h2>
          <img class="fig-img" src="{f6}" alt="Figure 6: Scientific extensions"/>
          <div class="takeaway-row">
            <span><b>Asymmetric 2-story Kresling:</b> PT-CHMC ({asym_pool}%) is close to Laplace ({asym_lap}%, TV={asym['pooled_vs_laplace_tv_distance']:.3f}, R&#770;≤{max(asym['pt_chmc_from_deployed']['rhat_height'], asym['pt_chmc_from_highest']['rhat_height']):.3f})</span>
            <span><b>Quadratic penalty vs. IPC (0.3 mm Kresling, same scoring model):</b> loss {min(quad_loss):.3f} to {max(quad_loss):.3f} for 4 stiffnesses vs. {k_ipc["same_thick_eval"]["true_objective_loss"]:.3f}</span>
            <span><b>RCM-Banded O(M b²) RATTLE:</b> faster than dense O(M³) at 806 and 1,014 constraints → <b>{top_dofs:,} DOFs ({top_pairs//1000:,}k pairs)</b> in {top_wall:.0f}s ({top_prune:.0f}× prune, 120-step speed test); long run converges (R&#770; = {conv[1083]:.3f})</span>
          </div>
        </section>""",
        # Slide 11: Figure 7 (Advanced Physics & Programmable Logic)
        (f"""
        <section class="slide">
          <h2>10. Extensions With Thick Panels: Dry Friction, Thermal Stent &amp; S=2 Logic</h2>
          <img class="fig-img" src="{f7}" alt="Figure 7: Advanced physics and programmable logic"/>
          <div class="takeaway-row">
            <span><b>IPC Dry Friction (μ=0.35):</b> W<sub>diss</sub>={adv['friction_hysteresis']['mu_035']['dissipated_energy']:.1f} (μ=0: 0.00), |c|=2.0×10⁻¹⁵</span>
            <span><b>Thermal Stent, simplified NiTi law (20→37°C):</b> +{adv['niti_thermal_stent']['area_expansion_pct']:.1f}% outer cross-section, d<sub>min</sub>={adv['niti_thermal_stent']['min_d_sweep']:.3f} (IFT err {adv['niti_thermal_stent']['ift_vs_fd_max_err']:.1e})</span>
            <span><b>S=2 Sequential Logic:</b> DD→CD (F<sub>c1</sub>={adv['s2_sequential_logic']['f_crit_dd_to_cd']:.2f}) → CC (F<sub>c2</sub>={adv['s2_sequential_logic']['f_crit_cd_to_cc']:.2f}), DC higher by {adv['s2_sequential_logic']['selectivity_gap_dc_minus_cd']:.2f} · barriers (upper bounds) {adv['s2_sequential_logic']['barrier_dd_to_cd']:.1f} &lt; {adv['s2_sequential_logic']['barrier_dd_to_dc']:.1f}</span>
          </div>
        </section>""" if (f7 and adv) else ""),
        # Slide 12: Figure 4 + Live Links
        f"""
        <section class="slide">
          <h2>11. Sub-$1 Cardstock Print Pack &amp; Interactive 3D Models</h2>
          <img class="fig-img" src="{f4}" alt="Figure 4: Isometric crease patterns"/>
          <div class="takeaway-row">
            <span><b>Exact isometric unfolding:</b> err ≤ 1.3×10⁻¹⁵ · 9 watertight <code>.stl</code> meshes · 8-page 1:1 calibrated <code>cardstock_print_pack.pdf</code></span>
            <span><b>Status:</b> Physical fold test scripted (blind A/B protocol), not yet performed. Either cell may crumple before it snaps.</span>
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
                <li><b>Automated pytest suite (43/43):</b> 100% passing in strict <code>float64</code> (check_grads, QP distances, IPC friction, RATTLE reversibility, Hausdorff &amp; jitter unbiasedness, DEO detailed balance, KKT-IFT, Verlet &amp; RCM-banded Cholesky).</li>
                <li><b>Zero external datasets · $0 budget:</b> Everything runs on ordinary CPUs, plus one free Colab GPU session for part of the 1,083-DOF run.</li>
                <li><b>Full transparency:</b> Every figure reads strictly from archived JSON outputs.</li>
              </ul>
            </div>
            <div class="card accent-orange">
              <h3>Honest Limitations &amp; Roadmap</h3>
              <ul>
                <li><b>Physical tabletop test:</b> Ready-to-print 1:1 calibrated PDF &amp; blind checklist prepared; not yet performed.</li>
                <li><b>Panel stretch:</b> model panels stretch without limit. Both Kresling designs need {100 * snap_i["max_diagonal_stretch"]:.0f}–{100 * snap_z["max_diagonal_stretch"]:.0f}% to snap, so a design with a stretch limit is the next step.</li>
                <li><b>Further mechanics:</b> Cyclic crease visco-plastic fatigue &amp; multi-ring flared stents.</li>
                <li><b>Large sheets:</b> converged at 1,083 DOFs; 867 DOFs is a speed test only, and larger sheets are untested. Next: multigrid/domain-decomposition Gram solvers for 5,000+ DOF shells.</li>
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
              <li><b>Pooled-bias-corrected ESS<sub>ref</sub>:</b> combines per-chain variance MSE (e&#772;<sub>c</sub>/M) with pooled systematic bias squared (e<sub>pooled</sub>), so M stuck copies never get M× free credit. <code>RATTLE-CHMC</code> wins on {len(eref_wins)} of {len(eref_ratios)} sizes by <b>{min(eref_wins):.1f}–{max(eref_wins):.1f}×</b> in ESS<sub>ref</sub>/s (161–2,761 vs. 1.8–3.2 draws; even 50× longer RW on <code>miura_2x2</code> only reaches 3.4 vs. 2,761).</li>
              <li><b>Physical ESJD/s:</b> measures squared displacement along the folding coordinate per wall-clock second with zero bias floor—<code>RATTLE-CHMC</code> wins by <b>{min(esjd_ratios):.0f}–{max(esjd_ratios):.0f}×</b> across 12→243 DOFs.</li>
            </ul>
          </div>
        </section>""",
        # Backup Slide 14: Q&A 2 (Non-strawman branches & Contact)
        f"""
        <section class="slide">
          <div class="pill">BACKUP Q&amp;A 2</div>
          <h2>Q: Were Your Baselines Set Up to Lose—and What About Other Contact Models?</h2>
          <div class="two-col">
            <div class="card">
              <h3>Branch Baselines</h3>
              <ul>
                <li><b>PT-RW-MCMC (DEO):</b> given the same β ladder and matched run time, it reaches {tw['rw_cov']} with {tw['rw_rt']} round trips (worst bar violations {tw['rw_viol']}).</li>
                <li><b>Global L-BFGS-B (σ=0.8, R={tw['lb_r']} restarts):</b> finds {tw['lb_cov']} of the branches and {asym_lb['n_branches_found']}/4 on the asymmetric tower. {tw['lb_fail']} of restarts fail, and it gives no equilibrium occupancies.</li>
              </ul>
            </div>
            <div class="card">
              <h3>Quadratic Contact Penalty vs. IPC</h3>
              <ul>
                <li><b>Design (0.3 mm Kresling, one scoring model):</b> quadratic penalties reach a loss of {min(quad_loss):.3f} to {max(quad_loss):.3f} for 4 stiffnesses, the IPC barrier {k_ipc["same_thick_eval"]["true_objective_loss"]:.3f}.</li>
                <li><b>Sampling (1-story tower, {pt_ipc["n_states_all_replicas"]:,} states on all replicas):</b> quadratic penalties with k={", ".join(f"{r['kappa']:,.0f}" for r in pt_quad)} leave {" / ".join(str(r["hits_all_replicas"]) for r in pt_quad)} touching or crossed states; IPC with the guard leaves {pt_ipc["hits_all_replicas"]}.</li>
                <li>A stiff enough quadratic penalty also works. The barrier has no force at the sheet thickness and grows without bound at contact, and the guard rules out crossed panels at any stiffness.</li>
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
              <li><b>Exact Analytical Sparse Gram + RCM-Banded Cholesky:</b> Replaces O(M) reverse-mode <code>jacrev</code> and O(M²D) <code>J Jᵀ</code> with O(M) bar-gauge assembly (matches dense <code>G</code> to <b>8.88×10⁻¹⁶</b>) and Reverse Cuthill–McKee O(M b²) banded Cholesky (matches dense solve to <b>1.56×10⁻¹²</b>), slower than dense O(M³) Cholesky at 462 constraints, faster at 806, and timed up to <b>{top_dofs:,} DOFs ({top_constr} constraints, {top_pairs//1000:,}k pairs)</b>.</li>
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
  .fig-img {{ width: 100%; min-height: 0; max-height: 525px; object-fit: contain; margin: auto 0; border-radius: 6px; }}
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
    @page {{ size: 11in 6.8in; margin: 0; }}
    * {{ -webkit-print-color-adjust: exact !important; print-color-adjust: exact !important; }}
    body {{ background: #fff; overflow: visible; }}
    .nav, .prog {{ display: none; }}
    .deck {{ display: block; height: auto; padding: 0; }}
    .slide {{ display: flex !important; width: 11in; height: 6.8in; max-width: none; max-height: none; box-shadow: none; border-radius: 0; page-break-after: always; break-after: page; margin: 0; }}
    .slide:last-child {{ page-break-after: auto; break-after: auto; }}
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
    author: str | None = AUTHOR,
    affiliation: str | None = AFFILIATION,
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
    tw = _tower_facts(m)
    pt_s3 = m["s3"]["branches_s3"][0]
    s3_tot = sum(int(v) for v in pt_s3["branch_counts"].values())
    pen_ch = m["pen"]["penalty_sweep"][0]
    pen_rw10 = m["pen"]["penalty_sweep"][-1]
    pen_spread = pen_ch["obs_std"] / pen_rw10["obs_std"]
    sp_rows = [r for r in m["vj"].get("sparse_1000dof_scaling", []) if r["gram_solver"] == "banded_cholesky"]
    top_sp = max(sp_rows, key=lambda r: r["n_dofs"]) if sp_rows else m["vj"]["verlet_scaling"][-1]
    kz, ki = (m["p5"]["kresling_same_thick_physics_eval"][k] for k in ("theta_zero_in_thick_physics", "theta_ipc_in_thick_physics"))
    sz, si = (m["st"]["same_thick_physics_eval"][k] for k in ("theta_zero_in_thick_physics", "theta_ipc_in_thick_physics"))
    snap_z, snap_i = (m["p5"]["kresling_snap_paths"][k] for k in ("theta_zero_in_thick_physics", "theta_ipc_in_thick_physics"))
    s_act = sz["actuation_norm_sq"] / si["actuation_norm_sq"]
    k_bar = snap_z["barrier_to_collapse"] / snap_i["barrier_to_collapse"]
    fe = m["p5"]["free_energy_design"]
    conv = {r["n_dofs"]: r["rhat"] for r in m["vj"]["convergence_runs"]}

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
        (f"R-hat ≤ {max_rhat:.3f} · {min(esjd_ratios):.0f}–{max(esjd_ratios):.0f}× ESJD/s", "Converged 12→243 DOFs (no crossed panels)"),
        (f"{top_sp['n_dofs']:,} DOFs ({top_sp['n_constraints']} constr)", f"Long run R-hat {conv[1083]:.3f} · RCM-banded Verlet ({top_sp['pair_reduction_factor']:.0f}× prune)"),
        ("100% Branches (2/2, 4/4, 8/8)", f"vs. {tw['rw_s3']} PT-RW & {tw['lb_s3']} L-BFGS-B (3-story, equal time)"),
        (f"{k_bar:.1f}× Easier to Close", "Kresling designed with vs. without contact (0.3 mm model)"),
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
        "• Finite-Thickness Panel Contact: Without contact, designs fold\n"
        "  panels through each other. In a 0.3 mm model with contact they\n"
        f"  lose their energy balance and need {s_act:.1f}× the stent actuation.\n\n"
        "• Disconnected Basins & Broken Gradients: ~30 k_BT snapping\n"
        "  barriers trap local/tempered-RW baselines, and MH accept/reject\n"
        "  steps cannot be naively backpropagated."
    )
    ax.text(0.85, 29.8, t1, fontsize=9.3, color="#1D2733", va="top", linespacing=1.35, zorder=4)

    _box(0.5, 13.0, 11.1, 9.3, "2. Differentiable Physics (N4B5 + C² IPC)", "#0072B2")
    t2 = (
        "NaN-Safe N4B5 Bar–Hinge Elasticity:\n"
        "  U_el(q) = ½ Σ k_e (||q_v - q_u|| - L_e^0)² + ½ Σ k_h wrap(φ_h - φ_h^0)²\n"
        "  Double-where guarded atan2 eliminates 0/0 NaNs at collapsed faces.\n\n"
        "Smooth C² Incremental Potential Contact (IPC) Log-Barrier:\n"
        "  b(d; d_hat, κ) = -κ (d - d_hat)² ln(d / d_hat)   for 0 < d < d_hat\n"
        "  • Exact 7-region VF (err 9.02e-13 vs SLSQP) & 9-region EE\n"
        "    (err 2.67e-15 vs 9-face KKT QP) + C¹ parallel-edge mollifier.\n"
        "  • Diverges smoothly to +∞ as d → 0+, with b''(d_hat) = 0. A guard\n"
        "    rejects any step that jumps across it into crossed panels.\n"
        "  • Passes float64 jax.test_util.check_grads up to 96 DOFs.\n\n"
        "Head-to-Head vs. Quadratic Soft-Contact Penalty:\n"
        "  • At 0.3 mm, 4 quadratic stiffnesses give designs as good as IPC\n"
        "    (loss within 0.004). In PT-CHMC, only the softest (k=2,500)\n"
        "    let panels touch or cross (134 of 14,400 states)."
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
        "    if 2 Δ_max ≥ skin, widens skin and replays identically.\n"
        "  • Exact Analytical Sparse Gram + Pure-JAX RCM-Banded O(M b²)\n"
        "    Cholesky (matches dense G to 8.88e-16): slower than dense at\n"
        f"    M = 462, faster at 806; runs to {top_sp['n_dofs']:,} DOFs ({top_sp['n_constraints']} constr, {(top_sp['total_vf_pairs']+top_sp['total_ee_pairs'])//1000:,}k pairs).\n\n"
        "Non-Reversible DEO Parallel Tempering (PT-CHMC):\n"
        "  Alternating even/odd swaps give ballistic O(K) round-trip rates\n"
        f"  ({tw['pt_rt']} RT) and uncover curved-manifold entropic\n"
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
        f"3-Story Kresling (48 DOFs): PT-CHMC visits 8/8 ({pt_s3['round_trips']} RT, {s3_tot:,} cold samples, R-hat={pt_s3['rhat_height']:.3f}) vs {tw['rw_s3']} PT-RW & {tw['lb_s3']} L-BFGS-B (equal time)",
        fontsize=8.3, color="#1E3A5F", ha="center", va="center", fontweight="bold", linespacing=1.35, zorder=4,
    )

    _box(12.4, 11.1, 23.2, 11.6, "5. Multi-Stable Branch Discovery (9 Methods) & Scientific Extensions (Entropic / Contact / 1,083 DOFs)", "#0E2944")
    _place_img(figs_dir / "fig2_branch_discovery.png", 12.55, 16.75, 22.9, 4.95)
    _place_img(figs_dir / "fig6_extensions_validation.png", 12.55, 11.35, 22.9, 5.30)

    _box(12.4, 0.7, 23.2, 9.9, "6. Differentiable Inverse Design: Free-Energy Programming & Kresling / 60-DOF Stent for 0.3 mm Cardstock", "#009E73")
    _place_img(figs_dir / "fig3_inverse_design_thickness.png", 12.55, 0.95, 22.9, 8.65)

    # --- RIGHT PANEL (x = 36.4 .. 47.5) ---
    _box(36.4, 21.4, 11.1, 9.5, "7. Accept/Reject-Free Inverse Design", "#009E73")
    t7 = (
        "1. Thermodynamic Free-Energy Gradients (PT-CHMC):\n"
        "   ∇_θ F_k(θ) = E_{π^(k)}[∇_θ U_θ(q)]\n"
        "   ∇_θ KL(p* || p) = β (p* - p)(∇_θ F_B - ∇_θ F_A)\n"
        "   • Independent validation (100% deployed start):\n"
        f"     P_col: {fe['init_prob_col']:.3f} → {fe['final_prob_col']:.3f} ± {fe['final_prob_col_std_err']:.3f} (target 0.80).\n\n"
        "2. KKT Implicit Function Theorem (IFT) Adjoint:\n"
        "   [H_qq  J_q^T; J_q  0] [v_q; v_λ] = [∇_q L; 0]\n"
        "   • Verified vs. central FD (float64):\n"
        "     24-DOF Kresling: max_err = 1.126e-08\n"
        "     60-DOF Stent:    max_err = 2.036e-10\n\n"
        "3. Both Designs Scored in One 0.3 mm Contact Model:\n"
        f"   • Kresling ΔU: {kz['energy_gap']:+.1f} without contact, {ki['energy_gap']:+.2f} with (best case)\n"
        f"   • Stent: area −{si['area_compaction_pct']:.0f}% at most; {s_act:.1f}× |θ|² without contact"
    )
    ax.text(36.75, 29.85, t7, fontsize=9.1, color="#1D2733", va="top", linespacing=1.35, zorder=4)

    _box(36.4, 9.3, 11.1, 11.6, "8. Sub-$1 Cardstock Fabrication Protocol", "#0072B2")
    _place_img(figs_dir / "fig4_crease_patterns.png", 36.6, 12.1, 10.7, 7.8)
    t8 = (
        "• Isometric unfolding error ≤ 1.3×10^-15 · 9 watertight .stl meshes.\n"
        "• 8-page 1:1 calibrated print pack (cardstock_print_pack.pdf).\n"
        f"• Status: not yet folded. Model: A needs {k_bar:.1f}× more energy to close than B.\n"
        f"  Diagonals must stretch {100 * snap_z['max_diagonal_stretch']:.0f}% / {100 * snap_i['max_diagonal_stretch']:.0f}%, so either may crumple."
    )
    ax.text(36.75, 11.8, t8, fontsize=8.65, color="#1D2733", va="top", linespacing=1.34, zorder=4)

    _box(36.4, 0.7, 11.1, 8.1, "9. Verification, Limitations & References", "#0E2944")
    t9 = (
        "Automated Verification: 43/43 float64 pytest checks passing (exact\n"
        "grads, QP distances, IPC friction, RATTLE reversibility, Hausdorff,\n"
        "jitter unbiasedness, KKT-IFT, thermal stent, S=2 logic & RCM banded).\n\n"
        "Extensions & Limitations: IPC dry friction (W_diss=23.9), thermal stent\n"
        "(simplified NiTi law, 20→37°C, +56% area), S=2 logic (barriers 7.7 < 11.7).\n"
        "Contact beside creases is not modelled. Fold test not yet done.\n\n"
        "Key References: [1] Andersen (1983) RATTLE · [2] Lelièvre et al.\n"
        "(2019) Constrained HMC · [3] Syed et al. (2022) Non-Reversible PT\n"
        "[4] Liu & Paulino (2017) bar-and-hinge · [5] Li et al. (2020) IPC ·\n"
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
    author: str | None = AUTHOR,
    affiliation: str | None = AFFILIATION,
) -> Path:
    """Create a self-contained Overleaf-ready .zip containing paper.tex + figures/."""
    root = Path(repo_root)
    tex_src = (root / "docs/paper.tex").read_text(encoding="utf-8")
    tex_fixed = tex_src.replace("../exports/figures/", "figures/")
    if author or affiliation:
        auth_tex = author or r"\texttt{manifold-chmc} Research Codebase"
        aff_tex = affiliation or r"Pure-JAX (\texttt{float64}) Computational Mechanics \& Symplectic Sampling Engine"
        tex_fixed = re.sub(
            r"\\author\{.*?\n\}",  # to the brace on its own line, past nested braces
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


def render_markdown_to_html(
    md_path: str | Path,
    out_path: str | Path,
    repo_root: str | Path = ".",
    title: str | None = None,
    academic_serif: bool = False,
    use_katex_cdn: bool = True,
) -> Path:
    """Render any repository Markdown document into publication-grade print-ready HTML.

    Handles YAML frontmatter, fenced code blocks, single- and multi-line ``$$...$$``
    display math, inline ``$...$`` math (immune to currency ``$0``/``$1`` and escaped
    ``\\$``), inline ``code``, blockquotes, checkboxes, nested lists, aligned tables
    with automatic print fit-to-width scaling, and base64-embedded relative images.
    """
    md_file = Path(md_path).resolve()
    root = Path(repo_root).resolve()
    md_text = md_file.read_text(encoding="utf-8")
    lines = md_text.splitlines()

    subtitle_meta = ""
    i = 0
    if lines and lines[0].strip() == "---":
        fm_end = -1
        for k in range(1, min(len(lines), 20)):
            if lines[k].strip() == "---":
                fm_end = k
                break
        if fm_end > 0:
            for fl in lines[1:fm_end]:
                if fl.lower().startswith("description:"):
                    subtitle_meta = fl.split(":", 1)[1].strip()
            i = fm_end + 1

    def _inline(text: str) -> str:
        tokens: List[str] = []

        def _stash(raw_html: str) -> str:
            idx = len(tokens)
            tokens.append(raw_html)
            return f"\x00TOK{idx}\x00"

        # 1. Protect inline code spans first so $, *, _ inside backticks stay untouched
        s = re.sub(r"`([^`]+)`", lambda m: _stash(f"<code>{html.escape(m.group(1))}</code>"), text)

        # 2. Protect escaped literal dollar signs (\$ -> $) and escaped asterisks (\* -> *)
        s = re.sub(r"\\\$", lambda _: _stash('<span class="no-math">$</span>'), s)
        s = re.sub(r"\\\*", lambda _: _stash("*"), s)

        # 3. Protect inline LaTeX math ($...$ without leading/trailing whitespace or currency prose)
        def _repl_math(m: re.Match) -> str:
            inner = m.group(1)
            if re.match(r"^\d[\d,.]*[-–\s]+[A-Za-z]{3,}", inner):
                return m.group(0)
            return _stash(f'<span class="k-math">{html.escape(inner)}</span>')

        s = re.sub(r"\$(?!\s)([^$\n]+?)(?<!\s)\$", _repl_math, s)

        # 4. Protect markdown links [label](href)
        def _repl_link(m: re.Match) -> str:
            lbl_h = html.escape(m.group(1))
            lbl_h = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", lbl_h)
            lbl_h = re.sub(r"\*([^*]+)\*", r"<i>\1</i>", lbl_h)
            return _stash(f'<a href="{html.escape(m.group(2))}">{lbl_h}</a>')

        s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", _repl_link, s)

        # 5. Escape remaining plain prose and apply bold/italic/strikethrough
        s = html.escape(s)
        s = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", s)
        s = re.sub(r"\*([^*\n]+)\*", r"<i>\1</i>", s)
        s = re.sub(r"~~([^~]+)~~", r"<del>\1</del>", s)
        s = s.replace(r"\|", "|")

        # 6. Restore protected tokens (including links wrapping inline code)
        for _ in range(3):
            if "\x00TOK" not in s:
                break
            s = re.sub(r"\x00TOK(\d+)\x00", lambda m: tokens[int(m.group(1))], s)
        return s

    def _split_table_row(row: str) -> List[str]:
        inner = row.strip()
        if inner.startswith("|"):
            inner = inner[1:]
        if inner.endswith("|"):
            inner = inner[:-1]
        return [c.strip() for c in re.split(r"(?<!\\)\|", inner)]

    def _is_table_sep(row: str) -> bool:
        s = row.strip()
        if not (s.startswith("|") and s.endswith("|")):
            return False
        cells = _split_table_row(s)
        return bool(cells) and all(re.match(r"^:?-{2,}:?$", c.replace(" ", "")) for c in cells)

    def _parse_table_aligns(row: str) -> List[str]:
        aligns = []
        for c in _split_table_row(row):
            c = c.replace(" ", "")
            if c.startswith(":") and c.endswith(":"):
                aligns.append("center")
            elif c.endswith(":"):
                aligns.append("right")
            else:
                aligns.append("left")
        return aligns

    def _resolve_img(rel: str) -> str:
        cand = (md_file.parent / rel).resolve()
        if cand.exists() and cand.is_file():
            return _img_data_uri(cand)
        cand2 = (root / "exports/figures" / Path(rel).name).resolve()
        if cand2.exists() and cand2.is_file():
            return _img_data_uri(cand2)
        return rel

    html_parts: List[str] = []
    if subtitle_meta:
        html_parts.append(f'<div class="meta-banner">{_inline(subtitle_meta)}</div>')

    list_stack: List[Tuple[str, int]] = []
    in_table = False
    table_aligns: List[str] = []
    para_buf: List[str] = []
    quote_buf: List[str] = []

    def _flush_para():
        if para_buf:
            html_parts.append(f"<p>{_inline(' '.join(para_buf))}</p>")
            para_buf.clear()

    def _flush_quote():
        if quote_buf:
            html_parts.append(f"<blockquote>{_inline(' '.join(quote_buf))}</blockquote>")
            quote_buf.clear()

    def _close_lists(min_indent: int = -1):
        while list_stack and list_stack[-1][1] >= min_indent:
            tag, _ = list_stack.pop()
            html_parts.append(f"</{tag}>")

    def _close_table():
        nonlocal in_table, table_aligns
        if in_table:
            html_parts.append("</tbody></table></div>")
            in_table = False
            table_aligns = []

    doc_title = title or md_file.stem.replace("_", " ").title()

    while i < len(lines):
        raw = lines[i]
        stripped = raw.strip()
        indent = len(raw) - len(raw.lstrip(" "))

        if stripped.startswith("```"):
            _flush_para()
            _flush_quote()
            _close_lists()
            _close_table()
            lang = stripped[3:].strip()
            code_lines: List[str] = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1
            cls = f' class="lang-{html.escape(lang)}"' if lang else ""
            html_parts.append(f"<pre><code{cls}>{html.escape(chr(10).join(code_lines))}</code></pre>")
            continue

        if stripped.startswith("$$"):
            _flush_para()
            _flush_quote()
            _close_lists()
            _close_table()
            if stripped.endswith("$$") and len(stripped) > 4:
                eq = stripped[2:-2].strip()
                i += 1
            else:
                eq_lines = [stripped[2:]] if len(stripped) > 2 else []
                i += 1
                while i < len(lines):
                    cur_s = lines[i].strip()
                    if cur_s.endswith("$$"):
                        if len(cur_s) > 2:
                            eq_lines.append(cur_s[:-2])
                        i += 1
                        break
                    eq_lines.append(lines[i])
                    i += 1
                eq = "\n".join(eq_lines).strip()
            html_parts.append(f'<div class="k-display">{html.escape(eq)}</div>')
            continue

        if not stripped:
            _flush_para()
            _flush_quote()
            _close_table()
            _close_lists()
            i += 1
            continue

        if stripped in ("---", "***", "___"):
            _flush_para()
            _flush_quote()
            _close_table()
            _close_lists()
            html_parts.append("<hr/>")
            i += 1
            continue

        if stripped.startswith(">"):
            _flush_para()
            _close_table()
            _close_lists()
            qtxt = stripped[1:].strip()
            if qtxt:
                quote_buf.append(qtxt)
            i += 1
            continue
        else:
            _flush_quote()

        img_m = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", stripped)
        if img_m:
            _flush_para()
            _close_table()
            _close_lists()
            src = _resolve_img(img_m.group(2))
            html_parts.append(f'<figure><img src="{src}" alt="{html.escape(img_m.group(1))}"/></figure>')
            i += 1
            continue

        hm = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if hm:
            _flush_para()
            _close_table()
            _close_lists()
            lvl = len(hm.group(1))
            if lvl == 1 and title is None:
                doc_title = re.sub(r"[`*_]", "", hm.group(2)).replace(r"\$", "$")
            html_parts.append(f"<h{lvl}>{_inline(hm.group(2))}</h{lvl}>")
            i += 1
            continue

        if stripped.startswith("|") and stripped.endswith("|"):
            _flush_para()
            _close_lists()
            cells = _split_table_row(stripped)
            if not in_table:
                if i + 1 < len(lines) and _is_table_sep(lines[i + 1]):
                    table_aligns = _parse_table_aligns(lines[i + 1])
                    i += 1
                else:
                    table_aligns = ["left"] * len(cells)
                th_cells = [
                    f'<th style="text-align:{table_aligns[idx_c] if idx_c < len(table_aligns) else "left"}">{_inline(c.replace(chr(92) + "|", "|"))}</th>'
                    for idx_c, c in enumerate(cells)
                ]
                html_parts.append('<div class="tbl-wrap"><table><thead><tr>' + "".join(th_cells) + "</tr></thead><tbody>")
                in_table = True
            else:
                if not _is_table_sep(stripped):
                    td_cells = [
                        f'<td style="text-align:{table_aligns[idx_c] if idx_c < len(table_aligns) else "left"}">{_inline(c.replace(chr(92) + "|", "|"))}</td>'
                        for idx_c, c in enumerate(cells)
                    ]
                    html_parts.append("<tr>" + "".join(td_cells) + "</tr>")
            i += 1
            continue
        else:
            _close_table()

        ul_m = re.match(r"^[-*+]\s+(.*)$", stripped)
        ol_m = re.match(r"^(\d+)\.\s+(.*)$", stripped)
        if ul_m or ol_m:
            _flush_para()
            tag = "ul" if ul_m else "ol"
            item_txt = ul_m.group(1) if ul_m else ol_m.group(2)
            while i + 1 < len(lines):
                nxt = lines[i + 1]
                nxt_s = nxt.strip()
                nxt_ind = len(nxt) - len(nxt.lstrip(" "))
                if (
                    nxt_s
                    and nxt_ind >= indent + 2
                    and not re.match(r"^([-*+]|\d+\.)\s+", nxt_s)
                    and not nxt_s.startswith(("```", "|", ">", "#", "$$"))
                ):
                    item_txt += " " + nxt_s
                    i += 1
                else:
                    break
            while list_stack and (
                list_stack[-1][1] > indent or (list_stack[-1][1] == indent and list_stack[-1][0] != tag)
            ):
                old_t, _ = list_stack.pop()
                html_parts.append(f"</{old_t}>")
            if not list_stack or list_stack[-1][1] < indent:
                # Text between numbered items closes the list, so carry the source number over.
                start = f' start="{int(ol_m.group(1))}"' if ol_m and int(ol_m.group(1)) > 1 else ""
                html_parts.append(f"<{tag}{start}>")
                list_stack.append((tag, indent))
            cb_open = re.match(r"^\[ \]\s+(.*)$", item_txt)
            cb_done = re.match(r"^\[[xX]\]\s+(.*)$", item_txt)
            if cb_open:
                html_parts.append(f'<li class="chk"><span class="box">&#9744;</span> {_inline(cb_open.group(1))}</li>')
            elif cb_done:
                html_parts.append(f'<li class="chk"><span class="box">&#9745;</span> {_inline(cb_done.group(1))}</li>')
            else:
                html_parts.append(f"<li>{_inline(item_txt)}</li>")
            i += 1
            continue

        if (
            html_parts
            and html_parts[-1].startswith("<figure>")
            and stripped.startswith("*")
            and stripped.endswith("*")
            and not stripped.startswith("**")
        ):
            html_parts.append(f'<p class="figcaption">{_inline(stripped[1:-1])}</p>')
            i += 1
            continue

        _close_lists()
        para_buf.append(stripped)
        i += 1

    _flush_para()
    _flush_quote()
    _close_table()
    _close_lists()

    katex_head = ""
    katex_script = ""
    if use_katex_cdn:
        katex_head = (
            '<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css"/>\n'
            '<script src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>\n'
        )
        katex_script = """
<script>
(function() {
  function renderAll() {
    if (typeof katex !== 'undefined') {
      document.querySelectorAll('.k-display').forEach(function(el) {
        katex.render(el.textContent, el, {displayMode: true, throwOnError: false, strict: false});
      });
      document.querySelectorAll('.k-math').forEach(function(el) {
        katex.render(el.textContent, el, {displayMode: false, throwOnError: false, strict: false});
      });
    }
    document.querySelectorAll('.tbl-wrap').forEach(function(wrap) {
      var tbl = wrap.querySelector('table');
      if (!tbl) return;
      var avail = wrap.clientWidth || 680;
      if (tbl.scrollWidth > avail + 2) {
        var scale = Math.max(0.50, avail / tbl.scrollWidth);
        tbl.style.zoom = scale.toFixed(3);
      }
    });
  }
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', renderAll);
  } else {
    renderAll();
  }
})();
</script>
"""

    font_body = 'Georgia, "Times New Roman", serif' if academic_serif else '-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif'
    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>{html.escape(doc_title)}</title>
{katex_head}<style>
  @page {{
    size: letter;
    margin: 0.58in 0.58in 0.68in 0.58in;
    @bottom-center {{
      content: "Page " counter(page) " of " counter(pages);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
      font-size: 8pt;
      color: #64748b;
    }}
  }}
  * {{ box-sizing: border-box; -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
  body {{
    font-family: {font_body};
    max-width: 820px;
    margin: 24px auto;
    padding: 0 22px 40px;
    color: #1b222c;
    font-size: 10.2pt;
    line-height: 1.56;
    background: #ffffff;
  }}
  .meta-banner {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    font-size: 8.6pt;
    color: #334e68;
    background: #f0f6fc;
    border-left: 3px solid #0072B2;
    padding: 7px 12px;
    border-radius: 4px;
    margin-bottom: 14px;
  }}
  h1 {{
    font-size: 1.65rem;
    line-height: 1.24;
    color: #0e2944;
    margin: 0 0 10px;
    border-bottom: 2px solid #0072B2;
    padding-bottom: 7px;
    break-after: avoid;
  }}
  h2 {{
    font-size: 1.22rem;
    color: #0e2944;
    border-bottom: 1.2px solid #cbd7e6;
    padding-bottom: 4px;
    margin: 22px 0 8px;
    break-after: avoid;
  }}
  h3 {{ font-size: 1.04rem; color: #123c66; margin: 16px 0 6px; break-after: avoid; }}
  h4 {{ font-size: 0.96rem; color: #1e4e79; margin: 12px 0 4px; break-after: avoid; }}
  p {{ margin: 6px 0 9px; }}
  a {{ color: #0c4a7a; text-decoration: none; font-weight: 500; }}
  code {{
    font-family: "SFMono-Regular", Menlo, Consolas, monospace;
    font-size: 0.84em;
    background: #f1f5f9;
    color: #0f2942;
    padding: 1px 4px;
    border-radius: 3px;
  }}
  pre {{
    background: #f8fafc;
    border: 1px solid #d9e2ec;
    border-left: 3.5px solid #0e2944;
    border-radius: 5px;
    padding: 10px 12px;
    white-space: pre-wrap;
    word-break: break-word;
    overflow-x: visible;
    font-size: 7.4pt;
    line-height: 1.38;
    margin: 10px 0 12px;
    break-inside: avoid;
  }}
  pre code {{ background: transparent; padding: 0; font-size: inherit; color: #102a43; }}
  blockquote {{
    background: #f3f8fd;
    border-left: 3.5px solid #0072B2;
    margin: 10px 0 12px;
    padding: 8px 14px;
    border-radius: 0 5px 5px 0;
    color: #1e3a5f;
    break-inside: avoid;
  }}
  ul, ol {{ margin: 5px 0 9px; padding-left: 20px; }}
  li {{ margin-bottom: 4px; }}
  li.chk {{ list-style: none; margin-left: -18px; }}
  .box {{ font-size: 1.05em; color: #0072B2; margin-right: 4px; }}
  figure {{ margin: 14px 0 6px; text-align: center; break-inside: avoid; }}
  figure img {{ max-width: 100%; max-height: 6.8in; object-fit: contain; border: 1px solid #e2e8f0; border-radius: 4px; }}
  .figcaption {{ font-size: 8.6pt; color: #334e68; font-style: italic; margin: 2px 12px 14px; line-height: 1.44; }}
  .k-display {{
    background: #f8fafc;
    border-left: 3px solid #0072B2;
    padding: 8px 14px;
    margin: 10px 0;
    text-align: center;
    overflow-x: auto;
    break-inside: avoid;
  }}
  .katex {{ font-size: 1.02em; }}
  .tbl-wrap {{ width: 100%; margin: 10px 0 14px; overflow: hidden; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
    font-size: 7.7pt;
    line-height: 1.32;
  }}
  thead {{ display: table-header-group; }}
  tr {{ break-inside: avoid; }}
  th, td {{ border-bottom: 1px solid #d9e2ec; padding: 4px 5px; vertical-align: top; }}
  td code, th code {{ white-space: nowrap; font-size: 0.88em; }}
  th {{ background: #edf3f9; color: #0e2944; font-weight: 700; border-top: 1.5px solid #0e2944; border-bottom: 1.5px solid #9fb3c8; }}
  tbody tr:nth-child(even) {{ background: #fafcff; }}
  hr {{ border: none; border-top: 1px solid #dce4ee; margin: 16px 0; }}
  @media print {{
    body {{ max-width: none; margin: 0; padding: 0; font-size: 9.6pt; }}
    .tbl-wrap {{ width: 7.34in; }}
  }}
</style>
</head>
<body>
{''.join(html_parts)}
{katex_script}</body>
</html>
"""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    return out


def build_paper_preview_html(
    out_path: str | Path = "exports/paper_preview.html",
    repo_root: str | Path = ".",
) -> Path:
    """Render docs/paper.md into a styled, print-to-PDF academic HTML preview."""
    root = Path(repo_root)
    return render_markdown_to_html(
        root / "docs/paper.md",
        out_path=out_path,
        repo_root=root,
        title="manifold-chmc — Research Paper",
        academic_serif=True,
        use_katex_cdn=True,
    )


def _find_chrome_binary() -> str:
    candidates = [
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Chromium.app/Contents/MacOS/Chromium",
        "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
        shutil.which("google-chrome") or "",
        shutil.which("chromium") or "",
    ]
    for c in candidates:
        if c and Path(c).exists():
            return c
    raise RuntimeError("No headless Chromium/Chrome binary found for PDF rendering.")


def render_html_to_pdf(
    html_path: str | Path,
    pdf_path: str | Path,
    chrome_bin: str | None = None,
    virtual_time_budget_ms: int = 10000,
) -> Path:
    """Render a local HTML file to a vector PDF via headless Chrome (with KaTeX math)."""
    chrome = chrome_bin or _find_chrome_binary()
    src = Path(html_path).resolve()
    dst = Path(pdf_path).resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        chrome,
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--virtual-time-budget={int(virtual_time_budget_ms)}",
        f"--print-to-pdf={dst}",
        src.as_uri(),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
    if proc.returncode != 0 or not dst.exists() or dst.stat().st_size < 1024:
        raise RuntimeError(
            f"Chrome PDF export failed for {src.name} (rc={proc.returncode}): {proc.stderr[-400:]}"
        )
    return dst


def export_all_readable_pdfs(repo_root: str | Path = ".") -> Dict[str, Path]:
    """Export every readable Markdown document (and HTML slide deck) to formatted PDFs."""
    root = Path(repo_root).resolve()
    chrome = _find_chrome_binary()
    md_targets = [
        ("README", root / "README.md", root / "README.pdf", False),
        ("paper", root / "docs/paper.md", root / "docs/paper.pdf", True),
        ("complete_guide", root / "docs/complete_guide.md", root / "docs/complete_guide.pdf", False),
        ("presentation_and_qa", root / "docs/presentation_and_qa.md", root / "docs/presentation_and_qa.pdf", False),
        ("physical_fold_test_checklist", root / "docs/physical_fold_test_checklist.md", root / "docs/physical_fold_test_checklist.pdf", False),
        ("lab_log", root / "docs/lab_log.md", root / "docs/lab_log.pdf", False),
        ("PROJECT_SPEC", root / "docs/PROJECT_SPEC.md", root / "docs/PROJECT_SPEC.pdf", False),
    ]
    outputs: Dict[str, Path] = {}
    with tempfile.TemporaryDirectory(prefix="mchmc_pdf_") as td:
        td_p = Path(td)
        for key, md_p, pdf_p, is_serif in md_targets:
            if not md_p.exists():
                continue
            tmp_html = td_p / f"{key}.html"
            render_markdown_to_html(
                md_p, tmp_html, repo_root=root, academic_serif=is_serif, use_katex_cdn=True
            )
            render_html_to_pdf(tmp_html, pdf_p, chrome_bin=chrome)
            outputs[f"{key}_pdf"] = pdf_p

    deck_html = root / "exports/presentation_deck.html"
    if deck_html.exists():
        deck_pdf = root / "exports/presentation_deck.pdf"
        render_html_to_pdf(deck_html, deck_pdf, chrome_bin=chrome, virtual_time_budget_ms=5000)
        outputs["presentation_deck_pdf"] = deck_pdf
    return outputs


def generate_all_deliverables(
    repo_root: str | Path = ".",
    author: str | None = AUTHOR,
    affiliation: str | None = AFFILIATION,
    poster: bool = False,
) -> Dict[str, Path]:
    """Generate cardstock print pack PDF, 16-slide HTML deck, Overleaf zip & paper preview.

    The poster text is written by hand in ``build_poster_48x36``, so the poster is rebuilt only on request.
    """
    from manifold_chmc.geometry import export_cardstock_print_pack_pdf

    root = Path(repo_root)
    print_pack = export_cardstock_print_pack_pdf(
        root / "exports/cardstock_print_pack.pdf",
        phase5_json=root / "exports/phase5_results.json",
    )
    deck = build_presentation_deck_html(
        root / "exports/presentation_deck.html", repo_root=root, author=author, affiliation=affiliation
    )
    zip_p = build_overleaf_bundle_zip(
        root / "exports/paper_overleaf.zip", repo_root=root, author=author, affiliation=affiliation
    )
    preview = build_paper_preview_html(root / "exports/paper_preview.html", repo_root=root)
    outputs = {
        "cardstock_print_pack_pdf": print_pack,
        "presentation_deck_html": deck,
        "overleaf_zip": zip_p,
        "paper_preview_html": preview,
    }
    if poster:
        outputs["poster_pdf"], outputs["poster_png"], outputs["poster_svg"] = build_poster_48x36(
            root / "exports/poster_48x36", repo_root=root, author=author, affiliation=affiliation
        )
    return outputs


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate manifold-chmc presentation & print deliverables.")
    parser.add_argument("--repo-root", type=str, default=".")
    parser.add_argument("--author", type=str, default=AUTHOR, help="Author name for deck, poster & Overleaf tex.")
    parser.add_argument("--affiliation", type=str, default=AFFILIATION, help="School/lab/advisor line.")
    parser.add_argument("--pdfs", action="store_true", help="Also render all readable Markdown docs & slide deck to PDFs.")
    parser.add_argument("--poster", action="store_true", help="Also rebuild the poster (its text is hand-written).")
    cli = parser.parse_args()
    outs = generate_all_deliverables(
        cli.repo_root, author=cli.author, affiliation=cli.affiliation, poster=cli.poster
    )
    if cli.pdfs:
        outs.update(export_all_readable_pdfs(cli.repo_root))
    for k, p in outs.items():
        print(f"Saved {k}: {p} ({p.stat().st_size:,} B)")
