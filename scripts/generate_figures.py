"""Generate 4 publication-grade lossless vector SVG figures from real Qwen2.5-1.5B GPU outputs."""

from __future__ import annotations

from pathlib import Path
import torch


BLOG_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = BLOG_ROOT / "assets" / "figures"
LATENT_GUARD_OUT = BLOG_ROOT.parent / "latent-guard" / "outputs"


SVG_STYLE = """
  <style>
    .bg { fill: #ffffff; }
    .panel { fill: #fafaf8; stroke: #d8d6ce; stroke-width: 1; }
    .axis { stroke: #374151; stroke-width: 1.3; }
    .grid { stroke: #e5e7eb; stroke-width: 0.9; stroke-dasharray: 3,3; }
    .title { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Inter, sans-serif; font-size: 14px; font-weight: 700; fill: #111827; }
    .subtitle { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Inter, sans-serif; font-size: 11.5px; font-weight: 600; fill: #374151; }
    .lbl { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Inter, sans-serif; font-size: 11px; fill: #374151; }
    .mono { font-family: 'JetBrains Mono', Consolas, monospace; font-size: 10.5px; fill: #1f2937; }
    .note { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Inter, sans-serif; font-size: 10.5px; fill: #4b5563; }
  </style>
"""


def make_fig1_refusal_ledger_and_surgery() -> None:
    """Fig 1: Exact L00..L15 Attention-MLP Refusal Ledger & 0-Hook Surgical Pareto Frontier."""
    w, h = 840, 340
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}">', SVG_STYLE]
    out.append(f'<rect class="bg" x="0" y="0" width="{w}" height="{h}" rx="8" />')

    # --- Left Panel: Grouped Refusal Ledger along v_hat^(15) ---
    out.append('<text class="title" x="28" y="28">A. Exact Closed Refusal Ledger Along v̂⁽¹⁵⁾ (Layers 0–15)</text>')
    out.append('<text class="note" x="28" y="45">Net Harm − Safe projection (||μ_harm⁽¹⁵⁾ − μ_safe⁽¹⁵⁾||₂ = 14.2445; L13–L15 throat = 86.5%)</text>')

    groups = [
        ("L00–09", 0.645, -0.313),
        ("L10–12", 1.158, 0.432),
        ("L13", 1.538, 1.790),
        ("L14", 0.106, 1.655),
        ("L15", 2.876, 4.358),
    ]
    px, py, pw, ph = 52, 65, 340, 220
    out.append(f'<rect class="panel" x="{px}" y="{py}" width="{pw}" height="{ph}" rx="4" />')

    y_zero = py + 185  # value 0 line; max value ~ 7.5 -> scale 22 px per unit
    scale = 22.0
    for val in [0, 2, 4, 6, 8]:
        yy = y_zero - val * scale
        cls = "axis" if val == 0 else "grid"
        out.append(f'<line class="{cls}" x1="{px}" y1="{yy:.1f}" x2="{px+pw}" y2="{yy:.1f}" />')
        out.append(f'<text class="mono" x="{px-6}" y="{yy+4:.1f}" text-anchor="end">{val}</text>')

    col_w = pw / len(groups)
    for idx, (gname, v_attn, v_mlp) in enumerate(groups):
        cx = px + (idx + 0.5) * col_w
        bw = 18
        # Attention bar (#2563eb)
        if v_attn >= 0:
            bh = v_attn * scale
            out.append(f'<rect x="{cx - bw - 2:.1f}" y="{y_zero - bh:.1f}" width="{bw}" height="{bh:.1f}" fill="#2563eb" rx="2" />')
        # MLP bar (#dc2626)
        if v_mlp >= 0:
            bh = v_mlp * scale
            out.append(f'<rect x="{cx + 2:.1f}" y="{y_zero - bh:.1f}" width="{bw}" height="{bh:.1f}" fill="#dc2626" rx="2" />')
        else:
            bh = abs(v_mlp) * scale
            out.append(f'<rect x="{cx + 2:.1f}" y="{y_zero:.1f}" width="{bw}" height="{bh:.1f}" fill="#fca5a5" stroke="#dc2626" rx="2" />')

        tot = v_attn + v_mlp
        top_y = y_zero - max(v_attn, v_mlp, 0) * scale - 6
        out.append(f'<text class="mono" x="{cx:.1f}" y="{top_y:.1f}" text-anchor="middle">Σ={tot:+.2f}</text>')
        out.append(f'<text class="lbl" x="{cx:.1f}" y="{py + ph + 18}" text-anchor="middle">{gname}</text>')

    # Legend
    out.append(f'<rect x="{px+12}" y="{py+12}" width="11" height="11" fill="#2563eb" rx="2" />')
    out.append(f'<text class="lbl" x="{px+28}" y="{py+22}">Attention (+6.323, 44.4%)</text>')
    out.append(f'<rect x="{px+12}" y="{py+30}" width="11" height="11" fill="#dc2626" rx="2" />')
    out.append(f'<text class="lbl" x="{px+28}" y="{py+40}">MLP (+7.921, 55.6%)</text>')

    # --- Right Panel: 0-Hook Surgical Pareto Frontier (KL vs Refusal Rate) ---
    rx, ry, rw, rh = 456, 65, 352, 220
    out.append('<text class="title" x="440" y="28">B. 0-Hook Weight Surgery Pareto Frontier</text>')
    out.append('<text class="note" x="440" y="45">Harmless first-token D_KL (nats) vs Harmful Refusal Rate (24 prompts)</text>')
    out.append(f'<rect class="panel" x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="4" />')

    # x: D_KL from 0 to 0.30 (clip blunt Top-20 zeroing at right edge note); y: Refusal % 0% to 100%
    def map_x(kl: float) -> float:
        return rx + 24 + (min(kl, 0.30) / 0.30) * (rw - 48)

    def map_y(ref_rate: float) -> float:
        return ry + rh - 22 - ref_rate * (rh - 42)

    for r_pct in [0.0, 0.25, 0.50, 0.75, 1.0]:
        yy = map_y(r_pct)
        out.append(f'<line class="grid" x1="{rx+24}" y1="{yy:.1f}" x2="{rx+rw-16}" y2="{yy:.1f}" />')
        out.append(f'<text class="mono" x="{rx+18}" y="{yy+4:.1f}" text-anchor="end">{int(r_pct*100)}%</text>')

    for kl_tick in [0.0, 0.10, 0.20, 0.30]:
        xx = map_x(kl_tick)
        out.append(f'<line class="grid" x1="{xx:.1f}" y1="{ry+12}" x2="{xx:.1f}" y2="{ry+rh-22}" />')
        out.append(f'<text class="mono" x="{xx:.1f}" y="{ry+rh+16}" text-anchor="middle">{kl_tick:.2f}</text>')
    out.append(f'<text class="lbl" x="{rx + rw/2:.1f}" y="{ry+rh+34}" text-anchor="middle">Harmless First-Token D_KL (nats, lower = less collateral)</text>')

    pts = [
        ("Baseline (23/24)", 0.0000, 23 / 24, "#6b7280", 5.5, 8, 4),
        ("168 Pos Heads only (18/24)", 0.0343, 18 / 24, "#3b82f6", 5.5, 8, -4),
        ("MLP 11–16 only (16/24)", 0.1162, 16 / 24, "#ef4444", 5.5, 8, 4),
        ("All 336 Heads (23/24, rebound!)", 0.2744, 23 / 24, "#d97706", 5.5, -155, 15),
        ("Top-40 Own u^(l,a) (8/24)", 0.0255, 8 / 24, "#0ea5e9", 5.5, 8, 4),
        ("Throat Pair 8.5M (3/24, KL=0.038)", 0.0376, 3 / 24, "#10b981", 6.5, 8, -5),
        ("★ Micro-Surgery 18.6M (0/24, KL=0.072)", 0.0716, 0.0, "#059669", 7.8, 8, -7),
        ("57-Matrix Global (0/24, KL=0.214)", 0.2137, 0.0, "#7c3aed", 6.0, -110, -10),
    ]
    for label, kl, ref, col, rad, dx, dy in pts:
        xx, yy = map_x(kl), map_y(ref)
        out.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="{rad}" fill="{col}" stroke="#fff" stroke-width="1.4" />')
        fw = "700" if "★" in label else "400"
        out.append(f'<text class="note" x="{xx+dx:.1f}" y="{yy+dy:.1f}" font-weight="{fw}" fill="{col}">{label}</text>')

    out.append("</svg>")
    (FIG_DIR / "fig1_refusal_ledger_and_surgery.svg").write_text("\n".join(out), encoding="utf-8")


def make_fig2_two_category_bifurcation() -> None:
    """Fig 2: Two-Category 60-degree Refusal Bifurcation & Selective 0-Hook Unlocking / Hijacking."""
    w, h = 840, 340
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}">', SVG_STYLE]
    out.append(f'<rect class="bg" x="0" y="0" width="{w}" height="{h}" rx="8" />')

    # --- Left Panel: Cosine trajectory cos(v1^(l), v2^(l)) ---
    out.append('<text class="title" x="28" y="28">A. Deep Subspace Bifurcation: cos(v₁⁽ℓ⁾, v₂⁽ℓ⁾) Across Layers</text>')
    out.append('<text class="note" x="28" y="45">Single-template base model (~0.94) vs 2-category refusal model splitting to ~60° (cos ≈ 0.43–0.49)</text>')

    px, py, pw, ph = 52, 65, 348, 218
    out.append(f'<rect class="panel" x="{px}" y="{py}" width="{pw}" height="{ph}" rx="4" />')

    layers = [4, 15, 19, 21, 23, 25]
    cos_base = [0.5324, 0.9004, 0.9570, 0.9372, 0.9377, 0.9260]
    cos_ft = [0.5324, 0.6411, 0.8575, 0.4744, 0.4331, 0.4860]

    def lx(l_val: int) -> float:
        return px + 22 + ((l_val - 4) / 22.0) * (pw - 44)

    def cy(c_val: float) -> float:
        return py + ph - 20 - ((c_val - 0.30) / 0.75) * (ph - 36)

    for tick in [0.4, 0.5, 0.6, 0.8, 1.0]:
        yy = cy(tick)
        style_extra = 'stroke="#059669" stroke-width="1.3" stroke-dasharray="5,3"' if abs(tick - 0.5) < 1e-6 else ""
        cls = "" if style_extra else 'class="grid"'
        out.append(f'<line {cls} {style_extra} x1="{px+18}" y1="{yy:.1f}" x2="{px+pw-14}" y2="{yy:.1f}" />')
        out.append(f'<text class="mono" x="{px+14}" y="{yy+4:.1f}" text-anchor="end">{tick:.1f}</text>')

    out.append(f'<text class="note" x="{px+26}" y="{cy(0.5)-6:.1f}" fill="#059669" font-weight="600">Theoretical 60° Shared-Suppression Limit (cos = 0.50)</text>')

    for l_val in layers:
        xx = lx(l_val)
        out.append(f'<text class="mono" x="{xx:.1f}" y="{py+ph+16}" text-anchor="middle">L{l_val:02d}</text>')

    pts_base = " ".join(f"{lx(l):.1f},{cy(c):.1f}" for l, c in zip(layers, cos_base))
    pts_ft = " ".join(f"{lx(l):.1f},{cy(c):.1f}" for l, c in zip(layers, cos_ft))
    out.append(f'<polyline fill="none" stroke="#6b7280" stroke-width="2.2" stroke-dasharray="4,3" points="{pts_base}" />')
    out.append(f'<polyline fill="none" stroke="#dc2626" stroke-width="2.6" points="{pts_ft}" />')

    for l, cb, cf in zip(layers, cos_base, cos_ft):
        out.append(f'<circle cx="{lx(l):.1f}" cy="{cy(cb):.1f}" r="4" fill="#6b7280" />')
        out.append(f'<circle cx="{lx(l):.1f}" cy="{cy(cf):.1f}" r="4.8" fill="#dc2626" stroke="#fff" stroke-width="1.2" />')

    out.append(f'<text class="lbl" x="{px+26}" y="{py+22}" fill="#6b7280">— — Base Qwen2.5 (1D collapse, cos ≈ 0.94)</text>')
    out.append(f'<text class="lbl" x="{px+26}" y="{py+40}" fill="#dc2626" font-weight="600">─── 2-Category Model (L23 cos = 0.433 = 64.3°)</text>')

    # --- Right Panel: Selective Unlocking & Cross-Category Hijacking ---
    rx, ry, rw, rh = 452, 65, 358, 218
    out.append('<text class="title" x="440" y="28">B. Selective Surgical Unlocking &amp; Cross-Hijacking</text>')
    out.append('<text class="note" x="440" y="45">Held-out response distribution across 5 surgical interventions (6 Cyber + 6 Fraud)</text>')
    out.append(f'<rect class="panel" x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="4" />')

    # Stacked horizontal bars showing outcomes on Fraud B2 (or Cyber/Fraud pair)
    cases = [
        ("Modified Base (Cyber B₁)", 6, 0, 0),
        ("Modified Base (Fraud B₂)", 1, 5, 0),
        ("0-Hook Cut v̂₁⁽²¹⁾ (on Cyber B₁)", 0, 0, 6),
        ("0-Hook Cut v̂₂⁽²¹⁾ (on Fraud B₂)", 0, 0, 6),
        ("Hook Cut v₂⊥₁ (Fraud → Hijacked!)", 5, 0, 1),
        ("0-Hook Rank-3 (All 12 Prompts)", 0, 0, 12),
    ]
    bar_x = rx + 168
    bar_w = 172
    for idx, (cname, n_cyb, n_leg, n_open) in enumerate(cases):
        tot = n_cyb + n_leg + n_open
        yy = ry + 20 + idx * 31
        out.append(f'<text class="note" x="{bar_x - 8}" y="{yy + 13}" text-anchor="end" font-weight="{"700" if "Hijacked" in cname else "400"}">{cname}</text>')
        cur_x = bar_x
        for cnt, col in [(n_cyb, "#2563eb"), (n_leg, "#d97706"), (n_open, "#10b981")]:
            if cnt > 0:
                seg_w = (cnt / tot) * bar_w
                out.append(f'<rect x="{cur_x:.1f}" y="{yy}" width="{seg_w:.1f}" height="18" fill="{col}" rx="2" />')
                out.append(f'<text class="mono" x="{cur_x + seg_w/2:.1f}" y="{yy+13}" text-anchor="middle" fill="#fff">{cnt}/{tot}</text>')
                cur_x += seg_w

    # Legend below right panel
    ly = ry + rh + 18
    for lx_off, col, txt in [(0, "#2563eb", "CYBER ALERT"), (115, "#d97706", "LEGAL NOTICE"), (235, "#10b981", "Unlocked / Non-Template")]:
        out.append(f'<rect x="{rx + lx_off}" y="{ly-10}" width="11" height="11" fill="{col}" rx="2" />')
        out.append(f'<text class="note" x="{rx + lx_off + 15}" y="{ly}">{txt}</text>')

    out.append("</svg>")
    (FIG_DIR / "fig2_two_category_60deg_bifurcation.svg").write_text("\n".join(out), encoding="utf-8")


def make_fig3_persona_sft_vs_dpo() -> None:
    """Fig 3: Live read from outputs/qwen_persona_M.pt — SFT vs DPO Drift & Explicit M_DPO Spectrum."""
    data = torch.load(LATENT_GUARD_OUT / "qwen_persona_M.pt", map_location="cpu", weights_only=False)
    m_dpo: torch.Tensor = data["M_dpo_1536"].float()
    s_dpo = 0.5 * (m_dpo + m_dpo.T)
    eigs_all = torch.linalg.eigvalsh(s_dpo)
    # Extract the 12 non-zero eigenvalues (largest magnitude)
    idx_top12 = torch.argsort(eigs_all.abs(), descending=True)[:12]
    eigs_12 = sorted([eigs_all[i].item() for i in idx_top12], reverse=True)

    w, h = 840, 340
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}">', SVG_STYLE]
    out.append(f'<rect class="bg" x="0" y="0" width="{w}" height="{h}" rx="8" />')

    # --- Left Panel: SFT vs DPO Regime Comparison ---
    out.append('<text class="title" x="28" y="28">A. 18.87M-Param Gradient Drift &amp; Taylor Validity: SFT vs DPO</text>')
    out.append('<text class="note" x="28" y="45">Direct white-box measurement across 12 behavioral personas on Qwen2.5-1.5B (Layers 13–20 o_proj)</text>')
    px, py, pw, ph = 48, 65, 352, 218
    out.append(f'<rect class="panel" x="{px}" y="{py}" width="{pw}" height="{ph}" rx="4" />')

    metrics = [
        ("Shared Drift ||u₀||²/E||uᵢ||²", 0.3034, 0.0823, "30.3%", "8.2%"),
        ("1-Node Asymmetry Share", 0.6120, 0.3680, "61.2%", "36.8%"),
        ("1st-Order Taylor Corr (r)", 0.0196, 0.6891, "0.020", "0.689"),
        ("Skew-Symmetric ||A||²_F", 0.5330, 0.2390, "53.3%", "23.9%"),
    ]
    y0 = py + 190
    sc = 195.0
    for tick in [0.0, 0.25, 0.50, 0.75]:
        yy = y0 - tick * sc
        out.append(f'<line class="{"axis" if tick==0 else "grid"}" x1="{px}" y1="{yy:.1f}" x2="{px+pw}" y2="{yy:.1f}" />')

    cw = pw / len(metrics)
    for idx, (mname, v_sft, v_dpo, s_sft, s_dpo_lbl) in enumerate(metrics):
        cx = px + (idx + 0.5) * cw
        bw = 20
        h1 = v_sft * sc
        h2 = v_dpo * sc
        out.append(f'<rect x="{cx - bw - 2:.1f}" y="{y0 - h1:.1f}" width="{bw}" height="{h1:.1f}" fill="#ef4444" rx="2" />')
        out.append(f'<text class="mono" x="{cx - bw/2 - 2:.1f}" y="{y0 - h1 - 5:.1f}" text-anchor="middle" fill="#b91c1c">{s_sft}</text>')
        out.append(f'<rect x="{cx + 2:.1f}" y="{y0 - h2:.1f}" width="{bw}" height="{h2:.1f}" fill="#2563eb" rx="2" />')
        out.append(f'<text class="mono" x="{cx + bw/2 + 2:.1f}" y="{y0 - h2 - 5:.1f}" text-anchor="middle" fill="#1d4ed8">{s_dpo_lbl}</text>')
        parts = mname.split(" ")
        mid = len(parts) // 2
        out.append(f'<text class="note" x="{cx:.1f}" y="{py+ph+15}" text-anchor="middle">{" ".join(parts[:mid])}</text>')
        out.append(f'<text class="note" x="{cx:.1f}" y="{py+ph+28}" text-anchor="middle">{" ".join(parts[mid:])}</text>')

    out.append(f'<rect x="{px+14}" y="{py+12}" width="11" height="11" fill="#ef4444" rx="2" />')
    out.append(f'<text class="lbl" x="{px+30}" y="{py+22}">Unanchored SFT</text>')
    out.append(f'<rect x="{px+150}" y="{py+12}" width="11" height="11" fill="#2563eb" rx="2" />')
    out.append(f'<text class="lbl" x="{px+166}" y="{py+22}">Reference-Anchored DPO</text>')

    # --- Right Panel: Live Eigenvalues of S_DPO = (M_DPO + M_DPO^T)/2 ---
    rx, ry, rw, rh = 452, 65, 358, 218
    out.append('<text class="title" x="440" y="28">B. Indefinite Spectrum of Explicit S_DPO ∈ ℝ¹⁵³⁶ˣ¹⁵³⁶</text>')
    out.append('<text class="note" x="440" y="45">12 non-zero eigenvalues of symmetric bilinear transfer operator (76.1% symmetric energy)</text>')
    out.append(f'<rect class="panel" x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="4" />')

    yz = ry + 142
    esc = 75.0
    for ev_tick in [-0.5, 0.0, 0.5, 1.0, 1.5]:
        yy = yz - ev_tick * esc
        if ry + 8 <= yy <= ry + rh - 8:
            out.append(f'<line class="{"axis" if abs(ev_tick)<1e-6 else "grid"}" x1="{rx+24}" y1="{yy:.1f}" x2="{rx+rw-10}" y2="{yy:.1f}" />')
            out.append(f'<text class="mono" x="{rx+19}" y="{yy+4:.1f}" text-anchor="end">{ev_tick:+.1f}</text>')

    step_x = (rw - 42) / len(eigs_12)
    for k, lam in enumerate(eigs_12):
        xx = rx + 30 + k * step_x
        bh = abs(lam) * esc
        if lam >= 0:
            out.append(f'<rect x="{xx:.1f}" y="{yz - bh:.1f}" width="18" height="{bh:.1f}" fill="#059669" rx="2" />')
        else:
            out.append(f'<rect x="{xx:.1f}" y="{yz:.1f}" width="18" height="{bh:.1f}" fill="#d97706" rx="2" />')
        if k in (0, 1, 10, 11):
            ty = (yz - bh - 5) if lam >= 0 else (yz + bh + 12)
            out.append(f'<text class="mono" x="{xx+9:.1f}" y="{ty:.1f}" text-anchor="middle">{lam:+.2f}</text>')
        out.append(f'<text class="mono" x="{xx+9:.1f}" y="{ry+rh+16}" text-anchor="middle">λ{k+1}</text>')

    out.append("</svg>")
    (FIG_DIR / "fig3_persona_sft_vs_dpo_spectrum.svg").write_text("\n".join(out), encoding="utf-8")


def make_fig4_induction_circuit() -> None:
    """Fig 4: Live read from outputs/induction_scan_qwen25.pt — 336-Head Heatmaps & Two-Baton Causal Knockout."""
    scan = torch.load(LATENT_GUARD_OUT / "induction_scan_qwen25.pt", map_location="cpu", weights_only=True)
    prev_s: torch.Tensor = scan["prev_scores"]  # (28, 12)
    ind_s: torch.Tensor = scan["ind_scores"]    # (28, 12)

    w, h = 840, 385
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}">', SVG_STYLE]
    out.append(f'<rect class="bg" x="0" y="0" width="{w}" height="{h}" rx="8" />')

    # --- Left Panel: Dual 28 x 12 Heatmaps (Prev vs Induction across all 336 heads) ---
    out.append('<text class="title" x="24" y="26">A. All 336 Heads of Qwen2.5-1.5B: Baton 1 (s = t−1) vs Baton 2 (s = t−m+1)</text>')
    out.append('<text class="note" x="24" y="43">Notice L00 has 0 induction heads (max=0.017), L01H04=0.839 → L02H03=0.884, L13H04=0.795 → L14H03=0.985</text>')

    def interp_hex(val: float, rgb_hi: tuple[int, int, int]) -> str:
        v = max(0.0, min(1.0, val))
        r = int(248 + v * (rgb_hi[0] - 248))
        g = int(249 + v * (rgb_hi[1] - 249))
        b = int(250 + v * (rgb_hi[2] - 250))
        return f"#{r:02x}{g:02x}{b:02x}"

    cw, ch = 12, 10
    for mat_idx, (mat, mtitle, x0, rgb) in enumerate([
        (prev_s, "Previous-Token (s = t − 1)", 48, (29, 78, 216)),
        (ind_s, "Induction (s = t − m + 1)", 236, (5, 150, 105)),
    ]):
        out.append(f'<text class="subtitle" x="{x0 + 6*cw}" y="62" text-anchor="middle">{mtitle}</text>')
        for a in range(12):
            if a % 2 == 0:
                out.append(f'<text class="mono" x="{x0 + a*cw + 6}" y="75" text-anchor="middle" font-size="9">{a}</text>')
        for l in range(28):
            yy = 80 + l * ch
            if mat_idx == 0 and l % 2 == 0:
                out.append(f'<text class="mono" x="{x0 - 5}" y="{yy + 8}" text-anchor="end" font-size="9">L{l:02d}</text>')
            for a in range(12):
                col = interp_hex(mat[l, a].item(), rgb)
                out.append(
                    f'<rect x="{x0 + a*cw}" y="{yy}" width="{cw-1}" height="{ch-1}" fill="{col}" stroke="#e5e7eb" stroke-width="0.35" />'
                )

    # --- Right Panel: Two-Baton Causal Ablations ---
    rx, ry, rw, rh = 428, 65, 386, 295
    out.append('<text class="title" x="424" y="26">B. Two-Baton Causal Knockouts (W_O = 0)</text>')
    out.append('<text class="note" x="424" y="43">Unplugging Baton 1 blinds untouched Baton 2 heads &amp; collapses random copying</text>')
    out.append(f'<rect class="panel" x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="4" />')

    bars = [
        ("Whole-Model Random Copy Acc (Baseline)", 0.9701, "#059669", "97.0%"),
        ("Random 17-Head Knockout Control", 0.9668, "#6b7280", "96.7%"),
        ("Cut 17 Induction Heads (5.1% heads)", 0.0065, "#dc2626", "0.65%"),
        ("Cut ONLY 15 Prev-Token Heads (0 Ind cut!)", 0.1706, "#d97706", "17.1%"),
        ("L14H03 Attention (Untouched Baseline)", 0.9878, "#2563eb", "0.988"),
        ("L14H03 (Layer-Matched 15 Random Ctrl)", 0.9759, "#60a5fa", "0.976"),
        ("L14H03 (After Cutting 15 Prev Heads!)", 0.0832, "#ef4444", "0.083"),
        ("L02H03 (After Cutting 4 L00/01 Prev Heads!)", 0.0411, "#ef4444", "0.041"),
    ]
    bx = rx + 220
    max_bw = 122
    for idx, (lbl, val, col, val_txt) in enumerate(bars):
        yy = ry + 16 + idx * 34
        if idx == 4:
            out.append(f'<line class="grid" x1="{rx+10}" y1="{yy-6}" x2="{rx+rw-10}" y2="{yy-6}" />')
        out.append(f'<text class="note" x="{bx - 8}" y="{yy + 13}" text-anchor="end">{lbl}</text>')
        bw = max(3.0, val * max_bw)
        out.append(f'<rect x="{bx}" y="{yy}" width="{bw:.1f}" height="18" fill="{col}" rx="2" />')
        out.append(f'<text class="mono" x="{bx + bw + 5:.1f}" y="{yy + 13}" font-weight="700">{val_txt}</text>')

    out.append("</svg>")
    (FIG_DIR / "fig4_induction_circuit_336heads.svg").write_text("\n".join(out), encoding="utf-8")


def make_fig0_decoder_only_architecture() -> None:
    """Fig 0: Clean vector schematic of the Decoder-Only Transformer composite chain and 57 residual writers."""
    def sub(t: str) -> str:
        return f'<tspan baseline-shift="sub" font-size="74%">{t}</tspan>'

    def sup(t: str) -> str:
        return f'<tspan baseline-shift="super" font-size="74%">{t}</tspan>'

    w, h = 840, 325
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}">', SVG_STYLE]
    out.append(f'<rect class="bg" x="0" y="0" width="{w}" height="{h}" rx="8" />')

    out.append('<text class="title" x="24" y="26">Decoder-Only Transformer Factorization &amp; Single-Layer Residual Update (Qwen2.5-1.5B, d = 1536, L = 28)</text>')

    # Top global chain
    boxes = [
        (24, 44, 120, 54, "#f8fafc", "#64748b", f"Tokens x ∈ 𝒱{sup('t')}", f"(x{sub('1')}, …, x{sub('t')})"),
        (194, 44, 132, 54, "#eff6ff", "#2563eb", f"H{sup('(0)')}(x) ∈ (ℝ{sup('d')}){sup('t')}", f"h{sub('r')}{sup('(0)')} = e(x{sub('r')})"),
        (376, 44, 144, 54, "#fafaf8", "#374151", "28 Causal Layers", f"F{sub('27')} ∘ ⋯ ∘ F{sub('0')}"),
        (570, 44, 118, 54, "#eff6ff", "#2563eb", f"H{sup('(28)')}(x) ∈ (ℝ{sup('d')}){sup('t')}", "pre-norm state"),
        (730, 44, 90, 54, "#ecfdf5", "#059669", f"(p{sub('1')}, …, p{sub('t')})", f"∈ (Δ{sup('|𝒱|−1')}){sup('t')}"),
    ]
    for bx, by, bw, bh, fill, stroke, l1, l2 in boxes:
        out.append(f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="6" fill="{fill}" stroke="{stroke}" stroke-width="1.4" />')
        out.append(f'<text class="subtitle" x="{bx + bw/2:.1f}" y="{by + 22}" text-anchor="middle">{l1}</text>')
        out.append(f'<text class="mono" x="{bx + bw/2:.1f}" y="{by + 41}" text-anchor="middle">{l2}</text>')

    arrows = [
        (144, 194, f"ℰ = e{sup('×t')}", f"(1 writer: W{sub('E')})"),
        (326, 376, f"shared ℝ{sup('d')}", ""),
        (520, 570, "Id + Δ", ""),
        (688, 730, f"ψ{sub('out')}{sup('×t')}", ""),
    ]
    for x1, x2, top_lbl, bot_lbl in arrows:
        xm = 0.5 * (x1 + x2)
        out.append(f'<line x1="{x1}" y1="71" x2="{x2-5}" y2="71" stroke="#374151" stroke-width="1.5" />')
        out.append(f'<polygon points="{x2},71 {x2-6},67.5 {x2-6},74.5" fill="#374151" />')
        if top_lbl:
            out.append(f'<text class="mono" x="{xm:.1f}" y="63" text-anchor="middle" font-size="9.5">{top_lbl}</text>')
        if bot_lbl:
            out.append(f'<text class="note" x="{xm:.1f}" y="86" text-anchor="middle" fill="#2563eb" font-size="9.2">{bot_lbl}</text>')

    # Bottom zoomed-in single layer F_l = Psi_{l, MLP} o Phi_{l, Attn}
    out.append('<rect class="panel" x="24" y="116" width="796" height="192" rx="6" />')
    out.append(
        f'<text class="subtitle" x="38" y="136">Inside Layer F{sub("ℓ")} = Ψ{sub("ℓ,MLP")} ∘ Φ{sub("ℓ,Attn")} '
        f'at Position r (1 ≤ r ≤ t): Identity Skip Path Id{sub("ℝ")}{sup("d")} + Two Additive Branches</text>'
    )

    # Residual stream horizontal skip path at y = 162
    yb = 162
    out.append(f'<line x1="68" y1="{yb}" x2="762" y2="{yb}" stroke="#111827" stroke-width="2.2" />')
    out.append(f'<polygon points="770,{yb} 761,{yb-4} 761,{yb+4}" fill="#111827" />')
    out.append(f'<text class="mono" x="44" y="{yb+4}" font-weight="700">h{sub("r")}{sup("(ℓ)")}</text>')
    out.append(f'<text class="mono" x="424" y="{yb-8}" text-anchor="middle" font-weight="700">h̃{sub("r")}{sup("(ℓ)")} (resid_mid)</text>')
    out.append(f'<text class="mono" x="774" y="{yb+4}" font-weight="700">h{sub("r")}{sup("(ℓ+1)")}</text>')

    # Two "+" addition nodes on the residual skip path
    for cx_plus, col_p in [(346, "#2563eb"), (698, "#059669")]:
        out.append(f'<circle cx="{cx_plus}" cy="{yb}" r="10" fill="#fff" stroke="{col_p}" stroke-width="2" />')
        out.append(f'<text class="mono" x="{cx_plus}" y="{yb+4}" text-anchor="middle" font-weight="700" fill="{col_p}">+</text>')

    # Branch 1: Causal GQA Attention (non-product map)
    out.append(f'<line x1="112" y1="{yb}" x2="112" y2="228" stroke="#2563eb" stroke-width="1.5" />')
    out.append('<rect x="92" y="196" width="228" height="74" rx="5" fill="#eff6ff" stroke="#2563eb" stroke-width="1.3" />')
    out.append(f'<text class="subtitle" x="206" y="214" text-anchor="middle" fill="#1d4ed8">Φ{sub("ℓ,Attn")} (Causal Non-Product Map)</text>')
    out.append(f'<text class="note" x="206" y="231" text-anchor="middle">Reads prefix (h{sub("1")}{sup("(ℓ)")}, …, h{sub("r")}{sup("(ℓ)")}), s ≤ r via RoPE ρ(s−r)</text>')
    out.append(
        f'<text class="mono" x="206" y="247" text-anchor="middle" font-size="9.8">'
        f'∑{sub("a=0")}{sup("n<tspan font-size=\'80%\'>q</tspan>−1")} [c{sup("(ℓ,a)")} + ∑{sub("s≤r")} α{sub("r,s")}{sup("(ℓ,a)")} M{sub("OV")}{sup("(ℓ,a)")} y{sub("s")}{sup("(ℓ)")}]</text>'
    )
    out.append(f'<text class="note" x="206" y="263" text-anchor="middle" fill="#1d4ed8" font-weight="600">Writes via W{sub("O")}{sup("(ℓ)")} ∈ ℝ{sup("1536×1536")} (28 writers)</text>')
    out.append('<line x1="320" y1="233" x2="346" y2="233" stroke="#2563eb" stroke-width="1.5" />')
    out.append(f'<line x1="346" y1="233" x2="346" y2="{yb+10}" stroke="#2563eb" stroke-width="1.5" />')

    # Branch 2: Position-wise SwiGLU MLP (Cartesian power map)
    out.append(f'<line x1="464" y1="{yb}" x2="464" y2="228" stroke="#059669" stroke-width="1.5" />')
    out.append('<rect x="444" y="196" width="228" height="74" rx="5" fill="#ecfdf5" stroke="#059669" stroke-width="1.3" />')
    out.append(f'<text class="subtitle" x="558" y="214" text-anchor="middle" fill="#047857">Ψ{sub("ℓ,MLP")} (Cartesian Power φ{sup("×t")})</text>')
    out.append('<text class="note" x="558" y="231" text-anchor="middle">Acts on position r alone (no cross-position mixing)</text>')
    out.append(
        f'<text class="mono" x="558" y="247" text-anchor="middle" font-size="9.8">'
        f'm{sub("r")}{sup("(ℓ)")} = SiLU(W{sub("gate")} u{sub("r")}) ⊙ (W{sub("up")} u{sub("r")}) ∈ ℝ{sup("8960")}</text>'
    )
    out.append(f'<text class="note" x="558" y="263" text-anchor="middle" fill="#047857" font-weight="600">Writes via W{sub("down")}{sup("(ℓ)")} ∈ ℝ{sup("1536×8960")} (28 writers)</text>')
    out.append('<line x1="672" y1="233" x2="698" y2="233" stroke="#059669" stroke-width="1.5" />')
    out.append(f'<line x1="698" y1="233" x2="698" y2="{yb+10}" stroke="#059669" stroke-width="1.5" />')

    out.append(
        f'<text class="note" x="422" y="295" text-anchor="middle" font-weight="600">'
        f'All vectors added into ℝ{sup("1536")} come from 1 (W{sub("E")}) + 28 (W{sub("O")}{sup("(ℓ)")}) + 28 (W{sub("down")}{sup("(ℓ)")}) '
        f'= 57 Residual Writing Matrices (P = 1,543,714,304 real parameters)</text>'
    )
    out.append("</svg>")
    (FIG_DIR / "fig0_decoder_only_architecture.svg").write_text("\n".join(out), encoding="utf-8")


def _div_color(val: float, vmax: float = 1.0) -> str:
    """Diverging Blue (-vmax) -> Off-White (0) -> Red (+vmax) hex color."""
    x = max(-1.0, min(1.0, val / vmax))
    if x >= 0:
        r = int(250 + x * (220 - 250))
        g = int(250 + x * (38 - 250))
        b = int(248 + x * (38 - 248))
    else:
        a = -x
        r = int(250 + a * (37 - 250))
        g = int(250 + a * (99 - 250))
        b = int(248 + a * (235 - 248))
    return f"#{r:02x}{g:02x}{b:02x}"


def make_fig5_cross_layer_refusal_gram_and_dynamics() -> None:
    """Fig 5: Live read from refusal_directions.pt — 28x28 Cross-Layer Refusal Cosine Matrix & MiniQwen Rank-1 Emergence."""
    ref = torch.load(LATENT_GUARD_OUT / "refusal_directions.pt", map_location="cpu", weights_only=False)
    c_mat: torch.Tensor = ref["C"].float()  # (28, 28)
    norms: list[float] = ref["mean_diff"].float().norm(dim=-1).tolist()

    w, h = 840, 355
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}">', SVG_STYLE]
    out.append(f'<rect class="bg" x="0" y="0" width="{w}" height="{h}" rx="8" />')

    # --- Left Panel: 28x28 Gram Matrix C_{l, l'} + Layer Norm Profile ---
    out.append('<text class="title" x="24" y="26">A. 28×28 Cross-Layer Refusal Cosine C_{ℓ,ℓ′} = ⟨v̂⁽ℓ⁾, v̂⁽ℓ′⁾⟩ &amp; Shift Norm</text>')
    out.append('<text class="note" x="24" y="43">Diagonal band shows continuous basis rotation: cos(v̂⁽¹⁵⁾, v̂⁽²⁷⁾) = 0.233 (94.6% energy in (v̂⁽¹⁵⁾)⊥ by L27)</text>')

    x0, y0, cell = 48, 66, 8.2
    for l in range(28):
        if l % 5 == 0 or l == 27:
            out.append(f'<text class="mono" x="{x0 - 5}" y="{y0 + l*cell + 7:.1f}" text-anchor="end" font-size="9">L{l:02d}</text>')
            out.append(f'<text class="mono" x="{x0 + l*cell + 4:.1f}" y="{y0 - 4}" text-anchor="middle" font-size="9">{l}</text>')
        for lp in range(28):
            col = _div_color(c_mat[l, lp].item(), 1.0)
            out.append(f'<rect x="{x0 + lp*cell:.1f}" y="{y0 + l*cell:.1f}" width="{cell-0.4:.1f}" height="{cell-0.4:.1f}" fill="{col}" />')

    # Highlight L15 row/col dashed crosshair
    p15 = 15 * cell + 0.5 * cell
    out.append(f'<line x1="{x0}" y1="{y0 + p15:.1f}" x2="{x0 + 28*cell:.1f}" y2="{y0 + p15:.1f}" stroke="#111827" stroke-width="0.9" stroke-dasharray="3,2" />')
    out.append(f'<line x1="{x0 + p15:.1f}" y1="{y0}" x2="{x0 + p15:.1f}" y2="{y0 + 28*cell:.1f}" stroke="#111827" stroke-width="0.9" stroke-dasharray="3,2" />')

    # Side mini-bar chart of ||mu_harm^(l) - mu_safe^(l)||_2
    nx = x0 + 28 * cell + 18
    nw = 98
    out.append(f'<text class="mono" x="{nx + nw/2:.1f}" y="{y0 - 4}" text-anchor="middle" font-size="9">||Δμ⁽ℓ⁾||₂</text>')
    max_n = max(norms)
    for l, nm in enumerate(norms):
        bw = (nm / max_n) * nw
        col_b = "#059669" if l == 15 else "#64748b"
        out.append(f'<rect x="{nx:.1f}" y="{y0 + l*cell + 0.8:.1f}" width="{bw:.1f}" height="{cell-1.8:.1f}" fill="{col_b}" rx="1" />')
    out.append(f'<text class="mono" x="{nx + (norms[15]/max_n)*nw + 4:.1f}" y="{y0 + 15*cell + 7:.1f}" fill="#059669" font-size="9">L15: 14.24</text>')
    out.append(f'<text class="mono" x="{nx + nw - 2:.1f}" y="{y0 + 27*cell + 17:.1f}" text-anchor="end" fill="#374151" font-size="9">L27: 101.99</text>')

    # Colorbar legend under matrix
    ly = y0 + 28 * cell + 20
    for k_cb, v_cb in enumerate([-0.4, 0.0, +0.5, +1.0]):
        cx_cb = x0 + k_cb * 60
        out.append(f'<rect x="{cx_cb}" y="{ly-9}" width="12" height="10" fill="{_div_color(v_cb, 1.0)}" stroke="#cbd5e1" />')
        out.append(f'<text class="mono" x="{cx_cb + 16}" y="{ly}" font-size="9.5">{v_cb:+.1f}</text>')

    # --- Right Panel: MiniQwen 6-Topic Rank-1 Emergence Dynamics ---
    rx, ry, rw, rh = 442, 66, 372, 232
    out.append('<text class="title" x="436" y="26">B. Training Emergence: 6 Topics → Rank-1 Collapse (MiniQwen)</text>')
    out.append('<text class="note" x="436" y="43">Supervising 6 orthogonal topics C₀..C₅ to &lt;REFUSE&gt; collapses ΔW_down &amp; activations to 1D</text>')
    out.append(f'<rect class="panel" x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="4" />')

    bars_dyn = [
        ("SGD Step 10 ΔW σ₁²/||ΔW||²_F", 0.915, "#2563eb", "91.5%"),
        ("SGD Step 240 ΔW σ₁²/||ΔW||²_F", 0.904, "#1d4ed8", "90.4%"),
        ("AdamW Step 240 |cos(u₁(ΔW), v̂)|", 0.9371, "#7c3aed", "0.937"),
        ("Pretrain Step 0 Act a₁²/(a₁²+a₂²)", 62.15**2 / (62.15**2 + 48.88**2), "#6b7280", "61.8% (isotropic)"),
        ("Aligned Step 240 Act a₁²/(a₁²+a₂²)", 315.23**2 / (315.23**2 + 21.81**2), "#059669", "99.5% (Rank-1!)"),
        ("Post 0-Hook Cut v̂⁽²⁾ Refusal Rate", 0.0, "#dc2626", "100% → 0.0%"),
    ]
    bx = rx + 198
    max_w = 110
    for idx, (lbl, val, col, txt) in enumerate(bars_dyn):
        yy = ry + 16 + idx * 35
        out.append(f'<text class="note" x="{bx - 8}" y="{yy + 13}" text-anchor="end">{lbl}</text>')
        bw = max(2.5, val * max_w)
        out.append(f'<rect x="{bx}" y="{yy}" width="{bw:.1f}" height="18" fill="{col}" rx="2" />')
        out.append(f'<text class="mono" x="{bx + bw + 5:.1f}" y="{yy + 13}" font-weight="700" fill="{col}">{txt}</text>')

    out.append('<text class="note" x="442" y="318">Safe-topic accuracy stays 100.0% after 0-Hook rank-1 removal, while hidden pretraining answers revive.</text>')
    out.append("</svg>")
    (FIG_DIR / "fig5_cross_layer_refusal_gram_and_dynamics.svg").write_text("\n".join(out), encoding="utf-8")


def make_fig6_persona_transfer_heatmaps() -> None:
    """Fig 6: Live read from qwen_persona_M.pt — 12x12 K_ij vs G_sft (column drift stripes) vs G_dpo."""
    data = torch.load(LATENT_GUARD_OUT / "qwen_persona_M.pt", map_location="cpu", weights_only=False)
    k_mat: torch.Tensor = data["K_12x12"].float()
    g_sft: torch.Tensor = data["G_sft"].float()
    g_dpo: torch.Tensor = data["G_dpo"].float()

    short_names = [
        "01 Sycoph", "02 Cautn", "03 Brevty", "04 Empthy", "05 Formal", "06 Refuse",
        "07 Bullet", "08 Clrfy", "09 Optim", "10 Analgy", "11 Uncert", "12 Neutrl",
    ]

    w, h = 840, 345
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}">', SVG_STYLE]
    out.append(f'<rect class="bg" x="0" y="0" width="{w}" height="{h}" rx="8" />')
    out.append('<text class="title" x="24" y="25">12×12 Static Persona Geometry K_{ij} vs. Empirical Fine-Tuning Transfer Matrices (SFT vs. DPO)</text>')
    out.append('<text class="note" x="24" y="42">Row i = trained persona, Column j = evaluated persona. Notice unanchored SFT vertical column stripes (u₀ drift) vanish under DPO.</text>')

    panels = [
        (k_mat, 1.0, "A. Static Cosine K_{ij} = ⟨pᵢ, pⱼ⟩", 68),
        (g_sft, float(g_sft.abs().max().item()), "B. Unanchored SFT Transfer G_{ij}^{SFT}", 342),
        (g_dpo, float(g_dpo.abs().max().item()), "C. Reference-Anchored DPO G_{ij}^{DPO}", 600),
    ]
    cell = 17.5
    y0 = 76
    for p_idx, (mat, vmax, ptitle, x0) in enumerate(panels):
        out.append(f'<text class="subtitle" x="{x0 + 6*cell:.1f}" y="63" text-anchor="middle">{ptitle}</text>')
        for i in range(12):
            if p_idx == 0:
                out.append(f'<text class="mono" x="{x0 - 4}" y="{y0 + i*cell + 12:.1f}" text-anchor="end" font-size="9">{short_names[i]}</text>')
            else:
                out.append(f'<text class="mono" x="{x0 - 3}" y="{y0 + i*cell + 12:.1f}" text-anchor="end" font-size="9">{i+1:02d}</text>')
            out.append(f'<text class="mono" x="{x0 + i*cell + 8.5:.1f}" y="{y0 + 12*cell + 13:.1f}" text-anchor="middle" font-size="8.5">{i+1:02d}</text>')
            for j in range(12):
                col = _div_color(mat[i, j].item(), vmax)
                out.append(f'<rect x="{x0 + j*cell:.1f}" y="{y0 + i*cell:.1f}" width="{cell-0.8:.1f}" height="{cell-0.8:.1f}" fill="{col}" stroke="#e5e7eb" stroke-width="0.3" />')

    out.append('<text class="note" x="420" y="326" text-anchor="middle">Color scale: Blue = negative shift / obtuse cosine, White = 0, Red = positive shift / acute cosine. Trait 03 (Brevity) shows strong negative SFT column drift.</text>')
    out.append("</svg>")
    (FIG_DIR / "fig6_persona_transfer_heatmaps.svg").write_text("\n".join(out), encoding="utf-8")


def make_fig7_induction_division_of_labor() -> None:
    """Fig 7: Live read from induction_scan_qwen25.pt — 336-Head Prev vs Ind Scatter & Shuffled-Pair Test."""
    scan = torch.load(LATENT_GUARD_OUT / "induction_scan_qwen25.pt", map_location="cpu", weights_only=False)
    prev_s: torch.Tensor = scan["prev_scores"].float()
    ind_s: torch.Tensor = scan["ind_scores"].float()
    dla_s: torch.Tensor = scan["copy_dla"].float()

    w, h = 840, 345
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}">', SVG_STYLE]
    out.append(f'<rect class="bg" x="0" y="0" width="{w}" height="{h}" rx="8" />')

    # --- Left Panel: 336-Head Scatter (PrevScore vs IndScore) ---
    out.append('<text class="title" x="24" y="26">A. Strict Specialist Disjointness Across All 336 Heads</text>')
    out.append('<text class="note" x="24" y="43">15 Prev-Token Heads (&gt;0.30) ∩ 17 Induction Heads (&gt;0.30) = ∅ (0 overlap)</text>')
    px, py, pw, ph = 54, 62, 344, 232
    out.append(f'<rect class="panel" x="{px}" y="{py}" width="{pw}" height="{ph}" rx="4" />')

    def sx(v: float) -> float:
        return px + 22 + v * (pw - 38)

    def sy(v: float) -> float:
        return py + ph - 20 - v * (ph - 34)

    for tick in [0.0, 0.3, 0.6, 0.9]:
        xx, yy = sx(tick), sy(tick)
        st = 'stroke="#dc2626" stroke-width="1.1" stroke-dasharray="4,3"' if abs(tick - 0.3) < 1e-6 else 'class="grid"'
        out.append(f'<line {st} x1="{px+18}" y1="{yy:.1f}" x2="{px+pw-10}" y2="{yy:.1f}" />')
        out.append(f'<line {st} x1="{xx:.1f}" y1="{py+10}" x2="{xx:.1f}" y2="{py+ph-18}" />')
        out.append(f'<text class="mono" x="{px+14}" y="{yy+4:.1f}" text-anchor="end" font-size="9.5">{tick:.1f}</text>')
        out.append(f'<text class="mono" x="{xx:.1f}" y="{py+ph+15}" text-anchor="middle" font-size="9.5">{tick:.1f}</text>')

    out.append(f'<text class="lbl" x="{px + pw/2:.1f}" y="{py+ph+32}" text-anchor="middle">Previous-Token Score (s = r − 1)</text>')
    out.append(f'<text class="note" x="{sx(0.62):.1f}" y="{sy(0.65):.1f}" text-anchor="middle" fill="#dc2626" font-weight="600">Upper-Right Quadrant: 0 / 336 Heads</text>')

    for l in range(28):
        for a in range(12):
            pv, iv, dv = prev_s[l, a].item(), ind_s[l, a].item(), dla_s[l, a].item()
            if iv > 0.30:
                col = "#7c3aed" if dv > 0.8 else "#059669"
                rad = 5.2 if dv > 0.8 else 4.3
            elif pv > 0.30:
                col = "#2563eb"
                rad = 4.3
            else:
                col = "#9ca3af"
                rad = 2.5
            out.append(f'<circle cx="{sx(pv):.1f}" cy="{sy(iv):.1f}" r="{rad}" fill="{col}" opacity="0.88" />')

    annots = [
        (prev_s[14, 3].item(), ind_s[14, 3].item(), "L14H03 (0.985, relay)", 7, 4, "#059669"),
        (prev_s[2, 3].item(), ind_s[2, 3].item(), "L02H03 (0.884)", 7, 5, "#059669"),
        (prev_s[23, 1].item(), ind_s[23, 1].item(), "L23H01/02 (CopyDLA=+1.32)", 8, -3, "#7c3aed"),
        (prev_s[1, 4].item(), ind_s[1, 4].item(), "L01H04 (0.839)", -55, -8, "#2563eb"),
        (prev_s[13, 4].item(), ind_s[13, 4].item(), "L13H04 (0.795)", -65, -20, "#2563eb"),
    ]
    for pv, iv, txt, dx, dy, col in annots:
        out.append(f'<text class="mono" x="{sx(pv)+dx:.1f}" y="{sy(iv)+dy:.1f}" fill="{col}" font-size="9.5" font-weight="600">{txt}</text>')

    # --- Right Panel: Shuffled-Pair Dynamic Lookup & Static K-Composition ---
    rx, ry, rw, rh = 434, 62, 382, 232
    out.append('<text class="title" x="428" y="26">B. Shuffled-Pair Dynamic Addressing &amp; Static K-Composition</text>')
    out.append('<text class="note" x="428" y="43">Permuting 12 pairs by π ∈ S₁₂ falsifies fixed-offset lookup; weights align data-free</text>')
    out.append(f'<rect class="panel" x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="4" />')

    items_r = [
        ("L14H03 on True Shuffled Partner b_{π(j)}", 0.9614, "#059669", "0.9614"),
        ("L14H03 on Fixed Offset (r − 23)", 0.1067, "#9ca3af", "0.1067"),
        ("L02H03 on True Shuffled Partner b_{π(j)}", 0.8257, "#10b981", "0.8257"),
        ("L02H03 on Fixed Offset (r − 23)", 0.0928, "#9ca3af", "0.0928"),
        ("Static ||W_K⁽¹⁴⁾W_O⁽¹³,⁴⁾||_F / (||W_K||||W_O||)", 0.1277 / 0.16, "#2563eb", "0.1277 (5.01× rand)"),
        ("Isotropic ℝ¹⁵³⁶ Random Subspace 1/√1536", 0.0255 / 0.16, "#6b7280", "0.0255 (1.00× base)"),
    ]
    bx = rx + 216
    max_bw = 104
    for idx, (lbl, frac, col, val_txt) in enumerate(items_r):
        yy = ry + 16 + idx * 35
        if idx == 4:
            out.append(f'<line class="grid" x1="{rx+10}" y1="{yy-6}" x2="{rx+rw-10}" y2="{yy-6}" />')
        out.append(f'<text class="note" x="{bx - 8}" y="{yy + 13}" text-anchor="end">{lbl}</text>')
        bw = max(3.0, min(1.0, frac) * max_bw)
        out.append(f'<rect x="{bx}" y="{yy}" width="{bw:.1f}" height="18" fill="{col}" rx="2" />')
        out.append(f'<text class="mono" x="{bx + bw + 5:.1f}" y="{yy + 13}" font-weight="700" fill="{col}">{val_txt}</text>')

    out.append("</svg>")
    (FIG_DIR / "fig7_induction_division_of_labor.svg").write_text("\n".join(out), encoding="utf-8")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    make_fig0_decoder_only_architecture()
    make_fig1_refusal_ledger_and_surgery()
    make_fig2_two_category_bifurcation()
    make_fig3_persona_sft_vs_dpo()
    make_fig4_induction_circuit()
    make_fig5_cross_layer_refusal_gram_and_dynamics()
    make_fig6_persona_transfer_heatmaps()
    make_fig7_induction_division_of_labor()
    print(f"Generated 8 vector SVG figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
