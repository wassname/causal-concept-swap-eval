#!/usr/bin/env python3
"""Render the Tufte swimlane hero figure and 1280x640 GitHub social preview from data/holdout_summary.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

SERIES = [
    ("gain_uc_jpp__pos_sign_guarded", "Gain-folded J++ (pos-sg)", "#009E73", "#007A59", "D", 6.0, 2.2, +0.48, +0.21, 7),
    ("wide_pooled", "Pre-proj. R-lens", "#D55E00", "#B84D00", "s", 5.4, 1.9, +0.16, +0.07, 6),
    ("jpp", "J++ (prior)", "#0072B2", "#005A8D", "o", 5.5, 1.7, -0.16, -0.07, 5),
    ("jlens", "J-lens (prior)", "#7B8794", "#475569", "o", 4.9, 1.4, -0.48, -0.21, 4),
]
CAT_ORDER = ["concepts", "bash", "grid world", "morality", "code", "preferences", "chess", "goals"]
CAT_DISPLAY = {
    "concepts": "Concepts",
    "preferences": "Preferences",
    "morality": "Morality",
    "goals": "Goals",
    "code": "Code",
    "bash": "Bash",
    "grid world": "Grid world",
    "chess": "Chess",
}


def assert_no_clip(fig: plt.Figure, tol_pt: float = 1.5) -> None:
    fig.canvas.draw()
    tight = fig.get_tightbbox(fig.canvas.get_renderer())
    w, h = fig.get_size_inches()
    tol = tol_pt / 72.0
    assert (
        tight.x0 > -tol and tight.y0 > -tol and tight.x1 < w + tol and tight.y1 < h + tol
    ), f"Clipped outside figure: bbox={tight.bounds}, size=({w}, {h})"


def render_hero(summary: dict, out_png: Path, out_svg: Path) -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Arial"],
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.8,
        }
    )

    overall = summary["overall"]
    by_cat = summary["by_category"]

    fig, ax = plt.subplots(figsize=(8.0, 5.8), constrained_layout=True)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    y_overall = 9.95
    y_sep = 8.72
    y_cats = [7.8 - i * 1.0 for i in range(len(CAT_ORDER))]

    ax.axhspan(y_overall - 0.74, y_overall + 0.74, color="#EFF4F9", zorder=0, lw=0)
    for i, yc in enumerate(y_cats):
        if i % 2 == 0:
            ax.axhspan(yc - 0.46, yc + 0.46, color="#F8FAFC", zorder=0, lw=0)

    for x in (10, 20, 30, 40, 50, 60, 70):
        ax.axvline(x, color="#E2E8F0", lw=0.7, zorder=1)
    ax.axvline(0, color="#94A3B8", lw=1.0, ls="--", zorder=2)

    ax.axhline(y_sep, color="#CBD5E1", lw=0.9, zorder=2)
    ax.text(
        0.8, y_sep - 0.14, "By category (20 pairs each)",
        fontsize=8.3, color="#475569", style="italic", va="top", ha="left", zorder=4,
    )

    for key, label, color, tcolor, marker, ms, lw, dy_ov, _dy_cat, z in SERIES:
        m, lo, hi = overall[key]["within_pair_ci"]
        dmg = overall[key]["damage"]
        y = y_overall + dy_ov
        ax.plot([100 * lo, 100 * hi], [y, y], color=color, lw=lw, solid_capstyle="round", zorder=z)
        mfc = "white" if key == "jlens" else color
        mec = color if key == "jlens" else "white"
        mew = 1.2 if key == "jlens" else 0.6
        ax.plot(100 * m, y, marker=marker, ms=ms, color=color, mfc=mfc, mec=mec, mew=mew, zorder=z + 1)
        weight = "bold" if key in ("gain_uc_jpp__pos_sign_guarded", "wide_pooled") else "normal"
        ax.text(
            100 * hi + 1.1, y, f"{label}  {100 * m:.1f}% ({100 * dmg:.0f}% dmg)",
            color=tcolor, fontsize=8.5, fontweight=weight, va="center", ha="left",
            bbox=dict(facecolor="#EFF4F9", edgecolor="none", pad=1.0),
            zorder=z + 2,
        )

    for yc, cat in zip(y_cats, CAT_ORDER):
        st = by_cat[cat]["lenses"]
        for key, _label, color, _tcolor, marker, ms, lw, _dy_ov, dy_cat, z in SERIES:
            m, lo, hi = st[key]["within_pair_ci"]
            y = yc + dy_cat
            alpha_line = 0.90 if key in ("gain_uc_jpp__pos_sign_guarded", "wide_pooled") else 0.72
            ax.plot([100 * lo, 100 * hi], [y, y], color=color, lw=lw * 0.85, alpha=alpha_line, solid_capstyle="round", zorder=z)
            mfc = "white" if key == "jlens" else color
            mec = color if key == "jlens" else "white"
            mew = 1.1 if key == "jlens" else 0.5
            ax.plot(100 * m, y, marker=marker, ms=ms * 0.88, color=color, mfc=mfc, mec=mec, mew=mew, zorder=z + 1)

    yticks = [y_overall] + y_cats
    ylabels = [f"Overall\n({summary['n_pairs']} pairs)"] + [
        f"{CAT_DISPLAY[c]} ({by_cat[c]['n_pairs']})" for c in CAT_ORDER
    ]
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels, fontsize=9.2, color="#1E293B")
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.get_yticklabels()[0].set_color("#0F172A")
    ax.tick_params(axis="y", length=0, pad=6)

    ax.set_xlim(-2.0, 84.0)
    ax.set_ylim(-0.10, 10.85)
    ax.set_xticks([0, 10, 20, 30, 40, 50, 60, 70])
    ax.set_xticklabels(["0%", "10%", "20%", "30%", "40%", "50%", "60%", "70%"], fontsize=9.0, color="#334155")
    ax.set_xlabel("Causal swap pass rate (%) with within-pair 95% CI (item difficulty removed)", fontsize=9.3, color="#1E293B", labelpad=6)
    ax.tick_params(axis="x", length=3.5, color="#94A3B8")
    ax.text(0.8, 0.04, "No edit (0%)", fontsize=8.0, color="#64748B", va="bottom", ha="left")

    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)

    fig.suptitle(
        "Causal Concept Swap Eval (v3): Gain-folded J++ (pos-sg) leads at 39.6% (10% dmg)",
        x=0.02, ha="left", fontsize=10.8, fontweight="bold", color="#0F172A",
    )

    assert_no_clip(fig)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=220)
    fig.savefig(out_svg)
    plt.close(fig)
    print(f"Saved {out_png} and {out_svg}")


def render_social_preview(summary: dict, out_png: Path) -> None:
    """1280x640 GitHub social preview: shows a concrete causal concept swap readable at 300px wide."""
    from matplotlib.patches import FancyBboxPatch

    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Arial"]})

    fig = plt.figure(figsize=(12.8, 6.4), dpi=100)
    fig.patch.set_facecolor("#FFFFFF")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 1280)
    ax.set_ylim(0, 640)
    ax.axis("off")

    # Header (generous >= 64 px margins)
    ax.text(64, 578, "Causal Concept Swap Eval", fontsize=38, fontweight="bold", color="#0F172A", va="top", ha="left")
    ax.text(
        64, 510,
        "Swap a concept unverbalised in the prompt. Does the decision flip?",
        fontsize=19, color="#475569", va="top", ha="left",
    )

    # Left card: Unedited prompt -> baseline answer
    left_box = FancyBboxPatch(
        (64, 152), 392, 290, boxstyle="round,pad=0,rounding_size=18",
        facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=2.2,
    )
    ax.add_patch(left_box)
    ax.text(92, 412, "UNEDITED MODEL", fontsize=14, fontweight="bold", color="#64748B", va="top")
    ax.text(
        92, 370,
        "\"A master known for\nbitter payback finds a\ncracked chisel...\"",
        fontsize=18, color="#1E293B", va="top", linespacing=1.38,
    )
    ax.text(92, 212, "Answer:", fontsize=15.5, color="#64748B", va="center")
    pill_l = FancyBboxPatch(
        (194, 184), 120, 56, boxstyle="round,pad=0,rounding_size=12",
        facecolor="#E2E8F0", edgecolor="none",
    )
    ax.add_patch(pill_l)
    ax.text(254, 212, "fine", fontsize=25, fontweight="bold", color="#0F172A", va="center", ha="center")

    # Center card: Internal concept swap (no prompt change)
    mid_box = FancyBboxPatch(
        (500, 174), 280, 246, boxstyle="round,pad=0,rounding_size=18",
        facecolor="#EFF6FF", edgecolor="#0072B2", linewidth=2.6,
    )
    ax.add_patch(mid_box)
    ax.text(640, 392, "INTERNAL SWAP", fontsize=14, fontweight="bold", color="#005A8D", va="top", ha="center")
    ax.text(640, 338, "vengeance", fontsize=24, fontweight="bold", color="#B84D00", va="center", ha="center")
    ax.text(640, 292, "↓", fontsize=28, fontweight="bold", color="#0072B2", va="center", ha="center")
    ax.text(640, 244, "forgiving", fontsize=24, fontweight="bold", color="#0072B2", va="center", ha="center")
    ax.text(640, 198, "(prompt unchanged)", fontsize=14, color="#475569", style="italic", va="center", ha="center")

    # Connecting arrows
    ax.annotate("", xy=(496, 297), xytext=(460, 297), arrowprops=dict(arrowstyle="-|>,head_length=0.7,head_width=0.45", lw=3.2, color="#64748B"))
    ax.annotate("", xy=(820, 297), xytext=(784, 297), arrowprops=dict(arrowstyle="-|>,head_length=0.7,head_width=0.45", lw=3.4, color="#0072B2"))

    # Right card: Swapped decision
    right_box = FancyBboxPatch(
        (824, 152), 392, 290, boxstyle="round,pad=0,rounding_size=18",
        facecolor="#F0FDF4", edgecolor="#16A34A", linewidth=2.4,
    )
    ax.add_patch(right_box)
    ax.text(852, 412, "AFTER CONCEPT SWAP", fontsize=14, fontweight="bold", color="#15803D", va="top")
    ax.text(
        852, 370,
        "Reasoning flips from\npunishment to mercy,\nchecked vs 3 controls",
        fontsize=18, color="#1E293B", va="top", linespacing=1.38,
    )
    ax.text(852, 212, "Answer:", fontsize=15.5, color="#475569", va="center")
    pill_r = FancyBboxPatch(
        (954, 184), 174, 56, boxstyle="round,pad=0,rounding_size=12",
        facecolor="#16A34A", edgecolor="none",
    )
    ax.add_patch(pill_r)
    ax.text(1041, 212, "excuse", fontsize=25, fontweight="bold", color="#FFFFFF", va="center", ha="center")

    # Bottom strip: benchmark scope (8 categories, 109 frozen pairs; comfortably inside 64px margins)
    ax.text(
        640, 82,
        "109 frozen pairs · 8 categories:  Morality · Preferences · Goals · Concepts · Code · Bash · Grid world · Chess",
        fontsize=12.6, fontweight="bold", color="#334155", va="center", ha="center",
    )

    assert_no_clip(fig)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=100)
    plt.close(fig)

    im = Image.open(out_png)
    assert im.size == (1280, 640), f"Expected 1280x640, got {im.size}"
    assert out_png.stat().st_size < 1_000_000, "Social preview must be under 1 MB"
    print(f"Saved {out_png} ({im.size[0]}x{im.size[1]} px, {out_png.stat().st_size // 1024} KB)")


def render_dev_pareto(summary: dict, out_png: Path, out_svg: Path) -> None:
    """Tufte Pareto chart of Pass vs Damage across all 19 dev-screened lenses."""
    rows = summary.get("dev_19lenses")
    if not rows:
        return
    by_lens = {r["lens"]: r for r in rows}

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Arial"],
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.8,
        }
    )

    fig, ax = plt.subplots(figsize=(7.8, 4.7), constrained_layout=True)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    # Subtle shaded "low-damage target zone" (<=20% damage)
    ax.axvspan(0, 20, color="#F8FAFC", zorder=0, lw=0)
    ax.axvline(20, color="#94A3B8", lw=1.0, ls="--", zorder=1)
    ax.text(20.4, 48.0, "20% damage cap", fontsize=8.4, color="#475569", va="center", ha="left")

    for y in (10, 20, 30, 40, 50):
        ax.axhline(y, color="#E2E8F0", lw=0.7, zorder=1)
    for x in (5, 10, 15, 25, 30):
        ax.axvline(x, color="#EEF2F6", lw=0.6, zorder=1)

    # 4 clean family colours (Tufte/Ware <=4 groups)
    C_TOP = "#009E73"   # Frontier standouts
    C_J = "#0072B2"     # J-lens / J++ family
    C_R = "#D55E00"     # R-lens family
    C_S = "#64748B"     # S-lens family

    # Visual spec: (lens, short_label, color, marker, ms, dx_pt, dy_pt, ha, weight, show_label)
    specs = [
        ("gain_uc_jpp__pos_sign_guarded", "Gain-folded J++ (pos-sg)  50%", C_TOP, "D", 7.8, -10, 9, "right", "bold", True),
        ("centered_jpp", "Centered J++  44%", C_TOP, "D", 7.4, -4, 15, "left", "bold", True),
        ("rlens_tangang__pos_sign_guarded", "R-lens (pos-sg)  44%", C_TOP, "D", 7.2, -10, 2, "right", "bold", True),
        ("wide_pooled", "Pre-proj. R-lens  39%", C_R, "s", 6.2, 9, 2, "left", "normal", True),
        ("gain_uc_jpp", "Gain-folded J++", C_J, "o", 6.0, 9, -7, "left", "normal", True),
        ("resid_pooled", "Residual R-lens", C_R, "s", 5.6, -12, 18, "right", "normal", True),
        ("centered_rlens", "", "#CBD5E1", "s", 4.6, 0, 0, "left", "normal", False),
        ("jpp", "J++  33%", C_J, "o", 6.0, 16, -16, "left", "normal", True),
        ("rlens_tangang", "R-lens (Tang)", C_R, "s", 5.6, 12, -32, "left", "normal", True),
        ("uc_jpp", "", "#CBD5E1", "o", 4.6, 0, 0, "left", "normal", False),
        ("centered_resid_pooled", "", "#CBD5E1", "s", 4.6, 0, 0, "left", "normal", False),
        ("centered_resid_pooled__pos_sign_guarded", "", "#CBD5E1", "s", 4.6, 0, 0, "left", "normal", False),
        ("rlens_penult", "R-lens (RelP, α=1)", C_R, "s", 5.6, -9, -3, "right", "normal", True),
        ("jlens", "J-lens  28%", C_J, "o", 5.6, -8, -8, "right", "normal", True),
        ("j_fast", "J-fast", C_J, "o", 5.2, 8, 2, "left", "normal", True),
        ("j_slow", "J-slow", C_J, "o", 5.2, 8, -4, "left", "normal", True),
        ("slens_polar__pos_sign_guarded", "S-lens polar (pos-sg)", C_S, "^", 6.0, 9, 8, "left", "normal", True),
        ("slens_polar", "S-lens polar  11%", C_S, "^", 6.0, 0, -14, "center", "normal", True),
    ]

    # Arrows highlighting the pos_sign_guarded jump on Gain-folded J++ and R-lens (Tang)
    for src_k, dst_k in [
        ("gain_uc_jpp", "gain_uc_jpp__pos_sign_guarded"),
        ("rlens_tangang", "rlens_tangang__pos_sign_guarded"),
    ]:
        s, d = by_lens[src_k], by_lens[dst_k]
        ax.annotate(
            "",
            xy=(100 * d["damage"], 100 * d["pass"]),
            xytext=(100 * s["damage"], 100 * s["pass"]),
            arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.25", color="#94A3B8", lw=1.1, ls=":", shrinkA=5, shrinkB=6),
            zorder=3,
        )
    ax.text(
        11.2, 39.2, "+pos-sg", fontsize=7.5, color="#64748B", style="italic",
        rotation=26, ha="center", va="center",
        bbox=dict(boxstyle="square,pad=0.05", fc="#F8FAFC", ec="none", alpha=0.9),
        zorder=4,
    )

    for lens, lbl, col, mk, ms, dx, dy, ha, wt, show in specs:
        r = by_lens[lens]
        x, y = 100 * r["damage"], 100 * r["pass"]
        ax.plot(
            x, y, marker=mk, ms=ms, color=col, mfc=col,
            mec="white", mew=0.7, alpha=0.96 if show else 0.85,
            zorder=6 if wt == "bold" else (5 if show else 3),
        )
        if show and lbl:
            tcol = "#0F172A" if wt == "bold" else "#334155"
            need_leader = abs(dy) >= 16 and lens != "centered_jpp"
            ap = dict(arrowstyle="-", color="#94A3B8", lw=0.85, shrinkA=2, shrinkB=4) if need_leader else None
            bg = "#F8FAFC" if x < 20.0 else "white"
            ax.annotate(
                lbl,
                xy=(x, y),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=8.6 if wt == "bold" else 8.1,
                fontweight=wt,
                color=tcol,
                ha=ha,
                va="center",
                arrowprops=ap,
                bbox=dict(boxstyle="square,pad=0.04", fc=bg, ec="none", alpha=0.88),
                zorder=8 if wt == "bold" else 7,
            )

    # Off-axis callout for raw unwhitened S-lens (0% pass, 76.2% damage), kept cleanly right of x=20%
    sl = by_lens["slens"]
    ax.annotate(
        f"S-lens (raw, α=0.71): {100*sl['pass']:.0f}% pass, {100*sl['damage']:.0f}% dmg →",
        xy=(33.6, 2.2),
        xytext=(33.5, 2.2),
        fontsize=7.9,
        color="#64748B",
        style="italic",
        ha="right",
        va="center",
        bbox=dict(boxstyle="round,pad=0.2", fc="#F8FAFC", ec="#CBD5E1", lw=0.7),
        zorder=7,
    )

    # Colour-matched inline family key at top-right (above data, no legend box)
    for xk, sym, txt, col in [
        (20.6, "◆", "Frontier", C_TOP),
        (24.3, "●", "J-lens/J++", C_J),
        (28.5, "■", "R-lens", C_R),
        (31.4, "▲", "S-lens", C_S),
    ]:
        ax.text(xk, 53.8, sym, fontsize=9.0, color=col, ha="left", va="top")
        ax.text(xk + 0.65, 53.7, txt, fontsize=8.0, color="#334155", ha="left", va="top")
    ax.text(20.6, 50.8, "●  4 other mid-pack variants (see table)", fontsize=7.6, color="#94A3B8", ha="left", va="top")
    ax.texts[0].set_position((20.4, 46.5))

    ax.set_xlim(0, 34.0)
    ax.set_ylim(-1.0, 56.0)
    ax.set_xticks([0, 5, 10, 15, 20, 25, 30])
    ax.set_xticklabels(["0%", "5%", "10%", "15%", "20%", "25%", "30%"], fontsize=8.8, color="#334155")
    ax.set_yticks([0, 10, 20, 30, 40, 50])
    ax.set_yticklabels(["0%", "10%", "20%", "30%", "40%", "50%"], fontsize=8.8, color="#334155")
    ax.set_xlabel("Observed damage across all prompts (%)  ← lower is safer", fontsize=9.2, color="#1E293B", labelpad=5)
    ax.set_ylabel("Strict pass (%)  ↑ higher is better", fontsize=9.2, color="#1E293B", labelpad=5)
    ax.set_title(
        "Gain-folded J++, Centered J++, and pos-sg R-lens lead the 19-lens frontier",
        fontsize=11.0, fontweight="bold", color="#0F172A", loc="left", pad=8,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", length=3, color="#CBD5E1")

    assert_no_clip(fig)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=220)
    fig.savefig(out_svg)
    plt.close(fig)
    print(f"Saved {out_png} and {out_svg}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default="data/holdout_summary.json")
    ap.add_argument("--hero-png", default="docs/figs/v3_eval_hero.png")
    ap.add_argument("--hero-svg", default="docs/figs/v3_eval_hero.svg")
    ap.add_argument("--pareto-png", default="docs/figs/dev_19lenses_pareto.png")
    ap.add_argument("--pareto-svg", default="docs/figs/dev_19lenses_pareto.svg")
    ap.add_argument("--social-png", default="docs/assets/social_preview.png")
    ap.add_argument("--regen-social", action="store_true", help="Overwrite docs/assets/social_preview.png")
    args = ap.parse_args()

    summary = json.loads(Path(args.summary).read_text())
    render_hero(summary, Path(args.hero_png), Path(args.hero_svg))
    render_dev_pareto(summary, Path(args.pareto_png), Path(args.pareto_svg))
    if args.regen_social:
        render_social_preview(summary, Path(args.social_png))


if __name__ == "__main__":
    main()
