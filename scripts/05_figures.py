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
    ("jpp", "J++ (prior)", "#0072B2", "#005A8D", "o", 6.2, 2.0, +0.45, +0.21, 5),
    ("resid_pooled", "Residual R-lens (LRP only)", "#4A5568", "#334155", "s", 5.2, 1.5, +0.15, +0.07, 4),
    ("jlens", "J-lens (prior)", "#7B8794", "#475569", "o", 4.9, 1.4, -0.15, -0.07, 3),
    ("wide_pooled", "Pre-proj. R-lens (ours)", "#D55E00", "#B84D00", "D", 5.8, 2.0, -0.45, -0.21, 6),
]
CAT_ORDER = ["concepts", "preferences", "morality", "goals", "code", "bash", "grid world", "chess"]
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

    for x in (10, 20, 30, 40, 50, 60):
        ax.axvline(x, color="#E2E8F0", lw=0.7, zorder=1)
    ax.axvline(0, color="#94A3B8", lw=1.0, ls="--", zorder=2)

    ax.axhline(y_sep, color="#CBD5E1", lw=0.9, zorder=2)
    ax.text(
        0.8, y_sep - 0.14, "By category (10–15 pairs each)",
        fontsize=8.3, color="#475569", style="italic", va="top", ha="left", zorder=4,
    )

    for key, label, color, tcolor, marker, ms, lw, dy_ov, _dy_cat, z in SERIES:
        m, lo, hi = overall[key]["pass_ci"]
        y = y_overall + dy_ov
        ax.plot([100 * lo, 100 * hi], [y, y], color=color, lw=lw, solid_capstyle="round", zorder=z)
        ax.plot(100 * m, y, marker=marker, ms=ms, color=color, mec="white", mew=0.6, zorder=z + 1)
        weight = "bold" if key in ("jpp", "wide_pooled") else "normal"
        ax.text(
            100 * hi + 1.3, y, f"{label}  {100 * m:.1f}%",
            color=tcolor, fontsize=8.9, fontweight=weight, va="center", ha="left", zorder=z + 2,
        )

    for yc, cat in zip(y_cats, CAT_ORDER):
        st = by_cat[cat]["lenses"]
        for key, _label, color, _tcolor, marker, ms, lw, _dy_ov, dy_cat, z in SERIES:
            m, lo, hi = st[key]["pass_ci"]
            y = yc + dy_cat
            alpha_line = 0.85 if key in ("jpp", "wide_pooled") else 0.72
            ax.plot([100 * lo, 100 * hi], [y, y], color=color, lw=lw * 0.82, alpha=alpha_line, solid_capstyle="round", zorder=z)
            ax.plot(100 * m, y, marker=marker, ms=ms * 0.86, color=color, mec="white", mew=0.5, zorder=z + 1)

    yticks = [y_overall] + y_cats
    ylabels = [f"Overall\n({summary['n_pairs']} pairs)"] + [
        f"{CAT_DISPLAY[c]} ({by_cat[c]['n_pairs']})" for c in CAT_ORDER
    ]
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels, fontsize=9.2, color="#1E293B")
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.get_yticklabels()[0].set_color("#0F172A")
    ax.tick_params(axis="y", length=0, pad=6)

    ax.set_xlim(-1.8, 63.5)
    ax.set_ylim(-0.10, 10.85)
    ax.set_xticks([0, 10, 20, 30, 40, 50, 60])
    ax.set_xticklabels(["0%", "10%", "20%", "30%", "40%", "50%", "60%"], fontsize=9.0, color="#334155")
    ax.set_xlabel("Causal swap pass rate (%) with 95% CI", fontsize=9.5, color="#1E293B", labelpad=6)
    ax.tick_params(axis="x", length=3.5, color="#94A3B8")
    ax.text(0.8, 0.04, "No edit (0%)", fontsize=8.0, color="#64748B", va="bottom", ha="left")

    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)

    fig.suptitle(
        "Causal Concept Swap Eval: J++ and Residual R-lens lead overall; categories stay noisy",
        x=0.02, ha="left", fontsize=11.1, fontweight="bold", color="#0F172A",
    )

    assert_no_clip(fig)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=220)
    fig.savefig(out_svg)
    plt.close(fig)
    print(f"Saved {out_png} and {out_svg}")


def render_social_preview(summary: dict, out_png: Path) -> None:
    """1280x640 GitHub social preview: large title + simple overall 4-lens CI strip readable at 300px wide."""
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Arial"]})
    overall = summary["overall"]

    fig = plt.figure(figsize=(12.8, 6.4), dpi=100)
    fig.patch.set_facecolor("#FFFFFF")

    # Top title + single short subtitle (with >= 40px margins on all sides)
    fig.text(0.06, 0.84, "Causal Concept Swap Eval", fontsize=34, fontweight="bold", color="#0F172A", ha="left", va="top")
    fig.text(
        0.06, 0.72,
        "Swap an unnamed concept inside a reasoning model; test if the decision flips",
        fontsize=17, color="#475569", ha="left", va="top",
    )

    ax = fig.add_axes([0.08, 0.16, 0.84, 0.46])
    ax.set_facecolor("#F8FAFC")
    for x in (0, 10, 20, 30):
        ax.axvline(x, color="#E2E8F0" if x > 0 else "#94A3B8", lw=1.4 if x > 0 else 1.8, ls="-" if x > 0 else "--", zorder=1)

    ys = [3.0, 2.0, 1.0, 0.0]
    labels_short = {
        "jpp": "J++ (prior)",
        "resid_pooled": "Residual R-lens",
        "jlens": "J-lens (prior)",
        "wide_pooled": "Pre-proj. R-lens",
    }
    for y, (key, _lbl, color, tcolor, marker, _ms, _lw, *_rest) in zip(ys, SERIES):
        m, lo, hi = overall[key]["pass_ci"]
        ax.plot([100 * lo, 100 * hi], [y, y], color=color, lw=5.0, solid_capstyle="round", zorder=3)
        ax.plot(100 * m, y, marker=marker, ms=13, color=color, mec="white", mew=1.5, zorder=4)
        ax.text(
            100 * hi + 1.0, y, f"{labels_short[key]}   {100 * m:.1f}%",
            color=tcolor, fontsize=15.5, fontweight="bold" if key in ("jpp", "wide_pooled") else "normal",
            va="center", ha="left", zorder=5,
        )

    ax.set_xlim(-1.0, 37.0)
    ax.set_ylim(-0.65, 3.65)
    ax.set_yticks([])
    ax.set_xticks([0, 10, 20, 30])
    ax.set_xticklabels(["0%", "10%", "20%", "30%"], fontsize=14, color="#334155")
    ax.set_xlabel("Overall causal swap pass rate (%) on 109 frozen pairs (8 categories)", fontsize=14, color="#1E293B", labelpad=8)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.spines["bottom"].set_linewidth(1.2)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=100)
    plt.close(fig)

    im = Image.open(out_png)
    assert im.size == (1280, 640), f"Expected 1280x640, got {im.size}"
    assert out_png.stat().st_size < 1_000_000, "Social preview must be under 1 MB"
    print(f"Saved {out_png} ({im.size[0]}x{im.size[1]} px, {out_png.stat().st_size // 1024} KB)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default="data/holdout_summary.json")
    ap.add_argument("--hero-png", default="docs/figs/v2_eval_hero.png")
    ap.add_argument("--hero-svg", default="docs/figs/v2_eval_hero.svg")
    ap.add_argument("--social-png", default="docs/assets/social_preview.png")
    args = ap.parse_args()

    summary = json.loads(Path(args.summary).read_text())
    render_hero(summary, Path(args.hero_png), Path(args.hero_svg))
    render_social_preview(summary, Path(args.social_png))


if __name__ == "__main__":
    main()
