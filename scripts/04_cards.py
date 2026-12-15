#!/usr/bin/env python3
"""Render verbatim holdout demo cards (3-row headline + collapsed evidence) to Markdown."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from causal_concept_swap.cards import render_demo_card_md


def main() -> None:
    ap = argparse.ArgumentParser(description="Render 3-column causal concept swap demo cards.")
    ap.add_argument("--summary", default="data/holdout_summary.json", help="Summary JSON with demo records")
    ap.add_argument("--out", default="docs/demos.md", help="Output Markdown path")
    args = ap.parse_args()

    summary = json.loads(Path(args.summary).read_text())
    demos = summary["demos"]

    lines = [
        "# Verbatim Holdout Demo Cards",
        "",
        "Each card shows one prompt from the frozen 160-pair v3 holdout (`Qwen/Qwen3-4B`, thinking on, `T = 0.7`, draw 0). The first three rows follow Gurnee et al.'s figure: prompt, J-space swap, answer. The answer row always shows Gain-folded J++ (pos-sg), pass or fail, plus how many methods passed. The collapsed evidence holds every method's reply and the alternate prompt.",
        "",
        "- **Underlined span**: the hidden-concept clue chosen before viewing any edits.",
        "- **~~struck~~ → new**: the swap erases the struck source directions and adds the target direction; in answers, the struck word is the unedited baseline answer.",
        "- **`↳ 🔍 J++ span contrast`**: top six tokens from pooling J++ ranks across the underlined clue at layers 22 and 26, minus words also ranked in the alternate clue. This is a relative contrast, not an absolute readout.",
        "- **`↳ <think>`**: verbatim excerpt of generated reasoning (`…` marks omitted text). Never struck through.",
        "- **`✓` / `✗`**: `✓` only for a strict pass (target answer, coherent reasoning, no control gave the target answer).",
        "",
    ]

    for demo in demos:
        cat = demo["category"].capitalize()
        lines.append(f"## {cat}: `{demo['name']}`")
        lines.append("")
        lines.append(render_demo_card_md(demo, show_all_lenses=True))
        lines.append("")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines).rstrip() + "\n")
    print(f"Wrote {out_path} ({len(demos)} verbatim holdout cards)")


if __name__ == "__main__":
    main()
