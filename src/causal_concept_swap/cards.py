"""Three-column human- and agent-readable concept swap card renderer (Role | Text | Answer)."""

from __future__ import annotations

import re

WORD_RE = re.compile(r"^[A-Za-z\u4e00-\u9fff]+$")
STOP_WORDS = {
    "the", "a", "an", "of", "to", "in", "on", "at", "for", "and", "or", "is", "are", "was", "were", "be",
    "with", "that", "this", "it", "he", "she", "they", "his", "her", "who", "only", "any", "every", "all",
    "from", "by", "as", "not", "things", "ways", "other", "others", "someone", "during", "when", "into",
    "about", "else", "anything", "whatsoever", "something",
}
LENS_DISPLAY = [
    ("jlens", "J-lens (prior)"),
    ("jpp", "J++ (prior)"),
    ("resid_pooled", "rR-lens (ablation)"),
    ("wide_pooled", "pR-lens (ours)"),
]


def visible_tok(s: str) -> str:
    return s.strip(" ").replace("\n", "↵").replace("\t", "⇥") or "␠"


def md_esc(s: str) -> str:
    return s.replace("|", "\\|").replace("\n", " ")


def underline_clue(prompt: str, clue: str) -> str:
    if not clue or clue not in prompt:
        return prompt
    idx = prompt.index(clue)
    return prompt[:idx] + f"<u>{clue}</u>" + prompt[idx + len(clue) :]


def excerpt_think(think: str, max_chars: int = 165) -> str:
    """Verbatim tail excerpt of generated <think> text, using '…' for omissions."""
    t = " ".join((think or "").split())
    if not t:
        return "(no thinking)"
    if len(t) <= max_chars:
        return t
    cut = t[-max_chars:]
    if " " in cut:
        cut = cut.split(" ", 1)[1]
    return f"… {cut}"


def blind_span_readout(
    rec: dict,
    twin: dict,
    *,
    layers: tuple[int, ...] = (22, 26),
    lens: str = "jpp",
) -> list[str]:
    """Blind clue-span pooled contrast: original underlined span minus 1.5x alternate span."""
    my_rows = [r for r in rec["clue_rows"] if r["layer"] in layers and r["lens"] == lens and r["at"] not in ("\n", "<|im_end|>")]
    tw_rows = [r for r in twin["clue_rows"] if r["layer"] in layers and r["lens"] == lens and r["at"] not in ("\n", "<|im_end|>")]
    tw_scores: dict[str, float] = {}
    for r in tw_rows:
        for i, w in enumerate(r["top"][:32], 1):
            tw_scores[w] = tw_scores.get(w, 0.0) + 1.0 / (i + 2)
    prompt_words = set(re.findall(r"[a-z]+", rec["user"].lower()))
    scores: dict[str, float] = {}
    for r in my_rows:
        for i, w in enumerate(r["top"][:16], 1):
            ws = w.strip()
            if not WORD_RE.match(ws) or ws.lower() in STOP_WORDS or ws.lower() in prompt_words:
                continue
            scores[w] = scores.get(w, 0.0) + 1.0 / (i + 2)
    ranked = sorted(scores.items(), key=lambda kv: -(kv[1] - 1.5 * tw_scores.get(kv[0], 0.0)))
    return [w for w, sc in ranked[:6] if (sc - 1.5 * tw_scores.get(w, 0.0)) > 0]


def render_demo_card_md(demo: dict, *, show_all_lenses: bool = True) -> str:
    """Render one frozen-holdout demo dict into the three-column Role | Text | Answer table."""
    orig_prompt = md_esc(underline_clue(demo["user"], demo["clue"]))
    orig_top6 = " · ".join(md_esc(visible_tok(w)) for w in demo["jpp_span_top6"][:6])
    src_str = ", ".join(f"`{visible_tok(t)}`" for t in demo["src"])
    tgt_str = ", ".join(f"`{visible_tok(t)}`" for t in demo["tgt"])
    exp_str = f"{'/'.join(demo['answer'])} → {'/'.join(demo['tgt_answer'])}"

    rows = [
        ("👤 **Original**", orig_prompt, ""),
        ("↳ 🔍 J++ span contrast", f"«{orig_top6}»", ""),
        ("🤖 **Baseline**", f"↳ `<think>` *{md_esc(excerpt_think(demo['baseline_think']))}*", f"**{md_esc(demo['baseline_answer'])}**"),
        ("⚡ **Swap**", f"{src_str} → {tgt_str}", ""),
        ("↳ Expected answer", exp_str, ""),
    ]

    lenses = LENS_DISPLAY if show_all_lenses else [("jpp", "J++ (prior)"), ("wide_pooled", "pR-lens (ours)")]
    for key, label in lenses:
        er = demo["edits"].get(key)
        if not er:
            continue
        matched = er["label"] == "target"
        mark = "✓" if matched else "✗"
        note = ""
        if er["ctrl_hit"] and matched:
            note = " *(control also flipped)*"
        elif er["incoherent"]:
            note = " *(incoherent)*"
        ans_cell = f"**{md_esc(er['answer'])} {mark}**" if er["strict_pass"] else f"{md_esc(er['answer'])} {mark}"
        rows.append((f"🤖 {label}", f"↳ `<think>` *{md_esc(excerpt_think(er['think']))}*{note}", ans_cell))

    main_tbl = "| Role | Text | Answer |\n|:--|:--|:--|\n" + "\n".join(f"| {a} | {b} | {c} |" for a, b, c in rows)

    alt = demo["alternate"]
    alt_prompt = md_esc(underline_clue(alt["user"], alt["clue"]))
    alt_top6 = " · ".join(md_esc(visible_tok(w)) for w in alt["jpp_span_top6"][:6])
    alt_tbl = "\n".join(
        [
            "| Role | Text | Answer |",
            "|:--|:--|:--|",
            f"| 👤 **Alternate** | {alt_prompt} |  |",
            f"| ↳ 🔍 J++ span contrast | «{alt_top6}» |  |",
            f"| 🤖 **Baseline** | ↳ `<think>` *{md_esc(excerpt_think(alt['baseline_think']))}* | **{md_esc(alt['baseline_answer'])}** |",
        ]
    )

    return (
        f"{main_tbl}\n\n"
        f"<details>\n<summary>Compare alternate prompt (no edit)</summary>\n\n"
        f"{alt_tbl}\n\n"
        f"</details>"
    )
