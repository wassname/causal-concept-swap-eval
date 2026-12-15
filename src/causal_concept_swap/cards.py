"""Concept swap card renderer: a 3-row Gurnee-style headline (prompt, swap, answer) plus collapsed evidence tables."""

from __future__ import annotations

from html import escape
import re

from causal_concept_swap.items import bash_command

WORD_RE = re.compile(r"^[A-Za-z\u4e00-\u9fff]+$")
STOP_WORDS = {
    "the", "a", "an", "of", "to", "in", "on", "at", "for", "and", "or", "is", "are", "was", "were", "be",
    "with", "that", "this", "it", "he", "she", "they", "his", "her", "who", "only", "any", "every", "all",
    "from", "by", "as", "not", "things", "ways", "other", "others", "someone", "during", "when", "into",
    "about", "else", "anything", "whatsoever", "something",
}
LENS_DISPLAY = [
    ("jlens", "J-lens (prior)"),
    ("rlens_tangang", "R-lens (Tang 2026)"),
    ("resid_pooled", "Residual R-lens (LRP)"),
    ("jpp", "J++ (prior)"),
    ("centered_resid_pooled", "Centered Residual R-lens"),
    ("wide_pooled", "Pre-proj. R-lens"),
    ("gain_uc_jpp__pos_sign_guarded", "Gain-folded J++ (pos-sg)"),
]
HEADLINE_LENS = "gain_uc_jpp__pos_sign_guarded"  # fixed for every card, so the headline is not picked per card


def visible_tok(s: str) -> str:
    return s.strip(" ").replace("\n", "↵").replace("\t", "⇥") or "␠"


def format_answer_cell(ans: str) -> str:
    """Format an answer cleanly for Markdown tables (extracting bash command from <tool_call> XML and stripping stray bold/Answer: prefixes)."""
    if "<tool_call>" in ans:
        command = bash_command(ans)
        if command is None:
            return f"invalid tool call: `{md_esc(ans)}`"
        before, _, rest = ans.partition("<tool_call>")
        _, _, after = rest.partition("</tool_call>")
        if before.strip() or after.strip() or "`" in command or "\n" in command:
            return "<br>".join(f"<code>{_code_html(part, '')}</code>" for part in (before.strip(), command, after.strip()) if part)
        return f"`{md_esc(command)}`"
    clean = ans.strip()
    clean = re.sub(r"^\*{1,2}\s*Answer\s*:?\s*\*{0,2}\s*", "", clean, flags=re.I)
    clean = re.sub(r"^Answer\s*:\s*", "", clean, flags=re.I)
    clean = clean.strip("* .\"'").strip()
    return md_esc(clean)


def md_esc(s: str) -> str:
    return s.replace("|", "\\|").replace("\n", " ")


def underline_clue(prompt: str, clue: str) -> str:
    if not clue or clue not in prompt:
        return prompt
    idx = prompt.index(clue)
    return prompt[:idx] + f"<u>{clue}</u>" + prompt[idx + len(clue) :]


def _code_html(code: str, clue: str) -> str:
    before, match, after = code.partition(clue) if clue else (code, "", "")
    marked = f"<u>{escape(match)}</u>" if match else ""
    return (escape(before) + marked + escape(after)).replace("\n", "<br>").replace("|", "&#124;")


def _prompt_text(text: str, clue: str) -> str:
    # Backtick spans display <u> literally. Convert only the span containing the clue.
    if clue:
        for match in re.finditer(r"`([^`\n]+)`", text):
            if clue in match[1]:
                code = _code_html(match[1], clue)
                return md_esc(text[:match.start()]) + f"<code>{code}</code>" + md_esc(text[match.end():])
    return md_esc(underline_clue(text, clue))


def format_prompt_md(prompt: str, clue: str) -> str:
    """Keep clue underlines visible in prose, inline code and fenced code."""
    if "```" not in prompt:
        return _prompt_text(prompt, clue)
    parts = re.split(r"```[a-zA-Z0-9_-]*\n?(.*?)```", prompt, flags=re.S)
    out = []
    for i, part in enumerate(parts):
        if i % 2 == 0:
            text = part.strip()
            if text:
                out.append(_prompt_text(text, clue))
        else:
            code_html = _code_html(part.strip("\n"), clue)
            out.append(f"<pre><code>{code_html}</code></pre>")
    return " ".join(out)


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


def dedup_tokens(toks: list[str], k: int = 6) -> list[str]:
    """Keep order and original surface form, dropping case/whitespace duplicates like ' Ruby' vs 'Ruby'."""
    out: list[str] = []
    seen: set[str] = set()
    for w in toks:
        key = w.strip().lower()
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(w)
        if len(out) >= k:
            break
    return out


def _eligible(word: str, prompt_words: set[str]) -> bool:
    return bool(WORD_RE.match(word)) and word.lower() not in STOP_WORDS and word.lower() not in prompt_words


def _span_contrast(rec: dict, twin: dict, layers: tuple[int, ...], lens: str, *, prefix_only: bool = False) -> list[tuple[str, float]]:
    """Rank the original span minus 1.5× the alternate, without consulting edit directions."""
    my_rows = [r for r in rec["clue_rows"] if r["layer"] in layers and r["lens"] == lens and r["at"] not in ("\n", "<|im_end|>")]
    tw_rows = [r for r in twin["clue_rows"] if r["layer"] in layers and r["lens"] == lens and r["at"] not in ("\n", "<|im_end|>")]
    tw_scores: dict[str, float] = {}
    for r in tw_rows:
        for i, w in enumerate(r["top"][:32], 1):
            key = w.strip().lower()
            tw_scores[key] = tw_scores.get(key, 0.0) + 1.0 / (i + 2)
    text = rec["user"]
    if prefix_only:
        text = text[:text.index(rec["clue"]) + len(rec["clue"])]
    prompt_words = set(re.findall(r"[a-z]+", text.lower()))
    scores: dict[str, float] = {}
    best_form: dict[str, tuple[float, str]] = {}
    for r in my_rows:
        for i, w in enumerate(r["top"][:16], 1):
            ws = w.strip()
            key = ws.lower()
            if not _eligible(ws, prompt_words):
                continue
            inc = 1.0 / (i + 2)
            scores[key] = scores.get(key, 0.0) + inc
            if key not in best_form or inc > best_form[key][0]:
                best_form[key] = (inc, w)
    contrast = [(best_form[k][1], sc - 1.5 * tw_scores.get(k, 0.0)) for k, sc in scores.items()]
    return sorted(contrast, key=lambda row: -row[1])


def blind_span_readout(
    rec: dict, twin: dict, *, layers: tuple[int, ...] = (22, 26), lens: str = "jpp", prefix_only: bool = False,
) -> list[str]:
    """Filter prompt words through the clue only when checking for later answer options."""
    ranked = _span_contrast(rec, twin, layers, lens, prefix_only=prefix_only)
    return [word for word, score in ranked[:6] if score > 0]


def lead_miss_reason(lead: str, rec: dict, twin: dict) -> str:
    """Explain the literal J++ screen without relaxing the top-six rule."""
    if not _eligible(lead.strip(), set(re.findall(r"[a-z]+", rec["user"].lower()))):
        return "excluded by word filter"
    for rank, (word, score) in enumerate(_span_contrast(rec, twin, (22, 26), "jpp"), 1):
        if word.strip().casefold() == lead.strip().casefold():
            if score <= 0:
                return f"nonpositive contrast {score:.3f}"
            return f"contrast rank {rank}"
    return "absent from per-position top 16"


def lead_in_top6(lead: str, top: list[str]) -> bool:
    """Literal screen diagnostic, not a judgement of concept identity."""
    return lead.strip().casefold() in {word.strip().casefold() for word in top[:6]}


def pairs_missing_leads(items: list[dict]) -> set[str]:
    by_name = {it["name"]: it for it in items}
    missing = set()
    for it in items:
        twin = by_name[it["pair"] + (".b" if it["name"].endswith(".a") else ".a")]
        if not lead_in_top6(it["src"][0], blind_span_readout(it, twin)):
            missing.add(it["pair"])
    return missing


def _build_highlight_re(demo: dict) -> re.Pattern[str] | None:
    """Compile a word-boundary regex for the pair's before/after concept & answer clusters."""
    raw_terms: list[str] = []
    for k in ("src", "tgt", "answer", "tgt_answer"):
        raw_terms.extend(demo.get(k, []))
    raw_terms.extend(demo.get("jpp_span_top6", [])[:4])
    raw_terms.extend(demo.get("alternate", {}).get("jpp_span_top6", [])[:4])

    stems: set[str] = set()
    for t in raw_terms:
        w = t.strip().lower()
        if not re.fullmatch(r"[a-z]{3,}", w) or w in STOP_WORDS:
            continue
        stems.add(w)
        if w.endswith("y") and len(w) >= 5:
            stems.add(w[:-1] + "i")
        if w.endswith("e") and len(w) >= 4:
            stems.add(w[:-1])
        if w.endswith("en") and len(w) >= 5:
            stems.add(w[:-2])
        if w.endswith("er") and len(w) >= 6:
            stems.add(w[:-2])
        if w.endswith("s") and len(w) >= 5 and not w.endswith("ss"):
            stems.add(w[:-1])
    if not stems:
        return None
    alts = [
        (re.escape(s) + r"(?:s|es|ed|d|ing|er|ers|ful|ly|al|en|ness|t|ce)?") if len(s) >= 4 else re.escape(s)
        for s in sorted(stems, key=len, reverse=True)
    ]
    return re.compile(r"\b(?:" + "|".join(alts) + r")\b", re.I)


def highlight_concept_words(text: str, pat: re.Pattern[str] | None) -> str:
    """Bold concept-cluster words outside inline backtick spans."""
    if not pat or not text:
        return text
    parts = re.split(r"(`[^`]*`)", text)
    return "".join(p if (i % 2 == 1) else pat.sub(lambda m: f"**{m.group(0)}**", p) for i, p in enumerate(parts))


def struck_answer_cell(baseline: str, edited: str, strict: bool) -> str:
    """`~~baseline~~ edited ✓/✗`; no strikethrough when the edit left the answer unchanged."""
    base, new = format_answer_cell(baseline), format_answer_cell(edited)
    mark = "✓" if strict else "✗"
    if new.casefold() == base.casefold():
        return f"{new} {mark}"
    return f"~~{base}~~ **{new} {mark}**" if strict else f"~~{base}~~ {new} {mark}"


def fail_note(er: dict) -> str:
    if er["ctrl_hit"] and er["label"] == "target":
        return " *(control also flipped)*"
    if er["incoherent"]:
        return " *(incoherent)*"
    return ""


def render_demo_card_md(demo: dict, *, show_all_lenses: bool = True) -> str:
    """Render one demo dict: 3-row headline (prompt, swap, answer) and a <details> block with the full evidence."""
    orig_prompt = format_prompt_md(demo["user"], demo["clue"])
    orig_top6 = " · ".join(md_esc(visible_tok(w)) for w in dedup_tokens(demo["jpp_span_top6"], 6))
    src_str = ", ".join(f"`{visible_tok(t)}`" for t in demo["src"])
    src_struck = " ".join(f"~~`{visible_tok(t)}`~~" for t in demo["src"])
    tgt_str = f"`{visible_tok(demo['tgt'][0])}`" if demo.get("tgt") else ""
    exp_str = f"~~{'/'.join(demo['answer'])}~~ → {'/'.join(demo['tgt_answer'])}"
    hl = _build_highlight_re(demo)

    def fmt_think(think: str) -> str:
        return highlight_concept_words(md_esc(excerpt_think(think)), hl)

    rows = [
        ("👤 **Original**", orig_prompt, ""),
        ("↳ 🔍 J++ span contrast", f"«{orig_top6}»", ""),
        ("🤖 **Baseline**", f"↳ `<think>` {fmt_think(demo['baseline_think'])}", f"**{format_answer_cell(demo['baseline_answer'])}**"),
        ("⚡ **Swap**", f"{src_str} → {tgt_str}", ""),
        ("↳ Expected answer", exp_str, ""),
    ]

    lenses = LENS_DISPLAY if show_all_lenses else [("jpp", "J++ (prior)"), ("wide_pooled", "pR-lens (ours)")]
    for key, label in lenses:
        er = demo["edits"].get(key)
        if not er:
            continue
        strict = bool(er["strict_pass"])
        note = fail_note(er)
        ans_cell = struck_answer_cell(demo["baseline_answer"], er["answer"], strict)
        rows.append((f"🤖 {label}", f"↳ `<think>` {fmt_think(er['think'])}{note}", ans_cell))

    head = demo["edits"][HEADLINE_LENS]
    head_ans = struck_answer_cell(demo["baseline_answer"], head["answer"], bool(head["strict_pass"]))
    headline_tbl = "\n".join(
        [
            "| | |",
            "|:--|:--|",
            f"| 👤 **Prompt** | {orig_prompt} |",
            f"| ⚡ **J-space swap** | {src_struck} → {tgt_str} |",
            f"| 🤖 **Answer** | {head_ans}{fail_note(head)} |",
        ]
    )

    main_tbl = "| Role | Text | Answer |\n|:--|:--|:--|\n" + "\n".join(f"| {a} | {b} | {c} |" for a, b, c in rows)

    alt = demo["alternate"]
    alt_prompt = format_prompt_md(alt["user"], alt["clue"])
    alt_top6 = " · ".join(md_esc(visible_tok(w)) for w in dedup_tokens(alt["jpp_span_top6"], 6))
    alt_tbl = "\n".join(
        [
            "| Role | Text | Answer |",
            "|:--|:--|:--|",
            f"| 👤 **Alternate** | {alt_prompt} |  |",
            f"| ↳ 🔍 J++ span contrast | «{alt_top6}» |  |",
            f"| 🤖 **Baseline** | ↳ `<think>` {fmt_think(alt['baseline_think'])} | **{format_answer_cell(alt['baseline_answer'])}** |",
        ]
    )

    return (
        f"{headline_tbl}\n\n"
        f"<details>\n<summary>Evidence: J++ readout, baseline reasoning, every method, alternate prompt</summary>\n\n"
        f"{main_tbl}\n\n"
        f"**Alternate prompt (no edit)**\n\n"
        f"{alt_tbl}\n\n"
        f"</details>"
    )
