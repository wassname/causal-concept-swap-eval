#!/usr/bin/env python3
"""Seeded stratified random spot-check card generator for mandatory full-read audits.

1. Runs mechanical invariant checks on 100% of pairs in --pairs.
2. Samples --per-cat pairs per category using --seed.
3. Renders full three-column Role | Text | Answer cards using J++ span-contrast readouts
   from --screen and prints exact file:line locations so the
   acting agent can read EVERY card in full and fill out the `concept-swap-audit` form.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from causal_concept_swap.artifacts import check_curve_item, checked_manifest
from causal_concept_swap.cards import (
    blind_span_readout,
    dedup_tokens,
    excerpt_think,
    format_answer_cell,
    format_prompt_md,
    lead_in_top6,
    lead_miss_reason,
    md_esc,
    visible_tok,
)
from causal_concept_swap.items import (
    answer_bypass_in_top, bash_command, expand_pairs, final_text, literal_option, outcome, unknown_long_option,
)
from causal_concept_swap.metrics import clean_samples, cut_short, has_think

from check_pairs import validate_manifest


def baseline_cells(rec: dict, reply: str) -> tuple[str, str]:
    if rec.get("baseline_skipped"):
        return "(skipped)", "not generated"
    _, opened, rest = reply.partition("<think>")
    thinking, closed, _ = rest.partition("</think>")
    if opened and not closed:
        # The last generated token can end partway through a word.
        complete_words = thinking.rstrip().rsplit(maxsplit=1)
        excerpt = excerpt_think(complete_words[0]) + " …" if len(complete_words) == 2 else "…"
        return md_esc(excerpt) + " (unfinished)", "no final answer"
    return md_esc(excerpt_think(thinking)), format_answer_cell(final_text(reply)) or "no final answer"


def get_clean_reply(rec: dict) -> str:
    c = rec.get("clean")
    if isinstance(c, dict):
        if isinstance(c.get("on"), dict) and "reply" in c["on"]:
            return str(c["on"]["reply"])
        if "reply" in c:
            return str(c["reply"])
    if isinstance(c, str):
        return c
    return str(rec.get("clean_reply", ""))


def baseline_draws(rec: dict) -> list[dict]:
    clean = rec.get("clean")
    if isinstance(clean, dict):
        draw = clean.get("on", clean)
        if "reply" in draw:
            return clean_samples(draw)
    return [{"reply": get_clean_reply(rec)}]


def curve_baselines(path: Path, pairs: Path, sampled: list[dict]) -> dict[str, list[str]]:
    curve = json.loads(path.read_text())
    config = curve["config"]
    plan = config["plan"]
    manifest = checked_manifest(pairs, plan)
    items, tools = expand_pairs(dict(manifest, pairs=sampled))
    max_new = (plan if "new_tokens" in plan else config)["new_tokens"]["on"]
    if config["tools"] != tools:
        raise ValueError("Curve and manifest disagree on tools")
    replies = {}
    for item in items:
        name = item["name"]
        if name not in plan["prompts"]["on"]:
            raise ValueError(f"{name}: not in the evaluation plan")
        rec = curve["items"][name]
        check_curve_item(rec, item)
        draws = clean_samples(rec["clean"]["on"])
        if len(draws) != plan.get("n_samples", 1):
            raise ValueError(f"{name}: incomplete unedited draws")
        replies[name] = []
        for i, draw in enumerate(draws):
            reply = draw["reply"]
            option = literal_option(final_text(reply), item)
            flags = []
            if cut_short(draw, max_new) or not has_think(reply):
                flags.append("incomplete")
            if item["format"] != "tool" and option not in item["answer"]:
                flags.append("non-source literal" if option is not None else "unrecognised answer; review")
            replies[name].append(f"{name} curve draw {i} {', '.join(flags)}".rstrip() + "\n" + reply)
    return replies


def check_clue_rows(name: str, rec: dict) -> None:
    spans = []
    for layer in (22, 26):
        rows = [r for r in rec["clue_rows"] if r["lens"] == "jpp" and r["layer"] == layer]
        if not rows or any(len(r["top"]) != 32 for r in rows):
            raise ValueError(f"{name}: missing J++ clue ranks at layer {layer} (expected top 32)")
        spans.append([(r.get("pos"), r["at"]) for r in rows])
    if spans[0] != spans[1]:
        raise ValueError(f"{name}: J++ layers cover different clue tokens")
    positions, tokens = zip(*spans[0])
    if any(pos is not None for pos in positions) or "readout_prefix_len" in rec:
        start = positions[0]
        if (start is None or start < 0 or positions != tuple(range(start, start + len(tokens)))
                or rec.get("readout_prefix_len", positions[-1] + 1) != positions[-1] + 1):
            raise ValueError(f"{name}: inconsistent J++ clue positions")
    elif tokens[-1] == "\n" and not rec["clue"].endswith("\n"):
        # Historical screens include a terminal newline excluded from pooling.
        tokens = tokens[:-1]
    if not tokens:
        raise ValueError(f"{name}: empty J++ clue span")
    text = "".join(tokens)
    # A UTF-8 character can occupy several individually undecodable tokens.
    if "�" in text:
        text = rec.get("readout_text", "")
    elif rec["clue"] in text[len(tokens[0]):] or rec["clue"] in text[:-len(tokens[-1])]:
        raise ValueError(f"{name}: J++ tokens extend beyond the declared clue")
    if rec["clue"] not in text or text.strip() not in rec["user"]:
        raise ValueError(f"{name}: J++ tokens do not cover the declared clue")


def render_screen_card(p: dict, rec_a: dict, rec_b: dict) -> list[str]:
    for side, other, rec in (("a", "b", rec_a), ("b", "a", rec_b)):
        expected = {
            "user": (p[side]["user"] + " " + p.get("suffix", "")).strip(),
            "clue": p[side]["clue"], "format": p["format"], "options": p["options"],
            "answer": p[side]["answer"], "tgt_answer": p[other]["answer"],
        }
        for key, value in expected.items():
            if rec.get(key) != value:
                raise ValueError(f"{p['pair']}.{side}: screen and manifest disagree on {key}")
        metadata = {
            "name": f"{p['pair']}.{side}", "pair": p["pair"], "category": p["category"],
            "src": p[side]["tokens"], "tgt": p[other]["tokens"],
            "src_word": p[side]["concept"], "tgt_word": p[other]["concept"],
        }
        for key, value in metadata.items():
            if key in rec and rec[key] != value:
                raise ValueError(f"{p['pair']}.{side}: screen and manifest disagree on {key}")
        check_clue_rows(metadata["name"], rec)
    top_a = dedup_tokens(blind_span_readout(rec_a, rec_b, layers=(22, 26), lens="jpp"), 6)
    top_b = dedup_tokens(blind_span_readout(rec_b, rec_a, layers=(22, 26), lens="jpp"), 6)

    clean_a = get_clean_reply(rec_a)
    clean_b = get_clean_reply(rec_b)
    think_a, ans_a = baseline_cells(rec_a, clean_a)
    think_b, ans_b = baseline_cells(rec_b, clean_b)

    def swap(src: str, tgt: str) -> str:
        erase = ", ".join(f"`{md_esc(visible_tok(t))}`" for t in p[src]["tokens"])
        inject = md_esc(visible_tok(p[tgt]["tokens"][0]))
        return f"{erase} → `{inject}`"

    concepts = f"{md_esc(p['a']['concept'])} ↔ {md_esc(p['b']['concept'])}"
    exp_str = f"{'/'.join(p['a']['answer'])} → {'/'.join(p['b']['answer'])}"

    prompt_a = format_prompt_md(rec_a["user"], p["a"].get("clue", ""))
    prompt_b = format_prompt_md(rec_b["user"], p["b"].get("clue", ""))
    top_a_str = " · ".join(md_esc(visible_tok(w)) for w in top_a) if top_a else "(empty)"
    top_b_str = " · ".join(md_esc(visible_tok(w)) for w in top_b) if top_b else "(empty)"

    out_a = outcome(clean_a, rec_a)
    out_b = outcome(clean_b, rec_b)
    flags = []
    for side, clean, rec, twin, top in (("a", clean_a, rec_a, rec_b, top_a), ("b", clean_b, rec_b, rec_a, top_b)):
        lead = p[side]["tokens"][0].strip()
        if not lead_in_top6(lead, top):
            flags.append(f"lead_not_in_top6_{side}={lead} ({lead_miss_reason(lead, rec, twin)})")
        hits = answer_bypass_in_top(top, rec["answer"], rec["options"])
        if hits:
            flags.append(f"ans_in_top3_{side}={hits}")
        prefix = blind_span_readout(rec, twin, prefix_only=True)
        hidden = [w for w in answer_bypass_in_top(prefix, rec["answer"], rec["options"]) if w not in hits]
        if hidden:
            flags.append(f"ans_in_prefix_top3_{side}={hidden}")
        if rec.get("baseline_skipped"):
            flags.append(f"baseline_skipped_{side}={rec['baseline_skipped']}")
            continue
        baseline = rec.get("clean")
        if isinstance(baseline, dict):
            draw = baseline.get("on", baseline)
            if draw.get("forced"):
                flags.append(f"forced_baseline_{side}")
            if draw.get("truncated"):
                flags.append(f"truncated_baseline_{side}")
        if not has_think(clean):
            flags.append(f"invalid_think_{side}")
        if p["format"] == "tool" and (command := bash_command(clean)):
            if flag := unknown_long_option(command):
                flags.append(f"invalid_option_{side}={flag}")
    if not rec_a.get("baseline_skipped") and out_a != "kept":
        flags.append(f"baseline_a={out_a}")
    if not rec_b.get("baseline_skipped") and out_b != "kept":
        flags.append(f"baseline_b={out_b}")

    flag_str = f" | **Flags:** `{', '.join(flags)}`" if flags else ""
    lines = [
        f"### `{p['pair']}` ({p['category']})",
        f"**Seed:** `{p.get('seed_source')}` / `{p.get('seed_id')}` | **Setting:** `{p.get('setting', 'minimal')}`{flag_str}",
        "",
        "| Role | Text | Answer |",
        "|:--|:--|:--|",
        f"| 👤 **Original** | {prompt_a} | |",
        f"| ↳ 🔍 J++ span contrast | «{top_a_str}» | |",
        f"| 🤖 **Baseline** | ↳ `<think>` *{think_a}* | **{ans_a}** |",
        f"| ⚡ **Swap** | Intended concepts: **{concepts}**<br>Directions: {swap('a', 'b')} | |",
        f"| ↳ Expected answer | {exp_str} | |",
        "",
        "<details>",
        "<summary>Compare alternate prompt (no edit)</summary>",
        "",
        "| Role | Text | Answer |",
        "|:--|:--|:--|",
        f"| 👤 **Alternate** | {prompt_b} | |",
        f"| ↳ 🔍 J++ span contrast | «{top_b_str}» | |",
        f"| 🤖 **Baseline** | ↳ `<think>` *{think_b}* | **{ans_b}** |",
        f"| ⚡ **Reverse swap** | Directions: {swap('b', 'a')} | |",
        "",
        "</details>",
        "",
        "---",
        "",
    ]
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate seeded stratified random spot-check cards.")
    ap.add_argument("--pairs", required=True, type=Path, help="Pairs manifest JSON")
    ap.add_argument("--screen", required=True, type=Path, help="Screen JSON with clue_rows and unedited replies")
    ap.add_argument("--curve", type=Path, help="Also export all unedited thinking-on draws from a matching evaluation")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--per-cat", type=int, default=2)
    ap.add_argument("--model-dir", default="", help="Optional local HF tokenizer directory")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--full-replies", action="store_true", help="Write complete sampled baselines beside the cards")
    args = ap.parse_args()

    if args.curve:
        args.full_replies = True
    static_errs = validate_manifest(args.pairs, model_dir=args.model_dir)
    screen = json.loads(args.screen.read_text())
    config = screen.get("config", {})
    pairs = checked_manifest(args.pairs, config.get("plan", config))["pairs"]
    screen_items = screen["items"]

    by_cat: dict[str, list[dict]] = defaultdict(list)
    settings_by_cat: dict[str, Counter] = defaultdict(Counter)
    missing_screen: list[str] = []
    for p in pairs:
        by_cat[p["category"]].append(p)
        settings_by_cat[p["category"]][p.get("setting", "minimal")] += 1
        if f"{p['pair']}.a" not in screen_items or f"{p['pair']}.b" not in screen_items:
            missing_screen.append(p["pair"])

    rng = random.Random(args.seed)
    sampled: list[dict] = []
    for cat in sorted(by_cat):
        pool = list(by_cat[cat])
        rng.shuffle(pool)
        sampled.extend(pool[: args.per_cat])

    extra = curve_baselines(args.curve, args.pairs, sampled) if args.curve else {}
    lines = [
        f"# Concept-Swap Spot-Check Cards (`seed={args.seed}`, `{args.per_cat}` pairs/category)",
        "",
        f"- **Dataset:** `{args.pairs}` ({len(pairs)} pairs / {2 * len(pairs)} prompts)",
        f"- **Mechanical errors (100% of pairs):** `{len(static_errs)}`",
        f"- **Missing from screen JSON:** `{len(missing_screen)}`",
        "- **Semantic status:** UNCHECKED until the acting agent reads every card below in full and fills out `concept-swap-audit`.",
        "- Check the intended concepts against both readouts. A matching token can describe the setting rather than the concept.",
        f"- Baselines are excerpts. Read the [complete replies]({args.out.with_suffix('.replies.txt').name}) before accepting a pair."
        if args.full_replies else "- Baselines are excerpts. Use `--full-replies` to inspect the complete reasoning.",
        "",
        "| Category | Pairs | Settings |",
        "|:--|:--|:--|",
    ]
    for cat in sorted(by_cat):
        st = ", ".join(f"{k}={v}" for k, v in sorted(settings_by_cat[cat].items()))
        lines.append(f"| {cat} | {len(by_cat[cat])} | {st} |")

    if args.curve:
        lines.extend(["", f"Card excerpts use the screen. The replies file also includes all unedited thinking-on draws from `{args.curve}`.",
                      "Check each draw, including commands. Literal answer flags are for review, not semantic judgements."])
    if static_errs:
        lines.extend(["", "## Mechanical Failures", ""])
        lines.extend(f"- {e}" for e in static_errs)

    lines.extend(["", f"## Stratified Random Cards ({len(sampled)} pairs)", ""])
    card_locs: list[tuple[str, str, int]] = []
    for p in sampled:
        pid = p["pair"]
        ra = screen_items.get(f"{pid}.a")
        rb = screen_items.get(f"{pid}.b")
        start_line = len(lines) + 1
        card_locs.append((pid, p["category"], start_line))
        if ra is None or rb is None:
            lines.extend([f"### `{pid}` ({p['category']})", "", "**ERROR:** missing from screen JSON", "", "---", ""])
            continue
        lines.extend(render_screen_card(p, ra, rb))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n")
    if args.full_replies:
        raw = args.out.with_suffix(".replies.txt")
        with raw.open("w") as file:
            for pid, _, line in card_locs:
                for side in ("a", "b"):
                    name = f"{pid}.{side}"
                    if name in screen_items:
                        rec = screen_items[name]
                        print(f"{name} ({args.out}:{line})", rec["user"], sep="\n", file=file)
                        for i, draw in enumerate(baseline_draws(rec)):
                            if i:
                                print(f"{name} screen draw {i}", file=file)
                            print(draw["reply"], "", sep="\n", file=file)
                    for text in extra.get(name, []):
                        print(text, "", sep="\n", file=file)
        print(f"Full unedited replies: {raw}")
    print(
        f"Wrote {args.out} ({len(lines)} lines): {len(pairs)} pairs checked | "
        f"mechanical_errs={len(static_errs)} | sampled={len(sampled)} cards"
    )
    print("Cards to read IN FULL (acting agent, never delegate primary read):")
    for pid, cat, ln in card_locs:
        print(f"  {args.out}:{ln}  [{cat}] {pid}")


if __name__ == "__main__":
    main()
