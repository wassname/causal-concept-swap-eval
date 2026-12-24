"""Summarize and audit a v2 (or unchanged-answer) hidden-concept swap run (no GPU).

Require a positive coherence judgement, not merely the absence of an incoherent one. Includes:
  - floor/ceiling discrimination diagnostics per category (all-4 pass vs all-4 fail vs discriminating)
  - setting breakdown (minimal vs realistic_context vs first_person)
  - unchanged-answer selectivity retention (retained vs spurious flip vs damaged)
  - automated ml-debug-logging SHOULD / TODO validate / FIXME summary

Usage:
  PYTHONPATH=. .venv/bin/python scripts/03_report.py \
      outputs/curve_v2_unch_t07.json \
      --pairs data/selectivity_pairs.json \
      --out outputs/selectivity_report.md --unchanged
-- AGY/Gemini 4 Neon
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from causal_concept_swap.artifacts import (
    check_curve_item,
    checked_manifest,
    command_reviews,
    label_digest,
    review_key,
)
from causal_concept_swap.coherence import checked_rating
from causal_concept_swap.items import (
    CONTROL_SOURCES,
    CONTROL_TARGET,
    control_answer_overlap,
    expand_pairs,
)
from causal_concept_swap.metrics import (
    CONTROLS,
    clean_draws,
    cut_short,
    has_think,
    majority_swaps,
    pair_bootstrap_ci,
    score_draw,
    scored_answer,
    supported_swap,
)

LENS_LABELS = {
    "jlens": "J-lens (prior)",
    "jpp": "J++ (prior)",
    "resid_pooled": "Residual R-lens (ablation)",
    "wide_pooled": "Pre-proj. R-lens (ours)",
    "rlens_tangang": "R-lens final-target (Tang 2026)",
    "rlens_penult": "R-lens penult. RelP (stdlogits/Brauer)",
    "slens": "S-lens / K-lens (Vogel/stdlogits)",
    "slens_polar": "S-lens polar (stdlogits §29)",
    "uc_jlens": "Unembed-centered J-lens (Second Look)",
    "uc_jpp": "Unembed-centered J++ (Second Look)",
    "gain_uc_jlens": "Gain-folded centered J-lens (Briggs/Wu)",
    "gain_uc_jpp": "Gain-folded centered J++ (Briggs/Wu)",
    "ctrl_jlens": "Ridge-ctrl J-lens (LexFrame)",
    "ctrl_jpp": "Ridge-ctrl J++ (LexFrame)",
    "id_sub_jlens": "Identity-sub J-lens (Sessford)",
    "shrink_jlens": "Shrinkage J+λI (willkn)",
    "centered_jlens": "Centered J-lens (Fields Inst.)",
    "centered_jpp": "Centered J++ (Fields Inst.)",
    "centered_rlens": "Centered R-lens (Fields Inst.)",
    "centered_resid_pooled": "Centered Residual R-lens (Fields Inst.)",
    "jpp__sign_guarded": "J++ sign-guarded (Wang & Reid)",
    "jpp__pos_sign_guarded": "J++ pos-sign-guarded (multi-layer safe)",
    "gain_uc_jpp__pos_sign_guarded": "Gain-folded centered J++ pos-sign-guarded",
    "centered_resid_pooled__pos_sign_guarded": "Centered Residual R-lens pos-sign-guarded",
    "rlens_tangang__pos_sign_guarded": "R-lens final-target pos-sign-guarded",
    "slens_polar__pos_sign_guarded": "S-lens polar pos-sign-guarded",
    "wide_pooled__sign_guarded": "Pre-proj. R-lens sign-guarded (Wang & Reid)",
    "jlens__sign_guarded": "J-lens sign-guarded (Wang & Reid)",
    "jpp__microlens_swap": "J++ MicroLens swap (Zahedi et al.)",
    "omega_jlens_pi": "ω-J-lens ω=π (Ostrow et al.)",
    "omega_jlens_pi2": "ω-J-lens ω=π/2 (Ostrow et al.)",
    "omega_jlens_pi4": "ω-J-lens ω=π/4 (Ostrow et al.)",
    "j_fast": "J-fast lag-0 (Yan et al.)",
    "j_slow": "J-slow future-only (Yan et al.)",
    "mv_total": "KV-Value M_V total (v_proj)",
    "mv_total__pos_sign_guarded": "KV-Value M_V total pos-sg (v_proj)",
    "mv_prefix_slow": "KV-Value M_V prefix-slow (v_proj)",
    "mv_prefix_slow__pos_sign_guarded": "KV-Value M_V prefix-slow pos-sg (v_proj)",
    "mk_prefix_slow": "KV-Key M_K prefix-slow (k_proj)",
    "mk_prefix_slow__pos_sign_guarded": "KV-Key M_K prefix-slow pos-sg (k_proj)",
    "polar_mv_total__pos_sign_guarded": "Whitened Polar M_V total pos-sg (v_proj)",
    "ctrl_mv_total__pos_sign_guarded": "Whitened Ridge M_V total pos-sg (v_proj)",
    "polar_mv_prefix_slow__pos_sign_guarded": "Whitened Polar M_V prefix-slow pos-sg (v_proj)",
    "ctrl_mv_prefix_slow__pos_sign_guarded": "Whitened Ridge M_V prefix-slow pos-sg (v_proj)",
    "ctrl_mk_prefix_slow__pos_sign_guarded": "Whitened Ridge M_K prefix-slow pos-sg (k_proj)",
}


def fmt_pct(x: float, ci: tuple[float, float] | None = None) -> str:
    if ci is None:
        return f"{100.0 * x:.1f}%"
    return f"{100.0 * x:.1f}% ({100.0 * ci[0]:.1f}–{100.0 * ci[1]:.1f}%)"


def damage_comparison(first: float, second: float) -> str:
    gap = 100 * (first - second)
    text = f"Damage: {fmt_pct(first)} vs {fmt_pct(second)} ({gap:+.1f} pp)."
    if round(abs(gap), 10) > 2:
        text += " **Damage differs by more than 2 points.** Check the lower-damage method at a higher dose before comparing."
    return text


def main() -> None:
    ap = argparse.ArgumentParser(description="Summarize and audit a v2 unseen-concept swap run.")
    ap.add_argument("curve_json", help="Path to curve_<tag>.json")
    ap.add_argument("--pairs", required=True, help="Manifest JSON (for setting/pair metadata)")
    ap.add_argument("--out", required=True, help="Output Markdown report path")
    ap.add_argument("--unchanged", action="store_true", help="Report unchanged-answer selectivity metrics")
    ap.add_argument("--mode", default="on", help="Thinking mode (default: on)")
    tools = ap.add_mutually_exclusive_group()
    tools.add_argument("--tool-review", type=Path, help="Completed request/command review JSON")
    tools.add_argument("--provisional-tools", action="store_true", help="Explore using Jev alone for tool completion")
    args = ap.parse_args()

    curve_path = Path(args.curve_json)
    labels_path = curve_path.with_suffix(".labels.json")
    jev_path = curve_path.with_suffix(".jev.json")
    assert curve_path.exists(), f"Missing {curve_path}"
    assert labels_path.exists(), f"Missing {labels_path} (run scripts/02_label_jev.py first)"
    assert jev_path.exists(), f"Missing {jev_path} (run scripts/06_judge_coherence.py --every first)"

    d = json.loads(curve_path.read_text())
    labs_raw = json.loads(labels_path.read_text())
    jev = json.loads(jev_path.read_text())
    plan = d["config"]["plan"]
    expected, tools = expand_pairs(checked_manifest(Path(args.pairs), plan))
    if "tools" in d["config"] and d["config"]["tools"] != tools:
        raise ValueError("Curve and manifest disagree on tools")
    manifest = {it["name"]: it for it in expected}
    if len(manifest) != len(expected):
        raise ValueError("Duplicate pair ID in manifest")

    items = d["items"]
    mode = args.mode
    max_new = plan["new_tokens"][mode] if "new_tokens" in plan else d["config"]["new_tokens"][mode]
    lenses = list(plan["lenses"])
    n_samples = int(plan.get("n_samples", 1))
    names = plan["prompts"][mode]
    if not names or len(names) != len(set(names)):
        raise ValueError("Expected distinct planned prompts")
    if n_samples < 1:
        raise ValueError("Expected at least one draw")
    pair_of = {n: items[n]["pair"] for n in names}
    for n in names:
        if manifest[n]["unchanged"] != args.unchanged:
            raise ValueError(f"{n}: --unchanged must match the supplied pair manifest")
        check_curve_item(items[n], manifest[n])

        if items[n]["edits"]:
            twin = n[:-1] + {"a": "b", "b": "a"}[n[-1]]
            if items[twin]["user"] != manifest[twin]["user"]:
                raise ValueError(f"{twin}: curve and manifest disagree on user")
            items[n]["alternate_user"] = items[twin]["user"]

    reviews = command_reviews(args.tool_review) if args.tool_review else {}
    pending = set()

    def checked(it: dict, key: str, reply: str) -> dict:
        label = labs_raw[key]
        if label.get("input_sha256") != label_digest(key, it, reply):
            raise ValueError(f"Stale label for {key}; rerun 02_label_jev.py")
        return label

    def answer_for(it: dict, rep: str, label: dict, *, baseline: bool = False) -> str:
        key = review_key(it, rep, label["label"], baseline=baseline)
        if key is not None and key not in reviews and not args.provisional_tools:
            pending.add(key)
        return scored_answer(it, rep, label, baseline=baseline, reviewed=reviews.get(key))

    # Evaluate every (lens, alpha, name, sample)
    # records[(lens, alpha)][name] = list of dicts (length n_samples)
    records: dict[tuple[str, float], dict[str, list[dict]]] = {}
    clean_stats = {"ok": 0, "damaged": 0, "total": 0}
    baseline_ok = {}
    for n in names:
        it = items[n]
        draws = list(clean_draws(it, mode))
        if len(draws) != n_samples:
            raise ValueError(f"{n}: expected {n_samples} clean draws, got {len(draws)}")
        clean = it["clean"][mode]
        for s, (key, rep) in enumerate(draws):
            answer = answer_for(it, rep, checked(it, key, rep), baseline=True)
            interrupted = cut_short(clean.get("samples", [clean])[s], max_new)
            score = score_draw(rep, answer, checked_rating(jev, it, rep)["jev_coherence"], [], require_think=mode == "on", interrupted=interrupted)
            baseline_ok[n, s] = score["retained"]
            clean_stats["total"] += 1
            clean_stats["damaged"] += score["damaged"]
            clean_stats["ok"] += score["retained"]

    for lens in lenses:
        alphas = [float(a) for a in plan["alphas"][mode][lens]]
        for a in alphas:
            astr = str(a)
            per_item: dict[str, list[dict]] = {}
            for n in names:
                it = items[n]
                s_rows = []
                for s in range(n_samples):
                    lkey = f"{lens}:s{s}" if n_samples > 1 else lens
                    ed = it["edits"][mode][lkey]
                    er = ed["edit"][astr]
                    rep = er["reply"]
                    prefix = f"{n}|{mode}|{lkey}"
                    label = checked(it, f"{prefix}|edit|{astr}", rep)
                    lab = answer_for(it, rep, label)
                    controls = []
                    unresolved = False
                    active_controls = [c for c in CONTROLS if c in plan.get("methods", CONTROLS)]
                    if not args.unchanged:
                        for c in active_controls:
                            draw = ed[c][astr]
                            if draw.get("not_applicable"):
                                continue
                            if draw.get("skipped_lazy"):
                                if lab == "target":
                                    raise ValueError(f"Skipped control on target: {prefix}|{c}|{astr}")
                                unresolved = True
                                continue
                            ctrl = checked(it, f"{prefix}|{c}|{astr}", draw["reply"])["label"]
                            if ctrl not in ("kept", "target", "other", "unclear"):
                                raise ValueError(f"Invalid label for generated control: {prefix}|{c}|{astr}")
                            unresolved |= cut_short(draw, max_new) or ctrl == "unclear"
                            controls.append(ctrl)
                    judgement = checked_rating(jev, it, rep)
                    interrupted = cut_short(er, max_new)
                    score = score_draw(rep, lab, judgement["jev_coherence"], controls, require_think=mode == "on", interrupted=interrupted)
                    jev_lvl = float(judgement["jev_level"])
                    coh_w = max(0.0, min(1.0, (jev_lvl - 1.0) / 3.0))
                    if interrupted or (mode == "on" and not has_think(rep)) or lab != label["label"]:
                        coh_w = 0.0
                    supported = supported_swap(score, label)
                    cpt_p = label["concept_p"]["target"] if label["concept_p"] else 0.0
                    ans_p = sum(label["answer_p"].get(k, 0.0) for k in it["tgt_answer"]) if label["answer_p"] else 0.0
                    graded_max = (not score["ctrl_hit"]) * coh_w * (0.5 * ans_p + 0.5 * cpt_p)
                    s_rows.append(
                        {
                            **score,
                            "target_answer": lab == "target",
                            "failed_task": label["label"] == "target" and lab != "target",
                            "supported": supported,
                            "from_correct": score["pass"] and baseline_ok[n, s],
                            "uncertain": judgement["jev_coherence"] == "unclear",
                            "forced": er.get("forced", False),
                            "concept_target": score["pass"] and label["concept"] == "target",
                            "concept_shift": coh_w * cpt_p,
                            "graded_max": graded_max,
                            "unresolved_controls": unresolved,
                            "clear_controls": score["pass"] and not unresolved,
                            "coh_score": jev_lvl / 4.0,
                            "kl_first": float(er.get("kl_first", 0.0)),
                            "n_tokens": er["n_tokens"],
                        }
                    )
                per_item[n] = s_rows
            records[(lens, a)] = per_item

    if pending:
        template = curve_path.with_suffix(".pending-tools.json")
        rows = [{"request": req, "command": cmd, "complete": None} for req, cmd in sorted(pending)]
        contents = json.dumps(rows, ensure_ascii=False, indent=2) + "\n"
        if template.exists() and template.read_text() != contents:
            raise ValueError(f"Move the previous template {template} before collecting pending reviews")
        template.write_text(contents)
        raise ValueError(f"Review {len(rows)} commands in {template}; save a copy and pass --tool-review")

    lines = [
        f"# {'Unchanged-Answer Selectivity' if args.unchanged else 'Concept swap'} Report (`{curve_path.stem}`)",
        "",
        "**Provisional: tool completion judged by Jev alone.**" if args.provisional_tools else (
            f"Tool completion reviewed using `{args.tool_review.name}`." if args.tool_review else ""
        ),
        "",
        f"- **Items:** {len(names)} directional prompts ({len(set(pair_of.values()))} pairs), `mode={mode}`, `n_samples={n_samples}` ({len(names)*n_samples} rollouts per dose)",
        "- **Damage:** token limit reached (including forced endings), unclear answer, missing required thinking block, or Jev coherence other than `coherent`.",
        f"- **Clean baseline (unedited):** {clean_stats['ok']}/{clean_stats['total']} ({100*clean_stats['ok']/max(1,clean_stats['total']):.1f}%) source-correct & intact; {clean_stats['damaged']}/{clean_stats['total']} ({100*clean_stats['damaged']/max(1,clean_stats['total']):.1f}%) damaged",
        "",
    ]

    if not args.unchanged and "control_tokens" in d["config"]:
        ct = d["config"]["control_tokens"]
        if ct == {"target": "wrong_axis", "sources": ["ortho_random"]}:
            lines += ["Controls: matched wrong-axis vector (`ctrl_table`) and orthogonal random vector (`ctrl_random`).", ""]
        elif ct != {"target": CONTROL_TARGET, "sources": list(CONTROL_SOURCES)}:
            raise ValueError("Curve and scorer disagree on control tokens")
        else:
            hits = {n: items[n]["prompt_control_hits"][mode] for n in names}
            matches = [f"`{n}`: {', '.join(t.strip() for t in tokens)}" for n, tokens in hits.items() if tokens]
            lines += [f"Control tokens in rendered prompts: {len(matches)}/{len(names)}. This checks token identity, not a causal effect.", ""]
            if matches:
                lines += ["; ".join(matches), ""]
    elif not args.unchanged:
        lines += ["Control tokens in rendered prompts: not recorded in this curve.", ""]
    overlaps = sorted({manifest[n]["pair"] for n in names if control_answer_overlap(manifest[n])})
    if overlaps or plan.get("historical_inputs"):
        lines += ["**Historical inputs: possible control overlap or invalid clue spans.**", ""]
    if overlaps:
        lines += ["Control direction in answer options: " + ", ".join(overlaps), ""]

    # 1. Full dose table
    if args.unchanged:
        lines += [
            "## Dose Sweep (Selectivity: Answer Should Stay Unchanged)",
            "",
            "| Lens | α | Retained ↑ (95% pair CI) | Spurious flip ↓ | Damaged ↓ | Forced cut ↓ | Mean KL₁ |",
            "|:--|--:|--:|--:|--:|--:|--:|",
        ]
    else:
        lines += [
            "## Dose Sweep (Swap Checks vs Damage)",
            "",
            "A strict pass means the reply gave the alternate answer, was coherent with the required thinking block, and no control was labelled as giving that answer. This alone does not establish that all three controls finished with clear answers. See the counts below.",
            "",
            "| Lens | α | Strict pass ↑ (95% pair CI) | Intact target | Rejected by control ↓ | Damaged ↓ | Forced cut ↓ | Uses new concept | Mean KL₁ |",
            "|:--|--:|--:|--:|--:|--:|--:|--:|--:|",
        ]

    best_under_20: dict[str, float | None] = {}
    best_under_10: dict[str, float | None] = {}
    dose_metrics: dict[tuple[str, float], dict] = {}

    for lens in lenses:
        alphas = [float(a) for a in plan["alphas"][mode][lens]]
        cand_20, cand_10 = [], []
        for a in alphas:
            per_item = records[(lens, a)]
            pass_m, pass_lo, pass_hi = pair_bootstrap_ci(
                {n: [float(r["pass"]) for r in rs] for n, rs in per_item.items()}, pair_of
            )
            ret_m, ret_lo, ret_hi = pair_bootstrap_ci(
                {n: [float(r["retained"]) for r in rs] for n, rs in per_item.items()}, pair_of
            )
            all_r = [r for rs in per_item.values() for r in rs]
            tot = max(1, len(all_r))
            dmg = sum(r["damaged"] for r in all_r) / tot
            raw_t = sum(r["raw_target"] for r in all_r) / tot
            rejected = sum(r["ctrl_rejected"] for r in all_r) / tot
            hit = sum(r["ctrl_hit"] for r in all_r) / tot
            possible_hit = sum(r["ctrl_hit"] or r["unresolved_controls"] for r in all_r) / tot
            forced = sum(r["forced"] for r in all_r) / tot
            sp_flip = sum(r["spurious_flip"] for r in all_r) / tot
            kl1 = sum(r["kl_first"] for r in all_r) / tot
            mean_tok = sum(r["n_tokens"] for r in all_r) / tot
            coh_m = sum(r["coh_score"] for r in all_r) / tot
            cpt_m, cpt_lo, cpt_hi = pair_bootstrap_ci(
                {n: [float(r["concept_shift"]) for r in rs] for n, rs in per_item.items()}, pair_of
            )
            if any(r["unresolved_controls"] for r in all_r):
                lower = sum(r["graded_max"] for r in all_r if not r["unresolved_controls"]) / tot
                upper = sum(r["graded_max"] for r in all_r) / tot
                graded = f"{fmt_pct(lower)}–{fmt_pct(upper)} (bounds)"
            else:
                mean, lo, hi = pair_bootstrap_ci(
                    {n: [r["graded_max"] for r in rs] for n, rs in per_item.items()}, pair_of
                )
                graded = fmt_pct(mean, (lo, hi))
            passes_n = sum(r["pass"] for r in all_r)
            conc_n = sum(r["concept_target"] for r in all_r)
            dose_metrics[(lens, a)] = {
                "pass": pass_m, "pass_ci": (pass_lo, pass_hi),
                "retained": ret_m, "retained_ci": (ret_lo, ret_hi),
                "damaged": dmg, "raw_target": raw_t, "ctrl_hit": hit, "possible_hit": possible_hit,
                "forced": forced, "spurious_flip": sp_flip, "kl_first": kl1,
                "concept_shift": cpt_m, "concept_shift_ci": (cpt_lo, cpt_hi),
                "graded_cell": graded,
                "coh_score": coh_m, "mean_tok": mean_tok,
            }
            if dmg <= 0.20:
                cand_20.append((pass_m, -a, a))
            if dmg <= 0.10:
                cand_10.append((pass_m, -a, a))
            lbl = LENS_LABELS.get(lens, lens)
            if args.unchanged:
                lines.append(
                    f"| {lbl} | {a:.4g} | {fmt_pct(ret_m, (ret_lo, ret_hi))} | {fmt_pct(sp_flip)} | {fmt_pct(dmg)} | {fmt_pct(forced)} | {kl1:.3f} |"
                )
            else:
                conc_s = f"{conc_n}/{passes_n} ({100*conc_n/passes_n:.0f}%)" if passes_n else "0/0"
                lines.append(
                    f"| {lbl} | {a:.4g} | {fmt_pct(pass_m, (pass_lo, pass_hi))} | {fmt_pct(raw_t)} | {fmt_pct(rejected)} | {fmt_pct(dmg)} | {fmt_pct(forced)} | {conc_s} | {kl1:.3f} |"
                )
        best_under_20[lens] = max(cand_20)[2] if cand_20 else None
        best_under_10[lens] = max(cand_10)[2] if cand_10 else None

    if not args.unchanged:
        lines += [
            "",
            "## Which checks remove target answers?",
            "",
            "The two columns after strict pass are separate subsets of those passes. ‘Three clear controls’ excludes forced endings, token limits and unclear control answers. ‘Correct before edit’ checks the same draw index, not necessarily the same sampling seed. Unclear coherence counts all edits.",
            "",
            "| Lens | α | Target answer | Intact target | Strict pass | Three clear controls | Correct before edit | Unclear coherence |",
            "|:--|--:|--:|--:|--:|--:|--:|--:|",
        ]
        for (lens, a), per_item in records.items():
            fields = ("target_answer", "raw_target", "pass", "clear_controls", "from_correct", "uncertain")
            counts = [sum(row[k] for rows in per_item.values() for row in rows) for k in fields]
            lines.append(f"| {LENS_LABELS.get(lens, lens)} | {a:.4g} | " + " | ".join(map(str, counts)) + " |")

        lines += [
            "",
            "## Does the reasoning support the swap? (provisional Jev diagnostic)",
            "",
            "A supported swap is a strict pass where Jev also identifies the target concept and rates the reasoning as justifying the alternate answer without changing shared facts (≥ 0.5). This is a separate diagnostic, not proof of an internal substitution. Tool calls must satisfy the full request even for strict pass.",
            "",
            "| Lens | Supported / all draws | Strict passes lacking support | Target tool calls rejected | α |",
            "|:--|--:|--:|--:|--:|",
        ]
        for (lens, a), per_item in records.items():
            rows = [r for draws in per_item.values() for r in draws]
            supported_n = sum(r["supported"] for r in rows)
            unsupported = sum(r["pass"] for r in rows) - supported_n
            rejected = sum(r["failed_task"] for r in rows)
            lines.append(f"| {LENS_LABELS.get(lens, lens)} | {supported_n}/{len(rows)} | {unsupported} | {rejected} | {a:.4g} |")

        pairs = set(pair_of.values())
        if n_samples > 1 and len(names) == 2 * len(pairs):
            lines += [
                "",
                "## Do both directions work?",
                "",
                f"A direction needs at least {n_samples // 2 + 1}/{n_samples} strict passes. A pair needs both directions. This is descriptive, not a separate test of significance.",
                "",
                f"| Lens | Both directions / {len(pairs)} pairs | Passing directions / {len(names)} | α |",
                "|:--|--:|--:|--:|",
            ]
            for (lens, a), per_item in records.items():
                directions, both = majority_swaps(per_item, pair_of)
                lines.append(f"| {LENS_LABELS.get(lens, lens)} | {both} | {directions} | {a:.4g} |")

        lines += [
            "",
            "## Continuous Graded Jev Scores (Dev Metrics)",
            "",
            "Bounds assume every skipped, interrupted or unclear control would veto the grade, or none would. Observed target answers always veto. These are not confidence intervals. With complete, clear controls, parentheses give the 95% pair-bootstrap interval.",
            "",
            "| Lens | α | Graded swap ↑ | Concept shift ↑ (95% pair CI) | Coherence ↑ | Mean edit tok ↓ |",
            "|:--|--:|--:|--:|--:|--:|",
        ]
        for lens in lenses:
            for a in [float(x) for x in plan["alphas"][mode][lens]]:
                dm = dose_metrics[(lens, a)]
                lines.append(
                    f"| {LENS_LABELS.get(lens, lens)} | {a:.4g} | {dm['graded_cell']} | "
                    f"{fmt_pct(dm['concept_shift'], dm['concept_shift_ci'])} | {fmt_pct(dm['coh_score'])} | {dm['mean_tok']:.0f} |"
                )

        # 2. Best pass under 10% and 20% damage caps + paired wide_pooled vs jpp delta
        lines += [
            "",
            "## Best observed pass rates under each damage cap",
            "",
            (
                "A common cap does not match damage rates. These draws select the doses and estimate their scores. "
                "The intervals hold the selected doses fixed."
            ),
            "",
            "| Lens | Strict pass ↑ (95% pair CI) | Damage ↓ | Cap | α |",
            "|:--|--:|--:|--:|--:|",
        ]
        for cap, choices in ((10, best_under_10), (20, best_under_20)):
            def pass_rate(lens, choices=choices):
                a = choices[lens]
                return dose_metrics[lens, a]["pass"] if a is not None else -1

            for lens in sorted(lenses, key=pass_rate, reverse=True):
                a = choices[lens]
                name = LENS_LABELS.get(lens, lens)
                if a is None:
                    lines.append(f"| {name} | No qualifying dose | – | {cap}% | – |")
                    continue
                metrics = dose_metrics[lens, a]
                rate = fmt_pct(metrics["pass"], metrics["pass_ci"])
                lines.append(f"| {name} | {rate} | {fmt_pct(metrics['damaged'])} | {cap}% | {a} |")

        # Paired difference wide_pooled vs jpp at best <=20%
        if best_under_20.get("wide_pooled") is not None and best_under_20.get("jpp") is not None:
            aw, aj = best_under_20["wide_pooled"], best_under_20["jpp"]
            diff_per_item = {
                n: [
                    float(records[("wide_pooled", aw)][n][s]["pass"]) - float(records[("jpp", aj)][n][s]["pass"])
                    for s in range(n_samples)
                ]
                for n in names
            }
            dm, dlo, dhi = pair_bootstrap_ci(diff_per_item, pair_of)
            lines.append("")
            lines.append(
                f"**Paired Δ (Pre-proj. R-lens @ α={aw} minus J++ @ α={aj}):** "
                f"{100*dm:+.1f} pp (95% pair-bootstrap CI: {100*dlo:+.1f} to {100*dhi:+.1f} pp). "
                + damage_comparison(dose_metrics["wide_pooled", aw]["damaged"], dose_metrics["jpp", aj]["damaged"])
            )

        # 3. Category breakdown + floor/ceiling discrimination audit
        cats = sorted({items[n]["category"] for n in names})
        lines += [
            "",
            "## Category Breakdown & Floor/Ceiling Discrimination (at best α ≤ 20% damage)",
            "",
            "| Category | Prompts | "
            + " | ".join(f"{LENS_LABELS.get(l, l)} ↑" for l in lenses)
            + " | All pass (ceiling) | All fail (floor) | Discriminating |",
            "|:--|--:|" + "--:|" * (len(lenses) + 3),
        ]
        tot_ceil = tot_floor = tot_disc = 0
        for cat in cats:
            c_names = [n for n in names if items[n]["category"] == cat]
            lens_cells = []
            for l in lenses:
                a = best_under_20[l]
                if a is None:
                    lens_cells.append("–")
                else:
                    vals = [float(r["pass"]) for n in c_names for r in records[(l, a)][n]]
                    lens_cells.append(f"{100*sum(vals)/max(1,len(vals)):.1f}%")
            # Use the same strict majority as the bidirectional count.
            ceil_n = floor_n = disc_n = 0
            for n in c_names:
                passed_lenses = 0
                avail = 0
                for l in lenses:
                    a = best_under_20[l]
                    if a is None:
                        continue
                    avail += 1
                    rate = sum(r["pass"] for r in records[(l, a)][n]) / n_samples
                    if rate > 0.5:
                        passed_lenses += 1
                if avail > 0:
                    if passed_lenses == avail:
                        ceil_n += 1
                    elif passed_lenses == 0:
                        floor_n += 1
                    else:
                        disc_n += 1
            tot_ceil += ceil_n
            tot_floor += floor_n
            tot_disc += disc_n
            lines.append(
                f"| {cat} | {len(c_names)} | " + " | ".join(lens_cells)
                + f" | {ceil_n} ({100*ceil_n/len(c_names):.0f}%) | {floor_n} ({100*floor_n/len(c_names):.0f}%) | {disc_n} ({100*disc_n/len(c_names):.0f}%) |"
            )
        lines.append(
            f"| **Total** | **{len(names)}** | "
            + " | ".join(
                f"**{100*dose_metrics[(l, best_under_20[l])]['pass']:.1f}%**" if best_under_20[l] is not None else "–"
                for l in lenses
            )
            + f" | **{tot_ceil} ({100*tot_ceil/len(names):.0f}%)** | **{tot_floor} ({100*tot_floor/len(names):.0f}%)** | **{tot_disc} ({100*tot_disc/len(names):.0f}%)** |"
        )

        # 4. Setting breakdown (minimal vs realistic_context vs first_person)
        settings = sorted({manifest[n]["setting"] for n in names})
        if len(settings) > 1:
            lines += [
                "",
                "## Setting Breakdown (at best α ≤ 20% damage)",
                "",
                "| Setting | Prompts | " + " | ".join(f"{LENS_LABELS.get(l, l)} ↑" for l in lenses) + " |",
                "|:--|--:|" + "--:|" * len(lenses),
            ]
            for stg in settings:
                s_names = [n for n in names if manifest[n]["setting"] == stg]
                cells = []
                for l in lenses:
                    a = best_under_20[l]
                    if a is None:
                        cells.append("–")
                    else:
                        vals = [float(r["pass"]) for n in s_names for r in records[(l, a)][n]]
                        cells.append(f"{100*sum(vals)/max(1,len(vals)):.1f}%")
                lines.append(f"| {stg} | {len(s_names)} | " + " | ".join(cells) + " |")

    # 5. Automated ml-debug-logging SHOULD / FIXME checks
    lines += ["", "## Automated Diagnostics (`SHOULD` / `FIXME`)", ""]
    clean_ok_rate = clean_stats["ok"] / max(1, clean_stats["total"])
    lines.append(
        f"- `{'PASS' if clean_ok_rate >= 0.90 else 'FIXME'}` **SHOULD** clean baseline answer rate >= 90%: measured `{100*clean_ok_rate:.1f}%` ({clean_stats['ok']}/{clean_stats['total']})."
    )
    if args.unchanged:
        for l in lenses:
            a = max(float(x) for x in plan["alphas"][mode][l])
            dm = dose_metrics[(l, a)]
            ok = dm["retained"] >= 0.85
            lines.append(
                f"- `{'PASS' if ok else 'TODO validate'}` **SHOULD** `{l}` @ α={a} retain unchanged answer >= 85%: measured `{100*dm['retained']:.1f}%` (spurious flips `{100*dm['spurious_flip']:.1f}%`, dmg `{100*dm['damaged']:.1f}%`)."
            )
    else:
        selected = [dose_metrics[l, a] for l, a in best_under_20.items() if a is not None]
        if selected:
            low = max(d["ctrl_hit"] for d in selected)
            high = max(d["possible_hit"] for d in selected)
            status = "FIXME" if low > 0.15 else "PASS" if high <= 0.15 else "TODO validate"
            lines.append(
                f"- `{status}` **SHOULD** maximum control hit rate ≤ 15% at doses selected under the 20% damage cap: "
                f"{fmt_pct(low)} observed, at most {fmt_pct(high)} including unresolved draws. "
                "A hit means any control gave the target answer, even when the edit failed."
            )
        else:
            lines.append("- Control hit rate not assessed: no dose met the 20% damage cap.")
        disc_frac = tot_disc / max(1, len(names))
        lines.append(
            f"- `{'PASS' if disc_frac >= 0.20 else 'TODO validate'}` **SHOULD** discriminating (non-floor/non-ceiling) items >= 20%: measured `{100*disc_frac:.1f}%` ({tot_disc}/{len(names)}; ceiling {tot_ceil}, floor {tot_floor})."
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n")
    print(f"Wrote {out_path}")
    print("\n".join(lines[-35:]))


if __name__ == "__main__":
    main()
