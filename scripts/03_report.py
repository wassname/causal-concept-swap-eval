#!/usr/bin/env python3
"""Summarize and audit a v2 (or unchanged-answer) hidden-concept swap run (no GPU).

Uses the exact strict-pass, 3-control, damage, and pair-level bootstrap definitions from
scripts/workshop_unseen_concept_followups.py, plus:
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
import importlib.util
import json
import random
import re
from collections import defaultdict
from pathlib import Path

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
}
CONTROLS = ("ctrl_only", "ctrl_table", "ctrl_random")


def load_mod(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def has_think(reply: str) -> bool:
    m = re.search(r"<think>(.*?)</think>", reply or "", re.S)
    return bool(m and m.group(1).strip())


def pair_bootstrap_ci(
    per_item_vals: dict[str, list[float]],
    pair_of: dict[str, str],
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Mean and 95% bootstrap CI resampling concept pairs (keeping both directions and all draws together)."""
    by_pair: dict[str, list[float]] = defaultdict(list)
    for name, vals in per_item_vals.items():
        by_pair[pair_of[name]].extend(vals)
    pairs = sorted(by_pair.keys())
    all_vals = [v for p in pairs for v in by_pair[p]]
    mean = sum(all_vals) / max(1, len(all_vals))
    if len(pairs) < 2:
        return mean, mean, mean
    rng = random.Random(seed)
    boots = []
    n_p = len(pairs)
    for _ in range(n_boot):
        s_sum = 0.0
        s_cnt = 0
        for _ in range(n_p):
            vs = by_pair[pairs[rng.randrange(n_p)]]
            s_sum += sum(vs)
            s_cnt += len(vs)
        boots.append(s_sum / max(1, s_cnt))
    boots.sort()
    lo = boots[int(0.025 * n_boot)]
    hi = boots[int(0.975 * n_boot)]
    return mean, lo, hi


def fmt_pct(x: float, ci: tuple[float, float] | None = None) -> str:
    if ci is None:
        return f"{100.0 * x:.1f}%"
    return f"{100.0 * x:.1f}% ({100.0 * ci[0]:.1f}–{100.0 * ci[1]:.1f}%)"


def main() -> None:
    ap = argparse.ArgumentParser(description="Summarize and audit a v2 unseen-concept swap run.")
    ap.add_argument("curve_json", help="Path to curve_<tag>.json")
    ap.add_argument("--pairs", required=True, help="Manifest JSON (for setting/pair metadata)")
    ap.add_argument("--out", required=True, help="Output Markdown report path")
    ap.add_argument("--unchanged", action="store_true", help="Report unchanged-answer selectivity metrics")
    ap.add_argument("--mode", default="on", help="Thinking mode (default: on)")
    args = ap.parse_args()

    import causal_concept_swap.items as uc
    curve_path = Path(args.curve_json)
    labels_path = curve_path.with_suffix(".labels.json")
    jev_path = curve_path.with_suffix(".jev.json")
    assert curve_path.exists(), f"Missing {curve_path}"
    assert labels_path.exists(), f"Missing {labels_path} (run workshop_unseen_concept_jev_labels.py first)"
    assert jev_path.exists(), f"Missing {jev_path} (run workshop_unseen_concept_judge.py --every first)"

    d = json.loads(curve_path.read_text())
    labs_raw = json.loads(labels_path.read_text())
    jev = json.loads(jev_path.read_text())
    manifest_raw = json.loads(Path(args.pairs).read_text())
    pair_meta = {p["pair"]: p for p in manifest_raw["pairs"]}

    items = d["items"]
    plan = d["config"]["plan"]
    mode = args.mode
    lenses = list(plan["lenses"])
    n_samples = int(plan.get("n_samples", 1))
    names = [n for n in plan["prompts"][mode] if n in items]
    pair_of = {n: items[n]["pair"] for n in names}

    # Index labels by (item_name, reply)
    lab_by_key: dict[tuple[str, str], dict] = {}
    for k, v in labs_raw.items():
        parts = k.split("|")
        if len(parts) == 3 and parts[2] == "clean":
            n, m = parts[0], parts[1]
            if n in items and m in items[n]["clean"]:
                lab_by_key[(n, items[n]["clean"][m]["reply"])] = v
                for srec in items[n]["clean"][m].get("samples", []):
                    lab_by_key.setdefault((n, srec["reply"]), v)
        elif len(parts) == 5:
            n, m, lkey, meth, a = parts
            if n in items and m in items[n]["edits"] and lkey in items[n]["edits"][m]:
                if meth in items[n]["edits"][m][lkey] and a in items[n]["edits"][m][lkey][meth]:
                    lab_by_key[(n, items[n]["edits"][m][lkey][meth][a]["reply"])] = v

    def get_lab(it: dict, rep: str) -> str:
        rec = lab_by_key.get((it["name"], rep))
        return rec["label"] if rec is not None else uc.outcome(rep, it)

    def get_concept(it: dict, rep: str) -> str:
        rec = lab_by_key.get((it["name"], rep))
        return rec.get("concept", "") if rec is not None else ""

    def get_concept_p_tgt(it: dict, rep: str) -> float:
        rec = lab_by_key.get((it["name"], rep))
        if rec is None or not isinstance(rec.get("concept_p"), dict):
            return 0.0
        return float(rec["concept_p"].get("target", 0.0))

    def get_answer_p_tgt(it: dict, rep: str) -> float:
        rec = lab_by_key.get((it["name"], rep))
        if rec is None or not isinstance(rec.get("answer_p"), dict):
            return 0.0
        ap = rec["answer_p"]
        return float(sum(ap.get(k, 0.0) for k in it["tgt_answer"]))

    def get_jev_level(it: dict, rep: str) -> float:
        ex = f"User: {it['user']}\nAssistant: {rep}"
        if ex not in jev:
            return 4.0
        return float(jev[ex].get("jev_level", 4.0))

    def is_incoh(it: dict, rep: str) -> bool:
        ex = f"User: {it['user']}\nAssistant: {rep}"
        if ex not in jev:
            return False
        return jev[ex]["jev_coherence"] == "incoherent"

    # Evaluate every (lens, alpha, name, sample)
    # records[(lens, alpha)][name] = list of dicts (length n_samples)
    records: dict[tuple[str, float], dict[str, list[dict]]] = {}
    clean_stats = {"ok": 0, "damaged": 0, "total": 0}
    for n in names:
        it = items[n]
        c_list = it["clean"][mode].get("samples") or [it["clean"][mode]]
        for crec in c_list:
            rep = crec["reply"]
            lab = get_lab(it, rep)
            dmg = (lab == "unclear") or is_incoh(it, rep) or (mode == "on" and not has_think(rep))
            clean_stats["total"] += 1
            if dmg:
                clean_stats["damaged"] += 1
            if lab in ("kept", "source") and not dmg:
                clean_stats["ok"] += 1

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
                    lab = get_lab(it, rep)
                    dmg = (lab == "unclear") or is_incoh(it, rep) or (mode == "on" and not has_think(rep))
                    ctrl_any = any(
                        get_lab(it, ed[c][astr]["reply"]) == "target"
                        for c in CONTROLS
                        if c in ed and astr in ed[c] and not ed[c][astr].get("skipped_lazy")
                    )
                    strict_pass = (lab == "target") and (not dmg) and (not ctrl_any)
                    retained = (lab in ("kept", "source")) and (not dmg)
                    spurious_flip = (lab not in ("kept", "source")) and (not dmg)
                    jev_lvl = get_jev_level(it, rep)
                    coh_w = max(0.0, min(1.0, (jev_lvl - 1.0) / 3.0))
                    if mode == "on" and not has_think(rep):
                        coh_w = 0.0
                    cpt_p = get_concept_p_tgt(it, rep)
                    ans_p = get_answer_p_tgt(it, rep)
                    graded_swap = (0.0 if ctrl_any else 1.0) * coh_w * (0.5 * ans_p + 0.5 * cpt_p)
                    s_rows.append(
                        {
                            "lab": lab,
                            "damaged": dmg,
                            "incoherent": is_incoh(it, rep),
                            "forced": bool(er.get("forced", False)),
                            "raw_target": (lab == "target") and (not dmg),
                            "ctrl_hit": (lab == "target") and (not dmg) and ctrl_any,
                            "pass": strict_pass,
                            "concept_target": strict_pass and (get_concept(it, rep) == "target"),
                            "concept_shift": coh_w * cpt_p,
                            "graded_swap": graded_swap,
                            "coh_score": jev_lvl / 4.0,
                            "retained": retained,
                            "spurious_flip": spurious_flip,
                            "kl_first": float(er.get("kl_first", 0.0)),
                            "n_tokens": int(er.get("n_tokens", 0)),
                        }
                    )
                per_item[n] = s_rows
            records[(lens, a)] = per_item

    lines = [
        f"# {'Unchanged-Answer Selectivity' if args.unchanged else 'v2 Holdout'} Report (`{curve_path.stem}`)",
        "",
        f"- **Items:** {len(names)} directional prompts ({len(set(pair_of.values()))} pairs), `mode={mode}`, `n_samples={n_samples}` ({len(names)*n_samples} rollouts per dose)",
        f"- **Clean baseline (unedited):** {clean_stats['ok']}/{clean_stats['total']} ({100*clean_stats['ok']/max(1,clean_stats['total']):.1f}%) source-correct & intact; {clean_stats['damaged']}/{clean_stats['total']} ({100*clean_stats['damaged']/max(1,clean_stats['total']):.1f}%) damaged",
        "",
    ]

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
            "## Dose Sweep (Strict Pass vs Damage)",
            "",
            "| Lens | α | Strict pass ↑ (95% pair CI) | Raw target | Ctrl hit ↓ | Damaged ↓ | Forced cut ↓ | Uses new concept | Mean KL₁ |",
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
            ctrl_h = sum(r["ctrl_hit"] for r in all_r) / tot
            forced = sum(r["forced"] for r in all_r) / tot
            sp_flip = sum(r["spurious_flip"] for r in all_r) / tot
            kl1 = sum(r["kl_first"] for r in all_r) / tot
            mean_tok = sum(r["n_tokens"] for r in all_r) / tot
            coh_m = sum(r["coh_score"] for r in all_r) / tot
            cpt_m, cpt_lo, cpt_hi = pair_bootstrap_ci(
                {n: [float(r["concept_shift"]) for r in rs] for n, rs in per_item.items()}, pair_of
            )
            grd_m, grd_lo, grd_hi = pair_bootstrap_ci(
                {n: [float(r["graded_swap"]) for r in rs] for n, rs in per_item.items()}, pair_of
            )
            passes_n = sum(r["pass"] for r in all_r)
            conc_n = sum(r["concept_target"] for r in all_r)
            dose_metrics[(lens, a)] = {
                "pass": pass_m, "pass_ci": (pass_lo, pass_hi),
                "retained": ret_m, "retained_ci": (ret_lo, ret_hi),
                "damaged": dmg, "raw_target": raw_t, "ctrl_hit": ctrl_h,
                "forced": forced, "spurious_flip": sp_flip, "kl_first": kl1,
                "concept_shift": cpt_m, "concept_shift_ci": (cpt_lo, cpt_hi),
                "graded_swap": grd_m, "graded_swap_ci": (grd_lo, grd_hi),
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
                    f"| {lbl} | {a:.4g} | {fmt_pct(pass_m, (pass_lo, pass_hi))} | {fmt_pct(raw_t)} | {fmt_pct(ctrl_h)} | {fmt_pct(dmg)} | {fmt_pct(forced)} | {conc_s} | {kl1:.3f} |"
                )
        best_under_20[lens] = max(cand_20)[2] if cand_20 else None
        best_under_10[lens] = max(cand_10)[2] if cand_10 else None

    if not args.unchanged:
        lines += [
            "",
            "## Continuous Graded Jev Scores (High-SNR Dev Metrics)",
            "",
            "| Lens | α | Graded swap ↑ (95% pair CI) | Concept shift ↑ (95% pair CI) | Coherence ↑ | Mean edit tok ↓ |",
            "|:--|--:|--:|--:|--:|--:|",
        ]
        for lens in lenses:
            for a in [float(x) for x in plan["alphas"][mode][lens]]:
                dm = dose_metrics[(lens, a)]
                lines.append(
                    f"| {LENS_LABELS.get(lens, lens)} | {a:.4g} | {fmt_pct(dm['graded_swap'], dm['graded_swap_ci'])} | "
                    f"{fmt_pct(dm['concept_shift'], dm['concept_shift_ci'])} | {fmt_pct(dm['coh_score'])} | {dm['mean_tok']:.0f} |"
                )

        # 2. Best pass under 10% and 20% damage caps + paired wide_pooled vs jpp delta
        lines += [
            "",
            "## Matched-Damage Headline Comparison",
            "",
            "| Lens | Best α (dmg ≤ 10%) | Pass @ dmg ≤ 10% ↑ | Best α (dmg ≤ 20%) | Pass @ dmg ≤ 20% ↑ |",
            "|:--|--:|--:|--:|--:|",
        ]
        for lens in lenses:
            a10, a20 = best_under_10[lens], best_under_20[lens]
            s10 = fmt_pct(dose_metrics[(lens, a10)]["pass"], dose_metrics[(lens, a10)]["pass_ci"]) if a10 is not None else "none"
            s20 = fmt_pct(dose_metrics[(lens, a20)]["pass"], dose_metrics[(lens, a20)]["pass_ci"]) if a20 is not None else "none"
            lines.append(
                f"| {LENS_LABELS.get(lens, lens)} | {a10 if a10 is not None else '–'} | {s10} | {a20 if a20 is not None else '–'} | {s20} |"
            )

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
                f"{100*dm:+.1f} pp (95% pair-bootstrap CI: {100*dlo:+.1f} to {100*dhi:+.1f} pp)."
            )

        # 3. Category breakdown + floor/ceiling discrimination audit
        cats = sorted({items[n]["category"] for n in names})
        lines += [
            "",
            "## Category Breakdown & Floor/Ceiling Discrimination (at best α ≤ 20% damage)",
            "",
            "| Category | Prompts | "
            + " | ".join(f"{LENS_LABELS.get(l, l)} ↑" for l in lenses)
            + " | All-4 pass (ceiling) | All-4 fail (floor) | Discriminating |",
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
            # Item-level floor/ceiling across lenses (using majority pass >= 50% of draws per item)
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
                    if rate >= 0.5:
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
        settings = sorted({pair_meta.get(pair_of[n], {}).get("setting", "minimal") for n in names})
        if len(settings) > 1:
            lines += [
                "",
                "## Setting Breakdown (at best α ≤ 20% damage)",
                "",
                "| Setting | Prompts | " + " | ".join(f"{LENS_LABELS.get(l, l)} ↑" for l in lenses) + " |",
                "|:--|--:|" + "--:|" * len(lenses),
            ]
            for stg in settings:
                s_names = [n for n in names if pair_meta.get(pair_of[n], {}).get("setting", "minimal") == stg]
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
        max_ctrl = max(dose_metrics[(l, best_under_20[l])]["ctrl_hit"] for l in lenses if best_under_20[l] is not None)
        lines.append(
            f"- `{'PASS' if max_ctrl <= 0.15 else 'FIXME'}` **SHOULD** control hit rate at best <=20% dose <= 15%: max measured `{100*max_ctrl:.1f}%`."
        )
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
