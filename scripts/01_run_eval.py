"""GPU evaluator for the causal concept-swap benchmark (Composed Method over rollout.py).

Usage:
  uv run python scripts/01_run_eval.py \
      --pairs data/v4/dev_pairs.json \
      --plan outputs/eval_plan.json \
      --tag v4_dev_local --max-batch-rows 48
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import causal_concept_swap.items as uc
from causal_concept_swap.artifacts import (
    checked_manifest,
    digest,
    resume_batch_rows,
    resume_items,
)
from causal_concept_swap.editing import (
    KNOWN_POSITION_MASKS,
    FusedLegacyPinvContext,
    build_part_basis,
    compute_edit_delta,
    user_token_mask,
)
from causal_concept_swap.rollout import (
    LAYERS,
    LENSES,
    METHODS,
    NEW_TOKENS,
    LensBundle,
    RolloutRunner,
    compact_cache,
    gpu_util_snapshot,
    resolve_model_label,
)

MODEL_SNAPSHOT = (
    Path.home()
    / ".cache/huggingface/hub/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c"
)
DEFAULT_LENS_BUNDLE = Path(".local/lens_cache/qwen3_4b_4lenses_fp16.pt")
OUT_DIR = Path("outputs")

__all__ = [
    "FusedLegacyPinvContext",
    "build_part_basis",
    "compact_cache",
    "compute_edit_delta",
    "main",
]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Causal concept-swap GPU evaluator.")
    ap.add_argument("--pairs", required=True, help="Manifest JSON path")
    ap.add_argument("--names", default="", help="Optional newline-separated eligible names file")
    ap.add_argument("--plan", required=True, help="Eval plan JSON path")
    ap.add_argument("--tag", required=True, help="Output tag -> curve_<tag>.json")
    ap.add_argument("--lens-bundle", default=str(DEFAULT_LENS_BUNDLE), help="Compact fp16 base lens .pt bundle")
    ap.add_argument(
        "--extra-lens-bundle",
        action="append",
        default=[],
        help="Optional additive extra-lenses .pt bundle (may be passed multiple times)",
    )
    ap.add_argument("--model-dir", default=str(MODEL_SNAPSHOT), help="Local cached HF model snapshot")
    ap.add_argument("--max-batch-rows", type=int, default=48, help="Max concurrent rows per decode batch (auto-halves on OOM)")
    ap.add_argument("--prompts-per-batch", type=int, default=2, help="How many prompts to pack into one lens batch")
    ap.add_argument("--compact-every", type=int, default=32, help="Compact finished KV-cache rows every N decode steps")
    ap.add_argument("--n-samples", type=int, default=None, help="Optional override for plan['n_samples']")
    ap.add_argument("--limit", type=int, default=0, help="Optional limit on number of items (for smoke/parity tests)")
    ap.add_argument("--stage", default="curve", help="Output filename prefix (default: curve)")
    ap.add_argument("--no-resume", action="store_true", help="Ignore existing checkpoint JSONL")
    ap.add_argument(
        "--lazy-controls",
        action="store_true",
        help="Skip controls only for short text replies that give the original answer; always run tool controls.",
    )
    ap.add_argument(
        "--position-mask",
        choices=KNOWN_POSITION_MASKS,
        default=None,
        help="Token-position mask: all (default), user_only, or user_ramp32.",
    )
    args = ap.parse_args()
    if min(args.prompts_per_batch, args.max_batch_rows, args.compact_every) < 1:
        ap.error("--prompts-per-batch, --max-batch-rows and --compact-every must be positive")
    return args


def init_batch_records(batch_items: list[dict]) -> dict[str, dict]:
    recs: dict[str, dict] = {}
    for it in batch_items:
        rec = {
            k: it[k]
            for k in (
                "name", "pair", "category", "format", "user", "options",
                "answer", "tgt_answer", "src_word", "tgt_word", "src", "tgt",
            )
        }
        rec.update({"clean": {}, "edits": {}, "follow_up": {}, "cond": {}})
        recs[it["name"]] = rec
    return recs


def main() -> None:
    args = parse_args()
    t_start = time.perf_counter()

    # 1. Load & validate manifest, plan, items, and checkpoint signature
    plan = json.loads(Path(args.plan).read_text())
    manifest = checked_manifest(Path(args.pairs), plan)
    items, tools = uc.evaluation_items(manifest, historical_inputs=plan.get("historical_inputs", False))
    if args.names:
        keep = set(Path(args.names).read_text().split())
        assert keep <= {it["name"] for it in items}, keep - {it["name"] for it in items}
        items = [it for it in items if it["name"] in keep]
    if args.limit > 0:
        items = items[: args.limit]

    if args.n_samples is not None:
        plan["n_samples"] = int(args.n_samples)
    lazy_controls = bool(args.lazy_controls or plan.get("lazy_controls", False))
    position_mask = args.position_mask if args.position_mask is not None else plan.get("position_mask", "all")
    if position_mask not in KNOWN_POSITION_MASKS:
        raise ValueError(f"Unknown position_mask: {position_mask!r}")
    plan["position_mask"] = position_mask

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"{args.stage}_{args.tag}.json"
    ckpt_path = OUT_DIR / f"{args.stage}_{args.tag}.ckpt.jsonl"
    run_md_path = OUT_DIR / f"{args.stage}_{args.tag}.run.md"

    extra_bundles = [p for p in args.extra_lens_bundle if p]
    bundles = [Path(p) for p in (args.lens_bundle, *extra_bundles) if p]
    control_tokens = {"target": uc.CONTROL_TARGET, "sources": list(uc.CONTROL_SOURCES)}
    signature = digest(
        [
            plan, items, tools, control_tokens, str(Path(args.model_dir).resolve()), lazy_controls,
            args.prompts_per_batch, args.max_batch_rows, args.compact_every,
            [(str(p.resolve()), p.stat().st_mtime_ns) for p in bundles],
        ]
    )
    done_items = resume_items(ckpt_path, signature, restart=args.no_resume)
    print(f"Resumed {len(done_items)}/{len(items)} items from {ckpt_path}", flush=True)

    ppb = args.prompts_per_batch
    max_batch_rows = resume_batch_rows(done_items, [it["name"] for it in items], ppb, args.max_batch_rows)
    pending = items[len(done_items) :]

    # 2. Load model + CPU lenses and execute pending prompt batches
    if not pending:
        print("All items already completed in checkpoint; assembling final JSON.", flush=True)
    else:
        assert torch.cuda.is_available(), "CUDA required for GPU evaluator"
        dev = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        model_label = resolve_model_label(args.model_dir)
        torch.cuda.reset_peak_memory_stats()

        print(f"Loading {model_label} from {args.model_dir} onto {gpu_name} ({total_vram_gb:.1f} GB)...", flush=True)
        tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
        if errors := uc.token_id_errors(
            pending, tok, tools, modes=plan["modes"], historical_inputs=plan.get("historical_inputs", False)
        ):
            raise ValueError("\n".join(errors))
        model = AutoModelForCausalLM.from_pretrained(
            args.model_dir, local_files_only=True, dtype=torch.bfloat16
        ).to(dev).eval()
        bundle = LensBundle(model, dev, args.lens_bundle, extra_bundles)
        runner = RolloutRunner(
            model, tok, bundle, plan, dev=dev, max_batch_rows=max_batch_rows,
            compact_every=args.compact_every, position_mask=position_mask,
        )
        model_vram_gb = torch.cuda.memory_allocated() / (1024**3)
        print(f"Loaded {model_label} ({model_vram_gb:.2f} GB VRAM) + CPU lenses in {time.perf_counter() - t_start:.1f}s", flush=True)

        active_lenses = tuple(plan.get("lenses", LENSES))
        run_lines = [
            f"# Causal Concept Swap Eval Run Log (`{args.stage}_{args.tag}`)",
            "",
            f"- **GPU:** {gpu_name} ({total_vram_gb:.1f} GB VRAM)",
            f"- **Model:** {model_label} bf16 ({model_vram_gb:.2f} GB VRAM), {bundle.n_lenses}-lens fp16 bundle on CPU RAM",
            f"- **Items:** {len(items)} total ({len(done_items)} resumed, {len(pending)} pending)",
            f"- **Plan:** lenses={list(active_lenses)}, rule={runner.edit_rule}, position_mask={position_mask}, T={runner.sample_temp}, top_p={runner.sample_top_p}, n_samples={runner.n_samples}, max_new={runner.new_tokens_cfg}",
            f"- **Batching:** prompts_per_batch={ppb}, max_batch_rows={runner.max_batch_rows}, compact_every={args.compact_every}",
            "",
            "| Batch | Items | Elapsed (s) | Tok/s | Peak VRAM (GB) | OOMs | Forced | GPU Snapshot |",
            "|--:|:--|--:|--:|--:|--:|--:|:--|",
        ]
        run_md_path.write_text("\n".join(run_lines) + "\n")

        for g_idx in range(0, len(pending), ppb):
            batch_items = pending[g_idx : g_idx + ppb]
            tb = time.perf_counter()
            tok_before = runner.total_gen_tokens
            forced_before = runner.total_forced_cuts
            recs = init_batch_records(batch_items)

            for mode in sorted({m for it in batch_items for m in plan["modes"][it["name"]]}):
                mode_items = [it for it in batch_items if mode in plan["modes"][it["name"]]]
                rendered = {it["name"]: uc.render_prompt(it, tok, tools, think=mode == "on") for it in mode_items}
                opens_think = {n: r.rstrip().endswith("<think>") for n, r in rendered.items()}
                prompt_ids = {n: tok.encode(r, add_special_tokens=False) for n, r in rendered.items()}
                user_masks: dict[str, list[float]] = {}
                if position_mask != "all":
                    for it in mode_items:
                        m_vec = user_token_mask(rendered[it["name"]], it["user"], tok)
                        assert len(m_vec) == len(prompt_ids[it["name"]]), it["name"]
                        user_masks[it["name"]] = m_vec

                clean_first = runner.run_clean_batch(mode_items, mode, prompt_ids, opens_think, recs)
                for lens in active_lenses:
                    runner.run_lens_batch(
                        batch_num=g_idx // ppb + 1,
                        mode_items=mode_items,
                        mode=mode,
                        lens=lens,
                        prompt_ids_by_item=prompt_ids,
                        opens_think_by_item=opens_think,
                        user_mask_by_item=user_masks,
                        clean_first_by_item=clean_first,
                        recs=recs,
                        lazy_controls=lazy_controls,
                    )

            dt = time.perf_counter() - tb
            tps = (runner.total_gen_tokens - tok_before) / max(dt, 1e-6)
            forced_batch = runner.total_forced_cuts - forced_before
            peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
            snap = gpu_util_snapshot()

            with ckpt_path.open("a") as f:
                for it in batch_items:
                    rec = recs[it["name"]]
                    rec["max_batch_rows"] = runner.max_batch_rows
                    rec["elapsed_s"] = round(dt / len(batch_items), 1)
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    done_items[it["name"]] = rec

            names_str = ", ".join(it["name"] for it in batch_items)
            with run_md_path.open("a") as f:
                f.write(f"| {g_idx // ppb + 1} | {names_str} | {dt:.1f} | {tps:.0f} | {peak_gb:.2f} | {runner.oom_events} | {forced_batch} | {snap} |\n")
            done_n = len(done_items)
            rate_s = (time.perf_counter() - t_start) / max(1, done_n - (len(items) - len(pending)))
            eta_m = (len(items) - done_n) * rate_s / 60.0
            print(
                f"[{done_n}/{len(items)}] {names_str} | {dt:.1f}s | {tps:.0f} tok/s | "
                f"peak {peak_gb:.2f} GB | forced {forced_batch} | ETA {eta_m:.1f}m | {snap}",
                flush=True,
            )

        total_s = time.perf_counter() - t_start
        peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
        summary = [
            "",
            "## Summary",
            f"- **Wall time:** {total_s:.1f}s ({total_s / 60:.1f} min)",
            f"- **Total generated tokens:** {runner.total_gen_tokens:,} ({runner.total_gen_tokens / max(total_s, 1e-6):.0f} tok/s overall)",
            f"- **Peak GPU VRAM allocated:** {peak_gb:.2f} / {total_vram_gb:.1f} GB ({100.0 * peak_gb / total_vram_gb:.0f}%)",
            f"- **OOM events:** {runner.oom_events} (final max_batch_rows={runner.max_batch_rows})",
            f"- **Forced cuts:** {runner.total_forced_cuts}",
            f"- **Output:** `{out_path}`",
        ]
        with run_md_path.open("a") as f:
            f.write("\n".join(summary) + "\n")

    # 3. Assemble final curve JSON (preserving exact plan layers!)
    out = {
        "config": {
            "stage": args.stage,
            "runner": "gpu_batched",
            "layers": plan.get("layers", LAYERS),
            "lenses": tuple(plan.get("lenses", LENSES)),
            "methods": plan.get("methods", METHODS),
            "new_tokens": plan.get("new_tokens", NEW_TOKENS),
            "follow_up": uc.FOLLOW_UP,
            "tools": tools,
            "control_tokens": control_tokens,
            "plan": plan,
        },
        "items": {it["name"]: done_items[it["name"]] for it in items},
    }
    out_path.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"Saved {out_path} ({len(out['items'])} items). Run log: {run_md_path}", flush=True)


if __name__ == "__main__":
    main()
