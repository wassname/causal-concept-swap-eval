#!/usr/bin/env python3
"""Local RTX 3090 (24 GB) evaluator for the unseen-concept swap eval (Qwen3-4B).

Key features (vectorized fused math identical to reference pseudoinverse edits):
  - Keeps the 1.57 GB pooled 4-lens fp16 bundle in CPU RAM; only moves tiny [K, width] per-item bases to GPU (~50 MB).
  - Cross-prompt batching + DynamicCache.batch_select_indices compaction drops finished sequences immediately so
    long stragglers (up to 4096 tokens) do not stall finished rows.
  - Automatic OOM halving on max_batch_rows, incremental JSONL checkpoint/resume, and full GPU VRAM/throughput run.md log.

Usage:
  uv run python scripts/01_run_eval.py \
      --pairs data/holdout_pairs.json \
      --plan outputs/eval_plan.json \
      --tag v3_local --max-batch-rows 48
-- AGY/Gemini 4 Neon
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import time
import zlib
from contextlib import ExitStack
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from causal_concept_swap.artifacts import checked_manifest, digest, resume_batch_rows, resume_items  # noqa: E402
from causal_concept_swap.editing import (  # noqa: E402
    FUSED_RANK1_RULES,
    FusedLegacyPinvContext,
    FusedRank1Context,
    KNOWN_POSITION_MASKS,
    base_lens,
    build_part_basis,
    compute_edit_delta,
    decode_step_gain,
    part_of,
    rule_of,
    user_token_mask,
)

MODEL_SNAPSHOT = (
    Path.home()
    / ".cache/huggingface/hub/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c"
)
DEFAULT_LENS_BUNDLE = Path(".local/lens_cache/qwen3_4b_4lenses_fp16.pt")
OUT_DIR = Path("outputs")
LAYERS = list(range(14, 29))
RESID_LENSES = ("jlens", "jpp", "resid_pooled")
LENSES = ("jlens", "jpp", "resid_pooled", "wide_pooled")
METHODS = ("edit", "ctrl_only", "ctrl_table", "ctrl_random")
NEW_TOKENS = {"off": 48, "on": 1536}
FORCE_SUFFIX = "\n\nI should answer now.\n</think>\n\n"
FORCE_TOKENS = 64


def compact_cache(cache, keep_t: torch.Tensor) -> None:
    """Drop finished batch rows from DynamicCache, including hybrid LinearAttentionLayer states."""
    if hasattr(cache, "layers"):
        for layer in cache.layers:
            if hasattr(layer, "batch_select_indices"):
                layer.batch_select_indices(keep_t)
            else:
                for attr in ("conv_states", "recurrent_states"):
                    states = getattr(layer, attr, None)
                    if isinstance(states, list):
                        for i, t in enumerate(states):
                            if isinstance(t, torch.Tensor):
                                states[i] = t.index_select(0, keep_t).contiguous()
                    elif isinstance(states, dict):
                        for k, t in list(states.items()):
                            if isinstance(t, torch.Tensor):
                                states[k] = t.index_select(0, keep_t).contiguous()
    else:
        cache.batch_select_indices(keep_t)


def sample_next_token(
    logits: torch.Tensor, *, sample: bool, temp: float | None, top_p: float | None
) -> torch.Tensor:
    if not sample:
        return logits.argmax(dim=-1)
    scaled = logits / float(temp)
    if top_p is not None and 0.0 < float(top_p) < 1.0:
        sorted_logits, sorted_indices = torch.sort(scaled, descending=False, dim=-1)
        cum_probs = sorted_logits.softmax(dim=-1).cumsum(dim=-1)
        remove = cum_probs <= (1.0 - float(top_p))
        remove[..., -1:] = False
        mask = remove.scatter(1, sorted_indices, remove)
        scaled = scaled.masked_fill(mask, float("-inf"))
    probs = scaled.softmax(dim=-1)
    return torch.multinomial(probs, num_samples=1).squeeze(-1)


class CompactHookContext:
    """Maintains per-group index lists & alpha tensors across KV-cache compactions."""

    def __init__(
        self,
        row_meta: list[tuple[object, float]],
        group_specs: dict[object, tuple[dict, int, bool, bool]],
        dev: torch.device,
    ):
        self.row_meta = row_meta
        self.group_specs = group_specs
        self.dev = dev
        self.pos_gain: torch.Tensor | float | None = None
        self.active_orig = list(range(len(row_meta)))
        self.active_groups: list[tuple[torch.Tensor, torch.Tensor, dict, int, bool, bool]] = []
        self._rebuild()

    def _rebuild(self) -> None:
        buckets: dict[object, tuple[list[int], list[float]]] = {}
        for pos, orig_r in enumerate(self.active_orig):
            gkey, alpha = self.row_meta[orig_r]
            if gkey is None:
                continue
            b = buckets.setdefault(gkey, ([], []))
            b[0].append(pos)
            b[1].append(alpha)
        groups = []
        for gkey, (idxs, alphas) in buckets.items():
            basis, ns, add, remove = self.group_specs[gkey]
            groups.append(
                (
                    torch.tensor(idxs, device=self.dev, dtype=torch.long),
                    torch.tensor(alphas, device=self.dev, dtype=torch.float32),
                    basis,
                    ns,
                    add,
                    remove,
                )
            )
        self.active_groups = groups

    def compact(self, keep_positions: list[int]) -> None:
        self.active_orig = [self.active_orig[i] for i in keep_positions]
        self._rebuild()


def gpu_util_snapshot() -> str:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        return f"util={parts[0]}% mem={parts[1]}/{parts[2]}MiB temp={parts[3]}C pwr={parts[4]}W"
    except Exception:
        return "nvidia-smi unavailable"


def load_uc_module():
    import causal_concept_swap.items as uc
    return uc


def main() -> None:
    ap = argparse.ArgumentParser(description="Local RTX 3090 unseen-concept swap evaluator.")
    ap.add_argument("--pairs", required=True, help="Manifest JSON path")
    ap.add_argument("--names", default="", help="Optional newline-separated eligible names file")
    ap.add_argument("--plan", required=True, help="Eval plan JSON path")
    ap.add_argument("--tag", required=True, help="Output tag -> curve_<tag>.json")
    ap.add_argument("--lens-bundle", default=str(DEFAULT_LENS_BUNDLE), help="Compact fp16 4-lens .pt bundle")
    ap.add_argument(
        "--extra-lens-bundle",
        default="",
        help="Optional additive extra-lenses .pt bundle (e.g. .local/lens_cache/qwen3_4b_extra_lenses_fp16.pt)",
    )
    ap.add_argument("--model-dir", default=str(MODEL_SNAPSHOT), help="Local cached Qwen3-4B snapshot")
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
        help="Token-position mask: all (default), user_only (prefill user tokens only), or user_ramp32 (user + 32-tok decode ramp).",
    )
    args = ap.parse_args()

    t_start = time.perf_counter()
    uc = load_uc_module()
    if min(args.prompts_per_batch, args.max_batch_rows, args.compact_every) < 1:
        ap.error("--prompts-per-batch, --max-batch-rows and --compact-every must be positive")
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

    bundles = [Path(p) for p in (args.lens_bundle, args.extra_lens_bundle) if p]
    control_tokens = {"target": uc.CONTROL_TARGET, "sources": list(uc.CONTROL_SOURCES)}
    inputs = [plan, items, tools, control_tokens, str(Path(args.model_dir).resolve()), lazy_controls, args.prompts_per_batch,
              args.max_batch_rows, args.compact_every, [(str(p.resolve()), p.stat().st_mtime_ns) for p in bundles]]
    signature = digest(inputs)
    done_items = resume_items(ckpt_path, signature, restart=args.no_resume)
    print(f"Resumed {len(done_items)}/{len(items)} items from {ckpt_path}", flush=True)

    ppb = args.prompts_per_batch
    max_batch_rows = resume_batch_rows(done_items, [it["name"] for it in items], ppb, args.max_batch_rows)
    pending = items[len(done_items):]
    if not pending:
        print("All items already completed in checkpoint; assembling final JSON.", flush=True)
    else:
        assert torch.cuda.is_available(), "CUDA required for local evaluator"
        dev = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        torch.cuda.reset_peak_memory_stats()

        print(f"Loading Qwen3-4B from {args.model_dir} onto {gpu_name} ({total_vram_gb:.1f} GB)...", flush=True)
        tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
        if errors := uc.token_id_errors(pending, tok, tools, modes=plan["modes"],
                                        historical_inputs=plan.get("historical_inputs", False)):
            raise ValueError("\n".join(errors))
        model = AutoModelForCausalLM.from_pretrained(
            args.model_dir, local_files_only=True, dtype=torch.bfloat16
        ).to(dev).eval()
        W_U_cpu = model.lm_head.weight.detach().float().cpu()
        W_U_mean_cpu = W_U_cpu.mean(dim=0, keepdim=True)
        norm_mod = model.model.norm
        norm_w_cpu = norm_mod.weight.detach().float().cpu()
        if "Qwen3_5" in type(norm_mod).__name__ or "Gemma" in type(norm_mod).__name__:
            norm_w_cpu = norm_w_cpu + 1.0
        EOS = {tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}
        PAD = tok.convert_tokens_to_ids("<|endoftext|>")
        force_ids = tok.encode(FORCE_SUFFIX, add_special_tokens=False)

        print(f"Loading lens bundle on CPU RAM from {args.lens_bundle}...", flush=True)
        J_cpu = torch.load(args.lens_bundle, map_location="cpu", weights_only=True)
        lens_meta: dict[str, dict] = {}
        if isinstance(J_cpu.get("meta"), dict):
            lens_meta.update(J_cpu["meta"])
        mean_h_cpu: dict[int, torch.Tensor] = {}
        if isinstance(J_cpu.get("mean_h"), dict):
            mean_h_cpu = {int(l): t.float().cpu() for l, t in J_cpu["mean_h"].items()}
        if args.extra_lens_bundle:
            print(f"Loading additive extra-lens bundle from {args.extra_lens_bundle}...", flush=True)
            extra_cpu = torch.load(args.extra_lens_bundle, map_location="cpu", weights_only=True)
            lens_meta.update(extra_cpu["meta"])
            if "centered_jpp" in lens_meta:
                lens_meta["gain_centered_jpp"] = {**lens_meta["centered_jpp"], "fold_norm_w": True}
            if "mean_h" in extra_cpu and isinstance(extra_cpu["mean_h"], dict):
                mean_h_cpu = {int(l): t.float().cpu() for l, t in extra_cpu["mean_h"].items()}
            for k, v in extra_cpu.items():
                if k in ("layers", "meta", "stats", "norm_w", "mean_h"):
                    continue
                if isinstance(v, dict):
                    J_cpu[k] = v
            del extra_cpu
        mean_h_gpu: dict[int, torch.Tensor] = {l: t.to(dev) for l, t in mean_h_cpu.items()}
        t_load = time.perf_counter() - t_start
        model_vram_gb = torch.cuda.memory_allocated() / (1024**3)
        print(f"Loaded model ({model_vram_gb:.2f} GB VRAM) + CPU lenses in {t_load:.1f}s", flush=True)

        edit_rule = plan.get("edit_rule", "legacy_pinv")
        edit_latch = bool(plan.get("latch", False))
        edit_norm_cap = plan.get("norm_cap", None)
        raw_layers = plan.get("layers", None)
        sample_temp = plan.get("temperature", None)
        sample_top_p = plan.get("top_p", 0.9)
        n_samples = int(plan.get("n_samples", 1))
        do_sample = sample_temp is not None and float(sample_temp) > 0
        new_tokens_cfg = plan.get("new_tokens", NEW_TOKENS)
        active_lenses = tuple(plan.get("lenses", LENSES))
        do_force = bool(plan.get("force", True))

        def layers_for(name: str) -> list[int]:
            if raw_layers is None:
                return list(LAYERS)
            if isinstance(raw_layers, dict):
                return list(raw_layers.get(name, raw_layers.get(base_lens(name), LAYERS)))
            return list(raw_layers)

        def tid(s: str) -> int:
            ids = tok.encode(s, add_special_tokens=False)
            assert len(ids) == 1, f"{s!r} -> {ids}"
            return ids[0]

        control_ids = {t: tid(t) for t in (uc.CONTROL_TARGET, *uc.CONTROL_SOURCES)}
        table_id = control_ids[uc.CONTROL_TARGET]
        rand_src = [control_ids[t] for t in uc.CONTROL_SOURCES]

        def cut(row: list[int]) -> list[int]:
            for i, t in enumerate(row):
                if t in EOS:
                    return row[:i]
            return row

        def text(row: list[int], *, opens_think: bool = False) -> str:
            s = tok.decode(row, skip_special_tokens=True).strip()
            if opens_think and s and not s.startswith("<think>"):
                return f"<think>\n{s}"
            return s

        def top5(logp: torch.Tensor) -> list[list]:
            v, idx = logp.topk(5)
            return [[tok.decode([int(j)]), round(float(x), 2)] for x, j in zip(v, idx)]

        def is_resid_lens(bname: str) -> bool:
            meta = lens_meta.get(bname, {})
            if "space" in meta:
                return meta["space"] == "resid"
            if bname in RESID_LENSES:
                return True
            mat_key = meta.get("base", bname)
            sample_l = next(iter(J_cpu[mat_key]))
            return J_cpu[mat_key][sample_l].shape[1] == W_U_cpu.shape[1]

        def lens_mean_h(lens_name: str) -> dict[int, torch.Tensor] | None:
            bname = base_lens(lens_name)
            meta = lens_meta.get(bname, {})
            if meta.get("use_mean_h", False):
                assert mean_h_gpu, f"Lens {lens_name!r} requires mean_h in extra lens bundle"
                return mean_h_gpu
            return None

        def build_lens_basis_gpu(lens_name: str, src_ids: list[int], tgt_id: int) -> dict:
            """Compute tiny per-layer bases on CPU from CPU J bundle, move only small bases to GPU."""
            bname = base_lens(lens_name)
            part = part_of(lens_name)
            meta = lens_meta.get(bname, {})
            mat_key = meta.get("base", bname)
            U = W_U_cpu[src_ids + [tgt_id]]  # [K, d_model]
            if meta.get("center_unembed", False):
                U = U - W_U_mean_cpu
            if meta.get("fold_norm_w", False):
                U = U * norm_w_cpu.unsqueeze(0)
            ns = len(src_ids)
            resid_mode = is_resid_lens(bname)
            out = {}
            for l in layers_for(lens_name):
                J_l = J_cpu[mat_key][l].float()  # [d_model, width] on CPU
                V = (U @ J_l).T  # [width, K] on CPU
                if meta.get("normalize_cols", False):
                    V = V / V.norm(dim=0, keepdim=True).clamp_min(1e-12)
                if resid_mode:
                    pb = build_part_basis(V, ns)
                    out[l] = {"resid": {k: v.to(dev) for k, v in pb.items()}}
                else:
                    mw = model.model.layers[l].mlp.down_proj.in_features
                    layer_bases = {}
                    if part in (None, "mlp"):
                        pb = build_part_basis(V[:mw], ns)
                        layer_bases["mlp"] = {k: v.to(dev) for k, v in pb.items()}
                    if part in (None, "attn"):
                        pb = build_part_basis(V[mw:], ns)
                        layer_bases["attn"] = {k: v.to(dev) for k, v in pb.items()}
                    out[l] = layer_bases
            return out

        def register_compact_hooks(st: ExitStack, lens_name: str, ctx) -> None:
            bname = base_lens(lens_name)
            part = part_of(lens_name)
            resid_mode = is_resid_lens(bname)
            lens_rule = rule_of(lens_name, edit_rule)
            mh = lens_mean_h(lens_name)

            if isinstance(ctx, (FusedLegacyPinvContext, FusedRank1Context)):
                for l in layers_for(lens_name):
                    blk = model.model.layers[l]
                    if resid_mode:
                        def f_post(m, a, out, l=l):
                            h = ctx.apply(out[0] if isinstance(out, tuple) else out, l, "resid")
                            return (h, *out[1:]) if isinstance(out, tuple) else h
                        st.callback(blk.register_forward_hook(f_post).remove)
                    else:
                        for key, mod in (("mlp", blk.mlp.down_proj), ("attn", blk.self_attn.o_proj)):
                            if part not in (None, key):
                                continue
                            def f_pre(m, a, l=l, key=key):
                                return (ctx.apply(a[0], l, key), *a[1:])
                            st.callback(mod.register_forward_pre_hook(f_pre).remove)
                return

            def apply_edit(x: torch.Tensor, l: int, key: str) -> torch.Tensor:
                if not ctx.active_groups or (isinstance(ctx.pos_gain, (int, float)) and ctx.pos_gain == 0.0):
                    return x
                x = x.clone()
                mh_l = mh[l] if (mh is not None and key == "resid") else None
                for idx_t, alphas_t, basis, ns, add, remove in ctx.active_groups:
                    sub = x.index_select(0, idx_t)
                    delta = compute_edit_delta(
                        sub,
                        basis[l][key],
                        ns,
                        add=add,
                        remove=remove,
                        rule=lens_rule,
                        latch=edit_latch,
                        alphas=alphas_t,
                        norm_cap=edit_norm_cap,
                        mean_h=mh_l,
                    )
                    if ctx.pos_gain is not None:
                        pg = ctx.pos_gain.index_select(0, idx_t) if isinstance(ctx.pos_gain, torch.Tensor) else ctx.pos_gain
                        delta = delta * pg
                    x.index_copy_(0, idx_t, sub + delta.to(x.dtype))
                return x

            for l in layers_for(lens_name):
                blk = model.model.layers[l]
                if resid_mode:
                    def f_post(m, a, out, l=l):
                        h = apply_edit(out[0] if isinstance(out, tuple) else out, l, "resid")
                        return (h, *out[1:]) if isinstance(out, tuple) else h
                    st.callback(blk.register_forward_hook(f_post).remove)
                else:
                    for key, mod in (("mlp", blk.mlp.down_proj), ("attn", blk.self_attn.o_proj)):
                        if part not in (None, key):
                            continue
                        def f_pre(m, a, l=l, key=key):
                            return (apply_edit(a[0], l, key), *a[1:])
                        st.callback(mod.register_forward_pre_hook(f_pre).remove)

        oom_events = 0
        total_gen_tokens = 0
        total_forced_cuts = 0

        def generate_one_chunk(
            prompt_id_lists: list[list[int]],
            max_new: int,
            *,
            lens_name: str | None = None,
            row_meta: list[tuple[object, float]] | None = None,
            group_specs: dict[object, tuple[dict, int, bool, bool]] | None = None,
            prefill_masks: list[list[float]] | None = None,
            decode_step_offset: int = 0,
            sample: bool = False,
            temp: float | None = None,
            top_p: float | None = None,
            seed: int | None = None,
        ) -> tuple[list[list[int]], torch.Tensor]:
            B = len(prompt_id_lists)
            if seed is not None:
                torch.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)

            Lmax = max(len(p) for p in prompt_id_lists)
            padded = [[PAD] * (Lmax - len(p)) + p for p in prompt_id_lists]
            attn_list = [[0] * (Lmax - len(p)) + [1] * len(p) for p in prompt_id_lists]
            input_ids = torch.tensor(padded, device=dev, dtype=torch.long)
            attention_mask = torch.tensor(attn_list, device=dev, dtype=torch.long)
            position_ids = (attention_mask.cumsum(-1) - 1).clamp_min(0)
            cur_pos = position_ids[:, -1:].clone()

            if lens_name and row_meta is not None:
                lens_rule = rule_of(lens_name, edit_rule)
                if edit_norm_cap is None and (lens_rule == "legacy_pinv" or lens_rule in FUSED_RANK1_RULES):
                    bname = base_lens(lens_name)
                    part = part_of(lens_name)
                    hkeys = ("resid",) if is_resid_lens(bname) else tuple(
                        k for k in ("mlp", "attn") if part in (None, k)
                    )
                    if lens_rule == "legacy_pinv":
                        ctx = FusedLegacyPinvContext(
                            row_meta,
                            group_specs,
                            layers_for(lens_name),
                            hkeys,
                            dev,
                            mean_h=lens_mean_h(lens_name),
                        )
                    else:
                        ctx = FusedRank1Context(
                            row_meta,
                            group_specs,
                            layers_for(lens_name),
                            hkeys,
                            dev,
                            rule=lens_rule,
                            mean_h=lens_mean_h(lens_name),
                        )
                else:
                    ctx = CompactHookContext(row_meta, group_specs, dev)
            else:
                ctx = None
            generated: list[list[int]] = [[] for _ in range(B)]
            finished = [False] * B

            with ExitStack() as st:
                if ctx is not None:
                    if prefill_masks is not None:
                        pm_pad = [[0.0] * (Lmax - len(m)) + m for m in prefill_masks]
                        ctx.pos_gain = torch.tensor(pm_pad, device=dev, dtype=torch.float32).unsqueeze(-1)
                    register_compact_hooks(st, lens_name, ctx)
                with torch.inference_mode():
                    out = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        position_ids=position_ids,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                    cache = out.past_key_values
                    first_logits = out.logits[:, -1, :].float()
                    first_logp = first_logits.log_softmax(-1).cpu()
                    next_tok = sample_next_token(first_logits, sample=sample, temp=temp, top_p=top_p)
                    if ctx is not None and position_mask == "user_only":
                        st.close()
                        ctx = None

                    active_orig = list(range(B))
                    nt_list = next_tok.tolist()
                    for i, orig_r in enumerate(active_orig):
                        t_id = nt_list[i]
                        generated[orig_r].append(t_id)
                        if t_id in EOS:
                            finished[i] = True

                    for step in range(1, max_new):
                        n_fin = sum(finished)
                        if n_fin == len(active_orig):
                            break
                        if n_fin > 0 and (
                            step % args.compact_every == 0 or n_fin >= max(4, len(active_orig) // 4)
                        ):
                            keep = [i for i, f in enumerate(finished) if not f]
                            keep_t = torch.tensor(keep, device=dev, dtype=torch.long)
                            compact_cache(cache, keep_t)
                            attention_mask = attention_mask.index_select(0, keep_t)
                            cur_pos = cur_pos.index_select(0, keep_t)
                            next_tok = next_tok.index_select(0, keep_t)
                            active_orig = [active_orig[i] for i in keep]
                            finished = [False] * len(keep)
                            if ctx is not None:
                                if isinstance(ctx, (FusedLegacyPinvContext, FusedRank1Context)):
                                    ctx.compact(keep_t)
                                else:
                                    ctx.compact(keep)

                        cur_b = len(active_orig)
                        attention_mask = torch.cat(
                            [attention_mask, torch.ones((cur_b, 1), device=dev, dtype=attention_mask.dtype)],
                            dim=1,
                        )
                        cur_pos = cur_pos + 1
                        if ctx is not None and position_mask != "all":
                            ctx.pos_gain = decode_step_gain(position_mask, decode_step_offset + step)
                        out = model(
                            input_ids=next_tok.unsqueeze(1),
                            attention_mask=attention_mask,
                            position_ids=cur_pos,
                            past_key_values=cache,
                            use_cache=True,
                            logits_to_keep=1,
                        )
                        step_logits = out.logits[:, -1, :].float()
                        next_tok = sample_next_token(step_logits, sample=sample, temp=temp, top_p=top_p)
                        nt_list = next_tok.tolist()
                        for i, orig_r in enumerate(active_orig):
                            if not finished[i]:
                                t_id = nt_list[i]
                                generated[orig_r].append(t_id)
                                if t_id in EOS:
                                    finished[i] = True
                    del cache, out, ctx

            return [cut(r) for r in generated], first_logp

        def generate_batched(
            prompt_id_lists: list[list[int]],
            max_new: int,
            *,
            lens_name: str | None = None,
            row_meta: list[tuple[object, float]] | None = None,
            group_specs: dict[object, tuple[dict, int, bool, bool]] | None = None,
            prefill_masks: list[list[float]] | None = None,
            decode_step_offset: int = 0,
            sample: bool = False,
            temp: float | None = None,
            top_p: float | None = None,
            seed: int | None = None,
            cap_batch_rows: int | None = None,
        ) -> tuple[list[list[int]], torch.Tensor]:
            nonlocal max_batch_rows, oom_events, total_gen_tokens
            n_total = len(prompt_id_lists)
            all_rows: list[list[int]] = []
            all_logps: list[torch.Tensor] = []
            offset = 0
            chunk_idx = 0
            local_bs = min(max_batch_rows, cap_batch_rows) if cap_batch_rows is not None else max_batch_rows
            while offset < n_total:
                end = min(n_total, offset + local_bs)
                sub_prompts = prompt_id_lists[offset:end]
                sub_meta = row_meta[offset:end] if row_meta is not None else None
                sub_masks = prefill_masks[offset:end] if prefill_masks is not None else None
                sub_seed = (seed + chunk_idx) if seed is not None else None
                try:
                    rows, logp = generate_one_chunk(
                        sub_prompts,
                        max_new,
                        lens_name=lens_name,
                        row_meta=sub_meta,
                        group_specs=group_specs,
                        prefill_masks=sub_masks,
                        decode_step_offset=decode_step_offset,
                        sample=sample,
                        temp=temp,
                        top_p=top_p,
                        seed=sub_seed,
                    )
                    all_rows.extend(rows)
                    all_logps.append(logp)
                    total_gen_tokens += sum(len(r) for r in rows)
                    offset = end
                    chunk_idx += 1
                except torch.cuda.OutOfMemoryError:
                    oom_events += 1
                    gc.collect()
                    torch.cuda.empty_cache()
                    cur_n = end - offset
                    new_bs = max(1, cur_n // 2)
                    if new_bs == cur_n:
                        raise
                    print(f"[OOM #{oom_events}] halving local_bs: {local_bs} -> {new_bs} (cap={cap_batch_rows})", flush=True)
                    local_bs = new_bs
                    # Only lower global max_batch_rows if this was a normal (non-capped) generation call
                    if cap_batch_rows is None:
                        max_batch_rows = min(max_batch_rows, new_bs)
            return all_rows, torch.cat(all_logps, dim=0)

        model_path = Path(args.model_dir)
        model_label = (
            model_path.parent.parent.name.removeprefix("models--").replace("--", "/")
            if model_path.parent.name == "snapshots"
            else model_path.name
        )
        n_bundle_lenses = sum(
            1 for k, v in J_cpu.items() if k not in ("layers", "meta", "stats", "norm_w", "mean_h") and isinstance(v, dict)
        )
        # Initialize run.md log
        run_lines = [
            f"# Local Unseen-Concept Eval Run Log (`{args.stage}_{args.tag}`)",
            "",
            f"- **GPU:** {gpu_name} ({total_vram_gb:.1f} GB VRAM)",
            f"- **Model:** {model_label} bf16 ({model_vram_gb:.2f} GB VRAM), {n_bundle_lenses}-lens fp16 bundle on CPU RAM",
            f"- **Items:** {len(items)} total ({len(done_items)} resumed, {len(pending)} pending)",
            f"- **Plan:** lenses={list(active_lenses)}, rule={edit_rule}, position_mask={position_mask}, T={sample_temp}, top_p={sample_top_p}, n_samples={n_samples}, max_new={new_tokens_cfg}",
            f"- **Batching:** prompts_per_batch={args.prompts_per_batch}, max_batch_rows={max_batch_rows}, compact_every={args.compact_every}",
            "",
            "| Batch | Items | Elapsed (s) | Tok/s | Peak VRAM (GB) | OOMs | Forced | GPU Snapshot |",
            "|--:|:--|--:|--:|--:|--:|--:|:--|",
        ]
        run_md_path.write_text("\n".join(run_lines) + "\n")

        # Process pending items in groups of prompts_per_batch
        for g_idx in range(0, len(pending), ppb):
            batch_items = pending[g_idx : g_idx + ppb]
            tb = time.perf_counter()
            tok_before = total_gen_tokens
            forced_before = total_forced_cuts

            # Initialize output records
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

            # Group by mode (usually only "on")
            modes_present = sorted({m for it in batch_items for m in plan["modes"][it["name"]]})
            for mode in modes_present:
                mode_items = [it for it in batch_items if mode in plan["modes"][it["name"]]]
                rendered_by_item = {
                    it["name"]: uc.render_prompt(it, tok, tools, think=mode == "on")
                    for it in mode_items
                }
                opens_think_by_item = {
                    name: r.rstrip().endswith("<think>") for name, r in rendered_by_item.items()
                }
                prompt_ids_by_item = {
                    name: tok.encode(r, add_special_tokens=False)
                    for name, r in rendered_by_item.items()
                }
                user_mask_by_item: dict[str, list[float]] = {}
                if position_mask != "all":
                    for it in mode_items:
                        m_vec = user_token_mask(rendered_by_item[it["name"]], it["user"], tok)
                        assert len(m_vec) == len(prompt_ids_by_item[it["name"]]), it["name"]
                        user_mask_by_item[it["name"]] = m_vec

                # 1. Clean baseline generation (batched across batch_items)
                clean_prompts = []
                for it in mode_items:
                    p = prompt_ids_by_item[it["name"]]
                    if not it["unchanged"]:
                        recs[it["name"]].setdefault("prompt_control_hits", {})[mode] = uc.prompt_control_hits(p, control_ids)
                    for _ in range(n_samples):
                        clean_prompts.append(p)
                clean_seed = (
                    zlib.crc32(f"{mode_items[0]['name']}|{mode}|clean".encode()) & 0x7FFFFFFF
                    if do_sample
                    else None
                )
                clean_rows, clean_first_all = generate_batched(
                    clean_prompts,
                    new_tokens_cfg[mode],
                    sample=do_sample,
                    temp=sample_temp,
                    top_p=sample_top_p,
                    seed=clean_seed,
                )

                # Force-cut any clean rows that hit limit without </think>
                clean_forced: dict[int, str] = {}
                if do_force and mode == "on":
                    ks = [
                        k for k, r in enumerate(clean_rows)
                        if len(r) >= new_tokens_cfg[mode] and "</think>" not in text(r)
                    ]
                    if ks:
                        fc_prompts = [clean_prompts[k] + clean_rows[k] + force_ids for k in ks]
                        fc_out, _ = generate_batched(fc_prompts, FORCE_TOKENS, sample=False, cap_batch_rows=8)
                        for k, o in zip(ks, fc_out):
                            iname_k = mode_items[k // n_samples]["name"]
                            clean_forced[k] = text(clean_rows[k] + force_ids + o, opens_think=opens_think_by_item[iname_k])
                        total_forced_cuts += len(ks)

                clean_first_by_item: dict[str, torch.Tensor] = {}
                for ii, it in enumerate(mode_items):
                    base_k = ii * n_samples
                    ot = opens_think_by_item[it["name"]]
                    clean_first_by_item[it["name"]] = clean_first_all[base_k]
                    rec = recs[it["name"]]
                    rec["clean"][mode] = {
                        "reply": clean_forced.get(base_k, text(clean_rows[base_k], opens_think=ot)),
                        "forced": base_k in clean_forced,
                        "n_tokens": len(clean_rows[base_k]),
                        "top5_first": top5(clean_first_all[base_k]),
                        "follow_up": "",
                    }
                    if n_samples > 1:
                        rec["clean"][mode]["samples"] = [
                            {
                                "reply": clean_forced.get(base_k + s, text(clean_rows[base_k + s], opens_think=ot)),
                                "forced": (base_k + s) in clean_forced,
                                "n_tokens": len(clean_rows[base_k + s]),
                            }
                            for s in range(n_samples)
                        ]
                    rec["edits"][mode] = {}
                    rec["follow_up"][mode] = {}

                # 2. Held edits per lens (batched across mode_items!)
                for lens in active_lenses:
                    t_lens = time.perf_counter()
                    tok_lens_before = total_gen_tokens
                    methods = (
                        plan["methods"][lens] if isinstance(plan["methods"], dict) else plan["methods"]
                    )
                    alphas = tuple(plan["alphas"][mode][lens])

                    # 2. Held edits per lens (batched across mode_items; supports --lazy-controls!)
                    item_by_name = {it["name"]: it for it in mode_items}
                    group_specs: dict[object, tuple[dict, int, bool, bool]] = {}
                    for it in mode_items:
                        src_ids = [tid(t) for t in it["src"]]
                        tgt_ids = [tid(t) for t in it["tgt"]]
                        specs = {
                            "edit": (src_ids, tgt_ids[0], True, True),
                            "ctrl_only": (src_ids, tgt_ids[0], False, True),
                            "ctrl_table": (src_ids, table_id, True, True),
                            "ctrl_random": (rand_src, table_id, True, True),
                            "add_only": (src_ids, tgt_ids[0], True, False),
                        }
                        for m in methods:
                            s_ids, t_id, add, remove = specs[m]
                            gkey = (it["name"], m)
                            group_specs[gkey] = (build_lens_basis_gpu(lens, s_ids, t_id), len(s_ids), add, remove)

                    for it in mode_items:
                        rec = recs[it["name"]]
                        for s in range(n_samples):
                            lkey = f"{lens}:s{s}" if n_samples > 1 else lens
                            rec["edits"][mode][lkey] = {m: {} for m in methods}
                        rec["follow_up"][mode][lens] = {str(a): "" for a in alphas}

                    def _run_rows(
                        sub_prompts: list[list[int]],
                        sub_meta: list[tuple[object, float]],
                        sub_idx: list[tuple[str, int, str, float]],
                        seed_tag: str,
                    ) -> None:
                        if not sub_prompts:
                            return
                        sub_seed = (
                            zlib.crc32(f"{mode_items[0]['name']}|{mode}|{lens}|{seed_tag}".encode()) & 0x7FFFFFFF
                            if do_sample
                            else None
                        )
                        sub_masks = (
                            [user_mask_by_item[iname] for iname, _s, _m, _a in sub_idx]
                            if position_mask != "all"
                            else None
                        )
                        sub_rows, sub_first_all = generate_batched(
                            sub_prompts,
                            new_tokens_cfg[mode],
                            lens_name=lens,
                            row_meta=sub_meta,
                            group_specs=group_specs,
                            prefill_masks=sub_masks,
                            sample=do_sample,
                            temp=sample_temp,
                            top_p=sample_top_p,
                            seed=sub_seed,
                        )
                        sub_forced: dict[int, str] = {}
                        if do_force and mode == "on":
                            ks = [
                                k for k, r in enumerate(sub_rows)
                                if len(r) >= new_tokens_cfg[mode] and "</think>" not in text(r)
                            ]
                            if ks:
                                fc_prompts = [sub_prompts[k] + sub_rows[k] + force_ids for k in ks]
                                fc_meta = [sub_meta[k] for k in ks]
                                fc_masks = None
                                if position_mask == "user_only":
                                    fc_masks = [
                                        user_mask_by_item[sub_idx[k][0]] + [0.0] * (len(sub_rows[k]) + len(force_ids))
                                        for k in ks
                                    ]
                                elif position_mask == "user_ramp32":
                                    fc_masks = [
                                        user_mask_by_item[sub_idx[k][0]]
                                        + [decode_step_gain("user_ramp32", i + 1) for i in range(len(sub_rows[k]))]
                                        + [1.0] * len(force_ids)
                                        for k in ks
                                    ]
                                fc_out, _ = generate_batched(
                                    fc_prompts,
                                    FORCE_TOKENS,
                                    lens_name=lens,
                                    row_meta=fc_meta,
                                    group_specs=group_specs,
                                    prefill_masks=fc_masks,
                                    decode_step_offset=(32 if position_mask == "user_ramp32" else 0),
                                    sample=False,
                                    cap_batch_rows=8,
                                )
                                for k, o in zip(ks, fc_out):
                                    iname_k = sub_idx[k][0]
                                    sub_forced[k] = text(sub_rows[k] + force_ids + o, opens_think=opens_think_by_item[iname_k])
                                nonlocal total_forced_cuts
                                total_forced_cuts += len(ks)
                        for k, (iname, s, m, a) in enumerate(sub_idx):
                            clean_first = clean_first_by_item[iname]
                            kl = float((clean_first.exp() * (clean_first - sub_first_all[k])).sum())
                            lkey = f"{lens}:s{s}" if n_samples > 1 else lens
                            recs[iname]["edits"][mode][lkey][m][str(a)] = {
                                "reply": sub_forced.get(k, text(sub_rows[k], opens_think=opens_think_by_item[iname])),
                                "forced": k in sub_forced,
                                "n_tokens": len(sub_rows[k]),
                                "kl_first": round(kl, 3),
                                "top1_first": tok.decode([int(sub_first_all[k].argmax())]),
                            }

                    ctrl_methods = [m for m in methods if m != "edit"]
                    total_rows_run = 0
                    if lazy_controls and "edit" in methods and ctrl_methods:
                        ep, em, ei = [], [], []
                        for it in mode_items:
                            p = prompt_ids_by_item[it["name"]]
                            for s in range(n_samples):
                                for a in alphas:
                                    ep.append(p)
                                    em.append(((it["name"], "edit"), float(a)))
                                    ei.append((it["name"], s, "edit", float(a)))
                        _run_rows(ep, em, ei, "edit")
                        total_rows_run += len(ep)

                        cp, cm_meta, ci = [], [], []
                        for iname, s, _m, a in ei:
                            lkey = f"{lens}:s{s}" if n_samples > 1 else lens
                            erep = recs[iname]["edits"][mode][lkey]["edit"][str(a)]["reply"]
                            if uc.needs_controls(erep, item_by_name[iname]):
                                p = prompt_ids_by_item[iname]
                                for cm in ctrl_methods:
                                    cp.append(p)
                                    cm_meta.append(((iname, cm), a))
                                    ci.append((iname, s, cm, a))
                            else:
                                for cm in ctrl_methods:
                                    recs[iname]["edits"][mode][lkey][cm][str(a)] = {
                                        "reply": "",
                                        "forced": False,
                                        "n_tokens": 0,
                                        "kl_first": 0.0,
                                        "top1_first": "",
                                        "skipped_lazy": True,
                                    }
                        _run_rows(cp, cm_meta, ci, "ctrls")
                        total_rows_run += len(cp)
                    else:
                        edit_prompts: list[list[int]] = []
                        row_meta: list[tuple[object, float]] = []
                        row_index_map: list[tuple[str, int, str, float]] = []
                        for it in mode_items:
                            p = prompt_ids_by_item[it["name"]]
                            for s in range(n_samples):
                                for m in methods:
                                    gkey = (it["name"], m)
                                    for a in alphas:
                                        edit_prompts.append(p)
                                        row_meta.append((gkey, float(a)))
                                        row_index_map.append((it["name"], s, m, float(a)))
                        _run_rows(edit_prompts, row_meta, row_index_map, "all")
                        total_rows_run = len(edit_prompts)

                    # Release per-batch GPU bases
                    del group_specs
                    torch.cuda.empty_cache()
                    dt_l = time.perf_counter() - t_lens
                    tok_l = total_gen_tokens - tok_lens_before
                    print(
                        f"  batch {g_idx // ppb + 1} lens={lens:12s} rows={total_rows_run:3d} | "
                        f"{dt_l:.1f}s | {tok_l / max(dt_l, 1e-6):.0f} tok/s | "
                        f"peak {torch.cuda.max_memory_allocated() / (1024**3):.2f} GB",
                        flush=True,
                    )

            dt = time.perf_counter() - tb
            tok_batch = total_gen_tokens - tok_before
            forced_batch = total_forced_cuts - forced_before
            peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
            tps = tok_batch / max(dt, 1e-6)
            snap = gpu_util_snapshot()

            with ckpt_path.open("a") as f:
                for it in batch_items:
                    rec = recs[it["name"]]
                    rec["max_batch_rows"] = max_batch_rows
                    rec["elapsed_s"] = round(dt / len(batch_items), 1)
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    done_items[it["name"]] = rec

            names_str = ", ".join(it["name"] for it in batch_items)
            row_md = f"| {g_idx // ppb + 1} | {names_str} | {dt:.1f} | {tps:.0f} | {peak_gb:.2f} | {oom_events} | {forced_batch} | {snap} |"
            with run_md_path.open("a") as f:
                f.write(row_md + "\n")
            done_n = len(done_items)
            rem = len(items) - done_n
            rate_s = (time.perf_counter() - t_start) / max(1, done_n - (len(items) - len(pending)))
            eta_m = rem * rate_s / 60.0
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
            f"- **Total generated tokens:** {total_gen_tokens:,} ({total_gen_tokens / max(total_s, 1e-6):.0f} tok/s overall)",
            f"- **Peak GPU VRAM allocated:** {peak_gb:.2f} / {total_vram_gb:.1f} GB ({100.0 * peak_gb / total_vram_gb:.0f}%)",
            f"- **OOM events:** {oom_events} (final max_batch_rows={max_batch_rows})",
            f"- **Forced cuts:** {total_forced_cuts}",
            f"- **Output:** `{out_path}`",
        ]
        with run_md_path.open("a") as f:
            f.write("\n".join(summary) + "\n")

    # Assemble final curve JSON
    out = {
        "config": {
            "stage": args.stage,
            "runner": "local_rtx3090",
            "layers": LAYERS,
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
