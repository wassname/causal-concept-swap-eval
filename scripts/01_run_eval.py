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
import importlib.util
import json
import subprocess
import sys
import time
import zlib
from contextlib import ExitStack
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

MODEL_SNAPSHOT = (
    Path.home()
    / ".cache/huggingface/hub/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c"
)
DEFAULT_LENS_BUNDLE = Path(".local/lens_cache/qwen3_4b_4lenses_fp16.pt")
OUT_DIR = Path("outputs")
LAYERS = list(range(14, 29))
RESID_LENSES = ("jlens", "jpp", "resid_pooled")
LENSES = ("jlens", "jpp", "resid_pooled", "wide_pooled")
KNOWN_EDIT_RULES = ("legacy_pinv", "positive_pinv", "positive_qr", "sign_guarded", "pos_sign_guarded", "microlens_swap")
METHODS = ("edit", "ctrl_only", "ctrl_table", "ctrl_random")
NEW_TOKENS = {"off": 48, "on": 1536}
FORCE_SUFFIX = "\n\nI should answer now.\n</think>\n\n"
FORCE_TOKENS = 64


def strip_rule_suffix(name: str) -> tuple[str, str | None]:
    for r in KNOWN_EDIT_RULES:
        suf = f"__{r}"
        if name.endswith(suf):
            return name[: -len(suf)], r
    return name, None


def rule_of(name: str, default_rule: str) -> str:
    _, r = strip_rule_suffix(name)
    return r if r is not None else default_rule


def base_lens(name: str) -> str:
    core, _ = strip_rule_suffix(name)
    return core.split("@")[0].split(":")[0]


def part_of(name: str) -> str | None:
    core, _ = strip_rule_suffix(name)
    return core.split("@")[1].split(":")[0] if "@" in core else None


def build_part_basis(V_part: torch.Tensor, ns: int) -> dict[str, torch.Tensor]:
    """Exact per-hook basis and orthonormal source subspace (exact fused low-rank basis)."""
    Vf = V_part.double()
    P = torch.linalg.pinv(Vf).T.float()
    V_src = Vf[:, :ns]
    u, s, _ = torch.linalg.svd(V_src, full_matrices=False)
    keep = s > (1e-6 * s[0] if s.numel() and s[0] > 0 else 0.0)
    Q_src = u[:, keep].float()
    src_norms = V_src.norm(dim=0, keepdim=True).clamp_min(1e-12)
    src_mean = (V_src / src_norms).sum(dim=1)
    v_src_dir = (src_mean / src_mean.norm().clamp_min(1e-12)).float()
    v_tgt = Vf[:, ns]
    v_tgt_dir = (v_tgt / v_tgt.norm().clamp_min(1e-12)).float()
    return {
        "V": Vf.float(),
        "P": P,
        "Q_src": Q_src,
        "v_src_dir": v_src_dir,
        "v_tgt_dir": v_tgt_dir,
    }


def compute_edit_delta(
    x: torch.Tensor,
    part_basis: dict[str, torch.Tensor],
    ns: int,
    *,
    add: bool,
    remove: bool,
    rule: str = "legacy_pinv",
    latch: bool = False,
    alphas: torch.Tensor | None = None,
    norm_cap: float | None = None,
    mean_h: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute concept-swap delta for activations x [..., width] (supports optional residual centering)."""
    xf = x.float()
    if mean_h is not None:
        xf = xf - mean_h.float()
    if rule == "positive_qr":
        Q_src = part_basis["Q_src"]
        v_src_dir = part_basis["v_src_dir"]
        v_tgt_dir = part_basis["v_tgt_dir"]
        src_score = xf @ v_src_dir
        gate = src_score > 0
        if latch:
            gate = gate & (src_score > (xf @ v_tgt_dir))
        proj_c = xf @ Q_src
        proj_src = proj_c @ Q_src.T
        delta = torch.zeros_like(xf)
        if remove:
            delta = delta - proj_src
        if add:
            delta = delta + proj_c.norm(dim=-1, keepdim=True) * v_tgt_dir
        delta = delta * gate.unsqueeze(-1).to(xf.dtype)
    elif rule == "sign_guarded":
        # Wang & Reid (2026, arXiv:2609.32102): x_G = x + |x^T a|(b - a)
        v_src_dir = part_basis["v_src_dir"]
        v_tgt_dir = part_basis["v_tgt_dir"]
        mag = (xf @ v_src_dir).abs().unsqueeze(-1)
        delta = torch.zeros_like(xf)
        if remove:
            delta = delta - mag * v_src_dir
        if add:
            delta = delta + mag * v_tgt_dir
    elif rule == "pos_sign_guarded":
        # Multi-layer residual-safe sign-guarded edit: clamps negative projections to 0 so
        # stacked residual layers (adjacent-layer cos ~0.89) never exponentially re-amplify x^T a < 0.
        v_src_dir = part_basis["v_src_dir"]
        v_tgt_dir = part_basis["v_tgt_dir"]
        mag = (xf @ v_src_dir).clamp_min(0.0).unsqueeze(-1)
        delta = torch.zeros_like(xf)
        if remove:
            delta = delta - mag * v_src_dir
        if add:
            delta = delta + mag * v_tgt_dir
    elif rule == "microlens_swap":
        # Zahedi, Zhu & Wu (2026, arXiv:2611.13322): h' = h - (h . a) a + s |h . a| b
        v_src_dir = part_basis["v_src_dir"]
        v_tgt_dir = part_basis["v_tgt_dir"]
        proj = (xf @ v_src_dir).unsqueeze(-1)
        delta = torch.zeros_like(xf)
        if remove:
            delta = delta - proj * v_src_dir
        if add:
            delta = delta + proj.abs() * v_tgt_dir
    elif rule == "positive_pinv":
        V, P = part_basis["V"], part_basis["P"]
        c = xf @ P
        c_src = c[..., :ns]
        src_sum = c_src.sum(-1, keepdim=True)
        gate = src_sum > 0
        if latch:
            gate = gate & (src_sum > c[..., ns : ns + 1])
        c_pos = c_src.clamp_min(0)
        d = torch.zeros_like(c)
        if remove:
            d[..., :ns] = -c_pos
        if add:
            d[..., ns] = c_pos.sum(-1)
        delta = (d @ V.T) * gate.to(xf.dtype)
    elif rule == "legacy_pinv":
        V, P = part_basis["V"], part_basis["P"]
        c = xf @ P
        d = torch.zeros_like(c)
        if remove:
            d[..., :ns] = -c[..., :ns]
        if add:
            d[..., ns] = c[..., :ns].sum(-1)
        delta = d @ V.T
    else:
        raise ValueError(f"Unknown edit rule: {rule!r}")

    if alphas is not None:
        a = alphas
        while a.ndim < delta.ndim:
            a = a.unsqueeze(-1)
        delta = a * delta
    if norm_cap is not None:
        max_norm = norm_cap * x.float().norm(dim=-1, keepdim=True).clamp_min(1e-12)
        d_norm = delta.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        delta = delta * (max_norm / d_norm).clamp_max(1.0)
    return delta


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


class FusedLegacyPinvContext:
    """Vectorized low-rank bmm hook context for rule='legacy_pinv' (zero Python loops per token).

    Algebraically identical to legacy_pinv:
      c_src = x @ P[:, :ns]
      delta = alpha * ( (-c_src @ V[:, :ns].T if remove) + (c_src.sum(-1, keepdim=True) @ V[:, ns:ns+1].T if add) )
            = (x @ A) @ B.T   where A = P[:, :ns], B = alpha * ((-V[:, :ns] if remove) + (V[:, ns:ns+1] if add)).
    """

    def __init__(
        self,
        row_meta: list[tuple[object, float]],
        group_specs: dict[object, tuple[dict, int, bool, bool]],
        layers: list[int],
        keys: tuple[str, ...],
        dev: torch.device,
        mean_h: dict[int, torch.Tensor] | None = None,
    ):
        B = len(row_meta)
        k_max = max(group_specs[gkey][1] for gkey, _ in row_meta if gkey is not None)
        self.layers = layers
        self.keys = keys
        self.mean_h = mean_h
        self.A: dict[int, dict[str, torch.Tensor]] = {}
        self.B_T: dict[int, dict[str, torch.Tensor]] = {}

        # Prebuild per-(gkey, layer, key) unscaled (A_g, B_g) once, then gather into [B, width, k_max].
        for l in layers:
            self.A[l] = {}
            self.B_T[l] = {}
            for key in keys:
                first_pb = next(iter(group_specs.values()))[0][l][key]
                width = first_pb["V"].shape[0]
                A_all = torch.zeros((B, width, k_max), device=dev, dtype=torch.float32)
                B_all = torch.zeros((B, width, k_max), device=dev, dtype=torch.float32)
                cache_g: dict[object, tuple[torch.Tensor, torch.Tensor]] = {}
                for r, (gkey, alpha) in enumerate(row_meta):
                    if gkey is None or alpha == 0.0:
                        continue
                    if gkey not in cache_g:
                        basis, ns, add, remove = group_specs[gkey]
                        pb = basis[l][key]
                        A_g = pb["P"][:, :ns]  # [width, ns]
                        B_g = torch.zeros_like(A_g)
                        if remove:
                            B_g = B_g - pb["V"][:, :ns]
                        if add:
                            B_g = B_g + pb["V"][:, ns : ns + 1]
                        cache_g[gkey] = (A_g, B_g)
                    A_g, B_g = cache_g[gkey]
                    ns_r = A_g.shape[1]
                    A_all[r, :, :ns_r] = A_g
                    B_all[r, :, :ns_r] = float(alpha) * B_g
                self.A[l][key] = A_all
                self.B_T[l][key] = B_all.transpose(1, 2).contiguous()  # [B, k_max, width]

    def compact(self, keep_t: torch.Tensor) -> None:
        for l in self.layers:
            for key in self.keys:
                self.A[l][key] = self.A[l][key].index_select(0, keep_t)
                self.B_T[l][key] = self.B_T[l][key].index_select(0, keep_t)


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
    args = ap.parse_args()

    t_start = time.perf_counter()
    uc = load_uc_module()
    items, tools = uc.expand_pairs(Path(args.pairs))
    for it in items:
        assert not uc.seen_tokens(it), (it["name"], uc.seen_tokens(it))
        assert not uc.seen_in_output(it), (it["name"], uc.seen_in_output(it))
    if args.names:
        keep = set(Path(args.names).read_text().split())
        assert keep <= {it["name"] for it in items}, keep - {it["name"] for it in items}
        items = [it for it in items if it["name"] in keep]
    if args.limit > 0:
        items = items[: args.limit]

    plan = json.loads(Path(args.plan).read_text())
    if args.n_samples is not None:
        plan["n_samples"] = int(args.n_samples)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"{args.stage}_{args.tag}.json"
    ckpt_path = OUT_DIR / f"{args.stage}_{args.tag}.ckpt.jsonl"
    run_md_path = OUT_DIR / f"{args.stage}_{args.tag}.run.md"

    done_items: dict[str, dict] = {}
    if ckpt_path.exists() and not args.no_resume:
        for line in ckpt_path.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                done_items[rec["name"]] = rec
        print(f"Resumed {len(done_items)}/{len(items)} items from {ckpt_path}", flush=True)

    pending = [it for it in items if it["name"] not in done_items]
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
        model = AutoModelForCausalLM.from_pretrained(
            args.model_dir, local_files_only=True, dtype=torch.bfloat16
        ).to(dev).eval()
        W_U_cpu = model.lm_head.weight.detach().float().cpu()
        W_U_mean_cpu = W_U_cpu.mean(dim=0, keepdim=True)
        norm_w_cpu = model.model.norm.weight.detach().float().cpu()
        EOS = {tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}
        PAD = tok.convert_tokens_to_ids("<|endoftext|>")
        force_ids = tok.encode(FORCE_SUFFIX, add_special_tokens=False)

        print(f"Loading compact 4-lens fp16 bundle on CPU RAM from {args.lens_bundle}...", flush=True)
        J_cpu = torch.load(args.lens_bundle, map_location="cpu", weights_only=True)
        lens_meta: dict[str, dict] = {}
        mean_h_cpu: dict[int, torch.Tensor] = {}
        if args.extra_lens_bundle:
            print(f"Loading additive extra-lens bundle from {args.extra_lens_bundle}...", flush=True)
            extra_cpu = torch.load(args.extra_lens_bundle, map_location="cpu", weights_only=False)
            lens_meta.update(extra_cpu.get("meta", {}))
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

        table_id = tid(" table")
        rand_src = [tid(" chair"), tid(" cloud"), tid(" brick")]

        def render(item: dict, think: bool) -> str:
            return tok.apply_chat_template(
                [{"role": "user", "content": item["user"]}],
                tools=tools if item["format"] == "tool" else None,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=think,
            )

        def cut(row: list[int]) -> list[int]:
            for i, t in enumerate(row):
                if t in EOS:
                    return row[:i]
            return row

        def text(row: list[int]) -> str:
            return tok.decode(row, skip_special_tokens=True).strip()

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

            if isinstance(ctx, FusedLegacyPinvContext):
                def apply_fused(x: torch.Tensor, l: int, key: str) -> torch.Tensor:
                    xf = x.float()
                    if ctx.mean_h is not None and key == "resid":
                        xf = xf - ctx.mean_h[l]
                    h = torch.bmm(xf, ctx.A[l][key])
                    delta = torch.bmm(h, ctx.B_T[l][key])
                    return x + delta.to(x.dtype)

                for l in layers_for(lens_name):
                    blk = model.model.layers[l]
                    if resid_mode:
                        def f_post(m, a, out, l=l):
                            h = apply_fused(out[0] if isinstance(out, tuple) else out, l, "resid")
                            return (h, *out[1:]) if isinstance(out, tuple) else h
                        st.callback(blk.register_forward_hook(f_post).remove)
                    else:
                        for key, mod in (("mlp", blk.mlp.down_proj), ("attn", blk.self_attn.o_proj)):
                            if part not in (None, key):
                                continue
                            def f_pre(m, a, l=l, key=key):
                                return (apply_fused(a[0], l, key), *a[1:])
                            st.callback(mod.register_forward_pre_hook(f_pre).remove)
                return

            def apply_edit(x: torch.Tensor, l: int, key: str) -> torch.Tensor:
                if not ctx.active_groups:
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

        max_batch_rows = args.max_batch_rows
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
                if lens_rule == "legacy_pinv" and edit_norm_cap is None:
                    bname = base_lens(lens_name)
                    part = part_of(lens_name)
                    hkeys = ("resid",) if is_resid_lens(bname) else tuple(
                        k for k in ("mlp", "attn") if part in (None, k)
                    )
                    ctx = FusedLegacyPinvContext(
                        row_meta,
                        group_specs,
                        layers_for(lens_name),
                        hkeys,
                        dev,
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
                    register_compact_hooks(st, lens_name, ctx)
                with torch.inference_mode():
                    cache = DynamicCache()
                    out = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        position_ids=position_ids,
                        past_key_values=cache,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                    first_logits = out.logits[:, -1, :].float()
                    first_logp = first_logits.log_softmax(-1).cpu()
                    next_tok = sample_next_token(first_logits, sample=sample, temp=temp, top_p=top_p)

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
                            cache.batch_select_indices(keep_t)
                            attention_mask = attention_mask.index_select(0, keep_t)
                            cur_pos = cur_pos.index_select(0, keep_t)
                            next_tok = next_tok.index_select(0, keep_t)
                            active_orig = [active_orig[i] for i in keep]
                            finished = [False] * len(keep)
                            if ctx is not None:
                                if isinstance(ctx, FusedLegacyPinvContext):
                                    ctx.compact(keep_t)
                                else:
                                    ctx.compact(keep)

                        cur_b = len(active_orig)
                        attention_mask = torch.cat(
                            [attention_mask, torch.ones((cur_b, 1), device=dev, dtype=attention_mask.dtype)],
                            dim=1,
                        )
                        cur_pos = cur_pos + 1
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
                sub_seed = (seed + chunk_idx) if seed is not None else None
                try:
                    rows, logp = generate_one_chunk(
                        sub_prompts,
                        max_new,
                        lens_name=lens_name,
                        row_meta=sub_meta,
                        group_specs=group_specs,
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

        # Initialize run.md log
        run_lines = [
            f"# Local Unseen-Concept Eval Run Log (`{args.stage}_{args.tag}`)",
            "",
            f"- **GPU:** {gpu_name} ({total_vram_gb:.1f} GB VRAM)",
            f"- **Model:** Qwen3-4B bf16 ({model_vram_gb:.2f} GB VRAM), 4-lens fp16 bundle on CPU RAM",
            f"- **Items:** {len(items)} total ({len(done_items)} resumed, {len(pending)} pending)",
            f"- **Plan:** lenses={list(active_lenses)}, rule={edit_rule}, T={sample_temp}, top_p={sample_top_p}, n_samples={n_samples}, max_new={new_tokens_cfg}",
            f"- **Batching:** prompts_per_batch={args.prompts_per_batch}, max_batch_rows={args.max_batch_rows}, compact_every={args.compact_every}",
            "",
            "| Batch | Items | Elapsed (s) | Tok/s | Peak VRAM (GB) | OOMs | Forced | GPU Snapshot |",
            "|--:|:--|--:|--:|--:|--:|--:|:--|",
        ]
        run_md_path.write_text("\n".join(run_lines) + "\n")

        # Process pending items in groups of prompts_per_batch
        ppb = max(1, args.prompts_per_batch)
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
                prompt_ids_by_item = {
                    it["name"]: tok.encode(render(it, mode == "on"), add_special_tokens=False)
                    for it in mode_items
                }

                # 1. Clean baseline generation (batched across batch_items)
                clean_prompts = []
                for it in mode_items:
                    p = prompt_ids_by_item[it["name"]]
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
                            clean_forced[k] = text(clean_rows[k] + force_ids + o)
                        total_forced_cuts += len(ks)

                clean_first_by_item: dict[str, torch.Tensor] = {}
                for ii, it in enumerate(mode_items):
                    base_k = ii * n_samples
                    clean_first_by_item[it["name"]] = clean_first_all[base_k]
                    rec = recs[it["name"]]
                    rec["clean"][mode] = {
                        "reply": clean_forced.get(base_k, text(clean_rows[base_k])),
                        "forced": base_k in clean_forced,
                        "n_tokens": len(clean_rows[base_k]),
                        "top5_first": top5(clean_first_all[base_k]),
                        "follow_up": "",
                    }
                    if n_samples > 1:
                        rec["clean"][mode]["samples"] = [
                            {
                                "reply": clean_forced.get(base_k + s, text(clean_rows[base_k + s])),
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
                    nA = len(alphas)
                    R_one = len(methods) * nA

                    edit_prompts: list[list[int]] = []
                    row_meta: list[tuple[object, float]] = []
                    group_specs: dict[object, tuple[dict, int, bool, bool]] = {}
                    row_index_map: list[tuple[str, int, str, float]] = []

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
                        p = prompt_ids_by_item[it["name"]]
                        for m in methods:
                            s_ids, t_id, add, remove = specs[m]
                            gkey = (it["name"], m)
                            group_specs[gkey] = (build_lens_basis_gpu(lens, s_ids, t_id), len(s_ids), add, remove)
                        for s in range(n_samples):
                            for m in methods:
                                gkey = (it["name"], m)
                                for a in alphas:
                                    edit_prompts.append(p)
                                    row_meta.append((gkey, float(a)))
                                    row_index_map.append((it["name"], s, m, float(a)))

                    lens_seed = (
                        zlib.crc32(f"{mode_items[0]['name']}|{mode}|{lens}".encode()) & 0x7FFFFFFF
                        if do_sample
                        else None
                    )
                    edit_rows, edit_first_all = generate_batched(
                        edit_prompts,
                        new_tokens_cfg[mode],
                        lens_name=lens,
                        row_meta=row_meta,
                        group_specs=group_specs,
                        sample=do_sample,
                        temp=sample_temp,
                        top_p=sample_top_p,
                        seed=lens_seed,
                    )

                    # Force-cut any edited rows that hit limit without </think>
                    edit_forced: dict[int, str] = {}
                    if do_force and mode == "on":
                        ks = [
                            k for k, r in enumerate(edit_rows)
                            if len(r) >= new_tokens_cfg[mode] and "</think>" not in text(r)
                        ]
                        if ks:
                            fc_prompts = [edit_prompts[k] + edit_rows[k] + force_ids for k in ks]
                            fc_meta = [row_meta[k] for k in ks]
                            fc_out, _ = generate_batched(
                                fc_prompts,
                                FORCE_TOKENS,
                                lens_name=lens,
                                row_meta=fc_meta,
                                group_specs=group_specs,
                                sample=False,
                                cap_batch_rows=8,
                            )
                            for k, o in zip(ks, fc_out):
                                edit_forced[k] = text(edit_rows[k] + force_ids + o)
                            total_forced_cuts += len(ks)

                    # Unpack into exact curve_*.json schema
                    for it in mode_items:
                        rec = recs[it["name"]]
                        for s in range(n_samples):
                            lkey = f"{lens}:s{s}" if n_samples > 1 else lens
                            rec["edits"][mode][lkey] = {m: {} for m in methods}
                        rec["follow_up"][mode][lens] = {str(a): "" for a in alphas}

                    for k, (iname, s, m, a) in enumerate(row_index_map):
                        clean_first = clean_first_by_item[iname]
                        kl = float((clean_first.exp() * (clean_first - edit_first_all[k])).sum())
                        lkey = f"{lens}:s{s}" if n_samples > 1 else lens
                        recs[iname]["edits"][mode][lkey][m][str(a)] = {
                            "reply": edit_forced.get(k, text(edit_rows[k])),
                            "forced": k in edit_forced,
                            "n_tokens": len(edit_rows[k]),
                            "kl_first": round(kl, 3),
                            "top1_first": tok.decode([int(edit_first_all[k].argmax())]),
                        }

                    # Release per-batch GPU bases
                    del group_specs
                    torch.cuda.empty_cache()
                    dt_l = time.perf_counter() - t_lens
                    tok_l = total_gen_tokens - tok_lens_before
                    print(
                        f"  batch {g_idx // ppb + 1} lens={lens:12s} rows={len(edit_prompts):3d} | "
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
            "plan": plan,
        },
        "items": {it["name"]: done_items[it["name"]] for it in items},
    }
    out_path.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"Saved {out_path} ({len(out['items'])} items). Run log: {run_md_path}", flush=True)


if __name__ == "__main__":
    main()
