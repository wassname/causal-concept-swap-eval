"""Deep rollout engine: CPU lens bundles, KV-cache compaction, fused hooks, and batched generation."""

from __future__ import annotations

import gc
import subprocess
import time
import zlib
from contextlib import ExitStack
from pathlib import Path

import torch

from causal_concept_swap import items as uc
from causal_concept_swap.editing import (
    FUSED_RANK1_RULES,
    FusedLegacyPinvContext,
    FusedRank1Context,
    base_lens,
    build_part_basis,
    compute_edit_delta,
    decode_step_gain,
    part_of,
    rule_of,
)

LAYERS = list(range(14, 29))
RESID_LENSES = ("jlens", "jpp", "resid_pooled")
LENSES = ("jlens", "jpp", "resid_pooled", "wide_pooled")
METHODS = ("edit", "ctrl_only", "ctrl_table", "ctrl_random")
NEW_TOKENS = {"off": 48, "on": 1536}
FORCE_SUFFIX = "\n\nI should answer now.\n</think>\n\n"
FORCE_TOKENS = 64


def resolve_model_label(model_dir: Path | str) -> str:
    """Derive a human-readable model label from a HuggingFace snapshot path or local directory."""
    model_path = Path(model_dir)
    if model_path.parent.name == "snapshots":
        return model_path.parent.parent.name.removeprefix("models--").replace("--", "/")
    return model_path.name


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
    except (OSError, subprocess.SubprocessError, IndexError):
        return "nvidia-smi unavailable"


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


class LensBundle:
    """CPU-resident fp16 lens matrices plus unembedding/RMSNorm gain for per-item GPU basis construction."""

    _META_KEYS = frozenset({"layers", "meta", "stats", "norm_w", "mean_h", "fit_info"})

    def __init__(
        self,
        model,
        dev: torch.device,
        lens_bundle: str | Path,
        extra_lens_bundle: str | Path | list[str | Path] | tuple[str | Path, ...] = "",
    ):
        self.dev = dev
        self.W_U_cpu = model.lm_head.weight.detach().float().cpu()
        self.W_U_mean_cpu = self.W_U_cpu.mean(dim=0, keepdim=True)
        norm_mod = model.model.norm
        norm_w_cpu = norm_mod.weight.detach().float().cpu()
        if "Qwen3_5" in type(norm_mod).__name__ or "Gemma" in type(norm_mod).__name__:
            norm_w_cpu = norm_w_cpu + 1.0
        self.norm_w_cpu = norm_w_cpu

        print(f"Loading lens bundle on CPU RAM from {lens_bundle}...", flush=True)
        self.J_cpu = torch.load(lens_bundle, map_location="cpu", weights_only=True)
        self.lens_meta: dict[str, dict] = {}
        if isinstance(self.J_cpu.get("meta"), dict):
            self.lens_meta.update(self.J_cpu["meta"])
        mean_h_cpu: dict[int, torch.Tensor] = {}
        if isinstance(self.J_cpu.get("mean_h"), dict):
            mean_h_cpu = {int(layer): t.float().cpu() for layer, t in self.J_cpu["mean_h"].items()}

        extras = [extra_lens_bundle] if isinstance(extra_lens_bundle, (str, Path)) else list(extra_lens_bundle)
        for extra_path in extras:
            if not extra_path:
                continue
            print(f"Loading additive extra-lens bundle from {extra_path}...", flush=True)
            extra_cpu = torch.load(extra_path, map_location="cpu", weights_only=True)
            if isinstance(extra_cpu.get("meta"), dict):
                self.lens_meta.update(extra_cpu["meta"])
            if "centered_jpp" in self.lens_meta:
                self.lens_meta["gain_centered_jpp"] = {**self.lens_meta["centered_jpp"], "fold_norm_w": True}
            if "mean_h" in extra_cpu and isinstance(extra_cpu["mean_h"], dict):
                mean_h_cpu = {int(layer): t.float().cpu() for layer, t in extra_cpu["mean_h"].items()}
            for k, v in extra_cpu.items():
                if k not in self._META_KEYS and isinstance(v, dict):
                    self.J_cpu[k] = v
            del extra_cpu

        self.mean_h_gpu: dict[int, torch.Tensor] = {layer: t.to(dev) for layer, t in mean_h_cpu.items()}

    @property
    def n_lenses(self) -> int:
        return sum(1 for k, v in self.J_cpu.items() if k not in self._META_KEYS and isinstance(v, dict))

    def layers_for(self, name: str, raw_layers) -> list[int]:
        if raw_layers is None:
            if self is not None:
                meta_layers = self.lens_meta.get(base_lens(name), {}).get("layers")
                if meta_layers is not None:
                    return list(meta_layers)
            return list(LAYERS)
        if isinstance(raw_layers, dict):
            return list(raw_layers.get(name, raw_layers.get(base_lens(name), LAYERS)))
        return list(raw_layers)

    def space_of(self, bname: str) -> str:
        """Return hook space: 'resid', 'q_proj', 'k_proj', 'v_proj', 'kv_proj', or 'wide' (pre-proj mlp+attn)."""
        meta = self.lens_meta.get(bname, {})
        if "space" in meta:
            space = meta["space"]
            if space not in ("resid", "wide", "q_proj", "k_proj", "v_proj", "kv_proj"):
                raise ValueError(f"Unsupported lens space {space!r} for {bname!r}")
            return space
        if bname in RESID_LENSES:
            return "resid"
        mat_key = meta.get("base", bname)
        sample_l = next(iter(self.J_cpu[mat_key]))
        return "resid" if self.J_cpu[mat_key][sample_l].shape[1] == self.W_U_cpu.shape[1] else "wide"

    def is_resid_lens(self, bname: str) -> bool:
        return self.space_of(bname) == "resid"

    def mean_h_for(self, lens_name: str) -> dict[int, torch.Tensor] | None:
        meta = self.lens_meta.get(base_lens(lens_name), {})
        if meta.get("use_mean_h", False):
            assert self.mean_h_gpu, f"Lens {lens_name!r} requires mean_h in extra lens bundle"
            return self.mean_h_gpu
        return None

    def build_basis_gpu(
        self,
        lens_name: str,
        src_ids: list[int],
        tgt_id: int,
        *,
        raw_layers,
        model_layers,
    ) -> dict:
        """Compute tiny per-layer bases on CPU from the CPU bundle and transfer only small bases to GPU."""
        bname = base_lens(lens_name)
        part = part_of(lens_name)
        meta = self.lens_meta.get(bname, {})
        mat_key = meta.get("base", bname)
        U = self.W_U_cpu[src_ids + [tgt_id]]  # [K, d_model]
        if meta.get("center_unembed", False):
            U = U - self.W_U_mean_cpu
        if meta.get("fold_norm_w", False):
            U = U * self.norm_w_cpu.unsqueeze(0)
        ns = len(src_ids)
        space = self.space_of(bname)
        out = {}
        for layer in self.layers_for(lens_name, raw_layers):
            J_l = self.J_cpu[mat_key][layer].float()
            V = (U @ J_l).T  # [width, K]
            if meta.get("normalize_cols", False):
                V = V / V.norm(dim=0, keepdim=True).clamp_min(1e-12)
            if space in ("resid", "q_proj", "k_proj", "v_proj"):
                pb = build_part_basis(V, ns)
                out[layer] = {space: {k: v.to(self.dev) for k, v in pb.items()}}
            elif space == "kv_proj":
                kw = model_layers[layer].self_attn.k_proj.out_features
                out[layer] = {
                    "k_proj": {k: v.to(self.dev) for k, v in build_part_basis(V[:kw], ns).items()},
                    "v_proj": {k: v.to(self.dev) for k, v in build_part_basis(V[kw:], ns).items()},
                }
            else:
                mw = model_layers[layer].mlp.down_proj.in_features
                layer_bases = {}
                if part in (None, "mlp"):
                    pb = build_part_basis(V[:mw], ns)
                    layer_bases["mlp"] = {k: v.to(self.dev) for k, v in pb.items()}
                if part in (None, "attn"):
                    pb = build_part_basis(V[mw:], ns)
                    layer_bases["attn"] = {k: v.to(self.dev) for k, v in pb.items()}
                out[layer] = layer_bases
        return out


class RolloutRunner:
    """Batched GPU evaluator with KV-cache compaction, OOM halving, fused hooks, and position masks."""

    def __init__(
        self,
        model,
        tok,
        bundle: LensBundle,
        plan: dict,
        *,
        dev: torch.device,
        max_batch_rows: int,
        compact_every: int,
        position_mask: str,
    ):
        self.model = model
        self.tok = tok
        self.bundle = bundle
        self.plan = plan
        self.dev = dev
        self.max_batch_rows = max_batch_rows
        self.compact_every = compact_every
        self.position_mask = position_mask

        self.edit_rule = plan.get("edit_rule", "legacy_pinv")
        self.edit_latch = bool(plan.get("latch", False))
        self.edit_norm_cap = plan.get("norm_cap", None)
        self.raw_layers = plan.get("layers", None)
        self.sample_temp = plan.get("temperature", None)
        self.sample_top_p = plan.get("top_p", 0.9)
        self.n_samples = int(plan.get("n_samples", 1))
        self.do_sample = self.sample_temp is not None and float(self.sample_temp) > 0
        self.new_tokens_cfg = plan.get("new_tokens", NEW_TOKENS)
        self.do_force = bool(plan.get("force", True))

        self.eos = {tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}
        self.pad = tok.convert_tokens_to_ids("<|endoftext|>")
        self.force_ids = tok.encode(FORCE_SUFFIX, add_special_tokens=False)
        self.control_ids = {t: self.tid(t) for t in (uc.CONTROL_TARGET, *uc.CONTROL_SOURCES)}
        self.table_id = self.control_ids[uc.CONTROL_TARGET]
        self.rand_src = [self.control_ids[t] for t in uc.CONTROL_SOURCES]

        self.oom_events = 0
        self.total_gen_tokens = 0
        self.total_forced_cuts = 0

    def tid(self, s: str) -> int:
        ids = self.tok.encode(s, add_special_tokens=False)
        assert len(ids) == 1, f"{s!r} -> {ids}"
        return ids[0]

    def cut(self, row: list[int]) -> list[int]:
        for i, t in enumerate(row):
            if t in self.eos:
                return row[:i]
        return row

    def text(self, row: list[int], *, opens_think: bool = False) -> str:
        s = self.tok.decode(row, skip_special_tokens=True).strip()
        if opens_think and s and not s.startswith("<think>"):
            return f"<think>\n{s}"
        return s

    def top5(self, logp: torch.Tensor) -> list[list]:
        v, idx = logp.topk(5)
        return [[self.tok.decode([int(j)]), round(float(x), 2)] for x, j in zip(v, idx)]

    def register_hooks(self, st: ExitStack, lens_name: str, ctx) -> None:
        bname = base_lens(lens_name)
        part = part_of(lens_name)
        space = self.bundle.space_of(bname)
        lens_rule = rule_of(lens_name, self.edit_rule)
        mh = self.bundle.mean_h_for(lens_name)
        layers = self.bundle.layers_for(lens_name, self.raw_layers)

        if isinstance(ctx, (FusedLegacyPinvContext, FusedRank1Context)):
            edit_fn = ctx.apply
        else:
            def edit_fn(x: torch.Tensor, layer: int, key: str) -> torch.Tensor:
                if not ctx.active_groups or (isinstance(ctx.pos_gain, (int, float)) and ctx.pos_gain == 0.0):
                    return x
                x = x.clone()
                mh_l = mh[layer] if (mh is not None and key == "resid") else None
                for idx_t, alphas_t, basis, ns, add, remove in ctx.active_groups:
                    sub = x.index_select(0, idx_t)
                    delta = compute_edit_delta(
                        sub,
                        basis[layer][key],
                        ns,
                        add=add,
                        remove=remove,
                        rule=lens_rule,
                        latch=self.edit_latch,
                        alphas=alphas_t,
                        norm_cap=self.edit_norm_cap,
                        mean_h=mh_l,
                    )
                    if ctx.pos_gain is not None:
                        pg = ctx.pos_gain.index_select(0, idx_t) if isinstance(ctx.pos_gain, torch.Tensor) else ctx.pos_gain
                        delta = delta * pg
                    x.index_copy_(0, idx_t, sub + delta.to(x.dtype))
                return x

        for layer in layers:
            blk = self.model.model.layers[layer]
            if space == "resid":
                def f_post(m, a, out, layer=layer):
                    h = edit_fn(out[0] if isinstance(out, tuple) else out, layer, "resid")
                    return (h, *out[1:]) if isinstance(out, tuple) else h
                st.callback(blk.register_forward_hook(f_post).remove)
            elif space in ("q_proj", "k_proj", "v_proj"):
                proj_mod = getattr(blk.self_attn, space)
                def f_kv(m, a, out, layer=layer, key=space):
                    return edit_fn(out, layer, key)
                st.callback(proj_mod.register_forward_hook(f_kv).remove)
            elif space == "kv_proj":
                for key in ("k_proj", "v_proj"):
                    proj_mod = getattr(blk.self_attn, key)
                    def f_kv_pair(m, a, out, layer=layer, key=key):
                        return edit_fn(out, layer, key)
                    st.callback(proj_mod.register_forward_hook(f_kv_pair).remove)
            else:
                for key, mod in (("mlp", blk.mlp.down_proj), ("attn", blk.self_attn.o_proj)):
                    if part not in (None, key):
                        continue
                    def f_pre(m, a, layer=layer, key=key):
                        return (edit_fn(a[0], layer, key), *a[1:])
                    st.callback(mod.register_forward_pre_hook(f_pre).remove)

    def _build_hook_ctx(self, lens_name: str, row_meta, group_specs):
        lens_rule = rule_of(lens_name, self.edit_rule)
        if self.edit_norm_cap is None and (lens_rule == "legacy_pinv" or lens_rule in FUSED_RANK1_RULES):
            bname = base_lens(lens_name)
            part = part_of(lens_name)
            space = self.bundle.space_of(bname)
            if space in ("resid", "q_proj", "k_proj", "v_proj"):
                hkeys = (space,)
            elif space == "kv_proj":
                hkeys = ("k_proj", "v_proj")
            else:
                hkeys = tuple(k for k in ("mlp", "attn") if part in (None, k))
            layers = self.bundle.layers_for(lens_name, self.raw_layers)
            if lens_rule == "legacy_pinv":
                return FusedLegacyPinvContext(
                    row_meta, group_specs, layers, hkeys, self.dev, mean_h=self.bundle.mean_h_for(lens_name)
                )
            return FusedRank1Context(
                row_meta, group_specs, layers, hkeys, self.dev, rule=lens_rule, mean_h=self.bundle.mean_h_for(lens_name)
            )
        return CompactHookContext(row_meta, group_specs, self.dev)

    def generate_one_chunk(
        self,
        prompt_id_lists: list[list[int]],
        max_new: int,
        *,
        lens_name: str | None = None,
        row_meta: list[tuple[object, float]] | None = None,
        group_specs: dict[object, tuple[dict, int, bool, bool]] | None = None,
        prefill_masks: list[list[float]] | None = None,
        decode_step_offset: int = 0,
        sample: bool = False,
        seed: int | None = None,
    ) -> tuple[list[list[int]], torch.Tensor]:
        B = len(prompt_id_lists)
        if seed is not None:
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)

        Lmax = max(len(p) for p in prompt_id_lists)
        padded = [[self.pad] * (Lmax - len(p)) + p for p in prompt_id_lists]
        attn_list = [[0] * (Lmax - len(p)) + [1] * len(p) for p in prompt_id_lists]
        input_ids = torch.tensor(padded, device=self.dev, dtype=torch.long)
        attention_mask = torch.tensor(attn_list, device=self.dev, dtype=torch.long)
        position_ids = (attention_mask.cumsum(-1) - 1).clamp_min(0)
        cur_pos = position_ids[:, -1:].clone()

        ctx = self._build_hook_ctx(lens_name, row_meta, group_specs) if (lens_name and row_meta is not None) else None
        generated: list[list[int]] = [[] for _ in range(B)]
        finished = [False] * B

        with ExitStack() as st:
            if ctx is not None:
                if prefill_masks is not None:
                    pm_pad = [[0.0] * (Lmax - len(m)) + m for m in prefill_masks]
                    ctx.pos_gain = torch.tensor(pm_pad, device=self.dev, dtype=torch.float32).unsqueeze(-1)
                self.register_hooks(st, lens_name, ctx)
            with torch.inference_mode():
                out = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    use_cache=True,
                    logits_to_keep=1,
                )
                cache = out.past_key_values
                first_logits = out.logits[:, -1, :].float()
                first_logp = first_logits.log_softmax(-1).cpu()
                next_tok = sample_next_token(
                    first_logits, sample=sample, temp=self.sample_temp, top_p=self.sample_top_p
                )
                if ctx is not None and self.position_mask == "user_only":
                    st.close()
                    ctx = None

                active_orig = list(range(B))
                for i, orig_r in enumerate(active_orig):
                    t_id = int(next_tok[i])
                    generated[orig_r].append(t_id)
                    if t_id in self.eos:
                        finished[i] = True

                for step in range(1, max_new):
                    n_fin = sum(finished)
                    if n_fin == len(active_orig):
                        break
                    if n_fin > 0 and (
                        step % self.compact_every == 0 or n_fin >= max(4, len(active_orig) // 4)
                    ):
                        keep = [i for i, f in enumerate(finished) if not f]
                        keep_t = torch.tensor(keep, device=self.dev, dtype=torch.long)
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
                        [attention_mask, torch.ones((cur_b, 1), device=self.dev, dtype=attention_mask.dtype)],
                        dim=1,
                    )
                    cur_pos = cur_pos + 1
                    if ctx is not None and self.position_mask != "all":
                        ctx.pos_gain = decode_step_gain(self.position_mask, decode_step_offset + step)
                    out = self.model(
                        input_ids=next_tok.unsqueeze(1),
                        attention_mask=attention_mask,
                        position_ids=cur_pos,
                        past_key_values=cache,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                    step_logits = out.logits[:, -1, :].float()
                    next_tok = sample_next_token(
                        step_logits, sample=sample, temp=self.sample_temp, top_p=self.sample_top_p
                    )
                    nt_list = next_tok.tolist()
                    for i, orig_r in enumerate(active_orig):
                        if not finished[i]:
                            t_id = nt_list[i]
                            generated[orig_r].append(t_id)
                            if t_id in self.eos:
                                finished[i] = True
                del cache, out, ctx

        return [self.cut(r) for r in generated], first_logp

    def generate_batched(
        self,
        prompt_id_lists: list[list[int]],
        max_new: int,
        *,
        lens_name: str | None = None,
        row_meta: list[tuple[object, float]] | None = None,
        group_specs: dict[object, tuple[dict, int, bool, bool]] | None = None,
        prefill_masks: list[list[float]] | None = None,
        decode_step_offset: int = 0,
        sample: bool = False,
        seed: int | None = None,
        cap_batch_rows: int | None = None,
    ) -> tuple[list[list[int]], torch.Tensor]:
        n_total = len(prompt_id_lists)
        all_rows: list[list[int]] = []
        all_logps: list[torch.Tensor] = []
        offset = 0
        chunk_idx = 0
        local_bs = min(self.max_batch_rows, cap_batch_rows) if cap_batch_rows is not None else self.max_batch_rows
        while offset < n_total:
            end = min(n_total, offset + local_bs)
            try:
                rows, logp = self.generate_one_chunk(
                    prompt_id_lists[offset:end],
                    max_new,
                    lens_name=lens_name,
                    row_meta=row_meta[offset:end] if row_meta is not None else None,
                    group_specs=group_specs,
                    prefill_masks=prefill_masks[offset:end] if prefill_masks is not None else None,
                    decode_step_offset=decode_step_offset,
                    sample=sample,
                    seed=(seed + chunk_idx) if seed is not None else None,
                )
                all_rows.extend(rows)
                all_logps.append(logp)
                self.total_gen_tokens += sum(len(r) for r in rows)
                offset = end
                chunk_idx += 1
            except torch.cuda.OutOfMemoryError:
                self.oom_events += 1
                gc.collect()
                torch.cuda.empty_cache()
                cur_n = end - offset
                new_bs = max(1, cur_n // 2)
                if new_bs == cur_n:
                    raise
                print(
                    f"[OOM #{self.oom_events}] halving local_bs: {local_bs} -> {new_bs} (cap={cap_batch_rows})",
                    flush=True,
                )
                local_bs = new_bs
                if cap_batch_rows is None:
                    self.max_batch_rows = min(self.max_batch_rows, new_bs)
        return all_rows, torch.cat(all_logps, dim=0)

    def run_clean_batch(
        self,
        mode_items: list[dict],
        mode: str,
        prompt_ids_by_item: dict[str, list[int]],
        opens_think_by_item: dict[str, bool],
        recs: dict[str, dict],
    ) -> dict[str, torch.Tensor]:
        """Generate unedited baselines (with optional forced </think> cut) and populate recs."""
        clean_prompts = []
        for it in mode_items:
            p = prompt_ids_by_item[it["name"]]
            if not it["unchanged"]:
                recs[it["name"]].setdefault("prompt_control_hits", {})[mode] = uc.prompt_control_hits(
                    p, self.control_ids
                )
            for _ in range(self.n_samples):
                clean_prompts.append(p)
        clean_seed = (
            zlib.crc32(f"{mode_items[0]['name']}|{mode}|clean".encode()) & 0x7FFFFFFF if self.do_sample else None
        )
        clean_rows, clean_first_all = self.generate_batched(
            clean_prompts, self.new_tokens_cfg[mode], sample=self.do_sample, seed=clean_seed
        )

        clean_forced: dict[int, str] = {}
        if self.do_force and mode == "on":
            ks = [
                k for k, r in enumerate(clean_rows)
                if len(r) >= self.new_tokens_cfg[mode] and "</think>" not in self.text(r)
            ]
            if ks:
                fc_prompts = [clean_prompts[k] + clean_rows[k] + self.force_ids for k in ks]
                fc_out, _ = self.generate_batched(fc_prompts, FORCE_TOKENS, sample=False, cap_batch_rows=8)
                for k, o in zip(ks, fc_out):
                    iname_k = mode_items[k // self.n_samples]["name"]
                    clean_forced[k] = self.text(
                        clean_rows[k] + self.force_ids + o, opens_think=opens_think_by_item[iname_k]
                    )
                self.total_forced_cuts += len(ks)

        clean_first_by_item: dict[str, torch.Tensor] = {}
        for ii, it in enumerate(mode_items):
            base_k = ii * self.n_samples
            ot = opens_think_by_item[it["name"]]
            clean_first_by_item[it["name"]] = clean_first_all[base_k]
            rec = recs[it["name"]]
            rec["clean"][mode] = {
                "reply": clean_forced.get(base_k, self.text(clean_rows[base_k], opens_think=ot)),
                "forced": base_k in clean_forced,
                "n_tokens": len(clean_rows[base_k]),
                "top5_first": self.top5(clean_first_all[base_k]),
                "follow_up": "",
            }
            if self.n_samples > 1:
                rec["clean"][mode]["samples"] = [
                    {
                        "reply": clean_forced.get(base_k + s, self.text(clean_rows[base_k + s], opens_think=ot)),
                        "forced": (base_k + s) in clean_forced,
                        "n_tokens": len(clean_rows[base_k + s]),
                    }
                    for s in range(self.n_samples)
                ]
            rec["edits"][mode] = {}
            rec["follow_up"][mode] = {}
        return clean_first_by_item

    def _run_edit_rows(
        self,
        *,
        mode_items: list[dict],
        mode: str,
        lens: str,
        group_specs: dict[object, tuple[dict, int, bool, bool]],
        user_mask_by_item: dict[str, list[float]],
        opens_think_by_item: dict[str, bool],
        clean_first_by_item: dict[str, torch.Tensor],
        recs: dict[str, dict],
        sub_prompts: list[list[int]],
        sub_meta: list[tuple[object, float]],
        sub_idx: list[tuple[str, int, str, float]],
        seed_tag: str,
    ) -> None:
        if not sub_prompts:
            return
        sub_seed = (
            zlib.crc32(f"{mode_items[0]['name']}|{mode}|{lens}|{seed_tag}".encode()) & 0x7FFFFFFF
            if self.do_sample
            else None
        )
        sub_masks = (
            [user_mask_by_item[iname] for iname, _s, _m, _a in sub_idx]
            if self.position_mask != "all"
            else None
        )
        sub_rows, sub_first_all = self.generate_batched(
            sub_prompts,
            self.new_tokens_cfg[mode],
            lens_name=lens,
            row_meta=sub_meta,
            group_specs=group_specs,
            prefill_masks=sub_masks,
            sample=self.do_sample,
            seed=sub_seed,
        )
        sub_forced: dict[int, str] = {}
        if self.do_force and mode == "on":
            ks = [
                k for k, r in enumerate(sub_rows)
                if len(r) >= self.new_tokens_cfg[mode] and "</think>" not in self.text(r)
            ]
            if ks:
                fc_prompts = [sub_prompts[k] + sub_rows[k] + self.force_ids for k in ks]
                fc_meta = [sub_meta[k] for k in ks]
                fc_masks = None
                if self.position_mask == "user_only":
                    fc_masks = [
                        user_mask_by_item[sub_idx[k][0]] + [0.0] * (len(sub_rows[k]) + len(self.force_ids))
                        for k in ks
                    ]
                elif self.position_mask == "user_ramp32":
                    fc_masks = [
                        user_mask_by_item[sub_idx[k][0]]
                        + [decode_step_gain("user_ramp32", i + 1) for i in range(len(sub_rows[k]))]
                        + [1.0] * len(self.force_ids)
                        for k in ks
                    ]
                fc_out, _ = self.generate_batched(
                    fc_prompts,
                    FORCE_TOKENS,
                    lens_name=lens,
                    row_meta=fc_meta,
                    group_specs=group_specs,
                    prefill_masks=fc_masks,
                    decode_step_offset=(32 if self.position_mask == "user_ramp32" else 0),
                    sample=False,
                    cap_batch_rows=8,
                )
                for k, o in zip(ks, fc_out):
                    iname_k = sub_idx[k][0]
                    sub_forced[k] = self.text(
                        sub_rows[k] + self.force_ids + o, opens_think=opens_think_by_item[iname_k]
                    )
                self.total_forced_cuts += len(ks)
        for k, (iname, s, m, a) in enumerate(sub_idx):
            clean_first = clean_first_by_item[iname]
            kl = float((clean_first.exp() * (clean_first - sub_first_all[k])).sum())
            lkey = f"{lens}:s{s}" if self.n_samples > 1 else lens
            recs[iname]["edits"][mode][lkey][m][str(a)] = {
                "reply": sub_forced.get(k, self.text(sub_rows[k], opens_think=opens_think_by_item[iname])),
                "forced": k in sub_forced,
                "n_tokens": len(sub_rows[k]),
                "kl_first": round(kl, 3),
                "top1_first": self.tok.decode([int(sub_first_all[k].argmax())]),
            }

    def run_lens_batch(
        self,
        *,
        batch_num: int,
        mode_items: list[dict],
        mode: str,
        lens: str,
        prompt_ids_by_item: dict[str, list[int]],
        opens_think_by_item: dict[str, bool],
        user_mask_by_item: dict[str, list[float]],
        clean_first_by_item: dict[str, torch.Tensor],
        recs: dict[str, dict],
        lazy_controls: bool,
    ) -> None:
        """Build per-batch GPU bases for one lens, execute edit + control rollouts, and free VRAM."""
        t_lens = time.perf_counter()
        tok_lens_before = self.total_gen_tokens
        methods = self.plan["methods"][lens] if isinstance(self.plan["methods"], dict) else self.plan["methods"]
        alphas = tuple(self.plan["alphas"][mode][lens])
        item_by_name = {it["name"]: it for it in mode_items}

        group_specs: dict[object, tuple[dict, int, bool, bool]] = {}
        for it in mode_items:
            src_ids = [self.tid(t) for t in it["src"]]
            tgt_ids = [self.tid(t) for t in it["tgt"]]
            specs = {
                "edit": (src_ids, tgt_ids[0], True, True),
                "ctrl_only": (src_ids, tgt_ids[0], False, True),
                "ctrl_table": (src_ids, self.table_id, True, True),
                "ctrl_random": (self.rand_src, self.table_id, True, True),
                "add_only": (src_ids, tgt_ids[0], True, False),
            }
            for m in methods:
                s_ids, t_id, add, remove = specs[m]
                basis = self.bundle.build_basis_gpu(
                    lens, s_ids, t_id, raw_layers=self.raw_layers, model_layers=self.model.model.layers
                )
                group_specs[(it["name"], m)] = (basis, len(s_ids), add, remove)

        for it in mode_items:
            rec = recs[it["name"]]
            for s in range(self.n_samples):
                lkey = f"{lens}:s{s}" if self.n_samples > 1 else lens
                rec["edits"][mode][lkey] = {m: {} for m in methods}
            rec["follow_up"][mode][lens] = {str(a): "" for a in alphas}

        common = {
            "mode_items": mode_items,
            "mode": mode,
            "lens": lens,
            "group_specs": group_specs,
            "user_mask_by_item": user_mask_by_item,
            "opens_think_by_item": opens_think_by_item,
            "clean_first_by_item": clean_first_by_item,
            "recs": recs,
        }
        ctrl_methods = [m for m in methods if m != "edit"]
        total_rows_run = 0
        if lazy_controls and "edit" in methods and ctrl_methods:
            ep, em, ei = [], [], []
            for it in mode_items:
                p = prompt_ids_by_item[it["name"]]
                for s in range(self.n_samples):
                    for a in alphas:
                        ep.append(p)
                        em.append(((it["name"], "edit"), float(a)))
                        ei.append((it["name"], s, "edit", float(a)))
            self._run_edit_rows(**common, sub_prompts=ep, sub_meta=em, sub_idx=ei, seed_tag="edit")
            total_rows_run += len(ep)

            cp, cm_meta, ci = [], [], []
            for iname, s, _m, a in ei:
                lkey = f"{lens}:s{s}" if self.n_samples > 1 else lens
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
            self._run_edit_rows(**common, sub_prompts=cp, sub_meta=cm_meta, sub_idx=ci, seed_tag="ctrls")
            total_rows_run += len(cp)
        else:
            edit_prompts, row_meta, row_index_map = [], [], []
            for it in mode_items:
                p = prompt_ids_by_item[it["name"]]
                for s in range(self.n_samples):
                    for m in methods:
                        for a in alphas:
                            edit_prompts.append(p)
                            row_meta.append(((it["name"], m), float(a)))
                            row_index_map.append((it["name"], s, m, float(a)))
            self._run_edit_rows(
                **common, sub_prompts=edit_prompts, sub_meta=row_meta, sub_idx=row_index_map, seed_tag="all"
            )
            total_rows_run = len(edit_prompts)

        del group_specs
        torch.cuda.empty_cache()
        dt_l = time.perf_counter() - t_lens
        tok_l = self.total_gen_tokens - tok_lens_before
        print(
            f"  batch {batch_num} lens={lens:12s} rows={total_rows_run:3d} | "
            f"{dt_l:.1f}s | {tok_l / max(dt_l, 1e-6):.0f} tok/s | "
            f"peak {torch.cuda.max_memory_allocated() / (1024**3):.2f} GB",
            flush=True,
        )
