#!/usr/bin/env python3
"""Tier C2: Fit Yan et al. (arXiv:2608.25347) & Anthropic §A.7 decoupled J_fast (lag 0) and J_slow (future-only).

Uses the exact single-pass diagonal-attention-grad operator (`diag_grad_eager_attention_forward`
from diagonal_attention.py):
  - Pass 1 (normal attention): J_total = mean_t sum_{t' >= t} d h_{L,t'} / d h_{l,t}
  - Pass 2 (diag-grad attention): J_fast = mean_t d h_{L,t} / d h_{l,t}   (lag 0, same-token)
  - Exact difference: J_slow = J_total - J_fast                           (future-only, tau >= 1)

Fits on the first 96 pinned WikiText-103 windows across L14..28 with incremental checkpointing and
OOM row_batch auto-halving, then atomically merges `j_fast` and `j_slow` into
`.local/rebuilt/extra.pt`.
-- AGY/Gemini
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

_LENSES_DIR = str(Path(__file__).resolve().parents[1])
if _LENSES_DIR not in sys.path:
    sys.path.insert(0, _LENSES_DIR)

MODEL_SNAPSHOT = (
    Path.home()
    / ".cache/huggingface/hub/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c"
)
WINDOWS_PATH = Path(".local/rebuilt/windows.json")
BASE_BUNDLE = Path(".local/rebuilt/published.pt")
EXTRA_BUNDLE = Path(".local/rebuilt/extra.pt")
CKPT_OUT = Path(".local/rebuilt/fast_slow_ckpt.pt")
RUN_MD = Path("outputs/lenses/fit_fast_slow_jlens.run.md")
LAYERS = list(range(14, 29))
SKIP_FIRST = 16


def compute_uniform_window_jacobian(
    model,
    ids: torch.Tensor,
    layers: list[int],
    positions: torch.Tensor,
    row_batch: int,
    *,
    target_layer: int | None = None,
) -> tuple[dict[int, torch.Tensor], int]:
    """Compute (1/|P|) sum_{t in P} sum_{t' in P, t'>=t} d h_{read,t'} / d h_{l,t} via single forward + batched VJP."""
    dev = ids.device
    n_layers = len(model.model.layers)
    read_layer = (n_layers - 1) if target_layer is None else int(target_layer)
    d_model = int(model.config.hidden_size)
    first_blk = model.model.layers[layers[0]]
    acc = {l: torch.zeros((d_model, d_model), device=dev, dtype=torch.float32) for l in layers}

    captures: dict[int, torch.Tensor] = {}

    def start_graph(_m, a):
        return (a[0].detach().requires_grad_(True), *a[1:])

    with ExitStack() as st:
        st.callback(first_blk.register_forward_pre_hook(start_graph).remove)
        for l in (*layers, read_layer):
            blk = model.model.layers[l]

            def rec(_m, _a, out, l=l):
                captures[l] = out[0] if isinstance(out, tuple) else out

            st.callback(blk.register_forward_hook(rec).remove)

        with torch.enable_grad():
            model.model(input_ids=ids, use_cache=False)

    sources = tuple(captures[l] for l in layers)
    target = captures[read_layer]
    seq_len = target.shape[1]

    rb = row_batch
    start = 0
    while start < d_model:
        stop = min(start + rb, d_model)
        b_cur = stop - start
        retain = stop < d_model
        try:
            cot = torch.zeros((b_cur, 1, seq_len, d_model), device=dev, dtype=target.dtype)
            lane = torch.arange(b_cur, device=dev)
            cot[lane[:, None], 0, positions[None, :], (start + lane)[:, None]] = 1.0
            grads = torch.autograd.grad(
                target, sources, cot, retain_graph=retain, is_grads_batched=True
            )
            for i, l in enumerate(layers):
                acc[l][start:stop].add_(grads[i][:, 0, positions, :].detach().float().sum(dim=1))
            del cot, grads
            start = stop
        except torch.cuda.OutOfMemoryError:
            gc.collect()
            torch.cuda.empty_cache()
            new_rb = max(1, b_cur // 2)
            if new_rb == b_cur:
                raise
            print(f"[OOM] halving row_batch: {rb} -> {new_rb}", flush=True)
            rb = new_rb

    captures.clear()
    del sources, target
    inv_p = 1.0 / float(len(positions))
    for l in layers:
        acc[l].mul_(inv_p)
    return acc, rb


def pack_fp16(name: str, t: torch.Tensor, stats: dict) -> torch.Tensor:
    tf = t.float()
    amax = float(tf.abs().max())
    dt = torch.float16 if amax < 1e4 else torch.bfloat16
    tp = tf.to(dt).contiguous()
    rel_err = float((tp.float() - tf).norm() / tf.norm().clamp_min(1e-12))
    s = stats.setdefault(name, {"dtype": str(dt), "max_abs": 0.0, "max_rel_err": 0.0, "shape": list(tp.shape)})
    s["max_abs"] = max(s["max_abs"], amax)
    s["max_rel_err"] = max(s["max_rel_err"], rel_err)
    return tp


def atomic_merge_fast_slow(
    extra_path: Path, j_fast: dict[int, torch.Tensor], j_slow: dict[int, torch.Tensor], n_win: int
) -> None:
    b = torch.load(extra_path, map_location="cpu", weights_only=True)
    meta = b.setdefault("meta", {})
    stats = b.setdefault("stats", {})
    for name, d, desc in (
        ("j_fast", j_fast, "lag-0 same-token J_fast (short horizon)"),
        ("j_slow", j_slow, "diagonal-masked future-only J_slow = J_total - J_fast (tau >= 1, sparse concepts)"),
    ):
        b[name] = {int(l): pack_fp16(name, t, stats) for l, t in d.items()}
        meta[name] = {
            "space": "resid",
            "base": name,
            "center_unembed": False,
            "fold_norm_w": False,
            "use_mean_h": False,
            "normalize_cols": False,
            "author": "Shi-Qi Yan et al. (2026) & Anthropic §A.7",
            "source": f"arXiv:2608.25347; {desc}, {n_win} pinned WikiText-103 windows (L14..28)",
        }
    tmp = extra_path.with_suffix(".pt.tmp")
    torch.save(b, tmp)
    tmp.replace(extra_path)


def main() -> None:
    ap = argparse.ArgumentParser(description="Fit decoupled J_fast (lag 0) and J_slow (future-only) on Qwen3-4B.")
    ap.add_argument("--model-dir", type=Path, default=MODEL_SNAPSHOT)
    ap.add_argument("--windows", type=Path, default=WINDOWS_PATH)
    ap.add_argument("--base-bundle", type=Path, default=BASE_BUNDLE)
    ap.add_argument("--extra-bundle", type=Path, default=EXTRA_BUNDLE)
    ap.add_argument("--ckpt", type=Path, default=CKPT_OUT)
    ap.add_argument("--run-md", type=Path, default=RUN_MD)
    ap.add_argument("--n-windows", type=int, default=96)
    ap.add_argument("--row-batch", type=int, default=64)
    ap.add_argument("--ckpt-every", type=int, default=8)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--why", default="Fit Yan et al. / Anthropic §A.7 decoupled J_fast (lag 0) and J_slow (tau>=1) on 96 WikiText windows.")
    args = ap.parse_args()

    t0 = time.perf_counter()
    assert torch.cuda.is_available(), "CUDA required"
    dev = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()
    import diagonal_attention as fs_mod

    all_windows: list[list[int]] = json.loads(args.windows.read_text())
    windows = all_windows[: args.n_windows]
    seq_len = len(windows[0])
    positions = torch.arange(SKIP_FIRST, seq_len - 1, device=dev, dtype=torch.long)

    tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    model = (
        AutoModelForCausalLM.from_pretrained(
            args.model_dir, local_files_only=True, dtype=torch.bfloat16, attn_implementation="eager"
        )
        .to(dev)
        .eval()
        .requires_grad_(False)
    )
    d_model = int(model.config.hidden_size)
    W_U_cpu = model.lm_head.weight.detach().float().cpu()

    done_n = 0
    tot_sum = {l: torch.zeros((d_model, d_model), dtype=torch.float64) for l in LAYERS}
    fast_sum = {l: torch.zeros((d_model, d_model), dtype=torch.float64) for l in LAYERS}

    if args.ckpt.exists() and not args.no_resume:
        ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
        if ck.get("n_windows_target") == args.n_windows:
            done_n = int(ck["done_n"])
            tot_sum = ck["tot_sum"]
            fast_sum = ck["fast_sum"]
            print(f"Resumed fast/slow fit at {done_n}/{args.n_windows} windows from {args.ckpt}", flush=True)

    rb = args.row_batch
    win_times: list[float] = []
    args.run_md.parent.mkdir(parents=True, exist_ok=True)
    for w_idx in range(done_n, args.n_windows):
        tw = time.perf_counter()
        ids = torch.tensor([windows[w_idx]], device=dev, dtype=torch.long)
        with fs_mod.attention_impl_mode(model, "eager"):
            j_tot_w, rb = compute_uniform_window_jacobian(model, ids, LAYERS, positions, rb)
        with fs_mod.attention_impl_mode(model, fs_mod._DIAG_ATTN_NAME):
            j_fast_w, rb = compute_uniform_window_jacobian(model, ids, LAYERS, positions, rb)
        torch.cuda.synchronize()
        for l in LAYERS:
            tot_sum[l].add_(j_tot_w[l].double().cpu())
            fast_sum[l].add_(j_fast_w[l].double().cpu())
        del j_tot_w, j_fast_w
        dt_w = time.perf_counter() - tw
        win_times.append(dt_w)
        done_n = w_idx + 1
        avg_w = sum(win_times) / len(win_times)
        eta_m = (args.n_windows - done_n) * avg_w / 60.0
        peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
        if done_n == 1 or done_n % 4 == 0 or done_n == args.n_windows:
            print(
                f"[{done_n:3d}/{args.n_windows}] {dt_w:.1f}s/win (avg {avg_w:.1f}s) | "
                f"rb={rb} | peak {peak_gb:.2f} GB | ETA {eta_m:.1f}m",
                flush=True,
            )
        if done_n % args.ckpt_every == 0 or done_n == args.n_windows:
            args.ckpt.parent.mkdir(parents=True, exist_ok=True)
            tmp_ck = args.ckpt.with_suffix(".pt.tmp")
            torch.save(
                {
                    "done_n": done_n,
                    "n_windows_target": args.n_windows,
                    "layers": LAYERS,
                    "tot_sum": tot_sum,
                    "fast_sum": fast_sum,
                },
                tmp_ck,
            )
            tmp_ck.replace(args.ckpt)

    j_total = {l: (tot_sum[l] / done_n).float() for l in LAYERS}
    j_fast = {l: (fast_sum[l] / done_n).float() for l in LAYERS}
    j_slow = {l: (j_total[l] - j_fast[l]).float() for l in LAYERS}
    atomic_merge_fast_slow(args.extra_bundle, j_fast, j_slow, done_n)

    base_b = torch.load(args.base_bundle, map_location="cpu", weights_only=True)
    J22_ref = base_b["jlens"][22].float()
    diag_rows = []
    for name, d in (("j_total_check", j_total), ("j_fast", j_fast), ("j_slow", j_slow)):
        J22 = d[22]
        cos = float((J22 * J22_ref).sum() / (J22.norm() * J22_ref.norm()).clamp_min(1e-12))
        ratio = float(J22.norm() / J22_ref.norm().clamp_min(1e-12))
        u, s, _ = torch.linalg.svd(J22, full_matrices=False)
        top_toks = [tok.decode([int(i)]) for i in (W_U_cpu @ u[:, 0]).topk(8).indices]
        diag_rows.append((name, cos, ratio, float(s[0]), top_toks))

    elapsed = time.perf_counter() - t0
    peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
    lines = [
        "# Tier C2: Yan et al. Decoupled `j_fast` & `j_slow` Fit (`fit_fast_slow_jlens`)",
        "",
        f"- **Why / resolve:** {args.why}",
        f"- **Windows:** {done_n} pinned WikiText-103 windows (L14..28, final row_batch={rb})",
        f"- **Wall time:** {elapsed:.1f}s ({elapsed / 60:.1f} min) | **Peak VRAM:** {peak_gb:.2f} GB",
        f"- **Merged into extra bundle:** `{args.extra_bundle}`",
        "",
        "## L22 Diagnostics & Top Singular-Vector Readout",
        "| Lens | Cos vs HF `jlens` | `||J|| / ||jlens||` | Top $\\sigma_1$ | Top-8 readout tokens (`W_U u_1`) |",
        "|:--|--:|--:|--:|:--|",
    ]
    for name, cos, ratio, s1, toks in diag_rows:
        lines.append(f"| `{name}` | {cos:.3f} | {ratio:.3f} | {s1:.2f} | `{toks}` |")
    args.run_md.write_text("\n".join(lines) + "\n")
    print(f"Done in {elapsed / 60:.1f}m (peak {peak_gb:.2f} GB). Log: {args.run_md}", flush=True)


if __name__ == "__main__":
    main()
