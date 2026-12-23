#!/usr/bin/env python3
"""Tier C1: Fit Ostrow et al. (MIT, arXiv:2610.31955) omega-J-lenses on Qwen3-4B (L14..28).

Computes exact frequency-weighted lag Jacobians in O(1) w.r.t. sequence length T via the
trigonometric cotangent identity:
    sum_{t' >= t} cos(w (t' - t)) K(t, t') = cos(w t) * C(t) + sin(w t) * S(t)
    sum_{t' >= t} -sin(w (t' - t)) K(t, t') = sin(w t) * C(t) - cos(w t) * S(t)
where C(t) and S(t) are reverse-mode gradients seeded with target cotangents cos(w t') and sin(w t').
For w = pi (Nyquist alternating mode), sin(pi t) == 0 so 1 pass suffices.

Default frequencies: omega in {pi, pi/2, pi/4} on the first 96 pinned WikiText-103 windows
(matching J++'s 96-prompt budget), with incremental checkpointing and OOM row_batch auto-halving.
On completion, atomically merges `omega_jlens_pi`, `omega_jlens_pi2`, `omega_jlens_pi4` into
`.local/rebuilt/extra.pt`.
-- AGY/Gemini
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from contextlib import ExitStack
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_SNAPSHOT = (
    Path.home()
    / ".cache/huggingface/hub/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c"
)
WINDOWS_PATH = Path(".local/rebuilt/windows.json")
BASE_BUNDLE = Path(".local/rebuilt/published.pt")
EXTRA_BUNDLE = Path(".local/rebuilt/extra.pt")
CKPT_OUT = Path(".local/rebuilt/omega_ckpt.pt")
RUN_MD = Path("outputs/lenses/fit_omega_jlens.run.md")
LAYERS = list(range(14, 29))
SKIP_FIRST = 16

OMEGA_SPECS: tuple[tuple[str, float, bool], ...] = (
    ("omega_jlens_pi", math.pi, False),
    ("omega_jlens_pi2", math.pi / 2.0, True),
    ("omega_jlens_pi4", math.pi / 4.0, True),
)


def compute_omega_window_jacobians(
    model,
    ids: torch.Tensor,
    layers: list[int],
    positions: torch.Tensor,
    omega_specs: tuple[tuple[str, float, bool], ...],
    row_batch: int,
    *,
    target_layer: int | None = None,
) -> tuple[dict[str, dict[int, torch.Tensor]], dict[str, dict[int, torch.Tensor]], int]:
    """Compute exact real and imaginary omega-J-lens sums over `positions` for one window.

    Uses a single batch=1 forward graph + `is_grads_batched=True` (vmap VJP) so activation VRAM is
    1x instead of row_batch x, enabling large row_batch (e.g. 64) on a 24 GB GPU.
    """
    dev = ids.device
    n_layers = len(model.model.layers)
    read_layer = (n_layers - 1) if target_layer is None else int(target_layer)
    d_model = int(model.config.hidden_size)
    pos_f = positions.to(dtype=torch.float32)

    trig: dict[str, tuple[torch.Tensor, torch.Tensor | None]] = {}
    for name, w, has_sin in omega_specs:
        c = torch.cos(w * pos_f)
        s = torch.sin(w * pos_f) if has_sin else None
        trig[name] = (c, s)

    passes: list[tuple[str, str, torch.Tensor]] = []
    for name, _, has_sin in omega_specs:
        c, s = trig[name]
        passes.append((name, "cos", c))
        if has_sin and s is not None:
            passes.append((name, "sin", s))

    first_blk = model.model.layers[layers[0]]
    real_acc = {name: {l: torch.zeros((d_model, d_model), device=dev, dtype=torch.float32) for l in layers} for name, _, _ in omega_specs}
    imag_acc = {name: {l: torch.zeros((d_model, d_model), device=dev, dtype=torch.float32) for l in layers} for name, _, has_sin in omega_specs if has_sin}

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
    target = captures[read_layer]  # [1, T, d_model]
    seq_len = target.shape[1]
    pos_idx = positions[None, :]

    rb = row_batch
    start = 0
    while start < d_model:
        stop = min(start + rb, d_model)
        b_cur = stop - start
        is_last_chunk = stop >= d_model
        try:
            lane = torch.arange(b_cur, device=dev)
            col_idx = (start + lane)[:, None]
            cot = torch.zeros((b_cur, 1, seq_len, d_model), device=dev, dtype=target.dtype)

            pass_grads: dict[tuple[str, str], tuple[torch.Tensor, ...]] = {}
            for p_i, (name, kind, w_tgt) in enumerate(passes):
                cot.zero_()
                cot[lane[:, None], 0, pos_idx, col_idx] = w_tgt[None, :].to(cot.dtype)
                retain = (not is_last_chunk) or (p_i < len(passes) - 1)
                grads = torch.autograd.grad(
                    target, sources, cot, retain_graph=retain, is_grads_batched=True
                )
                # grads[i] has shape [b_cur, 1, T, d_model]
                pass_grads[(name, kind)] = tuple(g[:, 0, positions, :].detach().float() for g in grads)
                del grads

            for name, _, has_sin in omega_specs:
                c_src, s_src = trig[name]
                g_cos = pass_grads[(name, "cos")]
                g_sin = pass_grads[(name, "sin")] if has_sin else None
                for i, l in enumerate(layers):
                    gc_l = g_cos[i]  # [b_cur, P, d_model]
                    if has_sin and g_sin is not None and s_src is not None:
                        gs_l = g_sin[i]
                        re_l = torch.einsum("p,bpd->bd", c_src, gc_l) + torch.einsum("p,bpd->bd", s_src, gs_l)
                        im_l = torch.einsum("p,bpd->bd", s_src, gc_l) - torch.einsum("p,bpd->bd", c_src, gs_l)
                        real_acc[name][l][start:stop].add_(re_l)
                        imag_acc[name][l][start:stop].add_(im_l)
                    else:
                        re_l = torch.einsum("p,bpd->bd", c_src, gc_l)
                        real_acc[name][l][start:stop].add_(re_l)

            del cot, pass_grads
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
    for name in real_acc:
        for l in layers:
            real_acc[name][l].mul_(inv_p)
    for name in imag_acc:
        for l in layers:
            imag_acc[name][l].mul_(inv_p)
    return real_acc, imag_acc, rb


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


def atomic_merge_omega(extra_path: Path, means: dict[str, dict[int, torch.Tensor]], n_win: int) -> None:
    b = torch.load(extra_path, map_location="cpu", weights_only=True)
    meta = b.setdefault("meta", {})
    stats = b.setdefault("stats", {})
    labels = {
        "omega_jlens_pi": ("pi", "omega=pi (Nyquist alternating mode)"),
        "omega_jlens_pi2": ("pi/2", "omega=pi/2 (period-4 cosine Fourier mode)"),
        "omega_jlens_pi4": ("pi/4", "omega=pi/4 (period-8 cosine Fourier mode)"),
    }
    for name, layer_dict in means.items():
        b[name] = {int(l): pack_fp16(name, t, stats) for l, t in layer_dict.items()}
        _, desc = labels[name]
        meta[name] = {
            "space": "resid",
            "base": name,
            "center_unembed": True,
            "fold_norm_w": False,
            "use_mean_h": False,
            "normalize_cols": False,
            "author": "Mitchell Ostrow, Daoyuan Qian, Toni Liu & Ila Fiete (MIT, 2026)",
            "source": f"arXiv:2610.31955; {desc}, {n_win} pinned WikiText-103 windows (L14..28)",
        }
    tmp = extra_path.with_suffix(".pt.tmp")
    torch.save(b, tmp)
    tmp.replace(extra_path)


def main() -> None:
    ap = argparse.ArgumentParser(description="Fit Ostrow et al. omega-J-lenses on Qwen3-4B (L14..28).")
    ap.add_argument("--model-dir", type=Path, default=MODEL_SNAPSHOT)
    ap.add_argument("--windows", type=Path, default=WINDOWS_PATH)
    ap.add_argument("--base-bundle", type=Path, default=BASE_BUNDLE)
    ap.add_argument("--extra-bundle", type=Path, default=EXTRA_BUNDLE)
    ap.add_argument("--ckpt", type=Path, default=CKPT_OUT)
    ap.add_argument("--run-md", type=Path, default=RUN_MD)
    ap.add_argument("--n-windows", type=int, default=96)
    ap.add_argument("--row-batch", type=int, default=64)
    ap.add_argument("--ckpt-every", type=int, default=4)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--why", default="Fit Ostrow et al. omega-J-lenses (omega=pi, pi/2, pi/4) on 96 WikiText windows.")
    args = ap.parse_args()

    t0 = time.perf_counter()
    assert torch.cuda.is_available(), "CUDA required"
    dev = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()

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
    real_sum = {name: {l: torch.zeros((d_model, d_model), dtype=torch.float64) for l in LAYERS} for name, _, _ in OMEGA_SPECS}
    imag_sum = {name: {l: torch.zeros((d_model, d_model), dtype=torch.float64) for l in LAYERS} for name, _, hs in OMEGA_SPECS if hs}

    if args.ckpt.exists() and not args.no_resume:
        ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
        if ck.get("n_windows_target") == args.n_windows:
            done_n = int(ck["done_n"])
            real_sum = ck["real_sum"]
            imag_sum = ck["imag_sum"]
            print(f"Resumed omega-J-lens fit at {done_n}/{args.n_windows} windows from {args.ckpt}", flush=True)

    rb = args.row_batch
    win_times: list[float] = []
    args.run_md.parent.mkdir(parents=True, exist_ok=True)
    for w_idx in range(done_n, args.n_windows):
        tw = time.perf_counter()
        ids = torch.tensor([windows[w_idx]], device=dev, dtype=torch.long)
        r_w, i_w, rb = compute_omega_window_jacobians(model, ids, LAYERS, positions, OMEGA_SPECS, rb)
        torch.cuda.synchronize()
        for name in real_sum:
            for l in LAYERS:
                real_sum[name][l].add_(r_w[name][l].double().cpu())
        for name in imag_sum:
            for l in LAYERS:
                imag_sum[name][l].add_(i_w[name][l].double().cpu())
        del r_w, i_w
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
                    "real_sum": real_sum,
                    "imag_sum": imag_sum,
                },
                tmp_ck,
            )
            tmp_ck.replace(args.ckpt)

    means = {name: {l: (real_sum[name][l] / done_n).float() for l in LAYERS} for name in real_sum}
    atomic_merge_omega(args.extra_bundle, means, done_n)

    # Routine diagnostics: cosine vs vanilla jlens + top-8 token readout of leading right singular vector at L22
    base_b = torch.load(args.base_bundle, map_location="cpu", weights_only=True)
    J22_ref = base_b["jlens"][22].float()
    diag_rows = []
    for name in sorted(means):
        J22 = means[name][22]
        cos = float((J22 * J22_ref).sum() / (J22.norm() * J22_ref.norm()).clamp_min(1e-12))
        ratio = float(J22.norm() / J22_ref.norm().clamp_min(1e-12))
        u, s, _ = torch.linalg.svd(J22, full_matrices=False)
        top_toks = [tok.decode([int(i)]) for i in (W_U_cpu @ u[:, 0]).topk(8).indices]
        diag_rows.append((name, cos, ratio, float(s[0]), top_toks))

    elapsed = time.perf_counter() - t0
    peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
    lines = [
        "# Tier C1: Ostrow et al. omega-J-Lens Fit (`fit_omega_jlens`)",
        "",
        f"- **Why / resolve:** {args.why}",
        f"- **Windows:** {done_n} pinned WikiText-103 windows (L14..28, final row_batch={rb})",
        f"- **Wall time:** {elapsed:.1f}s ({elapsed / 60:.1f} min) | **Peak VRAM:** {peak_gb:.2f} GB",
        f"- **Merged into extra bundle:** `{args.extra_bundle}`",
        "",
        "## L22 Diagnostics & Top Singular-Vector Readout",
        "| Lens | Cos vs `jlens` | `||J|| / ||jlens||` | Top $\\sigma_1$ | Top-8 readout tokens (`W_U u_1`) |",
        "|:--|--:|--:|--:|:--|",
    ]
    for name, cos, ratio, s1, toks in diag_rows:
        lines.append(f"| `{name}` | {cos:.3f} | {ratio:.3f} | {s1:.2f} | `{toks}` |")
    args.run_md.write_text("\n".join(lines) + "\n")
    print(f"Done in {elapsed / 60:.1f}m (peak {peak_gb:.2f} GB). Log: {args.run_md}", flush=True)


if __name__ == "__main__":
    main()
