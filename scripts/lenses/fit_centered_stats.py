#!/usr/bin/env python3
"""Tier B: Forward-only corpus residual-mean & std calibration for Fields' Centered J-lens (Qwen3-4B).

Computes per-layer mean residual h_bar^(l) and std sigma^(l) over the 479 pinned WikiText-103 windows
(positions [16, 127)) on layers 14..28.
Atomically merges `mean_h` and virtual centered lens specs (`centered_jlens`, `centered_jpp`,
`centered_rlens`, `centered_resid_pooled`) into the extra bundle.
-- AGY/Gemini
"""

from __future__ import annotations

import argparse
import gc
import json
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
STATS_OUT = Path(".local/rebuilt/centered_stats.pt")
RUN_MD = Path("outputs/lenses/fit_centered_stats.run.md")
LAYERS = list(range(14, 29))
SKIP_FIRST = 16


def atomic_merge_extra_bundle(extra_path: Path, mean_h: dict[int, torch.Tensor]) -> list[str]:
    """Atomically add mean_h and centered virtual lens specs into the additive extra bundle."""
    b = torch.load(extra_path, map_location="cpu", weights_only=True)
    b["mean_h"] = {int(l): t.float().cpu() for l, t in mean_h.items()}
    meta = b.setdefault("meta", {})
    specs = {
        "centered_jlens": (
            "jlens",
            "Yonatan Kahn & Denis Gorodkov (Fields Institute, 2026)",
            "aisafety.fieldsinstitute.ca/?p=77; Centered J-lens (h - mean_h, W_U - mean_w, unit cols) on HF jlens",
        ),
        "centered_jpp": (
            "jpp",
            "Yonatan Kahn & Denis Gorodkov (Fields Institute, 2026)",
            "aisafety.fieldsinstitute.ca/?p=77; Centered J++ (h - mean_h, W_U - mean_w, unit cols) on HF jpp",
        ),
        "centered_rlens": (
            "rlens_penult",
            "Yonatan Kahn & Denis Gorodkov (Fields Institute, 2026) + stdlogits",
            "aisafety.fieldsinstitute.ca/?p=77; Centered RelP penultimate R-lens (h - mean_h, W_U - mean_w, unit cols)",
        ),
        "centered_resid_pooled": (
            "resid_pooled",
            "Yonatan Kahn & Denis Gorodkov (Fields Institute, 2026)",
            "aisafety.fieldsinstitute.ca/?p=77; Centered pooled R-lens (h - mean_h, W_U - mean_w, unit cols)",
        ),
    }
    for name, (base_ref, author, source) in specs.items():
        meta[name] = {
            "space": "resid",
            "base": base_ref,
            "center_unembed": True,
            "fold_norm_w": False,
            "use_mean_h": True,
            "normalize_cols": True,
            "author": author,
            "source": source,
        }
    tmp = extra_path.with_suffix(".pt.tmp")
    torch.save(b, tmp)
    tmp.replace(extra_path)
    return sorted(specs.keys())


def main() -> None:
    ap = argparse.ArgumentParser(description="Fit corpus residual mean/std for Fields Centered J-lens.")
    ap.add_argument("--model-dir", type=Path, default=MODEL_SNAPSHOT)
    ap.add_argument("--windows", type=Path, default=WINDOWS_PATH)
    ap.add_argument("--base-bundle", type=Path, default=BASE_BUNDLE)
    ap.add_argument("--extra-bundle", type=Path, default=EXTRA_BUNDLE)
    ap.add_argument("--stats-out", type=Path, default=STATS_OUT)
    ap.add_argument("--run-md", type=Path, default=RUN_MD)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--why", default="Compute WikiText corpus residual mean/std for Fields Centered J-lens (L14..28).")
    args = ap.parse_args()

    t0 = time.perf_counter()
    assert torch.cuda.is_available(), "CUDA required"
    dev = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()

    windows: list[list[int]] = json.loads(args.windows.read_text())
    n_win = len(windows)
    seq_len = len(windows[0])
    pos_slice = slice(SKIP_FIRST, seq_len - 1)
    n_pos_per_win = (seq_len - 1) - SKIP_FIRST
    print(f"Loaded {n_win} windows x {seq_len} tokens (valid positions [{SKIP_FIRST}, {seq_len - 1}))", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    model = (
        AutoModelForCausalLM.from_pretrained(args.model_dir, local_files_only=True, dtype=torch.bfloat16)
        .to(dev)
        .eval()
        .requires_grad_(False)
    )
    d_model = int(model.config.hidden_size)
    W_U = model.lm_head.weight.detach().float()
    W_U_mean = W_U.mean(dim=0, keepdim=True)

    sum_h = {l: torch.zeros(d_model, dtype=torch.float64, device=dev) for l in LAYERS}
    sum_sq = {l: torch.zeros(d_model, dtype=torch.float64, device=dev) for l in LAYERS}
    total_tokens = 0

    bs = args.batch_size
    oom_events = 0
    captured: dict[int, torch.Tensor] = {}

    with ExitStack() as st:
        for l in LAYERS:
            blk = model.model.layers[l]

            def hook(_m, _a, out, l=l):
                h = out[0] if isinstance(out, tuple) else out
                captured[l] = h[:, pos_slice, :].detach()

            st.callback(blk.register_forward_hook(hook).remove)

        offset = 0
        with torch.inference_mode():
            while offset < n_win:
                end = min(n_win, offset + bs)
                batch_ids = torch.tensor(windows[offset:end], device=dev, dtype=torch.long)
                try:
                    captured.clear()
                    model.model(input_ids=batch_ids, use_cache=False)
                    for l in LAYERS:
                        h = captured[l].double()
                        sum_h[l].add_(h.sum(dim=(0, 1)))
                        sum_sq[l].add_(h.square().sum(dim=(0, 1)))
                    total_tokens += (end - offset) * n_pos_per_win
                    offset = end
                except torch.cuda.OutOfMemoryError:
                    oom_events += 1
                    captured.clear()
                    gc.collect()
                    torch.cuda.empty_cache()
                    bs = max(1, bs // 2)
                    if bs == 1 and (end - offset) == 1:
                        raise
                    print(f"[OOM #{oom_events}] halving batch_size -> {bs}", flush=True)

    mean_h = {l: (sum_h[l] / total_tokens).float().cpu() for l in LAYERS}
    std_h = {
        l: (sum_sq[l] / total_tokens - (sum_h[l] / total_tokens).square()).clamp_min(1e-12).sqrt().float().cpu()
        for l in LAYERS
    }

    # Routine J-lens readout sanity check (AGENTS.md): compare raw vs centered top-8 tokens on one clue prompt
    probe_text = "Because the animal is known for spinning silk webs in corners, she carefully moved the"
    probe_ids = tok.encode(probe_text, return_tensors="pt").to(dev)
    probe_h: dict[int, torch.Tensor] = {}
    with ExitStack() as st:
        blk = model.model.layers[22]
        st.callback(blk.register_forward_hook(lambda _m, _a, out: probe_h.__setitem__(22, (out[0] if isinstance(out, tuple) else out)[0, -1].detach().float())).remove)
        with torch.inference_mode():
            model.model(input_ids=probe_ids, use_cache=False)

    base_b = torch.load(args.base_bundle, map_location="cpu", weights_only=True)
    J22 = base_b["jlens"][22].float().to(dev)
    h22 = probe_h[22]
    dh22 = h22 - mean_h[22].to(dev)
    # Raw J-lens top-8
    raw_scores = W_U @ (J22 @ h22)
    raw_top = [tok.decode([int(i)]) for i in raw_scores.topk(8).indices]
    # Centered J-lens cosine overlap top-8: ((W_U - mean) J_22) . dh / (||dv|| ||dh||)
    V_c = (W_U - W_U_mean) @ J22
    c_scores = (V_c @ dh22) / (V_c.norm(dim=-1).clamp_min(1e-12) * dh22.norm().clamp_min(1e-12))
    c_top = [tok.decode([int(i)]) for i in c_scores.topk(8).indices]
    del base_b, J22, V_c

    args.stats_out.parent.mkdir(parents=True, exist_ok=True)
    tmp_stats = args.stats_out.with_suffix(".pt.tmp")
    torch.save(
        {
            "layers": LAYERS,
            "mean_h": mean_h,
            "std_h": std_h,
            "n_windows": n_win,
            "total_tokens": total_tokens,
            "skip_first": SKIP_FIRST,
            "seq_len": seq_len,
        },
        tmp_stats,
    )
    tmp_stats.replace(args.stats_out)

    added = atomic_merge_extra_bundle(args.extra_bundle, mean_h)
    elapsed = time.perf_counter() - t0
    peak_gb = torch.cuda.max_memory_allocated() / (1024**3)

    args.run_md.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Tier B: Centered J-Lens Corpus Residual Calibration (`fit_centered_stats`)",
        "",
        f"- **Why / resolve:** {args.why}",
        f"- **Windows:** {n_win} pinned WikiText-103 windows ({total_tokens:,} valid positions across L14..28)",
        f"- **Wall time:** {elapsed:.1f}s | **Peak VRAM:** {peak_gb:.2f} GB | **OOMs:** {oom_events}",
        f"- **Saved stats:** `{args.stats_out}`",
        f"- **Merged into extra bundle:** `{args.extra_bundle}` (added: `{added}`)",
        "",
        "## Routine J-Lens Readout Check (L22, last token of spider-web probe)",
        f"- **Raw J-lens top-8:** `{raw_top}`",
        f"- **Centered J-lens cosine top-8:** `{c_top}`",
        "",
        "## Layer Mean / Std Norms",
        "| Layer | `||mean_h||_2` | `mean(std_h)` | `max(|mean_h|)` |",
        "|--:|--:|--:|--:|",
    ]
    for l in LAYERS:
        lines.append(
            f"| {l} | {mean_h[l].norm().item():.2f} | {std_h[l].mean().item():.3f} | {mean_h[l].abs().max().item():.2f} |"
        )
    args.run_md.write_text("\n".join(lines) + "\n")
    print(f"Done in {elapsed:.1f}s (peak {peak_gb:.2f} GB). Added {added}. Log: {args.run_md}", flush=True)
    print(f"Readout L22 raw={raw_top} | centered={c_top}", flush=True)


if __name__ == "__main__":
    main()
