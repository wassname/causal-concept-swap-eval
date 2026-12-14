#!/usr/bin/env python3
"""CPU-only builder for the additive extra J-lens bundle (.local/rebuilt/extra.pt).
Packs Priority-1 HuggingFace Qwen3-4B checkpoints and zero-refit transforms (one best concept-swap
variant per author):
  - rlens_tangang : Angela Tang (2026), tangang8/jspace-lenses (436-prompt WikiText R-lens, final target)
  - rlens_penult  : stdlogits & Kaley Brauer (2026), stdlogits/rs-lenses-qwen3 (1k DCLM RelP R-lens, L-2 target)
  - slens         : Theia Vogel / stdlogits (2026), stdlogits/rs-lenses-qwen3 (forward-mode RelP S-lens / K-lens)
  - slens_polar   : stdlogits §29 polar factor (K K^T)^{-1/2} K (10% mean eigenvalue floor)
  - ctrl_jlens    : Jian Gu et al. (2026, LexFrame) / ridge controllability (J J^T + 0.05 s2_mean I)^{-1} J
  - ctrl_jpp      : same ridge controllability inverse on J++
  - id_sub_jlens  : Ikailo John Sessford (2026), identity-subtracted M = J - (tr(J)/d) I
  - shrink_jlens  : willkn (2026), identity shrinkage J + 0.5 I
  - Virtual zero-storage wrapper specs in `meta`:
      uc_jlens, uc_jpp           : Finn Cairns / Second Look Research (2026), unembedding-centered
      gain_uc_jlens, gain_uc_jpp : Caleb Briggs (2026) / Wu et al. (2026), RMSNorm gain-folded centered unembedding

Usage:
  uv run python scripts/lenses/build_extra_lenses.py
-- AGY/Gemini
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from safetensors import safe_open

LAYERS = list(range(14, 29))
DEFAULT_BASE_BUNDLE = Path(".local/rebuilt/published.pt")
DEFAULT_STDLOGITS_DIR = Path(".local/rebuilt")
DEFAULT_TANGANG_PATH = Path(".local/rebuilt/rlens/lens_fp32.pt")
DEFAULT_MODEL_SNAPSHOT = (
    Path.home()
    / ".cache/huggingface/hub/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c"
)
DEFAULT_OUT = Path(".local/rebuilt/extra.pt")
CTRL_RHO = 0.05
SHRINK_LAMBDA = 0.5
POLAR_FLOOR_FRAC = 0.10


def pack_tensor(name: str, t: torch.Tensor, stats: dict) -> torch.Tensor:
    tf = t.float()
    amax = float(tf.abs().max())
    dt = torch.float16 if amax < 1e4 else torch.bfloat16
    tp = tf.to(dt).contiguous()
    rel_err = float((tp.float() - tf).norm() / tf.norm().clamp_min(1e-12))
    s = stats.setdefault(
        name, {"dtype": str(dt), "max_abs": 0.0, "max_rel_err": 0.0, "shape": list(tp.shape)}
    )
    s["max_abs"] = max(s["max_abs"], amax)
    s["max_rel_err"] = max(s["max_rel_err"], rel_err)
    return tp


def polar_factor_slens(K: torch.Tensor, floor_frac: float = POLAR_FLOOR_FRAC) -> torch.Tensor:
    """Compute stdlogits §29 polar factor U = (K K^T)^{-1/2} K with eigenvalues floored at floor_frac * mean."""
    Kf = K.double()
    G = Kf @ Kf.T
    G = 0.5 * (G + G.T)
    evals, evecs = torch.linalg.eigh(G)
    evals = evals.clamp_min(0.0)
    floor = float(evals.mean()) * floor_frac
    inv_sqrt = evals.clamp_min(floor).rsqrt()
    U = (evecs * inv_sqrt.unsqueeze(0)) @ (evecs.T @ Kf)
    return U.float()


def ridge_ctrl_operator(J: torch.Tensor, rho: float = CTRL_RHO) -> torch.Tensor:
    """Return J_ctrl = (J J^T + rho * s2_mean * I)^{-1} J so (U @ J_ctrl).T = J^T (J J^T + lam I)^{-1} U^T."""
    Jf = J.double()
    d = Jf.shape[0]
    G = Jf @ Jf.T
    s2_mean = float(torch.trace(G)) / d
    lam = rho * max(s2_mean, 1e-12)
    A = G + lam * torch.eye(d, dtype=torch.float64)
    L = torch.linalg.cholesky(A)
    J_ctrl = torch.cholesky_solve(Jf, L)
    return J_ctrl.float()


def main() -> None:
    ap = argparse.ArgumentParser(description="Build additive extra J-lens fp16 bundle on CPU.")
    ap.add_argument("--base-bundle", type=Path, default=DEFAULT_BASE_BUNDLE)
    ap.add_argument("--stdlogits-dir", type=Path, default=DEFAULT_STDLOGITS_DIR)
    ap.add_argument("--tangang-path", type=Path, default=DEFAULT_TANGANG_PATH)
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_SNAPSHOT)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    t0 = time.perf_counter()
    base = torch.load(args.base_bundle, map_location="cpu", weights_only=True)

    # Read final RMSNorm weight directly from safetensors shard (no full model load)
    norm_shard = args.model_dir / "model-00003-of-00003.safetensors"
    with safe_open(norm_shard, framework="pt", device="cpu") as f:
        norm_w = f.get_tensor("model.norm.weight").float()
    assert norm_w.shape == (2560,), f"Unexpected norm_w shape {norm_w.shape}"

    bundle: dict = {
        "layers": LAYERS,
        "norm_w": norm_w.half(),
        "meta": {},
        "stats": {},
    }

    def register_meta(
        name: str,
        *,
        author: str,
        source: str,
        base_lens_ref: str | None = None,
        center_unembed: bool = False,
        fold_norm_w: bool = False,
        use_mean_h: bool = False,
        normalize_cols: bool = False,
        space: str = "resid",
    ) -> None:
        bundle["meta"][name] = {
            "space": space,
            "base": base_lens_ref or name,
            "center_unembed": center_unembed,
            "fold_norm_w": fold_norm_w,
            "use_mean_h": use_mean_h,
            "normalize_cols": normalize_cols,
            "author": author,
            "source": source,
        }

    # 1. Angela Tang (2026) — 436-prompt WikiText R-lens (final target)
    if args.tangang_path.exists():
        td = torch.load(args.tangang_path, map_location="cpu", weights_only=True)
        bundle["rlens_tangang"] = {l: pack_tensor("rlens_tangang", td["J"][l], bundle["stats"]) for l in LAYERS}
        register_meta(
            "rlens_tangang",
            author="Angela Tang (2026)",
            source="hf:tangang8/jspace-lenses/qwen3-4b/rlens/lens_fp32.pt (436 WikiText prompts, target=L-1)",
        )
        del td
        print(f"packed rlens_tangang ({time.perf_counter() - t0:.1f}s): {bundle['stats']['rlens_tangang']}", flush=True)
    else:
        print(f"SKIP rlens_tangang: missing {args.tangang_path}", flush=True)

    # 2. stdlogits & Kaley Brauer (2026) — penultimate-target RelP R-lens (1k DCLM docs)
    rl_path = args.stdlogits_dir / "r-lens/lens.pt"
    if rl_path.exists():
        rl = torch.load(rl_path, map_location="cpu", weights_only=True)
        bundle["rlens_penult"] = {l: pack_tensor("rlens_penult", rl["J"][l], bundle["stats"]) for l in LAYERS}
        register_meta(
            "rlens_penult",
            author="stdlogits & Kaley Brauer (2026)",
            source="hf:stdlogits/rs-lenses-qwen3/qwen3-4b/r-lens/lens.pt (1000 DCLM docs, RelP, target=L-2)",
        )
        del rl
        print(f"packed rlens_penult ({time.perf_counter() - t0:.1f}s): {bundle['stats']['rlens_penult']}", flush=True)
    else:
        print(f"SKIP rlens_penult: missing {rl_path}", flush=True)

    # 3. Theia Vogel / stdlogits (2026) — forward-mode RelP S-lens (K-lens) + polar factor
    sl_path = args.stdlogits_dir / "s-lens/out.pt"
    if sl_path.exists():
        sl = torch.load(sl_path, map_location="cpu", weights_only=True)
        bundle["slens"] = {}
        bundle["slens_polar"] = {}
        for l in LAYERS:
            K_l = sl["K"][l].float()
            # K_l maps centered W_E[a] -> h_l; evaluator computes V = (U @ J_equiv).T = J_equiv.T @ U.T,
            # so store J_equiv = K_l.T with center_unembed=True.
            bundle["slens"][l] = pack_tensor("slens", K_l.T, bundle["stats"])
            U_l = polar_factor_slens(K_l)
            bundle["slens_polar"][l] = pack_tensor("slens_polar", U_l.T, bundle["stats"])
        register_meta(
            "slens",
            author="Theia Vogel / stdlogits (2026)",
            source="hf:stdlogits/rs-lenses-qwen3/qwen3-4b/s-lens/out.pt (forward RelP K-lens, K_l^T, centered W_E)",
            center_unembed=True,
        )
        register_meta(
            "slens_polar",
            author="stdlogits §29 (2026)",
            source="hf:stdlogits/rs-lenses-qwen3/qwen3-4b/s-lens/out.pt polar factor (K K^T)^{-1/2} K (10% floor)",
            center_unembed=True,
        )
        del sl
        print(f"packed slens ({time.perf_counter() - t0:.1f}s): {bundle['stats']['slens']}", flush=True)
        print(f"packed slens_polar ({time.perf_counter() - t0:.1f}s): {bundle['stats']['slens_polar']}", flush=True)
    else:
        print(f"SKIP slens/slens_polar: missing {sl_path}", flush=True)

    # 4. Zero-refit matrix transforms on base HF jlens & jpp
    bundle["ctrl_jlens"] = {}
    bundle["ctrl_jpp"] = {}
    bundle["id_sub_jlens"] = {}
    bundle["shrink_jlens"] = {}
    eye = torch.eye(2560, dtype=torch.float32)
    for l in LAYERS:
        J_jl = base["jlens"][l].float()
        J_jp = base["jpp"][l].float()
        bundle["ctrl_jlens"][l] = pack_tensor("ctrl_jlens", ridge_ctrl_operator(J_jl, CTRL_RHO), bundle["stats"])
        bundle["ctrl_jpp"][l] = pack_tensor("ctrl_jpp", ridge_ctrl_operator(J_jp, CTRL_RHO), bundle["stats"])
        alpha_id = float(torch.trace(J_jl)) / J_jl.shape[0]
        bundle["id_sub_jlens"][l] = pack_tensor("id_sub_jlens", J_jl - alpha_id * eye, bundle["stats"])
        bundle["shrink_jlens"][l] = pack_tensor("shrink_jlens", J_jl + SHRINK_LAMBDA * eye, bundle["stats"])

    register_meta(
        "ctrl_jlens",
        author="Jian Gu et al. (2026, LexFrame) / Controllability lens",
        source=f"arXiv:2610.22169; (J J^T + {CTRL_RHO}*s2_mean*I)^(-1) J on HF jlens",
        center_unembed=True,
    )
    register_meta(
        "ctrl_jpp",
        author="Jian Gu et al. (2026, LexFrame) / Controllability lens",
        source=f"arXiv:2610.22169; (J J^T + {CTRL_RHO}*s2_mean*I)^(-1) J on HF jpp",
        center_unembed=True,
    )
    register_meta(
        "id_sub_jlens",
        author="Ikailo John Sessford (2026)",
        source="doi:10.5281/zenodo.22293929; M = J - (tr(J)/d) I on HF jlens",
    )
    register_meta(
        "shrink_jlens",
        author="willkn (2026)",
        source=f"LW vHxGD5HKsFuBStirq; J + {SHRINK_LAMBDA}*I on HF jlens",
    )

    # 5. Zero-storage virtual wrappers (use base bundle matrices directly at load time)
    register_meta(
        "uc_jlens",
        author="Finn Cairns / Second Look Research (2026)",
        source="secondlookresearch.com/gpt2-global-workspace/; unembedding-centered (W_U - mean) J",
        base_lens_ref="jlens",
        center_unembed=True,
    )
    register_meta(
        "uc_jpp",
        author="Finn Cairns / Second Look Research (2026)",
        source="secondlookresearch.com/gpt2-global-workspace/; unembedding-centered (W_U - mean) J++",
        base_lens_ref="jpp",
        center_unembed=True,
    )
    register_meta(
        "gain_uc_jlens",
        author="Caleb Briggs (2026) / Yicun Wu et al. (2026)",
        source="LW SH7AnKDAiFFsNDWkq & arXiv:2612.02867; gain-folded centered (W_U diag(gamma) - mean) J",
        base_lens_ref="jlens",
        center_unembed=True,
        fold_norm_w=True,
    )
    register_meta(
        "gain_uc_jpp",
        author="Caleb Briggs (2026) / Yicun Wu et al. (2026)",
        source="LW SH7AnKDAiFFsNDWkq & arXiv:2612.02867; gain-folded centered (W_U diag(gamma) - mean) J++",
        base_lens_ref="jpp",
        center_unembed=True,
        fold_norm_w=True,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".pt.tmp")
    torch.save(bundle, tmp)
    tmp.replace(args.out)
    size_mb = args.out.stat().st_size / (1024 * 1024)
    print(
        f"Saved {args.out} ({size_mb:.1f} MB) with {len(bundle['meta'])} lenses "
        f"in {time.perf_counter() - t0:.1f}s: {sorted(bundle['meta'].keys())}",
        flush=True,
    )


if __name__ == "__main__":
    main()
