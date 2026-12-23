"""Batched Modal multi-shard fan-out wrapper around scripts/01_run_eval.py.

Uses compact fp16 pooled lens bundles mounted on a persistent Modal Volume and small/mid GPUs
(L4, A10G, or L40S — never oversized GPUs for a 4B model). Writes per-shard outputs + run.md logs
directly to the Volume under `v2_eval_runs/<tag>/` with `vol.commit()` in `finally`.

Usage (always detached for >5 min runs):
  WORKSHOP_MODAL_GPU=L40S modal run --detach scripts/07_run_modal.py \
      --pairs data/holdout_pairs.json \
      --plan outputs/eval_plan.json \
      --tag v3_extra_confirm \
      --shards 16 --prompts-per-batch 4 --max-batch-rows 96 \
      --extra-lens-bundle /archive/pooled_cache/qwen3_4b_extra_lenses_fp16.pt
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import modal

IMAGE_ID = os.environ.get("MODAL_IMAGE_ID", "im-DjSrwjCdvCMxY5MyeiEcyf")
HF_VOLUME = os.environ.get("MODAL_HF_VOLUME", "hf-cache")
ARCHIVE_VOLUME = os.environ.get("MODAL_ARCHIVE_VOLUME", "slow-modes-paper-benchmark")
MODEL_PATH = os.environ.get(
    "MODAL_MODEL_PATH",
    "/hf/hub/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c",
)
LENS_BUNDLE_PATH = os.environ.get(
    "MODAL_LENS_BUNDLE_PATH",
    "/archive/pooled_cache/qwen3_4b_4lenses_fp16.pt",
)

GPU_CHOICE = os.environ.get("WORKSHOP_MODAL_GPU", "A10G")
assert GPU_CHOICE in ("L4", "A10G", "L40S"), f"Refusing oversized GPU {GPU_CHOICE!r} for 4B model (use L4/A10G/L40S)"

image = (
    modal.Image.from_id(IMAGE_ID)
    .add_local_file("scripts/01_run_eval.py", "/root/work/scripts/01_run_eval.py", copy=False)
    .add_local_dir("src/causal_concept_swap", "/root/work/src/causal_concept_swap", copy=False)
)

hf_vol = modal.Volume.from_name(HF_VOLUME).with_mount_options(read_only=True)
arch_vol = modal.Volume.from_name(ARCHIVE_VOLUME)
app = modal.App("causal-concept-swap-eval-batched")


@app.function(
    image=image,
    gpu=GPU_CHOICE,
    cpu=4.0,
    memory=24576,
    timeout=7200,
    retries=0,
    max_containers=16,
    volumes={"/hf": hf_vol, "/archive": arch_vol},
    env={
        "HF_HUB_OFFLINE": "1",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUNBUFFERED": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    },
)
def run_shard(
    shard_idx: int,
    shard_names: list[str],
    pairs_text: str,
    plan_text: str,
    tag: str,
    prompts_per_batch: int,
    max_batch_rows: int,
    compact_every: int,
    n_samples: int | None,
    extra_lens_bundle: str = "",
    lazy_controls: bool = False,
    position_mask: str = "",
) -> dict:
    t0 = time.perf_counter()
    work = Path("/root/work")
    out_vol_dir = Path("/archive/v2_eval_runs") / tag
    out_vol_dir.mkdir(parents=True, exist_ok=True)
    local_out = work / "outputs"
    if local_out.exists() or local_out.is_symlink():
        local_out.unlink()
    local_out.symlink_to(out_vol_dir)

    pairs_file = work / f"pairs_s{shard_idx}.json"
    names_file = work / f"names_s{shard_idx}.txt"
    plan_file = work / f"plan_s{shard_idx}.json"
    pairs_file.write_text(pairs_text)
    names_file.write_text("\n".join(shard_names) + "\n")
    plan_file.write_text(plan_text)

    shard_tag = f"{tag}_s{shard_idx:02d}"
    final_shard_json = out_vol_dir / f"curve_{shard_tag}.json"
    if final_shard_json.exists():
        print(f"Shard {shard_idx} already complete at {final_shard_json}; skipping.", flush=True)
        return {
            "shard": shard_idx,
            "n_items": len(shard_names),
            "tag": shard_tag,
            "elapsed_s": 0.0,
            "vol_path": f"v2_eval_runs/{tag}/curve_{shard_tag}.json",
            "skipped": True,
        }

    cmd = [
        sys.executable,
        "-u",
        str(work / "scripts/01_run_eval.py"),
        "--pairs", str(pairs_file),
        "--names", str(names_file),
        "--plan", str(plan_file),
        "--tag", shard_tag,
        "--lens-bundle", LENS_BUNDLE_PATH,
        "--model-dir", MODEL_PATH,
        "--prompts-per-batch", str(prompts_per_batch),
        "--max-batch-rows", str(max_batch_rows),
        "--compact-every", str(compact_every),
    ]
    if n_samples is not None:
        cmd += ["--n-samples", str(n_samples)]
    if extra_lens_bundle:
        cmd += ["--extra-lens-bundle", extra_lens_bundle]
    if lazy_controls:
        cmd += ["--lazy-controls"]
    if position_mask:
        cmd += ["--position-mask", position_mask]

    env = dict(os.environ)
    env["PYTHONPATH"] = str(work / "src")
    try:
        proc = subprocess.run(cmd, cwd=str(work), env=env, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Shard {shard_idx} failed with exit code {proc.returncode}")
    finally:
        arch_vol.commit()

    elapsed = time.perf_counter() - t0
    return {
        "shard": shard_idx,
        "n_items": len(shard_names),
        "tag": shard_tag,
        "elapsed_s": round(elapsed, 1),
        "vol_path": f"v2_eval_runs/{tag}/curve_{shard_tag}.json",
    }


@app.function(
    image=image,
    cpu=0.5,
    memory=1024,
    timeout=14400,
    retries=0,
    volumes={"/archive": arch_vol},
)
def run_all_shards(
    shard_pairs: list[tuple[int, list[str]]],
    pairs_text: str,
    plan_text: str,
    tag: str,
    prompts_per_batch: int,
    max_batch_rows: int,
    compact_every: int,
    n_samples: int | None,
    extra_lens_bundle: str = "",
    gpu_choice: str = "A10G",
    lazy_controls: bool = False,
    position_mask: str = "",
) -> list[dict]:
    handles = [
        (
            i,
            run_shard.spawn(
                i,
                s,
                pairs_text,
                plan_text,
                tag,
                prompts_per_batch,
                max_batch_rows,
                compact_every,
                n_samples,
                extra_lens_bundle,
                lazy_controls,
                position_mask,
            ),
        )
        for i, s in shard_pairs
    ]
    out = []
    for i, h in handles:
        res = h.get()
        print(f"Shard {i} done: {res}", flush=True)
        out.append(res)
    receipt = Path("/archive/v2_eval_runs") / tag / "MANIFEST_DONE.json"
    receipt.parent.mkdir(parents=True, exist_ok=True)
    receipt.write_text(json.dumps({"tag": tag, "gpu": gpu_choice, "shards": out}, indent=2))
    arch_vol.commit()
    return out


@app.local_entrypoint()
def main(
    pairs: str,
    plan: str,
    tag: str,
    names: str = "",
    shards: int = 12,
    only_shard: int = -1,
    prompts_per_batch: int = 4,
    max_batch_rows: int = 96,
    compact_every: int = 16,
    n_samples: int = 0,
    extra_lens_bundle: str = "",
    lazy_controls: bool = False,
    position_mask: str = "",
):
    pairs_text = Path(pairs).read_text()
    plan_text = Path(plan).read_text()
    plan_d = json.loads(plan_text)
    if names:
        all_names = [x.strip() for x in Path(names).read_text().splitlines() if x.strip()]
    else:
        all_names = list(plan_d["prompts"]["on"])

    shard_lists = [all_names[i::shards] for i in range(shards)]
    shard_pairs = [(i, s) for i, s in enumerate(shard_lists) if s and (only_shard < 0 or i == only_shard)]
    ns_arg = n_samples if n_samples > 0 else None
    print(
        f"Launching {len(shard_pairs)} shard(s) via detached CPU orchestrator on gpu={GPU_CHOICE} "
        f"for {sum(len(s) for _, s in shard_pairs)}/{len(all_names)} items (tag={tag})",
        flush=True,
    )
    res = run_all_shards.remote(
        shard_pairs,
        pairs_text,
        plan_text,
        tag,
        prompts_per_batch,
        max_batch_rows,
        compact_every,
        ns_arg,
        extra_lens_bundle,
        GPU_CHOICE,
        lazy_controls,
        position_mask,
    )
    print(f"All {len(res)} shard(s) completed for tag={tag}", flush=True)
