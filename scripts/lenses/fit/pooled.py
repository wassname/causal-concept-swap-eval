"""Count-pooled R-lenses from the 96-window recipe, without fitting a router.

Adapted from jpp_fit._accumulate_window and workshop_export_pooled_lenses.
An expert's count cancels its mean denominator, so the pooled matrix is
just the sum over all kept source positions divided by their total count.
"""

import argparse
import json
import sys
from contextlib import ExitStack
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

_LENSES_DIR = str(Path(__file__).resolve().parents[1])
if _LENSES_DIR not in sys.path:
    sys.path.insert(0, _LENSES_DIR)

from prepare import MODEL


def capture(model, ids, layers, rows):
    hidden = {}
    blocks = model.model.layers

    def start(module, args):
        return (args[0].detach().requires_grad_(True), *args[1:])

    def record(i, name):
        def hook(module, args, output=None):
            value = args if output is None else output
            hidden[i, name] = value[0] if isinstance(value, tuple) else value

        return hook

    with ExitStack() as stack:
        stack.callback(blocks[layers[0]].register_forward_pre_hook(start).remove)
        for i in layers:
            stack.callback(blocks[i].register_forward_hook(record(i, "resid")).remove)
            stack.callback(blocks[i].mlp.down_proj.register_forward_pre_hook(record(i, "mlp")).remove)
            stack.callback(blocks[i].self_attn.o_proj.register_forward_pre_hook(record(i, "attn")).remove)
        stack.callback(blocks[-1].register_forward_hook(record(-1, "target")).remove)
        model.model(input_ids=ids.expand(rows, -1), use_cache=False)
    return hidden.pop((-1, "target")), hidden


def pooled(model, windows, layers, rows):
    from workspace_lens.lrp import apply_lrp_rules, lrp_rule_config_for_mode

    sums = {}
    positions = slice(16, windows.shape[1] - 1)
    count = windows[:, positions].numel()
    if not count or rows < 1:
        raise ValueError("Need kept positions and a positive row batch")
    with apply_lrp_rules(model, lrp_rule_config_for_mode("rlens")):
        for number, ids in enumerate(windows, 1):
            target, sites = capture(model, ids[None], layers, rows)
            width = target.shape[-1]
            seed = torch.zeros_like(target)
            for start in range(0, width, rows):
                stop = min(width, start + rows)
                lane = torch.arange(stop - start, device=target.device)
                seed.zero_()
                seed[lane, positions, start + lane] = 1
                grads = torch.autograd.grad(target, tuple(sites.values()), seed, retain_graph=stop < width)
                for key, grad in zip(sites, grads, strict=True):
                    if key not in sums:
                        sums[key] = torch.zeros(width, grad.shape[-1], device=grad.device, dtype=torch.float32)
                    sums[key][start:stop].add_(grad[: stop - start, positions].float().sum(1))
                del grads, grad
            del target, sites, seed
            print(f"Pooled {number}/{len(windows)} windows", flush=True)
    return {
        "resid_pooled": {i: (sums[i, "resid"] / count).cpu() for i in layers},
        "wide_pooled": {i: (torch.cat([sums[i, "mlp"], sums[i, "attn"]], dim=1) / count).cpu() for i in layers},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(".local/rebuilt"))
    parser.add_argument("--model-dir", default="Qwen/Qwen3-4B")
    parser.add_argument("--rows", type=int, default=8)
    args = parser.parse_args()
    model = (
        AutoModelForCausalLM.from_pretrained(
            args.model_dir, revision=MODEL, local_files_only=True, dtype=torch.bfloat16
        )
        .cuda()
        .eval()
        .requires_grad_(False)
    )
    windows = torch.tensor(json.loads((args.root / "windows.json").read_text())[:96], device="cuda")
    if windows.shape != (96, 128):
        raise ValueError(windows.shape)
    bundle = torch.load(args.root / "published.pt", map_location="cpu", weights_only=True)
    fits = pooled(model, windows, bundle["layers"], args.rows)
    for name, mats in fits.items():
        bundle[name] = {}
        for layer, mat in mats.items():
            if not torch.isfinite(mat).all() or not mat.any():
                raise ValueError((name, layer))
            bundle[name][layer] = mat.half() if mat.abs().max() < 1e4 else mat.bfloat16()
    torch.save(bundle, args.root / "base.pt")


if __name__ == "__main__":
    main()
