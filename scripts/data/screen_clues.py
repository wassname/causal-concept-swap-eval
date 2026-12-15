"""Screen draft pairs with unedited Qwen3-4B and J++ at the actual clue tokens only."""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from causal_concept_swap.artifacts import digest
from causal_concept_swap.cards import pairs_missing_leads
from causal_concept_swap.items import clue_prefix, expand_pairs, manifest_errors, token_id_errors

LAYERS = (22, 26)
MODEL = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c"


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pairs", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--model-dir", type=Path, default=MODEL)
    ap.add_argument("--bundle", type=Path, default=Path(".local/rebuilt/published.pt"))
    ap.add_argument("--batch", type=int, default=2, help="One pair per batch for review; use 16 for faster exploratory screens")
    ap.add_argument("--max-new", type=int, default=1536)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--require-leads", action="store_true", help="Skip both baselines unless both leading directions appear in their J++ top six")
    mode.add_argument("--readouts-only", action="store_true", help="Recheck J++ without generating or scoring any replies")
    args = ap.parse_args()
    if args.batch < 1 or args.max_new < 1:
        ap.error("--batch and --max-new must be positive")
    manifest = json.loads(args.pairs.read_text())
    if errors := manifest_errors(manifest):
        raise ValueError("\n".join(errors))
    items, tools = expand_pairs(manifest)
    tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, padding_side="left")
    if errors := token_id_errors(items[::2], tok):
        raise ValueError("\n".join(errors))
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, local_files_only=True, dtype=torch.bfloat16).cuda().eval()
    bundle = torch.load(args.bundle, mmap=True, map_location="cpu", weights_only=True)["jpp"]
    matrices = {layer: bundle[layer].cuda().float() for layer in LAYERS}
    norm = model.model.norm
    unembed = model.lm_head.weight.float().T
    prompts = {}
    for item in items:
        prompt = tok.apply_chat_template(
            [{"role": "user", "content": item["user"]}], tools=tools if item["format"] == "tool" else None,
            tokenize=False, enable_thinking=True, add_generation_prompt=True,
        )
        prompts[item["name"]] = prompt
        clue = item["clue"]
        if not clue or prompt.count(clue) != 1:
            raise ValueError(f"{item['name']}: expected one nonempty clue")
        start = prompt.index(clue)
        enc = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
        prefix, positions = clue_prefix(enc.input_ids, enc.offset_mapping, start, start + len(clue))
        item["prompt_ids"] = enc.input_ids
        item["readout_prefix_len"] = len(prefix)
        item["readout_text"] = tok.decode(prefix[positions[0]:])
        ids = torch.tensor([prefix], device="cuda")
        hs = model.model(input_ids=ids, use_cache=False, output_hidden_states=True).hidden_states
        item["clue_rows"] = []
        for layer in LAYERS:
            # Hidden state zero is the embedding; J++ reads the residual after block `layer`.
            h = hs[layer + 1][0, positions].float() @ matrices[layer].T
            projected = h * (h.square().mean(-1, keepdim=True) + norm.variance_epsilon).rsqrt() * norm.weight.float()
            ids_top = (projected @ unembed).topk(32).indices.tolist()
            for pos, top in zip(positions, ids_top, strict=True):
                item["clue_rows"].append({"layer": layer, "lens": "jpp", "pos": pos,
                                          "at": tok.decode([enc.input_ids[pos]]), "top": [tok.decode([i]) for i in top]})
    skipped = pairs_missing_leads(items) if args.require_leads else set()
    eligible = []
    for item in items:
        if args.readouts_only or item["pair"] in skipped:
            item["baseline_skipped"] = "readouts only" if args.readouts_only else "missing lead in pair"
        else:
            eligible.append(item)
    print(f"Read {len(items)} spans at {LAYERS}; generating {len(eligible)} baselines; skipped {(len(items) - len(eligible)) // 2} pairs", flush=True)
    eos = model.generation_config.eos_token_id
    stops = set(eos) if isinstance(eos, list) else {eos}
    for i in range(0, len(eligible), args.batch):
        chunk = eligible[i:i + args.batch]
        texts = [prompts[it["name"]] for it in chunk]
        batch = tok(texts, add_special_tokens=False, padding=True, return_tensors="pt").to("cuda")
        generated = model.generate(**batch, do_sample=False, max_new_tokens=args.max_new, use_cache=True)
        rows = generated[:, batch.input_ids.shape[1]:].tolist()
        answers = tok.batch_decode(rows, skip_special_tokens=True)
        for item, reply, row in zip(chunk, answers, rows, strict=True):
            item["clean"] = {"on": {"reply": reply.strip(), "truncated": stops.isdisjoint(row)}}
        print(f"Greedy {i + len(answers)}/{len(eligible)}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config["manifest_sha256"] = digest(manifest)
    args.out.write_text(json.dumps({"config": config, "items": {it["name"]: it for it in items}}, ensure_ascii=False))
    print(f"Wrote {args.out}. Review both sides before using any pair.")


if __name__ == "__main__":
    main()
