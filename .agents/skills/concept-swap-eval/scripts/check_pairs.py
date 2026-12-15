#!/usr/bin/env python3
"""Check mechanical pair invariants. Semantic validity requires a full card audit."""

import argparse
import json
import sys
from pathlib import Path

from causal_concept_swap.items import expand_pairs, manifest_errors, token_id_errors


def validate_manifest(path: Path, model_dir: str = "") -> list[str]:
    errors = manifest_errors(json.loads(path.read_text()))
    if model_dir:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        items, tools = expand_pairs(path)
        errors.extend(token_id_errors(items, tok, tools))
    return errors


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("manifests", nargs="+", type=Path, help="One or more pair JSON files")
    ap.add_argument("--model-dir", default="", help="Optional local HF tokenizer for single-token and rendered-prompt checks")
    args = ap.parse_args()

    total_errs = 0
    for path in args.manifests:
        errs = validate_manifest(path, model_dir=args.model_dir)
        n_pairs = len(json.loads(path.read_text())["pairs"])
        print(f"{path}: {n_pairs} pairs | mechanical_errors={len(errs)} (semantic validity UNCHECKED)")
        for e in errs[:40]:
            print(f"  ERROR: {e}")
        if len(errs) > 40:
            print(f"  ... ({len(errs) - 40} more)")
        total_errs += len(errs)

    sys.exit(1 if total_errs else 0)


if __name__ == "__main__":
    main()
