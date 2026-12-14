"""Stage pinned public Qwen3-4B inputs. No workshop checkout or Modal volume required."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download, snapshot_download

MODEL = "1cfa9a7208912126459214e8b04321603b3df60c"
PUBLISHED = "d2527c3cdbaa60dd4b65cbca1604921f044e989a"
CHECKPOINTS = {
    "jlens": ("Qwen3-4B_jacobian_lens.pt", "9c94a43ac2db2debbab36acb74480f49a3ac411fb3d7fa8e5461377028e74606"),
    "jpp": ("Qwen3-4B_jpp_lens.pt", "893f7da243ab60d0628548a8c2b3afebaa45afdb1877d1c11521fde53209722d"),
}
EXTRAS = [
    (
        "tangang8/jspace-lenses",
        "593d6ee8212b5b7db8b71e54ba542043dc7992f1",
        "rlens/lens_fp32.pt",
        "f2352323d929498ebfe3f46e7d09ccc8d4fb1030ef53487565710578831eef73",
    ),
    (
        "stdlogits/rs-lenses-qwen3",
        "59b14453eb1f178c012765848f57f665bac37842",
        "r-lens/lens.pt",
        "50d1db28888a46d53cebed43e5bd47b2c52c6f7b373423cb92e254893eb07554",
    ),
    (
        "stdlogits/rs-lenses-qwen3",
        "59b14453eb1f178c012765848f57f665bac37842",
        "s-lens/out.pt",
        "e43b614502daf0df5e0e7d3d293b45db2d4adf92deca854b42872835607da0a0",
    ),
]


def verified(path, digest):
    with Path(path).open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"Unexpected SHA-256: {path}")
    return Path(path)


def windows(model_dir, out):
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    shard = hf_hub_download(
        "Salesforce/wikitext",
        "wikitext-103-raw-v1/train-00000-of-00002.parquet",
        repo_type="dataset",
        revision="b08601e04326c79dfdd32d625aee71d232d685c3",
        token=False,
    )
    verified(shard, "74da360f23826045b3e6ac6375411fdb15f003030aa74f2596ed08b857cb9212")
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    buffer, ids = "", []
    for batch in pq.ParquetFile(shard).iter_batches(batch_size=4096, columns=["text"]):
        for row in batch.column(0).to_pylist():
            text = row.strip()
            if not text or text.startswith("="):
                continue
            buffer += " " + text
            while len(buffer) > 2000:
                ids.append(tok(buffer[:2000].strip(), truncation=True, max_length=128).input_ids)
                buffer = buffer[2000:]
                if len(ids) == 479:
                    raw = (json.dumps(ids, separators=(",", ":")) + "\n").encode()
                    if (
                        hashlib.sha256(raw).hexdigest()
                        != "9dae964a8189d79528711f68c42e5d483dc26196796f8875164713f4ef35ac95"
                    ):
                        raise ValueError("WikiText reconstruction does not match the 479 reference windows")
                    out.write_bytes(raw)
                    return
    raise ValueError("Incomplete WikiText input")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(".local/rebuilt"))
    parser.add_argument("--extras", action="store_true", help="Also download Tang and stdlogits checkpoints")
    args = parser.parse_args()
    root = args.out
    root.mkdir(parents=True, exist_ok=True)
    model_dir = snapshot_download(
        "Qwen/Qwen3-4B",
        revision=MODEL,
        token=False,
        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"],
    )
    for file in ["config.json", "tokenizer.json", "model.safetensors.index.json"]:
        if not (Path(model_dir) / file).is_file():
            raise FileNotFoundError(file)
    print("Model:", model_dir, flush=True)
    windows(model_dir, root / "windows.json")
    bundle = {"layers": list(range(14, 29))}
    for name, (file, digest) in CHECKPOINTS.items():
        path = hf_hub_download(
            "neuronpedia/jacobian-lens",
            f"qwen3-4b/{name}/Salesforce-wikitext/{file}",
            revision=PUBLISHED,
            token=False,
        )
        matrix = torch.load(verified(path, digest), map_location="cpu", weights_only=True, mmap=True)["J"]
        bundle[name] = {i: matrix[i].half().clone() for i in bundle["layers"]}
    torch.save(bundle, root / "published.pt")
    if args.extras:
        for repo, revision, file, digest in EXTRAS:
            path = hf_hub_download(repo, f"qwen3-4b/{file}", revision=revision, token=False)
            dst = root / file
            dst.parent.mkdir(exist_ok=True)
            if not dst.exists():
                dst.symlink_to(verified(path, digest).resolve())
            verified(dst, digest)
    print("Prepared", root, flush=True)


if __name__ == "__main__":
    main()
