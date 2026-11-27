"""Embed BEIR SciFact with bge-small-en-v1.5 and write .fvecs files.

The corpus and queries come from the rag-evals download (data/scifact). Each
document is embedded as "title text", the same text rag-evals indexes, with
fastembed's passage prefix; claims use the query prefix. Vectors are already
L2-normalised by fastembed, so cosine similarity equals the dot product.

usage (from a Python env with fastembed, e.g. rag-evals):
  python scripts/export_scifact.py --scifact ../rag-evals/data/scifact --out data
  python scripts/export_scifact.py ... --model-dir /path/to/bge-small-onnx   # offline model files

Output: corpus.fvecs, corpus.ids, queries.fvecs, queries.ids. The .fvecs format is
the usual ANN benchmark one: per vector an int32 dimension, then float32 values,
little endian.
"""

import argparse
import json
import struct
import time
from collections.abc import Iterable
from pathlib import Path

import numpy as np
from fastembed import TextEmbedding

MODEL = "BAAI/bge-small-en-v1.5"


def read_jsonl(path: Path) -> list[dict[str, str]]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def write_fvecs(path: Path, vectors: Iterable[np.ndarray]) -> int:
    n = 0
    with path.open("wb") as f:
        for v in vectors:
            v = np.asarray(v, dtype="<f4")
            f.write(struct.pack("<i", v.shape[0]))
            f.write(v.tobytes())
            n += 1
    return n


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--scifact", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("data"))
    p.add_argument("--model-dir", type=Path, help="local ONNX model files instead of a download")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    kwargs = {"specific_model_path": str(args.model_dir)} if args.model_dir else {}
    model = TextEmbedding(model_name=MODEL, **kwargs)

    corpus = read_jsonl(args.scifact / "corpus.jsonl")
    queries = read_jsonl(args.scifact / "queries.jsonl")

    t0 = time.perf_counter()
    texts = [f"{d.get('title', '')} {d['text']}".strip() for d in corpus]
    n = write_fvecs(args.out / "corpus.fvecs", model.passage_embed(texts))
    (args.out / "corpus.ids").write_text("\n".join(d["_id"] for d in corpus) + "\n")
    t1 = time.perf_counter()
    m = write_fvecs(args.out / "queries.fvecs", model.query_embed([q["text"] for q in queries]))
    (args.out / "queries.ids").write_text("\n".join(q["_id"] for q in queries) + "\n")
    t2 = time.perf_counter()
    print(f"corpus: {n} vectors in {t1 - t0:.1f}s; queries: {m} vectors in {t2 - t1:.1f}s -> {args.out}")


if __name__ == "__main__":
    main()
