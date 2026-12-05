"""Build a persistent local RAG vector index (NumPy + JSON) and query it with the Python SDK.

First run encodes all sample documents and writes `vectors.npy` + `chunks.json` to `--index-dir`.
Subsequent runs reload the saved index from disk and encode only the query.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from _output import result_stream
from pandora_qwen3_embedding_0_6b import EmbeddingModel

SAMPLES = Path(__file__).resolve().parents[1] / "data" / "short_passages.json"
DEFAULT_INDEX_DIR = Path("run/rag_index")
TOP_K = 5


def main():
    parser = argparse.ArgumentParser(description="Build and query a persistent local RAG index using the SDK.")
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR)
    parser.add_argument("--query", default=None, help="query text (defaults to the sample question)")
    parser.add_argument("--rebuild", action="store_true", help="rebuild the index even if it already exists")
    parser.add_argument("--top-k", type=int, default=TOP_K)
    args = parser.parse_args()
    with result_stream() as output:
        run(args, output)


def run(args, output):
    samples = json.loads(SAMPLES.read_text(encoding="utf-8"))
    en = samples["languages"]["en"]
    query_text = args.query or en["query"]
    vectors_path = args.index_dir / "vectors.npy"
    chunks_path = args.index_dir / "chunks.json"

    with EmbeddingModel.from_pretrained(args.model_dir) as model:
        if args.rebuild or not (vectors_path.is_file() and chunks_path.is_file()):
            chunks = [{"document_id": p["document_id"], "text": p["text"]} for p in en["passages"]]
            t0 = perf_counter()
            vectors = model.encode([c["text"] for c in chunks])
            build_ms = (perf_counter() - t0) * 1000.0
            args.index_dir.mkdir(parents=True, exist_ok=True)
            np.save(vectors_path, vectors)
            chunks_path.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")
            print(
                f"Index built: {len(chunks)} chunks -> {args.index_dir} "
                f"(shape={vectors.shape}, encode={build_ms:.1f} ms)",
                file=output,
            )
        else:
            t0 = perf_counter()
            vectors = np.load(vectors_path)
            chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
            load_ms = (perf_counter() - t0) * 1000.0
            print(
                f"Index loaded from disk: {len(chunks)} chunks from {args.index_dir} "
                f"(0 docs re-encoded, load={load_ms:.1f} ms)",
                file=output,
            )

        t0 = perf_counter()
        q_vec = model.encode(query_text, prompt_name="query")
        query_ms = (perf_counter() - t0) * 1000.0

    scores = vectors @ q_vec
    order = np.argsort(-scores, kind="stable")[: args.top_k]
    print(f"Query: {query_text} (encode={query_ms:.1f} ms)", file=output)
    for rank, idx in enumerate(order, start=1):
        chunk = chunks[int(idx)]
        snippet = chunk["text"][:140] + ("..." if len(chunk["text"]) > 140 else "")
        print(f"{rank:2}. {chunk['document_id']}  score={float(scores[idx]):.4f}  {snippet}", file=output)


if __name__ == "__main__":
    main()
