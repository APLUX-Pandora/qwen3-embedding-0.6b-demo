"""Build a persistent local RAG vector index (NumPy + JSON) and query it via the OpenAI Embeddings API.

Counterpart of examples/python/rag_index.py using the same inputs and index format.
First run encodes all sample documents and writes `vectors.npy` + `chunks.json` to `--index-dir`.
Subsequent runs reload the saved index from disk and encode only the query.
"""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from openai import OpenAI

SAMPLES = Path(__file__).resolve().parents[3] / "examples" / "data" / "short_passages.json"
DEFAULT_INDEX_DIR = Path("run/rag_index")
MODEL_ID = "qwen3-embedding-0.6b"
TOP_K = 5


def main():
    parser = argparse.ArgumentParser(description="Build and query a persistent local RAG index via OpenAI API.")
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "http://localhost:7861/v1"))
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "local"))
    parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR)
    parser.add_argument("--query", default=None, help="query text (defaults to the sample question)")
    parser.add_argument("--rebuild", action="store_true", help="rebuild the index even if it already exists")
    parser.add_argument("--top-k", type=int, default=TOP_K)
    args = parser.parse_args()
    run(args)


def run(args):
    samples = json.loads(SAMPLES.read_text(encoding="utf-8"))
    en = samples["languages"]["en"]
    query_text = args.query or en["query"]
    vectors_path = args.index_dir / "vectors.npy"
    chunks_path = args.index_dir / "chunks.json"

    client = OpenAI(base_url=args.base_url, api_key=args.api_key)

    if args.rebuild or not (vectors_path.is_file() and chunks_path.is_file()):
        chunks = [{"document_id": p["document_id"], "text": p["text"]} for p in en["passages"]]
        t0 = perf_counter()
        resp = client.embeddings.create(model=MODEL_ID, input=[c["text"] for c in chunks])
        build_ms = (perf_counter() - t0) * 1000.0
        vectors = np.asarray([row.embedding for row in resp.data], dtype=np.float32)
        args.index_dir.mkdir(parents=True, exist_ok=True)
        np.save(vectors_path, vectors)
        chunks_path.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            f"Index built: {len(chunks)} chunks -> {args.index_dir} "
            f"(shape={vectors.shape}, encode={build_ms:.1f} ms)"
        )
    else:
        t0 = perf_counter()
        vectors = np.load(vectors_path)
        chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
        load_ms = (perf_counter() - t0) * 1000.0
        print(
            f"Index loaded from disk: {len(chunks)} chunks from {args.index_dir} "
            f"(0 docs re-encoded, load={load_ms:.1f} ms)"
        )

    t0 = perf_counter()
    q_resp = client.embeddings.create(
        model=MODEL_ID,
        input=query_text,
        extra_body={"prompt_name": "query"},
    )
    query_ms = (perf_counter() - t0) * 1000.0
    q_vec = np.asarray(q_resp.data[0].embedding, dtype=np.float32)

    scores = vectors @ q_vec
    order = np.argsort(-scores, kind="stable")[: args.top_k]
    print(f"Query: {query_text} (encode={query_ms:.1f} ms)")
    for rank, idx in enumerate(order, start=1):
        chunk = chunks[int(idx)]
        snippet = chunk["text"][:140] + ("..." if len(chunk["text"]) > 140 else "")
        print(f"{rank:2}. {chunk['document_id']}  score={float(scores[idx]):.4f}  {snippet}")


if __name__ == "__main__":
    main()
