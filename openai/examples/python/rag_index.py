"""Build a persistent local RAG vector index (NumPy + JSON) and query it via the OpenAI Embeddings API.

Counterpart of examples/python/rag_index.py using the same mixed Chinese/English knowledge folder,
chunking rules, and index format (vectors.npy + chunks.json).
"""
import argparse
import json
import os
from pathlib import Path
import re
from time import perf_counter

import numpy as np
from openai import OpenAI

KNOWLEDGE_DIR = Path(__file__).resolve().parents[3] / "examples" / "assets" / "knowledge"
DEFAULT_INDEX_DIR = Path("run/rag_index")
MODEL_ID = "qwen3-embedding-0.6b"
DEFAULT_QUERIES = [
    "Why does cosine similarity reduce to a dot product for unit vectors?",
    "二次运行检索时如何避免重复编码文档？",
]
MAX_CHUNK_CHARS = 360
OVERLAP_CHARS = 60
TOP_K = 3


def chunk_paragraph(text, max_chars=MAX_CHUNK_CHARS, overlap=OVERLAP_CHARS):
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]
    chunks = []
    step = max(1, max_chars - overlap)
    start = 0
    while start < len(text):
        piece = text[start : start + max_chars].strip()
        if piece:
            chunks.append(piece)
        if start + max_chars >= len(text):
            break
        start += step
    return chunks


def load_knowledge_chunks(knowledge_dir):
    chunks = []
    files = sorted(
        p for p in knowledge_dir.iterdir()
        if p.is_file() and p.suffix.lower() in (".md", ".txt")
    )
    for path in files:
        content = path.read_text(encoding="utf-8")
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", content) if p.strip()]
        chunk_idx = 0
        for para in paragraphs:
            for piece in chunk_paragraph(para):
                chunks.append({
                    "source": path.name,
                    "chunk_id": chunk_idx,
                    "text": piece,
                })
                chunk_idx += 1
    return chunks


def main():
    parser = argparse.ArgumentParser(description="Build and query a local bilingual RAG index via OpenAI API.")
    parser.add_argument("query", nargs="?", default=None, help="optional query text")
    parser.add_argument("--rebuild", action="store_true", help="rebuild the index from scratch")
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "http://localhost:7861/v1"))
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "local"))
    parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR)
    parser.add_argument("--top-k", type=int, default=TOP_K)
    args = parser.parse_args()
    run(args)


def run(args):
    queries = [args.query] if args.query else list(DEFAULT_QUERIES)
    vectors_path = args.index_dir / "vectors.npy"
    chunks_path = args.index_dir / "chunks.json"

    client = OpenAI(base_url=args.base_url, api_key=args.api_key)

    vectors = None
    chunks = None
    if not args.rebuild and vectors_path.is_file() and chunks_path.is_file():
        t0 = perf_counter()
        meta = json.loads(chunks_path.read_text(encoding="utf-8"))
        loaded_vecs = np.load(vectors_path)
        if (
            isinstance(meta, dict)
            and meta.get("model_id") == MODEL_ID
            and isinstance(meta.get("dimensions"), int)
            and loaded_vecs.ndim == 2
            and loaded_vecs.shape == (len(meta.get("chunks", [])), meta["dimensions"])
        ):
            vectors = loaded_vecs
            chunks = meta["chunks"]
            load_ms = (perf_counter() - t0) * 1000.0
            print(
                f"Index loaded from disk: {len(chunks)} chunks from {args.index_dir} "
                f"(0 documents re-encoded, load={load_ms:.2f} ms)"
            )

    if vectors is None:
        chunks = load_knowledge_chunks(KNOWLEDGE_DIR)
        t0 = perf_counter()
        resp = client.embeddings.create(model=MODEL_ID, input=[c["text"] for c in chunks])
        build_ms = (perf_counter() - t0) * 1000.0
        vectors = np.asarray([row.embedding for row in resp.data], dtype=np.float32)
        dims = int(vectors.shape[1])
        args.index_dir.mkdir(parents=True, exist_ok=True)
        np.save(vectors_path, vectors)
        payload = {
            "model_id": MODEL_ID,
            "dimensions": dims,
            "chunks": chunks,
        }
        chunks_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            f"Index built: {len(chunks)} chunks -> {args.index_dir} "
            f"(shape={vectors.shape}, tokens={resp.usage.prompt_tokens}, encode={build_ms:.1f} ms)"
        )

    for q_text in queries:
        t0 = perf_counter()
        q_resp = client.embeddings.create(
            model=MODEL_ID,
            input=q_text,
            extra_body={"prompt_name": "query"},
        )
        query_ms = (perf_counter() - t0) * 1000.0
        q_vec = np.asarray(q_resp.data[0].embedding, dtype=np.float32)
        scores = vectors @ q_vec
        ranked = sorted(zip(chunks, scores), key=lambda row: -row[1])
        print(f"\nQuery: {q_text}  (encode={query_ms:.1f} ms)")
        for rank, (chunk, score) in enumerate(ranked[: args.top_k], start=1):
            preview = chunk["text"].replace("\n", " ")[:90]
            print(
                f"  {rank}. {chunk['source']}#{chunk['chunk_id']}  score={score:.4f}  {preview}"
            )


if __name__ == "__main__":
    main()
