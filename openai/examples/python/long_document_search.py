"""Rank long MLDR documents via the OpenAI Embeddings API.

Counterpart of examples/python/long_document_search.py using the same inputs.
"""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter
import urllib.request

import numpy as np
from openai import OpenAI

SAMPLES = Path(__file__).resolve().parents[3] / "examples" / "data"
MODEL_ID = "qwen3-embedding-0.6b"


def _max_input_tokens(base_url, api_key):
    url = base_url.rstrip("/") + "/edge_extension/model"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {api_key}"})
    with urllib.request.urlopen(req, timeout=10) as resp:
        info = json.loads(resp.read().decode("utf-8"))
    return info["capabilities"]["max_input_tokens"]


def main():
    parser = argparse.ArgumentParser(description="Rank long MLDR documents via OpenAI API.")
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "http://localhost:7861/v1"))
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "local"))
    args = parser.parse_args()
    search(args)


def search(args):
    sample = json.loads((SAMPLES / "long_documents.json").read_text(encoding="utf-8"))
    limit = _max_input_tokens(args.base_url, args.api_key)
    client = OpenAI(base_url=args.base_url, api_key=args.api_key)

    q_resp = client.embeddings.create(
        model=MODEL_ID,
        input=sample["query"],
        extra_body={"prompt_name": "query"},
    )
    query = np.asarray(q_resp.data[0].embedding, dtype=np.float32)

    ranked = []
    for document in sample["documents"]:
        text = (SAMPLES / document["file"]).read_text(encoding="utf-8")
        start = perf_counter()
        resp = client.embeddings.create(
            model=MODEL_ID,
            input=text,
            extra_body={"timings": True},
        )
        elapsed_ms = (perf_counter() - start) * 1000.0
        embedding = np.asarray(resp.data[0].embedding, dtype=np.float32)
        input_tokens = resp.usage.prompt_tokens if resp.usage else 0
        timings = getattr(resp, "timings", None) or {}
        encode_ms = timings.get("encode_ms") if isinstance(timings, dict) else None
        score = float(embedding @ query)
        ranked.append((score, document, input_tokens, encode_ms if encode_ms is not None else elapsed_ms))

    print(f"Query: {sample['query']}")
    print(f"Input limit: {limit} tokens per text")
    for rank, (score, document, input_tokens, encode_ms) in enumerate(
        sorted(ranked, key=lambda row: -row[0]),
        start=1,
    ):
        print(
            f"{rank}. {document['document_id']}  {document['title']}"
            f"  score={score:.4f}  tokens={input_tokens}  encode={encode_ms:.1f} ms"
        )


if __name__ == "__main__":
    main()
