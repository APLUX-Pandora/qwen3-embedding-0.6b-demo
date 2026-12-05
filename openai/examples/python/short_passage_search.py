"""Rank multilingual MIRACL passages via the OpenAI Embeddings API.

Counterpart of examples/python/short_passage_search.py using the same inputs.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from openai import OpenAI

LANGUAGES = ("zh", "en", "ja", "ko", "fr", "es")
SAMPLES = Path(__file__).resolve().parents[3] / "examples" / "data" / "short_passages.json"
MODEL_ID = "qwen3-embedding-0.6b"
TOP_K = 10


def main():
    parser = argparse.ArgumentParser(description="Rank multilingual MIRACL passages via OpenAI API.")
    parser.add_argument("--lang", choices=LANGUAGES, default="en")
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "http://localhost:7861/v1"))
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "local"))
    args = parser.parse_args()
    search(args)


def search(args):
    samples = json.loads(SAMPLES.read_text(encoding="utf-8"))
    sample = samples["languages"][args.lang]
    passages = sample["passages"]

    client = OpenAI(base_url=args.base_url, api_key=args.api_key)
    q_resp = client.embeddings.create(
        model=MODEL_ID,
        input=sample["query"],
        extra_body={"prompt_name": "query"},
    )
    query = np.asarray(q_resp.data[0].embedding, dtype=np.float32)

    d_resp = client.embeddings.create(
        model=MODEL_ID,
        input=[passage["text"] for passage in passages],
    )
    documents = np.asarray([row.embedding for row in d_resp.data], dtype=np.float32)

    scores = documents @ query
    ranked = sorted(zip(passages, scores), key=lambda row: -row[1])
    print(f"Query ({args.lang}): {sample['query']}")
    for rank, (passage, score) in enumerate(ranked[:TOP_K], start=1):
        label = " [labeled positive]" if passage["relevant"] else ""
        print(f"{rank:2}. {passage['document_id']}  score={score:.4f}{label}")
        print(passage["text"])


if __name__ == "__main__":
    main()
