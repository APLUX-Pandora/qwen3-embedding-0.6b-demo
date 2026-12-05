#!/usr/bin/env bash
set -euo pipefail

BASE_URL="${OPENAI_BASE_URL:-http://localhost:7861/v1}"
API_KEY="${OPENAI_API_KEY:-local}"

curl -sS "${BASE_URL}/embeddings" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer ${API_KEY}" \
  -d '{
    "model": "qwen3-embedding-0.6b",
    "input": "How can I cancel inference?",
    "prompt_name": "query",
    "timings": true
  }' | python3 -c '
import json, sys
r = json.load(sys.stdin)
if "error" in r:
    print(json.dumps(r, ensure_ascii=False, indent=2), file=sys.stderr)
    sys.exit(1)
vec = r["data"][0]["embedding"]
print("model:", r["model"])
print("dim:  ", len(vec))
print("head: ", [round(x, 6) for x in vec[:4]])
print("usage:", r["usage"])
if "timings" in r:
    print("timings:", r["timings"])
'
