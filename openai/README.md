# OpenAI API

Encode queries and documents with Qwen3-Embedding-0.6B from any OpenAI client.
This server exposes the OpenAI Embeddings API only (`POST /v1/embeddings`); the Web Demo in `demo/` connects to it over HTTP.

## Quick start

On the device, from the Demo root, after [Install](../README.md#1-install) and [Get the model](../README.md#2-get-the-model):

```bash
bash openai/start.sh
```

Leave it running (default port `7861`, separate from LM demos on `7860`). In a second terminal on the device, enter the Demo root, activate the environment and call it with curl:

```bash
cd qwen3-embedding-0.6b-demo
source .venv/bin/activate
bash openai/examples/curl/embed.sh
```

```text
model: qwen3-embedding-0.6b
dim:   1024
head:  [0.020812, 0.042777, -0.00633, -0.071345]
usage: {'prompt_tokens': 26, 'total_tokens': 26}
timings: {'source': 'native', 'queue_ms': 0.0, 'encode_ms': 33.3, 'prompt_tokens': 26, 'tokens_per_second': 780.1, 'total_ms': 34.8, 'http_overhead_ms': 0.5}
```

Or with the OpenAI Python client:

```bash
pip install -r openai/requirements.txt
python openai/examples/python/long_document_search.py
```

```text
Query: How many general-purpose data registers does the CPU have in the 68000 family?
Input limit: 8192 tokens per text
1. doc-en-3800  Motorola 68000  score=0.5989  tokens=8166  encode=2792.0 ms
2. doc-en-9697  ASCII art  score=0.2577  tokens=5585  encode=1658.6 ms
3. doc-en-7486  Computational chemistry  score=0.2287  tokens=4696  encode=1254.7 ms
```

## Examples

Each Python example sends the same query and documents as the [SDK example](../examples/README.md) of the same name.
Run them the same way as `long_document_search.py`.

| Example | What it does |
| --- | --- |
| [python/short_passage_search.py](examples/python/short_passage_search.py) | Multilingual MIRACL passage search (`--lang zh\|en\|ja\|ko\|fr\|es`) |
| [python/long_document_search.py](examples/python/long_document_search.py) | Long MLDR document search up to 8,192 tokens |
| [python/rag_index.py](examples/python/rag_index.py) | Build a persistent local RAG vector index (`vectors.npy` + `chunks.json`) and reload it on subsequent queries |
| [curl/embed.sh](examples/curl/embed.sh) | Encode a query with curl and print vector dimension, head values, usage and timings |

## Build a RAG index (FAISS / RAG frameworks)

`rag_index.py` persists vectors with NumPy + JSON so it works out of the box with zero extra dependencies. Because vectors are already L2-normalized, you can swap the storage/search step for **FAISS** (optional `pip install faiss-cpu`) using `IndexFlatIP` (inner product == cosine similarity):

```python
import faiss, numpy as np
from openai import OpenAI

client = OpenAI(base_url="http://localhost:7861/v1", api_key="local")
docs = ["Click Stop to cancel inference.", "Model files are stored locally."]
vecs = np.asarray(
    [r.embedding for r in client.embeddings.create(model="qwen3-embedding-0.6b", input=docs).data],
    dtype=np.float32,
)

index = faiss.IndexFlatIP(1024)
index.add(vecs)
faiss.write_index(index, "rag.index")

q = np.asarray(
    [client.embeddings.create(model="qwen3-embedding-0.6b", input="How can I cancel inference?",
                              extra_body={"prompt_name": "query"}).data[0].embedding],
    dtype=np.float32,
)
scores, ids = index.search(q, k=2)
```

For **Dify / RAGFlow / LangChain / LlamaIndex** on another machine, start the server with an API key as in [Call it from another machine](#call-it-from-another-machine), then configure an OpenAI-compatible embedding provider with `base_url=https://<device-ip>:7861/v1`, that API key and `model=qwen3-embedding-0.6b`, and trust the device certificate `run/tls/cert.pem` (for example with `SSL_CERT_FILE`). Remote calls over plain HTTP are rejected with `403 https_required`.

## Query prompts

Pass `prompt_name` (or a custom `prompt` prefix) through `extra_body` when encoding search queries; omit it for documents:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:7861/v1", api_key="local")
query = client.embeddings.create(
    model="qwen3-embedding-0.6b",
    input="How can I cancel inference?",
    extra_body={"prompt_name": "query"},
)
docs = client.embeddings.create(
    model="qwen3-embedding-0.6b",
    input=["Click Stop to cancel inference.", "Model files are stored locally."],
)
```

## Call it from another machine

Start the server with an API key of your choice in a file:

```bash
bash openai/start.sh --api-key-file <key-file>
```

Copy `run/tls/cert.pem` from the device to the other machine, then run any example there:

```bash
export SSL_CERT_FILE=<path-to>/cert.pem
export OPENAI_BASE_URL=https://<device-ip>:7861/v1
export OPENAI_API_KEY=<your-key>
python openai/examples/python/short_passage_search.py --lang en
```

## Limits

- 1,024-dimensional L2-normalized float32 vectors, up to 8,192 tokens per text (including prefix and special tokens). `dimensions` truncation is not supported (`400 unsupported_parameter`).
- Stateless: requests are not saved to disk. LM endpoints (`/v1/chat/completions`, `/v1/responses`, `/v1/conversations`) return 404.
- One request at a time; up to 16 wait in order for 300 s.

See [HTTP_API.md](HTTP_API.md) for every endpoint, field and error.
