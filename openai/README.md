# OpenAI API

Encode queries and documents with Qwen3-Embedding-0.6B from any OpenAI client on PNPU.
This server exposes the OpenAI Embeddings API only (`POST /v1/embeddings`); the Web Demo in `demo/` connects to it over HTTP.

## Quick start

On the device, from the Demo root, after [Install](../README.md#1-install) and [Get the model](../README.md#2-get-the-model):

```bash
sh openai/start.sh --model-file models/targets/pnpu/Qwen3-Embedding-0.6B-Q8_0.pnpu
```

Leave it running (default port `7861`, separate from LM demos on `7860`). In a second terminal on the device, enter the Demo root, activate the environment and call it with curl:

```bash
cd qwen3-embedding-0.6b-demo
source .venv/bin/activate
sh openai/examples/curl/embed.sh
```

```text
model: qwen3-embedding-0.6b
dim:   1024
head:  [0.032438, 0.028546, -0.006916, -0.074364]
usage: {'prompt_tokens': 26, 'total_tokens': 26}
timings: {'source': 'native', 'queue_ms': 0.0, 'encode_ms': 26.4, 'prompt_tokens': 26, 'tokens_per_second': 986.7, 'total_ms': 27.2, 'http_overhead_ms': 0.7}
```

Or with the OpenAI Python client (already installed by `requirements.txt` in `.venv`):

```bash
python openai/examples/python/short_passage_search.py
```

```text
Query (en): When did Philip Melanchthon die?
 1. 39209#0  score=0.6048 [labeled positive]
Philip Melanchthon (born Philipp Schwartzerdt; 16 February 1497 – 19 April 1560) was a German Lutheran reformer, collaborator with Martin Luther, the first systematic theologian of the Protestant Reformation, intellectual leader of the Lutheran Reformation, and an influential designer of educational systems. He stands next to Luther and John Calvin as a reformer, theologian, and molder of Protestantism. After Luther himself, he is the primary founder of Lutheranism.
 2. 39209#31  score=0.5695
...
```

## Server options

| Option | Default | Description |
| --- | --- | --- |
| `--model-file` | required | Path to the encrypted `.pnpu` model file |
| `--load-threads` | `3` | Parallel PNPU initialization thread count |
| `--async-init` / `--no-async-init` | `--async-init` | Enable or disable parallel PNPU initialization |
| `--host` | `0.0.0.0` | Listen address (`127.0.0.1` for local only) |
| `--port` | `7861` | Listen port |
| `--api-key-file` | none | File containing the API key required for remote callers |
| `--tls-cert` | none | Path to a custom TLS certificate file |
| `--tls-key` | none | Path to the matching TLS private key file |
| `--store-dir` | `run` | Directory for runtime state and auto-generated TLS files |

## Examples

Each Python example sends the same query and documents as the [SDK example](../examples/README.md) of the same name.
Run them the same way as `short_passage_search.py`.

| Example | What it does |
| --- | --- |
| [python/short_passage_search.py](examples/python/short_passage_search.py) | Rank multilingual MIRACL short passages (`--lang zh\|en\|ja\|ko\|fr\|es`) |
| [python/long_document_search.py](examples/python/long_document_search.py) | Rank full-length MLDR documents up to 8192 tokens |
| [python/rag_index.py](examples/python/rag_index.py) | Build a persistent bilingual RAG vector index (`vectors.npy` + `chunks.json`) from `examples/assets/knowledge/` and reload it on subsequent queries |
| [curl/embed.sh](examples/curl/embed.sh) | Encode a query with curl |

## Build a RAG index (FAISS / RAG frameworks)

`rag_index.py` persists vectors with NumPy + JSON so it works out of the box with zero extra dependencies. Because vectors are already L2-normalized, you can swap the storage/search step for **FAISS** (optional `pip install faiss-cpu`) using `IndexFlatIP` (inner product == cosine similarity):

```python
import faiss, numpy as np
from openai import OpenAI

client = OpenAI(base_url="http://localhost:7861/v1", api_key="local")
docs = ["<chunk 1>", "<chunk 2>"]
vecs = np.asarray([r.embedding for r in client.embeddings.create(model="qwen3-embedding-0.6b", input=docs).data], dtype=np.float32)

index = faiss.IndexFlatIP(vecs.shape[1])
index.add(vecs)
faiss.write_index(index, "rag.index")

q = np.asarray([client.embeddings.create(model="qwen3-embedding-0.6b", input="<query>", extra_body={"prompt_name": "query"}).data[0].embedding], dtype=np.float32)
scores, ids = index.search(q, k=3)
```

For **Dify / RAGFlow / LangChain / LlamaIndex**, configure an OpenAI-compatible embedding provider with `base_url=http://<device-ip>:7861/v1` and `model=qwen3-embedding-0.6b`.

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
    input=["Click Stop to cancel generation.", "Model files stay on device."],
)
```

## Call it from another machine

Start the server with an API key of your choice in a file:

```bash
sh openai/start.sh --model-file models/targets/pnpu/Qwen3-Embedding-0.6B-Q8_0.pnpu --api-key-file <key-file>
```

On the remote client machine, install the OpenAI client (`pip install -r openai/requirements.txt`), copy `run/tls/cert.pem` from the device, then run any example:

```bash
export SSL_CERT_FILE=<path-to>/cert.pem
export OPENAI_BASE_URL=https://<device-ip>:7861/v1
export OPENAI_API_KEY=<your-key>
python openai/examples/python/short_passage_search.py
```

## Limits

- 1024-dimensional unit vectors, up to 8192 input tokens per text (including prompt prefix and special tokens); `dimensions` truncation is not supported. Unsupported parameters are rejected with `unsupported_parameter`.
- Stateless: requests are not saved to disk. LM endpoints (`/v1/chat/completions`, `/v1/responses`, `/v1/conversations`) return 404.
- One request at a time; up to 16 wait in order for 300 s.

See [HTTP_API.md](HTTP_API.md) for every endpoint, field and error.
