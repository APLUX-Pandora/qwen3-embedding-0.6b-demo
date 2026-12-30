# Web Demo

Interactive browser UI for comparing sentence similarity and running cross-lingual semantic document search. The Web Demo connects to the local OpenAI Embeddings API (`openai/start.sh`, default port `7861`), reusing a running server or starting and stopping it automatically.

## Start

From the Demo root, in the activated `.venv`:

```bash
bash demo/run.sh --model-file models/targets/pnpu/Qwen3-Embedding-0.6B-Q8_0.pnpu --port 7860
```

Open `http://<device-ip>:7860/` in your browser.

## Options

| Option | Default | Description |
| --- | --- | --- |
| `--model-file` | `models/targets/pnpu/Qwen3-Embedding-0.6B-Q8_0.pnpu` | Encrypted `.pnpu` model file used when auto-starting the local API server |
| `--host` | `127.0.0.1` | Web UI listen address |
| `--port` | `7860` | Web UI listen port |
| `--api-base` | `http://127.0.0.1:7861/v1` | OpenAI Embeddings API base URL |
| `--api-key` | `local` | API key for the Embeddings server |
| `--load-threads` | `3` | Parallel PNPU initialization thread count |
| `--async-init` / `--no-async-init` | `--async-init` | Enable or disable parallel PNPU initialization |

## Stop

Press `Ctrl+C` in the terminal. If the Web Demo started the local API server, it stops that server automatically on exit.
