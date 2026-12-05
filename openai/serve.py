"""OpenAI-compatible Embedding API server for Qwen3-Embedding-0.6B."""
import argparse
from pathlib import Path

from pandora_openai import serve
from pandora_qwen3_embedding_0_6b import EmbeddingModel

MODEL_ID = "qwen3-embedding-0.6b"


def main():
    parser = argparse.ArgumentParser(description="Serve Qwen3-Embedding-0.6B over the OpenAI Embeddings API.")
    parser.add_argument("--model-dir", type=Path, default=Path("models"), help="local model directory (default: models)")
    parser.add_argument("--host", default="0.0.0.0", help="listen address (default: 0.0.0.0; 127.0.0.1 for local only)")
    parser.add_argument("--port", type=int, default=7861, help="listen port (default: 7861)")
    parser.add_argument("--api-key-file", type=Path, default=None, help="file containing API key for remote callers")
    parser.add_argument("--tls-cert", type=Path, default=None, help="TLS certificate path")
    parser.add_argument("--tls-key", type=Path, default=None, help="TLS private key path")
    parser.add_argument("--store-dir", type=Path, default=Path("run"), help="runtime state directory (default: run)")
    args = parser.parse_args()

    with EmbeddingModel.from_pretrained(args.model_dir) as model:
        serve(
            model,
            model_id=MODEL_ID,
            host=args.host,
            port=args.port,
            api_key_file=args.api_key_file,
            tls_cert=str(args.tls_cert) if args.tls_cert else None,
            tls_key=str(args.tls_key) if args.tls_key else None,
            store_dir=args.store_dir,
        )


if __name__ == "__main__":
    main()
