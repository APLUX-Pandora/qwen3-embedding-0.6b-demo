"""OpenAI-compatible Embedding API server for Qwen3-Embedding-0.6B on PNPU."""
import argparse
from pathlib import Path

from pandora_openai import serve
from pandora_qwen3_embedding_0_6b import EmbeddingModel

MODEL_ID = "qwen3-embedding-0.6b"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Serve Qwen3-Embedding-0.6B over the OpenAI Embeddings API (default port 7861)."
    )
    parser.add_argument(
        "--model-file",
        type=Path,
        default=None,
        help="path to encrypted .pnpu model file (e.g. models/targets/pnpu/Qwen3-Embedding-0.6B-Q8_0.pnpu)",
    )
    parser.add_argument(
        "--load-threads",
        type=int,
        default=3,
        help="PNPU parallel loading thread count (default: 3)",
    )
    async_group = parser.add_mutually_exclusive_group()
    async_group.add_argument(
        "--async-init",
        dest="async_init",
        action="store_true",
        default=True,
        help="enable parallel initialization on PNPU (default: enabled)",
    )
    async_group.add_argument(
        "--no-async-init",
        dest="async_init",
        action="store_false",
        help="disable parallel initialization on PNPU (serial 1-thread load)",
    )
    parser.add_argument("--host", default="0.0.0.0", help="listen address (default: 0.0.0.0; 127.0.0.1 for local only)")
    parser.add_argument("--port", type=int, default=7861, help="listen port (default: 7861)")
    parser.add_argument("--api-key-file", type=Path, default=None, help="file containing API key for remote callers")
    parser.add_argument("--tls-cert", type=Path, default=None, help="TLS certificate path")
    parser.add_argument("--tls-key", type=Path, default=None, help="TLS private key path")
    parser.add_argument("--store-dir", type=Path, default=Path("run"), help="runtime state directory (default: run)")
    args = parser.parse_args(argv)

    if args.model_file is None:
        parser.error(
            "--model-file is required "
            "(pass an explicit .pnpu path, e.g. --model-file models/targets/pnpu/Qwen3-Embedding-0.6B-Q8_0.pnpu)"
        )
    if args.load_threads <= 0:
        parser.error("--load-threads must be a positive integer")
    return args


def main(argv=None):
    args = parse_args(argv)
    with EmbeddingModel.from_pretrained(
        args.model_file,
        async_init=args.async_init,
        load_threads=args.load_threads,
    ) as model:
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
