import argparse
import json
from pathlib import Path

from _output import result_stream
from pandora_qwen3_embedding_0_6b import EmbeddingModel

SAMPLES = Path(__file__).resolve().parents[1] / "data"
DEFAULT_MODEL_FILE = Path("models/targets/pnpu/Qwen3-Embedding-0.6B-Q8_0.pnpu")


def main():
    parser = argparse.ArgumentParser(description="Rank long MLDR documents.")
    parser.add_argument("--model-file", type=Path, default=DEFAULT_MODEL_FILE)
    args = parser.parse_args()
    with result_stream() as output:
        search(args, output)


def search(args, output):
    sample = json.loads((SAMPLES / "long_documents.json").read_text(encoding="utf-8"))

    ranked = []
    with EmbeddingModel.from_pretrained(args.model_file) as model:
        limit = model.capabilities["max_input_tokens"]
        query = model.encode(sample["query"], prompt_name="query")
        for document in sample["documents"]:
            text = (SAMPLES / document["file"]).read_text(encoding="utf-8")
            result = model.encode_with_metadata(text)
            score = float(result.embeddings @ query)
            ranked.append(
                (score, document, result.prompt_tokens, result.statistics["encode_ms"])
            )

    print(f"Query: {sample['query']}", file=output)
    print(f"Input limit: {limit} tokens per text", file=output)
    for rank, (score, document, input_tokens, elapsed_ms) in enumerate(
        sorted(ranked, key=lambda row: -row[0]),
        start=1,
    ):
        print(
            f"{rank}. {document['document_id']}  {document['title']}"
            f"  score={score:.4f}  tokens={input_tokens}  {elapsed_ms:.1f} ms",
            file=output,
        )


if __name__ == "__main__":
    main()
