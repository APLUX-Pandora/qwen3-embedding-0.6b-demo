# Python API

`pandora_qwen3_embedding_0_6b` · Text embeddings for semantic search.

## Quick start

```python
from pandora_qwen3_embedding_0_6b import EmbeddingModel

with EmbeddingModel.from_pretrained("models") as model:
    query = model.encode("How can I cancel inference?", prompt_name="query")
    documents = model.encode(["Click Stop to cancel inference.", "Model files are stored locally."])

scores = documents @ query
print(scores)
```

## API overview

| Name | Signature | Returns | Purpose |
| --- | --- | --- | --- |
| `EmbeddingModel.from_pretrained` | `(model_dir, *, runtime=None)` | `EmbeddingModel` | Load a local model folder and select the device target |
| `capabilities` | Read-only property | Mapping | Describes text support, vector width and token budget, read from the model package |
| `encode` | `(texts, *, prompt_name=None, prompt=None)` | `numpy.ndarray` | Encode one string or a list of strings |
| `encode_with_metadata` | `(texts, *, prompt_name=None, prompt=None)` | `EmbeddingResult` | Encode and return vectors, `prompt_tokens`, and `statistics` |
| `close` | `()` | `None` | Release the model; safe to call twice |

## Parameters

### `from_pretrained`

| Parameter | Type | Default | Range / unit | Meaning |
| --- | --- | --- | --- | --- |
| `model_dir` | `str` or path-like | Required | Local directory | Folder with the manifest, Genie configuration, tokenizer, token embedding table and matching device target |
| `runtime` | `Runtime` or `None` | `None` | A Runtime in this process | By default the model creates and owns its Runtime |

### `encode`

| Parameter | Type | Default | Range / unit | Meaning |
| --- | --- | --- | --- | --- |
| `texts` | `str` or `list[str]` | Required | Nonempty list or one string | Each text has at most `capabilities["max_input_tokens"]` tokens (8192 for this model), including the prefix and special tokens. The model reports inputs that exceed the limit. |
| `prompt_name` | `str` or `None` | `None` | `"query"` or `"document"` | Select a named prefix. The document prefix is empty. |
| `prompt` | `str` or `None` | `None` | Complete prefix | Prepended verbatim. Supply a named or custom prefix at most once. |

With neither prompt option, the text is encoded as supplied. The query option prepends the model's [upstream instruction](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/blob/main/config_sentence_transformers.json) verbatim. It ends with a newline followed by `Query:`. Include any desired spacing or separator in the custom prefix. For inputs already formatted with an instruction, pass the formatted string on its own.

## Results and cleanup

### `numpy.ndarray`

| Input | Shape | Dtype |
| --- | --- | --- |
| String | `(D,)` | `numpy.float32` |
| List of N strings | `(N, D)` | `numpy.float32` |

`D` is `capabilities["dimensions"]` (1024 for this model). Rows follow input order. The model processes each text independently from an empty cache, takes the hidden state of the last token and L2-normalizes it; the shortest context graph that fits the text is used. A one-item list keeps the first dimension. Dot products between unit vectors give cosine similarity.

The read-only `capabilities` mapping takes its values from the model package and exposes `inputs=("text",)`, `dimensions` (1024), `max_input_tokens` (8192), `prompts=("query", "document")`, `normalized=True`, `variable_dimensions=False`, `encoding_statistics=True`, and `max_concurrency=1` (as well as v1 aliases `text=True` and `embedding_dim`).

`encode_with_metadata` returns `EmbeddingResult(embeddings, prompt_tokens, statistics)`, where `embeddings` matches `encode()`, `prompt_tokens` is the total token count (including prefix and special tokens), and `statistics` reports `encode_ms`, `total_native_request_ms`, and `prompt_tokens`.

### Errors

All SDK exceptions subclass the corresponding Python built-in below and carry a read-only `category` (`input`, `busy`, `closed`, `resource`, `authorization`, `backend`, `internal`). Inputs exceeding `max_input_tokens` raise `EmbeddingInputError` (`ValueError` subclass) with `code="context_length_exceeded"`.

| Exception | When |
| --- | --- |
| `TypeError` | An input or prompt has an unsupported type |
| `ValueError` | Empty list, unknown prompt name, conflicting prefix options, or token budget exceeded |
| `OSError` | Missing or invalid model file (`models.json`, `dialog.json`, tokenizer, token table, encoder) or no target for this device |
| `PermissionError` | Model authorization failed |
| `RuntimeError` | Model is closed, another process owns it, another call is running on the native model (`EmbeddingBusyError`), or there was a backend failure |

### Lifecycle

Use `with` or call `close()` explicitly. The caller owns returned arrays and can keep them after closing the model. Calls on a single model are serialized. Load a new model in each process. Encoding stops when closing begins.

## Advanced

See the [retrieval example](../examples/README.md) for ranking passages. [Runtime](RUNTIME_API.md) describes optional hardware settings.
