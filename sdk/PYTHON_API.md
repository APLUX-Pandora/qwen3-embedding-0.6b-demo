# Python API

`pandora_qwen3_embedding_0_6b` · Encode text queries and documents into L2-normalized float32 vectors on PNPU.

## Quick start

```python
from pandora_qwen3_embedding_0_6b import EmbeddingModel

with EmbeddingModel.from_pretrained("models/targets/pnpu/Qwen3-Embedding-0.6B-Q8_0.pnpu") as model:
    query = model.encode("How can I cancel inference?", prompt_name="query")
    documents = model.encode(["Click Stop to cancel generation.", "Model files stay on device."])
    result = model.encode_with_metadata(["Click Stop to cancel generation."])
    print(documents @ query, result.prompt_tokens, result.statistics)
```

## API overview

| Symbol | Purpose |
| --- | --- |
| `EmbeddingModel.from_pretrained(model_file, *, async_init=True, load_threads=3, runtime=None)` | Load an encrypted `.pnpu` model file |
| `model.capabilities` | Read-only mapping of vector width, token budget, prompt names and runtime metadata |
| `model.encode(texts, *, prompt_name=None, prompt=None)` | Encode one string `(D,)` or a list of strings `(N, D)` into float32 unit vectors |
| `model.encode_with_metadata(texts, *, prompt_name=None, prompt=None)` | Return `EmbeddingResult(embeddings, prompt_tokens, statistics)` |
| `model.close()` | Release the native model and any owned `Runtime` |
| `Runtime`, `CpuOptions`, `PnpuOptions`, `RuntimeNativeError` | Shared hardware settings (see [Runtime API](RUNTIME_API.md)) |
| `EmbeddingInputError`, `EmbeddingResourceError`, `EmbeddingAuthorizationError`, `EmbeddingBackendError`, `EmbeddingBusyError`, `EmbeddingClosedError`, `EmbeddingInternalError`, `EmbeddingUnsupportedFeatureError` (`UnsupportedFeatureError`) | Typed exceptions carrying a read-only `category` attribute |

## Parameters

### Loading options

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `model_file` | `str \| PathLike` | required | Explicit path to an encrypted `.pnpu` model file |
| `async_init` | `bool` | `True` | Enable parallel PNPU initialization |
| `load_threads` | `int` | `3` | Positive integer thread count (`1..16`) used when `async_init=True` |
| `runtime` | `Runtime \| None` | `None` | Optional shared `Runtime` (`Runtime()` or `Runtime(pnpu=PnpuOptions(...))`). Passing a `Runtime` configured for another backend raises `UnsupportedFeatureError` |

### Encoding options

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `texts` | `str \| list[str]` | required | Single string or non-empty list of strings (NUL characters are rejected) |
| `prompt_name` | `str \| None` | `None` | Named prefix from `capabilities["prompts"]`: `"query"` applies the official search instruction prefix; `"document"` is empty |
| `prompt` | `str \| None` | `None` | Custom literal prefix prepended verbatim to every input. Mutually exclusive with `prompt_name` |

This is a text embedding model and does not expose text generation sampling parameters (such as `temperature`, `top_p`, `top_k`, or `max_new_tokens`).

## Results and cleanup

### `EmbeddingResult`

| Field | Type | Meaning |
| --- | --- | --- |
| `embeddings` | `numpy.ndarray` (`float32`) | Caller-owned L2-normalized vectors: shape `(D,)` for a single string or `(N, D)` for a list |
| `prompt_tokens` | `int` | Total tokenized input tokens across all encoded texts |
| `statistics` | `dict[str, Any]` | Read-only timing and token statistics (`prompt_tokens`, `encode_ms`, `total_native_request_ms`) |

### Errors

| Exception | When |
| --- | --- |
| `EmbeddingInputError` | Invalid arguments, empty input, NUL characters, unknown `prompt_name`, mutually exclusive `prompt` + `prompt_name`, or input exceeding `capabilities["max_input_tokens"]` (`code == "context_length_exceeded"`) |
| `EmbeddingResourceError` | Missing model file or native allocation failure |
| `EmbeddingAuthorizationError` | Aidlux LMS check failed or encrypted `.pnpu` verification rejected |
| `EmbeddingBackendError` | NPU backend or execution failure |
| `EmbeddingBusyError` | Concurrent `encode()` call on the same handle or second instance in one process |
| `EmbeddingClosedError` | Method called after `model.close()` |
| `EmbeddingUnsupportedFeatureError` (`UnsupportedFeatureError`) | Unsupported `Runtime` option, unsupported backend configuration, or unavailable NPU device ID |
| `EmbeddingInternalError` | Unexpected internal error |

### Lifecycle

Use `with EmbeddingModel.from_pretrained(...) as model:` or call `model.close()` when done; `close()` is safe to call twice. Returned `numpy.ndarray` vectors are caller-owned copies and remain valid after `model.close()`. At most one model instance may be loaded per process.

## Advanced

- Use `model.capabilities` to inspect `dimensions`, `max_input_tokens`, `prompts`, `normalized`, `max_concurrency`, `backend`, `model_format`, `async_init`, `load_threads`, `target` and `htp_sessions`.
- Configure CPU affinity, PNPU performance mode or NPU device selection via [Runtime API](RUNTIME_API.md).
