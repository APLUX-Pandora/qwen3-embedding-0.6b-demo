# C ABI

Integrate Qwen3-Embedding-0.6B directly from C or C++ using `sdk/include/pandora_embedding.h` and `sdk/include/pandora_runtime.h`.

## Build and link

First install the bundled Pandora Runtime wheel so `libpandora_runtime.so.5` is available:

```bash
python -m pip install sdk/wheels/pandora_runtime-1.5.0-py3-none-linux_aarch64.whl
RUNTIME_LIB_DIR=$(python -c "import pathlib, pandora_runtime; print(pathlib.Path(pandora_runtime.__file__).resolve().parent)")
```

Compile and link against `sdk/lib/libqwen3_embedding_0_6b.so` (the PNPU inference core is statically merged into this single library; keep `sdk/lib/pnpu/` alongside it so the DSP support libraries are found automatically):

```bash
cc -std=c11 app.c \
  -I sdk/include \
  -L sdk/lib -L "$RUNTIME_LIB_DIR" \
  -lqwen3_embedding_0_6b -Wl,--no-as-needed -l:libpandora_runtime.so.5 -Wl,--as-needed \
  -Wl,-rpath,'$ORIGIN/sdk/lib' -Wl,-rpath,"$RUNTIME_LIB_DIR" \
  -o app
```

## Lifecycle

1. Optionally create a `pandora_runtime_t` with `pandora_runtime_create_v7` (or pass `NULL` to use defaults).
2. Create a model handle with `pandora_embedding_create` or `pandora_embedding_create_ex`, passing an encrypted `.pnpu` model path.
3. Inspect metadata via `pandora_embedding_get_info` or `pandora_embedding_query_json`.
4. Encode text strings with `pandora_embedding_encode_texts` or pre-tokenized IDs with `pandora_embedding_encode`.
5. Destroy the model with `pandora_embedding_destroy(&model)` and release any caller-owned runtime with `pandora_runtime_destroy(&runtime)`.

## Functions

| Function | Purpose |
| --- | --- |
| `pandora_embedding_create(model_file, runtime, &out)` | Load an encrypted `.pnpu` file with default options (`async_init=true`, `load_threads=3`) |
| `pandora_embedding_create_ex(model_file, runtime, options_json, &out)` | Load with JSON options: `{"model_file":"...pnpu","async_init":true,"load_threads":3}` |
| `pandora_embedding_get_info(model, &info)` | Populate `dimensions`, `max_input_tokens`, `max_concurrency`, `model_id` |
| `pandora_embedding_query_json(model, &out_json)` | Return full capabilities JSON (free with `pandora_embedding_free_string`) |
| `pandora_embedding_encode_texts(model, texts, text_count, vectors, vector_floats, &out_prompt_tokens)` | Tokenize with the embedded vocabulary and write L2-normalized float32 vectors |
| `pandora_embedding_encode(model, tokens, token_count, vector, vector_count)` | Encode one pre-tokenized input into an L2-normalized float32 vector |
| `pandora_embedding_free_string(str)` | Free a string returned by `pandora_embedding_query_json` |
| `pandora_embedding_destroy(&model)` | Release the model and set `*model = NULL` (idempotent) |
| `pandora_embedding_last_error()` | Return thread-local error message for the last failed call |
| `pandora_embedding_version()` | Return SDK version string |

## Error codes

| Code | Value | Meaning |
| --- | --- | --- |
| `PANDORA_EMBEDDING_OK` | `0` | Success |
| `PANDORA_EMBEDDING_ARGUMENT` | `-1` | Invalid argument, malformed JSON, or unsupported model file |
| `PANDORA_EMBEDDING_RESOURCE` | `-2` | Model file not found or out of memory |
| `PANDORA_EMBEDDING_AUTHORIZATION` | `-3` | Live Aidlux LMS authorization rejected or tampered package |
| `PANDORA_EMBEDDING_BACKEND` | `-4` | NPU backend or execution failure |
| `PANDORA_EMBEDDING_INTERNAL` | `-5` | Internal error |
| `PANDORA_EMBEDDING_CONTEXT_LENGTH` | `-6` | Input exceeds `max_input_tokens` |
| `PANDORA_EMBEDDING_BUSY` | `-7` | Concurrent call on the same handle or second instance in one process |
| `PANDORA_EMBEDDING_UNSUPPORTED` | `-8` | Unsupported option, performance mode, or NPU device ID |

## Threads and ownership

- At most one model instance may be loaded per process, and one encode call may run at a time on a handle (`max_concurrency == 1`).
- Do not share handles across `fork()`.
- Callers own all input and output buffers; on error output buffers are left untouched.
- `pandora_embedding_last_error()` is thread-local and cleared on the next successful call on that thread.

## Example

```c
#include "pandora_embedding.h"
#include <stdio.h>
#include <stdlib.h>

int main(void) {
    pandora_embedding_t *model = NULL;
    const char *opts = "{\"model_file\":\"models/targets/pnpu/Qwen3-Embedding-0.6B-Q8_0.pnpu\",\"async_init\":true,\"load_threads\":3}";
    if (pandora_embedding_create_ex(NULL, NULL, opts, &model) != PANDORA_EMBEDDING_OK) {
        fprintf(stderr, "load failed: %s\n", pandora_embedding_last_error());
        return 1;
    }

    pandora_embedding_info_t info = {0};
    info.struct_size = sizeof(info);
    pandora_embedding_get_info(model, &info);

    const char *texts[] = {"Click Stop to cancel generation."};
    float *vec = (float *)calloc(info.dimensions, sizeof(float));
    uint64_t tokens = 0;
    if (pandora_embedding_encode_texts(model, texts, 1, vec, info.dimensions, &tokens) == PANDORA_EMBEDDING_OK) {
        printf("dim=%u tokens=%llu head=%.4f\n", info.dimensions, (unsigned long long)tokens, vec[0]);
    }

    free(vec);
    pandora_embedding_destroy(&model);
    return 0;
}
```
