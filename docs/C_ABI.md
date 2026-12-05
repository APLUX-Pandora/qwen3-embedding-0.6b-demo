# C ABI

`sdk/include/pandora_embedding.h` · `sdk/lib/libpandora_embedding.so` · Native inference for token IDs.

## Build and link

Install the Runtime wheel in the same environment first. Follow [SDK installation](../sdk/README.md#install).

From the Demo root, compile against the shipped header and library; the library carries its QNN runtime:

```bash
runtime_dir=$(python -c "import pathlib,pandora_runtime; print(pathlib.Path(pandora_runtime.__file__).parent)")
cc -std=c99 -I sdk/include your_app.c -L sdk/lib -L"$runtime_dir" -Wl,--no-as-needed -l:libpandora_runtime.so.5 -Wl,--as-needed -Wl,-rpath,"$runtime_dir" -lpandora_embedding -Wl,-rpath,'$ORIGIN/sdk/lib' -o your_app
```

## Lifecycle

```text
pandora_embedding_create → pandora_embedding_get_info → pandora_embedding_encode (repeat) → pandora_embedding_destroy
```

Initialize the output handle to NULL. `pandora_embedding_create` takes the model folder from [Get the model](MODEL_SETUP.md): it reads `models.json`, checks the shared files and the target for this device's SoC, and reports what is missing. If creation fails, read the error before another API call and start a new load after correcting the issue.

## Functions

| Function | Purpose | Returns |
| --- | --- | --- |
| `pandora_embedding_create` | Load a model folder for this device; NULL Runtime uses defaults | Error code |
| `pandora_embedding_get_info` | Read the vector size, token budget, concurrency, model id and tokenizer path from the model package | Error code |
| `pandora_embedding_encode` | Encode 1 to `max_input_tokens` token IDs, special tokens included, into one L2-normalized vector of `dimensions` floats | Error code |
| `pandora_embedding_destroy` | Release a model and clear the handle; an empty handle is already closed | Error code |
| `pandora_embedding_last_error` | Read the error from this thread | Borrowed string |
| `pandora_embedding_version` | SDK version | Static string |

Set `info.struct_size = sizeof(info)` before `pandora_embedding_get_info`. The strings in `pandora_embedding_info_t` belong to the model and stay valid until it is destroyed.

## Error codes

| Code | Meaning | What the caller should do |
| --- | --- | --- |
| `PANDORA_EMBEDDING_OK` | Success | Use the result. |
| `PANDORA_EMBEDDING_ARGUMENT` | Invalid argument | Check the handles, token IDs and buffer sizes. |
| `PANDORA_EMBEDDING_RESOURCE` | Missing, malformed or incompatible model resource | Check the files for the device target. |
| `PANDORA_EMBEDDING_AUTHORIZATION` | LMS did not authorize loading | Check activation. |
| `PANDORA_EMBEDDING_BACKEND` | Genie, QNN or Runtime failure | Inspect the error and destroy the handle. |
| `PANDORA_EMBEDDING_INTERNAL` | Unexpected native failure | Inspect the error and destroy the handle. |
| `PANDORA_EMBEDDING_CONTEXT_LENGTH` | More tokens than `max_input_tokens` | Shorten the input. |
| `PANDORA_EMBEDDING_BUSY` | Another encode is running on this model | Wait for it, or load another model. |

## Threads and ownership

The caller tokenizes with the model's `tokenizer.json` (`tokenizer_path`), including special tokens. The caller owns tokens and output storage. The SDK borrows them during the call and writes the output only on success. Each call encodes one input from an empty cache and returns one independently normalized vector; the shortest context graph that fits the input is used.

One encode runs at a time on a model (`max_concurrency` is 1); a concurrent call returns `PANDORA_EMBEDDING_BUSY`. The caller must wait for all calls before destroying that handle. Load a new model after forking.

## Example

```c
#include <stdio.h>
#include <stdlib.h>
#include "pandora_embedding.h"

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "Usage: %s MODEL_DIR\n", argv[0]);
        return 1;
    }
    pandora_embedding_t *model = NULL;
    int status = pandora_embedding_create(argv[1], NULL, &model);
    if (status) {
        fprintf(stderr, "%s\n", pandora_embedding_last_error());
        return 1;
    }
    pandora_embedding_info_t info = {.struct_size = sizeof(info)};
    float *vector = NULL;
    status = pandora_embedding_get_info(model, &info);
    if (!status) {
        const uint32_t tokens[] = {151643}; /* end-of-text token for the empty string */
        vector = malloc(info.dimensions * sizeof(float));
        status = vector ? pandora_embedding_encode(model, tokens, 1, vector, info.dimensions) : -1;
    }
    if (status) fprintf(stderr, "%s\n", pandora_embedding_last_error());
    else printf("%u floats, first %f\n", info.dimensions, vector[0]);
    free(vector);
    const int cleanup = pandora_embedding_destroy(&model);
    if (cleanup) fprintf(stderr, "%s\n", pandora_embedding_last_error());
    return status != 0 || cleanup != 0;
}
```
