#ifndef PANDORA_EMBEDDING_H
#define PANDORA_EMBEDDING_H

#include <stddef.h>
#include <stdint.h>
#include "pandora_runtime.h"

#ifdef __cplusplus
extern "C" {
#endif

#define PANDORA_EMBEDDING_API __attribute__((visibility("default")))
#define PANDORA_EMBEDDING_VERSION "1.1.0"

typedef struct pandora_embedding pandora_embedding_t;

enum pandora_embedding_error {
    PANDORA_EMBEDDING_OK = 0,
    PANDORA_EMBEDDING_ARGUMENT = -1,
    PANDORA_EMBEDDING_RESOURCE = -2,
    PANDORA_EMBEDDING_AUTHORIZATION = -3,
    PANDORA_EMBEDDING_BACKEND = -4,
    PANDORA_EMBEDDING_INTERNAL = -5,
    PANDORA_EMBEDDING_CONTEXT_LENGTH = -6,
    PANDORA_EMBEDDING_BUSY = -7
};

/* Values read from the model package. Set struct_size before the call. Strings are owned by the
 * model and stay valid until it is destroyed. */
typedef struct pandora_embedding_info {
    size_t struct_size;
    uint32_t dimensions;       /* floats per vector */
    uint32_t max_input_tokens; /* token budget of one input, special tokens included */
    uint32_t max_concurrency;  /* encode calls that may run at once on one model (1) */
    const char *model_id;
    const char *tokenizer_path; /* tokenizer.json of the model directory */
} pandora_embedding_info_t;

/* Load a model directory (models.json, the shared files and this SoC's target). Pass an empty output
 * slot. The model takes a snapshot of runtime (NULL selects defaults). */
PANDORA_EMBEDDING_API int pandora_embedding_create(
    const char *model_dir, const pandora_runtime_t *runtime, pandora_embedding_t **out);

PANDORA_EMBEDDING_API int pandora_embedding_get_info(
    const pandora_embedding_t *model, pandora_embedding_info_t *info);

/* The caller tokenizes, including special tokens, and owns all input and output buffers.
 * On success exactly info.dimensions floats (an L2-normalized vector) are written; on error vector is
 * untouched. More than max_input_tokens returns PANDORA_EMBEDDING_CONTEXT_LENGTH; a call while
 * another runs on the same model returns PANDORA_EMBEDDING_BUSY. */
PANDORA_EMBEDDING_API int pandora_embedding_encode(
    pandora_embedding_t *model, const uint32_t *tokens, size_t token_count,
    float *vector, size_t vector_count);

/* Wait for all calls on this handle before destroy. A NULL slot value is already closed.
 * The slot is set to NULL. */
PANDORA_EMBEDDING_API int pandora_embedding_destroy(pandora_embedding_t **model);

/* Borrowed thread-local message, valid until the next model API call on this thread. */
PANDORA_EMBEDDING_API const char *pandora_embedding_last_error(void);

PANDORA_EMBEDDING_API const char *pandora_embedding_version(void);

#ifdef __cplusplus
}
#endif

#endif
