#ifndef PANDORA_EMBEDDING_H
#define PANDORA_EMBEDDING_H

#include <stddef.h>
#include <stdint.h>
#include "pandora_runtime.h"

#ifdef __cplusplus
extern "C" {
#endif

#define PANDORA_EMBEDDING_API __attribute__((visibility("default")))
#define PANDORA_EMBEDDING_VERSION "2.0.0"

typedef struct pandora_embedding pandora_embedding_t;

enum pandora_embedding_error {
    PANDORA_EMBEDDING_OK = 0,
    PANDORA_EMBEDDING_ARGUMENT = -1,
    PANDORA_EMBEDDING_RESOURCE = -2,
    PANDORA_EMBEDDING_AUTHORIZATION = -3,
    PANDORA_EMBEDDING_BACKEND = -4,
    PANDORA_EMBEDDING_INTERNAL = -5,
    PANDORA_EMBEDDING_CONTEXT_LENGTH = -6,
    PANDORA_EMBEDDING_BUSY = -7,
    PANDORA_EMBEDDING_UNSUPPORTED = -8
};

/* Values read from the loaded PNPU model. Set struct_size before the call. Strings are owned by
 * the model and stay valid until it is destroyed. */
typedef struct pandora_embedding_info {
    size_t struct_size;
    uint32_t dimensions;        /* floats per vector */
    uint32_t max_input_tokens;  /* token budget of one input, special tokens included */
    uint32_t max_concurrency;   /* encode calls that may run at once on one model (1) */
    const char *model_id;
    const char *tokenizer_path; /* empty string on PNPU (vocabulary is embedded in the .pnpu model) */
} pandora_embedding_info_t;

/* Load an encrypted PNPU (.pnpu) model file with default loading options. Pass an empty output
 * slot. The model takes a snapshot of runtime (NULL selects defaults). */
PANDORA_EMBEDDING_API int pandora_embedding_create(
    const char *model_file, const pandora_runtime_t *runtime, pandora_embedding_t **out);

/* Load an encrypted PNPU (.pnpu) model file with JSON options:
 *   options_json={"model_file":"...pnpu","async_init":true,"load_threads":3}
 * Pass an empty output slot. The model takes a snapshot of runtime (NULL selects defaults). */
PANDORA_EMBEDDING_API int pandora_embedding_create_ex(
    const char *model_file, const pandora_runtime_t *runtime, const char *options_json,
    pandora_embedding_t **out);

PANDORA_EMBEDDING_API int pandora_embedding_get_info(
    const pandora_embedding_t *model, pandora_embedding_info_t *info);

/* Query model metadata and capabilities as a JSON string. Free *out_json with
 * pandora_embedding_free_string(). */
PANDORA_EMBEDDING_API int pandora_embedding_query_json(
    const pandora_embedding_t *model, char **out_json);

/* Encode pre-tokenized token IDs into an L2-normalized float32 vector of info.dimensions floats.
 * On error vector is untouched. More than max_input_tokens returns PANDORA_EMBEDDING_CONTEXT_LENGTH;
 * a call while another runs on the same model returns PANDORA_EMBEDDING_BUSY. */
PANDORA_EMBEDDING_API int pandora_embedding_encode(
    pandora_embedding_t *model, const uint32_t *tokens, size_t token_count,
    float *vector, size_t vector_count);

/* Native text tokenization + encoding. Each string in texts[0..text_count-1] is tokenized with the
 * model's embedded vocabulary and encoded into an L2-normalized float32 vector of info.dimensions
 * floats in vectors[i * dimensions .. (i + 1) * dimensions). If out_prompt_tokens is non-NULL, it
 * receives the total token count across all texts. */
PANDORA_EMBEDDING_API int pandora_embedding_encode_texts(
    pandora_embedding_t *model, const char *const *texts, size_t text_count,
    float *vectors, size_t vector_floats, uint64_t *out_prompt_tokens);

/* Free a string returned by pandora_embedding_query_json(). NULL is a no-op. */
PANDORA_EMBEDDING_API void pandora_embedding_free_string(char *str);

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
