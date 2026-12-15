/*
 * OchreML C FFI Inference Runtime Header (include/ochreml.h) (*^▽^*)
 * Zero-Python native deployment for .dit Classical ML, NN, and CausalLM models
 * on C, C++, Go, Android NDK, iOS, and Edge Linux (x86_64 / ARM64 NEON).
 *
 * License: MIT OR Apache-2.0
 */

#ifndef OCHREML_H
#define OCHREML_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Opaque handle owning a loaded OchreML .dit model. */
typedef struct OchreModel OchreModel;

/** Return status codes for OchreML C ABI calls. */
enum OchreStatus {
    OCHREML_OK = 0,
    OCHREML_ERR_NULL_PTR = -1,
    OCHREML_ERR_INVALID_ARG = -2,
    OCHREML_ERR_BUFFER_TOO_SMALL = -3,
    OCHREML_ERR_RUNTIME = -4,
    OCHREML_ERR_PANIC = -5
};

/**
 * Returns the thread-local last error message (NUL-terminated UTF-8 string),
 * or NULL if no error occurred since the last clear/success.
 * Pointer remains valid until the next OchreML FFI call on the same thread.
 */
const char *ochreml_last_error(void);

/** Clears the thread-local last error message. */
void ochreml_clear_error(void);

/**
 * Returns a newly allocated NUL-terminated OchreML version string.
 * Must be freed with ochreml_free_string().
 */
char *ochreml_version(void);

/** Frees a NUL-terminated string allocated by OchreML (NULL-safe). */
void ochreml_free_string(char *ptr);

/**
 * Loads a .dit model from disk.
 * @param path    NUL-terminated path ending in ".dit".
 * @param device  Optional target device string ("cpu", "auto", "cuda:0", "wgpu", "tpu:0"),
 *                or NULL to default to "cpu".
 * @return Opaque OchreModel handle on success, or NULL on error (check ochreml_last_error()).
 */
OchreModel *ochreml_load_dit(const char *path, const char *device);

/**
 * Loads a .dit model from an in-memory byte buffer (automatically strips OMFN trailers).
 * @param data    Pointer to .dit bytes.
 * @param len     Number of bytes.
 * @param device  Optional device string, or NULL to default to "cpu".
 * @return Opaque OchreModel handle on success, or NULL on error.
 */
OchreModel *ochreml_load_dit_bytes(const uint8_t *data, size_t len, const char *device);

/** Frees an OchreModel handle (NULL-safe). */
void ochreml_free_model(OchreModel *model);

/** Returns the DIT\x01 binary tag byte (>= 0), or -1 if model is NULL. */
int32_t ochreml_model_tag(const OchreModel *model);

/** Returns the expected input feature count, or -1 if unknown / NULL. */
int64_t ochreml_model_n_features(const OchreModel *model);

/** Returns the number of scalar f64 outputs per row, or -1 if model is NULL. */
int64_t ochreml_model_n_outputs(const OchreModel *model);

/**
 * Runs batched row-major f64 inference on a loaded Classical ML or nn::Sequential model.
 * @param model    Valid OchreModel handle.
 * @param x        Contiguous row-major input matrix of length n_rows * n_cols.
 * @param n_rows   Number of input rows.
 * @param n_cols   Number of input features per row.
 * @param out      Caller-allocated output buffer of length >= n_rows * n_outputs.
 * @param out_len  Capacity of `out` in f64 elements.
 * @return OCHREML_OK (0) on success, negative OchreStatus on failure.
 */
int32_t ochreml_predict_f64(
    const OchreModel *model,
    const double *x,
    size_t n_rows,
    size_t n_cols,
    double *out,
    size_t out_len
);

/**
 * Runs autoregressive token generation on a loaded CausalLM .dit model.
 * Writes prompt + generated token IDs into `out_tokens` (up to `out_cap`).
 * @param model          Valid CausalLM OchreModel handle.
 * @param prompt_tokens  Array of prompt token IDs.
 * @param prompt_len     Number of prompt tokens.
 * @param max_new_tokens Maximum new tokens to generate.
 * @param temperature    Sampling temperature (<= 0.0 for greedy argmax).
 * @param top_k          Top-k cutoff (0 disables top-k).
 * @param top_p          Nucleus top-p cutoff (1.0 disables top-p).
 * @param seed           Deterministic PRNG seed.
 * @param out_tokens     Caller-allocated output buffer for token IDs.
 * @param out_cap        Capacity of `out_tokens`.
 * @param out_written    Optional pointer receiving number of tokens written.
 * @return OCHREML_OK (0) on success, negative OchreStatus on failure.
 */
int32_t ochreml_llm_generate(
    const OchreModel *model,
    const uint32_t *prompt_tokens,
    size_t prompt_len,
    size_t max_new_tokens,
    float temperature,
    size_t top_k,
    float top_p,
    uint64_t seed,
    uint32_t *out_tokens,
    size_t out_cap,
    size_t *out_written
);

#ifdef __cplusplus
}
#endif

#endif /* OCHREML_H */
