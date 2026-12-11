#pragma once

// Fused QSA gather selection: a mode of GGML_OP_TOP_K_MASK (op_params[0] = GGML_QSA_SEL_MAGIC) that
// builds a query's selected cell indices and additive mask in one op, bit-identical to the unfused graph.

#include "ggml.h"

#define GGML_QSA_SEL_MAGIC 0x47415351  // "QSAG"

#ifdef __cplusplus
extern "C" {
#endif

// the rows of a quantized tensor copied as they are (the result has a's type, no dequantization)
GGML_API struct ggml_tensor * ggml_get_rows_raw(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,  // data, quantized
        struct ggml_tensor  * b); // row indices

GGML_API struct ggml_tensor * ggml_qsa_gather_sel(
        struct ggml_context * ctx,
        struct ggml_tensor  * top_k,      // I32 [n_top, nt]
        struct ggml_tensor  * score,      // F32 [n_pool, nt]
        struct ggml_tensor  * pool_idxs,  // I32 [kpool, n_pool]
        struct ggml_tensor  * tail,       // I32 [n_tail, nt]
        int                   n_kv,
        int                   n_gpad,
        int                   mode,       // 0: gather indices (I32), 1: mask (mtype)
        enum ggml_type        mtype);

#ifdef __cplusplus
}
#endif
