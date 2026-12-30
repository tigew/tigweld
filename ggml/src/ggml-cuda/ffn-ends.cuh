#pragma once

#include "common-context.cuh"

#include "ggml-backend-impl.h"

// The small ops on both sides of an FFN that the device and the CPU compute together, see ffn-ends-kernels.cuh.
// TIGWELD_FFN_ENDS=1: the rows go to the matmuls and to the CPU as int8 and come back from the CPU as BF16, and each side is one kernel
// 2: the same types with the usual kernels

// F32 rows as q8_1 rows for the matmuls or as q8_K rows for the CPU
bool ggml_cuda_rows_to_int8_supported(const ggml_tensor * src, const ggml_tensor * dst);
void ggml_cuda_rows_to_int8(ggml_backend_cuda_context & ctx, const ggml_tensor * src, ggml_tensor * dst);

// the matmul reads q8_1 rows that another op wrote
bool ggml_cuda_int8_mul_mat_supported(const ggml_tensor * mul_mat);

// s = x + rows, dst = RMS_NORM(s)*w1 + y, out = RMS_NORM(dst)*w2
struct ffn_ends_nodes {
    int                 end;            // the last node
    const ggml_tensor * x;
    const ggml_tensor * rows;           // BF16 or F32, can be null
    const ggml_tensor * norm1;
    const ggml_tensor * w1;
    const ggml_tensor * y;
    const ggml_tensor * dst;
    const ggml_tensor * norm2;
    const ggml_tensor * w2;
    const ggml_tensor * out;
    const ggml_tensor * out_q8   = nullptr; // casts of out, then nothing else reads out
    const ggml_tensor * out_q8_K = nullptr;
};

// the group that starts at node i, only checks that do not depend on the data pointers
bool ggml_cuda_ffn_ends_match(const ggml_cgraph * cgraph, int i, ffn_ends_nodes & m);

// returns the number of nodes to skip
int ggml_cuda_try_fuse_ffn_ends(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i);

// called from graph_optimize: what the kernels read stays allocated until their last result
void ggml_cuda_ffn_ends_add_alloc_deps(ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params);

// the MUL whose q8_1 rows the kernel that starts at node i writes, or null
const ggml_tensor * ggml_cuda_ffn_ends_writes_q8(const ggml_cgraph * cgraph, int i);
