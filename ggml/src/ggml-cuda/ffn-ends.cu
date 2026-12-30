#include "common-context.cuh"
#include "common-launch.cuh"
#include "ffn-ends.cuh"
#include "ffn-ends-kernels.cuh"
#include "fusion.cuh"
#include "graph.cuh"
#include "match-utils.cuh"
#include "mmvq.cuh"
#include "quantize.cuh"

#include <algorithm>

static bool ffn_ends_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("TIGWELD_FFN_ENDS");
        return env != nullptr && atoi(env) == 1;
    }();
    return enabled;
}

bool ggml_cuda_ffn_ends_match(const ggml_cgraph * cgraph, int i, ffn_ends_nodes & m) {
    constexpr int n_max = 8;
    const ggml_tensor * nodes[n_max];
    int     idxs[n_max];
    ggml_op ops [n_max];
    int     n = 0;

    const auto next = [&](const ggml_op op) -> const ggml_tensor * {
        while (n > 0 && i < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[i])) {
            ++i;
        }
        if (i >= cgraph->n_nodes || cgraph->nodes[i]->op != op) {
            return nullptr;
        }
        nodes[n] = cgraph->nodes[i];
        idxs [n] = i++;
        ops  [n] = op;
        return nodes[n++];
    };
    // the other source of a sum or product with t
    const auto other = [](const ggml_tensor * node, const ggml_tensor * t) -> const ggml_tensor * {
        return node->src[0] == t ? node->src[1] : node->src[1] == t ? node->src[0] : nullptr;
    };

    const ggml_tensor * first = cgraph->nodes[i];
    if (first->op != GGML_OP_ADD && first->op != GGML_OP_RMS_NORM) {
        return false;
    }
    const ggml_tensor * s;
    if (first->op == GGML_OP_ADD) {
        s      = next(GGML_OP_ADD);
        m.x    = s->src[0];
        m.rows = s->src[1];
        if ((m.rows->type != GGML_TYPE_BF16 && m.rows->type != GGML_TYPE_F32) || !ggml_is_contiguous(m.rows) || !ggml_are_same_shape(m.rows, m.x)) {
            return false;
        }
    } else {
        s      = first->src[0];
        m.x    = s;
        m.rows = nullptr;
    }
    m.norm1 = next(GGML_OP_RMS_NORM);
    if (m.norm1 == nullptr || m.norm1->src[0] != s) {
        return false;
    }
    const ggml_tensor * mul1 = next(GGML_OP_MUL);
    m.w1 = mul1 != nullptr ? other(mul1, m.norm1) : nullptr;
    if (m.w1 == nullptr) {
        return false;
    }
    m.dst = next(GGML_OP_ADD);
    m.y   = m.dst != nullptr ? other(m.dst, mul1) : nullptr;
    if (m.y == nullptr) {
        return false;
    }
    int outs[3];
    int n_outs = 0;
    outs[n_outs++] = idxs[n - 1];
    m.norm2 = next(GGML_OP_RMS_NORM);
    if (m.norm2 == nullptr || m.norm2->src[0] != m.dst || m.norm2->src[1] != nullptr) {
        return false;
    }
    m.out = next(GGML_OP_MUL);
    m.w2  = m.out != nullptr ? other(m.out, m.norm2) : nullptr;
    if (m.w2 == nullptr) {
        return false;
    }
    const int i_out = idxs[n - 1];

    // the casts of the rows for the matmuls and for the CPU
    if (ggml_node_get_use_count(cgraph, i_out) == 2) {
        const ggml_tensor * q8   = next(GGML_OP_CPY);
        const ggml_tensor * q8_K = q8 != nullptr ? next(GGML_OP_CPY) : nullptr;
        if (q8 != nullptr) {
            if (m.rows != nullptr || q8_K == nullptr || q8->src[0] != m.out || q8_K->src[0] != m.out || q8->type != GGML_TYPE_Q8_1 || q8_K->type != GGML_TYPE_Q8_K || q8->view_src != nullptr || q8_K->view_src != nullptr) {
                return false;
            }
            m.out_q8   = q8;
            m.out_q8_K = q8_K;
            outs[n_outs++] = idxs[n - 2];
            outs[n_outs++] = idxs[n - 1];
        }
    }
    if (m.out_q8 == nullptr) {
        outs[n_outs++] = i_out;
    }
    m.end = idxs[n - 1];

    const int64_t n_embd = m.dst->ne[0];
    if (n_embd % FFN_ENDS_WARP != 0 || n_embd > FFN_ENDS_WARP*FFN_ENDS_MAX_WARPS) {
        return false;
    }
    for (const ggml_tensor * t : { m.x, m.y, m.dst, m.out }) {
        if (!is_f32(t) || !ggml_is_contiguous(t) || !ggml_is_matrix(t) || !ggml_are_same_shape(t, m.dst)) {
            return false;
        }
    }
    for (const ggml_tensor * t : { m.w1, m.w2, (const ggml_tensor *) m.norm1->src[1] }) {
        if (t != nullptr && (!is_f32(t) || ggml_nelements(t) != n_embd)) {
            return false;
        }
    }
    return ggml_can_fuse_subgraph_ext(cgraph, idxs, n, ops, outs, n_outs);
}

// for small batches only, the large ones have a kernel in mmq-tiles-src.cu
static bool ffn_ends_match_small(const ggml_cgraph * cgraph, const int i, ffn_ends_nodes & m) {
    return ffn_ends_enabled() && ggml_cuda_ffn_ends_match(cgraph, i, m) && m.dst->ne[1] <= FFN_ENDS_MAX_ROWS && (m.rows == nullptr || m.rows->type == GGML_TYPE_BF16);
}

const ggml_tensor * ggml_cuda_ffn_ends_writes_q8(const ggml_cgraph * cgraph, const int i) {
    ffn_ends_nodes m;
    return ffn_ends_match_small(cgraph, i, m) && m.out_q8 == nullptr ? m.out : nullptr;
}

void ggml_cuda_ffn_ends_add_alloc_deps(ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        // a fused matmul reads these rows while it writes the result of its last op, the longest group is mul_mat, add, mul_mat, add, glu
        const ggml_tensor * node = cgraph->nodes[i];
        if (node->op == GGML_OP_MUL_MAT && node->src[1]->type == GGML_TYPE_Q8_1) {
            params->add_alloc_dep(params->user_data, node->src[1], cgraph->nodes[std::min(i + 4, cgraph->n_nodes - 1)]);
        }
        ffn_ends_nodes m;
        if (!ffn_ends_match_small(cgraph, i, m)) {
            continue;
        }
        for (const ggml_tensor * t : { m.x, m.rows, m.y }) {
            if (t != nullptr) {
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(t), cgraph->nodes[m.end]);
            }
        }
        i = m.end;
    }
}

int ggml_cuda_try_fuse_ffn_ends(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const int i) {
    ggml_backend_cuda_context & ctx = *cuda_ctx;
    ffn_ends_nodes m;
    if (!ffn_ends_match_small(cgraph, i, m)) {
        return 0;
    }
    const int64_t n_embd = m.dst->ne[0];
    const int64_t n_rows = m.dst->ne[1];

    // q8_1 rows for the matmuls that read out, see [TAG_CONVERT_SCRATCH]
    ggml_tensor * scratch = m.out_q8 == nullptr ? ctx.convert_link(m.out) : nullptr;
    if (scratch != nullptr && ggml_nbytes(scratch) < n_rows*(n_embd/QK8_1)*sizeof(block_q8_1)) {
        scratch = nullptr;
    }

    // another row can still be read when a row is written, but rows that match value by value are read and written by the same lane
    const auto same = [](const ggml_tensor * a, const ggml_tensor * b) {
        return a->type == b->type && a->data == b->data;
    };
    const ggml_tensor * dir = m.norm1->src[1];
    const ggml_tensor * writes[] = { m.dst, m.out_q8 == nullptr ? m.out : nullptr, m.out_q8, m.out_q8_K, scratch };
    const ggml_tensor * reads [] = { m.x, m.y, m.rows };
    for (const ggml_tensor * w : writes) {
        for (const ggml_tensor * r : reads) {
            if (w != nullptr && r != nullptr && !same(w, r) && ggml_cuda_tensors_overlap(w, r)) {
                return 0;
            }
        }
        for (const ggml_tensor * w2 : writes) {
            // out can take the place of dst if nothing else reads dst: a lane writes out last
            if (w != nullptr && w2 != nullptr && w != w2 && !same(w, w2) && ggml_cuda_tensors_overlap(w, w2)) {
                return 0;
            }
        }
    }
    for (const ggml_tensor * t : { m.x, m.y, m.dst, m.out, m.w1, m.w2, dir }) {
        if (t != nullptr && (uintptr_t) t->data % sizeof(float4) != 0) {
            return 0;
        }
    }
    if (m.rows != nullptr && (uintptr_t) m.rows->data % sizeof(uint2) != 0) {
        return 0;
    }

    ffn_ends_args a = {};
    a.x         = (const float *) m.x->data;
    a.rows      = m.rows != nullptr ? (const uint2 *) m.rows->data : nullptr;
    a.dir       = dir != nullptr ? (const float *) dir->data : nullptr;
    a.w1        = (const float *) m.w1->data;
    a.y         = (const float *) m.y->data;
    a.w2        = (const float *) m.w2->data;
    a.dst       = (float *) m.dst->data;
    a.n         = (int) n_embd;
    a.dir_scale = dir != nullptr ? ggml_get_op_params_f32(m.norm1, 1) : 0.0f;
    a.eps1      = ggml_get_op_params_f32(m.norm1, 0);
    a.eps2      = ggml_get_op_params_f32(m.norm2, 0);

    // the copy of the rows still waits in the list: the kernel reads them in host memory, nothing else reads them
    if (m.rows != nullptr) {
        auto & c = ctx.copies;
        int k = 0;
        while (k < c.n && !(c.dst[k] == m.rows->data && c.size[k]*sizeof(uint32_t) == ggml_nbytes(m.rows) && (uintptr_t) c.src[k] % sizeof(uint2) == 0)) {
            ++k;
        }
        if (k < c.n) {
            a.rows = (const uint2 *) c.src[k];
            c.n--;
            for (; k < c.n; ++k) {
                c.dst [k] = c.dst [k + 1];
                c.src [k] = c.src [k + 1];
                c.size[k] = c.size[k + 1];
            }
            // a first copy without words is a flag of the host that the rows wait for, see ggml_backend_cuda_record_wait
            if (c.n == 1 && c.size[0] == 0) {
                a.flag = c.src[0];
                a.late = c.dst[0];
                c.n    = 0;
            }
        }
    }

    if (m.out_q8 != nullptr) {
        a.out_q8      = (block_q8_1 *) m.out_q8->data;
        a.out_q8_K[0] = (uint32_t *) m.out_q8_K->data;
        // the host waits for these rows, see ggml_backend_graph_want
        ggml_cuda_stream_context & host = ctx.stream_context();
        for (const ggml_cuda_host_result & w : host.wanted) {
            cudaPointerAttributes attr;
            if (w.src == m.out_q8_K->data && w.size == ggml_nbytes(m.out_q8_K) && (uintptr_t) w.dst % sizeof(uint32_t) == 0 &&
                    cudaPointerGetAttributes(&attr, w.dst) == cudaSuccess && attr.type == cudaMemoryTypeHost && attr.devicePointer == w.dst) {
                host.got.push_back(w);
                a.out_q8_K[1] = (uint32_t *) w.dst;
                break;
            }
        }
    } else {
        a.out    = (float *) m.out->data;
        a.out_q8 = scratch != nullptr ? (block_q8_1 *) scratch->data : nullptr;
    }

    const bool   to_cpu = m.out_q8_K != nullptr;
    const size_t shmem  = 2*FFN_ENDS_MAX_WARPS*sizeof(float2) + (to_cpu ? n_embd/QK_K*sizeof(block_q8_K) : 0);
    const ggml_cuda_kernel_launch_params params(dim3(n_rows), dim3(n_embd/FFN_ENDS_WARP*WARP_SIZE), shmem, ctx.stream());
    if (to_cpu) {
        dir != nullptr ? ggml_cuda_kernel_launch(ffn_ends<false, true, true >, params, a) : ggml_cuda_kernel_launch(ffn_ends<false, false, true >, params, a);
    } else if (m.rows != nullptr) {
        dir != nullptr ? ggml_cuda_kernel_launch(ffn_ends<true,  true, false>, params, a) : ggml_cuda_kernel_launch(ffn_ends<true,  false, false>, params, a);
    } else {
        dir != nullptr ? ggml_cuda_kernel_launch(ffn_ends<false, true, false>, params, a) : ggml_cuda_kernel_launch(ffn_ends<false, false, false>, params, a);
    }
    if (scratch != nullptr) {
        ctx.convert_scratch_set(scratch, n_rows, GGML_TYPE_Q8_1, n_embd);
    }
    return m.end - i;
}

bool ggml_cuda_rows_to_int8_supported(const ggml_tensor * src, const ggml_tensor * dst) {
    return src->type == GGML_TYPE_F32 && (dst->type == GGML_TYPE_Q8_1 || dst->type == GGML_TYPE_Q8_K) && ggml_is_contiguous(src) && ggml_is_contiguous(dst) &&
        ggml_are_same_shape(src, dst) && src->ne[0] % MATRIX_ROW_PADDING == 0;
}

void ggml_cuda_rows_to_int8(ggml_backend_cuda_context & ctx, const ggml_tensor * src, ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_rows_to_int8_supported(src, dst) && (uintptr_t) src->data % sizeof(float4) == 0);
    if (dst->type == GGML_TYPE_Q8_1) {
        const int64_t s1 = src->ne[0];
        const int64_t s2 = src->ne[1]*s1;
        const int64_t s3 = src->ne[2]*s2;
        quantize_row_q8_1_cuda(src->data, src->type, dst->data, s1, s1, s2, s3, s1, src->ne[1], src->ne[2], src->ne[3], ctx.stream());
        return;
    }
    const int n_blocks = (int) (ggml_nelements(src)/QK_K);
    const ggml_cuda_kernel_launch_params params(dim3((n_blocks + 7)/8), dim3(8*WARP_SIZE), 0, ctx.stream());
    ggml_cuda_kernel_launch(quantize_q8_K, params, (const float *) src->data, (uint32_t *) dst->data, n_blocks);
}

bool ggml_cuda_int8_mul_mat_supported(const ggml_tensor * mul_mat) {
    const ggml_tensor * a = mul_mat->src[0];
    const ggml_tensor * b = mul_mat->src[1];
    return mul_mat->op == GGML_OP_MUL_MAT && b->type == GGML_TYPE_Q8_1 && mul_mat->type == GGML_TYPE_F32 && ggml_is_quantized(a->type) && a->type != GGML_TYPE_Q8_1 && a->type != GGML_TYPE_Q8_K &&
        ggml_is_matrix(a) && ggml_is_matrix(b) && ggml_is_contiguous(b) && b->ne[0] % MATRIX_ROW_PADDING == 0 && b->ne[1] <= MMVQ_MAX_BATCH_SIZE;
}
