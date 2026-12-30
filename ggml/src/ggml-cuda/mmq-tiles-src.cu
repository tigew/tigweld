#include "mmq-tiles.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "ffn-ends.cuh"
#include "mmvq-tiles-types.cuh"
#include "unary.cuh"

#include <algorithm>
#include <array>
#include <cstring>
#include <vector>

struct wide_dst {
    char * y[WIDE_ORDERS]; // the rows with each order of the values, null if no matmul needs them
    size_t stride;         // of 64 columns
    int    nblocks;        // of 32 values in a column
    int    nfull;          // the first columns, these have one scale for 64 values
    int    ncols_pad;      // the columns with the zeros at the end
};

// A lane has the values 32*b.. of a column, 8 lanes have the 256 values of a sum of scales. It writes nothing for col >= ncols_pad
static __device__ __forceinline__ void wide_store(const wide_dst & d, const float (&v)[32], const int col, const int b) {
    const bool full = col < d.nfull;

    float amax = 0.0f;
#pragma unroll
    for (int k = 0; k < 32; ++k) {
        amax = fmaxf(amax, fabsf(v[k]));
    }
    float scale = amax/127.0f;
    float inv   = amax > 0.0f ? 127.0f/amax : 0.0f;
    const float both = fmaxf(scale, __shfl_xor_sync(0xffffffff, scale, 1));
    if (full) {
        scale = tile_as_float((__float_as_uint(both) + 0x8000u) & 0xFFFF0000u); // the values stay below 127.5
        inv   = scale > 0.0f ? 1.0f/scale : 0.0f;
    }
    uint32_t u[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        u[k] = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            u[k] |= ((uint32_t) (int) roundf(v[4*k + j]*inv) & 0xFF) << 8*j;
        }
    }

    float sum = full ? scale : __half2float(__float2half(scale));
    const float next = __shfl_xor_sync(0xffffffff, sum, 1);
    sum += full ? 0.0f : next;
    sum += __shfl_xor_sync(0xffffffff, sum, 2);
    sum += __shfl_xor_sync(0xffffffff, sum, 4);

    if (col >= d.ncols_pad) {
        return;
    }
    const int    g     = (col % WIDE_COLS)/8;
    const int    m     = col % 8;
    const int    size  = full ? WIDE_STEP<64> : WIDE_STEP<32>;
    const size_t group = (size_t) (col/WIDE_COLS)*d.stride;
    const size_t step  = group + (size_t) (b/2)*size;
    const size_t sums  = group + (size_t) (d.nblocks/2)*size + (size_t) (b/8)*256 + 32*g + 4*m;
#pragma unroll
    for (int o = 0; o < WIDE_ORDERS; ++o) {
        if (d.y[o] == nullptr) {
            continue;
        }
        uint32_t w[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            w[k] = u[k];
        }
        if (o == wide_order(GGML_TYPE_IQ2_XS)) {
            tile_type<GGML_TYPE_IQ2_XS>::order(w);
        } else if (o == wide_order(GGML_TYPE_IQ2_S)) {
            tile_type<GGML_TYPE_IQ2_S>::order(w);
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            *(uint2 *) (d.y[o] + step + 512*g + 16*(4*m + c) + 8*(b % 2)) = make_uint2(w[2*c], w[2*c + 1]);
        }
        if (!full) {
            *(half *) (d.y[o] + step + WIDE_VALUES + 32*g + 8*(m/2) + 4*(b % 2) + 2*(m % 2)) = __float2half(scale);
        } else if (b % 2 == 0) {
            *(uint16_t *) (d.y[o] + step + WIDE_VALUES + 16*g + 2*m) = __float_as_uint(scale) >> 16;
        }
        if (b % 8 == 0) {
            *(float *) (d.y[o] + sums) = TILE_BIAS_F*sum;
        }
    }
}

// glu: the values are SWIGLU(x, up)
template <bool glu>
static __global__ void wide_rows(const float * __restrict__ x, const float * __restrict__ up, const int64_t stride_x, const int64_t stride_up, const int ncols, const wide_dst d) {
    const int i   = blockDim.x*(blockDim.y*blockIdx.x + threadIdx.y) + threadIdx.x;
    const int col = i/d.nblocks;
    const int b   = i % d.nblocks;

    float v[32];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        float4 f = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (col < ncols) {
            f = ((const float4 *) (x + col*stride_x + 32*b))[k];
            if constexpr (glu) {
                const float4 g = ((const float4 *) (up + col*stride_up + 32*b))[k];
                f.x = ggml_cuda_op_silu_single(f.x)*g.x;
                f.y = ggml_cuda_op_silu_single(f.y)*g.y;
                f.z = ggml_cuda_op_silu_single(f.z)*g.z;
                f.w = ggml_cuda_op_silu_single(f.w)*g.w;
            }
        }
        v[4*k + 0] = f.x;
        v[4*k + 1] = f.y;
        v[4*k + 2] = f.z;
        v[4*k + 3] = f.w;
    }
    wide_store(d, v, col, b);
}

// The ops of ffn_ends (ffn-ends-kernels.cuh) for a large batch: s = x + rows, dst = RMS_NORM(s)*w1 + y, out = RMS_NORM(dst)*w2
struct wide_ends_args {
    const float * x;
    const float * rows; // can be null, like dir and out
    const float * dir;
    const float * w1;
    const float * y;
    const float * w2;
    float *       dst;
    float *       out;
    int           ncols;
    float         dir_scale;
    float         eps1;
    float         eps2;
    wide_dst      d;
};

static __device__ __forceinline__ float wide_dot(const float4 a, const float4 b) {
    return a.x*b.x + a.y*b.y + a.z*b.z + a.w*b.w;
}

// the sum over all lanes of the block, s has a place for each warp
static __device__ __forceinline__ float wide_block_sum(float x, float * s) {
#pragma unroll
    for (int k = 16; k > 0; k /= 2) {
        x += __shfl_xor_sync(0xffffffff, x, k);
    }
    if (threadIdx.x == 0) {
        s[threadIdx.y] = x;
    }
    __syncthreads();
    x = 0.0f;
    for (int k = 0; k < (int) blockDim.y; ++k) {
        x += s[k];
    }
    return x;
}

// A block has a row, a lane 32 values of it. The memory of dst can be the one of x or y: only this lane reads these values, and it does so before it writes them
template <bool has_rows, bool has_dir>
static __global__ void wide_ends(const wide_ends_args a) {
    extern __shared__ float smem[];

    const int    n    = 32*a.d.nblocks;
    const int    b    = blockDim.x*threadIdx.y + threadIdx.x;
    const int    col  = blockIdx.x;
    const bool   used = b < a.d.nblocks && col < a.ncols;
    const size_t i0   = ((size_t) col*n + 32*b)/4;

    float4 s[8];
    float  sum = 0.0f;
    float  dot = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        s[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (used) {
            s[k] = ((const float4 *) a.x)[i0 + k];
            if constexpr (has_rows) {
                const float4 r = ((const float4 *) a.rows)[i0 + k];
                s[k].x += r.x;
                s[k].y += r.y;
                s[k].z += r.z;
                s[k].w += r.w;
            }
            sum += wide_dot(s[k], s[k]);
            if constexpr (has_dir) {
                dot += wide_dot(s[k], ((const float4 *) a.dir)[8*b + k]);
            }
        }
    }
    sum = wide_block_sum(sum, smem);
    float f = 0.0f;
    if constexpr (has_dir) {
        dot = wide_block_sum(dot, smem + 32);
        f   = a.dir_scale*dot;
        sum = fmaxf(sum - (2.0f - a.dir_scale)*a.dir_scale*dot*dot, 0.0f);
    }
    const float scale1 = rsqrtf(sum/n + a.eps1);

    float sum2 = 0.0f;
    if (used) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float4 w = ((const float4 *) a.w1)[8*b + k];
            const float4 y = ((const float4 *) a.y)[i0 + k];
            if constexpr (has_dir) {
                const float4 v = ((const float4 *) a.dir)[8*b + k];
                s[k].x -= f*v.x;
                s[k].y -= f*v.y;
                s[k].z -= f*v.z;
                s[k].w -= f*v.w;
            }
            s[k].x = scale1*s[k].x*w.x + y.x;
            s[k].y = scale1*s[k].y*w.y + y.y;
            s[k].z = scale1*s[k].z*w.z + y.z;
            s[k].w = scale1*s[k].w*w.w + y.w;
            sum2 += wide_dot(s[k], s[k]);
            ((float4 *) a.dst)[i0 + k] = s[k];
        }
    }
    sum2 = wide_block_sum(sum2, smem + 64);
    const float scale2 = rsqrtf(sum2/n + a.eps2);

    float v[32];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (used) {
            const float4 w = ((const float4 *) a.w2)[8*b + k];
            s[k].x *= scale2*w.x;
            s[k].y *= scale2*w.y;
            s[k].z *= scale2*w.z;
            s[k].w *= scale2*w.w;
            if (a.out != nullptr) {
                ((float4 *) a.out)[i0 + k] = s[k];
            }
        }
        v[4*k + 0] = s[k].x;
        v[4*k + 1] = s[k].y;
        v[4*k + 2] = s[k].z;
        v[4*k + 3] = s[k].w;
    }
    wide_store(a.d, v, b < a.d.nblocks ? col : a.d.ncols_pad, b);
}

//
// who writes the rows
//

// op_params of the tensor that has the rows, its extra points to itself.
// The own scratch of each matmul has the pointer to it in its op_params, the first node of a kernel that writes the rows for others in its extra
struct wide_link {
    const ggml_tensor * reader;  // the first matmul that reads them. It writes them if no kernel before it has done that
    int32_t             orders;
    int32_t             written; // since the last time that this matmul ran
};
static_assert(sizeof(wide_link) <= GGML_MAX_OP_PARAMS, "the link has to fit in the op_params");

static bool wide_can_write(const ggml_tensor * node) {
    return node->op == GGML_OP_GLU || node->op == GGML_OP_ADD || node->op == GGML_OP_RMS_NORM;
}

static ggml_tensor * wide_tensor(const ggml_tensor * node, wide_link & link) {
    ggml_tensor * rows = nullptr;
    if (const ggml_tensor * scratch = ggml_cuda_op_scratch(node)) {
        memcpy(&rows, scratch->op_params, sizeof(rows));
    } else if (wide_can_write(node)) {
        rows = (ggml_tensor *) node->extra;
    }
    if (rows != nullptr) {
        memcpy(&link, rows->op_params, sizeof(link));
    }
    return rows;
}

static void wide_set_written(ggml_tensor * rows, wide_link link, const bool written) {
    link.written = written;
    memcpy(rows->op_params, &link, sizeof(link));
}

void ggml_cuda_wide_reset(ggml_tensor * node) {
    if (wide_can_write(node)) {
        node->extra = nullptr;
    }
}

void * ggml_cuda_wide_data(const ggml_tensor * node) {
    wide_link link;
    const ggml_tensor * rows = wide_tensor(node, link);
    return rows != nullptr ? rows->data : nullptr;
}

static size_t wide_size(const ggml_tensor * src1) {
    return GGML_PAD(ggml_cuda_tiles_wide_size(src1), 128);
}

static int wide_count(const int orders) {
    int n = 0;
    for (int o = 0; o < WIDE_ORDERS; ++o) {
        n += (orders >> o) & 1;
    }
    return n;
}

// the place of an order among the others
static size_t wide_place(const ggml_tensor * src1, const int orders, const int order) {
    GGML_ASSERT((orders >> order) & 1);
    return wide_count(orders & ((1 << order) - 1))*wide_size(src1);
}

static wide_dst wide_get_dst(const ggml_tensor * src1, char * y, const int orders) {
    GGML_ASSERT(src1->ne[0] % 256 == 0);
    wide_dst d = {};
    for (int o = 0; o < WIDE_ORDERS; ++o) {
        d.y[o] = (orders >> o) & 1 ? y + wide_place(src1, orders, o) : nullptr;
    }
    d.stride    = wide_stride(src1->ne[0]);
    d.nblocks   = (int) (src1->ne[0]/32);
    d.nfull     = wide_full_groups(src1->ne[1])*WIDE_COLS;
    d.ncols_pad = (int) GGML_PAD(src1->ne[1], WIDE_COLS);
    return d;
}

static ggml_cuda_kernel_launch_params wide_rows_params(const wide_dst & d, cudaStream_t stream) {
    constexpr int warps  = 8;
    const int     nlanes = d.nblocks*d.ncols_pad;
    return ggml_cuda_kernel_launch_params(dim3((nlanes + 32*warps - 1)/(32*warps)), dim3(32, warps, 1), 0, stream);
}

void ggml_cuda_wide_convert(const ggml_tensor * src1, char * y, const int orders, cudaStream_t stream) {
    const wide_dst d = wide_get_dst(src1, y, orders);
    ggml_cuda_kernel_launch(wide_rows<false>, wide_rows_params(d, stream), (const float *) src1->data, (const float *) nullptr, (int64_t) (src1->nb[1]/sizeof(float)), (int64_t) 0, (int) src1->ne[1], d);
}

const char * ggml_cuda_wide_rows(const ggml_tensor * mul_mat, cudaStream_t stream) {
    wide_link link;
    ggml_tensor * rows = wide_tensor(mul_mat, link);
    if (rows == nullptr) {
        return nullptr;
    }
    const ggml_tensor * src1 = mul_mat->src[1];
    if (link.reader == mul_mat) {
        if (!link.written) {
            if (src1->data == GGML_BACKEND_NO_MEMORY) {
                GGML_ABORT("%s has no memory and no kernel has written its rows, GGML_CUDA_DISABLE_FUSION=1 turns this off\n", src1->name);
            }
            ggml_cuda_wide_convert(src1, (char *) rows->data, link.orders, stream);
        }
        wide_set_written(rows, link, false);
    }
    return (const char *) rows->data + wide_place(src1, link.orders, wide_order(mul_mat->src[0]->type));
}

// true if only these matmuls read the node, then it needs no memory for its values
static bool wide_only_rows(const ggml_cgraph * cgraph, const int i, const size_t n_readers) {
    const ggml_tensor * node = cgraph->nodes[i];
    return node->view_src == nullptr && (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && ggml_node_get_use_count(cgraph, i) == (int32_t) n_readers;
}

static bool wide_glu_match(const ggml_cgraph * cgraph, const int i) {
    const ggml_tensor * glu = cgraph->nodes[i];
    if (glu->op != GGML_OP_GLU || ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || glu->src[1] == nullptr) {
        return false;
    }
    for (const ggml_tensor * t : { glu, (const ggml_tensor *) glu->src[0], (const ggml_tensor *) glu->src[1] }) {
        if (t->type != GGML_TYPE_F32 || !ggml_is_matrix(t) || !ggml_is_contiguous_rows(t) || !ggml_are_same_shape(t, glu)) {
            return false;
        }
    }
    return true;
}

bool ggml_cuda_wide_glu(ggml_backend_cuda_context & ctx, const ggml_tensor * node) {
    wide_link link;
    ggml_tensor * rows = node->op == GGML_OP_GLU ? wide_tensor(node, link) : nullptr;
    if (rows == nullptr) {
        return false;
    }
    const ggml_tensor * gate = node->src[0];
    const ggml_tensor * up   = node->src[1];
    const wide_dst d = wide_get_dst(node, (char *) rows->data, link.orders);
    ggml_cuda_kernel_launch(wide_rows<true>, wide_rows_params(d, ctx.stream()), (const float *) gate->data, (const float *) up->data,
        (int64_t) (gate->nb[1]/sizeof(float)), (int64_t) (up->nb[1]/sizeof(float)), (int) node->ne[1], d);
    wide_set_written(rows, link, true);
    return true;
}

static bool wide_ends_match(const ggml_cgraph * cgraph, const int i, ffn_ends_nodes & m) {
    if (!ggml_cuda_ffn_ends_match(cgraph, i, m) || m.out_q8 != nullptr || (m.rows != nullptr && m.rows->type != GGML_TYPE_F32)) {
        return false;
    }
    // the kernel uses float4. The memory of a graph is aligned, so before it is there only the offset of a view counts
    const std::array<const ggml_tensor *, 8> ts = { m.x, m.rows, m.y, m.dst, m.out, m.w1, m.w2, m.norm1->src[1] };
    return std::all_of(ts.begin(), ts.end(), [](const ggml_tensor * t) { return t == nullptr || ((uintptr_t) t->data | t->view_offs) % sizeof(float4) == 0; });
}

int ggml_cuda_try_fuse_wide_ends(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, const int i) {
    ggml_backend_cuda_context & ctx = *cuda_ctx;
    const ggml_tensor * node = cgraph->nodes[i];
    wide_link link;
    ggml_tensor * rows = node->op == GGML_OP_ADD || node->op == GGML_OP_RMS_NORM ? wide_tensor(node, link) : nullptr;
    ffn_ends_nodes m;
    if (rows == nullptr || !wide_ends_match(cgraph, i, m)) {
        return 0;
    }
    const ggml_tensor * dir = m.norm1->src[1];

    wide_ends_args a;
    a.x         = (const float *) m.x->data;
    a.rows      = m.rows != nullptr ? (const float *) m.rows->data : nullptr;
    a.dir       = dir != nullptr ? (const float *) dir->data : nullptr;
    a.w1        = (const float *) m.w1->data;
    a.y         = (const float *) m.y->data;
    a.w2        = (const float *) m.w2->data;
    a.dst       = (float *) m.dst->data;
    a.out       = m.out->data != GGML_BACKEND_NO_MEMORY ? (float *) m.out->data : nullptr;
    a.ncols     = (int) m.dst->ne[1];
    a.dir_scale = dir != nullptr ? ggml_get_op_params_f32(m.norm1, 1) : 0.0f;
    a.eps1      = ggml_get_op_params_f32(m.norm1, 0);
    a.eps2      = ggml_get_op_params_f32(m.norm2, 0);
    a.d         = wide_get_dst(m.out, (char *) rows->data, link.orders);
    GGML_ASSERT(a.d.nblocks <= 32*32); // there is shared memory for the sums of 32 warps

    const ggml_cuda_kernel_launch_params params(dim3(a.d.ncols_pad), dim3(32, (a.d.nblocks + 31)/32, 1), 96*sizeof(float), ctx.stream());
    if (m.rows != nullptr) {
        dir != nullptr ? ggml_cuda_kernel_launch(wide_ends<true,  true>, params, a) : ggml_cuda_kernel_launch(wide_ends<true,  false>, params, a);
    } else {
        dir != nullptr ? ggml_cuda_kernel_launch(wide_ends<false, true>, params, a) : ggml_cuda_kernel_launch(wide_ends<false, false>, params, a);
    }
    wide_set_written(rows, link, true);
    return m.end - i;
}

void ggml_cuda_wide_add_scratch(const int device, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params, bool fuse) {
    // with an eval callback the nodes are computed one by one
    fuse = fuse && params->set_no_memory != nullptr;

    struct group {
        const ggml_tensor * src1;
        std::vector<int>    readers;
        int                 orders;
    };
    std::vector<group> groups;
    // an op in place changes the values of t, the rows are then old
    const auto changed = [&](const ggml_tensor * t, const int first, const int last) {
        const ggml_tensor * root = t->view_src != nullptr ? t->view_src : t;
        return std::any_of(cgraph->nodes + first, cgraph->nodes + last, [&](const ggml_tensor * node) { return node->view_src == root && !ggml_op_is_empty(node->op); });
    };
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (node->op != GGML_OP_MUL_MAT || !ggml_cuda_is_tiled(node->src[0]) || ggml_cuda_tiles_direct(node->src[0], node->src[1], node) || !ggml_cuda_tiles_wide(node->src[0], node->src[1], node)) {
            continue;
        }
        const auto it = std::find_if(groups.rbegin(), groups.rend(), [&](const group & g) { return g.src1 == node->src[1]; });
        group * g = it != groups.rend() && !changed(it->src1, it->readers.back(), i) ? &*it : nullptr;
        if (g == nullptr) {
            groups.push_back({ node->src[1], {}, 0 });
            g = &groups.back();
        }
        g->readers.push_back(i);
        g->orders |= 1 << wide_order(node->src[0]->type);
    }

    for (const group & g : groups) {
        ggml_tensor * src1  = const_cast<ggml_tensor *>(g.src1);
        ggml_tensor * first = cgraph->nodes[g.readers.front()];
        ggml_tensor * last  = cgraph->nodes[g.readers.back()];

        ggml_tensor * writer = first;
        for (int i = g.readers.front() - 1; i >= 0 && fuse; --i) {
            if (cgraph->nodes[i] != src1) {
                continue;
            }
            const bool only_rows = wide_only_rows(cgraph, i, g.readers.size());
            if (only_rows && wide_glu_match(cgraph, i)) {
                writer = src1;
                params->set_no_memory(params->user_data, src1);
                break;
            }
            // the longest group is ADD, RMS_NORM, MUL, ADD, RMS_NORM, MUL, there can be views between them
            for (int k = std::max(0, i - 8); k < i; ++k) {
                ffn_ends_nodes m;
                if ((cgraph->nodes[k]->op != GGML_OP_ADD && cgraph->nodes[k]->op != GGML_OP_RMS_NORM) || !wide_ends_match(cgraph, k, m) || m.out != src1) {
                    continue;
                }
                writer = cgraph->nodes[k];
                for (const ggml_tensor * t : { m.x, m.rows, m.y }) {
                    if (t != nullptr) {
                        params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(t), cgraph->nodes[m.end]);
                    }
                }
                if (only_rows) {
                    params->set_no_memory(params->user_data, src1);
                }
                break;
            }
            break;
        }

        ggml_tensor * rows = params->add_scratch(params->user_data, wide_count(g.orders)*wide_size(src1), writer, last);
        wide_set_written(rows, { first, g.orders, 0 }, false);
        rows->extra = rows;
        if (writer != first) {
            writer->extra = rows;
        }
        for (const int i : g.readers) {
            ggml_tensor * node    = cgraph->nodes[i];
            ggml_tensor * scratch = params->add_scratch(params->user_data, ggml_cuda_tiles_wide_parts(device), node, node);
            memcpy(scratch->op_params, &rows, sizeof(rows));
            scratch->extra = scratch;
            node->extra    = scratch;
        }
    }
}
