#pragma once

#include "mmvq-tiles.cuh"

// src1 of the matmuls with many columns (mmq-tiles.cu) as int8 rows: their layout, and which kernel writes them.
// All matmuls that read the same src1 share the rows. The kernel that computes src1 can write them itself, then src1 has no F32 values if nothing else reads it.

static constexpr int WIDE_COLS = 64;
static constexpr int WIDE_N    = WIDE_COLS/8; // groups of 8 columns of a warp

// src1 for 64 columns, in steps of 64 values, V values have the same scale. Lane 4*m + c reads for each group i of 8 columns:
// 16 bytes at 512*i + 16*lane:                    column 8*i + m, the values 8*c.. of both blocks of 32 values
// scales of the columns 8*i + 2*c and the next one, V = 32: 8 bytes at WIDE_VALUES + 32*i + 8*c, FP16 for both blocks, V = 64: 4 bytes at WIDE_VALUES + 16*i + 4*c, BF16
// after all steps, 8 bytes at 256*k + 32*i + 8*c: TILE_BIAS_F times the sum of the scales for the values 256*k.. (FP32)
static constexpr int WIDE_VALUES = 512*WIDE_N;
template <int V> static constexpr int WIDE_STEP = WIDE_VALUES + 1024/V*WIDE_N;

template <int V> static __host__ __device__ constexpr size_t wide_offsets(const int64_t nval) { return (size_t) (nval/64)*WIDE_STEP<V>; }
// of 64 columns, enough for both kinds
static __host__ __device__ constexpr size_t wide_stride(const int64_t nval) { return wide_offsets<32>(nval) + (size_t) (nval/256)*256; }

// The groups of 64 columns that have V = 64, the ones after them have V = 32
static constexpr int wide_full_groups(const int64_t ncols) { return (int) ((ncols + WIDE_COLS - 1)/WIDE_COLS/8*8); }

// The weights of these types have the values in another order, so the rows for them have it too
static constexpr int WIDE_ORDERS = 3;
static __host__ __device__ constexpr int wide_order(const ggml_type type) { return type == GGML_TYPE_IQ2_XS ? 1 : type == GGML_TYPE_IQ2_S ? 2 : 0; }

// Writes the rows of src1 to y, one set for each of the orders (bits). The sets are GGML_PAD(ggml_cuda_tiles_wide_size(src1), 128) bytes apart
void ggml_cuda_wide_convert(const ggml_tensor * src1, char * y, int orders, cudaStream_t stream);

// The rows for this matmul in the memory of the graph, or nullptr if it has none. Writes them if no other kernel does
const char * ggml_cuda_wide_rows(const ggml_tensor * mul_mat, cudaStream_t stream);

// graph_optimize: finds the matmuls that can share the rows. fuse: the kernel that computes src1 can write them
void ggml_cuda_wide_add_scratch(int device, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params, bool fuse);
// removes the links of an earlier split of the same graph
void ggml_cuda_wide_reset(ggml_tensor * node);
// the memory of the rows that the node reads or writes, or nullptr
void * ggml_cuda_wide_data(const ggml_tensor * node);

// computes a GLU that is needed only as these rows, returns false for all other nodes
bool ggml_cuda_wide_glu(ggml_backend_cuda_context & ctx, const ggml_tensor * node);
// the small ops from the result of an FFN or an attention to the input of the next one as one kernel, returns the number of nodes to skip
int ggml_cuda_try_fuse_wide_ends(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i);
