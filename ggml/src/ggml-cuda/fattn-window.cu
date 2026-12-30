#include "common-context.cuh"
#include "fattn-common.cuh"
#include "fattn-window.cuh"

#include <algorithm>

// A unit of work is a group of 16 tokens and one K/V head. All warps of a block use the same cells, each of them has 2 tokens, so 32 columns of Q.
// The blocks share the units evenly, so there is at most one border of two blocks inside a unit. The two parts of such a unit wait in the memory of the result, flash_attn_window_combine adds them.
// The 32 data bytes of a Q8_0 block stay at their place modulo 32 of the row, so nothing has to be shifted: byte q of block i of a row is at (q + 2*i + 2) % 32.
// The bytes of Q get the same order, and the sums are put in order at the end.
struct fattn_window {
    static constexpr int W      = 8;
    static constexpr int C      = 2;         // tokens of a warp
    static constexpr int T      = W*C;
    static constexpr int NCOL   = 16*T;      // columns of a unit
    static constexpr int NIT    = 32;        // cells per iteration: a warp loads 4 rows of K and 4 rows of V
    static constexpr int NG     = NIT/8;     // steps of 8 cells
    static constexpr int CELL   = 272;       // bytes of a row of K or V, it has both heads
    static constexpr int KROW   = 144;       // 128 bytes for the values of a cell, 16 bytes for scales
    static constexpr int VROW   = 256;
    static constexpr int KBUF   = NIT*KROW;
    static constexpr int BUF    = KBUF + NIT*VROW;
    static constexpr int QROW   = 144;       // a column of Q while the unit starts
    static constexpr int LIST   = 2*BUF;     // the iterations that have visible cells, a byte for each
    static constexpr int MAX_IT = 256;
    static constexpr int SHARED = LIST + MAX_IT;
    static constexpr int NFLUSH = 1024/NIT;  // iterations until the FP16 sums move. The weights are below 1, so values of V up to 64 cannot overflow
    static constexpr int NMOVE  = 32;        // FP16 pairs that move at a time
    static constexpr int SHIFT  = 8;         // the moved sums have a factor of 2^-8
    static_assert(16*W*QROW <= LIST, "bad shape");
};

// addr is an offset in shared memory: without .shared it would be taken as a generic address
static __device__ __forceinline__ void faw_ldsm(uint32_t (&x)[4], const uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(x[0]), "=r"(x[1]), "=r"(x[2]), "=r"(x[3]) : "r"(addr));
}

static __device__ __forceinline__ void faw_ldsm_t(uint32_t (&x)[4], const uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(x[0]), "=r"(x[1]), "=r"(x[2]), "=r"(x[3]) : "r"(addr));
}

static __device__ __forceinline__ uint32_t faw_h2u(const half2 x) { return *((const uint32_t *) &x); }
static __device__ __forceinline__ half2    faw_u2h(const uint32_t x) { return *((const half2 *) &x); }

// the FP16 number in the upper half of x with a factor of 2^-112, -inf becomes -65536*2^-112
static __device__ __forceinline__ float faw_upper(const uint32_t x) { return __int_as_float((int(x) >> 3) & 0x8FFFE000); }

// the first of the two values of a block (0 to 31) that word l of a lane has
static __device__ __forceinline__ int faw_value(const int l, const int lane, const int block) { return (8*l + 2*lane - 2*block - 2) & 31; }

static __global__ void flash_attn_window(
        const float * __restrict__ Q, const char * __restrict__ K, const char * __restrict__ V, const uint16_t * __restrict__ mask,
        float * __restrict__ dst, float2 * __restrict__ meta,
        const float scale, const int n_kv, const int nt, const int n_units, const int stride_Q1, const int stride_Q2, const int stride_mask) {
#ifdef TURING_MMA_AVAILABLE
    using P = fattn_window;
    constexpr int C = P::C, NIT = P::NIT, NG = P::NG, KROW = P::KROW, VROW = P::VROW, KBUF = P::KBUF, BUF = P::BUF;
    extern __shared__ __align__(16) char smem[];
    const uint32_t smem32 = __cvta_generic_to_shared(smem);

    const int t = threadIdx.x;
    const int w = threadIdx.y;

    for (int unit = blockIdx.x*n_units/gridDim.x; unit*gridDim.x < (blockIdx.x + 1)*n_units; ++unit) {
        const int h  = unit % 2;
        const int j0 = unit/2*P::T + w*C;
        const uint16_t * masks[C];
#pragma unroll
        for (int c = 0; c < C; ++c) {
            masks[c] = mask + int64_t(min(j0 + c, nt - 1))*stride_mask;
        }

        // the iterations with cells that a token of the block sees
        int n_it = n_kv/NIT;
        if (mask) {
#pragma unroll 1
            for (int i = 0; i < n_kv; i += 256) {
                uint32_t seen = 0;
                if (i + 8*t < n_kv) {
#pragma unroll
                    for (int c = 0; c < C; ++c) {
                        const uint4 m = *((const uint4 *) (masks[c] + i + 8*t));
                        seen |= (m.x ^ 0xFC00FC00) | (m.y ^ 0xFC00FC00) | (m.z ^ 0xFC00FC00) | (m.w ^ 0xFC00FC00);
                    }
                }
                const uint32_t bits = __ballot_sync(0xFFFFFFFF, seen != 0); // 4 bits for each iteration
                if (t == 0) {
                    *((uint32_t *) (smem + i/8 + 4*w)) = bits;
                }
            }
            __syncthreads();
            n_it = 0;
#pragma unroll 1
            for (int i = 0; i < n_kv; i += 256) {
                uint32_t bits = 0;
#pragma unroll
                for (int l = 0; l < P::W; ++l) {
                    bits |= *((const uint32_t *) (smem + i/8 + 4*l));
                }
#pragma unroll 1
                for (int l = 0; l < 8; ++l) {
                    if ((bits >> 4*l) & 15) {
                        if (t == 0 && w == 0) {
                            *((uint8_t *) (smem + P::LIST + n_it)) = i/NIT + l;
                        }
                        ++n_it;
                    }
                }
            }
            __syncthreads();
        }
        const auto first_cell = [&](const int it) { return NIT*(mask ? int(*((const uint8_t *) (smem + P::LIST + it))) : it); };

        // the part of this block, in 1/gridDim.x of the unit
        const int  x0  = blockIdx.x*n_units - unit*gridDim.x;
        const int  x1  = x0 + n_units;
        const int  i0  = x0 > 0 ? n_it*x0/gridDim.x : 0;
        const int  i1  = x1 < gridDim.x ? n_it*x1/gridDim.x : n_it;
        const bool cut = x0 > 0 || x1 < gridDim.x;

        // Q as INT8, each column with its own scale
        uint32_t q8[C][2][2][4]; // token, half of its 16 columns, word of a block, block
        float    qs[C][2] = {};
        {
            const int b   = t/8;
            const int o_0 = 32*b + 2*((2*(t % 8) + 0 + 4*h + b + 1) % 16);
            const int o_1 = 32*b + 2*((2*(t % 8) + 1 + 4*h + b + 1) % 16);
#pragma unroll 1
            for (int c = 0; c < C; ++c) {
                const float * src = Q + 16*h*stride_Q2 + min(j0 + c, nt - 1)*stride_Q1 + 4*t;
#pragma unroll 4
                for (int x = 0; x < 16; ++x) {
                    const float4 v = *((const float4 *) (src + x*stride_Q2));
                    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
                    for (int offset = 16; offset > 0; offset /= 2) {
                        amax = fmaxf(amax, ggml_cuda_shfl_xor(amax, offset, WARP_SIZE));
                    }
                    const float mul = amax > 0.0f ? 127.0f/amax : 0.0f;
                    const auto  i8  = [&](const float y) { return uint32_t(__float2int_rn(mul*y)) & 0xFF; };
                    char * row = smem + (16*w + x)*P::QROW;
                    *((uint16_t *) (row + o_0)) = i8(v.x) | (i8(v.y) << 8);
                    *((uint16_t *) (row + o_1)) = i8(v.z) | (i8(v.w) << 8);
                    // the scales of K are used with a factor of 2^-112. Base 2 for the softmax.
                    const float col_scale = amax*scale*(float(M_LOG2E)*5.192296858534828e33f/127.0f);
                    qs[c][0] = x == t/4     ? col_scale : qs[c][0];
                    qs[c][1] = x == t/4 + 8 ? col_scale : qs[c][1];
                }
                __syncthreads();
#pragma unroll
                for (int half = 0; half < 2; ++half) {
#pragma unroll
                    for (int o = 0; o < 2; ++o) {
                        uint32_t y[4];
                        faw_ldsm(y, smem32 + (16*w + 8*half + t % 8)*P::QROW + 32*(t/8) + 16*o);
#pragma unroll
                        for (int l = 0; l < 4; ++l) {
                            q8[c][half][o][l] = y[l];
                        }
                    }
                }
                __syncthreads();
            }
        }

        // loads and stores of K and V: threads 0 to 15 have K, the others V. A thread has block b of cell r of an iteration
        const bool     is_v = t >= 16;
        const int      b    = t % 4;
        const int      r    = 4*w + (t/4) % 4;
        const int      ui   = 4*h + b;                                              // block of the row
        const uint32_t m0   = (0 > ui ? 0x0000FFFF : 0) | (1 > ui ? 0xFFFF0000 : 0); // these bytes come from the first 16-byte word, the others from the third
        const uint32_t m1   = (2 > ui ? 0x0000FFFF : 0) | (3 > ui ? 0xFFFF0000 : 0);
        const uint32_t m2   = (4 > ui ? 0x0000FFFF : 0) | (5 > ui ? 0xFFFF0000 : 0);
        const uint32_t m3   = (6 > ui ? 0x0000FFFF : 0) | (7 > ui ? 0xFFFF0000 : 0);
        const uint32_t selh = ui % 2 ? 0x4432 : 0x4410;
        const int      o_k   = r*KROW + 32*b;
        const int      o_pad = (r & ~1)*KROW + 128 + 4*b + 2*(r % 2);
        // V: word l of block b is at 16*((4*l + b) ^ z) of its row, z depends on the row: the 8 rows of a matrix must be in different banks, else a load takes 8 times as long.
        // The bits of the row are in reverse order in z, so the 8 threads of a store use different banks too
        const auto place = [](const int row) { return ((row & 1) << 2) | (row & 2) | ((row >> 2) & 1); };
        const int  z_s   = place(r);
        const int  o_v   = KBUF + r*VROW + 16*(b ^ (z_s & 3));
        const int  o_v2[2] = { o_v + 64*(z_s >> 2), o_v - 64*(z_s >> 2) };
        const char * kv  = (is_v ? V : K) + (r*P::CELL + 32*ui);

        // constants that the compiler does not know: it would load them again and again
        const uint32_t zero = uint32_t(n_kv) >> 30;

        uint4 words[3];
        const auto load = [&](const int it) {
            const char * src = kv + first_cell(it)*P::CELL;
#pragma unroll
            for (int l = 0; l < 3; ++l) {
                words[l] = ((const uint4 *) src)[l];
            }
        };
        const auto store = [&](const int buf) {
            const uint4 x0 = words[0];
            const uint4 x1 = words[1];
            const uint4 x2 = words[2];
            const uint32_t x[8] = { (x0.x & m0) | (x2.x & ~m0), (x0.y & m1) | (x2.y & ~m1), (x0.z & m2) | (x2.z & ~m2), (x0.w & m3) | (x2.w & ~m3), x1.x, x1.y, x1.z, x1.w };
            const uint32_t d32 = ui & 4 ? (ui & 2 ? x0.w : x0.z) : (ui & 2 ? x0.y : x0.x);
            const uint32_t d16 = __byte_perm(d32, 0, selh);
            if (!is_v) {
                *((uint4 *) (smem + buf*BUF + o_k +  0)) = make_uint4(x[0], x[1], x[2], x[3]);
                *((uint4 *) (smem + buf*BUF + o_k + 16)) = make_uint4(x[4], x[5], x[6], x[7]);
                *((uint16_t *) (smem + buf*BUF + o_pad)) = d16;
            } else {
                // 8 bits in the mantissa of 1536.0
                const half2 d    = faw_u2h(__byte_perm(d16, 0, 0x1010));
                const half2 bias = make_half2(-1664.0f, -1664.0f);
                uint32_t y[16];
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const uint32_t u = x[l] ^ (0x80808080 + zero);
                    y[2*l + 0] = faw_h2u(__hmul2(__hadd2(faw_u2h(__byte_perm(u, 0x66, 0x4140)), bias), d));
                    y[2*l + 1] = faw_h2u(__hmul2(__hadd2(faw_u2h(__byte_perm(u, 0x66, 0x4342)), bias), d));
                }
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    *((uint4 *) (smem + buf*BUF + o_v2[l % 2] + 64*l)) = make_uint4(y[4*l + 0], y[4*l + 1], y[4*l + 2], y[4*l + 3]);
                }
            }
        };

        uint32_t acc[C][4][4][2]; // token, word of the data of a block, block, half of the columns: half2 for two values
#pragma unroll
        for (int l = 0; l < C*32; ++l) {
            (&acc[0][0][0][0])[l] = 0;
        }
        volatile uint32_t sums[C*32];
        float nref_sums[C][2];
        bool  has_sums = false;
        constexpr float shift = 1.0f/(1 << P::SHIFT);

        float    nref[C][2], sum[C][2]; // -reference of the scores in base 2, sum of the weights
        uint32_t a[C][2];               // weights of 8 cells
        bool     fresh[C];              // the token has seen no cell yet, so it has no reference
        // The factor for moved sums. nref can only have become larger if the token was fresh at the last move: then its sums are 0, and a factor of inf would make them NaN
        const auto factor = [&](const int l) { return exp2f(fminf(nref[l/2][l % 2] - nref_sums[l/2][l % 2], 0.0f)); };
#pragma unroll
        for (int l = 0; l < 2*C; ++l) {
            (&nref[0][0])[l] = 0.0f;
            (&sum[0][0])[l]  = 0.0f;
            (&a[0][0])[l]    = 0;
            fresh[l/2]       = true;
        }
        uint32_t v[4][4]; // word, block: half2 for two cells
#pragma unroll
        for (int l = 0; l < 16; ++l) {
            (&v[0][0])[l] = 0;
        }

        // 1.5*2^23 as FP32: an integer added to it is added to the number. Two of them, for a pair of registers.
        const int start0 = 0x4B400000 + int(uint32_t(n_kv) >> 31);
        const int start1 = 0x4B400000 + int(zero);

        const int      z_l = place(t % 8);
        const uint32_t a_v = smem32 + KBUF + (t % 8)*VROW + 16*((t/8) ^ (z_l & 3));
        const uint32_t a_v2[2] = { a_v + 64*(z_l >> 2), a_v - 64*(z_l >> 2) };
        const auto load_v = [&](const uint32_t o) {
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                faw_ldsm_t(v[l], a_v2[l % 2] + o + 64*l);
            }
        };
        const auto product_v = [&](const int l) {
#pragma unroll
            for (int m = 0; m < 4; ++m) {
#pragma unroll
                for (int c = 0; c < C; ++c) {
                    asm("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0, %1}, {%2, %3}, {%4}, {%0, %1};"
                        : "+r"(acc[c][l][m][0]), "+r"(acc[c][l][m][1]) : "r"(a[c][0]), "r"(a[c][1]), "r"(v[l][m]));
                }
            }
        };
        const uint32_t a_k = smem32 + (t % 8)*KROW + 16*(t/8);
        const int      a_s = 2*(t % 4)*KROW + 128;

        // the mask of two cells for each token, loaded a step before its use
        uint32_t next_mask[C] = {};
        const auto load_mask = [&](const int cell) {
            if (mask) {
#pragma unroll
                for (int c = 0; c < C; ++c) {
                    next_mask[c] = *((const uint32_t *) (masks[c] + cell + 2*(t % 4)));
                }
            }
        };

        if (i0 < i1) {
            load_mask(first_cell(i0));
            load(i0);
            store(0);
            load(min(i0 + 1, i1 - 1));
        }
        __syncthreads();

        // the loop over the cells must stay small: a quarter of an SM has an instruction cache of 16 KB
        for (int it = i0; it < i1; ++it) {
            const int buf = (it - i0) & 1;
            store(buf ^ 1);
            load(min(it + 2, i1 - 1));
            const int cell = first_cell(it);

#pragma unroll 1
            for (int gr = 0; gr < NG; ++gr) {
                uint32_t k8[2][4];
                faw_ldsm(k8[0], a_k + buf*BUF + gr*8*KROW);
                faw_ldsm(k8[1], a_k + buf*BUF + gr*8*KROW + 64);
                const uint4 s = *((const uint4 *) (smem + a_s + buf*BUF + gr*8*KROW));
                float hidden[C][2];
#pragma unroll
                for (int c = 0; c < C; ++c) {
                    hidden[c][0] = faw_upper(next_mask[c] << 16);
                    hidden[c][1] = faw_upper(next_mask[c]);
                }
                load_mask(gr + 1 < NG ? cell + 8*(gr + 1) : first_cell(min(it + 1, i1 - 1)));
                // the V product of 8 cells comes one step after their K product
                product_v(0);
                product_v(1);
                const uint32_t ss[4] = { s.x, s.y, s.z, s.w };
                float d[4][2];
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    d[m][0] = faw_upper(ss[m] << 16);
                    d[m][1] = faw_upper(ss[m]);
                }
                const float off[2] = { (d[0][0] + d[1][0] + d[2][0] + d[3][0])*-12582912.0f, (d[0][1] + d[1][1] + d[2][1] + d[3][1])*-12582912.0f };

                float x[C][2][2];
#pragma unroll
                for (int l = 0; l < 4*C; ++l) {
                    (&x[0][0][0])[l] = off[l % 2];
                }
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    const uint32_t k0 = k8[m/2][2*(m % 2) + 0];
                    const uint32_t k1 = k8[m/2][2*(m % 2) + 1];
                    int y[C][2][2];
#pragma unroll
                    for (int l = 0; l < 2*C; ++l) {
                        asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%4, %5};"
                            : "=r"(y[l/2][l % 2][0]), "=r"(y[l/2][l % 2][1]) : "r"(q8[l/2][l % 2][0][m]), "r"(k0), "r"(start0), "r"(start1));
                    }
#pragma unroll
                    for (int l = 0; l < 2*C; ++l) {
                        asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};"
                            : "+r"(y[l/2][l % 2][0]), "+r"(y[l/2][l % 2][1]) : "r"(q8[l/2][l % 2][1][m]), "r"(k1));
                    }
#pragma unroll
                    for (int l = 0; l < 4*C; ++l) {
                        (&x[0][0][0])[l] += d[m][l % 2]*__int_as_float((&y[0][0][0])[l]);
                    }
                }
                // a sign bit is 0: a score is over the reference
                uint32_t neg = 0x80000000;
#pragma unroll
                for (int l = 0; l < 4*C; ++l) {
                    float & u = (&x[0][0][0])[l];
                    u = u*qs[l/4][(l/2) % 2] + nref[l/4][(l/2) % 2];
                    u += hidden[l/4][l % 2]*(float(M_LOG2E)*5.192296858534828e33f);
                    neg &= __float_as_uint(u);
                }

                if (__any_sync(0xFFFFFFFF, neg == 0 || fresh[0] || fresh[1])) {
#pragma unroll
                    for (int c = 0; c < C; ++c) {
                        bool seen = false;
#pragma unroll
                        for (int half = 0; half < 2; ++half) {
                            float (&u)[2] = x[c][half];
                            // new reference with room for weights 8 times as large
                            float m = fmaxf(u[0], u[1]);
                            m = fmaxf(m, ggml_cuda_shfl_xor(m, 1, WARP_SIZE));
                            m = fmaxf(m, ggml_cuda_shfl_xor(m, 2, WARP_SIZE));
                            const bool visible = m > -5e4f;
                            const float add = (m >= 0.0f || fresh[c]) && visible ? -(ceilf(m) + 3.0f) : 0.0f;
                            const float f   = fresh[c] ? 0.0f : exp2f(add);
                            seen = visible;
                            nref[c][half] += add;
                            u[0] += add;
                            u[1] += add;
                            sum[c][half] *= f;
                            const half2 f2 = make_half2(f, f);
#pragma unroll
                            for (int l = 0; l < 16; ++l) {
                                uint32_t & z = acc[c][l/4][l % 4][half];
                                z = faw_h2u(__hmul2(faw_u2h(z), f2));
                            }
                            a[c][half] = faw_h2u(__hmul2(faw_u2h(a[c][half]), f2));
                        }
                        fresh[c] = fresh[c] && !__any_sync(0xFFFFFFFF, seen);
                    }
                }

                uint32_t an[C][2];
#pragma unroll
                for (int l = 0; l < 2*C; ++l) {
                    float p0, p1;
                    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(p0) : "f"(x[l/2][l % 2][0]));
                    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(p1) : "f"(x[l/2][l % 2][1]));
                    sum[l/2][l % 2] += p0;
                    sum[l/2][l % 2] += p1;
                    an[l/2][l % 2] = faw_h2u(make_half2(p0, p1));
                }
                product_v(2);
                product_v(3);
#pragma unroll
                for (int l = 0; l < 2*C; ++l) {
                    a[l/2][l % 2] = an[l/2][l % 2];
                }
                load_v(buf*BUF + gr*8*VROW);
            }

            if ((it - i0) % P::NFLUSH == P::NFLUSH - 1) {
                half2 f2[2*C];
#pragma unroll
                for (int l = 0; l < 2*C; ++l) {
                    const float f = has_sums ? factor(l) : 0.0f;
                    f2[l] = make_half2(f, f);
                    nref_sums[l/2][l % 2] = nref[l/2][l % 2];
                }
#pragma unroll
                for (int l0 = 0; l0 < C*32; l0 += P::NMOVE) {
                    // all reads before the first use, each of them takes hundreds of clocks
                    uint32_t s[P::NMOVE];
#pragma unroll
                    for (int l = 0; l < P::NMOVE; ++l) {
                        s[l] = 0;
                    }
                    if (has_sums) {
#pragma unroll
                        for (int l = 0; l < P::NMOVE; ++l) {
                            s[l] = sums[l0 + l];
                        }
                    }
#pragma unroll
                    for (int l = 0; l < P::NMOVE; ++l) {
                        const int m = l0 + l;
                        uint32_t & z = acc[m/32][(m/8) % 4][(m/2) % 4][m % 2];
                        s[l] = faw_h2u(__hfma2(faw_u2h(s[l]), f2[2*(m/32) + m % 2], __hmul2(faw_u2h(z), make_half2(shift, shift))));
                        z = 0;
                    }
#pragma unroll
                    for (int l = 0; l < P::NMOVE; ++l) {
                        sums[l0 + l] = s[l];
                    }
                }
                has_sums = true;
            }
            __syncthreads();
        }

#pragma unroll
        for (int l = 0; l < 4; ++l) {
            product_v(l);
        }
        if (has_sums) {
            half2 f2[2*C];
#pragma unroll
            for (int l = 0; l < 2*C; ++l) {
                const float f = factor(l);
                f2[l] = make_half2(f, f);
            }
            uint32_t s[C*32];
#pragma unroll
            for (int l = 0; l < C*32; ++l) {
                s[l] = sums[l];
            }
#pragma unroll
            for (int l = 0; l < C*32; ++l) {
                uint32_t & z = acc[l/32][(l/8) % 4][(l/2) % 4][l % 2];
                z = faw_h2u(__hfma2(faw_u2h(s[l]), f2[2*(l/32) + l % 2], __hmul2(faw_u2h(z), make_half2(shift, shift))));
            }
        }

#pragma unroll
        for (int c = 0; c < C; ++c) {
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                float total = sum[c][half];
                total += ggml_cuda_shfl_xor(total, 1, WARP_SIZE);
                total += ggml_cuda_shfl_xor(total, 2, WARP_SIZE);
                total *= has_sums ? shift : 1.0f;
                if (j0 + c >= nt) {
                    continue;
                }
                float * out = dst + (int64_t(j0 + c)*32 + 16*h + 8*half + t/4)*128;
                if (cut) {
                    const int part = x0 > 0;
                    if (t % 4 == 0) {
                        meta[2*(unit*P::NCOL + (w*C + c)*16 + 8*half + t/4) + part] = make_float2((has_sums ? P::SHIFT : 0) - nref[c][half], total);
                    }
#pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        ((uint4 *) out)[16*part + 4*m + t % 4] = make_uint4(acc[c][0][m][half], acc[c][1][m][half], acc[c][2][m][half], acc[c][3][m][half]);
                    }
                } else {
                    const float mul = total > 0.0f ? 1.0f/total : 0.0f;
#pragma unroll
                    for (int l = 0; l < 16; ++l) {
                        const float2 y = __half22float2(faw_u2h(acc[c][l/4][l % 4][half]));
                        *((float2 *) (out + 32*(l % 4) + faw_value(l/4, t % 4, 4*h + l % 4))) = make_float2(mul*y.x, mul*y.y);
                    }
                }
            }
        }
        __syncthreads(); // the next unit uses the shared memory again
    }
#else
    GGML_UNUSED_VARS(Q, K, V, mask, dst, meta, scale, n_kv, nt, n_units, stride_Q1, stride_Q2, stride_mask);
    NO_DEVICE_CODE;
#endif // TURING_MMA_AVAILABLE
}

// adds the two parts of the unit that has the end of block blockIdx.x of the other kernel, two columns for each warp
static __global__ void flash_attn_window_combine(float * dst, const float2 * meta, const int nt, const int n_units, const int n_blocks) {
    using P = fattn_window;
    const int end  = (blockIdx.x + 1)*n_units;
    const int unit = end/n_blocks;
    const int col  = 2*(blockIdx.y*blockDim.y + threadIdx.y) + threadIdx.x/16;
    const int n    = threadIdx.x % 16;
    const int j    = unit/2*P::T + col/16;
    if (end % n_blocks == 0 || j >= nt) {
        return;
    }
    const float2 m0  = meta[2*(unit*P::NCOL + col) + 0];
    const float2 m1  = meta[2*(unit*P::NCOL + col) + 1];
    const float  ref = fmaxf(m0.y > 0.0f ? m0.x : -FLT_MAX, m1.y > 0.0f ? m1.x : -FLT_MAX);
    float f0 = m0.y > 0.0f ? exp2f(m0.x - ref) : 0.0f;
    float f1 = m1.y > 0.0f ? exp2f(m1.x - ref) : 0.0f;
    const float total = f0*m0.y + f1*m1.y;
    f0 = total > 0.0f ? f0/total : 0.0f;
    f1 = total > 0.0f ? f1/total : 0.0f;

    float * out = dst + (int64_t(j)*32 + 16*(unit % 2) + col % 16)*128;
    const uint4 v0 = ((const uint4 *) out)[n];
    const uint4 v1 = ((const uint4 *) out)[n + 16];
    const uint32_t x0[4] = { v0.x, v0.y, v0.z, v0.w };
    const uint32_t x1[4] = { v1.x, v1.y, v1.z, v1.w };
    float2 y[4];
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const float2 a = __half22float2(faw_u2h(x0[l]));
        const float2 b = __half22float2(faw_u2h(x1[l]));
        y[l] = make_float2(f0*a.x + f1*b.x, f0*a.y + f1*b.y);
    }
    __syncthreads(); // the result takes the place of the parts
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        *((float2 *) (out + 32*(n/4) + faw_value(l, n % 4, 4*(unit % 2) + n/4))) = y[l];
    }
}

bool ggml_cuda_flash_attn_ext_window_supported(const int device, const ggml_tensor * dst) {
    static const int64_t min_tokens = getenv("TIGWELD_FATTN_WINDOW") ? atoll(getenv("TIGWELD_FATTN_WINDOW")) : 0;
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const int cc = ggml_cuda_info().devices[device].cc;
    if (min_tokens <= 0 || Q->ne[1] < min_tokens || !GGML_CUDA_CC_IS_NVIDIA(cc) || !turing_mma_available(cc) || ggml_cuda_highest_compiled_arch(cc) != GGML_CUDA_CC_TURING) {
        return false;
    }
    const auto both_heads_in_a_row = [](const ggml_tensor * t) {
        return t->type == GGML_TYPE_Q8_0 && t->ne[0] == 128 && t->ne[2] == 2 && t->ne[3] == 1 && t->nb[1] == fattn_window::CELL && t->nb[2] == fattn_window::CELL/2 && t->view_offs % 16 == 0;
    };
    return Q->ne[0] == 128 && Q->ne[2] == 32 && Q->ne[3] == 1 && both_heads_in_a_row(K) && both_heads_in_a_row(V) && K->ne[1] % fattn_window::NIT == 0 && K->ne[1] <= fattn_window::NIT*fattn_window::MAX_IT &&
        (!mask || (mask->type == GGML_TYPE_F16 && mask->ne[2] == 1 && mask->ne[3] == 1 && mask->nb[1] % 16 == 0 && mask->view_offs % 16 == 0)) &&
        !dst->src[4] && !dst->src[5] && !dst->src[6] && ggml_get_op_params_f32(dst, 1) == 0.0f && ggml_get_op_params_f32(dst, 2) == 0.0f;
}

void ggml_cuda_flash_attn_ext_window(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    using P = fattn_window;
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    cudaStream_t stream = ctx.stream();
    const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    static int per_sm[GGML_CUDA_MAX_DEVICES] = {};
    if (per_sm[ctx.device] == 0) {
        CUDA_CHECK(cudaFuncSetAttribute(flash_attn_window, cudaFuncAttributeMaxDynamicSharedMemorySize, P::SHARED));
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm[ctx.device], flash_attn_window, 32*P::W, P::SHARED));
        GGML_ASSERT(per_sm[ctx.device] > 0);
    }
    const int nt       = Q->ne[1];
    const int n_units  = 2*((nt + P::T - 1)/P::T);
    const int n_blocks = std::min(nsm*per_sm[ctx.device], n_units);

    ggml_cuda_pool_alloc<float2> meta(ctx.pool(), size_t(n_units)*P::NCOL*2);

    float scale;
    memcpy(&scale, dst->op_params, sizeof(float));
    ggml_cuda_kernel_launch(flash_attn_window, ggml_cuda_kernel_launch_params(dim3(n_blocks, 1, 1), dim3(32, P::W, 1), P::SHARED, stream),
        (const float *) Q->data, (const char *) K->data, (const char *) V->data, mask ? (const uint16_t *) mask->data : nullptr, (float *) dst->data, meta.ptr,
        scale, int(K->ne[1]), nt, n_units, int(Q->nb[1]/sizeof(float)), int(Q->nb[2]/sizeof(float)), mask ? int(mask->nb[1]/sizeof(uint16_t)) : 0);
    if (n_units % n_blocks != 0) {
        constexpr int warps = 4;
        ggml_cuda_kernel_launch(flash_attn_window_combine, ggml_cuda_kernel_launch_params(dim3(n_blocks - 1, P::NCOL/(2*warps), 1), dim3(32, warps, 1), 0, stream),
            (float *) dst->data, (const float2 *) meta.ptr, nt, n_units, n_blocks);
    }
}
