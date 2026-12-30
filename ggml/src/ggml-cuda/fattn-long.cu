#include "common-context.cuh"
#include "fattn-common.cuh"
#include "fattn-long.cuh"

#include <algorithm>

// A block works on both K/V heads for the same cells, for a group of T tokens. A warp has one K/V head and C tokens, so 16*C columns of Q.
// The blocks of a group share its cells, each block has its own softmax reference, flash_attn_long_combine adds their parts.
// K stays in 4 bits in shared memory, V is FP16 there. The 16 data bytes of a Q4_0 block stay at their place modulo 16 of the row, so nothing has to be shifted:
// byte q of the data of block i of a row is at (q + 2*i + 2) % 16. The bytes of Q get the same order, and the sums are put in order at the end.
template<int T, int C>
struct fattn_long {
    static_assert(T % C == 0, "bad shape");
    static constexpr int WH     = T/C;      // warps per K/V head
    static constexpr int W      = 2*WH;
    static constexpr int NIT    = 4*W;      // cells per iteration: a warp loads 4 rows of K and 4 rows of V
    static constexpr int NG     = NIT/8;    // steps of 8 cells
    static constexpr int KROW   = 80;       // 64 bytes for the values of a cell and a head, 16 bytes for scales
    static constexpr int VROW   = 256;
    static constexpr int KHEAD  = NIT*KROW + 64; // the lanes of a store use other banks for each head
    static constexpr int VHEAD  = NIT*VROW;
    static constexpr int BUF    = 2*KHEAD + 2*VHEAD;
    static constexpr int QROW   = 144;      // a column of Q while the block starts
    static constexpr int SHARED = 2*T*16*QROW > 2*BUF ? 2*T*16*QROW : 2*BUF;
    static constexpr int NCOL   = 32*T;
    static constexpr int CELL   = 144;      // bytes of a row of K or V
    static constexpr int NFLUSH = 1024/NIT; // iterations until the FP16 sums move. The weights are below 1, so values of V up to 64 cannot overflow
    static constexpr int NMOVE  = 32;       // FP16 pairs that move at a time
    static constexpr int SHIFT  = 8;        // the moved sums have a factor of 2^-8
    static_assert(NIT % 8 == 0, "bad shape");
};

// addr is an offset in shared memory: without .shared it would be taken as a generic address
static __device__ __forceinline__ void fal_ldsm(uint32_t (&x)[4], const uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(x[0]), "=r"(x[1]), "=r"(x[2]), "=r"(x[3]) : "r"(addr));
}

static __device__ __forceinline__ void fal_ldsm_t(uint32_t (&x)[4], const uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(x[0]), "=r"(x[1]), "=r"(x[2]), "=r"(x[3]) : "r"(addr));
}

static __device__ __forceinline__ uint32_t fal_h2u(const half2 x) { return *((const uint32_t *) &x); }
static __device__ __forceinline__ half2    fal_u2h(const uint32_t x) { return *((const half2 *) &x); }

// blockIdx.x: part of the cells, blockIdx.y: group of T tokens (there is only one)
template<int T, int C>
static __global__ void flash_attn_long(
        const float * __restrict__ Q, const char * __restrict__ K, const char * __restrict__ V, const int32_t * __restrict__ lens,
        uint4 * __restrict__ tmp, float2 * __restrict__ meta,
        const float scale, const int n_kv, const int nt, const int stride_Q1, const int stride_Q2) {
#ifdef TURING_MMA_AVAILABLE
    using P = fattn_long<T, C>;
    constexpr int NIT = P::NIT, NG = P::NG, KROW = P::KROW, VROW = P::VROW, KHEAD = P::KHEAD, VHEAD = P::VHEAD, BUF = P::BUF;
    extern __shared__ __align__(16) char smem[];
    const uint32_t smem32 = __cvta_generic_to_shared(smem);

    const int t  = threadIdx.x;
    const int w  = threadIdx.y;
    const int h  = w/P::WH;
    const int jg = blockIdx.y*T;
    const int jw = (w % P::WH)*C;
    const int j0 = jg + jw;

    const int64_t blk = int64_t(blockIdx.y)*gridDim.x + blockIdx.x;
    tmp  += blk*P::NCOL*16;
    meta += int64_t(jg)*32*gridDim.x + blockIdx.x;

    int len_max = lens ? 0 : n_kv;
    if (lens) {
#pragma unroll 1
        for (int j = jg; j < min(jg + T, nt); ++j) {
            len_max = max(len_max, lens[j]);
        }
        len_max = min(len_max, n_kv);
    }
    int len[C];
    int len_min = n_kv;
#pragma unroll
    for (int c = 0; c < C; ++c) {
        len[c]  = lens ? min(lens[min(j0 + c, nt - 1)], n_kv) : n_kv;
        len_min = min(len_min, len[c]);
    }

    const int n_it = (len_max + NIT - 1)/NIT;
    const int i0 = int64_t(n_it)*blockIdx.x/gridDim.x;
    const int i1 = int64_t(n_it)*(blockIdx.x + 1)/gridDim.x;

    if (i0 == i1) {
#pragma unroll
        for (int c = 0; c < C; ++c) {
            const int col = (jw + c)*32 + 16*h;
            if (t < 16) {
                meta[(col + t)*gridDim.x] = make_float2(0.0f, 0.0f);
            }
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                tmp[col*16 + 8*t + l] = make_uint4(0, 0, 0, 0);
            }
        }
        return;
    }

    // Q as INT8, each column with its own scale
    uint32_t q8[C][2][2][4]; // group of 16 columns, half of it, dims 0-15 or 16-31 of a block, block
    float    qs[C][2] = {};
    {
        const int b = t/8;
        const int i = 4*h + b;
        const int o_q = 32*b + 16*((t/4) % 2);
        const int o_0 = o_q + 2*((2*(t % 4) + 0 + i + 1) % 8);
        const int o_1 = o_q + 2*((2*(t % 4) + 1 + i + 1) % 8);
#pragma unroll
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
                char * row = smem + ((w*C + c)*16 + x)*P::QROW;
                *((uint16_t *) (row + o_0)) = i8(v.x) | (i8(v.y) << 8);
                *((uint16_t *) (row + o_1)) = i8(v.z) | (i8(v.w) << 8);
                // the scales of K are used with a factor of 2^-112, its values with a factor of 16. Base 2 for the softmax.
                const float col_scale = amax*scale*(float(M_LOG2E)*5.192296858534828e33f/(127.0f*16.0f));
                qs[c][0] = x == t/4     ? col_scale : qs[c][0];
                qs[c][1] = x == t/4 + 8 ? col_scale : qs[c][1];
            }
        }
        __syncthreads();
#pragma unroll
        for (int c = 0; c < C; ++c) {
#pragma unroll
            for (int half = 0; half < 2; ++half) {
#pragma unroll
                for (int o = 0; o < 2; ++o) {
                    fal_ldsm(q8[c][half][o], smem32 + ((w*C + c)*16 + 8*half + t % 8)*P::QROW + 32*(t/8) + 16*o);
                }
            }
        }
        __syncthreads();
    }

    // loads and stores of K and V: thread = block i of the row and cell of the unit
    const int      ui   = t % 8;
    const uint32_t m0   = (0 > ui ? 0x0000FFFF : 0) | (1 > ui ? 0xFFFF0000 : 0); // bytes of the first 16-byte word
    const uint32_t m1   = (2 > ui ? 0x0000FFFF : 0) | (3 > ui ? 0xFFFF0000 : 0);
    const uint32_t m2   = (4 > ui ? 0x0000FFFF : 0) | (5 > ui ? 0xFFFF0000 : 0);
    const uint32_t m3   = (6 > ui ? 0x0000FFFF : 0) | (7 > ui ? 0xFFFF0000 : 0);
    const uint32_t selh = ui % 2 ? 0x4432 : 0x4410;
    const int o_k   = (ui/4)*KHEAD + (4*w + t/8)*KROW + 16*(ui % 4);
    const int o_pad = (ui/4)*KHEAD + (4*w + ((t/8) & 2))*KROW + 64 + 4*(ui % 4) + 2*((t/8) % 2);
    // V: word l of block b of a cell is at 16*((4*l + b) ^ z) of its row, z = row ^ 4*head: the 8 rows of a matrix must be in different banks, else a load takes 8 times as long
    const int zs    = ((4*w + t/8) % 8) ^ (ui & 4);
    const int o_v   = 2*KHEAD + (ui/4)*VHEAD + (4*w + t/8)*VROW + 16*((ui % 4) ^ (zs & 3));
    const int o_v2[2] = { o_v + 64*(zs >> 2), o_v - 64*(zs >> 2) };
    K += 16*ui;
    V += 16*ui;

    // constants that the compiler does not know: it would load them again and again
    const uint32_t zero   = uint32_t(n_it) >> 30;
    const uint32_t c_high = 0xF0F0F0F0 + zero;
    const uint32_t c_mant = 0x03C003C0 + zero;

    uint4 words[2][2];
    const auto load = [&](const int it) {
        const int64_t o = int64_t(min(it*NIT + 4*w + t/8, n_kv - 1))*P::CELL; // the last iteration can have cells after the end, they are not visible
        words[0][0] = ((const uint4 *) (K + o))[0];
        words[0][1] = ((const uint4 *) (K + o))[1];
        words[1][0] = ((const uint4 *) (V + o))[0];
        words[1][1] = ((const uint4 *) (V + o))[1];
    };
    const auto store = [&](const int buf) {
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const uint4 a = words[u][0];
            const uint4 b = words[u][1];
            const uint32_t x[4] = { (a.x & m0) | (b.x & ~m0), (a.y & m1) | (b.y & ~m1), (a.z & m2) | (b.z & ~m2), (a.w & m3) | (b.w & ~m3) };
            const uint32_t d32 = ui & 4 ? (ui & 2 ? a.w : a.z) : (ui & 2 ? a.y : a.x);
            const uint32_t d16 = __byte_perm(d32, 0, selh);
            if (u == 0) {
                *((uint4 *) (smem + buf*BUF + o_k)) = make_uint4(x[0], x[1], x[2], x[3]);
                *((uint16_t *) (smem + buf*BUF + o_pad)) = d16;
            } else {
                // 4 bits in the mantissa of 16.0, one matrix row of 8 values for each word
                const half2 d = fal_u2h(__byte_perm(d16, 0, 0x1010));
                const half2 m = __hmul2(d, make_half2(-24.0f, -24.0f));
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const half2 y0 = __hfma2(fal_u2h(((x[l] << 6) & c_mant) | 0x4C004C00), d, m);
                    const half2 y1 = __hfma2(fal_u2h(((x[l] >> 2) & c_mant) | 0x4C004C00), d, m);
                    const half2 y2 = __hfma2(fal_u2h(((x[l] << 2) & c_mant) | 0x4C004C00), d, m);
                    const half2 y3 = __hfma2(fal_u2h(((x[l] >> 6) & c_mant) | 0x4C004C00), d, m);
                    *((uint4 *) (smem + buf*BUF + o_v2[l % 2] + 64*l)) = make_uint4(fal_h2u(y0), fal_h2u(y1), fal_h2u(y2), fal_h2u(y3));
                }
            }
        }
    };

    uint32_t acc[C][4][4][2]; // group, word of the data of a block, block, half of the group: half2 for two values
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
#pragma unroll
    for (int l = 0; l < 2*C; ++l) {
        (&nref[0][0])[l] = 0.0f;
        (&sum[0][0])[l]  = 0.0f;
        (&a[0][0])[l]    = 0;
    }
    uint32_t v[4][4]; // word, block: half2 for two cells
#pragma unroll
    for (int l = 0; l < 16; ++l) {
        (&v[0][0])[l] = 0;
    }

    // 1.5*2^23 as FP32: an integer added to it is added to the number. Two of them, for a pair of registers.
    const int start0 = 0x4B400000 + int(uint32_t(n_it) >> 31);
    const int start1 = 0x4B400000 + int(zero);

    const int      zl  = (t % 8) ^ (4*h);
    const uint32_t a_v = smem32 + 2*KHEAD + h*VHEAD + (t % 8)*VROW + 16*((t/8) ^ (zl & 3));
    const uint32_t a_v2[2] = { a_v + 64*(zl >> 2), a_v - 64*(zl >> 2) };
    const auto load_v = [&](const uint32_t o) {
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            fal_ldsm_t(v[b], a_v2[b % 2] + o + 64*b);
        }
    };
    const auto product_v = [&](const int b) {
#pragma unroll
        for (int l = 0; l < 4; ++l) {
#pragma unroll
            for (int c = 0; c < C; ++c) {
                asm("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0, %1}, {%2, %3}, {%4}, {%0, %1};"
                    : "+r"(acc[c][b][l][0]), "+r"(acc[c][b][l][1]) : "r"(a[c][0]), "r"(a[c][1]), "r"(v[b][l]));
            }
        }
    };
    const uint32_t a_k = smem32 + h*KHEAD + (t % 8)*KROW + 16*(t/8);
    const int      a_s = h*KHEAD + 2*(t % 4)*KROW + 64;

    // cells after the first 8 of the block that all tokens of the warp see
    const uint32_t n_fast = max(0, len_min - 7 - (i0*NIT + 8));

    load(i0);
    store(0);
    load(min(i0 + 1, i1 - 1));
    __syncthreads();

    // the loop over the cells must stay small: a quarter of an SM has an instruction cache of 16 KB
    for (int it = i0; it < i1; ++it) {
        const int buf = (it - i0) & 1;
        store(buf ^ 1);
        load(min(it + 2, i1 - 1));

#pragma unroll 1
        for (int gr = 0; gr < NG; ++gr) {
            uint32_t k[4];
            fal_ldsm(k, a_k + buf*BUF + gr*8*KROW);
            const uint4 s = *((const uint4 *) (smem + a_s + buf*BUF + gr*8*KROW));
            // the V product of 8 cells comes one step after their K product
            product_v(0);
            product_v(1);
            const uint32_t ss[4] = { s.x, s.y, s.z, s.w };
            float d[4][2];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                d[b][0] = __int_as_float((int(ss[b] << 16) >> 3) & 0x8FFFE000);
                d[b][1] = __int_as_float((int(ss[b])       >> 3) & 0x8FFFE000);
            }
            const float off[2] = { (d[0][0] + d[1][0] + d[2][0] + d[3][0])*-12582912.0f, (d[0][1] + d[1][1] + d[2][1] + d[3][1])*-12582912.0f };

            float x[C][2][2];
#pragma unroll
            for (int l = 0; l < 4*C; ++l) {
                (&x[0][0][0])[l] = off[l % 2];
            }
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint32_t k0 = ((k[b] << 4) ^ 0x80808080) & c_high;
                const uint32_t k1 = ( k[b]       ^ 0x80808080) & c_high;
                int y[C][2][2];
#pragma unroll
                for (int l = 0; l < 2*C; ++l) {
                    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%4, %5};"
                        : "=r"(y[l/2][l % 2][0]), "=r"(y[l/2][l % 2][1]) : "r"(q8[l/2][l % 2][0][b]), "r"(k0), "r"(start0), "r"(start1));
                }
#pragma unroll
                for (int l = 0; l < 2*C; ++l) {
                    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};"
                        : "+r"(y[l/2][l % 2][0]), "+r"(y[l/2][l % 2][1]) : "r"(q8[l/2][l % 2][1][b]), "r"(k1));
                }
#pragma unroll
                for (int l = 0; l < 4*C; ++l) {
                    (&x[0][0][0])[l] += d[b][l % 2]*__int_as_float((&y[0][0][0])[l]);
                }
            }
            // a sign bit is 0: a score is over the reference
            uint32_t neg = 0x80000000;
#pragma unroll
            for (int l = 0; l < 4*C; ++l) {
                float & u = (&x[0][0][0])[l];
                u = u*qs[l/4][(l/2) % 2] + nref[l/4][(l/2) % 2];
                neg &= __float_as_uint(u);
            }

            const uint32_t rel = (it - i0)*NIT + 8*gr - 8;
            if (__any_sync(0xFFFFFFFF, neg == 0 || rel >= n_fast)) {
                const int  cell  = it*NIT + 8*gr;
                const bool first = int(rel) < 0;
#pragma unroll
                for (int c = 0; c < C; ++c) {
#pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        float (&u)[2] = x[c][half];
                        u[0] = cell + 2*(t % 4) + 0 < len[c] ? u[0] : -FLT_MAX/4;
                        u[1] = cell + 2*(t % 4) + 1 < len[c] ? u[1] : -FLT_MAX/4;
                        // new reference with room for weights 8 times as large
                        float m = fmaxf(u[0], u[1]);
                        m = fmaxf(m, ggml_cuda_shfl_xor(m, 1, WARP_SIZE));
                        m = fmaxf(m, ggml_cuda_shfl_xor(m, 2, WARP_SIZE));
                        const bool  upd = (m >= 0.0f || first) && m > -1e30f;
                        const float add = upd ? -(ceilf(m) + 3.0f) : 0.0f;
                        const float f   = first ? 0.0f : exp2f(add);
                        nref[c][half] += add;
                        u[0] += add;
                        u[1] += add;
                        sum[c][half] *= f;
                        const half2 f2 = make_half2(f, f);
#pragma unroll
                        for (int l = 0; l < 16; ++l) {
                            uint32_t & z = acc[c][l/4][l % 4][half];
                            z = fal_h2u(__hmul2(fal_u2h(z), f2));
                        }
                        a[c][half] = fal_h2u(__hmul2(fal_u2h(a[c][half]), f2));
                    }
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
                an[l/2][l % 2] = fal_h2u(make_half2(p0, p1));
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
                const float f = has_sums ? exp2f(nref[l/2][l % 2] - nref_sums[l/2][l % 2]) : 0.0f;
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
                    s[l] = fal_h2u(__hfma2(fal_u2h(s[l]), f2[2*(m/32) + m % 2], __hmul2(fal_u2h(z), make_half2(shift, shift))));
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
    for (int b = 0; b < 4; ++b) {
        product_v(b);
    }
    if (has_sums) {
        half2 f2[2*C];
#pragma unroll
        for (int l = 0; l < 2*C; ++l) {
            const float f = exp2f(nref[l/2][l % 2] - nref_sums[l/2][l % 2]);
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
            z = fal_h2u(__hfma2(fal_u2h(s[l]), f2[2*(l/32) + l % 2], __hmul2(fal_u2h(z), make_half2(shift, shift))));
        }
    }

#pragma unroll
    for (int c = 0; c < C; ++c) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int col = (jw + c)*32 + 16*h + 8*half + t/4;
            float x = sum[c][half];
            x += ggml_cuda_shfl_xor(x, 1, WARP_SIZE);
            x += ggml_cuda_shfl_xor(x, 2, WARP_SIZE);
            if (t % 4 == 0) {
                meta[col*gridDim.x] = has_sums ? make_float2(P::SHIFT - nref[c][half], shift*x) : make_float2(-nref[c][half], x);
            }
            uint4 * dst = tmp + col*16 + t % 4;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                dst[4*b] = make_uint4(acc[c][0][b][half], acc[c][1][b][half], acc[c][2][b][half], acc[c][3][b][half]);
            }
        }
    }
#else
    GGML_UNUSED_VARS(Q, K, V, lens, tmp, meta, scale, n_kv, nt, stride_Q1, stride_Q2);
    NO_DEVICE_CODE;
#endif // TURING_MMA_AVAILABLE
}

// the compiler keeps this value in a register and does not compute it again for each use
static __device__ __forceinline__ int fal_keep(int x) {
#ifdef TURING_MMA_AVAILABLE
    asm volatile("mov.b32 %0, %0;" : "+r"(x));
#endif // TURING_MMA_AVAILABLE
    return x;
}

// the compiler moves no instructions over this one
static __device__ __forceinline__ void fal_wall() {
#ifdef TURING_MMA_AVAILABLE
    asm volatile("pmevent 0;");
#endif // TURING_MMA_AVAILABLE
}

// For many tokens: a block has one K/V head and two kinds of warps for the same columns of Q. The last 4 warps make the scores and the weights, the first 4 the sums of V.
// Both loops are short, and while a warp waits the tensor cores of its quarter of the SM work for the other one.
struct fattn_read {
    static constexpr int WS     = 4;             // warps of a kind
    static constexpr int W      = 2*WS;
    static constexpr int C      = 4;             // tokens of a warp
    static constexpr int T      = WS*C;
    static constexpr int NQ     = 2*C;           // groups of 8 columns of a warp
    static constexpr int NCOL   = 16*T;
    static constexpr int NIT    = 16;            // cells per step
    static constexpr int KROW   = 144;           // 128 bytes for the values of a cell, its scale
    static constexpr int VROW   = 256;
    static constexpr int KVBUF  = NIT*(KROW + VROW);
    static constexpr int FLAG   = 128*NQ;        // the weights of 8 cells. After them: are there new references?
    static constexpr int WPART  = FLAG + 16;
    static constexpr int BUF    = KVBUF + 2*WS*WPART;
    static constexpr int NB     = 3;             // buffers
    static constexpr int ADDS   = NB*BUF;        // what was added to the references, a ring of 4 steps
    static constexpr int APART  = 16*NQ;
    static constexpr int QROW   = 144;           // a column of Q while the block starts
    static constexpr int SHARED = NCOL*QROW > ADDS + 8*WS*APART ? NCOL*QROW : ADDS + 8*WS*APART;
    static constexpr int CELL   = 144;           // bytes of a row of K or V
    static constexpr int NFLUSH = 1024/NIT;      // see fattn_long
    static constexpr int NMOVE  = 32;
    static constexpr int SHIFT  = 8;
    static constexpr int CELLS  = 65536;         // of a block. With more of them the FP16 sums lose weak cells
    // The weights are 2^RANGE times as large and V is as much smaller: so the FP16 weights use the whole range of the normal numbers, and the bits of the FP32 number 2^(x - OFF) are those of the weight, 13 places higher
    static constexpr int RANGE  = 10;
    static constexpr int OFF    = 112 - RANGE;

    // Each kind of warps has its own barriers, so one kind can be up to a step ahead of the other
    static constexpr int B_START = 0;            // all warps
    static constexpr int B_FREE  = 1;            // + buffer: it was read
    static constexpr int B_READY = 4;            // + 4*buffer + warp with sums: the buffer is complete. One for each of these warps, so they need not wait for each other
    static constexpr int B_SCORE = B_READY + 4*NB - 1; // the warps with the weights, before the other use of this name

    // An integer product keeps the tensor cores busy for 4 clocks, one of FP16 for 8. A warp does the rest of its work between them, so this work takes no time from the products of the other warps.
    // The places are products of 8 cells, chosen by the times of an RTX 2070
    static constexpr int NP      = 64;
    static constexpr int GAP     = 5;            // between two parts of the work for K or V
    static constexpr int K_LOAD  = 8;            // first 8 cells: K of the next step is loaded
    static constexpr int K_FIRST = 28;           // second 8 cells: the first part of the work for this K
    static constexpr int V_FIRST = 28;           // first 8 cells: the first part of the work for V of the next step
    static constexpr int EARLY   = 4;            // the bytes of K are loaded from shared memory so many products before their first use
    static constexpr int LEAD    = 3;            // so many products after the last one of the 8 cells before their results are used
    static constexpr int WEIGHTS = LEAD + 4*NQ + 8; // here the weights of these cells are ready
    static constexpr int ARRIVE  = WEIGHTS + 2*((NQ + 3)/4) + 8; // and here the other warps hear of it
    static constexpr int RELEASE = NP - 24;      // second 8 cells: the buffer of the weights was read

    static __device__ __forceinline__ int next(const int b) { return (9 >> 2*b) & 3; } // the buffer after b

    // __syncthreads() must be the same place of the program for all threads of a block, a barrier with a name and a number of threads need not
    template<int N = 32*W> static __device__ __forceinline__ void sync(const int name) {
#ifdef TURING_MMA_AVAILABLE
        asm volatile("barrier.sync %0, %1;" : : "r"(name), "n"(N) : "memory");
#endif // TURING_MMA_AVAILABLE
    }
    static __device__ __forceinline__ void arrive(const int name) {
#ifdef TURING_MMA_AVAILABLE
        asm volatile("barrier.arrive %0, %1;" : : "r"(name), "n"(32*W) : "memory");
#endif // TURING_MMA_AVAILABLE
    }
};

// blockIdx.y: unit = group of T tokens and a K/V head, blockIdx.x: part of the cells
static __global__ void flash_attn_long_read(
        const float * __restrict__ Q, const char * __restrict__ K, const char * __restrict__ V, const int32_t * __restrict__ lens,
        uint4 * __restrict__ tmp, float2 * __restrict__ meta,
        const float scale, const int n_kv, const int nt, const int stride_Q1, const int stride_Q2, const int unit0) {
#ifdef TURING_MMA_AVAILABLE
    using P = fattn_read;
    constexpr int WS = P::WS, C = P::C, NQ = P::NQ, NIT = P::NIT, KROW = P::KROW, VROW = P::VROW, BUF = P::BUF, WPART = P::WPART, NP = P::NP;
    extern __shared__ __align__(16) char smem[];
    const uint32_t smem32 = __cvta_generic_to_shared(smem);

    const int  t    = threadIdx.x;
    const int  p    = threadIdx.y % WS;
    const bool sums = threadIdx.y < WS;
    const int  unit = unit0 + blockIdx.y;
    const int  h    = unit % 2; // K/V head
    const int  jg   = unit/2*P::T;
    const int  j0   = jg + p*C;

    tmp  += (int64_t(blockIdx.y)*gridDim.x + blockIdx.x)*P::NCOL*16;
    meta += int64_t(blockIdx.y)*P::NCOL*gridDim.x + blockIdx.x;

    int len_max = lens ? 0 : n_kv;
    if (lens) {
#pragma unroll 1
        for (int j = jg; j < min(jg + P::T, nt); ++j) {
            len_max = max(len_max, lens[j]);
        }
        len_max = min(len_max, n_kv);
    }
    const int n_it = (len_max + NIT - 1)/NIT;
    const int i0 = int64_t(n_it)*blockIdx.x/gridDim.x;
    const int n  = int64_t(n_it)*(blockIdx.x + 1)/gridDim.x - i0; // steps of the block
    const int c0 = i0*NIT;                                        // its first cell

    // The warps with the weights load K, the others V. Thread = half hf of the 32 values of block b of cell r, in an order in which the threads of a store use different banks.
    // The bytes of block ui are in the 16-byte words ui and ui + 1 of the row, its scale is in word ui: two neighbours load one word each and swap halves
    struct source {
        int      r, b, hf, ui;  // ui: block of the row
        uint32_t ma[2], selh;   // ma: bytes of the thread's own word
        uint32_t words[2][2];
        bool     turn;          // the two words of the second half in turned order
        int      sel_d;         // word with the scale
    };
    const auto init = [&](source & x, const bool v) {
        x.r     = 4*p + t/8;
        x.b     = t/2 % 4;
        x.hf    = (t ^ h ^ 1) & 1;
        x.ui    = 4*h + x.b;
        x.turn  = v;
        x.sel_d = x.b/2 ^ (x.turn ? h : 0);
#pragma unroll
        for (int l = 0; l < 2; ++l) {
            const int      i = 4*x.hf + 2*(x.turn ? l ^ x.hf : l);
            const uint32_t m = (i > x.ui ? 0x0000FFFF : 0) | (i + 1 > x.ui ? 0xFFFF0000 : 0);
            x.ma[l] = t % 2 ? ~m : m;
        }
        x.selh = x.ui % 2 ? 0x3232 : 0x1010;
    };

    // constants that the compiler does not know: it would load them again and again
    const uint32_t zero   = uint32_t(n_it) >> 30;
    const uint32_t c_mant = 0x03C003C0 + zero;
    const uint32_t c_even = 0x000F000F + zero;

    const auto load = [&](source & x, const char * src, const int cell) {
        src += int64_t(min(max(cell + x.r, 0), n_kv - 1))*P::CELL + 16*x.ui; // cells outside of the block have the weight 0
        const uint4 x0 = *((const uint4 *) (src + 16*(t % 2)));
        x.words[0][0] = x0.x;
        x.words[0][1] = x0.y;
        x.words[1][0] = x0.z;
        x.words[1][1] = x0.w;
    };
    // words[0] becomes the half for this thread, words[1] the one of the neighbour's word
    const auto swap = [&](source & x, uint32_t & d32) {
        const uint32_t h1[2] = { x.turn ? x.words[1][1] : x.words[1][0], x.turn ? x.words[1][0] : x.words[1][1] }; // the second half, in the order of the thread that wants it
        uint32_t send[2];
#pragma unroll
        for (int l = 0; l < 2; ++l) {
            const uint32_t h0 = x.words[0][l];
            x.words[0][l] = x.hf ? h1[l] : h0;
            send[l]       = x.hf ? h0 : h1[l];
            x.words[1][l] = ggml_cuda_shfl_xor(send[l], 1, WARP_SIZE);
        }
        d32 = t % 2 ? (x.sel_d ? x.words[1][1] : x.words[1][0]) : (x.sel_d ? send[1] : send[0]);
    };
    const auto unpack = [&](const source & x, const uint32_t d32, uint32_t (&y)[2]) {
#pragma unroll
        for (int l = 0; l < 2; ++l) {
            y[l] = (x.words[0][l] & x.ma[l]) | (x.words[1][l] & ~x.ma[l]);
        }
        return fal_u2h(__byte_perm(d32, d32, x.selh)); // the scale, two times
    };

    // Word l of block b of V is at 16*((4*l + b) ^ z) of its row, z depends on the row: the 8 rows of a matrix must be in different banks, else a load takes 8 times as long.
    // The bits of the row are in reverse order in z, so the 8 threads of a store use different banks too
    const auto place = [](const int row) { return ((row & 1) << 2) | (row & 2) | ((row >> 2) & 1); };

    source sv;
    init(sv, true);
    const int  z_s  = place(sv.r);
    const int  z_v  = (z_s >> 2) ^ sv.hf;
    const int  o_v1 = NIT*KROW + sv.r*VROW + 16*(sv.b ^ (z_s & 3)) + 128*sv.hf;
    const int  o_v2[2] = { o_v1 + 64*z_v, o_v1 - 64*z_v };
    uint32_t   xv[2], dv32;
    half2      d2, m2;
    constexpr int V_PARTS = 4;
    const auto make_v = [&](const int part, const int buf) {
        if (part == 0) {
            swap(sv, dv32);
        }
        if (part == 1) {
            d2 = __hmul2(unpack(sv, dv32, xv), make_half2(1.0f/(1 << P::RANGE), 1.0f/(1 << P::RANGE)));
            m2 = __hmul2(d2, make_half2(-24.0f, -24.0f));
        }
        if (part == 2 || part == 3) {
            // 4 bits in the mantissa of 16.0, one matrix row of 8 values for each word
            const int l = part - 2;
            const half2 y0 = __hfma2(fal_u2h(((xv[l] << 6) & c_mant) | 0x4C004C00), d2, m2);
            const half2 y1 = __hfma2(fal_u2h(((xv[l] >> 2) & c_mant) | 0x4C004C00), d2, m2);
            const half2 y2 = __hfma2(fal_u2h(((xv[l] << 2) & c_mant) | 0x4C004C00), d2, m2);
            const half2 y3 = __hfma2(fal_u2h(((xv[l] >> 6) & c_mant) | 0x4C004C00), d2, m2);
            *((uint4 *) (smem + buf + o_v2[l] + 64*l)) = make_uint4(fal_h2u(y0), fal_h2u(y1), fal_h2u(y2), fal_h2u(y3));
        }
    };

    if (!sums) {
        source sk;
        init(sk, false);
        const int o_k = sk.r*KROW + 32*sk.b;
        const int o_s = (sk.r & ~1)*KROW + 128 + 4*(sk.r % 2);
        uint32_t xk[2], dk32, k_bias;
        float    k_d, dmax;
        int      k_f;
        // INT8 with one scale for the cell, so a score needs only one step in FP32: 8 more bits, then the upper byte of 16. The bias keeps the numbers positive.
        // In parts, because this is done between products
        constexpr int K_PARTS = 5;
        const auto make_k = [&](const int part, const int buf) {
            if (part == 0) {
                swap(sk, dk32);
            }
            if (part == 1) {
                k_d  = __half22float2(unpack(sk, dk32, xk)).x;
                dmax = fabsf(k_d);
                dmax = fmaxf(dmax, ggml_cuda_shfl_xor(dmax, 2, WARP_SIZE));
                dmax = fmaxf(dmax, ggml_cuda_shfl_xor(dmax, 4, WARP_SIZE));
            }
            if (part == 2) {
                k_f    = dmax > 0.0f ? __float2int_rn(k_d*(1.0f/dmax)*(256*127.0f/8)) : 0;
                k_bias = (uint32_t(0x8080 - 8*k_f) & 0xFFFF)*0x00010001u;
                if (sk.b == 0 && t % 2 == 0) {
                    *((float *) (smem + buf + o_s)) = dmax*(8/127.0f);
                }
            }
            if (part == 3 || part == 4) {
                const int o = part - 3;
                uint32_t  k8[2];
#pragma unroll
                for (int l = 0; l < 2; ++l) {
                    k8[l] = __byte_perm(((xk[l] >> 4*o) & c_even)*k_f + k_bias, ((xk[l] >> (8 + 4*o)) & c_even)*k_f + k_bias, 0x7351) ^ 0x80808080;
                }
                *((uint2 *) (smem + buf + o_k + 16*o + 8*sk.hf)) = make_uint2(k8[0], k8[1]);
            }
        };
        int len[C];
        int len_min = c0 + n*NIT;
#pragma unroll
        for (int c = 0; c < C; ++c) {
            len[c]  = min(lens ? min(lens[min(j0 + c, nt - 1)], n_kv) : n_kv, c0 + n*NIT);
            len_min = min(len_min, len[c]);
        }

        uint32_t q8[NQ][2][4]; // Q as INT8: dims 0-15 or 16-31 of a block, block
        float    qs[NQ] = {};  // scales of its columns
        if (n > 0) {
            load(sk, K, c0);
            const int bq  = t/8;
            const int i   = 4*h + bq;
            const int o_q = 32*bq + 16*((t/4) % 2);
            const int o_0 = o_q + 2*((2*(t % 4) + 0 + i + 1) % 8);
            const int o_1 = o_q + 2*((2*(t % 4) + 1 + i + 1) % 8);
#pragma unroll 1
            for (int c = 0; c < C; ++c) {
                const float * src = Q + 16*h*stride_Q2 + min(j0 + c, nt - 1)*stride_Q1 + 4*t;
                float4 z[16];
#pragma unroll
                for (int x = 0; x < 16; ++x) {
                    z[x] = *((const float4 *) (src + x*stride_Q2));
                }
#pragma unroll
                for (int x = 0; x < 16; ++x) {
                    float amax = fmaxf(fmaxf(fabsf(z[x].x), fabsf(z[x].y)), fmaxf(fabsf(z[x].z), fabsf(z[x].w)));
#pragma unroll
                    for (int offset = 16; offset > 0; offset /= 2) {
                        amax = fmaxf(amax, ggml_cuda_shfl_xor(amax, offset, WARP_SIZE));
                    }
                    const float mul = amax > 0.0f ? 127.0f/amax : 0.0f;
                    const auto  i8  = [&](const float y0, const float y1) { return __byte_perm(__float_as_uint(mul*y0 + 12582912.0f), __float_as_uint(mul*y1 + 12582912.0f), 0x0040); };
                    char * row = smem + ((p*C + c)*16 + x)*P::QROW;
                    *((uint16_t *) (row + o_0)) = i8(z[x].x, z[x].y);
                    *((uint16_t *) (row + o_1)) = i8(z[x].z, z[x].w);
                    if (t == 0) {
                        *((float *) (row + 128)) = amax*scale*(float(M_LOG2E)/127.0f); // base 2 for the softmax
                    }
                }
            }
            P::sync<32*WS>(P::B_SCORE);
#pragma unroll
            for (int q = 0; q < NQ; ++q) {
#pragma unroll
                for (int o = 0; o < 2; ++o) {
                    fal_ldsm(q8[q][o], smem32 + (p*C*16 + 8*q + t % 8)*P::QROW + 32*(t/8) + 16*o);
                }
                qs[q] = *((const float *) (smem + (p*C*16 + 8*q + t/4)*P::QROW + 128));
            }
            P::sync(P::B_START); // now the other warps may use the memory too
#pragma unroll
            for (int l = 0; l < K_PARTS; ++l) {
                make_k(l, 0);
            }
        }

        // 1.5*2^23 as FP32: an integer added to it is added to the number. Two of them, for a pair of registers.
        const int start0 = 0x4B400000 + int(uint32_t(n_it) >> 31);
        const int start1 = 0x4B400000 + int(uint32_t(n_it) >> 30);

        float  nref[NQ], sum[NQ]; // -reference of the scores in base 2 - OFF, sum of the weights
        int    y[2][NQ][2];       // products of 8 columns with 2 cells: one set is made while the other one becomes weights
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            nref[q] = -P::OFF;
            sum[q]  = 0.0f;
            y[1][q][0] = 0;
            y[1][q][1] = 0;
        }
        float2 d_last = make_float2(0.0f, 0.0f); // scales of the last 8 cells

        const uint32_t a_k = smem32 + (t % 8)*KROW + 16*(t/8);
        const int      a_s = 2*(t % 4)*KROW + 128;
        const int      a_w = P::KVBUF + p*WPART;

        const auto ex2  = [](const float x) {
            float r;
            asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
            return r;
        };
        const auto pack = [](const float x0, const float x1) { return ((__float_as_uint(x1) << 3) & 0xFFFF0000) | (__float_as_uint(x0) >> 13); };

        // cells after the first 8 of the block that all tokens of the warp see
        const uint32_t n_fast = max(0, len_min - 7 - (c0 + 8));

        // Step s: the scores of the last 8 cells of step s - 1 and of the first 8 cells of step s get ready, for these cells the other warps add up V in step s + 1.
        int b = 0; // buffer of the step
        for (int s = 0; n > 0; ++s) {
            // the buffer is free, and K of this step is there
            P::sync(P::B_FREE + b);
            const int buf = b*BUF;
            uint32_t  k[2][2][4]; // 8 cells, dims 0-63 or 64-127
            float2    dk[2];
            fal_ldsm(k[0][0], a_k + buf);
            dk[0] = *((const float2 *) (smem + a_s + buf));
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                const float2   dg     = g == 0 ? d_last : dk[0];
                const float    dp[2]  = { dg.x, dg.y };
                const float    off[2] = { dg.x*-12582912.0f, dg.y*-12582912.0f };
                const int      part   = a_w + buf + g*WS*WPART;
                const uint32_t rel    = NIT*s + 8*g - 16; // from the second 8 cells on
                uint32_t       changed = 0;
                uint32_t       a[NQ];
                float          z[2], u[NQ][2], e[NQ][2];
                float          top = -FLT_MAX;
#pragma unroll
                for (int i = 0; i < NP; ++i) {
                    if (g == 1 && i >= P::K_FIRST && (i - P::K_FIRST) % P::GAP == 0 && (i - P::K_FIRST)/P::GAP < K_PARTS) {
                        make_k((i - P::K_FIRST)/P::GAP, P::next(b)*BUF);
                    }
                    if (g == 0 && i == P::K_LOAD) {
                        load(sk, K, c0 + NIT*(s + 1));
                    }
                    if (g == 1 && i == P::ARRIVE) {
                        fal_wall();
#pragma unroll
                        for (int l = 0; l < WS; ++l) {
                            P::arrive(P::B_READY + 4*b + l);
                        }
                        fal_wall();
                    }
                    {
                        const int q = i % NQ;
                        const int l = i/NQ;
                        if (l == 0) {
                            asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%4, %5};"
                                : "=r"(y[g][q][0]), "=r"(y[g][q][1]) : "r"(q8[q][0][0]), "r"(k[g][0][0]), "r"(start0), "r"(start1));
                        } else {
                            asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};"
                                : "+r"(y[g][q][0]), "+r"(y[g][q][1]) : "r"(q8[q][l % 2][l/2]), "r"(k[g][l/4][l % 4]));
                        }
                    }
                    if (i == NP/2 - P::EARLY) {
                        fal_ldsm(k[g][1], a_k + buf + g*8*KROW + 64);
                    }
                    if (g == 0 && i == NP - P::EARLY) {
                        fal_ldsm(k[1][0], a_k + buf + 8*KROW);
                        dk[1] = *((const float2 *) (smem + a_s + buf + 8*KROW));
                    }

                    // the scores of the 8 cells before these, the largest one, the exponentials, pairs of FP16
                    const int j = i - P::LEAD;
                    if (j >= 0 && j < 4*NQ) {
                        if (j % 4 < 2) {
                            z[j % 2] = __int_as_float(y[1 - g][j/4][j % 2])*dp[j % 2] + off[j % 2];
                        } else {
                            u[j/4][j % 2] = z[j % 2]*qs[j/4] + nref[j/4];
                        }
                    }
                    if (j >= 4 && j < 4*NQ + 4) {
                        if (j % 4 < 2) {
                            top = fmaxf(top, u[j/4 - 1][j % 2]);
                        }
                        if (j % 2 == 0) {
                            e[j/4 - 1][(j/2) % 2] = ex2(u[j/4 - 1][(j/2) % 2]);
                        }
                    }
                    if (j >= 11 && (j - 11) % 4 == 0 && (j - 11)/4 < NQ) {
                        a[(j - 11)/4] = pack(e[(j - 11)/4][0], e[(j - 11)/4][1]);
                    }
                    if (i == P::WEIGHTS) {
                        if (__any_sync(0xFFFFFFFF, top >= -P::OFF || rel >= n_fast)) {
                            const int  cell  = c0 + NIT*s + 8*g - 8;
                            const bool first = cell == c0;
#pragma unroll
                            for (int q = 0; q < NQ; ++q) {
                                float x0 = (__int_as_float(y[1 - g][q][0])*dp[0] + off[0])*qs[q] + nref[q];
                                float x1 = (__int_as_float(y[1 - g][q][1])*dp[1] + off[1])*qs[q] + nref[q];
                                x0 = cell >= c0 && cell + 2*(t % 4) + 0 < len[q/2] ? x0 : -FLT_MAX/4;
                                x1 = cell >= c0 && cell + 2*(t % 4) + 1 < len[q/2] ? x1 : -FLT_MAX/4;
                                // new reference with room for weights 8 times as large
                                float m = fmaxf(x0, x1);
                                m = fmaxf(m, ggml_cuda_shfl_xor(m, 1, WARP_SIZE));
                                m = fmaxf(m, ggml_cuda_shfl_xor(m, 2, WARP_SIZE));
                                const bool  upd = (m >= -P::OFF || first) && m > -1e30f;
                                const float add = upd ? -(ceilf(m + P::OFF) + 3.0f) : 0.0f;
                                nref[q] += add;
                                e[q][0]  = ex2(x0 + add);
                                e[q][1]  = ex2(x1 + add);
                                a[q]     = pack(e[q][0], e[q][1]);
                                sum[q]  *= first ? 0.0f : exp2f(add);
                                changed |= upd && !first;
                                if (t % 4 == 0) {
                                    *((int16_t *) (smem + P::ADDS + (((s & 3)*2 + g)*WS + p)*P::APART + 2*NQ*(t/4) + 2*q)) = first ? 0 : int(fmaxf(add, -1000.0f));
                                }
                            }
                            changed = __any_sync(0xFFFFFFFF, changed != 0);
                        }
                        if (t == 0) {
                            *((uint32_t *) (smem + part + P::FLAG)) = changed;
                        }
                    }
#pragma unroll
                    for (int l = 0; l < NQ/4; ++l) {
                        if (i == P::WEIGHTS + 1 + 2*l) {
                            *((uint4 *) (smem + part + 512*l + 16*t)) = make_uint4(a[4*l + 0], a[4*l + 1], a[4*l + 2], a[4*l + 3]);
                        }
                    }
#pragma unroll
                    for (int l = 0; l < 2*NQ; ++l) {
                        if (i == min(P::WEIGHTS + 1 + l, NP - 1)) {
                            sum[l % NQ] += e[l % NQ][l/NQ];
                        }
                    }
                }
            }
            fal_wall();
            b = P::next(b);
            d_last = dk[1];
            if (__any_sync(0xFFFFFFFF, s >= n)) {
                break;
            }
        }
        if (n > 0) {
            // the other warps give their buffers back in the last steps too
#pragma unroll
            for (int l = 0; l < P::NB; ++l) {
                P::sync(P::B_FREE + b);
                b = P::next(b);
            }
        }

        // true if the other warps have moved their sums, their last step is n + 1
        const bool moved = n > 0 && n + 2 >= P::NFLUSH;
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            float x = sum[q];
            x += ggml_cuda_shfl_xor(x, 1, WARP_SIZE);
            x += ggml_cuda_shfl_xor(x, 2, WARP_SIZE);
            if (t % 4 == 0) {
                const int col = (p*C + q/2)*16 + 8*(q % 2) + t/4;
                x *= 5.070602400912918e30f; // 2^OFF
                meta[col*gridDim.x] = moved ? make_float2(P::SHIFT - P::OFF - nref[q], x*(1.0f/(1 << P::SHIFT))) : make_float2(-P::OFF - nref[q], x);
            }
        }
    } else {
        uint32_t acc[C][4][4][2]; // token, word of the data of a block, block, half of the 16 columns: half2 for two values
#pragma unroll
        for (int l = 0; l < C*32; ++l) {
            (&acc[0][0][0][0])[l] = 0;
        }
        volatile uint32_t slow[C*32];
        float radd[NQ]; // what was added to the references since the sums moved
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            radd[q] = 0.0f;
        }
        bool moved = false;
        constexpr float shift = 1.0f/(1 << P::SHIFT);

        if (n > 0) {
            // two sets: while the products of 8 cells run, the next 8 cells are on their way
            uint32_t a[2][NQ];   // weights
            uint32_t v[2][4][4]; // word, block: half2 for two cells
#pragma unroll
            for (int l = 0; l < 2*NQ; ++l) {
                (&a[0][0])[l] = 0;
            }
#pragma unroll
            for (int l = 0; l < 2*16; ++l) {
                (&v[0][0][0])[l] = 0;
            }
            const int      z_l = place(t % 8);
            const uint32_t a_v = smem32 + NIT*KROW + (t % 8)*VROW + 16*((t/8) ^ (z_l & 3));
            const uint32_t a_v2[2] = { a_v + 64*(z_l >> 2), a_v - 64*(z_l >> 2) };
            const int      a_w = P::KVBUF + p*WPART;

            // this warp's part of V is stored
            const int  other[3] = { fal_keep(P::B_READY + (p ^ 1)), fal_keep(P::B_READY + (p ^ 2)), fal_keep(P::B_READY + (p ^ 3)) };
            const auto have_v = [&](const int buffer) {
#pragma unroll
                for (int l = 0; l < 3; ++l) {
                    P::arrive(other[l] + 4*buffer);
                }
            };
            load(sv, V, c0 - 8);
            P::sync(P::B_START);
#pragma unroll
            for (int l = 0; l < P::NB; ++l) {
                P::arrive(P::B_FREE + l);
            }
#pragma unroll
            for (int l = 0; l < V_PARTS; ++l) {
                make_v(l, 0);
            }
            have_v(0);
            load(sv, V, c0 + NIT - 8);
            int b   = 0; // buffer of the step before
            int buf = 0;

            // the loops over the cells must stay small: a quarter of an SM has an instruction cache of 16 KB
            for (int s = 1;; ++s) {
                int left = min(n + 1, s | (P::NFLUSH - 1)) - s; // steps until the sums move
                for (;; ++s) {
                    const int nb   = fal_keep(P::next(b)); // the buffer that gets V for the next step
                    const int nbuf = fal_keep(nb*BUF);
                    bool      changed = false;
#pragma unroll
                    for (int g = 0; g < 2; ++g) {
                        const int part = a_w + buf + g*WS*WPART;
                        // the products of the set before. With the memory accesses between them the queue of the memory unit never fills up
#pragma unroll
                        for (int i = 0; i < NP; ++i) {
                            const int o = i % C == 0 ? i/C - 1 : -1;
                            if (g == 0 && o == 0) {
                                // the weights of step s - 1 and V of the same cells are there
                                P::sync(P::B_READY + 4*b + p);
                            }
                            if (o == 0 || o == 1) {
                                const uint4 z = *((const uint4 *) (smem + part + 512*o + 16*t));
                                a[g][(4*o + 0) % NQ] = z.x;
                                a[g][(4*o + 1) % NQ] = z.y;
                                a[g][(4*o + 2) % NQ] = z.z;
                                a[g][(4*o + 3) % NQ] = z.w;
                            }
                            if (o >= 2 && o < 6) {
                                fal_ldsm_t(v[g][(o - 2) & 3], a_v2[o % 2] + buf + g*8*VROW + 64*(o - 2));
                            }
                            if (g == 0 && o == 6) {
                                changed = __any_sync(0xFFFFFFFF, (*((const uint32_t *) (smem + part + P::FLAG)) | *((const uint32_t *) (smem + part + WS*WPART + P::FLAG))) != 0);
                            }
                            if (g == 1 && i == P::RELEASE) {
                                P::arrive(P::B_FREE + b);
                            }
                            if (g == 0) {
                                // V for the next step of the other warps
                                if (i >= P::V_FIRST && (i - P::V_FIRST) % P::GAP == 0 && (i - P::V_FIRST)/P::GAP < V_PARTS) {
                                    make_v((i - P::V_FIRST)/P::GAP, nbuf);
                                }
                                if (i == P::V_FIRST + V_PARTS*P::GAP) {
                                    if (__any_sync(0xFFFFFFFF, s <= n)) {
                                        have_v(nb);
                                    }
                                    load(sv, V, c0 + NIT*(s + 1) - 8);
                                }
                            }
                            const int c = i % C;
                            const int m = (i/C) % 4;
                            const int l = i/(4*C);
                            asm("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0, %1}, {%2, %3}, {%4}, {%0, %1};"
                                : "+r"(acc[c][l][m][0]), "+r"(acc[c][l][m][1]) : "r"(a[1 - g][2*c + 0]), "r"(a[1 - g][2*c + 1]), "r"(v[1 - g][l][m]));
                        }
                        if (g == 0 && changed) {
                            // new references before the first or the second 8 cells: from here on all sums use the last ones
                            const bool is[2] = { *((const uint32_t *) (smem + part + P::FLAG)) != 0, *((const uint32_t *) (smem + part + WS*WPART + P::FLAG)) != 0 };
#pragma unroll
                            for (int c = 0; c < C; ++c) {
                                const int    x  = P::ADDS + (((s - 1) & 3)*2*WS + p)*P::APART + 2*NQ*(t/4) + 4*c;
                                const short2 x0 = is[0] ? *((const short2 *) (smem + x)) : make_short2(0, 0);
                                const short2 x1 = is[1] ? *((const short2 *) (smem + x + WS*P::APART)) : make_short2(0, 0);
                                const float  add[2][2] = { { float(x0.x), float(x0.y) }, { float(x1.x), float(x1.y) } };
#pragma unroll
                                for (int half = 0; half < 2; ++half) {
                                    const float f  = exp2f(add[0][half] + add[1][half]);
                                    const float f1 = exp2f(add[1][half]);
                                    const half2 f2 = make_half2(f, f);
                                    radd[2*c + half] += add[0][half] + add[1][half];
                                    a[0][2*c + half] = fal_h2u(__hmul2(fal_u2h(a[0][2*c + half]), make_half2(f1, f1)));
#pragma unroll
                                    for (int m = 0; m < 16; ++m) {
                                        uint32_t & z = acc[c][m/4][m % 4][half];
                                        z = fal_h2u(__hmul2(fal_u2h(z), f2));
                                    }
                                }
                            }
                        }
                    }
                    b   = nb;
                    buf = nbuf;
                    if (__any_sync(0xFFFFFFFF, left-- == 0)) {
                        break;
                    }
                }

                if (s % P::NFLUSH == P::NFLUSH - 1) {
                    half2 f2[NQ];
#pragma unroll
                    for (int q = 0; q < NQ; ++q) {
                        const float f = moved ? exp2f(radd[q]) : 0.0f;
                        f2[q]   = make_half2(f, f);
                        radd[q] = 0.0f;
                    }
#pragma unroll
                    for (int l0 = 0; l0 < C*32; l0 += P::NMOVE) {
                        // all reads before the first use, each of them takes hundreds of clocks
                        uint32_t x[P::NMOVE];
#pragma unroll
                        for (int l = 0; l < P::NMOVE; ++l) {
                            x[l] = 0;
                        }
                        if (moved) {
#pragma unroll
                            for (int l = 0; l < P::NMOVE; ++l) {
                                x[l] = slow[l0 + l];
                            }
                        }
#pragma unroll
                        for (int l = 0; l < P::NMOVE; ++l) {
                            const int m = l0 + l;
                            uint32_t & z = acc[m/32][(m/8) % 4][(m/2) % 4][m % 2];
                            x[l] = fal_h2u(__hfma2(fal_u2h(x[l]), f2[2*(m/32) + m % 2], __hmul2(fal_u2h(z), make_half2(shift, shift))));
                            z = 0;
                        }
#pragma unroll
                        for (int l = 0; l < P::NMOVE; ++l) {
                            slow[l0 + l] = x[l];
                        }
                    }
                    moved = true;
                }
                if (__any_sync(0xFFFFFFFF, s >= n + 1)) {
                    break;
                }
            }
        }

        if (moved) {
            half2 f2[NQ];
#pragma unroll
            for (int q = 0; q < NQ; ++q) {
                const float f = exp2f(radd[q]);
                f2[q] = make_half2(f, f);
            }
#pragma unroll
            for (int l = 0; l < C*32; ++l) {
                uint32_t & z = acc[l/32][(l/8) % 4][(l/2) % 4][l % 2];
                z = fal_h2u(__hfma2(fal_u2h(slow[l]), f2[2*(l/32) + l % 2], __hmul2(fal_u2h(z), make_half2(shift, shift))));
            }
        }
#pragma unroll
        for (int c = 0; c < C; ++c) {
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int col = (p*C + c)*16 + 8*half + t/4;
                uint4 * dst = tmp + col*16 + t % 4;
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    dst[4*l] = make_uint4(acc[c][0][l][half], acc[c][1][l][half], acc[c][2][l][half], acc[c][3][l][half]);
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(Q, K, V, lens, tmp, meta, scale, n_kv, nt, stride_Q1, stride_Q2, unit0);
    NO_DEVICE_CODE;
#endif // TURING_MMA_AVAILABLE
}

// adds the parts of a group of blocks for two columns
// unit0: the first unit of the launch, heads: K/V heads of a block
static __global__ void flash_attn_long_combine(const uint4 * __restrict__ tmp, const float2 * __restrict__ meta, float2 * __restrict__ dst, const int n_parts, const int ncol, const int unit0, const int heads, const int nt) {
    extern __shared__ float f[];
    const int t     = threadIdx.x % 16;
    const int side  = threadIdx.x/16;
    const int col   = 2*blockIdx.x + side;
    const int unit  = unit0 + col/ncol;
    const int in    = col % ncol;
    const int token = unit/(2/heads)*(ncol/(16*heads)) + in/(16*heads);
    const int head  = unit % (2/heads)*16 + in % (16*heads);
    if (token >= nt) {
        return;
    }
    meta += int64_t(col)*n_parts;

    float ref = -FLT_MAX;
    for (int s = t; s < n_parts; s += 16) {
        const float2 m = meta[s];
        ref = m.y > 0.0f ? fmaxf(ref, m.x) : ref;
    }
#pragma unroll
    for (int offset = 8; offset > 0; offset /= 2) {
        ref = fmaxf(ref, ggml_cuda_shfl_xor(ref, offset, WARP_SIZE));
    }
    float total = 0.0f;
    for (int s = t; s < n_parts; s += 16) {
        const float2 m = meta[s];
        const float  x = m.y > 0.0f ? exp2f(m.x - ref) : 0.0f;
        total += x*m.y;
        f[side*n_parts + s] = x;
    }
#pragma unroll
    for (int offset = 8; offset > 0; offset /= 2) {
        total += ggml_cuda_shfl_xor(total, offset, WARP_SIZE);
    }
    __syncthreads();

    float y[8] = {};
    const auto add = [&](const uint4 v, const float x) {
        const uint32_t vv[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const float2 z = __half22float2(fal_u2h(vv[l]));
            y[2*l + 0] += x*z.x;
            y[2*l + 1] += x*z.y;
        }
    };
    const int64_t stride = int64_t(ncol)*16;
    tmp += int64_t(col/ncol)*n_parts*stride + in*16 + t;
    constexpr int NS = 6;
    int s = 0;
    for (; s + NS <= n_parts; s += NS) {
        uint4 v[NS];
#pragma unroll
        for (int l = 0; l < NS; ++l) {
            v[l] = tmp[(s + l)*stride];
        }
#pragma unroll
        for (int l = 0; l < NS; ++l) {
            add(v[l], f[side*n_parts + s + l]);
        }
    }
    for (; s < n_parts; ++s) {
        add(tmp[s*stride], f[side*n_parts + s]);
    }

    const float mul = total > 0.0f ? 1.0f/total : 0.0f;
    const int   b   = t/4;
    const int   i   = 4*(head/16) + b;
    float     * out = (float *) dst + (int64_t(token)*32 + head)*128 + 32*b + 16*((t % 4)/2) + t % 2;
#pragma unroll
    for (int l = 0; l < 8; ++l) {
        out[2*((l - i - 1) & 7)] = mul*y[l];
    }
}

// blocks that run at the same time
template<typename P, typename kernel_t>
static int fattn_long_blocks(const int device, const kernel_t kernel) {
    const int nsm = ggml_cuda_info().devices[device].nsm;
    static int per_sm[GGML_CUDA_MAX_DEVICES] = {};
    if (per_sm[device] == 0) {
        CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, P::SHARED));
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm[device], kernel, 32*P::W, P::SHARED));
        GGML_ASSERT(per_sm[device] > 0);
    }
    return nsm*per_sm[device];
}

template<int T, int C>
static void ggml_cuda_flash_attn_long(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    using P = fattn_long<T, C>;
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const int nt = Q->ne[1];
    GGML_ASSERT(nt <= T);

    cudaStream_t stream = ctx.stream();
    const auto kernel  = flash_attn_long<T, C>;
    const int n_blocks = fattn_long_blocks<P>(ctx.device, kernel);
    const int n_parts  = std::min<int64_t>(n_blocks, (K->ne[1] + P::NIT - 1)/P::NIT);

    ggml_cuda_pool_alloc<uint4>  tmp(ctx.pool(), size_t(n_blocks)*P::NCOL*16);
    ggml_cuda_pool_alloc<float2> meta(ctx.pool(), size_t(n_blocks)*P::NCOL);

    float scale;
    memcpy(&scale, dst->op_params, sizeof(float));

    ggml_cuda_kernel_launch(kernel, ggml_cuda_kernel_launch_params(dim3(n_parts, 1, 1), dim3(32, P::W, 1), P::SHARED, stream),
        (const float *) Q->data, (const char *) K->data, (const char *) V->data, mask ? (const int32_t *) mask->data : nullptr,
        tmp.ptr, meta.ptr, scale, int(K->ne[1]), nt, int(Q->nb[1]/sizeof(float)), int(Q->nb[2]/sizeof(float)));
    ggml_cuda_kernel_launch(flash_attn_long_combine, ggml_cuda_kernel_launch_params(dim3(16*nt, 1, 1), dim3(32, 1, 1), 2*n_parts*sizeof(float), stream),
        tmp.ptr, meta.ptr, (float2 *) dst->data, n_parts, int(P::NCOL), 0, 2, nt);
}

static void ggml_cuda_flash_attn_long_read(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    using P = fattn_read;
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    cudaStream_t stream = ctx.stream();
    const int n_blocks  = fattn_long_blocks<P>(ctx.device, flash_attn_long_read);
    const int max_units = std::clamp<int64_t>(int64_t(n_blocks)*P::CELLS/K->ne[1], 1, n_blocks);

    ggml_cuda_pool_alloc<uint4>  tmp(ctx.pool(), size_t(n_blocks)*P::NCOL*16);
    ggml_cuda_pool_alloc<float2> meta(ctx.pool(), size_t(n_blocks)*P::NCOL);

    float scale;
    memcpy(&scale, dst->op_params, sizeof(float));

    const int nt = Q->ne[1];
    const int n_units = 2*((nt + P::T - 1)/P::T); // a unit has one of the two K/V heads
    int n = 0;
    for (int unit = 0; unit < n_units; unit += n) {
        // each launch has work for all blocks, and its results fit in tmp
        n = std::min(n_units - unit, max_units);
        while (n_blocks % n != 0) {
            --n;
        }
        const int n_parts = std::min<int64_t>(n_blocks/n, (K->ne[1] + P::NIT - 1)/P::NIT);

        ggml_cuda_kernel_launch(flash_attn_long_read, ggml_cuda_kernel_launch_params(dim3(n_parts, n, 1), dim3(32, P::W, 1), P::SHARED, stream),
            (const float *) Q->data, (const char *) K->data, (const char *) V->data, mask ? (const int32_t *) mask->data : nullptr,
            tmp.ptr, meta.ptr, scale, int(K->ne[1]), nt, int(Q->nb[1]/sizeof(float)), int(Q->nb[2]/sizeof(float)), unit);
        ggml_cuda_kernel_launch(flash_attn_long_combine, ggml_cuda_kernel_launch_params(dim3(n*P::NCOL/2, 1, 1), dim3(32, 1, 1), 2*n_parts*sizeof(float), stream),
            tmp.ptr, meta.ptr, (float2 *) dst->data, n_parts, int(P::NCOL), unit, 1, nt);
    }
}

bool ggml_cuda_flash_attn_ext_long_supported(const int device, const ggml_tensor * dst) {
    static const int64_t min_cells = getenv("TIGWELD_FATTN_LONG") ? atoll(getenv("TIGWELD_FATTN_LONG")) : 0;
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const int cc = ggml_cuda_info().devices[device].cc;
    if (min_cells <= 0 || K->ne[1] < min_cells || !GGML_CUDA_CC_IS_NVIDIA(cc) || !turing_mma_available(cc) || ggml_cuda_highest_compiled_arch(cc) != GGML_CUDA_CC_TURING) {
        return false;
    }
    const auto both_heads_in_a_row = [](const ggml_tensor * t) {
        return t->type == GGML_TYPE_Q4_0 && t->ne[0] == 128 && t->ne[2] == 2 && t->ne[3] == 1 && t->nb[1] == fattn_long<8, 2>::CELL && t->nb[2] == fattn_long<8, 2>::CELL/2 && t->view_offs % 16 == 0;
    };
    return Q->ne[0] == 128 && Q->ne[2] == 32 && Q->ne[3] == 1 && both_heads_in_a_row(K) && both_heads_in_a_row(V) && K->ne[1] <= INT_MAX/2 &&
        (!mask || mask->type == GGML_TYPE_I32) && !dst->src[4] && !dst->src[5] && !dst->src[6] && ggml_get_op_params_f32(dst, 1) == 0.0f && ggml_get_op_params_f32(dst, 2) == 0.0f;
}

void ggml_cuda_flash_attn_ext_long(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int64_t nt = dst->src[0]->ne[1];
    if (nt <= 2) {
        ggml_cuda_flash_attn_long<2, 1>(ctx, dst);
    } else if (nt <= 4) {
        ggml_cuda_flash_attn_long<4, 2>(ctx, dst);
    } else if (nt <= 6) {
        ggml_cuda_flash_attn_long<6, 1>(ctx, dst);
    } else if (nt <= 8) {
        ggml_cuda_flash_attn_long<8, 2>(ctx, dst);
    } else {
        ggml_cuda_flash_attn_long_read(ctx, dst);
    }
}
