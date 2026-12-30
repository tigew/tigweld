#include "mmq-tiles.cuh"
#include "mmvq-tiles-types.cuh"
#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "mm.cuh"

#include <algorithm>
#include <cstdint>
#include <type_traits>

// A matmul with many columns straight from the tiles.
// The weights become signed bytes with one factor for 256 values of a row, so that a sum of products needs only one FMA. This rounds the weights of all types but Q3_K a little.
// A block has NR groups of 64 rows and 8/NR groups of 64 columns. Its warps decode the weights together, then each warp multiplies 64 rows with 64 columns.
static constexpr int WIDE_WARPS = 8;
static constexpr int WIDE_ROWS  = 64;
static constexpr int WIDE_G     = WIDE_ROWS/8; // groups of 8 rows of a warp

template <int I> struct wide_tag { static constexpr int v = I; };

static __device__ __forceinline__ void wide_mma(uint32_t (&d)[2], const uint32_t a, const uint32_t b, const uint32_t c0, const uint32_t c1) {
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%4, %5};" : "=r"(d[0]), "=r"(d[1]) : "r"(a), "r"(b), "r"(c0), "r"(c1));
}

static __device__ __forceinline__ float wide_rcp(const float x) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

// the tables have fewer copies than in mmvq-tiles.cu, so the L1 cache has room for the inputs. The addresses are the same
static __device__ __forceinline__ uint32_t wide_look(const char * table, const uint32_t a) {
    return *(const uint32_t *) (table + ((a >> 3) & ~3u));
}

static __device__ __forceinline__ uint32_t wide_look16(const char * table, const uint32_t a) {
    return *(const uint16_t *) (table + (((a >> 4) & ~7u) | (a & 7u)));
}

static __device__ __forceinline__ uint32_t wide_look_plain(const char * table, const uint32_t a) {
    return *(const uint32_t *) (table + a);
}

// 8, 25 and 43 times n for odd n up to 31, times 0.0953
static __device__ __forceinline__ tile_const wide_bytes_iq2(const uint32_t n) {
    const uint32_t y = n*(1049u << 16 | 610u) + 0x00800080u;
    const uint32_t x = n*195u + 128u;
    tile_const c;
    c.lo = tile_prmt(y, x, 0x7315);
    c.hi = 0x01010100u - c.lo;
    return c;
}

// 7, 1 and 9 times n for odd n up to 15, times 0.9407
static __device__ __forceinline__ tile_const wide_bytes_iq1(const uint32_t n) {
    const uint32_t y = n*(2167u << 16 | 1686u) + 0x00800080u;
    const uint32_t x = n*241u + 128u;
    const uint32_t a = tile_prmt(y, x, 0x7351);
    const uint32_t b = 0x01010100u - a;
    tile_const c;
    c.lo = tile_prmt(a, b, 0x3214); // -7, 1, 9
    c.hi = tile_prmt(a, b, 0x3056); // -9, -1, 7
    return c;
}

// The weights of the two rows of a lane as signed bytes:
// size, scale: bytes of the table, the weight is byte*factor*scale. The scale also corrects the mean error of the bytes
// fetch:       the bits of a lane, b: address of the tile
// factor:      for 256 values of row k
// line:        writes line i of the table, v: the line of tile_type
// look:        the entries of the table for the values 16*h.. of row k
// values:      the bytes of these values in v[4*h..]
template <ggml_type type> struct wide_type;

template <ggml_type type>
struct wide_base {
    typedef tile_type<type> T;
    typedef typename T::raw raw;

    static __device__ __forceinline__ void fetch(const char * x, const uint32_t b, const int lane, raw & w) {
        uint32_t o[T::np];
        T::start(b, lane, o);
        T::fetch(x, o, w);
    }
    static __device__ __forceinline__ float factor(const raw & w, const tile_lane & a, const int k) { return tile_factor(tile_rotr(w.d, a.bits), k); }
};

static constexpr float WIDE_SCALE_IQ1 = 0.125f/0.9407f/0.99905f;
static constexpr float WIDE_SCALE_IQ2 = 0.125f/0.0953f/1.0002f;

template <> struct wide_type<GGML_TYPE_IQ2_XXS> : wide_base<GGML_TYPE_IQ2_XXS> {
    static constexpr int   size  = 4096;
    static constexpr float scale = WIDE_SCALE_IQ2;

    static __device__ __forceinline__ void line(char * table, const int i, const uint2 & v) { ((uint4 *) table)[i] = tile_same(v.x); }
    template <int k, int h>
    static __device__ __forceinline__ uint4 look(const T::raw & w, const tile_lane & a, const char * table) {
        const uint2    q = tile_slot(w.a, k);
        const uint32_t p = ((h ? tile_rotr(q.x, 24) : q.x) & 0x7F807F80u) | a.addr;
        return make_uint4(wide_look(table, tile_and(p, 0xFFFF)), wide_look(table, p >> 16), 0, 0);
    }
    template <int k, int h>
    static __device__ __forceinline__ void values(const T::raw & w, const tile_lane &, const uint4 & e, uint32_t (&v)[8]) {
        const uint2      q = tile_slot(w.a, k);
        const uint32_t   s = tile_even(q.y);
        const tile_const c = wide_bytes_iq2(((q.y >> 27) & 30) | 1);
        T::template values<2*h + 0>(e.x, s, c, v);
        T::template values<2*h + 1>(e.y, s, c, v);
    }
};

template <> struct wide_type<GGML_TYPE_IQ2_XS> : wide_base<GGML_TYPE_IQ2_XS> {
    static constexpr int   size  = 4096;
    static constexpr float scale = WIDE_SCALE_IQ2;

    static __device__ __forceinline__ void line(char * table, const int i, const uint2 & v) { ((uint4 *) table)[i] = make_uint4(v.x, v.x, v.y, v.y); }
    template <int k, int h>
    static __device__ __forceinline__ uint4 look(const T::raw & w, const tile_lane & a, const char * table) {
        const uint2 q = tile_slot(w.a, k);
        return make_uint4(
            wide_look(table, ((h ? q.y >> 14            : q.x)      & 0x7FC0u) | a.addr),
            wide_look(table, ((h ? tile_rotr(q.y, 23) : q.x >> 9) & 0x7FC0u) | a.addr), 0, 0);
    }
    template <int k, int h>
    static __device__ __forceinline__ void values(const T::raw & w, const tile_lane &, const uint4 & e, uint32_t (&v)[8]) {
        const uint2    q = tile_slot(w.a, k);
        const uint32_t s = T::signs(q);
        const uint32_t n = h ? (k ? w.sc >> 11 : w.sc >> 3) : (k ? w.sc >> 7 : w.sc << 1);
        const tile_const c = wide_bytes_iq2((n & 30) | 1);
        T::template values<2*h + 0>(e.x, s, c, v);
        T::template values<2*h + 1>(e.y, s, c, v);
    }
};

template <> struct wide_type<GGML_TYPE_IQ2_S> : wide_base<GGML_TYPE_IQ2_S> {
    static constexpr int   size  = 2048;
    static constexpr float scale = WIDE_SCALE_IQ2;

    static __device__ __forceinline__ void line(char * table, const int i, const uint2 & v) { ((uint2 *) table)[i] = v; }
    template <int k, int h>
    static __device__ __forceinline__ uint4 look(const T::raw & w, const tile_lane & a, const char * table) {
        const uint2    q  = tile_slot(w.a, k);
        const uint32_t t  = ((k ? w.b >> 2 : w.b) & 0x06060606u) | a.addr;
        const uint32_t lo = (q.x & 0x80808080u) | t;
        const uint32_t hi = q.x & 0x7F7F7F7Fu;
        return make_uint4(wide_look16(table, tile_prmt(lo, hi, h ? 0xCC62 : 0xCC40)), wide_look16(table, tile_prmt(lo, hi, h ? 0xCC73 : 0xCC51)), 0, 0);
    }
    template <int k, int h>
    static __device__ __forceinline__ void values(const T::raw & w, const tile_lane &, const uint4 & e, uint32_t (&v)[8]) {
        const uint2      q = tile_slot(w.a, k);
        const uint32_t   n = h ? (k ? tile_rotr(w.b, 28) : w.b >> 12) : (k ? w.b >> 20 : w.b >> 4);
        const tile_const c = wide_bytes_iq2((n & 30) | 1);
        T::values16(__byte_perm(e.x, e.y, 0x5410), (h ? q.y >> 1 : q.y) & 0x55555555u, c, v + 4*h);
    }
};

// the table has the numbers 0 to 7 of the values 4, 12, .. 52, 62
template <> struct wide_type<GGML_TYPE_IQ3_XXS> : wide_base<GGML_TYPE_IQ3_XXS> {
    static constexpr int   size  = 4096;
    static constexpr float scale = 0.25f/0.06608f/0.9998f;

    static __device__ __forceinline__ void line(char * table, const int i, const uint2 & v) {
        const uint32_t g = (v.x >> 3) & 0x07070707u;
        const uint32_t e = (g | g >> 4) & 0x00FF00FFu;
        ((uint4 *) table)[i] = tile_same((e | e >> 8) & 0xFFFFu);
    }
    template <int k, int h>
    static __device__ __forceinline__ uint4 look(const T::raw & w, const tile_lane & a, const char * table) {
        const uint2 q = tile_slot(w.a, k);
        uint32_t p[2];
        tile_addresses(h ? q.y : q.x, a.addr, p);
        return make_uint4(wide_look(table, tile_and(p[0], 0xFFFF)), wide_look(table, p[0] >> 16), wide_look(table, tile_and(p[1], 0xFFFF)), wide_look(table, p[1] >> 16));
    }
    template <int k, int h>
    static __device__ __forceinline__ void values(const T::raw & w, const tile_lane &, const uint4 & e, uint32_t (&v)[8]) {
        const uint32_t t = k ? w.s.y : w.s.x;
        const uint32_t s = tile_even(t);
        const uint32_t n = ((t >> 27) & 30) | 1;
        // times 0.06608. The first value must not become 0: its negative value would change the next byte
        const uint32_t lo = tile_prmt(n*(338u << 16 | 68u)  + 0x008000BEu, n*(474u  << 16 | 203u) + 0x00800080u, 0x7351);
        const uint32_t hi = tile_prmt(n*(880u << 16 | 609u) + 0x00800080u, n*(1049u << 16 | 744u) + 0x00800080u, 0x7351);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t g = tile_prmt(lo, hi, j == 0 ? e.x : j == 1 ? e.y : j == 2 ? e.z : e.w);
            const int      i = 7 - (2*h + j/2) - 4*(j % 2);
            const uint32_t z = tile_prmt(i ? s << i : s, 0, 0xBA98); // 255 for a negative value
            v[4*h + j] = (g ^ z) + (z & 0x01010101u);
        }
    }
};

// the table has the numbers 0 to 7 of the values 1, 3, .. 15
template <> struct wide_type<GGML_TYPE_IQ3_S> : wide_base<GGML_TYPE_IQ3_S> {
    static constexpr int   size  = 4096;
    static constexpr float scale = 1.0f/0.2731f;

    static __device__ __forceinline__ uint32_t code(const uint32_t v) {
        const uint32_t g = (v >> 1) & 0x07070707u;
        const uint32_t e = (g | g >> 4) & 0x00FF00FFu;
        return (e | e >> 8) & 0xFFFFu;
    }
    static __device__ __forceinline__ void line(char * table, const int i, const uint2 & v) { ((uint4 *) table)[i] = make_uint4(code(v.x), code(v.x), code(v.y), code(v.y)); }
    template <int k, int h>
    static __device__ __forceinline__ uint4 look(const T::raw & w, const tile_lane & a, const char * table) {
        const uint2    q  = tile_slot(w.a, k);
        const uint32_t b  = w.h*0x00100001u;
        constexpr int  n0 = T::low(k, 2*h), n1 = T::low(k, 2*h + 1);
        uint32_t p[2];
        tile_addresses(h ? q.y : q.x, a.addr, p);
        p[0] |= (n0 > 0 ? b >> n0 : b << -n0) & 0x00400040u;
        p[1] |= (n1 > 0 ? b >> n1 : b << -n1) & 0x00400040u;
        return make_uint4(wide_look(table, tile_and(p[0], 0xFFFF)), wide_look(table, p[0] >> 16), wide_look(table, tile_and(p[1], 0xFFFF)), wide_look(table, p[1] >> 16));
    }
    template <int k, int h>
    static __device__ __forceinline__ void values(const T::raw & w, const tile_lane &, const uint4 & e, uint32_t (&v)[8]) {
        const uint32_t s = k ? w.s.y : w.s.x;
        const uint32_t n = ((k ? w.sc >> 3 : w.sc << 1) & 30) | 1;
        // times 0.2731, the first value must not become 0
        const uint32_t lo = tile_prmt(n*(350u << 16 | 70u)  + 0x008000BEu, n*(489u  << 16 | 210u) + 0x00800080u, 0x7351);
        const uint32_t hi = tile_prmt(n*(909u << 16 | 629u) + 0x00800080u, n*(1049u << 16 | 769u) + 0x00800080u, 0x7351);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t g = tile_prmt(lo, hi, j == 0 ? e.x : j == 1 ? e.y : j == 2 ? e.z : e.w);
            const int      i = 7 - (4*h + j);
            const uint32_t z = tile_prmt(i ? s << i : s, 0, 0xBA98); // 255 for a negative value
            v[4*h + j] = (g ^ z) + (z & 0x01010101u);
        }
    }
};

template <> struct wide_type<GGML_TYPE_IQ1_S> : wide_base<GGML_TYPE_IQ1_S> {
    static constexpr int   size  = T::size;
    static constexpr float scale = WIDE_SCALE_IQ1;

    template <int k, int h>
    static __device__ __forceinline__ uint4 look(const T::raw & w, const tile_lane &, const char * table) {
        const uint32_t q = k ? w.a.y : w.a.x;
        const uint32_t g = k ? w.h >> 16 : w.h;
        return make_uint4(
            wide_look_plain(table, h ? (tile_rotr(q, 22) & 0x0FFCu) | (g & 0x1000u) : q & 0x1FFCu),
            wide_look_plain(table, (h ? g << 1 : q >> 11) & 0x1FFCu), 0, 0);
    }
    template <int k, int h>
    static __device__ __forceinline__ void values(const T::raw & w, const tile_lane &, const uint4 & e, uint32_t (&v)[8]) {
        const uint32_t   g = k ? w.h >> 16 : w.h;
        const tile_const c = wide_bytes_iq1(((g >> 12) & 14) | 1);
        const uint32_t   z = g & 1 ? c.hi : c.lo;
        v[4*h + 0] = tile_prmt(z, 0, e.x);
        v[4*h + 1] = tile_prmt(z, 0, e.x >> 16);
        v[4*h + 2] = tile_prmt(z, 0, e.y);
        v[4*h + 3] = tile_prmt(z, 0, e.y >> 16);
    }
};

template <> struct wide_type<GGML_TYPE_IQ1_M> : wide_base<GGML_TYPE_IQ1_M> {
    static constexpr int   size  = T::size/2; // the second half of the table has the other sign
    static constexpr float scale = WIDE_SCALE_IQ1;

    static __device__ __forceinline__ uint32_t code(const char * table, const uint32_t p) {
        return wide_look_plain(table, p & 0x1FFCu) | (p & 0x2000u ? 0x44444444u : 0);
    }
    template <int k, int h>
    static __device__ __forceinline__ uint4 look(const T::raw & w, const tile_lane &, const char * table) {
        const uint32_t q  = k ? w.a.y : w.a.x;
        const uint32_t p0 = h ? (tile_rotr(q, 24) & 0x03FCu) | ((k ? w.h >> 18 : w.h >> 2) & 0x3C00u) : q & 0x3FFCu;
        const uint32_t p1 = (h ? (k ? w.h >> 14 : w.h << 2) : q >> 12) & 0x3FFCu;
        return make_uint4(code(table, p0), code(table, p1), 0, 0);
    }
    template <int k, int h>
    static __device__ __forceinline__ void values(const T::raw & w, const tile_lane & a, const uint4 & e, uint32_t (&v)[8]) {
        const uint32_t   z = w.sc | ((w.sh << a.addr) & 0xF00u);
        const uint32_t   n = h ? (k ? z >> 8 : z >> 2) : (k ? z >> 5 : z << 1);
        const tile_const c = wide_bytes_iq1((n & 14) | 1);
        v[4*h + 0] = tile_prmt(c.lo, c.hi, e.x);
        v[4*h + 1] = tile_prmt(c.lo, c.hi, e.x >> 16);
        v[4*h + 2] = tile_prmt(c.lo, c.hi, e.y);
        v[4*h + 3] = tile_prmt(c.lo, c.hi, e.y >> 16);
    }
};

// 8 bytes of lo and hi: the low 4 bits of byte i of z have the number of byte i of v0, the high ones of v1
static __device__ __forceinline__ void wide_select(const uint32_t lo, const uint32_t hi, const uint32_t z, uint32_t & v0, uint32_t & v1) {
    const uint32_t a = tile_prmt(lo, hi, z);
    const uint32_t b = tile_prmt(lo, hi, z >> 16);
    v0 = tile_prmt(a, b, 0x6420);
    v1 = tile_prmt(a, b, 0x7531);
}

// 16 values of 2 bits as in tile_values2, c: the byte of each number
static __device__ __forceinline__ void wide_values2(const uint32_t c, const uint32_t q, uint32_t * v) {
    wide_select(c, c, q & 0x33333333u, v[0], v[2]);
    wide_select(c, c, (q >> 2) & 0x33333333u, v[1], v[3]);
}

// The product of a value and its scale is a signed byte, only 4*32 is one too large
template <> struct wide_type<GGML_TYPE_Q3_K> : wide_base<GGML_TYPE_Q3_K> {
    static constexpr int   size  = 0;
    static constexpr float scale = 1.0f;

    template <int k, int h>
    static __device__ __forceinline__ uint4 look(const T::raw & w, const tile_lane &, const char *) {
        const uint2    q  = tile_slot(w.a, k);
        const uint32_t q2 = k ? w.b.y : w.b.x;
        const auto     two = [](const uint32_t x) { return ((x >> 1) & 0x70707070u) | ((x >> 2) & 0x07070707u); };
        return h == 0 ? make_uint4(two(q.x), two(q.y), 0, 0) :
            make_uint4(two(q2), ((q.x << 5) & 0x60606060u) | ((q2 << 4) & 0x10101010u) | ((q.y << 1) & 0x06060606u) | ((q2 >> 1) & 0x01010101u), 0, 0);
    }
    template <int k, int h>
    static __device__ __forceinline__ void values(const T::raw & w, const tile_lane &, const uint4 & e, uint32_t (&v)[8]) {
        const int      s  = (int) (((w.s0 | w.s1 << 16) >> (12*k + 6*h)) & 63) - 32;
        const uint32_t u  = s & 0xFF;
        const uint32_t x1 = u*(2u << 16 | 1u);      // s, 2*s
        const uint32_t x2 = u*(3u << 16 | 253u);    // -3*s, 3*s
        const uint32_t x3 = u*(255u << 16 | 254u);  // -2*s, -s
        const uint32_t lo = tile_prmt(x1, x2, 0x6201);
        const uint32_t hi = tile_prmt(tile_prmt(x2, x3, 0x6400), (uint32_t) min(-4*s, 127), 0x3214);
        // the first word of e has the second 4 values in its low bits
        wide_select(lo, hi, e.x, v[4*h + 1], v[4*h + 0]);
        wide_select(lo, hi, e.y, v[4*h + 3], v[4*h + 2]);
    }
};

// The weight is d*s*q - n*m with 4 bits for s and m. One factor makes bytes of it
template <> struct wide_type<GGML_TYPE_Q2_K> : wide_base<GGML_TYPE_Q2_K> {
    static constexpr int   size  = 0;
    static constexpr float scale = 1.0f/127;

    // the largest absolute value that d and n can give
    static __device__ __forceinline__ float bound(const float d, const float n) {
        return fmaxf(fmaxf(fabsf(45*d), fabsf(15*n)), fmaxf(fabsf(45*d - 15*n), 1e-9f));
    }
    static __device__ __forceinline__ float factor(const T::raw & w, const tile_lane & a, const int k) {
        return bound(tile_factor(tile_rotr(w.d.x, a.bits), k), tile_factor(tile_rotr(w.d.y, a.bits), k));
    }
    template <int k, int h>
    static __device__ __forceinline__ uint4 look(const T::raw &, const tile_lane &, const char *) { return make_uint4(0, 0, 0, 0); }
    template <int k, int h>
    static __device__ __forceinline__ void values(const T::raw & w, const tile_lane & a, const uint4 &, uint32_t (&v)[8]) {
        const uint2    q  = tile_slot(w.a, k);
        const uint32_t t  = w.sc >> (16*k + 4*h);
        const float    d  = tile_factor(tile_rotr(w.d.x, a.bits), k);
        const float    n  = tile_factor(tile_rotr(w.d.y, a.bits), k);
        const float    f  = 127*256*wide_rcp(bound(d, n));
        const int      st = (int) (t & 15)*__float2int_rn(d*f);
        // the bytes with 8 more bits for the numbers 0 and 1, 2 and 3. They are positive because of 0x8000
        const uint32_t y0 = (uint32_t) (0x8080 - (int) ((t >> 8) & 15)*__float2int_rn(n*f))*0x00010001u + ((uint32_t) st << 16);
        const uint32_t y1 = y0 + (uint32_t) st*0x00020002u;
        wide_values2(tile_prmt(y0, y1, 0x7531) ^ 0x80808080u, h ? q.y : q.x, v + 4*h);
    }
};

// 64 values have a factor, the largest of 4 is the one of the bytes
template <> struct wide_type<GGML_TYPE_Q2_0> : wide_base<GGML_TYPE_Q2_0> {
    static constexpr int   size  = 0;
    static constexpr float scale = 1.0f/63;
    struct raw { uint4 a, d; uint32_t own; };

    static __device__ __forceinline__ void fetch(const char * x, const uint32_t b, const int lane, raw & w) {
        w.a   = *(const uint4 *) (x + (size_t) (b + 16*lane));
        w.d   = *(const uint4 *) (x + (size_t) (b + 512 + 16*(lane/8)));
        w.own = (lane/2) % 4;
    }
    static __device__ __forceinline__ float factor(const raw & w, const tile_lane & a, const int k) {
        const float f0 = fabsf(tile_factor(tile_rotr(w.d.x, a.bits), k));
        const float f1 = fabsf(tile_factor(tile_rotr(w.d.y, a.bits), k));
        const float f2 = fabsf(tile_factor(tile_rotr(w.d.z, a.bits), k));
        const float f3 = fabsf(tile_factor(tile_rotr(w.d.w, a.bits), k));
        return fmaxf(fmaxf(fmaxf(f0, f1), fmaxf(f2, f3)), 1e-9f);
    }
    template <int k, int h>
    static __device__ __forceinline__ uint4 look(const raw &, const tile_lane &, const char *) { return make_uint4(0, 0, 0, 0); }
    template <int k, int h>
    static __device__ __forceinline__ void values(const raw & w, const tile_lane & a, const uint4 &, uint32_t (&v)[8]) {
        const uint2    q = tile_slot(w.a, k);
        const uint32_t t = w.own & 2 ? (w.own & 1 ? w.d.w : w.d.z) : (w.own & 1 ? w.d.y : w.d.x);
        const int      r = __float2int_rn(63*tile_factor(tile_rotr(t, a.bits), k)*wide_rcp(factor(w, a, k)));
        const uint32_t c = ((uint32_t) -r & 0xFF) | ((uint32_t) r & 0xFF) << 16 | (uint32_t) (2*r) << 24; // -r, 0, r, 2*r
        wide_values2(c, h ? q.y : q.x, v + 4*h);
    }
};

// A task is 64*NR rows and 64*8/NR columns. The blocks take whole tasks by turns, then all of them share the last ones: each takes about the same number of chunks.
struct wide_work {
    int      nchunks; // of 256 values
    int      nrows;   // groups of rows of a block
    int      ntasks;
    int      nwhole;  // tasks before the shared ones
    int      ncols;
    float *  parts;   // the sums of a block that starts inside a task, WIDE_SUMS for each block
    int64_t  stride_dst;
    size_t   stride_y;
    size_t   offsets;
    uint32_t stride_row;
    const tile_lines * lines;
};

static constexpr int WIDE_SUMS = WIDE_ROWS*WIDE_COLS*WIDE_WARPS;

// the first chunk of a block in the shared tasks
static __device__ __forceinline__ int wide_share(const wide_work & wk, const int block, const int nblocks) {
    return (wk.ntasks - wk.nwhole)*wk.nchunks*block/nblocks;
}

template <ggml_type type>
static __device__ __forceinline__ void wide_table(char * table, const tile_lines * lines) {
    typedef tile_type<type> T;
    typedef wide_type<type> F;
    if constexpr (T::mode == TILE_LINES) {
        for (int i = 32*threadIdx.y + threadIdx.x; i < 256; i += 32*WIDE_WARPS) {
            F::line(table, i, lines->v[i]);
        }
    }
    if constexpr (T::mode == TILE_PLAIN) {
        for (int i = 32*threadIdx.y + threadIdx.x; i < F::size/4; i += 32*WIDE_WARPS) {
            ((uint32_t *) table)[i] = T::table(i);
        }
    }
}

// the chunks of a block: whole tasks by turns, then its share of the others
struct wide_part {
    int task, first, last;
};

static __device__ __forceinline__ bool wide_next(const wide_work & wk, int & whole, int & pos, const int stop, wide_part & part) {
    if (whole < wk.nwhole) {
        part   = { whole, 0, wk.nchunks };
        whole += gridDim.x;
        return true;
    }
    if (pos < stop) {
        const int task = pos/wk.nchunks;
        part.first = pos - task*wk.nchunks;
        part.last  = min(wk.nchunks, part.first + stop - pos);
        part.task  = task + wk.nwhole;
        pos += part.last - part.first;
        return true;
    }
    return false;
}

// the same for the part number n of the block
static __device__ __forceinline__ bool wide_task(const wide_work & wk, const int n, wide_part & part) {
    const int whole = blockIdx.x + n*gridDim.x;
    if (whole < wk.nwhole) {
        part = { whole, 0, wk.nchunks };
        return true;
    }
    const int nw   = max(0, (int) (wk.nwhole - blockIdx.x + gridDim.x - 1)/(int) gridDim.x);
    const int pos  = wide_share(wk, blockIdx.x, gridDim.x);
    const int stop = wide_share(wk, blockIdx.x + 1, gridDim.x);
    const int task = pos/wk.nchunks + n - nw;
    part.task  = task + wk.nwhole;
    part.first = max(pos - task*wk.nchunks, 0);
    part.last  = min(stop - task*wk.nchunks, wk.nchunks);
    return part.first < part.last;
}

// the compiler moves no instructions over this one
static __device__ __forceinline__ void wide_wall() {
    asm volatile("pmevent 0;");
}

// 64 rows and 512 columns for a block, one step of 64 values in the loop, so it fits into the instruction cache.
// All loads of a warp from the card memory share one scoreboard, a wait for one of them is a wait for all: so they come in groups between two walls, right after the wait for the group before.
template <ggml_type type>
__launch_bounds__(32*WIDE_WARPS, 1)
static __global__ void mul_mat_q_tiles_full(const char * __restrict__ x, const char * __restrict__ y, float * __restrict__ dst, const wide_work wk) {
    typedef tile_type<type> T;
    typedef wide_type<type> F;
    constexpr int G = WIDE_G, N = WIDE_N, STEP = WIDE_STEP<64>;
    constexpr uint32_t BYTES = F::size, RATIOS = BYTES + 4*4096, FACTORS = RATIOS + 256;

    extern __shared__ __align__(16) char smem[];
    wide_table<type>(smem, wk.lines);

    // the compiler does not know that these are constants, so it keeps the pair in registers
    const uint32_t bias0 = TILE_BIAS + (threadIdx.x >> 6);
    const uint32_t bias1 = TILE_BIAS + (threadIdx.x >> 7);

    // products: columns 8*j + 2*c and the next one, rows 16*e + 2*m and the next one
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int m    = lane >> 2;
    const int c    = lane & 3;

    // decoding: phase ph of 256 values, rows 16*rg + 2*m and the next one, block b of 32 values
    const int ph = warp >> 2;
    const int rg = warp & 3;
    const int b  = 4*ph + c;
    tile_lane a;
    a.bits = 16*(lane & 1);
    a.addr = 0;
    T::lane(lane, a);
    // the parts of 8 values differ in the bits 3 and 4 of the address, the two rows in bit 8
    const uint32_t place = BYTES + 4096*(b >> 1) + (2048 + 256)*(b & 1) + 512*rg + 8*lane;

    wide_part part;
    for (int n = 0; wide_task(wk, n, part); ++n) {
        int tc   = part.task/wk.nrows;
        int row0 = WIDE_ROWS*(part.task - tc*wk.nrows);
        const uint32_t tile = (uint32_t) (row0 + 16*rg + 4*(m >> 1))*wk.stride_row;

        const char * group = y + (size_t) (tc*WIDE_WARPS + warp)*wk.stride_y;
        const char * yv    = group + (size_t) part.first*(4*STEP) + 16*lane;
        const char * ys    = group + (size_t) part.first*(4*STEP) + WIDE_VALUES + 4*c;
        const char * yo    = group + wk.offsets + (size_t) part.first*256 + 8*c;

        float sum[N][G][2];
#pragma unroll
        for (int j = 0; j < N; ++j) {
#pragma unroll
            for (int g = 0; g < G; ++g) {
                sum[j][g][0] = 0.0f;
                sum[j][g][1] = 0.0f;
            }
        }

        typename F::raw w;
        if (b == 0) {
            *(float2 *) (smem + FACTORS + 64*rg + 8*m) = make_float2(0.0f, 0.0f);
        }
        const auto fetch = [&](const int chunk) {
            const uint32_t n = 8*chunk + b;
            F::fetch(x, tile + (n >> 4)*T::bytes, 16*(m & 1) + (n & 15), w);
        };
        const auto put = [&](auto k_, auto h_, const uint4 & e) {
            constexpr int k = decltype(k_)::v, h = decltype(h_)::v;
            uint32_t v[8];
            F::template values<k, h>(w, a, e, v);
            *(uint2 *) (smem + (place ^ (256*k + 16*h + 0))) = make_uint2(v[4*h + 0], v[4*h + 1]);
            *(uint2 *) (smem + (place ^ (256*k + 16*h + 8))) = make_uint2(v[4*h + 2], v[4*h + 3]);
        };
        // the first block of 256 values also has the ratio of the factors of the 256 values before and of these
        const auto decode = [&]() {
            const uint4 e00 = F::template look<0, 0>(w, a, smem);
            const uint4 e01 = F::template look<0, 1>(w, a, smem);
            const uint4 e10 = F::template look<1, 0>(w, a, smem);
            const uint4 e11 = F::template look<1, 1>(w, a, smem);
            put(wide_tag<0>{}, wide_tag<0>{}, e00);
            put(wide_tag<0>{}, wide_tag<1>{}, e01);
            put(wide_tag<1>{}, wide_tag<0>{}, e10);
            put(wide_tag<1>{}, wide_tag<1>{}, e11);
            if (b == 0) {
                float f0 = F::factor(w, a, 0);
                float f1 = F::factor(w, a, 1);
                f0 = f0 == 0.0f ? 1e-9f : f0;
                f1 = f1 == 0.0f ? 1e-9f : f1;
                const float2 old = *(const float2 *) (smem + FACTORS + 64*rg + 8*m);
                *(float2 *) (smem + RATIOS  + 64*rg + 8*m) = make_float2(old.x*wide_rcp(f0), old.y*wide_rcp(f1));
                *(float2 *) (smem + FACTORS + 64*rg + 8*m) = make_float2(f0, f1);
            }
        };

        // the inputs of 4 groups of columns: one set is in use while the other one loads
        uint4    qv[2][4];
        uint32_t qs[2][4];
        float2   qo[N];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            qv[0][i] = *(const uint4    *) (yv + 512*i);
            qs[0][i] = *(const uint32_t *) (ys + 16*i);
        }
        const auto offsets = [&]() {
#pragma unroll
            for (int j = 0; j < N; ++j) {
                qo[j] = *(const float2 *) (yo + 32*j);
            }
            yo += 256;
        };
        offsets();
        fetch(part.first);
        __syncthreads(); // the table is complete, and all warps have read the ratios of the last task
        if (ph == 0) {
            decode();
        }

        uint4 av[G];
        const auto load = [&](const int st, const int h) {
            const uint32_t o = BYTES + 4096*st + 8*(lane ^ (2*(st & 1)));
#pragma unroll
            for (int g = 4*h; g < 4*h + 4; ++g) {
                // two loads of 8 bytes are faster than one of 16
                const uint2 a0 = *(const uint2 *) (smem + o + 256*g);
                const uint2 a1 = *(const uint2 *) (smem + (o ^ 8) + 256*g + 2048);
                av[g] = make_uint4(a0.x, a0.y, a1.x, a1.y);
            }
        };

        const int end = 4*part.last;
#pragma unroll 1
        for (int u = 4*part.first; u < end; ++u) {
            const int  st    = u & 3;
            const bool begin = (st & 1) == 0;
            if (begin) {
                __syncthreads(); // the bytes of these two steps are complete, no warp needs the ones of the two steps before
                if (st == 0) {
                    // the sums get the factor of these 256 values and lose the bias of all products with them
                    float rr[G];
#pragma unroll
                    for (int e = 0; e < G/2; ++e) {
                        const float2 r = *(const float2 *) (smem + RATIOS + 64*e + 8*m);
                        rr[2*e + 0] = r.x;
                        rr[2*e + 1] = r.y;
                    }
#pragma unroll
                    for (int j = 0; j < N; ++j) {
#pragma unroll
                        for (int g = 0; g < G; ++g) {
                            sum[j][g][0] = fmaf(sum[j][g][0], rr[g], -qo[j].x);
                            sum[j][g][1] = fmaf(sum[j][g][1], rr[g], -qo[j].y);
                        }
                    }
                }
                if (st >> 1 != ph) {
                    decode();
                }
                load(st, 0);
                load(st, 1);
            }
            // 64 values: the products of 8 groups of columns with two halves of 4 groups of rows each. The sums of a half are scaled between the products of the next one
            uint32_t t[2][4][2];
            float    s[2][2];
            const auto half = [&](auto half_) {
                constexpr int i = decltype(half_)::v;
                constexpr int j = i/2, h = i % 2, j1 = i > 0 ? (i - 1)/2 : 0;
                constexpr int set = i/8 % 2; // of the inputs
                if constexpr (i == 9) {
                    if (st == 3) {
                        wide_wall();
                        offsets();
                        wide_wall();
                    }
                }
                if constexpr (i == 1) {
                    if (begin && st >> 1 == ph) {
                        wide_wall();
                        fetch(min((u >> 2) + 1, part.last - 1)); // after the last chunk the same weights once more, that does not change the factors
                        wide_wall();
                    }
                }
                if constexpr (i == 2*N - 1) {
                    if (begin) {
                        load(st + 1, 0);
                    }
                }
                if constexpr (i == 2*N) {
                    if (begin) {
                        load(st + 1, 1);
                    }
                }
                if constexpr (i < 2*N && h == 0) {
                    s[j % 2][0] = tile_as_float(qs[set][j % 4] << 16);
                    s[j % 2][1] = tile_as_float(qs[set][j % 4] & 0xFFFF0000u);
                }
                if constexpr (i < 2*N && i % 8 == 1) {
                    wide_wall();
#pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        const int k = 4*(i/8) + 4 + l;
                        qv[1 - set][l] = *(const uint4    *) (yv + (k < N ? 512*k : STEP + 512*(k - N)));
                        qs[1 - set][l] = *(const uint32_t *) (ys + (k < N ? 16*k  : STEP + 16*(k - N)));
                    }
                    wide_wall();
                }
                const uint4 q = qv[set][j % 4];
#pragma unroll
                for (int k = 0; k < 16; ++k) {
                    const int g = k % 4, r = k/4;
                    if constexpr (i < 2*N) {
                        const uint4    ag = av[4*h + g];
                        const uint32_t a1 = r == 0 ? ag.x : r == 1 ? ag.y : r == 2 ? ag.z : ag.w;
                        const uint32_t b1 = r == 0 ? q.x  : r == 1 ? q.y  : r == 2 ? q.z  : q.w;
                        uint32_t (&tg)[2] = t[h][g];
                        if (r == 0) {
                            wide_mma(tg, a1, b1, bias0, bias1);
                        } else {
                            const uint32_t t0 = tg[0], t1 = tg[1];
                            wide_mma(tg, a1, b1, t0, t1);
                        }
                    }
                    if (i > 0 && k % 2 == 0) {
                        const int g1 = k/4, o = (k/2) % 2;
                        sum[j1][4*(1 - h) + g1][o] = fmaf(tile_as_float(t[1 - h][g1][o]), s[j1 % 2][o], sum[j1][4*(1 - h) + g1][o]);
                    }
                }
            };
            half(wide_tag<0>{});  half(wide_tag<1>{});  half(wide_tag<2>{});  half(wide_tag<3>{});
            half(wide_tag<4>{});  half(wide_tag<5>{});  half(wide_tag<6>{});  half(wide_tag<7>{});
            half(wide_tag<8>{});  half(wide_tag<9>{});  half(wide_tag<10>{}); half(wide_tag<11>{});
            half(wide_tag<12>{}); half(wide_tag<13>{}); half(wide_tag<14>{}); half(wide_tag<15>{});
            half(wide_tag<16>{});
            yv += STEP;
            ys += STEP;
        }

        if (b == 0) {
            const float2 old = *(const float2 *) (smem + FACTORS + 64*rg + 8*m);
            *(float2 *) (smem + RATIOS + 64*rg + 8*m) = make_float2(old.x*F::scale, old.y*F::scale);
        }
        __syncthreads();
        // the compiler shall compute these again, so that they need no registers in the loop
        asm volatile("mov.u32 %0, %0;" : "+r"(n));
        wide_task(wk, n, part);
        tc   = part.task/wk.nrows;
        row0 = WIDE_ROWS*(part.task - tc*wk.nrows);
        const int     row    = 2*m;
        const int     col    = WIDE_COLS*warp + 2*c;
        const int64_t stride = part.first > 0 ? WIDE_ROWS : wk.stride_dst;
        float *       out    = part.first > 0 ? wk.parts + blockIdx.x*WIDE_SUMS : dst + WIDE_COLS*WIDE_WARPS*tc*wk.stride_dst + row0;
#pragma unroll
        for (int e = 0; e < G/2; ++e) {
            const float2 r = *(const float2 *) (smem + RATIOS + 64*e + 8*m);
#pragma unroll
            for (int j = 0; j < N; ++j) {
#pragma unroll
                for (int o = 0; o < 2; ++o) {
                    const int cj = col + 8*j + o;
                    if (WIDE_COLS*WIDE_WARPS*tc + cj < wk.ncols) {
                        *(float2 *) (out + cj*stride + row + 16*e) = make_float2(sum[j][2*e][o]*r.x, sum[j][2*e + 1][o]*r.y);
                    }
                }
            }
        }
    }
}

// U: how many blocks of 32 values of two rows a lane decodes at once, all lanes together 256/NR*U values of the rows of the block.
// They are decoded between the products of the last step with the ones before them, because then all warps have those in registers.
template <ggml_type type, int NR, int U>
__launch_bounds__(32*WIDE_WARPS, 1)
static __global__ void mul_mat_q_tiles(const char * __restrict__ x, const char * __restrict__ y, float * __restrict__ dst, const wide_work wk) {
    typedef tile_type<type> T;
    typedef wide_type<type> F;
    constexpr int G = WIDE_G, N = WIDE_N;
    constexpr int NC    = WIDE_WARPS/NR;
    constexpr int AHEAD = NR == 4 ? 3 : 2;                                // the inputs are loaded so many groups of columns before their products
    constexpr int STEPS = 4*U/NR;                                         // steps of 64 values that are decoded at once
    constexpr int PARTS = 4/STEPS;                                        // so many times for 256 values
    constexpr int NP    = 8/NR;                                           // lanes with the same two rows
    constexpr int FIRST = STEPS == 1 ? N : 0, EACH = (2*N - FIRST)/(4*U); // the decoding starts at this half of a group of columns, a part of 16 values takes EACH
    constexpr int STEP  = WIDE_STEP<32>;
    static_assert(STEPS >= 1 && STEPS <= 2);

    extern __shared__ __align__(16) char smem[];
    char * table  = smem;
    char * bytes  = table + F::size;
    char * ratios = bytes + 4096*STEPS*NR;

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    wide_table<type>(table, wk.lines);

    // the compiler does not know that these are constants, so it keeps the pair in registers
    const uint32_t bias0 = TILE_BIAS + (threadIdx.x >> 6);
    const uint32_t bias1 = TILE_BIAS + (threadIdx.x >> 7);

    // products: columns 8*j + 2*c and the next one, rows 16*e + 2*m of group gr and the row 8 after it
    const int m  = lane >> 2;
    const int c  = lane & 3;
    const int gr = warp/NC;
    const int gc = warp % NC;

    // decoding: pair P of rows of the block, block p of 32 values
    const int p  = lane % NP;
    const int P  = lane/NP + (32/NP)*warp;
    const int pr = P >> 5;
    const int pe = (P >> 3) & 3;
    const int pm = P & 7;
    tile_lane a[U];
#pragma unroll
    for (int u = 0; u < U; ++u) {
        const int l = (lane & ~1) | ((NP*u + p) & 1); // of the lane that has this block in the tile only the lowest bit counts
        a[u].bits = 16*(l & 1);
        a[u].addr = 0;
        T::lane(l, a[u]);
    }

    int       whole = blockIdx.x;
    int       pos   = wide_share(wk, blockIdx.x, gridDim.x);
    const int stop  = wide_share(wk, blockIdx.x + 1, gridDim.x);
    wide_part chunks;
    while (wide_next(wk, whole, pos, stop, chunks)) {
        const int      first = chunks.first;
        const int      tc    = chunks.task/wk.nrows;
        const int      row0  = WIDE_ROWS*NR*(chunks.task - tc*wk.nrows);
        const uint32_t tile  = (uint32_t) (row0 + 4*(P >> 1))*wk.stride_row;

        const char * group = y + (size_t) (tc*NC + gc)*wk.stride_y;
        const char * yv    = group + (size_t) first*(4*STEP) + 16*lane;
        const char * ys    = group + (size_t) first*(4*STEP) + WIDE_VALUES + 8*c;
        const char * yo    = group + wk.offsets + (size_t) first*256 + 8*c;

        float sum[N][G][2];
#pragma unroll
        for (int j = 0; j < N; ++j) {
#pragma unroll
            for (int g = 0; g < G; ++g) {
                sum[j][g][0] = 0.0f;
                sum[j][g][1] = 0.0f;
            }
        }

        typename F::raw w[U];
        float factor[2] = { 0.0f, 0.0f };
        const auto fetch = [&](const int part) {
            const uint32_t b = 2*STEPS*part; // blocks of 32 values before it
#pragma unroll
            for (int u = 0; u < U; ++u) {
                F::fetch(x, tile + (b >> 4)*T::bytes, 16*(P & 1) + (b & 15) + NP*u + p, w[u]);
            }
        };
        const auto look = [&](auto n16, uint4 & e) {
            constexpr int n = decltype(n16)::v;
            e = F::template look<(n/2) % 2, n % 2>(w[n/4], a[n/4], table);
        };
        const auto put = [&](auto n16, const uint4 & e) {
            constexpr int n = decltype(n16)::v, u = n/4, k = (n/2) % 2, h = n % 2;
            uint32_t v[8];
            F::template values<k, h>(w[u], a[u], e, v);
            const int b = NP*u + p;
            char * d = bytes + 4096*(STEPS*pr + (b >> 1)) + 2048*(b & 1) + 256*(2*pe + (k ^ (b & 1)));
            *(uint2 *) (d + 8*((4*pm + 2*h + 0) ^ b)) = make_uint2(v[4*h + 0], v[4*h + 1]);
            *(uint2 *) (d + 8*((4*pm + 2*h + 1) ^ b)) = make_uint2(v[4*h + 2], v[4*h + 3]);
        };
        const auto put_ratios = [&](const float f0, const float f1) {
            if (p == 0) {
                *(float2 *) (ratios + 256*pr + 8*(P & 31)) = make_float2(f0, f1);
            }
        };
        const auto get_ratios = [&](const int e) { return *(const float2 *) (ratios + 256*gr + 64*e + 8*m); };
        // from the factors of the last 256 values to the ones of the next
        const auto put_factors = [&]() {
            float f0 = F::factor(w[0], a[0], 0);
            float f1 = F::factor(w[0], a[0], 1);
            f0 = f0 == 0.0f ? 1e-9f : f0;
            f1 = f1 == 0.0f ? 1e-9f : f1;
            put_ratios(factor[0]*wide_rcp(f0), factor[1]*wide_rcp(f1));
            factor[0] = f0;
            factor[1] = f1;
        };

        uint4  qv[AHEAD + 1];
        uint2  qs[AHEAD + 1];
        float2 qo[AHEAD + 1];
#pragma unroll
        for (int i = 0; i < AHEAD; ++i) {
            qv[i] = *(const uint4  *) (yv + 512*i);
            qs[i] = *(const uint2  *) (ys + 32*i);
            qo[i] = *(const float2 *) (yo + 32*i);
        }

        uint4 av[G];
        float rr[G];
        const auto load = [&](const int step, const int h) {
#pragma unroll
            for (int g = 4*h; g < 4*h + 4; ++g) {
                // two loads of 8 bytes are faster than one of 16
                const char * d  = bytes + 4096*(STEPS*gr + step) + 256*g;
                const uint2  a0 = *(const uint2 *) (d + 8*(lane ^ (2*step + 0)));
                const uint2  a1 = *(const uint2 *) (d + 8*(lane ^ (2*step + 1)) + 2048);
                av[g] = make_uint4(a0.x, a0.y, a1.x, a1.y);
            }
        };

        // 64 values: the products of 8 groups of columns with two halves of 4 groups of rows each. The sums of a half are scaled between the products of the next one
        // begin: the first step of 256 values, end: the last one
        const auto step = [&](auto begin_, auto end_, auto step_, const int next) {
            constexpr bool begin = decltype(begin_)::v, end = decltype(end_)::v;
            constexpr int  st    = decltype(step_)::v;
            constexpr bool last  = st == STEPS - 1;
            uint32_t t[2][2][4][2];
            float    s[2][2][2];
            uint4    e;
            const auto half = [&](auto half_) {
                constexpr int i = decltype(half_)::v;
                constexpr int j = i/2, h = i % 2, g0 = 4*h, j1 = i > 0 ? (i - 1)/2 : 0, g1 = i > 0 ? 4 - g0 : 0;
                if constexpr (!last && i == 2*N - 1) { load(st + 1, 0); }
                if constexpr (!last && i == 2*N)     { load(st + 1, 1); }
                if constexpr (STEPS > 1 ? st == STEPS - 2 && i == N : i == 0) {
                    fetch(next);
                }
                if constexpr (last && i >= FIRST && i < 2*N) {
                    constexpr int n = (i - FIRST)/EACH, r = (i - FIRST) % EACH;
                    if constexpr (r == 0) {
                        look(wide_tag<n>{}, e);
                    }
                    if constexpr (n == 0 && r == EACH/2) {
                        __syncthreads(); // no warp needs the bytes of this step any more
                    }
                    if constexpr (r == EACH/2) {
                        put(wide_tag<n>{}, e);
                    }
                    if constexpr (end && i == 2*N - 1) {
                        put_factors();
                    }
                }
                if constexpr (i < 2*N && h == 0) {
                    constexpr int k = j + AHEAD;
                    qv[AHEAD] = *(const uint4 *) (yv + (k < N ? 512*k : STEP + 512*(k - N)));
                    qs[AHEAD] = *(const uint2 *) (ys + (k < N ? 32*k : STEP + 32*(k - N)));
                    if constexpr ((k < N && begin) || (k >= N && end)) {
                        qo[AHEAD] = *(const float2 *) (yo + 32*(k % N));
                    }
                    s[j % 2][0][0] = tile_half(qs[0].x & 0xFFFF);
                    s[j % 2][0][1] = tile_half(qs[0].x >> 16);
                    s[j % 2][1][0] = tile_half(qs[0].y & 0xFFFF);
                    s[j % 2][1][1] = tile_half(qs[0].y >> 16);
                }
                const uint4 q = qv[0];
#pragma unroll
                for (int k = 0; k < 16; ++k) {
                    const int g = k % 4, r = k/4;
                    if constexpr (i < 2*N) {
                        const uint4    ag = av[g0 + g];
                        const uint32_t a1 = r == 0 ? ag.x : r == 1 ? ag.y : r == 2 ? ag.z : ag.w;
                        const uint32_t b1 = r == 0 ? q.x  : r == 1 ? q.y  : r == 2 ? q.z  : q.w;
                        uint32_t (&tg)[2] = t[h][r/2][g];
                        if (r % 2 == 0) {
                            wide_mma(tg, a1, b1, bias0, bias1);
                        } else {
                            const uint32_t t0 = tg[0], t1 = tg[1];
                            wide_mma(tg, a1, b1, t0, t1);
                        }
                        // the sums get the factor of these 256 values and lose the bias of all products with them
                        if (begin && k < 8) {
                            sum[j][g0 + k/2][k % 2] = fmaf(sum[j][g0 + k/2][k % 2], rr[g0 + k/2], k % 2 ? -qo[0].y : -qo[0].x);
                        }
                    }
                    if constexpr (i > 0) {
                        const int o = k % 2, f = k/8, g2 = (k % 8)/2;
                        sum[j1][g1 + g2][o] = fmaf(tile_as_float(t[1 - h][f][g2][o]), s[j1 % 2][f][o], sum[j1][g1 + g2][o]);
                    }
                }
                if constexpr (h == 1) {
#pragma unroll
                    for (int n = 0; n < AHEAD; ++n) {
                        qv[n] = qv[n + 1];
                        qs[n] = qs[n + 1];
                        qo[n] = qo[n + 1];
                    }
                }
            };
            half(wide_tag<0>{});  half(wide_tag<1>{});  half(wide_tag<2>{});  half(wide_tag<3>{});
            half(wide_tag<4>{});  half(wide_tag<5>{});  half(wide_tag<6>{});  half(wide_tag<7>{});
            half(wide_tag<8>{});  half(wide_tag<9>{});  half(wide_tag<10>{}); half(wide_tag<11>{});
            half(wide_tag<12>{}); half(wide_tag<13>{}); half(wide_tag<14>{}); half(wide_tag<15>{});
            half(wide_tag<16>{});
            yv += STEP;
            ys += STEP;
            if constexpr (begin) {
                yo += 256;
            }
        };

        __syncthreads(); // the table is complete
        fetch(first*PARTS);
        {
            uint4 e;
            look(wide_tag<0>{}, e); put(wide_tag<0>{}, e);
            look(wide_tag<1>{}, e); put(wide_tag<1>{}, e);
            look(wide_tag<2>{}, e); put(wide_tag<2>{}, e);
            look(wide_tag<3>{}, e); put(wide_tag<3>{}, e);
            if constexpr (U == 2) {
                look(wide_tag<4>{}, e); put(wide_tag<4>{}, e);
                look(wide_tag<5>{}, e); put(wide_tag<5>{}, e);
                look(wide_tag<6>{}, e); put(wide_tag<6>{}, e);
                look(wide_tag<7>{}, e); put(wide_tag<7>{}, e);
            }
        }
        put_factors();
        __syncthreads();

        const int  nparts = chunks.last*PARTS;
        const auto part   = [&](auto part_, const int i) {
            constexpr int  n   = decltype(part_)::v;
            constexpr bool end = n == PARTS - 1;
            const int next = min(i + 1, nparts - 1); // after the last one these weights are decoded once more, that does not change the factors
            if constexpr (n == 0) {
#pragma unroll
                for (int e = 0; e < G/2; ++e) {
                    const float2 r = get_ratios(e);
                    rr[2*e + 0] = r.x;
                    rr[2*e + 1] = r.y;
                }
            }
            load(0, 0);
            load(0, 1);
            step(wide_tag<n == 0>{}, wide_tag<end && STEPS == 1>{}, wide_tag<0>{}, next);
            if constexpr (STEPS > 1) {
                step(wide_tag<0>{}, wide_tag<end>{}, wide_tag<1>{}, next);
            }
            __syncthreads();
        };
        for (int i = first*PARTS; i < nparts; i += PARTS) {
            part(wide_tag<0>{}, i);
            part(wide_tag<1>{}, i + 1);
            if constexpr (PARTS > 2) {
                part(wide_tag<2>{}, i + 2);
                part(wide_tag<3>{}, i + 3);
            }
        }

        put_ratios(factor[0]*F::scale, factor[1]*F::scale);
        __syncthreads();
        const int row = WIDE_ROWS*gr + 2*m;
        const int col = WIDE_COLS*gc + 2*c;
        const int     ncols  = wk.ncols - WIDE_COLS*NC*tc;
        const int64_t stride = first > 0 ? WIDE_ROWS*NR : wk.stride_dst;
        float *       out    = first > 0 ? wk.parts + blockIdx.x*WIDE_SUMS : dst + WIDE_COLS*NC*tc*wk.stride_dst + row0;
#pragma unroll
        for (int e = 0; e < G/2; ++e) {
            const float2 r = get_ratios(e);
#pragma unroll
            for (int j = 0; j < N; ++j) {
#pragma unroll
                for (int o = 0; o < 2; ++o) {
                    if (col + 8*j + o < ncols) {
                        *(float2 *) (out + (col + 8*j + o)*stride + row + 16*e) = make_float2(sum[j][2*e][o]*r.x, sum[j][2*e + 1][o]*r.y);
                    }
                }
            }
        }
        __syncthreads();
    }
}

// adds the parts to the shared tasks, the order of the sums is always the same
static __global__ void tiles_wide_add(float * __restrict__ dst, const wide_work wk, const int nrows, const int nblocks) {
    const int i    = blockDim.x*(blockDim.y*blockIdx.x + threadIdx.y) + threadIdx.x;
    const int n    = i % (WIDE_SUMS/4);
    const int part = i/(WIDE_SUMS/4);
    const int task = wk.nwhole + part;
    const int tc   = task/wk.nrows;
    const int col  = n/(nrows/4);
    if (WIDE_SUMS/nrows*tc + col >= wk.ncols) {
        return;
    }
    float4 * out = (float4 *) (dst + (WIDE_SUMS/nrows*tc + col)*wk.stride_dst + nrows*(task - tc*wk.nrows)) + n % (nrows/4);
    float4   sum = *out;
    for (int b = 1; b < nblocks; ++b) {
        const int pos = wide_share(wk, b, nblocks);
        if (pos > part*wk.nchunks && pos < (part + 1)*wk.nchunks && pos < wide_share(wk, b + 1, nblocks)) {
            const float4 v = ((const float4 *) (wk.parts + b*WIDE_SUMS))[n];
            sum = make_float4(sum.x + v.x, sum.y + v.y, sum.z + v.z, sum.w + v.w);
        }
    }
    *out = sum;
}

template <typename F>
static bool wide_dispatch(const ggml_type type, const F & f) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   f(std::integral_constant<ggml_type, GGML_TYPE_IQ1_S>{});   return true;
        case GGML_TYPE_IQ1_M:   f(std::integral_constant<ggml_type, GGML_TYPE_IQ1_M>{});   return true;
        case GGML_TYPE_IQ2_XXS: f(std::integral_constant<ggml_type, GGML_TYPE_IQ2_XXS>{}); return true;
        case GGML_TYPE_IQ2_XS:  f(std::integral_constant<ggml_type, GGML_TYPE_IQ2_XS>{});  return true;
        case GGML_TYPE_IQ2_S:   f(std::integral_constant<ggml_type, GGML_TYPE_IQ2_S>{});   return true;
        case GGML_TYPE_IQ3_XXS: f(std::integral_constant<ggml_type, GGML_TYPE_IQ3_XXS>{}); return true;
        case GGML_TYPE_IQ3_S:   f(std::integral_constant<ggml_type, GGML_TYPE_IQ3_S>{});   return true;
        case GGML_TYPE_Q2_0:    f(std::integral_constant<ggml_type, GGML_TYPE_Q2_0>{});    return true;
        case GGML_TYPE_Q2_K:    f(std::integral_constant<ggml_type, GGML_TYPE_Q2_K>{});    return true;
        case GGML_TYPE_Q3_K:    f(std::integral_constant<ggml_type, GGML_TYPE_Q3_K>{});    return true;
        default:                return false;
    }
}

bool ggml_cuda_tiles_wide(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    return src0->ne[1] % (WIDE_WARPS*WIDE_ROWS) == 0 && src0->view_src == nullptr && wide_dispatch(src0->type, [](auto) {}) &&
        ggml_is_matrix(src1) && src1->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(src1) && dst->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(dst);
}

size_t ggml_cuda_tiles_wide_size(const ggml_tensor * src1) {
    return (src1->ne[1] + WIDE_COLS - 1)/WIDE_COLS*wide_stride(src1->ne[0]) + WIDE_STEP<32>; // the last loads are for a step after the end
}

size_t ggml_cuda_tiles_wide_parts(const int device) {
    return ggml_cuda_info().devices[device].nsm*WIDE_SUMS*sizeof(float);
}

void ggml_cuda_mul_mat_tiles_wide(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_tiles_wide(src0, src1, dst));
    const int64_t nval    = src0->ne[0];
    const int64_t nrows   = src0->ne[1];
    const int     ncols   = (int) src1->ne[1];
    const int     ngroups = (ncols + WIDE_COLS - 1)/WIDE_COLS;
    const int     nsm     = ggml_cuda_info().devices[ctx.device].nsm;
    const size_t  stride  = wide_stride(nval);
    cudaStream_t  stream  = ctx.stream();

    // src1 as int8 rows
    const char * y = ggml_cuda_wide_rows(dst, stream);
    ggml_cuda_pool_alloc<char> own(ctx.pool());
    if (y == nullptr) {
        own.alloc(ggml_cuda_tiles_wide_size(src1));
        ggml_cuda_wide_convert(src1, own.get(), 1 << wide_order(src0->type), stream);
        y = own.get();
    }
    ggml_cuda_pool_alloc<float> parts(ctx.pool(), ggml_cuda_tiles_wide_parts(ctx.device)/sizeof(float));

    wide_dispatch(src0->type, [&](auto t) {
        constexpr ggml_type type = decltype(t)::value;
        wide_work wk;
        wk.nchunks    = (int) (nval/256);
        wk.stride_dst = dst->nb[1]/sizeof(float);
        wk.stride_y   = stride;
        wk.stride_row = (uint32_t) src0->nb[1];
        wk.lines      = ggml_cuda_tiles_lines(type);
        wk.parts      = parts.get();

        const auto launch = [&](auto kernel, auto nr, auto u, const int first, const int n) {
            constexpr int NR = decltype(nr)::v, U = decltype(u)::v, NC = WIDE_WARPS/NR;
            const int smem = wide_type<type>::size + (4096*(4*U/NR) + 256)*NR + (NR == 1 ? 256 : 0);
            wk.offsets = NR == 1 ? wide_offsets<64>(nval) : wide_offsets<32>(nval);
            wk.nrows  = (int) (nrows/(NR*WIDE_ROWS));
            wk.ntasks = wk.nrows*(n/NC);
            wk.ncols  = ncols - first*WIDE_COLS;
            const int nshared = wk.ntasks % nsm;
            wk.nwhole = 8*nshared < 7*nsm ? wk.ntasks - nshared : wk.ntasks;
            float * out = (float *) dst->data + first*WIDE_COLS*wk.stride_dst;
            CUDA_SET_SHARED_MEMORY_LIMIT(kernel, smem);
            ggml_cuda_kernel_launch(kernel, ggml_cuda_kernel_launch_params(dim3(nsm), dim3(32, WIDE_WARPS, 1), smem, stream),
                (const char *) src0->data, y + first*stride, out, wk);
            if (wk.nwhole < wk.ntasks) {
                constexpr int warps = 8;
                ggml_cuda_kernel_launch(tiles_wide_add, ggml_cuda_kernel_launch_params(dim3((wk.ntasks - wk.nwhole)*(WIDE_SUMS/4/(32*warps))), dim3(32, warps, 1), 0, stream),
                    out, wk, NR*WIDE_ROWS, nsm);
            }
        };
        const int nfull = wide_full_groups(ncols);
        if (nfull > 0) {
            launch(mul_mat_q_tiles_full<type>, wide_tag<1>{}, wide_tag<1>{}, 0, nfull);
        }
        int first = nfull;
        const auto take = [&](auto nr, auto u, const int n) {
            launch(mul_mat_q_tiles<type, decltype(nr)::v, decltype(u)::v>, nr, u, first, n);
            first += n;
        };
        if (ngroups & 4) {
            take(wide_tag<2>{}, wide_tag<1>{}, 4);
        }
        if (ngroups & 2) {
            take(wide_tag<4>{}, wide_tag<1>{}, 2);
        }
        if (ngroups & 1) {
            take(wide_tag<8>{}, wide_tag<2>{}, 1);
        }
    });
}
