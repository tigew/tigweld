#include "hash.h"

extern "C" {
#include "sha256/sha256.h"
}

#if defined(__x86_64__) && defined(__GNUC__)
#define HASH_SHA256_X86

#include <cpuid.h>
#include <immintrin.h>

#include <cstring>

static bool sha256_x86_supported() {
    unsigned a, b, c, d;
    if (!__get_cpuid(1, &a, &b, &c, &d) || !(c & bit_SSSE3) || !(c & bit_SSE4_1)) {
        return false;
    }
    return __get_cpuid_count(7, 0, &a, &b, &c, &d) && (b & bit_SHA);
}

// blocks of 64 bytes with the SHA instructions of the CPU
__attribute__((target("sha,ssse3,sse4.1")))
static void sha256_x86_blocks(uint32_t * state, const uint8_t * data, size_t n_blocks) {
    alignas(16) static const uint32_t K[64] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    };
    const __m128i swap = _mm_set_epi64x(0x0c0d0e0f08090a0bLL, 0x0405060700010203LL);

    // state is ABCD, EFGH in memory, the instructions take ABEF and CDGH
    __m128i tmp = _mm_shuffle_epi32(_mm_loadu_si128((const __m128i *) (state + 0)), 0xb1);
    __m128i s1  = _mm_shuffle_epi32(_mm_loadu_si128((const __m128i *) (state + 4)), 0x1b);
    __m128i s0  = _mm_alignr_epi8(tmp, s1, 8);
    s1 = _mm_blend_epi16(s1, tmp, 0xf0);

    for (; n_blocks > 0; --n_blocks, data += 64) {
        const __m128i s0_prev = s0;
        const __m128i s1_prev = s1;

        __m128i w[4];
        for (int i = 0; i < 4; ++i) {
            w[i] = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *) (data + 16 * i)), swap);
        }
        for (int i = 0; i < 16; ++i) {
            __m128i & m = w[i & 3];
            if (i >= 4) {
                const __m128i & w12 = w[(i + 1) & 3];
                const __m128i & w8  = w[(i + 2) & 3];
                const __m128i & w4  = w[(i + 3) & 3];
                m = _mm_add_epi32(_mm_sha256msg1_epu32(m, w12), _mm_alignr_epi8(w4, w8, 4));
                m = _mm_sha256msg2_epu32(m, w4);
            }
            const __m128i mk = _mm_add_epi32(m, _mm_load_si128((const __m128i *) (K + 4 * i)));
            s1 = _mm_sha256rnds2_epu32(s1, s0, mk);
            s0 = _mm_sha256rnds2_epu32(s0, s1, _mm_shuffle_epi32(mk, 0x0e));
        }

        s0 = _mm_add_epi32(s0, s0_prev);
        s1 = _mm_add_epi32(s1, s1_prev);
    }

    tmp = _mm_shuffle_epi32(s0, 0x1b);
    s1  = _mm_shuffle_epi32(s1, 0xb1);
    _mm_storeu_si128((__m128i *) (state + 0), _mm_blend_epi16(tmp, s1, 0xf0));
    _mm_storeu_si128((__m128i *) (state + 4), _mm_alignr_epi8(s1, tmp, 8));
}

static void sha256_x86(uint8_t * digest, const uint8_t * data, size_t len) {
    uint32_t state[8] = { 0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19 };

    const size_t n_blocks = len / 64;
    const size_t n_rest   = len % 64;
    sha256_x86_blocks(state, data, n_blocks);

    // the rest, a 1 bit, zeros, and the number of bits in the last 8 bytes
    uint8_t tail[128] = {};
    if (n_rest > 0) {
        memcpy(tail, data + 64 * n_blocks, n_rest);
    }
    tail[n_rest] = 0x80;
    const size_t n_tail = n_rest < 56 ? 1 : 2;
    for (int i = 0; i < 8; ++i) {
        tail[64 * n_tail - 1 - i] = (uint8_t) (((uint64_t) len * 8) >> (8 * i));
    }
    sha256_x86_blocks(state, tail, n_tail);

    for (int i = 0; i < 32; ++i) {
        digest[i] = (uint8_t) (state[i / 4] >> (24 - 8 * (i % 4)));
    }
}
#endif

static std::string to_hex(const unsigned char * digest, size_t len) {
    static const char hex[] = "0123456789abcdef";

    std::string out;
    out.reserve(2*len);
    for (size_t i = 0; i < len; ++i) {
        out += hex[digest[i] >> 4];
        out += hex[digest[i] & 0xf];
    }
    return out;
}

std::array<uint8_t, 32> hash_sha256(const void * data, size_t len) {
    std::array<uint8_t, SHA256_DIGEST_SIZE> digest;
#ifdef HASH_SHA256_X86
    static const bool use_x86 = sha256_x86_supported();
    if (use_x86) {
        sha256_x86(digest.data(), (const uint8_t *) data, len);
        return digest;
    }
#endif
    sha256_hash(digest.data(), (const unsigned char *) data, len);
    return digest;
}

std::string hash_sha256_hex(const void * data, size_t len) {
    const auto digest = hash_sha256(data, len);
    return to_hex(digest.data(), digest.size());
}
