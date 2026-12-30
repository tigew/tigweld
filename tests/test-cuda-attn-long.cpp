// attention for 32 heads with 2 K/V heads, against the sums in FP64: many K/V cells in Q4_0 with the number of visible cells of each token, and many tokens over a window of cells in Q8_0 with a mask
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static constexpr int64_t N_EMBD    = 128;
static constexpr int64_t N_HEAD    = 32;
static constexpr int64_t N_HEAD_KV = 2;

static void set_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, true);
#endif
}

// as in the K/V cache: a row of the matrix is a cell with all heads. With more cells than rows of x, all rows but the first one are used again
struct kv_cells {
    ggml_tensor *      tensor;
    int64_t            n_rows;
    std::vector<char>  data;
    std::vector<float> values;

    kv_cells(ggml_context * ctx, ggml_type type, int64_t n_cells, const std::vector<float> & x) : n_rows(x.size()/(N_EMBD*N_HEAD_KV)) {
        tensor = ggml_new_tensor_2d(ctx, type, N_EMBD*N_HEAD_KV, n_cells);
        const size_t size = tensor->nb[1];
        data.resize(n_cells*size);
        values.resize(x.size());
        ggml_quantize_chunk(tensor->type, x.data(), data.data(), 0, n_rows, N_EMBD*N_HEAD_KV, nullptr);
        ggml_get_type_traits(tensor->type)->to_float(data.data(), values.data(), values.size());
        for (int64_t i = n_rows; i < n_cells; ++i) {
            memcpy(data.data() + i*size, data.data() + (1 + (i - 1) % (n_rows - 1))*size, size);
        }
    }

    int64_t count(int64_t row, int64_t n_cells) const {
        return row >= n_cells ? 0 : row == 0 ? 1 : 1 + (n_cells - 1 - row)/(n_rows - 1);
    }

    ggml_tensor * heads(ggml_context * ctx) const {
        ggml_tensor * view = ggml_view_3d(ctx, tensor, N_EMBD, N_HEAD_KV, tensor->ne[1], ggml_row_size(tensor->type, N_EMBD), tensor->nb[1], 0);
        return ggml_permute(ctx, view, 0, 2, 1, 3);
    }
};

static ggml_tensor * attention(ggml_context * ctx, ggml_tensor * Q, const kv_cells & K, const kv_cells & V, ggml_tensor * mask) {
    return ggml_flash_attn_ext(ctx, Q, K.heads(ctx), V.heads(ctx), mask, 1.0f/std::sqrt(float(N_EMBD)), 0.0f, 0.0f);
}

static bool has_kernel(ggml_backend_dev_t dev) {
    if (ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_cuda_tiles_i") == nullptr) {
        return false; // no CUDA device
    }
    ggml_init_params params = { ggml_tensor_overhead()*16, nullptr, true };
    ggml_context_ptr ctx(ggml_init(params));
    const std::vector<float> x(N_EMBD*N_HEAD_KV*256);
    const kv_cells K(ctx.get(), GGML_TYPE_Q4_0, 256, x);
    const kv_cells V(ctx.get(), GGML_TYPE_Q4_0, 256, x);
    ggml_tensor * q    = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, N_EMBD, 1, N_HEAD);
    ggml_tensor * mask = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 1, 1);
    return ggml_backend_dev_supports_op(dev, attention(ctx.get(), q, K, V, mask));
}

// the cells that a token sees: the first ones, or the newest ones of a ring if there is a window. With two chats in the cache every second token sees the cells of the other one
struct view {
    int64_t n_cells;
    int64_t n_window;
    int64_t n_chat; // cells of the first chat, 0: there is only one
    std::vector<int32_t> lens; // for each token

    bool sees(int64_t token, int64_t cell) const {
        if (n_chat > 0) {
            return (cell >= n_chat) == (token % 2 == 1);
        }
        return n_window == 0 ? cell < lens[token] : (lens[token] - 1 - cell % n_cells + n_cells) % n_cells < n_window;
    }
};

static double error(const std::vector<float> & Q, const kv_cells & K, const kv_cells & V, const view & w, const std::vector<float> & out) {
    if (!std::all_of(out.begin(), out.end(), [](float x) { return std::isfinite(x); })) {
        return NAN;
    }
    const int64_t n_tokens = w.lens.size();
    const int64_t step     = 1 + n_tokens/16; // not all tokens, each head starts at another one
    double err = 0.0;
    double ref = 0.0;
    std::vector<double> score;
    for (int64_t h = 0; h < N_HEAD; ++h) {
        const int64_t h_kv = h/(N_HEAD/N_HEAD_KV);
        for (int64_t j = h % step; j < n_tokens; j += step) {
            const float * q = &Q[(h*n_tokens + j)*N_EMBD];
            const auto count = [&](int64_t i) { return w.n_window == 0 ? K.count(i, w.lens[j]) : w.sees(j, i) ? 1 : 0; };
            const int64_t n_rows = w.n_window == 0 ? std::min<int64_t>(w.lens[j], K.n_rows) : K.n_rows;
            score.assign(n_rows, 0.0);
            double max = -INFINITY;
            for (int64_t i = 0; i < n_rows; ++i) {
                const float * k = &K.values[(i*N_HEAD_KV + h_kv)*N_EMBD];
                for (int64_t d = 0; d < N_EMBD; ++d) {
                    score[i] += double(q[d])*k[d]/std::sqrt(double(N_EMBD));
                }
                max = count(i) > 0 ? std::max(max, score[i]) : max;
            }
            double sum = 0.0;
            double y[N_EMBD] = {};
            for (int64_t i = 0; i < n_rows; ++i) {
                const double  p = count(i) > 0 ? std::exp(score[i] - max)*count(i) : 0.0;
                const float * v = &V.values[(i*N_HEAD_KV + h_kv)*N_EMBD];
                sum += p;
                for (int64_t d = 0; d < N_EMBD; ++d) {
                    y[d] += p*v[d];
                }
            }
            for (int64_t d = 0; d < N_EMBD; ++d) {
                const double diff = out[(j*N_HEAD + h)*N_EMBD + d] - y[d]/sum;
                err += diff*diff;
                ref += y[d]/sum*(y[d]/sum);
            }
        }
    }
    return err/ref;
}

int main() {
    set_env("TIGWELD_FATTN_Q4",     "2");
    set_env("TIGWELD_FATTN_LONG",   "1");
    set_env("TIGWELD_FATTN_WINDOW", "9");

    ggml_backend_load_all();
    ggml_backend_ptr backend;
    for (size_t i = 0; i < ggml_backend_dev_count() && !backend; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (has_kernel(dev)) {
            backend.reset(ggml_backend_dev_init(dev, nullptr));
        }
    }
    if (!backend) {
        printf("skipped: no device with this kernel\n");
        return 0;
    }

    // scores: random, larger from cell to cell, all weight on the first cells, even with a large V (sums near the limit of FP16), one strong cell before many weak ones, two chats of which the second one has very low scores
    enum { RANDOM, GROW, FIRST, EVEN, TAIL, CHATS };
    struct test_case {
        int64_t n_cells;
        int64_t n_tokens;
        int64_t n_last; // cells that the last token sees
        int     scores;
        double  max_error = 1e-3;
        int64_t n_window  = 0; // 0: Q4_0 and the number of cells, else Q8_0 and a mask
    };
    // other kernels need a multiple of 256 cells. There is one kernel for up to 8 tokens and one for more
    // FIRST has the largest errors: few cells get all the weight, so the rounding of K and Q to 8 bits counts most
    std::vector<test_case> cases;
    for (const int64_t n_tokens : { 1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 16, 17, 40, 100 }) {
        cases.push_back({ 1000, n_tokens,  990, RANDOM });
        cases.push_back({ 4100, n_tokens, 4100, RANDOM });
    }
    for (const int64_t n_tokens : { 2, 4, 6, 8, 16, 40 }) {
        cases.push_back({   256, n_tokens,  n_tokens, RANDOM });
        cases.push_back({ 20004, n_tokens,     19990, RANDOM });
        cases.push_back({ 20004, n_tokens,     20004, GROW   });
        cases.push_back({ 20004, n_tokens,     20004, FIRST, 2e-3 });
    }
    // more than one launch, and blocks that work on all cells
    cases.push_back({   700, 650,   700, RANDOM });
    cases.push_back({ 20000, 600, 20000, EVEN   });
    // the block with the strong cell loses a part of the weak ones, so a block must not have all of them
    cases.push_back({ 524288, 512, 524288, TAIL, 5e-3 });
    // a window: tokens that fill a group of 16 and that do not, the ends of the window at different places of the ring
    for (const int64_t n_tokens : { 1, 8, 9, 16, 17, 100, 128, 512 }) {
        for (const int64_t n_last : { 2560, 3000, 4500 }) {
            cases.push_back({ 2560, n_tokens, n_last, RANDOM, 1e-3, 2048 });
        }
        cases.push_back({ 2560, n_tokens, 4000, GROW,  1e-3, 2048 });
        cases.push_back({ 2560, n_tokens, 4000, FIRST, 2e-3, 2048 });
        cases.push_back({ 1024, n_tokens, 5000, RANDOM, 1e-3, 512 });
    }
    cases.push_back({ 8192, 512, 9000, EVEN, 1e-3, 7000 });
    // no other kernel takes this number of cells in Q8_0
    for (const int64_t n_tokens : { 9, 40, 512 }) {
        cases.push_back({ 2592, n_tokens, 3000, RANDOM, 1e-3, 2048 });
    }
    // a new chat: units with few visible cells, and parts of them with none
    cases.push_back({ 2560, 512, 4000, RANDOM, 1e-3, 1  });
    cases.push_back({ 2560, 512, 4000, RANDOM, 1e-3, 40 });
    // some tokens see their first cell long after others of the same unit
    cases.push_back({ 2560, 40,  2560, CHATS, 1e-3, 2560 });
    cases.push_back({ 2560, 512, 2560, CHATS, 1e-3, 2560 });

    int n_fail = 0;
    for (const auto & c : cases) {
        std::mt19937 rng(1234);
        std::normal_distribution<float> dist;

        ggml_init_params params = { ggml_tensor_overhead()*16 + ggml_graph_overhead(), nullptr, true };
        ggml_context_ptr ctx(ggml_init(params));

        const int64_t n_chat = c.scores == CHATS ? 1536 : 0;
        std::vector<float> x(N_EMBD*N_HEAD_KV*std::min<int64_t>(c.n_cells, 32768));
        for (size_t i = 0; i < x.size(); ++i) {
            const int64_t cell = i/(N_EMBD*N_HEAD_KV);
            x[i] = c.scores == EVEN ? (cell < 8 ? 0.0f : 0.177f) : c.scores == TAIL ? (cell == 0 ? 1.256f : 0.0306f) : c.scores == CHATS ? 0.3f*dist(rng) - (cell < n_chat ? 0.0f : 1.5f) :
                dist(rng)*(c.scores == GROW ? 0.05f + 3.0f*cell/c.n_cells : c.scores == FIRST ? (cell < 40 ? 6.0f : 0.05f) : 1.0f);
        }
        const ggml_type type = c.n_window > 0 ? GGML_TYPE_Q8_0 : GGML_TYPE_Q4_0;
        const kv_cells K(ctx.get(), type, c.n_cells, x);
        for (size_t i = 0; i < x.size(); ++i) {
            const float mean = c.scores == EVEN ? 40.0f : c.scores == TAIL && i >= size_t(N_EMBD*N_HEAD_KV) ? 1.0f : 0.0f;
            x[i] = mean + (c.scores == EVEN || c.scores == TAIL ? 0.3f : 1.0f)*dist(rng);
        }
        const kv_cells V(ctx.get(), type, c.n_cells, x);
        std::vector<float> Q(N_EMBD*c.n_tokens*N_HEAD);
        for (float & v : Q) {
            v = c.scores == EVEN || c.scores == TAIL || c.scores == CHATS ? 1.0f : 3.0f*dist(rng);
        }
        view w = { c.n_cells, c.n_window, n_chat, std::vector<int32_t>(c.n_tokens) };
        for (int64_t j = 0; j < c.n_tokens; ++j) {
            w.lens[j] = c.n_last - c.n_tokens + 1 + j;
        }
        std::vector<ggml_fp16_t> bits(c.n_window > 0 ? c.n_cells*c.n_tokens : 0);
        for (size_t i = 0; i < bits.size(); ++i) {
            bits[i] = ggml_fp32_to_fp16(w.sees(i/c.n_cells, i % c.n_cells) ? 0.0f : -INFINITY);
        }

        ggml_tensor * q    = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, N_EMBD, c.n_tokens, N_HEAD);
        ggml_tensor * mask = c.n_window > 0 ? ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, c.n_cells, c.n_tokens) : ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 1, c.n_tokens);
        ggml_tensor * out  = attention(ctx.get(), q, K, V, mask);
        ggml_cgraph * gf   = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(gf, out);
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()));
        GGML_ASSERT(buf);
        ggml_backend_tensor_set(K.tensor, K.data.data(), 0, K.data.size());
        ggml_backend_tensor_set(V.tensor, V.data.data(), 0, V.data.size());
        ggml_backend_tensor_set(q,    Q.data(),    0, ggml_nbytes(q));
        ggml_backend_tensor_set(mask, c.n_window > 0 ? (const void *) bits.data() : w.lens.data(), 0, ggml_nbytes(mask));
        GGML_ASSERT(ggml_backend_graph_compute(backend.get(), gf) == GGML_STATUS_SUCCESS);
        std::vector<float> res(ggml_nelements(out));
        ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));

        const double nmse = error(Q, K, V, w, res);
        bool ok = nmse < c.max_error; // false for NaN
        if (c.n_cells == 2592) {
            // only this kernel needs no memory of its own after the result
            ok = ok && ggml_backend_buft_get_alloc_size(ggml_backend_get_default_buffer_type(backend.get()), out) == ggml_nbytes(out);
        }
        n_fail += !ok;
        printf("%-4s  %s, %5d cells, %3d tokens, the last one sees %5d cells, window %4d, scores %d: error %.2e\n", ok ? "OK" : "FAIL", ggml_type_name(type), int(c.n_cells), int(c.n_tokens), int(c.n_last), int(c.n_window), c.scores, nmse);
    }
    printf("%d failed\n", n_fail);
    return n_fail != 0;
}
