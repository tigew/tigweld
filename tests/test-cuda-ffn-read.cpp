// matmuls with many columns that read the same input share its 8-bit rows, and the kernel before them can write these rows: the results must stay the same
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-cuda.h"

#include "../ggml/src/ggml-backend-impl.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

struct shape {
    int64_t   n_embd;
    int64_t   n_cols;
    int64_t   n_ff;
    bool      dir;      // the norms after the blocks remove a direction
    bool      other;    // something else reads the input of the attention, so this input needs memory
    ggml_type types[6]; // of q, attention gate, o, ffn gate, ffn up, ffn down

    bool ffn_tiles() const {
        return types[3] != GGML_TYPE_Q4_K; // there are no tiles for this type
    }
};

struct counts {
    int no_memory; // nodes that only a fused kernel computes
    int add;       // nodes with a kernel that writes the rows for the matmuls after it
    int norm;
    int glu;

    bool operator==(const counts & c) const {
        return no_memory == c.no_memory && add == c.add && norm == c.norm && glu == c.glu;
    }
};

typedef std::map<std::string, std::vector<float>> results;

enum mode { MODE_ALONE, MODE_SHARED, MODE_FUSED };

static results run(ggml_backend_t backend, ggml_backend_t cpu, const ggml_backend_cuda_tiles_i * tiles_i, const shape & s, const mode m, counts & n) {
    std::mt19937 rng(1234);
    ggml_init_params params = { ggml_tensor_overhead()*64, nullptr, true };
    ggml_context_ptr ctx_w(ggml_init(params));
    ggml_context_ptr ctx_i(ggml_init(params));
    ggml_init_params params_g = { ggml_tensor_overhead()*256 + ggml_graph_overhead(), nullptr, true };
    ggml_context_ptr ctx_g(ggml_init(params_g));
    ggml_context * ctx = ctx_g.get();

    ggml_tensor * w[7];
    const int64_t n_head = 512;
    const int64_t dims[7][2] = {
        { s.n_embd, n_head }, { s.n_embd, n_head }, { n_head, s.n_embd }, { s.n_embd, s.n_ff }, { s.n_embd, s.n_ff }, { s.n_ff, s.n_embd }, { s.n_ff, s.n_embd },
    };
    for (int i = 0; i < 7; ++i) {
        w[i] = ggml_new_tensor_2d(ctx_w.get(), s.types[std::min(i, 5)], dims[i][0], dims[i][1]);
    }
    ggml_backend_buffer_ptr buf_w(ggml_backend_alloc_ctx_tensors(ctx_w.get(), backend));
    GGML_ASSERT(buf_w);
    ggml_backend_buffer_set_usage(buf_w.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::normal_distribution<float> normal;
    for (ggml_tensor * t : w) {
        constexpr int64_t N_UNIQUE = 32; // quantizing is slow, so the rows repeat
        std::vector<float> values(t->ne[0]*N_UNIQUE);
        for (float & v : values) {
            v = 0.03f*normal(rng);
        }
        const std::vector<float> imatrix(t->ne[0], 1.0f);
        std::vector<char> rows(ggml_nbytes(t));
        ggml_quantize_chunk(t->type, values.data(), rows.data(), 0, N_UNIQUE, t->ne[0], imatrix.data());
        for (int64_t r = N_UNIQUE; r < t->ne[1]; ++r) {
            memcpy(rows.data() + r*t->nb[1], rows.data() + (rng() % N_UNIQUE)*t->nb[1], t->nb[1]);
        }
        ggml_backend_tensor_set(t, rows.data(), 0, rows.size());
    }
    GGML_ASSERT(tiles_i->convert(w, 7) == (s.ffn_tiles() ? 7 : 5));

    std::vector<std::pair<ggml_tensor *, std::vector<float>>> inputs;
    const auto input = [&](const int64_t n_rows, const float mean, const float dev) {
        ggml_tensor * t = ggml_new_tensor_2d(ctx_i.get(), GGML_TYPE_F32, s.n_embd, n_rows);
        std::vector<float> values(ggml_nelements(t));
        for (float & v : values) {
            v = mean + dev*normal(rng);
        }
        inputs.push_back({ t, values });
        return t;
    };
    ggml_tensor * inp = input(s.n_cols, 0.0f, 1.0f);
    ggml_tensor * r1  = input(s.n_cols, 0.0f, 0.3f);
    ggml_tensor * r2  = input(s.n_cols, 0.0f, 0.3f);
    ggml_tensor * gamma[4];
    for (ggml_tensor *& g : gamma) {
        g = input(1, 1.0f, 0.2f);
    }
    ggml_tensor * dir = input(1, 0.0f, 1.0f/std::sqrt((float) s.n_embd));
    ggml_backend_buffer_ptr buf_i(ggml_backend_alloc_ctx_tensors(ctx_i.get(), backend));
    GGML_ASSERT(buf_i);
    for (const auto & i : inputs) {
        ggml_backend_tensor_set(i.first, i.second.data(), 0, ggml_nbytes(i.first));
    }

    ggml_cgraph * gf = ggml_new_graph(ctx);
    std::map<std::string, ggml_tensor *> outputs;
    const auto output = [&](const char * name, ggml_tensor * t) {
        ggml_set_output(t);
        outputs[name] = t;
    };
    const auto norm = [&](ggml_tensor * x, ggml_tensor * g, const bool with_dir) {
        return ggml_mul(ctx, with_dir ? ggml_rms_norm_dir(ctx, x, dir, 1e-5f, 1.0f) : ggml_rms_norm(ctx, x, 1e-5f), g);
    };
    // the end of the FFN before
    ggml_tensor * l0  = ggml_add(ctx, norm(ggml_add(ctx, r1, r2), gamma[0], s.dir), inp);
    ggml_tensor * cur = norm(l0, gamma[1], false);
    ggml_build_forward_expand(gf, cur);
    // like an attention: two matmuls read the input
    ggml_tensor * q    = ggml_mul_mat(ctx, w[0], cur);
    ggml_tensor * gate = ggml_mul_mat(ctx, w[1], cur);
    ggml_build_forward_expand(gf, q);
    ggml_build_forward_expand(gf, gate);
    output("q", q);
    if (s.other) {
        ggml_tensor * other = ggml_scale(ctx, cur, 2.0f);
        ggml_build_forward_expand(gf, other);
        output("other", other);
    }
    ggml_tensor * o = ggml_mul_mat(ctx, w[2], ggml_add(ctx, q, gate));
    ggml_build_forward_expand(gf, o);
    ggml_tensor * l1 = ggml_add(ctx, norm(o, gamma[2], s.dir), l0);
    output("l1", l1);
    cur = norm(l1, gamma[3], false);
    ggml_build_forward_expand(gf, cur);
    // an FFN in two parts, see llama_ffn_split::build
    ggml_tensor * x[2];
    for (ggml_tensor *& y : x) {
        ggml_tensor * up       = ggml_mul_mat(ctx, w[4], cur);
        ggml_tensor * ffn_gate = ggml_mul_mat(ctx, w[3], cur);
        y = ggml_swiglu_split(ctx, ffn_gate, up);
        ggml_build_forward_expand(gf, ffn_gate);
        ggml_build_forward_expand(gf, y);
    }
    ggml_tensor * a = ggml_mul_mat(ctx, w[5], x[1]);
    ggml_build_forward_expand(gf, a);
    ggml_tensor * b = ggml_mul_mat(ctx, w[6], x[0]);
    ggml_build_forward_expand(gf, b);
    ggml_tensor * res = ggml_add(ctx, a, b);
    output("ffn", res);
    ggml_build_forward_expand(gf, res);

    ggml_backend_buffer_ptr buf_g;
    ggml_backend_sched_ptr  sched;
    if (m == MODE_ALONE) {
        // nothing prepares the graph, so each matmul makes its own rows
        buf_g.reset(ggml_backend_alloc_ctx_tensors(ctx, backend));
        GGML_ASSERT(buf_g);
        GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
    } else {
        ggml_backend_t backends[] = { backend, cpu };
        sched.reset(ggml_backend_sched_new(backends, nullptr, 2, ggml_graph_size(gf), false, false));
        if (m == MODE_SHARED) {
            // a callback can ask for each tensor, so all of them need their memory
            ggml_backend_sched_set_eval_callback(sched.get(), [](ggml_tensor *, bool ask, void *) { return !ask; }, nullptr);
        }
        GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), gf));
        // the second time the recorded graph runs
        for (int i = 0; i < 2; ++i) {
            GGML_ASSERT(ggml_backend_sched_graph_compute(sched.get(), gf) == GGML_STATUS_SUCCESS);
        }
    }

    n = {};
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        const ggml_tensor * node = ggml_graph_node(gf, i);
        n.no_memory += node->data == GGML_BACKEND_NO_MEMORY;
        n.add       += node->op == GGML_OP_ADD      && node->extra != nullptr;
        n.norm      += node->op == GGML_OP_RMS_NORM && node->extra != nullptr;
        n.glu       += node->op == GGML_OP_GLU      && node->extra != nullptr;
    }

    results out;
    for (const auto & t : outputs) {
        out[t.first].resize(ggml_nelements(t.second));
        ggml_backend_tensor_get(t.second, out[t.first].data(), 0, ggml_nbytes(t.second));
    }
    return out;
}

int main() {
    ggml_backend_load_all();
    ggml_backend_dev_t dev = nullptr;
    const ggml_backend_cuda_tiles_i * tiles_i = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count() && tiles_i == nullptr; ++i) {
        dev     = ggml_backend_dev_get(i);
        tiles_i = (const ggml_backend_cuda_tiles_i *) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_cuda_tiles_i");
    }
    if (tiles_i == nullptr) {
        printf("skipped: no CUDA device\n");
        return 0;
    }
    ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
    if (!tiles_i->init(dev, GGML_TYPE_IQ2_XS, 512, 512)) {
        printf("skipped: no tiles on this device\n");
        return 0;
    }
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));

    const shape shapes[] = {
        { 1536, 508, 2048, true,  true,  { GGML_TYPE_IQ2_XS,  GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_S,  GGML_TYPE_IQ2_S,   GGML_TYPE_IQ2_XS,  GGML_TYPE_IQ2_XXS } },
        { 1536, 100, 512,  true,  false, { GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ3_S,  GGML_TYPE_IQ1_M,   GGML_TYPE_IQ1_S,   GGML_TYPE_IQ2_S   } },
        { 1024, 33,  512,  false, true,  { GGML_TYPE_IQ2_S,   GGML_TYPE_IQ2_XS,  GGML_TYPE_IQ1_M,  GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ2_XS  } },
        { 512,  600, 1024, false, false, { GGML_TYPE_Q2_0,    GGML_TYPE_Q2_K,    GGML_TYPE_Q2_K,   GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS,  GGML_TYPE_Q3_K    } },
        // the fusion of two matmuls with a GLU must leave a GLU without memory alone
        { 1024, 64,  512,  false, false, { GGML_TYPE_IQ2_S,   GGML_TYPE_IQ2_XS,  GGML_TYPE_IQ2_S,  GGML_TYPE_Q4_K,    GGML_TYPE_Q4_K,    GGML_TYPE_IQ2_XXS } },
    };
    int n_fail = 0;
    for (const shape & s : shapes) {
        printf("%d values, %d columns, %d neurons\n", (int) s.n_embd, (int) s.n_cols, (int) s.n_ff);
        counts  n[3];
        results res[3];
        for (const mode m : { MODE_ALONE, MODE_SHARED, MODE_FUSED }) {
            res[m] = run(backend.get(), cpu.get(), tiles_i, s, m, n[m]);
        }
        for (const mode m : { MODE_SHARED, MODE_FUSED }) {
            for (const auto & o : res[MODE_ALONE]) {
                const std::vector<float> & x = o.second;
                const std::vector<float> & y = res[m][o.first];
                double sum = 0.0;
                double err = 0.0;
                for (size_t i = 0; i < x.size(); ++i) {
                    sum += (double) x[i]*x[i];
                    err += ((double) x[i] - y[i])*((double) x[i] - y[i]);
                }
                // the same rows give the same bits. A fused kernel can round a single value to the next 8-bit step
                const bool ok = m == MODE_SHARED && s.ffn_tiles() ? memcmp(x.data(), y.data(), x.size()*sizeof(float)) == 0 : err <= 1e-5*sum;
                if (!ok) {
                    printf("%s of %s: NMSE %.1e FAILED\n", m == MODE_SHARED ? "shared rows" : "fused kernels", o.first.c_str(), err/sum);
                    n_fail++;
                }
            }
        }
        // the results of both GLUs and the inputs of the FFN and of the attention
        const counts expected = { 2 + s.ffn_tiles() + !s.other, 1, s.ffn_tiles(), 2 };
        if (!(n[MODE_FUSED] == expected) || !(n[MODE_SHARED] == counts{})) {
            printf("%d nodes without memory, writers: %d ADD, %d RMS_NORM, %d GLU FAILED\n", n[MODE_FUSED].no_memory, n[MODE_FUSED].add, n[MODE_FUSED].norm, n[MODE_FUSED].glu);
            n_fail++;
        }
    }
    printf("%d failed\n", n_fail);
    return n_fail > 0;
}
