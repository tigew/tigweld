// weights in tiles must give the exact product with an input of 8-bit blocks
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static std::vector<float> mul_mat(ggml_backend_t backend, ggml_tensor * weights, const std::vector<float> & input) {
    const int64_t n_cols = input.size()/weights->ne[0];
    ggml_init_params params = { ggml_tensor_overhead()*2 + ggml_graph_overhead(), nullptr, true };
    ggml_context_ptr ctx(ggml_init(params));
    ggml_tensor * inp = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, weights->ne[0], n_cols);
    ggml_tensor * out = ggml_mul_mat(ctx.get(), weights, inp);
    ggml_cgraph * gf  = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, out);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    GGML_ASSERT(buf);

    ggml_backend_tensor_set(inp, input.data(), 0, ggml_nbytes(inp));
    GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
    std::vector<float> res(weights->ne[1]*n_cols);
    ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
    return res;
}

// input in blocks of 32 values with 8 bits and a scale of 16 bits, as the kernels use it. The first n_64 values are in blocks of 64
static std::vector<double> quantize(const std::vector<float> & input, size_t n_64 = 0) {
    std::vector<double> res(input.size());
    for (size_t i = 0, n_block; i < input.size(); i += n_block) {
        n_block = i < n_64 ? 64 : 32;
        float max = 0.0f;
        for (size_t j = i; j < i + n_block; ++j) {
            max = std::max(max, std::fabs(input[j]));
        }
        const float scale    = max/127.0f;
        const float scale_16 = i < n_64 ? ggml_bf16_to_fp32(ggml_fp32_to_bf16(scale)) : ggml_fp16_to_fp32(ggml_fp32_to_fp16(scale));
        for (size_t j = i; j < i + n_block; ++j) {
            res[j] = std::round(input[j]*(1.0f/(i < n_64 ? scale_16 : scale)))*(double) scale_16;
        }
    }
    return res;
}

static std::vector<double> mul_rows(const std::vector<float> & rows, const double * column, int64_t n_values) {
    std::vector<double> res(rows.size()/n_values);
    for (size_t r = 0; r < res.size(); ++r) {
        for (int64_t i = 0; i < n_values; ++i) {
            res[r] += rows[r*n_values + i]*column[i];
        }
    }
    return res;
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

    std::mt19937 rng(1234);
    const auto random = [&](size_t n) {
        std::normal_distribution<float> dist;
        std::vector<float> res(n);
        for (float & v : res) {
            v = dist(rng);
        }
        return res;
    };

    int n_fail = 0;
    for (const ggml_type type : { GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_Q2_0, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K }) {
        // the last shape has more tiles in a row than the kernel has warps, and more rows than fit in the shared memory at once
        std::vector<std::pair<int64_t, int64_t>> shapes = { { 1024, 64 }, { 4096, 808 }, { 8704, 6656 } };
        if (type == GGML_TYPE_Q3_K) {
            shapes.push_back({ 33280, 6656 });
            shapes.push_back({ 6656, 16384 });
        }
        for (const auto & [n_values, n_rows] : shapes) {
            // quantizing is slow, so the rows repeat
            constexpr int64_t N_UNIQUE = 32;
            const size_t row_size = ggml_row_size(type, n_values);
            const auto data = random(n_values*N_UNIQUE);
            const std::vector<float> imatrix(n_values, 1.0f);
            std::vector<char> unique(row_size*N_UNIQUE);
            ggml_quantize_chunk(type, data.data(), unique.data(), 0, N_UNIQUE, n_values, imatrix.data());
            std::vector<float> values(n_values*N_UNIQUE);
            ggml_get_type_traits(type)->to_float(unique.data(), values.data(), values.size());

            std::vector<char>    rows(row_size*n_rows);
            std::vector<int64_t> row_ids(n_rows);
            for (int64_t i = 0; i < n_rows; ++i) {
                row_ids[i] = rng() % N_UNIQUE;
                memcpy(rows.data() + i*row_size, unique.data() + row_ids[i]*row_size, row_size);
            }

            ggml_init_params params = { ggml_tensor_overhead()*2, nullptr, true };
            ggml_context_ptr ctx(ggml_init(params));
            ggml_tensor * usual = ggml_new_tensor_2d(ctx.get(), type, n_values, n_rows);
            ggml_tensor * tiles = ggml_new_tensor_2d(ctx.get(), type, n_values, n_rows);
            ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()));
            GGML_ASSERT(buf);
            ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            ggml_backend_tensor_set(usual, rows.data(), 0, rows.size());
            ggml_backend_tensor_set(tiles, rows.data(), 0, rows.size());
            GGML_ASSERT(tiles_i->convert(&tiles, 1) == 1);
            // the kernel for many columns rounds the weights, only those of Q3_K are bytes already. The columns are in groups of 64, and 8, 4, 2 or 1 of these at a time
            const bool wide = n_rows % 512 == 0;
            std::vector<int> columns = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 32, 33, 512 };
            if (wide) {
                columns.insert(columns.end(), { 64, 100, 200, 420, 501, 700, 1000 });
            }
            for (const int n_cols : columns) {
                const auto input = random(n_values*n_cols);
                const auto res   = mul_mat(backend.get(), tiles, input);
                if (n_cols > 32) {
                    const auto expected = mul_mat(backend.get(), usual, input);
                    // 8 groups at a time have a scale for 64 values
                    const auto input_q = quantize(input, wide ? (n_cols + 63)/512*512*n_values : 0);
                    double sum     = 0.0;
                    double err     = 0.0;
                    double err_def = 0.0;
                    for (int64_t c = 0; c < n_cols; ++c) {
                        const auto prod = wide ? mul_rows(values, input_q.data() + c*n_values, n_values) : std::vector<double>();
                        for (int64_t r = 0; r < n_rows; ++r) {
                            const double x = res[c*n_rows + r];
                            const double y = expected[c*n_rows + r];
                            sum += y*y;
                            err += (x - y)*(x - y);
                            if (wide) {
                                err_def += (x - prod[row_ids[r]])*(x - prod[row_ids[r]]);
                            }
                        }
                    }
                    // the others use the usual order again, in parts of the rows. The sums can be in another order then
                    bool ok = err <= 1e-12*sum;
                    if (wide) {
                        // only the rounding of the weights is left
                        ok = type == GGML_TYPE_Q3_K ? err_def <= 2e-6*sum : err_def <= 1.3e-4*sum && err > 1e-7*sum;
                    }
                    if (!ok) {
                        printf("%s, %d x %d, %d columns: NMSE %.1e, to the usual kernel %.1e FAILED\n", ggml_type_name(type), (int) n_values, (int) n_rows, n_cols, err_def/sum, err/sum);
                        n_fail++;
                    }
                    continue;
                }
                const auto input_q = quantize(input);
                double err_max = 0.0;
                for (int64_t c = 0; c < n_cols; ++c) {
                    const auto prod = mul_rows(values, input_q.data() + c*n_values, n_values);
                    double sum = 0.0;
                    for (const double y : prod) {
                        sum += y*y;
                    }
                    for (int64_t r = 0; r < n_rows; ++r) {
                        const double err = std::fabs(res[c*n_rows + r] - prod[row_ids[r]])/std::sqrt(sum/N_UNIQUE);
                        err_max = err_max < err || std::isnan(err) ? err : err_max; // keeps NaN
                    }
                }
                // one input value can be rounded the other way, that counts more in a short row
                if (!(err_max < 0.1/std::sqrt(n_values))) {
                    printf("%s, %d x %d, %d columns: error %.1e FAILED\n", ggml_type_name(type), (int) n_values, (int) n_rows, n_cols, err_max);
                    n_fail++;
                }
            }
        }
        printf("%s done, %d failed\n", ggml_type_name(type), n_fail);
        fflush(stdout);
    }
    return n_fail > 0;
}
