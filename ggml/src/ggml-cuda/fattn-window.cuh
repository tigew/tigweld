#pragma once

#include "common-context.cuh"

// Attention of many tokens over a few thousand K/V cells, for 32 Q heads and 2 K/V heads of 128 values, K and V in Q8_0: the layers with a sliding window.
// TIGWELD_FATTN_WINDOW=n: used from n tokens on, 0 is off.
bool ggml_cuda_flash_attn_ext_window_supported(int device, const ggml_tensor * dst);

void ggml_cuda_flash_attn_ext_window(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
