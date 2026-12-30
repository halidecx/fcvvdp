/*
 * Copyright © 2026, Halide Compression, LLC.
 * All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at:
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#ifndef FCVVDP_C_H
#define FCVVDP_C_H

#include <string.h>
#include "internal.h"
#include "util.h"

#define CVVDP_VLEN 1
#define CVVDP_DISPATCH_NAME cvvdp_dispatch_c

static inline float cv_log2_scalar(const float x) {
    union { float f; uint32_t u; } u = { x };
    u.u &= 0x7fffffffu;
    const float ef = (float)(u.u >> 23);
    union { uint32_t u; float f; } mu = { (u.u & 0x007fffffu) | 0x3f800000u };
    const float m = mu.f;
    return ef + (-128.674864491f + m * (2.024647083f - 0.344842140f * m));
}

static inline float cv_pow_scalar(const float x, const float exp_val) {
    if (x <= 0.0f) return 0.0f;
    float xb = fclip(cv_log2_scalar(x) * exp_val + 127.0f, 1.0f, 253.0f);
    const uint32_t e = (uint32_t)xb;
    const float f = xb - (float)e;
    union { uint32_t u; float f; } scale = { e << 23 };
    return (1.002475919f + f * (0.651047837f + 0.344000063f * f)) * scale.f;
}

static inline int cv_reduce_h_interior(const float* src_row, int src_w, float* dst_row, int dst_w) {
    (void)src_row; (void)src_w; (void)dst_row; (void)dst_w; return 1;
}
static inline int cv_expand_h_interior(const float* p, int n_cnt, float* h_out) {
    (void)p; (void)n_cnt; (void)h_out; return 0;
}
static inline int cv_blur_h_interior(const float* src_tile, int x_lo, int x_start,
                                     int lx, int interior_lx_end, float* dst_tile) {
    (void)src_tile; (void)x_lo; (void)x_start; (void)interior_lx_end; (void)dst_tile; return lx;
}

#include "cvvdp_kernels.h"

#endif /* FCVVDP_C_H */
