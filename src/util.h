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
#ifndef FCVVDP_UTIL_H
#define FCVVDP_UTIL_H

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <math.h>

static inline int imin(const int a, const int b) { return a < b ? a : b; }
static inline int imax(const int a, const int b) { return a > b ? a : b; }

static inline int iclip(const int v, const int min, const int max) {
    return v < min ? min : v > max ? max : v;
}

static inline float fclip(const float v, const float min, const float max) {
    return fmin(fmax(v, min), max);
}

static inline float flog10f(const float v) {
    const union { const float d; const uint32_t x; } u = { v };
    const int e = ((u.x >> 23) & 0xff) - 127;
    const uint32_t m = u.x & 0x7fffff;
    const float f = m * (1.0f / 8388608.0f);
    return (e + f) * 0.30102999566f;
}

static inline int cvvdp_reflect(int x, const int size) {
    if (size <= 1) return 0;
    while (x < 0 || x >= size) {
        if (x < 0) x = -x - 1;
        if (x >= size) x = 2 * size - x - 2;
    }
    return x;
}

static inline float* cvvdp_alloc_float(const size_t count) {
    return (float*)calloc(count, sizeof(float));
}

#endif /* FCVVDP_UTIL_H */
