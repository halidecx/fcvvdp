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
#ifndef FCVVDP_AVX2_H
#define FCVVDP_AVX2_H

#include <immintrin.h>
#include <string.h>
#include "internal.h"
#include "util.h"

#define CVVDP_VLEN 8
#define CVVDP_DISPATCH_NAME cvvdp_dispatch_avx2
typedef __m256 cv_vec;

static inline cv_vec cv_set1(const float x) { return _mm256_set1_ps(x); }
static inline cv_vec cv_load(const float* p) { return _mm256_loadu_ps(p); }
static inline void cv_store(float* p, const cv_vec v) { _mm256_storeu_ps(p, v); }
static inline cv_vec cv_add(const cv_vec a, const cv_vec b) { return _mm256_add_ps(a, b); }
static inline cv_vec cv_sub(const cv_vec a, const cv_vec b) { return _mm256_sub_ps(a, b); }
static inline cv_vec cv_mul(const cv_vec a, const cv_vec b) { return _mm256_mul_ps(a, b); }
static inline cv_vec cv_mul_s(const cv_vec a, const float s) { return _mm256_mul_ps(a, _mm256_set1_ps(s)); }
static inline cv_vec cv_fma(const cv_vec a, const cv_vec b, const cv_vec c) { return _mm256_fmadd_ps(b, c, a); }
static inline cv_vec cv_fma_s(const cv_vec a, const cv_vec b, const float s) { return _mm256_fmadd_ps(b, _mm256_set1_ps(s), a); }
static inline cv_vec cv_min(const cv_vec a, const cv_vec b) { return _mm256_min_ps(a, b); }
static inline cv_vec cv_max(const cv_vec a, const cv_vec b) { return _mm256_max_ps(a, b); }
static inline cv_vec cv_abs(const cv_vec a) { return _mm256_andnot_ps(_mm256_set1_ps(-0.0f), a); }
static inline cv_vec cv_abd(const cv_vec a, const cv_vec b) { return cv_abs(_mm256_sub_ps(a, b)); }

static inline float cv_hsum(const cv_vec v) {
    __m128 sum = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
    sum = _mm_add_ss(sum, _mm_shuffle_ps(sum, sum, 1));
    return _mm_cvtss_f32(sum);
}

static inline bool cv_any_negative(const cv_vec tag) { return _mm256_movemask_ps(tag) != 0; }
static inline cv_vec cv_if_negative(const cv_vec tag, const cv_vec yes, const cv_vec no) {
    return _mm256_blendv_ps(no, yes, tag);
}

static inline cv_vec cv_rcp(const cv_vec x) {
    const __m256 est = _mm256_rcp_ps(x);
    return _mm256_mul_ps(est, _mm256_fnmadd_ps(x, est, _mm256_set1_ps(2.0f)));
}

static inline cv_vec cv_log2_d2(const cv_vec x) {
    const __m256i xi = _mm256_and_si256(_mm256_castps_si256(x), _mm256_set1_epi32(0x7fffffff));
    const __m256 ef = _mm256_cvtepi32_ps(_mm256_srli_epi32(xi, 23));
    const __m256 m = _mm256_castsi256_ps(
        _mm256_or_si256(_mm256_and_si256(xi, _mm256_set1_epi32(0x007fffff)), _mm256_set1_epi32(0x3f800000)));
    const __m256 lg = _mm256_fmadd_ps(_mm256_set1_ps(-0.344842140f), m, _mm256_set1_ps(2.024647083f));
    return _mm256_add_ps(ef, _mm256_fmadd_ps(lg, m, _mm256_set1_ps(-128.674864491f)));
}

static inline cv_vec cv_pow(const cv_vec x, const float exp_val) {
    const __m256i xi = _mm256_castps_si256(x);
    const __m256 xf = _mm256_cvtepi32_ps(xi);
    const __m256 m = _mm256_castsi256_ps(
        _mm256_or_si256(_mm256_and_si256(xi, _mm256_set1_epi32(0x007fffff)), _mm256_set1_epi32(0x3f800000)));
    const __m256 p_m = _mm256_fmadd_ps(_mm256_set1_ps(exp_val * -0.344842140f), m, _mm256_set1_ps(exp_val * 1.024647083f));
    const __m256 xb0 = _mm256_fmadd_ps(xf, _mm256_set1_ps(exp_val * (1.0f / 8388608.0f)),
        _mm256_fmadd_ps(p_m, m, _mm256_set1_ps(exp_val * -127.674864491f + 127.0f)));
    const __m256 xb = _mm256_max_ps(_mm256_set1_ps(1.1f), _mm256_min_ps(_mm256_set1_ps(253.0f), xb0));
    const __m256 f = _mm256_sub_ps(xb, _mm256_floor_ps(xb));
    const __m256 d = _mm256_fmadd_ps(_mm256_set1_ps(0.344000063f * 8388608.0f), f, _mm256_set1_ps(-0.348952163f * 8388608.0f));
    const __m256 b = _mm256_fmadd_ps(xb, _mm256_set1_ps(8388608.0f), _mm256_set1_ps(0.002475919f * 8388608.0f));
    return _mm256_castsi256_ps(_mm256_cvttps_epi32(_mm256_fmadd_ps(d, f, b)));
}

static inline float cv_log2_scalar(const float x) {
    return _mm_cvtss_f32(_mm256_castps256_ps128(cv_log2_d2(_mm256_set1_ps(x))));
}
static inline float cv_pow_scalar(const float x, const float e) {
    return (x <= 0.0f) ? 0.0f : _mm_cvtss_f32(_mm256_castps256_ps128(cv_pow(_mm256_set1_ps(x), e)));
}

static inline void cv_load_ring2(const cvvdp_ring_t* const p, cv_vec* const lo, cv_vec* const hi) {
    *lo = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)p));
    *hi = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(p + 8)));
}
static inline void cv_store_ring2(cvvdp_ring_t* const p, const cv_vec lo, const cv_vec hi) {
    _mm_storeu_si128((__m128i*)p, _mm256_cvtps_ph(lo, _MM_FROUND_TO_NEAREST_INT));
    _mm_storeu_si128((__m128i*)(p + 8), _mm256_cvtps_ph(hi, _MM_FROUND_TO_NEAREST_INT));
}
static inline cv_vec cv_load_ring1(const cvvdp_ring_t* const p) {
    return _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)p));
}
static inline void cv_store_ring1(cvvdp_ring_t* const p, const cv_vec v) {
    _mm_storeu_si128((__m128i*)p, _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT));
}

CV_INLINE void cv_load_rgb_fmt(const FcvvdpPixFmt fmt, const uint8_t* const src_row,
                               const int x, const float* const u8_lut, const float* const u16_lut,
                               cv_vec* const r, cv_vec* const g, cv_vec* const b)
{
    if (fmt == CVVDP_PIXEL_FORMAT_RGB_FLOAT) {
        const float* const p = (const float*)src_row + x * 3;
        const __m256 v0 = _mm256_loadu_ps(p), v1 = _mm256_loadu_ps(p + 8), v2 = _mm256_loadu_ps(p + 16);
        const __m256 c0 = _mm256_permute2f128_ps(v0, v1, 0x30);
        const __m256 c1 = _mm256_permute2f128_ps(v0, v2, 0x21);
        const __m256 c2 = _mm256_permute2f128_ps(v1, v2, 0x30);
        const __m256 t_rg = _mm256_shuffle_ps(c1, c2, _MM_SHUFFLE(2, 1, 3, 2));
        const __m256 t_gb = _mm256_shuffle_ps(c0, c1, _MM_SHUFFLE(1, 0, 2, 1));
        *r = _mm256_shuffle_ps(c0, t_rg, _MM_SHUFFLE(2, 0, 3, 0));
        *g = _mm256_shuffle_ps(t_gb, t_rg, _MM_SHUFFLE(3, 1, 2, 0));
        *b = _mm256_shuffle_ps(t_gb, c2, _MM_SHUFFLE(3, 0, 3, 1));
    } else if (fmt == CVVDP_PIXEL_FORMAT_RGB_UINT8) {
        const uint8_t* const p = src_row + x * 3;
        *r = _mm256_setr_ps(u8_lut[p[0]], u8_lut[p[3]], u8_lut[p[6]], u8_lut[p[9]],
                            u8_lut[p[12]], u8_lut[p[15]], u8_lut[p[18]], u8_lut[p[21]]);
        *g = _mm256_setr_ps(u8_lut[p[1]], u8_lut[p[4]], u8_lut[p[7]], u8_lut[p[10]],
                            u8_lut[p[13]], u8_lut[p[16]], u8_lut[p[19]], u8_lut[p[22]]);
        *b = _mm256_setr_ps(u8_lut[p[2]], u8_lut[p[5]], u8_lut[p[8]], u8_lut[p[11]],
                            u8_lut[p[14]], u8_lut[p[17]], u8_lut[p[20]], u8_lut[p[23]]);
    } else {
        const uint16_t* const p = (const uint16_t*)src_row + x * 3;
        *r = _mm256_setr_ps(u16_lut[p[0]], u16_lut[p[3]], u16_lut[p[6]], u16_lut[p[9]],
                            u16_lut[p[12]], u16_lut[p[15]], u16_lut[p[18]], u16_lut[p[21]]);
        *g = _mm256_setr_ps(u16_lut[p[1]], u16_lut[p[4]], u16_lut[p[7]], u16_lut[p[10]],
                            u16_lut[p[13]], u16_lut[p[16]], u16_lut[p[19]], u16_lut[p[22]]);
        *b = _mm256_setr_ps(u16_lut[p[2]], u16_lut[p[5]], u16_lut[p[8]], u16_lut[p[11]],
                            u16_lut[p[14]], u16_lut[p[17]], u16_lut[p[20]], u16_lut[p[23]]);
    }
}

CV_INLINE void cv_csf_lut(const float* const lut, const cv_vec lbr,
                          const float l2s, const float l2b,
                          cv_vec* const s0, cv_vec* const s1,
                          cv_vec* const s2, cv_vec* const s3, const int nch)
{
    const __m256 t = _mm256_max_ps(_mm256_setzero_ps(), _mm256_min_ps(_mm256_set1_ps((float)CVVDP_CSF_FINE_SIZE),
        _mm256_fmadd_ps(cv_log2_d2(lbr), _mm256_set1_ps(l2s), _mm256_set1_ps(l2b))));
    const __m256i idx = _mm256_min_epi32(_mm256_cvttps_epi32(t), _mm256_set1_epi32(CVVDP_CSF_FINE_SIZE - 1));
    const __m256 frac = _mm256_sub_ps(t, _mm256_cvtepi32_ps(idx));
    const __m256i offv = _mm256_slli_epi32(idx, 2);
    const __m128i olo = _mm256_castsi256_si128(offv), ohi = _mm256_extracti128_si256(offv, 1);
    const uint64_t a0 = (uint64_t)_mm_cvtsi128_si64(olo), a1 = (uint64_t)_mm_extract_epi64(olo, 1);
    const uint64_t b0 = (uint64_t)_mm_cvtsi128_si64(ohi), b1 = (uint64_t)_mm_extract_epi64(ohi, 1);
    const uint32_t off[8] = {
        (uint32_t)a0, (uint32_t)(a0 >> 32), (uint32_t)a1, (uint32_t)(a1 >> 32),
        (uint32_t)b0, (uint32_t)(b0 >> 32), (uint32_t)b1, (uint32_t)(b1 >> 32),
    };

    __m256 pv[4];
    for (int k = 0; k < 4; k++) {
        const __m256 a = _mm256_loadu_ps(lut + off[k]);
        const __m256 b = _mm256_loadu_ps(lut + off[k + 4]);
        const __m256 lo = _mm256_permute2f128_ps(a, b, 0x20);
        const __m256 hi = _mm256_permute2f128_ps(a, b, 0x31);
        const __m256 fk = (k == 0) ? _mm256_permute_ps(frac, 0x00)
                        : (k == 1) ? _mm256_permute_ps(frac, 0x55)
                        : (k == 2) ? _mm256_permute_ps(frac, 0xAA)
                                   : _mm256_permute_ps(frac, 0xFF);
        pv[k] = _mm256_fmadd_ps(_mm256_sub_ps(hi, lo), fk, lo);
    }
    const __m256 u0 = _mm256_unpacklo_ps(pv[0], pv[1]), u1 = _mm256_unpackhi_ps(pv[0], pv[1]);
    const __m256 u2 = _mm256_unpacklo_ps(pv[2], pv[3]), u3 = _mm256_unpackhi_ps(pv[2], pv[3]);
    *s0 = _mm256_shuffle_ps(u0, u2, _MM_SHUFFLE(1, 0, 1, 0));
    *s1 = _mm256_shuffle_ps(u0, u2, _MM_SHUFFLE(3, 2, 3, 2));
    *s2 = _mm256_shuffle_ps(u1, u3, _MM_SHUFFLE(1, 0, 1, 0));
    if (nch == 4) *s3 = _mm256_shuffle_ps(u1, u3, _MM_SHUFFLE(3, 2, 3, 2));
}

static inline int cv_reduce_h_interior(const float* const src_row, const int src_w,
                                       float* const dst_row, const int dst_w)
{
    const __m256 w0 = _mm256_set1_ps(GAUSS_PYR_KERNEL[0]);
    const __m256 w1 = _mm256_set1_ps(GAUSS_PYR_KERNEL[1]);
    const __m256 w2 = _mm256_set1_ps(GAUSS_PYR_KERNEL[2]);
    int dx = 1;
    (void)dst_w;
    if ((dx << 1) + 30 <= src_w) {
        const float* p = src_row + (dx << 1) - 2;
        const __m256 a0 = _mm256_loadu_ps(p), b0 = _mm256_loadu_ps(p + 8);
        const __m256 t0 = _mm256_permute2f128_ps(a0, b0, 0x20), t1 = _mm256_permute2f128_ps(a0, b0, 0x31);
        __m256 ev0 = _mm256_shuffle_ps(t0, t1, _MM_SHUFFLE(2, 0, 2, 0));
        __m256 od0 = _mm256_shuffle_ps(t0, t1, _MM_SHUFFLE(3, 1, 3, 1));
        for (; (dx << 1) + 30 <= src_w; dx += 8, p += 16) {
            const __m256 a1 = _mm256_loadu_ps(p + 16), b1 = _mm256_loadu_ps(p + 24);
            const __m256 u0 = _mm256_permute2f128_ps(a1, b1, 0x20), u1 = _mm256_permute2f128_ps(a1, b1, 0x31);
            const __m256 ev1 = _mm256_shuffle_ps(u0, u1, _MM_SHUFFLE(2, 0, 2, 0));
            const __m256 od1 = _mm256_shuffle_ps(u0, u1, _MM_SHUFFLE(3, 1, 3, 1));
            const __m256i ev_mid = _mm256_castps_si256(_mm256_permute2f128_ps(ev0, ev1, 0x21));
            const __m256i od_mid = _mm256_castps_si256(_mm256_permute2f128_ps(od0, od1, 0x21));
            const __m256 ev_p1 = _mm256_castsi256_ps(_mm256_alignr_epi8(ev_mid, _mm256_castps_si256(ev0), 4));
            const __m256 ev_p2 = _mm256_castsi256_ps(_mm256_alignr_epi8(ev_mid, _mm256_castps_si256(ev0), 8));
            const __m256 od_p1 = _mm256_castsi256_ps(_mm256_alignr_epi8(od_mid, _mm256_castps_si256(od0), 4));
            __m256 acc = _mm256_mul_ps(ev_p1, w2);
            acc = _mm256_fmadd_ps(_mm256_add_ps(od0, od_p1), w1, acc);
            _mm256_storeu_ps(dst_row + dx, _mm256_fmadd_ps(_mm256_add_ps(ev0, ev_p2), w0, acc));
            ev0 = ev1; od0 = od1;
        }
    }
    return dx;
}

static inline int cv_expand_h_interior(const float* const p, const int n_cnt, float* const h_out) {
    const __m256 v08 = _mm256_set1_ps(0.8f), v01 = _mm256_set1_ps(0.1f), v05 = _mm256_set1_ps(0.5f);
    int i = 0;
    for (; i + 8 <= n_cnt; i += 8) {
        const __m256 s_m1 = _mm256_loadu_ps(p + i), s_0 = _mm256_loadu_ps(p + i + 1), s_p1 = _mm256_loadu_ps(p + i + 2);
        const __m256 even = _mm256_fmadd_ps(_mm256_add_ps(s_m1, s_p1), v01, _mm256_mul_ps(s_0, v08));
        const __m256 odd  = _mm256_mul_ps(_mm256_add_ps(s_0, s_p1), v05);
        const __m256 lo = _mm256_unpacklo_ps(even, odd), hi = _mm256_unpackhi_ps(even, odd);
        _mm256_storeu_ps(h_out + (i << 1),     _mm256_permute2f128_ps(lo, hi, 0x20));
        _mm256_storeu_ps(h_out + (i << 1) + 8, _mm256_permute2f128_ps(lo, hi, 0x31));
    }
    return i;
}

static inline int cv_blur_h_interior(const float* const src_tile, const int x_lo, const int x_start,
                                     int lx, const int interior_lx_end, float* const dst_tile)
{
    const __m256 vw0 = _mm256_set1_ps(CVVDP_BLUR_W0), vw1 = _mm256_set1_ps(CVVDP_BLUR_W1);
    const __m256 vw2 = _mm256_set1_ps(CVVDP_BLUR_W2), vw3 = _mm256_set1_ps(CVVDP_BLUR_W3);
    if (lx + 8 <= interior_lx_end) {
        const float* p = src_tile + ((x_start + lx) - x_lo);
        __m256 v_m8    = _mm256_loadu_ps(p - 8);
        __m256 v_m5    = _mm256_loadu_ps(p - 5);
        __m256 pair_m7 = _mm256_add_ps(_mm256_loadu_ps(p - 7), _mm256_loadu_ps(p - 6));
        __m256 quad_m4 = _mm256_add_ps(_mm256_add_ps(_mm256_loadu_ps(p - 4), _mm256_loadu_ps(p - 3)),
                                       _mm256_add_ps(_mm256_loadu_ps(p - 2), _mm256_loadu_ps(p - 1)));
        __m256 v_0     = _mm256_loadu_ps(p);
        for (; lx + 8 <= interior_lx_end; lx += 8, p += 8) {
            const __m256 v_p1 = _mm256_loadu_ps(p + 1), v_p2 = _mm256_loadu_ps(p + 2);
            const __m256 v_p3 = _mm256_loadu_ps(p + 3), v_p4 = _mm256_loadu_ps(p + 4);
            const __m256 v_p5 = _mm256_loadu_ps(p + 5), v_p6 = _mm256_loadu_ps(p + 6);
            const __m256 v_p7 = _mm256_loadu_ps(p + 7), v_p8 = _mm256_loadu_ps(p + 8);
            const __m256 pair_p1 = _mm256_add_ps(v_p1, v_p2);
            const __m256 pair_p3 = _mm256_add_ps(v_p3, v_p4);
            const __m256 pair_p6 = _mm256_add_ps(v_p6, v_p7);
            const __m256 s0 = _mm256_add_ps(_mm256_add_ps(quad_m4, v_0), _mm256_add_ps(pair_p1, pair_p3));
            const __m256 s1 = _mm256_add_ps(v_m5, v_p5);
            const __m256 s2 = _mm256_add_ps(pair_m7, pair_p6);
            const __m256 s3 = _mm256_add_ps(v_m8, v_p8);
            __m256 acc = _mm256_mul_ps(s0, vw0);
            acc = _mm256_fmadd_ps(s1, vw1, acc);
            acc = _mm256_fmadd_ps(s2, vw2, acc);
            _mm256_storeu_ps(dst_tile + lx, _mm256_fmadd_ps(s3, vw3, acc));
            v_m8 = v_0;
            v_m5 = v_p3;
            pair_m7 = pair_p1;
            quad_m4 = _mm256_add_ps(_mm256_add_ps(v_p4, v_p5), pair_p6);
            v_0 = v_p8;
        }
    }
    return lx;
}

#include "cvvdp_kernels.h"

#endif /* FCVVDP_AVX2_H */
