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
#ifndef FCVVDP_NEON_H
#define FCVVDP_NEON_H

#include <arm_neon.h>
#include <string.h>
#include "internal.h"
#include "util.h"

#define CVVDP_VLEN 4
#define CVVDP_DISPATCH_NAME cvvdp_dispatch_neon
typedef float32x4_t cv_vec;

static inline cv_vec cv_set1(const float x) { return vdupq_n_f32(x); }
static inline cv_vec cv_load(const float* p) { return vld1q_f32(p); }
static inline void cv_store(float* p, const cv_vec v) { vst1q_f32(p, v); }
static inline cv_vec cv_add(const cv_vec a, const cv_vec b) { return vaddq_f32(a, b); }
static inline cv_vec cv_sub(const cv_vec a, const cv_vec b) { return vsubq_f32(a, b); }
static inline cv_vec cv_mul(const cv_vec a, const cv_vec b) { return vmulq_f32(a, b); }
static inline cv_vec cv_mul_s(const cv_vec a, const float s) { return vmulq_n_f32(a, s); }
static inline cv_vec cv_fma(const cv_vec a, const cv_vec b, const cv_vec c) { return vfmaq_f32(a, b, c); }
static inline cv_vec cv_fma_s(const cv_vec a, const cv_vec b, const float s) { return vfmaq_n_f32(a, b, s); }
static inline cv_vec cv_min(const cv_vec a, const cv_vec b) { return vminq_f32(a, b); }
static inline cv_vec cv_max(const cv_vec a, const cv_vec b) { return vmaxq_f32(a, b); }
static inline cv_vec cv_abs(const cv_vec a) { return vabsq_f32(a); }
static inline cv_vec cv_abd(const cv_vec a, const cv_vec b) { return vabdq_f32(a, b); }
static inline float cv_hsum(const cv_vec a) { return vaddvq_f32(a); }

static inline bool cv_any_negative(const cv_vec tag) { return vminvq_f32(tag) < 0; }
static inline cv_vec cv_if_negative(const cv_vec tag, const cv_vec yes, const cv_vec no) {
    return vbslq_f32(vcltzq_f32(tag), yes, no);
}

static inline cv_vec cv_rcp(const cv_vec x) {
    const float32x4_t est = vrecpeq_f32(x);
    return vmulq_f32(est, vrecpsq_f32(x, est));
}

/* Degree-2 minimax log2(x) in mantissa m in [1, 2) (2 FMAs) */
static inline cv_vec cv_log2_d2(const cv_vec x) {
    const uint32x4_t xi = vbicq_u32(vreinterpretq_u32_f32(x), vdupq_n_u32(0x80000000u));
    const float32x4_t ef = vcvtq_f32_u32(vshrq_n_u32(xi, 23));
    const float32x4_t m = vreinterpretq_f32_u32(
        vorrq_u32(vandq_u32(xi, vdupq_n_u32(0x007fffffu)), vdupq_n_u32(0x3f800000u)));
    const float32x4_t lg = vfmaq_f32(vdupq_n_f32(2.024647083f), vdupq_n_f32(-0.344842140f), m);
    return vaddq_f32(ef, vfmaq_f32(vdupq_n_f32(-128.674864491f), lg, m));
}

/* Degree-2 minimax pow(x, e) (4 FMAs total) */
static inline cv_vec cv_pow(const cv_vec x, const float exp_val) {
    const float32x4_t lg = cv_log2_d2(x);
    const float32x4_t xb = vmaxq_f32(vdupq_n_f32(1.0f),
        vminq_f32(vdupq_n_f32(253.0f), vfmaq_n_f32(vdupq_n_f32(127.0f), lg, exp_val)));
    const uint32x4_t e = vcvtq_u32_f32(xb);
    const float32x4_t f = vsubq_f32(xb, vcvtq_f32_u32(e));
    const float32x4_t scale = vreinterpretq_f32_u32(vshlq_n_u32(e, 23));
    const float32x4_t p = vfmaq_f32(vdupq_n_f32(1.002475919f),
        vfmaq_f32(vdupq_n_f32(0.651047837f), vdupq_n_f32(0.344000063f), f), f);
    return vmulq_f32(p, scale);
}

static inline float cv_log2_scalar(const float x) {
    return vgetq_lane_f32(cv_log2_d2(vdupq_n_f32(x)), 0);
}

static inline float cv_pow_scalar(const float x, const float e) {
    return (x <= 0.0f) ? 0.0f : vgetq_lane_f32(cv_pow(vdupq_n_f32(x), e), 0);
}

/* 128-bit (8-pixel) and 64-bit (4-pixel) native __fp16 ring/L0 load & store */
static inline void cv_load_ring2(const cvvdp_ring_t* const p, cv_vec* const lo, cv_vec* const hi) {
    const float16x8_t h = vld1q_f16(p);
    *lo = vcvt_f32_f16(vget_low_f16(h));
    *hi = vcvt_f32_f16(vget_high_f16(h));
}
static inline void cv_store_ring2(cvvdp_ring_t* const p, const cv_vec lo, const cv_vec hi) {
    vst1q_f16(p, vcombine_f16(vcvt_f16_f32(lo), vcvt_f16_f32(hi)));
}
static inline cv_vec cv_load_ring1(const cvvdp_ring_t* const p) {
    return vcvt_f32_f16(vld1_f16(p));
}
static inline void cv_store_ring1(cvvdp_ring_t* const p, const cv_vec v) {
    vst1_f16(p, vcvt_f16_f32(v));
}

CV_INLINE void cv_load_rgb_fmt(const FcvvdpPixFmt fmt, const uint8_t* const src_row,
                               const int x, const float* const u8_lut, const float* const u16_lut,
                               cv_vec* const r, cv_vec* const g, cv_vec* const b)
{
    if (fmt == CVVDP_PIXEL_FORMAT_RGB_FLOAT) {
        const float32x4x3_t rgb = vld3q_f32((const float*)src_row + x * 3);
        *r = rgb.val[0]; *g = rgb.val[1]; *b = rgb.val[2];
    } else if (fmt == CVVDP_PIXEL_FORMAT_RGB_UINT8) {
        const uint8_t* const p = src_row + x * 3;
        *r = cv_load((const float[4]){ u8_lut[p[0]], u8_lut[p[3]], u8_lut[p[6]], u8_lut[p[9]] });
        *g = cv_load((const float[4]){ u8_lut[p[1]], u8_lut[p[4]], u8_lut[p[7]], u8_lut[p[10]] });
        *b = cv_load((const float[4]){ u8_lut[p[2]], u8_lut[p[5]], u8_lut[p[8]], u8_lut[p[11]] });
    } else {
        const uint16_t* const p = (const uint16_t*)src_row + x * 3;
        *r = cv_load((const float[4]){ u16_lut[p[0]], u16_lut[p[3]], u16_lut[p[6]], u16_lut[p[9]] });
        *g = cv_load((const float[4]){ u16_lut[p[1]], u16_lut[p[4]], u16_lut[p[7]], u16_lut[p[10]] });
        *b = cv_load((const float[4]){ u16_lut[p[2]], u16_lut[p[5]], u16_lut[p[8]], u16_lut[p[11]] });
    }
}

static inline void cv_csf_lut(const float* const lut, const cv_vec lbr,
                              const float l2s, const float l2b,
                              cv_vec* const s0, cv_vec* const s1,
                              cv_vec* const s2, cv_vec* const s3, const int nch)
{
    const float32x4_t t = vmaxq_f32(vdupq_n_f32(0.0f), vminq_f32(vdupq_n_f32((float)CVVDP_CSF_FINE_SIZE),
        vfmaq_n_f32(vdupq_n_f32(l2b), cv_log2_d2(lbr), l2s)));
    const int32x4_t idx = vminq_s32(vcvtq_s32_f32(t), vdupq_n_s32(CVVDP_CSF_FINE_SIZE - 1));
    const float32x4_t frac = vsubq_f32(t, vcvtq_f32_s32(idx));

    const int i0 = vgetq_lane_s32(idx, 0) * 4, i1 = vgetq_lane_s32(idx, 1) * 4;
    const int i2 = vgetq_lane_s32(idx, 2) * 4, i3 = vgetq_lane_s32(idx, 3) * 4;
    const float32x4_t a0 = vld1q_f32(lut + i0), p0 = vfmaq_laneq_f32(a0, vsubq_f32(vld1q_f32(lut + i0 + 4), a0), frac, 0);
    const float32x4_t a1 = vld1q_f32(lut + i1), p1 = vfmaq_laneq_f32(a1, vsubq_f32(vld1q_f32(lut + i1 + 4), a1), frac, 1);
    const float32x4_t a2 = vld1q_f32(lut + i2), p2 = vfmaq_laneq_f32(a2, vsubq_f32(vld1q_f32(lut + i2 + 4), a2), frac, 2);
    const float32x4_t a3 = vld1q_f32(lut + i3), p3 = vfmaq_laneq_f32(a3, vsubq_f32(vld1q_f32(lut + i3 + 4), a3), frac, 3);

    const float32x4_t t0 = vtrn1q_f32(p0, p1), t1 = vtrn2q_f32(p0, p1);
    const float32x4_t t2 = vtrn1q_f32(p2, p3), t3 = vtrn2q_f32(p2, p3);
    *s0 = vreinterpretq_f32_f64(vzip1q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
    *s1 = vreinterpretq_f32_f64(vzip1q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
    *s2 = vreinterpretq_f32_f64(vzip2q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
    if (nch == 4)
        *s3 = vreinterpretq_f32_f64(vzip2q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
}

static inline int cv_reduce_h_interior(const float* const src_row, const int src_w,
                                       float* const dst_row, const int dst_w)
{
    int dx = 1;
    if (dx < dst_w && (dx << 1) + 14 <= src_w) {
        float32x4x2_t a = vld2q_f32(src_row + (dx << 1) - 2);
        for (; (dx << 1) + 14 <= src_w; dx += 4) {
            const float32x4x2_t b = vld2q_f32(src_row + (dx << 1) + 6);
            float32x4_t acc = vmulq_n_f32(vextq_f32(a.val[0], b.val[0], 1), GAUSS_PYR_KERNEL[2]);
            acc = vfmaq_n_f32(acc, vaddq_f32(a.val[1], vextq_f32(a.val[1], b.val[1], 1)), GAUSS_PYR_KERNEL[1]);
            acc = vfmaq_n_f32(acc, vaddq_f32(a.val[0], vextq_f32(a.val[0], b.val[0], 2)), GAUSS_PYR_KERNEL[0]);
            vst1q_f32(dst_row + dx, acc);
            a = b;
        }
    }
    return dx;
}

static inline int cv_expand_h_interior(const float* const p, const int n_cnt, float* const h_out) {
    int i = 0;
    for (; i + 4 <= n_cnt; i += 4) {
        const float32x4_t s_m1 = vld1q_f32(p + i), s_0 = vld1q_f32(p + i + 1), s_p1 = vld1q_f32(p + i + 2);
        const float32x4_t even = vfmaq_n_f32(vmulq_n_f32(s_0, 0.8f), vaddq_f32(s_m1, s_p1), 0.1f);
        const float32x4_t odd  = vmulq_n_f32(vaddq_f32(s_0, s_p1), 0.5f);
        const float32x4x2_t pair = {{ even, odd }};
        vst2q_f32(h_out + (i << 1), pair);
    }
    return i;
}

static inline int cv_blur_h_interior(const float* const src_tile, const int x_lo, const int x_start,
                                     int lx, const int interior_lx_end, float* const dst_tile)
{
    const int vec_end = interior_lx_end - 4;
    if (lx <= vec_end) {
        int mx = (x_start + lx) - x_lo;
        float32x4_t v0 = vld1q_f32(src_tile + mx - 8), v1 = vld1q_f32(src_tile + mx - 4);
        float32x4_t v2 = vld1q_f32(src_tile + mx),     v3 = vld1q_f32(src_tile + mx + 4);
        float32x4_t p0 = vaddq_f32(v0, vextq_f32(v0, v1, 1));
        float32x4_t p1 = vaddq_f32(v1, vextq_f32(v1, v2, 1));
        float32x4_t p2 = vaddq_f32(v2, vextq_f32(v2, v3, 1));
        float32x4_t q1 = vaddq_f32(p1, vextq_f32(p1, p2, 2));
        for (; lx <= vec_end; lx += 4, mx += 4) {
            const float32x4_t v4 = vld1q_f32(src_tile + mx + 8);
            const float32x4_t p3 = vaddq_f32(v3, vextq_f32(v3, v4, 1));
            const float32x4_t q2 = vaddq_f32(p2, vextq_f32(p2, p3, 2));
            const float32x4_t s0 = vaddq_f32(vaddq_f32(q1, q2), v3);
            const float32x4_t s1 = vaddq_f32(vextq_f32(v0, v1, 3), vextq_f32(v3, v4, 1));
            const float32x4_t s2 = vaddq_f32(vextq_f32(p0, p1, 1), vaddq_f32(vextq_f32(v3, v4, 2), vextq_f32(v3, v4, 3)));
            const float32x4_t s3 = vaddq_f32(v0, v4);
            float32x4_t acc = vmulq_n_f32(s0, CVVDP_BLUR_W0);
            acc = vfmaq_n_f32(acc, s1, CVVDP_BLUR_W1);
            acc = vfmaq_n_f32(acc, s2, CVVDP_BLUR_W2);
            vst1q_f32(dst_tile + lx, vfmaq_n_f32(acc, s3, CVVDP_BLUR_W3));
            v0 = v1; v1 = v2; v2 = v3; v3 = v4;
            p0 = p1; p1 = p2; p2 = p3; q1 = q2;
        }
    }
    return lx;
}

#include "cvvdp_kernels.h"

#endif /* FCVVDP_NEON_H */
