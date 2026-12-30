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
/* Shared SIMD-parameterized kernel implementations included by cvvdp_{c,neon,avx2}.h. */

#ifndef CVVDP_VLEN
#error "Include a backend header (cvvdp_c.h, cvvdp_neon.h, or cvvdp_avx2.h) first"
#endif

static CV_NOINLINE void cvk_reduce_h(const float* const src_row, const int src_w,
                                     float* const dst_row, const int dst_w)
{
    if (dst_w <= 0) return;
    const float w0 = GAUSS_PYR_KERNEL[0], w1 = GAUSS_PYR_KERNEL[1], w2 = GAUSS_PYR_KERNEL[2];
    dst_row[0] = w2 * src_row[0]
               + w1 * (src_row[cvvdp_reflect(-1, src_w)] + src_row[cvvdp_reflect(1, src_w)])
               + w0 * (src_row[cvvdp_reflect(-2, src_w)] + src_row[cvvdp_reflect(2, src_w)]);
    for (int dx = cv_reduce_h_interior(src_row, src_w, dst_row, dst_w); dx < dst_w; dx++) {
        const int sx = dx << 1;
        if (sx >= 2 && sx + 2 < src_w)
            dst_row[dx] = w2 * src_row[sx] + w1 * (src_row[sx - 1] + src_row[sx + 1]) + w0 * (src_row[sx - 2] + src_row[sx + 2]);
        else
            dst_row[dx] = w2 * src_row[cvvdp_reflect(sx, src_w)]
                        + w1 * (src_row[cvvdp_reflect(sx - 1, src_w)] + src_row[cvvdp_reflect(sx + 1, src_w)])
                        + w0 * (src_row[cvvdp_reflect(sx - 2, src_w)] + src_row[cvvdp_reflect(sx + 2, src_w)]);
    }
}

static inline void cvk_reduce_v_row(
    const float* const r0, const float* const r1, const float* const r2,
    const float* const r3, const float* const r4, float* const dst, const int dst_w)
{
    const float w0 = GAUSS_PYR_KERNEL[0], w1 = GAUSS_PYR_KERNEL[1], w2 = GAUSS_PYR_KERNEL[2];
    int dx = 0;
#if CVVDP_VLEN > 1
    for (; dx + 2 * CVVDP_VLEN <= dst_w; dx += 2 * CVVDP_VLEN) {
        const int d1 = dx + CVVDP_VLEN;
        cv_vec a0 = cv_fma_s(cv_mul_s(cv_load(r2 + dx), w2), cv_add(cv_load(r1 + dx), cv_load(r3 + dx)), w1);
        cv_vec a1 = cv_fma_s(cv_mul_s(cv_load(r2 + d1), w2), cv_add(cv_load(r1 + d1), cv_load(r3 + d1)), w1);
        cv_store(dst + dx, cv_fma_s(a0, cv_add(cv_load(r0 + dx), cv_load(r4 + dx)), w0));
        cv_store(dst + d1, cv_fma_s(a1, cv_add(cv_load(r0 + d1), cv_load(r4 + d1)), w0));
    }
    for (; dx + CVVDP_VLEN <= dst_w; dx += CVVDP_VLEN) {
        cv_vec a0 = cv_fma_s(cv_mul_s(cv_load(r2 + dx), w2), cv_add(cv_load(r1 + dx), cv_load(r3 + dx)), w1);
        cv_store(dst + dx, cv_fma_s(a0, cv_add(cv_load(r0 + dx), cv_load(r4 + dx)), w0));
    }
#endif
    for (; dx < dst_w; dx++)
        dst[dx] = w2 * r2[dx] + w1 * (r1[dx] + r3[dx]) + w0 * (r0[dx] + r4[dx]);
}

static inline void cvk_reduce_v_ring(float* const ring[5], const int base, float* const dst, const int dst_w) {
    cvk_reduce_v_row(ring[base], ring[(base + 1) % 5], ring[(base + 2) % 5],
                     ring[(base + 3) % 5], ring[(base + 4) % 5], dst, dst_w);
}

static inline void cvk_load_rgb_px(const FcvvdpImage* const img, const uint8_t* const src_row,
                                   const int x, const float* const u8_lut, const float* const u16_lut,
                                   float rgb[3])
{
    if (img->format == CVVDP_PIXEL_FORMAT_RGB_FLOAT) {
        const float* const p = (const float*)src_row + x * 3;
        rgb[0] = p[0]; rgb[1] = p[1]; rgb[2] = p[2];
    } else if (img->format == CVVDP_PIXEL_FORMAT_RGB_UINT8) {
        const uint8_t* const p = src_row + x * 3;
        rgb[0] = u8_lut[p[0]]; rgb[1] = u8_lut[p[1]]; rgb[2] = u8_lut[p[2]];
    } else {
        const uint16_t* const p = (const uint16_t*)src_row + x * 3;
        rgb[0] = u16_lut[p[0]]; rgb[1] = u16_lut[p[1]]; rgb[2] = u16_lut[p[2]];
    }
}

#if CVVDP_VLEN > 1
CV_INLINE void cvk_ingest_vec(const FcvvdpPixFmt fmt0, const FcvvdpPixFmt fmt1,
                              const uint8_t* const src0, const uint8_t* const src1,
                              const int x, const bool both_u8, const bool is_hdr,
                              const float* const u8_lut, const float* const u16_lut,
                              const cv_vec vhdr_s, const cv_vec vhdr_m, const cv_vec vpeak,
                              const cv_vec vexp, const cv_vec vsdr_s, const cv_vec voff,
                              cv_vec out0[3], cv_vec out1[3])
{
    cv_vec c0[3], c1[3];
    cv_load_rgb_fmt(fmt0, src0, x, u8_lut, u16_lut, &c0[0], &c0[1], &c0[2]);
    cv_load_rgb_fmt(fmt1, src1, x, u8_lut, u16_lut, &c1[0], &c1[1], &c1[2]);
    if (!both_u8) {
        for (int k = 0; k < 3; k++) {
            if (is_hdr) {
                c0[k] = cv_add(cv_max(vhdr_m, cv_min(vpeak, cv_mul(c0[k], vhdr_s))), voff);
                c1[k] = cv_add(cv_max(vhdr_m, cv_min(vpeak, cv_mul(c1[k], vhdr_s))), voff);
            } else {
                c0[k] = cv_fma(voff, cv_max(cv_set1(0.0f), cv_min(cv_set1(1.0f), cv_mul(c0[k], vexp))), vsdr_s);
                c1[k] = cv_fma(voff, cv_max(cv_set1(0.0f), cv_min(cv_set1(1.0f), cv_mul(c1[k], vexp))), vsdr_s);
            }
        }
    }
    for (int ch = 0; ch < 3; ch++) {
        const float* const m = CVVDP_RGB_TO_DKL + ch * 3;
        out0[ch] = cv_fma_s(cv_fma_s(cv_mul_s(c0[0], m[0]), c0[1], m[1]), c0[2], m[2]);
        out1[ch] = cv_fma_s(cv_fma_s(cv_mul_s(c1[0], m[0]), c1[1], m[1]), c1[2], m[2]);
    }
}

CV_INLINE int cvk_ingest_vec_loop(const FcvvdpPixFmt fmt0, const FcvvdpPixFmt fmt1,
                                  const uint8_t* const src0, const uint8_t* const src1,
                                  const int w, const bool both_u8, const bool is_hdr,
                                  const float* const u8_lut, const float* const u16_lut,
                                  const cv_vec vhdr_s, const cv_vec vhdr_m, const cv_vec vpeak,
                                  const cv_vec vexp, const cv_vec vsdr_s, const cv_vec voff,
                                  float* const row_ref[3], float* const row_dst[3],
                                  cvvdp_ring_t* const l0_r[3], cvvdp_ring_t* const l0_d[3],
                                  const bool store_l0)
{
    int x = 0;
    for (; x + 2 * CVVDP_VLEN <= w; x += 2 * CVVDP_VLEN) {
        cv_vec a0[3], a1[3], b0[3], b1[3];
        cvk_ingest_vec(fmt0, fmt1, src0, src1, x, both_u8, is_hdr, u8_lut, u16_lut, vhdr_s, vhdr_m, vpeak, vexp, vsdr_s, voff, a0, a1);
        cvk_ingest_vec(fmt0, fmt1, src0, src1, x + CVVDP_VLEN, both_u8, is_hdr, u8_lut, u16_lut, vhdr_s, vhdr_m, vpeak, vexp, vsdr_s, voff, b0, b1);
        for (int ch = 0; ch < 3; ch++) {
            if (row_ref) {
                cv_store(row_ref[ch] + x, a0[ch]); cv_store(row_ref[ch] + x + CVVDP_VLEN, b0[ch]);
                cv_store(row_dst[ch] + x, a1[ch]); cv_store(row_dst[ch] + x + CVVDP_VLEN, b1[ch]);
            }
            if (store_l0) {
                cv_store_ring2(l0_r[ch] + x, a0[ch], b0[ch]);
                cv_store_ring2(l0_d[ch] + x, cv_sub(a1[ch], a0[ch]), cv_sub(b1[ch], b0[ch]));
            }
        }
    }
    for (; x + CVVDP_VLEN <= w; x += CVVDP_VLEN) {
        cv_vec a0[3], a1[3];
        cvk_ingest_vec(fmt0, fmt1, src0, src1, x, both_u8, is_hdr, u8_lut, u16_lut, vhdr_s, vhdr_m, vpeak, vexp, vsdr_s, voff, a0, a1);
        for (int ch = 0; ch < 3; ch++) {
            if (row_ref) { cv_store(row_ref[ch] + x, a0[ch]); cv_store(row_dst[ch] + x, a1[ch]); }
            if (store_l0) { cv_store_ring1(l0_r[ch] + x, a0[ch]); cv_store_ring1(l0_d[ch] + x, cv_sub(a1[ch], a0[ch])); }
        }
    }
    return x;
}
#endif

static CV_NOINLINE void cvk_ingest_single_row(const CvvdpIngestTaskData* const data, const int y,
                                              float* const row_ref[3], float* const row_dst[3], const bool store_l0)
{
    const int w = data->width;
    const float Y_peak = data->display->max_luminance, Y_black = data->display->black_level;
    const float offset = Y_black + data->display->refl_level, exposure = data->display->exposure;
    const float sdr_scale = Y_peak - Y_black, hdr_min = fmaxf(0.005f, Y_black), hdr_scale = 100.0f * exposure;
    const bool is_hdr = data->is_hdr, to_ring = data->write_to_ring;
    const FcvvdpPixFmt fmt0 = data->img[0]->format, fmt1 = data->img[1]->format;
    const bool both_u8 = (fmt0 == CVVDP_PIXEL_FORMAT_RGB_UINT8 && fmt1 == CVVDP_PIXEL_FORMAT_RGB_UINT8);
    const bool both_f32 = (fmt0 == CVVDP_PIXEL_FORMAT_RGB_FLOAT && fmt1 == CVVDP_PIXEL_FORMAT_RGB_FLOAT);
    const uint8_t* const src0 = (const uint8_t*)data->img[0]->data + (size_t)y * data->stride[0];
    const uint8_t* const src1 = (const uint8_t*)data->img[1]->data + (size_t)y * data->stride[1];
    const size_t ro = (size_t)y * w;
    cvvdp_ring_t* const l0_r[3] = { (to_ring ? data->ring_y[0] : data->dst_ref[0]) + ro,
                                    (to_ring ? data->ring_rg[0] : data->dst_ref[1]) + ro,
                                    (to_ring ? data->ring_yv[0] : data->dst_ref[2]) + ro };
    cvvdp_ring_t* const l0_d[3] = { (to_ring ? data->ring_y[1] : data->dst_del[0]) + ro,
                                    (to_ring ? data->ring_rg[1] : data->dst_del[1]) + ro,
                                    (to_ring ? data->ring_yv[1] : data->dst_del[2]) + ro };
    const float* const u8_lut = both_u8 ? data->disp_u8_lut : data->srgb_u8_lut;

    int x = 0;
#if CVVDP_VLEN > 1
    const cv_vec vexp = cv_set1(exposure), vsdr_s = cv_set1(sdr_scale), vhdr_s = cv_set1(hdr_scale);
    const cv_vec vhdr_m = cv_set1(hdr_min), vpeak = cv_set1(Y_peak), voff = cv_set1(offset);
    if (both_u8) {
        x = cvk_ingest_vec_loop(CVVDP_PIXEL_FORMAT_RGB_UINT8, CVVDP_PIXEL_FORMAT_RGB_UINT8, src0, src1, w, true, false,
                                u8_lut, data->srgb_u16_lut, vhdr_s, vhdr_m, vpeak, vexp, vsdr_s, voff, row_ref, row_dst, l0_r, l0_d, store_l0);
    } else if (both_f32) {
        x = cvk_ingest_vec_loop(CVVDP_PIXEL_FORMAT_RGB_FLOAT, CVVDP_PIXEL_FORMAT_RGB_FLOAT, src0, src1, w, false, is_hdr,
                                u8_lut, data->srgb_u16_lut, vhdr_s, vhdr_m, vpeak, vexp, vsdr_s, voff, row_ref, row_dst, l0_r, l0_d, store_l0);
    } else {
        for (; x + CVVDP_VLEN <= w; x += CVVDP_VLEN) {
            cv_vec a0[3], a1[3];
            cvk_ingest_vec(fmt0, fmt1, src0, src1, x, false, is_hdr, u8_lut, data->srgb_u16_lut, vhdr_s, vhdr_m, vpeak, vexp, vsdr_s, voff, a0, a1);
            for (int ch = 0; ch < 3; ch++) {
                if (row_ref) { cv_store(row_ref[ch] + x, a0[ch]); cv_store(row_dst[ch] + x, a1[ch]); }
                if (store_l0) { cv_store_ring1(l0_r[ch] + x, a0[ch]); cv_store_ring1(l0_d[ch] + x, cv_sub(a1[ch], a0[ch])); }
            }
        }
    }
#endif
    CV_NO_UNROLL
    for (; x < w; x++) {
        float c0[3], c1[3];
        cvk_load_rgb_px(data->img[0], src0, x, u8_lut, data->srgb_u16_lut, c0);
        cvk_load_rgb_px(data->img[1], src1, x, u8_lut, data->srgb_u16_lut, c1);
        if (!both_u8) {
            for (int k = 0; k < 3; k++) {
                c0[k] = is_hdr ? (fmaxf(hdr_min, fminf(Y_peak, c0[k] * hdr_scale)) + offset) : (fclip(c0[k] * exposure, 0.0f, 1.0f) * sdr_scale + offset);
                c1[k] = is_hdr ? (fmaxf(hdr_min, fminf(Y_peak, c1[k] * hdr_scale)) + offset) : (fclip(c1[k] * exposure, 0.0f, 1.0f) * sdr_scale + offset);
            }
        }
        for (int ch = 0; ch < 3; ch++) {
            const float* const m = CVVDP_RGB_TO_DKL + ch * 3;
            const float v0 = m[0] * c0[0] + m[1] * c0[1] + m[2] * c0[2];
            const float v1 = m[0] * c1[0] + m[1] * c1[1] + m[2] * c1[2];
            if (row_ref) { row_ref[ch][x] = v0; row_dst[ch][x] = v1; }
            if (store_l0) { l0_r[ch][x] = cvvdp_f32_to_ring(v0); l0_d[ch][x] = cvvdp_f32_to_ring(v1 - v0); }
        }
    }
}

static void cvk_ingest_rows(const CvvdpIngestTaskData* const data,
                            const int start, const int end, const int worker_id)
{
    if (data->write_to_ring || !data->red_l1_ref[0]) {
        for (int y = start; y < end; y++) cvk_ingest_single_row(data, y, NULL, NULL, true);
        return;
    }
    const int w = data->width, h = data->height, w1 = (w + 1) >> 1, h1 = (h + 1) >> 1;
    float* cur = data->worker_scratch[worker_id];
    float* row_ref[3] = { cur, cur + w, cur + 2 * w }; cur += 3 * w;
    float* row_dst[3] = { cur, cur + w, cur + 2 * w }; cur += 3 * w;
    float* ring_ref[3][5], *ring_dst[3][5];
    for (int ch = 0; ch < 3; ch++) {
        for (int k = 0; k < 5; k++) { ring_ref[ch][k] = cur; cur += w1; }
        for (int k = 0; k < 5; k++) { ring_dst[ch][k] = cur; cur += w1; }
    }
    for (int sid = start; sid < end; sid++) {
        const int dy_start = cvvdp_strip_boundary(sid, h1, data->num_strips);
        const int dy_end = cvvdp_strip_boundary(sid + 1, h1, data->num_strips);
        if (dy_start >= dy_end) continue;
        const int own_lo = dy_start << 1, own_hi = imin(h, dy_end << 1);
        int base = 0;
        for (int dy = dy_start; dy < dy_end; dy++) {
            const int n_add = (dy == dy_start) ? 5 : 2;
            const int r0_sy = (dy == dy_start) ? ((dy_start << 1) - 2) : ((dy << 1) + 1);
            for (int step = 0; step < n_add; step++) {
                const int raw_sy = r0_sy + step, slot = (dy == dy_start) ? step : base;
                cvk_ingest_single_row(data, cvvdp_reflect(raw_sy, h), row_ref, row_dst, raw_sy >= own_lo && raw_sy < own_hi);
                for (int ch = 0; ch < 3; ch++) {
                    cvk_reduce_h(row_ref[ch], w, ring_ref[ch][slot], w1);
                    cvk_reduce_h(row_dst[ch], w, ring_dst[ch][slot], w1);
                }
                if (dy > dy_start) base = (base + 1) % 5;
            }
            for (int ch = 0; ch < 3; ch++) {
                cvk_reduce_v_ring(ring_ref[ch], base, data->red_l1_ref[ch] + (size_t)dy * w1, w1);
                cvk_reduce_v_ring(ring_dst[ch], base, data->red_l1_dst[ch] + (size_t)dy * w1, w1);
            }
        }
    }
}

static CV_NOINLINE void cvk_temporal_fir1(
    const cvvdp_ring_t* const* const frames, const size_t src_off,
    const float* const w0, const int num_taps, const int w,
    const bool owned, const bool accum,
    float* const row_a, cvvdp_ring_t* const out_a)
{
    int x = 0;
#if CVVDP_VLEN >= 4
    for (; x + 4 * CVVDP_VLEN <= w; x += 4 * CVVDP_VLEN) {
        cv_vec v0, v1, v2, v3;
        cv_load_ring2(frames[0] + src_off + x, &v0, &v1);
        cv_load_ring2(frames[0] + src_off + x + 2 * CVVDP_VLEN, &v2, &v3);
        cv_vec a0 = cv_mul_s(v0, w0[0]), a1 = cv_mul_s(v1, w0[0]), a2 = cv_mul_s(v2, w0[0]), a3 = cv_mul_s(v3, w0[0]);
        for (int k = 1; k < num_taps; k++) {
            const float wk = w0[k];
            cv_load_ring2(frames[k] + src_off + x, &v0, &v1);
            cv_load_ring2(frames[k] + src_off + x + 2 * CVVDP_VLEN, &v2, &v3);
            a0 = cv_fma_s(a0, v0, wk); a1 = cv_fma_s(a1, v1, wk);
            a2 = cv_fma_s(a2, v2, wk); a3 = cv_fma_s(a3, v3, wk);
        }
        if (owned) { cv_store_ring2(out_a + x, a0, a1); cv_store_ring2(out_a + x + 2 * CVVDP_VLEN, a2, a3); }
        if (accum) {
            a0 = cv_add(cv_load(row_a + x), a0);                  a1 = cv_add(cv_load(row_a + x + CVVDP_VLEN), a1);
            a2 = cv_add(cv_load(row_a + x + 2 * CVVDP_VLEN), a2); a3 = cv_add(cv_load(row_a + x + 3 * CVVDP_VLEN), a3);
        }
        cv_store(row_a + x, a0);                  cv_store(row_a + x + CVVDP_VLEN, a1);
        cv_store(row_a + x + 2 * CVVDP_VLEN, a2); cv_store(row_a + x + 3 * CVVDP_VLEN, a3);
    }
#endif
#if CVVDP_VLEN > 1
    for (; x + 2 * CVVDP_VLEN <= w; x += 2 * CVVDP_VLEN) {
        cv_vec v0, v1;
        cv_load_ring2(frames[0] + src_off + x, &v0, &v1);
        cv_vec a0 = cv_mul_s(v0, w0[0]), a1 = cv_mul_s(v1, w0[0]);
        for (int k = 1; k < num_taps; k++) {
            cv_load_ring2(frames[k] + src_off + x, &v0, &v1);
            a0 = cv_fma_s(a0, v0, w0[k]); a1 = cv_fma_s(a1, v1, w0[k]);
        }
        if (owned) cv_store_ring2(out_a + x, a0, a1);
        if (accum) { a0 = cv_add(cv_load(row_a + x), a0); a1 = cv_add(cv_load(row_a + x + CVVDP_VLEN), a1); }
        cv_store(row_a + x, a0); cv_store(row_a + x + CVVDP_VLEN, a1);
    }
#endif
    for (; x < w; x++) {
        float sa = cvvdp_ring_to_f32(frames[0][src_off + x]) * w0[0];
        for (int k = 1; k < num_taps; k++) sa += cvvdp_ring_to_f32(frames[k][src_off + x]) * w0[k];
        if (owned) out_a[x] = cvvdp_f32_to_ring(sa);
        row_a[x] = accum ? (row_a[x] + sa) : sa;
    }
}

static CV_NOINLINE void cvk_temporal_fir2(
    const cvvdp_ring_t* const* const frames, const size_t src_off,
    const float* const w0, const float* const w1, const int num_taps, const int w,
    const bool owned, const bool accum,
    float* const row_a, float* const row_b, cvvdp_ring_t* const out_a, cvvdp_ring_t* const out_b)
{
    int x = 0;
#if CVVDP_VLEN >= 4
    for (; x + 4 * CVVDP_VLEN <= w; x += 4 * CVVDP_VLEN) {
        cv_vec v0, v1, v2, v3;
        cv_load_ring2(frames[0] + src_off + x, &v0, &v1);
        cv_load_ring2(frames[0] + src_off + x + 2 * CVVDP_VLEN, &v2, &v3);
        const float w00 = w0[0], w10 = w1[0];
        cv_vec a0 = cv_mul_s(v0, w00), a1 = cv_mul_s(v1, w00), a2 = cv_mul_s(v2, w00), a3 = cv_mul_s(v3, w00);
        cv_vec b0 = cv_mul_s(v0, w10), b1 = cv_mul_s(v1, w10), b2 = cv_mul_s(v2, w10), b3 = cv_mul_s(v3, w10);
        for (int k = 1; k < num_taps; k++) {
            const float wk0 = w0[k], wk1 = w1[k];
            cv_load_ring2(frames[k] + src_off + x, &v0, &v1);
            a0 = cv_fma_s(a0, v0, wk0); a1 = cv_fma_s(a1, v1, wk0);
            b0 = cv_fma_s(b0, v0, wk1); b1 = cv_fma_s(b1, v1, wk1);
            cv_load_ring2(frames[k] + src_off + x + 2 * CVVDP_VLEN, &v2, &v3);
            a2 = cv_fma_s(a2, v2, wk0); a3 = cv_fma_s(a3, v3, wk0);
            b2 = cv_fma_s(b2, v2, wk1); b3 = cv_fma_s(b3, v3, wk1);
        }
        if (owned) {
            cv_store_ring2(out_a + x, a0, a1); cv_store_ring2(out_a + x + 2 * CVVDP_VLEN, a2, a3);
            cv_store_ring2(out_b + x, b0, b1); cv_store_ring2(out_b + x + 2 * CVVDP_VLEN, b2, b3);
        }
        if (accum) {
            a0 = cv_add(cv_load(row_a + x), a0);                  a1 = cv_add(cv_load(row_a + x + CVVDP_VLEN), a1);
            a2 = cv_add(cv_load(row_a + x + 2 * CVVDP_VLEN), a2); a3 = cv_add(cv_load(row_a + x + 3 * CVVDP_VLEN), a3);
            b0 = cv_add(cv_load(row_b + x), b0);                  b1 = cv_add(cv_load(row_b + x + CVVDP_VLEN), b1);
            b2 = cv_add(cv_load(row_b + x + 2 * CVVDP_VLEN), b2); b3 = cv_add(cv_load(row_b + x + 3 * CVVDP_VLEN), b3);
        }
        cv_store(row_a + x, a0);                  cv_store(row_a + x + CVVDP_VLEN, a1);
        cv_store(row_a + x + 2 * CVVDP_VLEN, a2); cv_store(row_a + x + 3 * CVVDP_VLEN, a3);
        cv_store(row_b + x, b0);                  cv_store(row_b + x + CVVDP_VLEN, b1);
        cv_store(row_b + x + 2 * CVVDP_VLEN, b2); cv_store(row_b + x + 3 * CVVDP_VLEN, b3);
    }
#endif
#if CVVDP_VLEN > 1
    for (; x + 2 * CVVDP_VLEN <= w; x += 2 * CVVDP_VLEN) {
        cv_vec v0, v1;
        cv_load_ring2(frames[0] + src_off + x, &v0, &v1);
        cv_vec a0 = cv_mul_s(v0, w0[0]), a1 = cv_mul_s(v1, w0[0]);
        cv_vec b0 = cv_mul_s(v0, w1[0]), b1 = cv_mul_s(v1, w1[0]);
        for (int k = 1; k < num_taps; k++) {
            cv_load_ring2(frames[k] + src_off + x, &v0, &v1);
            a0 = cv_fma_s(a0, v0, w0[k]); a1 = cv_fma_s(a1, v1, w0[k]);
            b0 = cv_fma_s(b0, v0, w1[k]); b1 = cv_fma_s(b1, v1, w1[k]);
        }
        if (owned) { cv_store_ring2(out_a + x, a0, a1); cv_store_ring2(out_b + x, b0, b1); }
        if (accum) {
            a0 = cv_add(cv_load(row_a + x), a0); a1 = cv_add(cv_load(row_a + x + CVVDP_VLEN), a1);
            b0 = cv_add(cv_load(row_b + x), b0); b1 = cv_add(cv_load(row_b + x + CVVDP_VLEN), b1);
        }
        cv_store(row_a + x, a0); cv_store(row_a + x + CVVDP_VLEN, a1);
        cv_store(row_b + x, b0); cv_store(row_b + x + CVVDP_VLEN, b1);
    }
#endif
    for (; x < w; x++) {
        const float v0 = cvvdp_ring_to_f32(frames[0][src_off + x]);
        float sa = v0 * w0[0], sb = v0 * w1[0];
        for (int k = 1; k < num_taps; k++) {
            const float v = cvvdp_ring_to_f32(frames[k][src_off + x]);
            sa += v * w0[k]; sb += v * w1[k];
        }
        if (owned) { out_a[x] = cvvdp_f32_to_ring(sa); out_b[x] = cvvdp_f32_to_ring(sb); }
        row_a[x] = accum ? (row_a[x] + sa) : sa;
        row_b[x] = accum ? (row_b[x] + sb) : sb;
    }
}

static inline void cvk_temporal_row(
    const CvvdpTemporalPlaneTaskData* const data,
    const int plane, const int raw_sy, const int own_lo, const int own_hi,
    float* const row_a, float* const row_b,
    float* const h0, float* const h1, float* const h2, float* const h3)
{
    const int w = data->width, h = data->height, w1 = (w + 1) >> 1;
    const size_t row_off = (size_t)cvvdp_reflect(raw_sy, h) * w;
    const size_t src_off = (size_t)plane * data->plane_size + row_off;
    const bool owned = (raw_sy >= own_lo && raw_sy < own_hi);

    if (plane == 0 && !data->compute_trans) {
        int x = 0;
#if CVVDP_VLEN > 1
        const cv_vec vz = cv_set1(0.0f);
        for (; x + 2 * CVVDP_VLEN <= w; x += 2 * CVVDP_VLEN) {
            cv_vec r0, r1, d0, d1;
            cv_load_ring2(data->frames_ref[0] + row_off + x, &r0, &r1);
            cv_load_ring2(data->frames_del[0] + row_off + x, &d0, &d1);
            cv_store(row_a + x, r0); cv_store(row_a + x + CVVDP_VLEN, r1);
            cv_store(row_b + x, cv_add(r0, d0)); cv_store(row_b + x + CVVDP_VLEN, cv_add(r1, d1));
            if (owned) {
                cv_store_ring2(data->out_ref[0] + row_off + x, r0, r1);
                cv_store_ring2(data->out_del[0] + row_off + x, d0, d1);
                cv_store_ring2(data->out_ref[3] + row_off + x, vz, vz);
                cv_store_ring2(data->out_del[3] + row_off + x, vz, vz);
            }
        }
#endif
        for (; x < w; x++) {
            const float r = cvvdp_ring_to_f32(data->frames_ref[0][row_off + x]), d = cvvdp_ring_to_f32(data->frames_del[0][row_off + x]);
            row_a[x] = r; row_b[x] = r + d;
            if (owned) {
                data->out_ref[0][row_off + x] = cvvdp_f32_to_ring(r); data->out_del[0][row_off + x] = cvvdp_f32_to_ring(d);
                data->out_ref[3][row_off + x] = cvvdp_f32_to_ring(0.0f); data->out_del[3][row_off + x] = cvvdp_f32_to_ring(0.0f);
            }
        }
        cvk_reduce_h(row_a, w, h0, w1); cvk_reduce_h(row_b, w, h2, w1);
        return;
    }

    if (plane == 0) {
        cvk_temporal_fir2(data->frames_ref, src_off, data->w_y, data->w_yt, data->num_taps, w, owned, false, row_a, row_b, data->out_ref[0] + row_off, data->out_ref[3] + row_off);
        cvk_reduce_h(row_a, w, h0, w1); cvk_reduce_h(row_b, w, h1, w1);
        cvk_temporal_fir2(data->frames_del, src_off, data->w_y, data->w_yt, data->num_taps, w, owned, true, row_a, row_b, data->out_del[0] + row_off, data->out_del[3] + row_off);
        cvk_reduce_h(row_a, w, h2, w1); cvk_reduce_h(row_b, w, h3, w1);
    } else {
        const float* const wt = (plane == 1) ? data->w_rg : data->w_yv;
        cvk_temporal_fir1(data->frames_ref, src_off, wt, data->num_taps, w, owned, false, row_a, data->out_ref[plane] + row_off);
        cvk_reduce_h(row_a, w, h0, w1);
        cvk_temporal_fir1(data->frames_del, src_off, wt, data->num_taps, w, owned, true, row_a, data->out_del[plane] + row_off);
        cvk_reduce_h(row_a, w, h2, w1);
    }
}

static void cvk_temporal_plane_chunk(const CvvdpTemporalPlaneTaskData* const data,
                                     const int start, const int end, const int worker_id)
{
    const int w = data->width, h = data->height, w1 = (w + 1) >> 1, h1 = (h + 1) >> 1;
    if (!data->red_l1_ref[0]) {
        const size_t ps = data->plane_size;
        const float* const wts[4] = { data->w_y, data->w_rg, data->w_yv, data->w_yt };
        for (size_t i = 0; i < ps; i++) {
            for (int ch = 0; ch < 4; ch++) {
                float sr = 0, sd = 0;
                const size_t po = (ch == 3 ? 0 : (size_t)ch * ps) + i;
                if (ch < 3 || data->compute_trans)
                    for (int k = 0; k < data->num_taps; k++) {
                        sr += cvvdp_ring_to_f32(data->frames_ref[k][po]) * wts[ch][k];
                        sd += cvvdp_ring_to_f32(data->frames_del[k][po]) * wts[ch][k];
                    }
                data->out_ref[ch][i] = cvvdp_f32_to_ring(sr);
                data->out_del[ch][i] = cvvdp_f32_to_ring(sd);
            }
        }
        return;
    }

    float* cur = data->worker_scratch[worker_id];
    float* const row_a = cur; cur += w;
    float* const row_b = cur; cur += w;
    float* ring[4][5];
    for (int c = 0; c < 4; c++)
        for (int k = 0; k < 5; k++) { ring[c][k] = cur; cur += w1; }

    for (int tid = start; tid < end; tid++) {
        const int plane = (tid < data->strips_p0) ? 0 : (tid < data->strips_p0 + data->strips_p12 ? 1 : 2);
        const int sid = (plane == 0) ? tid : (plane == 1 ? tid - data->strips_p0 : tid - data->strips_p0 - data->strips_p12);
        const int nstrips = (plane == 0) ? data->strips_p0 : data->strips_p12;
        const int dy_start = cvvdp_strip_boundary(sid, h1, nstrips);
        const int dy_end = cvvdp_strip_boundary(sid + 1, h1, nstrips);
        if (dy_start >= dy_end) continue;
        const int own_lo = dy_start << 1, own_hi = imin(h, dy_end << 1);
        int base = 0;
        for (int dy = dy_start; dy < dy_end; dy++) {
            const int n_add = (dy == dy_start) ? 5 : 2;
            const int r0_sy = (dy == dy_start) ? ((dy_start << 1) - 2) : ((dy << 1) + 1);
            for (int step = 0; step < n_add; step++) {
                const int slot = (dy == dy_start) ? step : base;
                cvk_temporal_row(data, plane, r0_sy + step, own_lo, own_hi, row_a, row_b,
                                 ring[0][slot], ring[1][slot], ring[2][slot], ring[3][slot]);
                if (dy > dy_start) base = (base + 1) % 5;
            }
            cvk_reduce_v_ring(ring[0], base, data->red_l1_ref[plane] + (size_t)dy * w1, w1);
            cvk_reduce_v_ring(ring[2], base, data->red_l1_dst[plane] + (size_t)dy * w1, w1);
            if (plane == 0) {
                if (data->compute_trans) {
                    cvk_reduce_v_ring(ring[1], base, data->red_l1_ref[3] + (size_t)dy * w1, w1);
                    cvk_reduce_v_ring(ring[3], base, data->red_l1_dst[3] + (size_t)dy * w1, w1);
                } else {
                    memset(data->red_l1_ref[3] + (size_t)dy * w1, 0, (size_t)w1 * sizeof(float));
                    memset(data->red_l1_dst[3] + (size_t)dy * w1, 0, (size_t)w1 * sizeof(float));
                }
            }
        }
    }
}

static void cvk_gauss_pyr_reduce_rows(const CvvdpReduceTaskData* const data,
                                      const int start, const int end, float* const scratch)
{
    const int src_w = data->src_w, src_h = data->src_h;
    const int dst_w = (src_w + 1) >> 1, row_end = imin(end, (src_h + 1) >> 1);
    if (start >= row_end) return;
    float* ring[5];
    for (int i = 0; i < 5; i++) ring[i] = scratch + (size_t)i * dst_w;
    int base = 0;
    for (int dy = start; dy < row_end; dy++) {
        const int n_add = (dy == start) ? 5 : 2;
        const int r0_sy = (dy == start) ? ((start << 1) - 2) : ((dy << 1) + 1);
        for (int step = 0; step < n_add; step++) {
            const int slot = (dy == start) ? step : base;
            cvk_reduce_h(data->src + (size_t)cvvdp_reflect(r0_sy + step, src_h) * src_w, src_w, ring[slot], dst_w);
            if (dy > start) base = (base + 1) % 5;
        }
        cvk_reduce_v_ring(ring, base, data->dst + (size_t)dy * dst_w, dst_w);
    }
}

static CV_NOINLINE void cvk_expand_h_tile(
    const float* const reduced, const float* const border, const int sw, const int sh, const int sy,
    const int n_lo, const int n_hi, const int x_pad_off, const int hw, float* const p, float* const h_out)
{
    const int n_cnt = n_hi - n_lo;
    if (sy < 0) memcpy(p, border + n_lo, (size_t)(n_cnt + 2) * sizeof(float));
    else if (sy >= sh) memcpy(p, border + (sw + 2) + n_lo, (size_t)(n_cnt + 2) * sizeof(float));
    else {
        const float* const rrow = reduced + (size_t)sy * sw;
        p[0] = (n_lo == 0) ? border[2 * (sw + 2) + sy * 2] : rrow[n_lo - 1];
        memcpy(p + 1, rrow + n_lo, (size_t)n_cnt * sizeof(float));
        p[n_cnt + 1] = (n_hi == sw) ? border[2 * (sw + 2) + sy * 2 + 1] : rrow[n_hi];
    }
    for (int i = (x_pad_off == 0) ? cv_expand_h_interior(p, n_cnt, h_out) : 0; i < n_cnt; i++) {
        const int lx = (i << 1) - x_pad_off;
        if (lx >= 0 && lx < hw) h_out[lx] = 0.8f * p[i + 1] + 0.1f * (p[i] + p[i + 2]);
        if (lx + 1 >= 0 && lx + 1 < hw) h_out[lx + 1] = 0.5f * (p[i + 1] + p[i + 2]);
    }
}

static inline void cvk_blur_h_edge(const float* const src_tile, const int x_lo, const int width,
                                   const int x_start, int lx, const int lx_end, float* const dst_tile)
{
    const int r = CVVDP_GAUSSIAN_SIZE;
    for (; lx < lx_end; lx++) {
        const int gx = x_start + lx, mx = gx - x_lo;
        const int kmin = imax(-r, -gx), kmax = imin(r, width - 1 - gx);
        float sum = 0.0f, wsum = 0.0f;
        for (int k = kmin; k <= kmax; k++) { const float w = CVVDP_BLUR_K17[k + r]; sum += src_tile[mx + k] * w; wsum += w; }
        dst_tile[lx] = sum / wsum;
    }
}

static CV_NOINLINE void cvk_blur_h_tile(const float* const src_tile, const int x_lo, const int width,
                                        const int x_start, const int x_end, float* const dst_tile)
{
    const int r = CVVDP_GAUSSIAN_SIZE, tw = x_end - x_start;
    const int left_end = imin(tw, imax(0, r - x_start));
    cvk_blur_h_edge(src_tile, x_lo, width, x_start, 0, left_end, dst_tile);
    const int int_end = imin(tw, imax(left_end, (width - r) - x_start));
    int lx = cv_blur_h_interior(src_tile, x_lo, x_start, left_end, int_end, dst_tile);
    for (; lx < int_end; lx++) {
        const float* const p = src_tile + ((x_start + lx) - x_lo);
        dst_tile[lx] = CVVDP_BLUR_W0 * ((p[-4] + p[4]) + (p[-3] + p[3]) + (p[-2] + p[2]) + (p[-1] + p[1]) + p[0])
                     + CVVDP_BLUR_W1 * (p[-5] + p[5]) + CVVDP_BLUR_W2 * ((p[-7] + p[7]) + (p[-6] + p[6])) + CVVDP_BLUR_W3 * (p[-8] + p[8]);
    }
    cvk_blur_h_edge(src_tile, x_lo, width, x_start, lx, tw, dst_tile);
}

CV_INLINE void cvk_masked_diff_row_n(float* const brow[4], const float* const drow[4],
                                     const int width, const int nch, double sum_sq[4])
{
    int x = 0;
#if CVVDP_VLEN > 1
    const cv_vec vmax_v = cv_set1(CVVDP_MAX_V);
    cv_vec acc[4] = { cv_set1(0.0f), cv_set1(0.0f), cv_set1(0.0f), cv_set1(0.0f) };
    for (; x + CVVDP_VLEN <= width; x += CVVDP_VLEN) {
        cv_vec cm[4];
        for (int c = 0; c < nch; c++) cm[c] = cv_pow(cv_load(brow[c] + x), CVVDP_MASK_Q[c]);
        for (int c = 0; c < nch; c++) {
            const cv_vec pv = cv_pow(cv_load(drow[c] + x), CVVDP_MASK_P);
            cv_vec m = cv_fma_s(cv_fma_s(cv_fma_s(vmax_v, cm[0], CVVDP_XCM_SCALED[0][c]), cm[1], CVVDP_XCM_SCALED[1][c]), cm[2], CVVDP_XCM_SCALED[2][c]);
            if (nch == 4) m = cv_fma_s(m, cm[3], CVVDP_XCM_SCALED[3][c]);
            const cv_vec dn = cv_mul(pv, cv_rcp(cv_add(m, pv)));
            acc[c] = cv_fma(acc[c], dn, dn);
        }
    }
    for (int c = 0; c < nch; c++) sum_sq[c] += (double)cv_hsum(acc[c]);
#endif
    CV_NO_UNROLL
    for (; x < width; x++) {
        float cm[4] = { 0, 0, 0, 0 };
        for (int c = 0; c < nch; c++) cm[c] = cv_pow_scalar(brow[c][x], CVVDP_MASK_Q[c]);
        for (int c = 0; c < nch; c++) {
            float m = CVVDP_MAX_V + cm[0] * CVVDP_XCM_SCALED[0][c] + cm[1] * CVVDP_XCM_SCALED[1][c] + cm[2] * CVVDP_XCM_SCALED[2][c];
            if (nch == 4) m += cm[3] * CVVDP_XCM_SCALED[3][c];
            const float p = cv_pow_scalar(drow[c][x], CVVDP_MASK_P), dn = p / (m + p);
            sum_sq[c] += (double)dn * (double)dn;
        }
    }
}

static CV_NOINLINE void cvk_masked_diff_row(float* const brow[4], const float* const drow[4],
                                            const int width, const int nch, double sum_sq[4])
{
    if (nch == 4) cvk_masked_diff_row_n(brow, drow, width, 4, sum_sq);
    else          cvk_masked_diff_row_n(brow, drow, width, 3, sum_sq);
}

#if CVVDP_VLEN > 1
CV_INLINE cv_vec cvk_expand_v(const float* const p, const float* const c, const float* const n, const int x, const int sub) {
    return (sub == 0) ? cv_fma_s(cv_mul_s(cv_load(c + x), 0.8f), cv_add(cv_load(p + x), cv_load(n + x)), 0.1f)
                      : cv_mul_s(cv_add(cv_load(c + x), cv_load(n + x)), 0.5f);
}

CV_INLINE void cvk_produce_vec(const int ch, const bool is_luma, const int nch, const int xi, const int sub,
                               const float* const rp, const float* const rc, const float* const rn,
                               const float* const dp, const float* const dc, const float* const dn,
                               const cv_vec vr, const cv_vec vd, const float* const lut, const float l2s, const float l2b,
                               const cv_vec vfloor, const cv_vec vmaxc, const cv_vec vcscale,
                               float* const inv_lb_ref, float* const inv_lb_dst, float* const S_row[4],
                               float* const df, float* const ma)
{
    const cv_vec er = cvk_expand_v(rp, rc, rn, xi, sub), ed = cvk_expand_v(dp, dc, dn, xi, sub);
    if (is_luma) {
        const cv_vec lbr = cv_max(vfloor, er), lbd = cv_max(vfloor, ed);
        const cv_vec ilbr = cv_rcp(lbr), ilbd = cv_rcp(lbd);
        cv_store(inv_lb_ref + xi, ilbr); cv_store(inv_lb_dst + xi, ilbd);
        const cv_vec cr = cv_mul(cv_min(cv_mul(cv_sub(vr, lbr), ilbr), vmaxc), vcscale);
        const cv_vec cd = cv_mul(cv_min(cv_mul(cv_sub(vd, lbd), ilbd), vmaxc), vcscale);
        cv_vec s0, s1, s2, s3;
        cv_csf_lut(lut, lbr, l2s, l2b, &s0, &s1, &s2, &s3, nch);
        cv_store(df + xi, cv_mul(cv_abd(cr, cd), s0));
        cv_store(ma + xi, cv_mul(cv_min(cv_abs(cr), cv_abs(cd)), s0));
        cv_store(S_row[1] + xi, s1); cv_store(S_row[2] + xi, s2);
        if (nch == 4) cv_store(S_row[3] + xi, s3);
    } else {
        const cv_vec cr = cv_mul(cv_min(cv_mul(cv_sub(vr, er), cv_load(inv_lb_ref + xi)), vmaxc), vcscale);
        const cv_vec cd = cv_mul(cv_min(cv_mul(cv_sub(vd, ed), cv_load(inv_lb_dst + xi)), vmaxc), vcscale);
        const cv_vec s = cv_load(S_row[ch] + xi);
        cv_store(df + xi, cv_mul(cv_abd(cr, cd), s));
        cv_store(ma + xi, cv_mul(cv_min(cv_abs(cr), cv_abs(cd)), s));
    }
}
#endif

typedef struct CvkTile {
    const CvvdpLevelScoreTaskData* data;
    float* h_exp[2][4][3];
    float* inv_lb_ref, *inv_lb_dst, *S_row[4], *tmp_ma[4], *blur_ring[4], *diff_ring[4], *dummy_diff;
    int blur_slots, diff_slots, tile_stride, x_lo, hw, x_start, col_end;
} CvkTile;

CV_INLINE void cvk_produce_ch(const CvkTile* const t, const int sub, const int py,
                              const bool keep_diff, const bool is_l0, const int ch, const bool is_luma)
{
    const CvvdpLevelScoreTaskData* const data = t->data;
    const int width = data->width, nch = data->num_channels, hw = t->hw;
    const size_t off = (size_t)py * width + t->x_lo;
    const float cscale = data->contrast_scale, l2s = data->log2_scale, l2b = data->log2_bias;
    const float* const lut = data->S_fine_LUT;
    const float* const sr = is_l0 ? NULL : (data->src_ref[ch] + off);
    const float* const sd = is_l0 ? NULL : (data->src_dst[ch] + off);
    const cvvdp_ring_t* const sr_h = is_l0 ? (data->src_ref_l0[ch] + off) : NULL;
    const cvvdp_ring_t* const sd_h = is_l0 ? (data->src_del_l0[ch] + off) : NULL;
    float* const df = keep_diff ? (t->diff_ring[ch] + (size_t)(py % t->diff_slots) * t->tile_stride) : t->dummy_diff;
    float* const ma = t->tmp_ma[ch];
    float* const inv_lb_ref = t->inv_lb_ref, *const inv_lb_dst = t->inv_lb_dst;
    float* const S_row[4] = { NULL, t->S_row[1], t->S_row[2], t->S_row[3] };
    const float* const rp = t->h_exp[0][ch][0], *const rc = t->h_exp[0][ch][1], *const rn = t->h_exp[0][ch][2];
    const float* const dp = t->h_exp[1][ch][0], *const dc = t->h_exp[1][ch][1], *const dn = t->h_exp[1][ch][2];
    int x = 0;
#if CVVDP_VLEN > 1
    const cv_vec vfloor = cv_set1(0.01f), vmaxc = cv_set1(1000.0f), vcscale = cv_set1(cscale);
    if (!is_luma || CVVDP_VLEN == 4) {
        for (; x + 2 * CVVDP_VLEN <= hw; x += 2 * CVVDP_VLEN) {
            cv_vec vr[2], vd[2];
            if (is_l0) {
                cv_vec dl0, dl1;
                cv_load_ring2(sr_h + x, &vr[0], &vr[1]); cv_load_ring2(sd_h + x, &dl0, &dl1);
                vd[0] = cv_add(vr[0], dl0); vd[1] = cv_add(vr[1], dl1);
            } else {
                vr[0] = cv_load(sr + x); vr[1] = cv_load(sr + x + CVVDP_VLEN);
                vd[0] = cv_load(sd + x); vd[1] = cv_load(sd + x + CVVDP_VLEN);
            }
            for (int u = 0; u < 2; u++)
                cvk_produce_vec(ch, is_luma, nch, x + u * CVVDP_VLEN, sub, rp, rc, rn, dp, dc, dn, vr[u], vd[u],
                                lut, l2s, l2b, vfloor, vmaxc, vcscale, inv_lb_ref, inv_lb_dst, S_row, df, ma);
        }
    }
    for (; x + CVVDP_VLEN <= hw; x += CVVDP_VLEN) {
        const cv_vec vr = is_l0 ? cv_load_ring1(sr_h + x) : cv_load(sr + x);
        const cv_vec vd = is_l0 ? cv_add(vr, cv_load_ring1(sd_h + x)) : cv_load(sd + x);
        cvk_produce_vec(ch, is_luma, nch, x, sub, rp, rc, rn, dp, dc, dn, vr, vd,
                        lut, l2s, l2b, vfloor, vmaxc, vcscale, inv_lb_ref, inv_lb_dst, S_row, df, ma);
    }
#endif
    CV_NO_UNROLL
    for (; x < hw; x++) {
        const float er = (sub == 0) ? (0.8f * rc[x] + 0.1f * (rp[x] + rn[x])) : (0.5f * (rc[x] + rn[x]));
        const float ed = (sub == 0) ? (0.8f * dc[x] + 0.1f * (dp[x] + dn[x])) : (0.5f * (dc[x] + dn[x]));
        const float vr = is_l0 ? cvvdp_ring_to_f32(sr_h[x]) : sr[x], vd = is_l0 ? (vr + cvvdp_ring_to_f32(sd_h[x])) : sd[x];
        if (is_luma) {
            const float lbr = fmaxf(0.01f, er), lbd = fmaxf(0.01f, ed);
            inv_lb_ref[x] = 1.0f / lbr; inv_lb_dst[x] = 1.0f / lbd;
            const float cr = fminf((vr - lbr) * inv_lb_ref[x], 1000.0f) * cscale;
            const float cd = fminf((vd - lbd) * inv_lb_dst[x], 1000.0f) * cscale;
            const float ft = fclip(cv_log2_scalar(lbr) * l2s + l2b, 0.0f, (float)CVVDP_CSF_FINE_SIZE);
            const int idx = imin((int)ft, CVVDP_CSF_FINE_SIZE - 1);
            const float frac = ft - (float)idx, *const s0 = lut + idx * 4, *const s1 = s0 + 4;
            const float sc0 = s0[0] + frac * (s1[0] - s0[0]);
            df[x] = fabsf(cr - cd) * sc0; ma[x] = fminf(fabsf(cr), fabsf(cd)) * sc0;
            for (int c = 1; c < nch; c++) S_row[c][x] = s0[c] + frac * (s1[c] - s0[c]);
        } else {
            const float cr = fminf((vr - er) * inv_lb_ref[x], 1000.0f) * cscale;
            const float cd = fminf((vd - ed) * inv_lb_dst[x], 1000.0f) * cscale, s = S_row[ch][x];
            df[x] = fabsf(cr - cd) * s; ma[x] = fminf(fabsf(cr), fabsf(cd)) * s;
        }
    }
    cvk_blur_h_tile(ma, t->x_lo, width, t->x_start, t->col_end, t->blur_ring[ch] + (size_t)(py % t->blur_slots) * t->tile_stride);
}

CV_INLINE void cvk_produce_row(const CvkTile* const t, const int sub, const int py, const bool keep_diff, const bool is_l0) {
    cvk_produce_ch(t, sub, py, keep_diff, is_l0, 0, true);
    for (int ch = 1; ch < t->data->num_channels; ch++) cvk_produce_ch(t, sub, py, keep_diff, is_l0, ch, false);
}

static CV_NOINLINE void cvk_produce_l0(const CvkTile* const t, const int sub, const int py, const bool kd) {
    if (sub == 0) cvk_produce_row(t, 0, py, kd, true); else cvk_produce_row(t, 1, py, kd, true);
}
static CV_NOINLINE void cvk_produce_ln(const CvkTile* const t, const int sub, const int py, const bool kd) {
    if (sub == 0) cvk_produce_row(t, 0, py, kd, false); else cvk_produce_row(t, 1, py, kd, false);
}

static inline float cvk_blur_v_px(const float* const* const rr, const int o, const int x) {
    const float s0 = (rr[o+4][x] + rr[o+12][x]) + (rr[o+5][x] + rr[o+11][x]) +
                     (rr[o+6][x] + rr[o+10][x]) + (rr[o+7][x] + rr[o+9][x]) + rr[o+8][x];
    return CVVDP_BLUR_W0 * s0 + CVVDP_BLUR_W1 * (rr[o+3][x] + rr[o+13][x])
         + CVVDP_BLUR_W2 * ((rr[o+1][x] + rr[o+15][x]) + (rr[o+2][x] + rr[o+14][x]))
         + CVVDP_BLUR_W3 * (rr[o+0][x] + rr[o+16][x]);
}

static inline void cvk_fill_drow(const float* drow[4], float* const diff_ring[4],
                                 const int y, const int diff_slots, const int tile_stride,
                                 const int diff_off, const int nch)
{
    const size_t off = (size_t)(y % diff_slots) * tile_stride + diff_off;
    for (int ch = 0; ch < nch; ch++) drow[ch] = diff_ring[ch] + off;
    if (nch < 4) drow[3] = NULL;
}

static void cvk_level_score_tile(const CvvdpLevelScoreTaskData* const data,
                                 const int x_start, const int x_end,
                                 const int y_start, const int y_end, const int worker_id)
{
    const int width = data->width, height = data->height, sw = (width + 1) >> 1, sh = (height + 1) >> 1;
    const int nch = data->num_channels, r = CVVDP_GAUSSIAN_SIZE;
    const int row_end = imin(y_end, height), col_end = imin(x_end, width);
    if (y_start >= row_end || x_start >= col_end) return;

    const int tw = col_end - x_start, x_lo = imax(0, x_start - r), x_hi = imin(width, col_end + r), hw = x_hi - x_lo;
    const int n_lo = x_lo >> 1, n_hi = (x_hi + 1) >> 1, x_pad_off = x_lo - (n_lo << 1), diff_off = x_start - x_lo;
    const int blur_slots = CVVDP_BLUR_SLOTS, diff_slots = CVVDP_DIFF_SLOTS, tile_stride = cvvdp_tile_stride(hw);

    float* cur = data->worker_scratch[worker_id], *brow[4][4];
    CvkTile tb = {
        .data = data, .blur_slots = blur_slots, .diff_slots = diff_slots,
        .tile_stride = tile_stride, .x_lo = x_lo, .hw = hw, .x_start = x_start, .col_end = col_end,
    };
    for (int s = 0; s < 2; s++)
        for (int ch = 0; ch < nch; ch++)
            for (int k = 0; k < 3; k++) { tb.h_exp[s][ch][k] = cur; cur += tile_stride; }
    tb.inv_lb_ref = cur; cur += tile_stride;
    tb.inv_lb_dst = cur; cur += tile_stride;
    for (int ch = 1; ch < 4; ch++) { tb.S_row[ch] = cur; cur += tile_stride; }
    tb.dummy_diff = cur; cur += tile_stride;
    float* const pad_buf = cur; cur += tile_stride;
    for (int ch = 0; ch < nch; ch++) { tb.tmp_ma[ch] = cur; cur += tile_stride; }
    for (int ch = 0; ch < nch; ch++) { tb.blur_ring[ch] = cur; cur += (size_t)blur_slots * tile_stride; }
    for (int ch = 0; ch < nch; ch++) { tb.diff_ring[ch] = cur; cur += (size_t)diff_slots * tile_stride; }
    for (int row = 0; row < 4; row++)
        for (int ch = 0; ch < 4; ch++) { brow[row][ch] = cur; cur += tile_stride; }

    const int first_need_y = imax(0, y_start - r);
    int next_sy = first_need_y >> 1, produced_up_to = (next_sy << 1) - 1;
    for (int ch = 0; ch < nch; ch++) {
        cvk_expand_h_tile(data->red_ref[ch], data->border_ref[ch], sw, sh, next_sy - 1, n_lo, n_hi, x_pad_off, hw, pad_buf, tb.h_exp[0][ch][0]);
        cvk_expand_h_tile(data->red_ref[ch], data->border_ref[ch], sw, sh, next_sy,     n_lo, n_hi, x_pad_off, hw, pad_buf, tb.h_exp[0][ch][1]);
        cvk_expand_h_tile(data->red_dst[ch], data->border_dst[ch], sw, sh, next_sy - 1, n_lo, n_hi, x_pad_off, hw, pad_buf, tb.h_exp[1][ch][0]);
        cvk_expand_h_tile(data->red_dst[ch], data->border_dst[ch], sw, sh, next_sy,     n_lo, n_hi, x_pad_off, hw, pad_buf, tb.h_exp[1][ch][1]);
    }

    double sum_sq[4] = { 0, 0, 0, 0 };
    const bool is_l0 = data->src_is_l0_pair;
    for (int y = y_start; y < row_end;) {
        const bool four_row = (y >= r && y + 3 < row_end && y + 3 < height - r);
        const int need_y = four_row ? (y + 3 + r) : imin(height - 1, y + r);

        while (produced_up_to < need_y) {
            for (int ch = 0; ch < nch; ch++) {
                cvk_expand_h_tile(data->red_ref[ch], data->border_ref[ch], sw, sh, next_sy + 1, n_lo, n_hi, x_pad_off, hw, pad_buf, tb.h_exp[0][ch][2]);
                cvk_expand_h_tile(data->red_dst[ch], data->border_dst[ch], sw, sh, next_sy + 1, n_lo, n_hi, x_pad_off, hw, pad_buf, tb.h_exp[1][ch][2]);
            }
            const int max_sub = ((next_sy << 1) + 1 < height) ? 2 : 1;
            for (int sub = 0; sub < max_sub; sub++) {
                const int py = (next_sy << 1) + sub;
                if (py < first_need_y) continue;
                const bool kd = (py >= y_start && py < row_end);
                if (is_l0) cvk_produce_l0(&tb, sub, py, kd);
                else       cvk_produce_ln(&tb, sub, py, kd);
            }
            for (int s = 0; s < 2; s++)
                for (int ch = 0; ch < nch; ch++) {
                    float* const tmp = tb.h_exp[s][ch][0];
                    tb.h_exp[s][ch][0] = tb.h_exp[s][ch][1]; tb.h_exp[s][ch][1] = tb.h_exp[s][ch][2]; tb.h_exp[s][ch][2] = tmp;
                }
            produced_up_to = imin(height - 1, (next_sy << 1) + 1);
            next_sy++;
        }

        if (four_row) {
            for (int ch = 0; ch < nch; ch++) {
                const float* rr[20];
                for (int k = 0; k < 20; k++) rr[k] = tb.blur_ring[ch] + (size_t)((y - 8 + k) % blur_slots) * tile_stride;
                int x = 0;
#if CVVDP_VLEN > 1
                for (; x + CVVDP_VLEN <= tw; x += CVVDP_VLEN) {
                    const cv_vec core6 = cv_add(cv_add(cv_add(cv_load(rr[7]+x), cv_load(rr[8]+x)), cv_add(cv_load(rr[9]+x), cv_load(rr[10]+x))),
                                                cv_add(cv_load(rr[11]+x), cv_load(rr[12]+x)));
                    const cv_vec vm4 = cv_load(rr[4]+x), vm3 = cv_load(rr[5]+x), vm2 = cv_load(rr[6]+x);
                    const cv_vec vp5 = cv_load(rr[13]+x), vp6 = cv_load(rr[14]+x), vp7 = cv_load(rr[15]+x);
                    const cv_vec m32 = cv_add(vm3, vm2), p56 = cv_add(vp5, vp6);
                    cv_vec o0 = cv_fma_s(cv_mul_s(cv_add(core6, cv_add(vm4, m32)), CVVDP_BLUR_W0), vp5, CVVDP_BLUR_W1);
                    cv_vec o1 = cv_fma_s(cv_mul_s(cv_add(core6, cv_add(m32, vp5)), CVVDP_BLUR_W0), cv_add(vm4, vp6), CVVDP_BLUR_W1);
                    cv_vec o2 = cv_fma_s(cv_mul_s(cv_add(core6, cv_add(vm2, p56)), CVVDP_BLUR_W0), cv_add(vm3, vp7), CVVDP_BLUR_W1);
                    cv_vec o3 = cv_fma_s(cv_mul_s(cv_add(core6, cv_add(p56, vp7)), CVVDP_BLUR_W0), vm2, CVVDP_BLUR_W1);
                    o0 = cv_fma_s(o0, cv_add(vp6, vp7), CVVDP_BLUR_W2);
                    o1 = cv_fma_s(o1, vp7, CVVDP_BLUR_W2);
                    o2 = cv_fma_s(o2, vm4, CVVDP_BLUR_W2);
                    o3 = cv_fma_s(o3, cv_add(vm4, vm3), CVVDP_BLUR_W2);
                    const cv_vec vm5 = cv_load(rr[3]+x), vm6 = cv_load(rr[2]+x), vm7 = cv_load(rr[1]+x);
                    o0 = cv_fma_s(o0, vm5, CVVDP_BLUR_W1);
                    o0 = cv_fma_s(o0, cv_add(vm7, vm6), CVVDP_BLUR_W2);
                    o1 = cv_fma_s(o1, cv_add(vm6, vm5), CVVDP_BLUR_W2);
                    o2 = cv_fma_s(o2, vm5, CVVDP_BLUR_W2);
                    const cv_vec vp8 = cv_load(rr[16]+x), vp9 = cv_load(rr[17]+x), vp10 = cv_load(rr[18]+x);
                    o3 = cv_fma_s(o3, vp8, CVVDP_BLUR_W1);
                    o1 = cv_fma_s(o1, vp8, CVVDP_BLUR_W2);
                    o2 = cv_fma_s(o2, cv_add(vp8, vp9), CVVDP_BLUR_W2);
                    o3 = cv_fma_s(o3, cv_add(vp9, vp10), CVVDP_BLUR_W2);
                    cv_store(brow[0][ch]+x, cv_fma_s(o0, cv_add(cv_load(rr[0]+x), vp8), CVVDP_BLUR_W3));
                    cv_store(brow[1][ch]+x, cv_fma_s(o1, cv_add(vm7, vp9), CVVDP_BLUR_W3));
                    cv_store(brow[2][ch]+x, cv_fma_s(o2, cv_add(vm6, vp10), CVVDP_BLUR_W3));
                    cv_store(brow[3][ch]+x, cv_fma_s(o3, cv_add(vm5, cv_load(rr[19]+x)), CVVDP_BLUR_W3));
                }
#endif
                for (; x < tw; x++)
                    for (int row = 0; row < 4; row++) brow[row][ch][x] = cvk_blur_v_px(rr, row, x);
            }
            for (int row = 0; row < 4; row++) {
                const float* drow[4];
                cvk_fill_drow(drow, tb.diff_ring, y + row, diff_slots, tile_stride, diff_off, nch);
                cvk_masked_diff_row(brow[row], drow, tw, nch, sum_sq);
            }
            y += 4;
            continue;
        }

        const int kmin = imax(-r, -y), kmax = imin(r, height - 1 - y);
        float wsum = 0.0f;
        for (int k = kmin; k <= kmax; k++) wsum += CVVDP_BLUR_K17[k + r];
        const float inv_wsum = 1.0f / wsum;
        for (int ch = 0; ch < nch; ch++) {
            float* const out = brow[0][ch];
            int x = 0;
#if CVVDP_VLEN > 1
            for (; x + CVVDP_VLEN <= tw; x += CVVDP_VLEN) {
                cv_vec acc = cv_set1(0.0f);
                CV_NO_UNROLL
                for (int k = kmin; k <= kmax; k++)
                    acc = cv_fma_s(acc, cv_load(tb.blur_ring[ch] + (size_t)((y + k) % blur_slots) * tile_stride + x), CVVDP_BLUR_K17[k + r] * inv_wsum);
                cv_store(out + x, acc);
            }
#endif
            CV_NO_UNROLL
            for (; x < tw; x++) {
                float sum = 0.0f;
                for (int k = kmin; k <= kmax; k++)
                    sum += tb.blur_ring[ch][(size_t)((y + k) % blur_slots) * tile_stride + x] * (CVVDP_BLUR_K17[k + r] * inv_wsum);
                out[x] = sum;
            }
        }
        const float* drow[4];
        cvk_fill_drow(drow, tb.diff_ring, y, diff_slots, tile_stride, diff_off, nch);
        cvk_masked_diff_row(brow[0], drow, tw, nch, sum_sq);
        y++;
    }

    const double w_sq[4] = {
        (double)CVVDP_MAX_V * (double)CVVDP_MAX_V,
        (double)CVVDP_MAX_V * (double)CVVDP_MAX_V * (double)CVVDP_CH_CHROM_W * (double)CVVDP_CH_CHROM_W,
        (double)CVVDP_MAX_V * (double)CVVDP_MAX_V * (double)CVVDP_CH_CHROM_W * (double)CVVDP_CH_CHROM_W,
        (double)CVVDP_MAX_V * (double)CVVDP_MAX_V * (double)CVVDP_CH_TRANS_W * (double)CVVDP_CH_TRANS_W
    };
    for (int ch = 0; ch < nch; ch++)
        data->partials[worker_id].sum[ch] += sum_sq[ch] * w_sq[ch];
}

static void cvk_baseband_norm(CvvdpBasebandNormTaskData* const data) {
    const int n = data->lev_size;
    const float inv_r = 1.0f / data->ref_denom, inv_d = 1.0f / data->dst_denom;
    for (int ch = 0; ch < data->num_channels; ch++) {
        const float scale = data->sensitivity[ch] * CVVDP_BASEBAND_WEIGHT[ch];
        const float* const r = data->ref_level[ch], *const d = data->dst_level[ch];
        double sum = 0.0;
        int i = 0;
#if CVVDP_VLEN > 1
        const cv_vec vinv_r = cv_set1(inv_r), vinv_d = cv_set1(inv_d), vmaxc = cv_set1(1000.0f), vscale = cv_set1(scale);
        cv_vec acc = cv_set1(0.0f);
        for (; i + CVVDP_VLEN <= n; i += CVVDP_VLEN) {
            const cv_vec v = cv_mul(cv_abd(cv_min(cv_mul(cv_load(r + i), vinv_r), vmaxc),
                                           cv_min(cv_mul(cv_load(d + i), vinv_d), vmaxc)), vscale);
            acc = cv_fma(acc, v, v);
        }
        sum += (double)cv_hsum(acc);
#endif
        for (; i < n; i++) {
            const float v = fabsf(fminf(r[i] * inv_r, 1000.0f) - fminf(d[i] * inv_d, 1000.0f)) * scale;
            sum += (double)v * (double)v;
        }
        data->sum_sq[ch] = sum;
    }
    for (int ch = data->num_channels; ch < 4; ch++) data->sum_sq[ch] = 0.0;
}

static void cvk_reduce_border_px_l0(const cvvdp_ring_t* const ref, const cvvdp_ring_t* const del,
                                    const int w, const int h, const int x, const int y,
                                    float* const out_ref, float* const out_dst)
{
    float vr = 0.0f, vd = 0.0f;
    for (int dy = -2; dy <= 2; dy++) {
        const size_t roff = (size_t)cvvdp_reflect(y * 2 + dy, h) * w;
        float rs = 0.0f, ds = 0.0f;
        for (int dx = -2; dx <= 2; dx++) {
            const float wx = GAUSS_PYR_KERNEL[dx + 2];
            const int rx = cvvdp_reflect(x * 2 + dx, w);
            const float rv = cvvdp_ring_to_f32(ref[roff + rx]);
            rs += wx * rv; ds += wx * (rv + cvvdp_ring_to_f32(del[roff + rx]));
        }
        vr += GAUSS_PYR_KERNEL[dy + 2] * rs;
        vd += GAUSS_PYR_KERNEL[dy + 2] * ds;
    }
    *out_ref = vr; *out_dst = vd;
}

static void cvk_compute_expand_border_l0(const cvvdp_ring_t* const ref, const cvvdp_ring_t* const del,
                                         float* const border_ref, float* const border_dst, const int w, const int h)
{
    const int sw = (w + 1) >> 1, sh = (h + 1) >> 1;
    const float w0 = GAUSS_PYR_KERNEL[0], w1 = GAUSS_PYR_KERNEL[1], w2 = GAUSS_PYR_KERNEL[2];
    const int tb_y[2] = { -1, sh };
    for (int side = 0; side < 2; side++) {
        float* const br = border_ref + side * (sw + 2), *const bd = border_dst + side * (sw + 2);
        const cvvdp_ring_t* rr[5], *dr[5];
        for (int k = 0; k < 5; k++) {
            const size_t ro = (size_t)cvvdp_reflect(tb_y[side] * 2 + k - 2, h) * w;
            rr[k] = ref + ro; dr[k] = del + ro;
        }
        for (int x = -1; x <= sw; x++) {
            const int sx = x * 2;
            if (sx >= 2 && sx + 2 < w) {
                float vr = 0.0f, vd = 0.0f;
                for (int k = 0; k < 5; k++) {
                    const cvvdp_ring_t* const r = rr[k] + sx, *const d = dr[k] + sx;
                    vr += GAUSS_PYR_KERNEL[k] * (w2 * cvvdp_ring_to_f32(r[0]) + w1 * (cvvdp_ring_to_f32(r[-1]) + cvvdp_ring_to_f32(r[1])) + w0 * (cvvdp_ring_to_f32(r[-2]) + cvvdp_ring_to_f32(r[2])));
                    vd += GAUSS_PYR_KERNEL[k] * (w2 * cvvdp_ring_to_f32(d[0]) + w1 * (cvvdp_ring_to_f32(d[-1]) + cvvdp_ring_to_f32(d[1])) + w0 * (cvvdp_ring_to_f32(d[-2]) + cvvdp_ring_to_f32(d[2])));
                }
                br[x + 1] = vr; bd[x + 1] = vr + vd;
            } else {
                cvk_reduce_border_px_l0(ref, del, w, h, x, tb_y[side], &br[x + 1], &bd[x + 1]);
            }
        }
    }
    for (int y = 0; y < sh; y++) {
        cvk_reduce_border_px_l0(ref, del, w, h, -1, y, &border_ref[2 * (sw + 2) + y * 2], &border_dst[2 * (sw + 2) + y * 2]);
        cvk_reduce_border_px_l0(ref, del, w, h, sw, y, &border_ref[2 * (sw + 2) + y * 2 + 1], &border_dst[2 * (sw + 2) + y * 2 + 1]);
    }
}

const CvvdpSimdDispatch CVVDP_DISPATCH_NAME = {
    .ingest_rows              = cvk_ingest_rows,
    .temporal_plane_chunk     = cvk_temporal_plane_chunk,
    .gauss_pyr_reduce_rows    = cvk_gauss_pyr_reduce_rows,
    .compute_expand_border_l0 = cvk_compute_expand_border_l0,
    .level_score_tile         = cvk_level_score_tile,
    .baseband_norm            = cvk_baseband_norm,
};
