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
#include "cvvdp.h"
#include "lut.h"
#include "util.h"
#include "internal.h"

#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <unistd.h>
#include <limits.h>

static const CvvdpSimdDispatch* g_cvvdp_dispatch = NULL;
static pthread_once_t g_cvvdp_dispatch_once = PTHREAD_ONCE_INIT;

static float g_srgb_u8_lut[256];
static pthread_once_t g_srgb_u8_once = PTHREAD_ONCE_INIT;

static float g_srgb_u16_lut[65536];
static pthread_once_t g_srgb_u16_once = PTHREAD_ONCE_INIT;

static inline float srgb_to_linear(const float v) {
    if (v <= 0.04045f) return v / 12.92f;
    return powf((v + 0.055f) / 1.055f, 2.4f);
}

static void cvvdp_init_srgb_u8_once(void) {
    for (int i = 0; i < 256; i++)
        g_srgb_u8_lut[i] = srgb_to_linear((float)i / 255.0f);
}

static void cvvdp_init_srgb_u16_once(void) {
    for (int i = 0; i < 65536; i++)
        g_srgb_u16_lut[i] = srgb_to_linear((float)i / 65535.0f);
}

static void cvvdp_init_dispatch_once(void) {
    g_cvvdp_dispatch = cvvdp_resolve_dispatch();
}

const CvvdpSimdDispatch* cvvdp_resolve_dispatch(void) {
#if defined(__x86_64__)
    if (cvvdp_x86_has_avx2_fma())
        return &cvvdp_dispatch_avx2;
#elif defined(__aarch64__)
    return &cvvdp_dispatch_neon;
#endif
    return &cvvdp_dispatch_c;
}

static inline void cvvdp_cpu_relax(void) {
#if defined(__aarch64__)
    __asm__ volatile("yield" ::: "memory");
#elif defined(__x86_64__)
    __asm__ volatile("pause" ::: "memory");
#endif
}

static void cvvdp_run_task_range(CvvdpThreadPool* const pool, CvvdpTaskFn const task,
                                 void* const task_data, const int item_count,
                                 const int chunk_size, const int worker_id)
{
    for (;;) {
        const int start = atomic_fetch_add_explicit(&pool->next_index, chunk_size, memory_order_relaxed);
        if (start >= item_count) break;
        task(task_data, start, imin(start + chunk_size, item_count), worker_id);
    }
}

#define CVVDP_POOL_SPIN_ITERS 4000

static void* cvvdp_thread_pool_worker(void* arg) {
    CvvdpWorkerArg* const warg = (CvvdpWorkerArg*)arg;
    CvvdpThreadPool* const pool = warg->pool;
    const int worker_id = warg->worker_id;
    int generation = 0;

    for (;;) {
        int cur_gen = atomic_load_explicit(&pool->generation, memory_order_acquire);
        for (int s = 0; s < CVVDP_POOL_SPIN_ITERS && cur_gen == generation &&
                        !atomic_load_explicit(&pool->stop, memory_order_acquire); s++) {
            cvvdp_cpu_relax();
            cur_gen = atomic_load_explicit(&pool->generation, memory_order_acquire);
        }
        if (cur_gen == generation && !atomic_load_explicit(&pool->stop, memory_order_acquire)) {
            pthread_mutex_lock(&pool->mutex);
            atomic_fetch_add_explicit(&pool->sleeping_workers, 1, memory_order_seq_cst);
            while (!atomic_load_explicit(&pool->stop, memory_order_seq_cst) &&
                   atomic_load_explicit(&pool->generation, memory_order_seq_cst) == generation)
                pthread_cond_wait(&pool->work_cond, &pool->mutex);
            atomic_fetch_sub_explicit(&pool->sleeping_workers, 1, memory_order_seq_cst);
            cur_gen = atomic_load_explicit(&pool->generation, memory_order_acquire);
            pthread_mutex_unlock(&pool->mutex);
        }
        if (atomic_load_explicit(&pool->stop, memory_order_acquire)) break;
        generation = cur_gen;
        cvvdp_run_task_range(pool, pool->task, pool->task_data, pool->item_count, pool->chunk_size, worker_id);
        if (atomic_fetch_sub_explicit(&pool->remaining, 1, memory_order_seq_cst) == 1 &&
            atomic_load_explicit(&pool->main_sleeping, memory_order_seq_cst)) {
            pthread_mutex_lock(&pool->mutex);
            pthread_cond_signal(&pool->done_cond);
            pthread_mutex_unlock(&pool->mutex);
        }
    }
    return NULL;
}

static unsigned get_threadcnt(const unsigned threads) {
    long count = threads ? 0 : sysconf(_SC_NPROCESSORS_ONLN);
    unsigned requested = threads ? threads : (count > 0 ? (unsigned)count : 1);
    return requested > CVVDP_MAX_THREADS ? CVVDP_MAX_THREADS : requested;
}

static void cvvdp_thread_pool_destroy(CvvdpThreadPool* const pool) {
    if (!pool) return;
    pthread_mutex_lock(&pool->mutex);
    atomic_store_explicit(&pool->stop, true, memory_order_seq_cst);
    pthread_cond_broadcast(&pool->work_cond);
    pthread_mutex_unlock(&pool->mutex);
    for (int i = 0; i < pool->worker_count; i++) pthread_join(pool->threads[i], NULL);
    pthread_mutex_destroy(&pool->mutex);
    pthread_cond_destroy(&pool->work_cond);
    pthread_cond_destroy(&pool->done_cond);
    free(pool);
}

static CvvdpThreadPool* cvvdp_thread_pool_create(const unsigned total_threads) {
    if (total_threads <= 1) return NULL;
    CvvdpThreadPool* const pool = aligned_alloc(_Alignof(CvvdpThreadPool), sizeof(CvvdpThreadPool));
    if (!pool) return NULL;
    const int want = (int)total_threads - 1;
    atomic_init(&pool->next_index, 0); atomic_init(&pool->generation, 0);
    atomic_init(&pool->remaining, 0);  atomic_init(&pool->sleeping_workers, 0);
    atomic_init(&pool->main_sleeping, false); atomic_init(&pool->stop, false);

    if (pthread_mutex_init(&pool->mutex, NULL) != 0) { free(pool); return NULL; }
    if (pthread_cond_init(&pool->work_cond, NULL) != 0) { pthread_mutex_destroy(&pool->mutex); free(pool); return NULL; }
    if (pthread_cond_init(&pool->done_cond, NULL) != 0) { pthread_cond_destroy(&pool->work_cond); pthread_mutex_destroy(&pool->mutex); free(pool); return NULL; }

    for (int i = 0; i < want; i++) {
        pool->worker_args[i] = (CvvdpWorkerArg){ pool, i + 1 };
        if (pthread_create(&pool->threads[i], NULL, cvvdp_thread_pool_worker, &pool->worker_args[i]) != 0) {
            pool->worker_count = i;
            cvvdp_thread_pool_destroy(pool);
            return NULL;
        }
    }
    pool->worker_count = want;
    return pool;
}

static void cvvdp_parallel_for(CvvdpThreadPool* const pool, const int item_count,
                               const int min_chunk_size, CvvdpTaskFn const task, void* const task_data)
{
    if (item_count <= 0) return;
    const int pcnt = pool ? pool->worker_count + 1 : 1;
    const int chunk = imax(min_chunk_size, (item_count + pcnt * 4 - 1) / (pcnt * 4));
    if (!pool || pool->worker_count == 0 || item_count <= chunk) { task(task_data, 0, item_count, 0); return; }

    pool->task = task; pool->task_data = task_data; pool->item_count = item_count; pool->chunk_size = chunk;
    atomic_store_explicit(&pool->next_index, 0, memory_order_relaxed);
    atomic_store_explicit(&pool->remaining, pool->worker_count + 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&pool->generation, 1, memory_order_seq_cst);
    if (atomic_load_explicit(&pool->sleeping_workers, memory_order_seq_cst) > 0) {
        pthread_mutex_lock(&pool->mutex);
        pthread_cond_broadcast(&pool->work_cond);
        pthread_mutex_unlock(&pool->mutex);
    }
    cvvdp_run_task_range(pool, task, task_data, item_count, chunk, 0);
    if (atomic_fetch_sub_explicit(&pool->remaining, 1, memory_order_seq_cst) > 1) {
        for (int s = 0; s < CVVDP_POOL_SPIN_ITERS; s++) {
            if (atomic_load_explicit(&pool->remaining, memory_order_acquire) == 0) return;
            cvvdp_cpu_relax();
        }
        pthread_mutex_lock(&pool->mutex);
        atomic_store_explicit(&pool->main_sleeping, true, memory_order_seq_cst);
        while (atomic_load_explicit(&pool->remaining, memory_order_seq_cst) != 0)
            pthread_cond_wait(&pool->done_cond, &pool->mutex);
        atomic_store_explicit(&pool->main_sleeping, false, memory_order_seq_cst);
        pthread_mutex_unlock(&pool->mutex);
    }
}

const char* cvvdp_error_string(const FcvvdpError error) {
    static const char* const names[] = {
        "Success", "Null pointer", "Invalid dimensions", "Invalid format",
        "Invalid display model", "Out of memory", "Dimension mismatch", "Not initialized",
    };
    const unsigned idx = 0u - (unsigned)error;
    return idx < sizeof(names) / sizeof(names[0]) ? names[idx] : "Unknown error";
}

static float cvvdp_compute_ppd(const Display* d) {
    const float ar = (float)d->resolution_width / (float)d->resolution_height;
    const float diag_mm = d->diagonal_size_inches * 25.4f;
    const float width_m = ar * sqrtf(diag_mm * diag_mm / (1.0f + ar * ar)) / 1000.0f;
    return (float)M_PI / (360.0f * atanf(0.5f * width_m / (float)d->resolution_width / d->viewing_distance_meters));
}

typedef struct DisplayPreset {
    FcvvdpDisplayModel model;
    unsigned w, h;
    float dist, diag, peak, contrast, ambient;
    bool is_hdr;
} DisplayPreset;

// -ffast-math permits the compiler to assume isfinite() is always true.
static bool finite_float(float x) {
    uint32_t bits;
    memcpy(&bits, &x, sizeof(bits));
    return (bits & 0x7f800000u) != 0x7f800000u;
}

static bool cvvdp_init_display(Display* const d, const FcvvdpDisplayModel model, const FcvvdpDisplayParams* custom) {
    if (model == CVVDP_DISPLAY_CUSTOM) {
        if (!custom || custom->resolution_width <= 0 || custom->resolution_height <= 0 ||
            !finite_float(custom->viewing_distance_meters) || custom->viewing_distance_meters <= 0 ||
            !finite_float(custom->diagonal_size_inches) || custom->diagonal_size_inches <= 0 ||
            !finite_float(custom->max_luminance) || custom->max_luminance <= 0 ||
            !finite_float(custom->contrast) || custom->contrast < 1 ||
            !finite_float(custom->ambient_light) || custom->ambient_light < 0 ||
            !finite_float(custom->reflectivity) || custom->reflectivity < 0 || custom->reflectivity > 1)
            return false;
        *d = (Display){
            custom->resolution_width, custom->resolution_height, custom->viewing_distance_meters,
            custom->diagonal_size_inches, custom->max_luminance, custom->contrast,
            custom->ambient_light, custom->reflectivity, 1.0f, custom->is_hdr, 0, 0, 0
        };
    } else {
        static const DisplayPreset presets[] = {
            { CVVDP_DISPLAY_STANDARD_4K,              3840, 2160, 0.7472f, 30.0f,   200.0f,  1000.0f,    250.0f, false },
            { CVVDP_DISPLAY_STANDARD_HDR_PQ,          3840, 2160, 0.7472f, 30.0f,   1500.0f, 1000000.0f, 10.0f,  true  },
            { CVVDP_DISPLAY_STANDARD_HDR_HLG,         3840, 2160, 0.7472f, 30.0f,   1500.0f, 1000000.0f, 10.0f,  true  },
            { CVVDP_DISPLAY_STANDARD_HDR_LINEAR,      3840, 2160, 0.7472f, 30.0f,   1500.0f, 1000000.0f, 10.0f,  true  },
            { CVVDP_DISPLAY_STANDARD_HDR_DARK,        3840, 2160, 0.7472f, 30.0f,   1500.0f, 1000000.0f, 0.0f,   true  },
            { CVVDP_DISPLAY_STANDARD_HDR_LINEAR_ZOOM, 3840, 2160, 0.25f,   30.0f,   10000.0f,1000000.0f, 10.0f,  true  },
            { CVVDP_DISPLAY_STANDARD_HMD,             1440, 1600, 3.0f,    0.0f,    100.0f,  1000.0f,    0.0f,   false },
            { CVVDP_DISPLAY_STANDARD_PHONE,           2400, 1080, 0.4f,    6.0f,    500.0f,  10000.0f,   250.0f, false },
            { CVVDP_DISPLAY_SDR_4K_30,                3840, 2160, 0.6f,    30.0f,   100.0f,  1000.0f,    250.0f, false },
            { CVVDP_DISPLAY_SDR_FHD_24,               1920, 1080, 0.6f,    24.0f,   100.0f,  1000.0f,    250.0f, false },
            { CVVDP_DISPLAY_HTC_VIVE_PRO,             1440, 1600, 3.0f,    0.0f,    133.3f,  1333.0f,    0.0f,   false },
            { CVVDP_DISPLAY_IPHONE_12_PRO,            2532, 1170, 0.508f,  6.1f,    825.0f,  2062500.0f, 250.0f, false },
            { CVVDP_DISPLAY_IPHONE_14_PRO,            2532, 1170, 0.508f,  6.1f,    1025.0f, 2562500.0f, 250.0f, false },
            { CVVDP_DISPLAY_IPHONE_14_PRO_VERT,       1170, 2532, 0.508f,  6.1f,    1025.0f, 2562500.0f, 250.0f, false },
            { CVVDP_DISPLAY_IPHONE_14_PRO_HDR,        2532, 1170, 0.508f,  6.1f,    1590.0f, 3975000.0f, 10.0f,  true  },
            { CVVDP_DISPLAY_IPHONE_14_PRO_HDR_VERT,   1170, 2532, 0.508f,  6.1f,    1590.0f, 3975000.0f, 10.0f,  true  },
            { CVVDP_DISPLAY_IPAD_PRO_12_9,            2732, 2048, 0.508f,  12.9f,   600.0f,  1621.6216f, 250.0f, false },
            { CVVDP_DISPLAY_MACBOOK_PRO_16,           3072, 1920, 0.635f,  16.0f,   500.0f,  1351.3513f, 250.0f, false },
            { CVVDP_DISPLAY_LG_OLED_2017_SDR,         3840, 2160, 2.5654f, 64.5f,   272.0f,  19428.57f,  100.0f, false },
            { CVVDP_DISPLAY_LG_OLED_2017_HDR,         3840, 2160, 2.5654f, 64.5f,   754.0f,  19842.105f, 100.0f, true  },
            { CVVDP_DISPLAY_EIZO_CG3146,              4096, 2160, 0.73406f,31.063f, 300.0f,  3000.0f,    0.0f,   false },
            { CVVDP_DISPLAY_65INCH_HDR_PQ_4KNIT,      3840, 2160, 1.98f,   65.0f,   4000.0f, 1000000.0f, 5.0f,   true  },
            { CVVDP_DISPLAY_65INCH_HDR_PQ_2KNIT,      3840, 2160, 1.98f,   65.0f,   2000.0f, 1000000.0f, 5.0f,   true  },
            { CVVDP_DISPLAY_65INCH_HDR_PQ_1KNIT,      3840, 2160, 1.98f,   65.0f,   1000.0f, 1000000.0f, 5.0f,   true  },
            { CVVDP_DISPLAY_LG_OLED_2026_HDR_PQ,      3840, 2160, 2.200148f,64.9f,  3000.0f, 6000000.0f, 5.0f,   true  },
            { CVVDP_DISPLAY_CID22_MCOS,               3840, 2160, 0.45f,   30.0f,   10000.0f,1000000.0f, 0.1f,   true  },
        };
        const DisplayPreset fhd = { CVVDP_DISPLAY_STANDARD_FHD, 1920, 1080, 0.6f, 24.0f, 200.0f, 1000.0f, 250.0f, false };
        const DisplayPreset* p = model == CVVDP_DISPLAY_STANDARD_FHD ? &fhd : NULL;
        for (size_t i = 0; i < sizeof(presets) / sizeof(presets[0]); i++)
            if (presets[i].model == model) { p = &presets[i]; break; }
        if (!p) return false;
        const float diag = (p->diag > 0.0f) ? p->diag : (2.0f * p->dist * tanf(55.0f * (float)M_PI / 180.0f) / 0.0254f);
        *d = (Display){ p->w, p->h, p->dist, diag, p->peak, p->contrast, p->ambient, 0.005f, 1.0f, p->is_hdr, 0, 0, 0 };
    }
    d->ppd = cvvdp_compute_ppd(d);
    d->black_level = d->max_luminance / d->contrast;
    d->refl_level = d->ambient_light * d->reflectivity / (float)M_PI;
    return finite_float(d->ppd) && d->ppd > 0 && d->ppd <= 1e6f &&
           d->max_luminance + d->black_level + d->refl_level <= 30000.0f;
}

FcvvdpError cvvdp_get_display_params(const FcvvdpDisplayModel model, FcvvdpDisplayParams* const out) {
    if (!out) return CVVDP_ERROR_NULL_POINTER;
    Display d;
    if (!cvvdp_init_display(&d, model, NULL)) return CVVDP_ERROR_INVALID_MODEL;
    *out = (FcvvdpDisplayParams){
        d.resolution_width, d.resolution_height, d.viewing_distance_meters, d.diagonal_size_inches,
        d.max_luminance, d.contrast, d.ambient_light, d.reflectivity, d.is_hdr
    };
    return CVVDP_OK;
}

// The caller overwrites the frequency scratch buffer before each transform.
static void cvvdp_inverse_rfft(float* const inp, const int in_sz, float* const output, const int size) {
    if (in_sz > size / 2) inp[size / 2] *= 0.5f;
    inp[0] *= 0.5f;
    memset(output, 0, (size_t)size * sizeof(float));
    for (int i = 0; i < size; i++)
        for (int k = 0; k < in_sz; k++)
            output[(i + in_sz - 1) % size] += 2.0f * inp[k] * cosf(2.0f * (float)M_PI * k * i / size) / size;
}

static void cvvdp_temporal_filter_destroy(TemporalFilter* const f) {
    for (int j = 0; j < 4; j++) { free(f->kernel[j]); f->kernel[j] = NULL; }
}

static FcvvdpError cvvdp_temporal_filter_init(TemporalFilter* const f, const float fps) {
    f->size = (fps <= 0) ? 1 : imax(1, (int)(ceilf(0.25f * fps / 2.0f) * 2) + 1);
    const int n = f->size / 2 + 1;
    float* freq = cvvdp_alloc_float(n), *dom = cvvdp_alloc_float(n);
    if (!freq || !dom) goto fail;
    for (int j = 0; j < 4; j++)
        if (!(f->kernel[j] = cvvdp_alloc_float(f->size))) goto fail;
    for (int i = 0; i < n; i++) freq[i] = fps * i / (2.0f * n);
    for (int j = 0; j < 4; j++) {
        for (int i = 0; i < n; i++) {
            float x = powf(freq[i], CVVDP_BETA_TF[j]);
            if (j == 3) { x -= powf(5.0f, CVVDP_BETA_TF[3]); x *= x; }
            dom[i] = expf(-x / CVVDP_SIGMA_TF[j]);
        }
        cvvdp_inverse_rfft(dom, n, f->kernel[j], f->size);
    }
    free(freq); free(dom);
    return CVVDP_OK;
fail:
    free(freq); free(dom);
    cvvdp_temporal_filter_destroy(f);
    return CVVDP_ERROR_OUT_OF_MEMORY;
}

static FcvvdpError cvvdp_temporal_ring_init(TemporalRingBuf* const r, const int w, const int h, const float fps) {
    *r = (TemporalRingBuf){ .width = w, .height = h };
    FcvvdpError err = cvvdp_temporal_filter_init(&r->filter, fps);
    if (err != CVVDP_OK) return err;
    r->max_frames = r->filter.size;
    const size_t frame = (size_t)w * h * 3;
    if (r->max_frames > 1 && (frame > SIZE_MAX / sizeof(cvvdp_ring_t) / r->max_frames ||
        !(r->data = calloc(frame * r->max_frames, sizeof(cvvdp_ring_t))))) {
        cvvdp_temporal_filter_destroy(&r->filter);
        return CVVDP_ERROR_OUT_OF_MEMORY;
    }
    return CVVDP_OK;
}

static void cvvdp_temporal_ring_destroy(TemporalRingBuf* const r) {
    free(r->data); r->data = NULL;
    cvvdp_temporal_filter_destroy(&r->filter);
}
static void cvvdp_temporal_ring_reset(TemporalRingBuf* const r) { r->num_frames = 0; r->current_index = 0; }
static cvvdp_ring_t* cvvdp_temporal_ring_advance(TemporalRingBuf* const r) {
    r->num_frames = imin(r->max_frames, r->num_frames + 1);
    r->current_index = (r->current_index + r->max_frames - 1) % r->max_frames;
    return r->data + (size_t)r->current_index * (size_t)r->width * r->height * 3;
}
static const cvvdp_ring_t* cvvdp_temporal_ring_get_frame(const TemporalRingBuf* const r, int age) {
    if (r->num_frames == 0) return NULL;
    if (age >= r->num_frames) age = r->num_frames - 1;
    return r->data + (size_t)((r->current_index + age) % r->max_frames) * (size_t)r->width * r->height * 3;
}

static float cvvdp_reduce_border_px(const float* const src, const int w, const int h, const int x, const int y) {
    float v = 0.0f;
    for (int dy = -2; dy <= 2; dy++) {
        const float* const row = src + (size_t)cvvdp_reflect(y * 2 + dy, h) * w;
        float s = 0.0f;
        for (int dx = -2; dx <= 2; dx++) s += GAUSS_PYR_KERNEL[dx + 2] * row[cvvdp_reflect(x * 2 + dx, w)];
        v += GAUSS_PYR_KERNEL[dy + 2] * s;
    }
    return v;
}

static void cvvdp_compute_expand_border(const float* const original, float* const border, const int w, const int h) {
    const int sw = (w + 1) >> 1, sh = (h + 1) >> 1;
    for (int x = -1; x <= sw; x++) {
        border[x + 1] = cvvdp_reduce_border_px(original, w, h, x, -1);
        border[sw + 3 + x] = cvvdp_reduce_border_px(original, w, h, x, sh);
    }
    for (int y = 0; y < sh; y++) {
        border[2 * (sw + 2) + y * 2]     = cvvdp_reduce_border_px(original, w, h, -1, y);
        border[2 * (sw + 2) + y * 2 + 1] = cvvdp_reduce_border_px(original, w, h, sw, y);
    }
}

static void cvvdp_reduce_border_px_l0(const cvvdp_ring_t* const ref, const cvvdp_ring_t* const del,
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
            const float rv = (float)ref[roff + rx];
            rs += wx * rv; ds += wx * (rv + (float)del[roff + rx]);
        }
        vr += GAUSS_PYR_KERNEL[dy + 2] * rs;
        vd += GAUSS_PYR_KERNEL[dy + 2] * ds;
    }
    *out_ref = vr; *out_dst = vd;
}

static void cvvdp_compute_expand_border_l0(const cvvdp_ring_t* const ref, const cvvdp_ring_t* const del,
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
                    vr += GAUSS_PYR_KERNEL[k] * (w2 * (float)r[0] + w1 * ((float)r[-1] + (float)r[1]) + w0 * ((float)r[-2] + (float)r[2]));
                    vd += GAUSS_PYR_KERNEL[k] * (w2 * (float)d[0] + w1 * ((float)d[-1] + (float)d[1]) + w0 * ((float)d[-2] + (float)d[2]));
                }
                br[x + 1] = vr; bd[x + 1] = vr + vd;
            } else {
                cvvdp_reduce_border_px_l0(ref, del, w, h, x, tb_y[side], &br[x + 1], &bd[x + 1]);
            }
        }
    }
    for (int y = 0; y < sh; y++) {
        cvvdp_reduce_border_px_l0(ref, del, w, h, -1, y, &border_ref[2 * (sw + 2) + y * 2], &border_dst[2 * (sw + 2) + y * 2]);
        cvvdp_reduce_border_px_l0(ref, del, w, h, sw, y, &border_ref[2 * (sw + 2) + y * 2 + 1], &border_dst[2 * (sw + 2) + y * 2 + 1]);
    }
}

static int cvvdp_get_band_frequencies(const int w, const int h, const float ppd, float* const out_freqs) {
    const int max_res = (int)log2f((float)imin(w, h)) - 1;
    const int max_ppd = (int)ceilf(-log2f(0.4f / 0.3228f / ppd)) + 3;
    const int max_level = imax(1, imin(max_res, imin(max_ppd, CVVDP_MAX_LEVELS)));
    out_freqs[0] = 0.5f * ppd;
    for (int i = 1; i < max_level; i++) out_freqs[i] = 0.3228f * 0.5f * ppd / (float)(1 << (i - 1));
    return max_level;
}

static FcvvdpError cvvdp_csf_init(Csf* const csf, const int width, const int height, const float ppd) {
    float freqs[CVVDP_MAX_LEVELS];
    csf->num_bands = cvvdp_get_band_frequencies(width, height, ppd, freqs);
    csf->log_S_LUT = cvvdp_alloc_float((size_t)csf->num_bands * 4 * CVVDP_LUT_SIZE);
    csf->S_fine_LUT = cvvdp_alloc_float((size_t)csf->num_bands * (CVVDP_CSF_FINE_SIZE + 1) * 4);
    if (!csf->log_S_LUT || !csf->S_fine_LUT) {
        free(csf->log_S_LUT); free(csf->S_fine_LUT);
        csf->log_S_LUT = csf->S_fine_LUT = NULL;
        return CVVDP_ERROR_OUT_OF_MEMORY;
    }
    const float span = LOG10_L_BKG[31] - LOG10_L_BKG[0], ch_gain[4] = { 1.0f, 1.45f, 1.0f, 1.0f };
    csf->log2_scale = (float)CVVDP_CSF_FINE_SIZE * 0.3010299956639812f / span;
    csf->log2_bias  = -(float)CVVDP_CSF_FINE_SIZE * LOG10_L_BKG[0] / span;

    for (int b = 0; b < csf->num_bands; b++) {
        const float lf = log10f(freqs[b]);
        int ri = 0;
        for (int i = 1; i < CVVDP_LUT_SIZE && LOG10_RHO[i] <= lf; i++) ri = i;
        ri = imin(ri, 30);
        const float slope = (lf - LOG10_RHO[ri]) / (LOG10_RHO[ri + 1] - LOG10_RHO[ri]);
        for (int ch = 0; ch < 4; ch++)
            for (int l = 0; l < CVVDP_LUT_SIZE; l++)
                csf->log_S_LUT[(b * 4 + ch) * CVVDP_LUT_SIZE + l] = D2LUT[ch][l][ri] + (D2LUT[ch][l][ri + 1] - D2LUT[ch][l][ri]) * slope;
        float* const fine = csf->S_fine_LUT + (size_t)b * (CVVDP_CSF_FINE_SIZE + 1) * 4;
        for (int k = 0; k <= CVVDP_CSF_FINE_SIZE; k++) {
            const float f31 = (float)k * (31.0f / (float)CVVDP_CSF_FINE_SIZE);
            const int i0 = iclip((int)f31, 0, 30);
            const float a = fclip(f31 - (float)i0, 0.0f, 1.0f);
            for (int ch = 0; ch < 4; ch++) {
                const float* const lut = csf->log_S_LUT + (b * 4 + ch) * CVVDP_LUT_SIZE;
                fine[k * 4 + ch] = powf(10.0f, lut[i0] * (1.0f - a) + lut[i0 + 1] * a + CVVDP_SENSITIVITY_CORRECTION / 20.0f) * ch_gain[ch];
            }
        }
    }
    return CVVDP_OK;
}

static void cvvdp_csf_destroy(Csf* const csf) {
    free(csf->log_S_LUT); free(csf->S_fine_LUT);
    csf->log_S_LUT = csf->S_fine_LUT = NULL;
}

static float cvvdp_csf_sensitivity(const Csf* const csf, const float L_bkg, const int band, const int ch) {
    float frac = 31.0f * (log10f(L_bkg) - LOG10_L_BKG[0]) / (LOG10_L_BKG[31] - LOG10_L_BKG[0]);
    const int i0 = iclip((int)frac, 0, 30);
    frac = fclip(frac - (float)i0, 0.0f, 1.0f);
    const float* const lut = csf->log_S_LUT + (band * 4 + ch) * CVVDP_LUT_SIZE;
    return powf(10.0f, lut[i0] * (1.0f - frac) + lut[i0 + 1] * frac + CVVDP_SENSITIVITY_CORRECTION / 20.0f);
}

static float cvvdp_to_jod(const float q) {
    return (q > 0.1f) ? (10.0f - CVVDP_JOD_A * powf(q, CVVDP_JOD_EXP))
                      : (10.0f - CVVDP_JOD_A * powf(0.1f, CVVDP_JOD_EXP - 1.0f) * q);
}

/* -- Task wrappers -- */

static void cvvdp_ingest_task(void* user_data, int start, int end, int worker_id) {
    g_cvvdp_dispatch->ingest_rows((const CvvdpIngestTaskData*)user_data, start, end, worker_id);
}

static void cvvdp_temporal_plane_task(void* user_data, int start, int end, int worker_id) {
    g_cvvdp_dispatch->temporal_plane_chunk((const CvvdpTemporalPlaneTaskData*)user_data, start, end, worker_id);
}

typedef struct CvvdpBatchReduceBorderTaskData {
    CvvdpReduceTaskData slots[8];
    float* borders[8];
    float* const* worker_scratch;
    int num_slots;
    int rows_per_slot;
} CvvdpBatchReduceBorderTaskData;

static void cvvdp_batch_reduce_border_task(void* user_data, int start, int end, int worker_id) {
    const CvvdpBatchReduceBorderTaskData* const b = (const CvvdpBatchReduceBorderTaskData*)user_data;
    const int rps = b->rows_per_slot;
    const int reduce_total = b->num_slots * rps;
    float* const scratch = b->worker_scratch[worker_id];

    int cur = start;
    while (cur < end && cur < reduce_total) {
        const int s = cur / rps;
        const int s_row = cur - s * rps;
        const int s_end = imin(imin(end, reduce_total) - s * rps, rps);
        g_cvvdp_dispatch->gauss_pyr_reduce_rows(&b->slots[s], s_row, s_end, scratch);
        cur = s * rps + s_end;
    }
    while (cur < end) {
        const int s = cur - reduce_total;
        cvvdp_compute_expand_border(b->slots[s].src, b->borders[s],
                                    b->slots[s].src_w, b->slots[s].src_h);
        cur++;
    }
}

static void cvvdp_level_score_task(void* user_data, int start, int end, int worker_id) {
    const CvvdpLevelScoreTaskData* const d = (const CvvdpLevelScoreTaskData*)user_data;
    const int tx_cnt = d->tiles_x;
    for (int tid = start; tid < end; tid++) {
        const int ty = tid / tx_cnt;
        const int tx = tid - ty * tx_cnt;
        const int x0 = tx * d->tile_w;
        const int x1 = imin(x0 + d->tile_w, d->width);
        const int y0 = ty * d->tile_h;
        const int y1 = imin(y0 + d->tile_h, d->height);
        g_cvvdp_dispatch->level_score_tile(d, x0, x1, y0, y1, worker_id);
    }
}

#define CVVDP_LARGE_LEVEL_THRESHOLD 16384

static double cvvdp_process_pyramid(FcvvdpCtx* const c, const bool l0_already_reduced) {
    const int num_levels = c->csf.num_bands;
    CvvdpThreadPool* const pool = c->thread_pool;
    const int nch = c->ring_ref.num_frames > 1 ? 4 : 3, num_slots = nch * 2;
    const int participant_count = pool ? pool->worker_count + 1 : 1;

    const float* cur_ref[4] = {0}, *cur_dst[4] = {0};
    float* next_ref[4] = { c->pyr_scratch_a[0], c->pyr_scratch_a[1], c->pyr_scratch_a[2], c->pyr_scratch_a[3] };
    float* next_dst[4] = { c->pyr_scratch_a[4], c->pyr_scratch_a[5], c->pyr_scratch_a[6], c->pyr_scratch_a[7] };
    float* alt_ref[4]  = { c->pyr_scratch_b[0], c->pyr_scratch_b[1], c->pyr_scratch_b[2], c->pyr_scratch_b[3] };
    float* alt_dst[4]  = { c->pyr_scratch_b[4], c->pyr_scratch_b[5], c->pyr_scratch_b[6], c->pyr_scratch_b[7] };

    double total_score = 0.0;
    int cw = c->width, ch_h = c->height;

    for (int lev = 0; lev < num_levels; lev++) {
        const size_t lev_size = (size_t)cw * ch_h;
        const bool is_baseband = (lev == num_levels - 1);
        const bool is_large = (pool != NULL && lev_size >= CVVDP_LARGE_LEVEL_THRESHOLD);
        const double inv_n = 1.0 / (double)lev_size;

        if (!is_baseband) {
            const int sh = (ch_h + 1) >> 1;
            if (lev == 0 && l0_already_reduced) {
                for (int ch = 0; ch < nch; ch++)
                    cvvdp_compute_expand_border_l0(c->L0_ref[ch], c->L0_del[ch], c->pyr_border[ch], c->pyr_border[4 + ch], cw, ch_h);
            } else if (lev == 0) {
                // Long filters use the scalar path. Level two is not live yet.
                float* tmp_r = alt_ref[0], *tmp_d = alt_dst[0];
                for (int ch = 0; ch < nch; ch++) {
                    for (size_t i = 0; i < lev_size; i++) {
                        tmp_r[i] = (float)c->L0_ref[ch][i];
                        tmp_d[i] = tmp_r[i] + (float)c->L0_del[ch][i];
                    }
                    CvvdpReduceTaskData rr = { tmp_r, next_ref[ch], cw, ch_h }, rd = { tmp_d, next_dst[ch], cw, ch_h };
                    g_cvvdp_dispatch->gauss_pyr_reduce_rows(&rr, 0, sh, c->worker_scratch[0]);
                    g_cvvdp_dispatch->gauss_pyr_reduce_rows(&rd, 0, sh, c->worker_scratch[0]);
                    cvvdp_compute_expand_border(tmp_r, c->pyr_border[ch], cw, ch_h);
                    cvvdp_compute_expand_border(tmp_d, c->pyr_border[4 + ch], cw, ch_h);
                }
            } else {
                CvvdpBatchReduceBorderTaskData br = { .worker_scratch = c->worker_scratch, .num_slots = num_slots, .rows_per_slot = sh };
                for (int ch = 0; ch < nch; ch++) {
                    br.slots[ch] = (CvvdpReduceTaskData){ cur_ref[ch], next_ref[ch], cw, ch_h };
                    br.borders[ch] = c->pyr_border[ch];
                    br.slots[nch + ch] = (CvvdpReduceTaskData){ cur_dst[ch], next_dst[ch], cw, ch_h };
                    br.borders[nch + ch] = c->pyr_border[4 + ch];
                }
                if (is_large) cvvdp_parallel_for(pool, num_slots * sh + num_slots, 8, cvvdp_batch_reduce_border_task, &br);
                else          cvvdp_batch_reduce_border_task(&br, 0, num_slots * sh + num_slots, 0);
            }

            CvvdpPartialSq partials[CVVDP_MAX_THREADS];
            const int pcnt = is_large ? participant_count : 1;
            memset(partials, 0, (size_t)pcnt * sizeof(CvvdpPartialSq));

            int tile_w = imin(cw, CVVDP_TILE_W), tiles_x = (cw + tile_w - 1) / tile_w;
            int tile_h = ch_h, tiles_y = 1;
            if (is_large) {
                const int target_tiles = participant_count * 3, max_ty = imax(1, ch_h / 64);
                const int min_tx = (target_tiles + max_ty - 1) / max_ty;
                if (min_tx > tiles_x) {
                    tiles_x = imin(min_tx, imax(1, cw / 256));
                    tile_w = imin(CVVDP_TILE_W, ((cw + tiles_x - 1) / tiles_x + 1) & ~1);
                    tiles_x = (cw + tile_w - 1) / tile_w;
                }
                const int target_ty = imax(1, (target_tiles + tiles_x - 1) / tiles_x);
                tile_h = (imax(32, (ch_h + target_ty - 1) / target_ty) + 1) & ~1;
                tiles_y = (ch_h + tile_h - 1) / tile_h;
            }

            CvvdpLevelScoreTaskData ls = {
                .S_fine_LUT = c->csf.S_fine_LUT + (size_t)lev * (CVVDP_CSF_FINE_SIZE + 1) * 4,
                .log2_scale = c->csf.log2_scale, .log2_bias = c->csf.log2_bias,
                .contrast_scale = lev == 0 ? 1.0f : 2.0f,
                .width = cw, .height = ch_h, .num_channels = nch,
                .tile_w = tile_w, .tile_h = tile_h, .tiles_x = tiles_x,
                .src_is_l0_pair = (lev == 0), .partials = partials, .worker_scratch = c->worker_scratch,
            };
            for (int ch = 0; ch < nch; ch++) {
                ls.src_ref[ch] = cur_ref[ch]; ls.src_dst[ch] = cur_dst[ch];
                ls.src_ref_l0[ch] = c->L0_ref[ch]; ls.src_del_l0[ch] = c->L0_del[ch];
                ls.red_ref[ch] = next_ref[ch]; ls.red_dst[ch] = next_dst[ch];
                ls.border_ref[ch] = c->pyr_border[ch]; ls.border_dst[ch] = c->pyr_border[4 + ch];
            }

            if (is_large && tiles_x * tiles_y > 1)
                cvvdp_parallel_for(pool, tiles_x * tiles_y, 1, cvvdp_level_score_task, &ls);
            else
                for (int tx = 0; tx < tiles_x; tx++)
                    g_cvvdp_dispatch->level_score_tile(&ls, tx * tile_w, imin((tx + 1) * tile_w, cw), 0, ch_h, 0);

            for (int ch = 0; ch < nch; ch++) {
                double sum = 0.0;
                for (int t = 0; t < pcnt; t++) sum += partials[t].sum[ch];
                const double m = sum * inv_n;
                total_score += m * m;
            }
            for (int ch = 0; ch < nch; ch++) {
                cur_ref[ch] = next_ref[ch]; cur_dst[ch] = next_dst[ch];
                float* tr = next_ref[ch]; next_ref[ch] = alt_ref[ch]; alt_ref[ch] = tr;
                float* td = next_dst[ch]; next_dst[ch] = alt_dst[ch]; alt_dst[ch] = td;
            }
            cw = (cw + 1) >> 1; ch_h = (ch_h + 1) >> 1;
        } else {
            if (lev == 0) {
                for (int ch = 0; ch < nch; ch++) {
                    for (size_t i = 0; i < lev_size; i++) {
                        next_ref[ch][i] = (float)c->L0_ref[ch][i];
                        next_dst[ch][i] = next_ref[ch][i] + (float)c->L0_del[ch][i];
                    }
                    cur_ref[ch] = next_ref[ch]; cur_dst[ch] = next_dst[ch];
                }
            }
            double ref_mean = 0.0, dst_mean = 0.0;
            for (size_t i = 0; i < lev_size; i++) { ref_mean += cur_ref[0][i]; dst_mean += cur_dst[0][i]; }
            const float ref_lb = fmaxf(0.01f, (float)(ref_mean * inv_n)), dst_lb = fmaxf(0.01f, (float)(dst_mean * inv_n));
            CvvdpBasebandNormTaskData bt = {
                .ref_level = { cur_ref[0], cur_ref[1], cur_ref[2], cur_ref[3] },
                .dst_level = { cur_dst[0], cur_dst[1], cur_dst[2], cur_dst[3] },
                .ref_denom = ref_lb, .dst_denom = dst_lb,
                .sensitivity = {
                    cvvdp_csf_sensitivity(&c->csf, ref_lb, lev, 0), cvvdp_csf_sensitivity(&c->csf, ref_lb, lev, 1),
                    cvvdp_csf_sensitivity(&c->csf, ref_lb, lev, 2), cvvdp_csf_sensitivity(&c->csf, ref_lb, lev, 3),
                },
                .lev_size = (int)lev_size, .num_channels = nch,
            };
            g_cvvdp_dispatch->baseband_norm(&bt);
            for (int ch = 0; ch < nch; ch++) { const double m = bt.sum_sq[ch] * inv_n; total_score += m * m; }
        }
    }
    return pow(total_score, 0.25);
}

FcvvdpError cvvdp_create(const int width, const int height, const float fps,
                         const FcvvdpDisplayModel display_model, const unsigned threads,
                         const FcvvdpDisplayParams* const custom_params, FcvvdpCtx** const out_c)
{
    if (!out_c) return CVVDP_ERROR_NULL_POINTER;
    *out_c = NULL;
    // Strip partition products, flattened baseband indices and SIMD tails use int.
    if (width <= 0 || height <= 0 || width > INT_MAX / 32 || height > INT_MAX / 32 ||
        width > (INT_MAX - 16) / height || (size_t)width * height > SIZE_MAX / (3 * sizeof(cvvdp_ring_t)))
        return CVVDP_ERROR_INVALID_DIMENSIONS;
    if (!finite_float(fps) || fps < 0 || fps > 16384) return CVVDP_ERROR_INVALID_FORMAT;
    Display display;
    if (!cvvdp_init_display(&display, display_model, custom_params)) return CVVDP_ERROR_INVALID_MODEL;

    pthread_once(&g_cvvdp_dispatch_once, cvvdp_init_dispatch_once);
    pthread_once(&g_srgb_u8_once, cvvdp_init_srgb_u8_once);

    FcvvdpCtx* const c = (FcvvdpCtx*)calloc(1, sizeof(FcvvdpCtx));
    if (!c) return CVVDP_ERROR_OUT_OF_MEMORY;
    c->width = width; c->height = height;
    c->thread_pool = cvvdp_thread_pool_create(get_threadcnt(threads));
    c->display = display;

    const float Y_peak = c->display.max_luminance, Y_black = c->display.black_level;
    const float offset = Y_black + c->display.refl_level, exposure = c->display.exposure;
    const float sdr_scale = Y_peak - Y_black, hdr_min = fmaxf(0.005f, Y_black), hdr_scale = 100.0f * exposure;
    for (int i = 0; i < 256; i++)
        c->disp_u8_lut[i] = c->display.is_hdr
            ? (fmaxf(hdr_min, fminf(Y_peak, g_srgb_u8_lut[i] * hdr_scale)) + offset)
            : (fclip(g_srgb_u8_lut[i] * exposure, 0.0f, 1.0f) * sdr_scale + offset);

    FcvvdpError err;
    if ((err = cvvdp_csf_init(&c->csf, width, height, c->display.ppd)) != CVVDP_OK) goto fail;
    if ((err = cvvdp_temporal_ring_init(&c->ring_ref, width, height, fps)) != CVVDP_OK) goto fail;
    if ((err = cvvdp_temporal_ring_init(&c->ring_dis, width, height, fps)) != CVVDP_OK) goto fail;
    err = CVVDP_ERROR_OUT_OF_MEMORY;

    const size_t plane_size = (size_t)width * height;
    const int n_l0 = c->ring_ref.max_frames > 1 ? 4 : 3;
    for (int ch = 0; ch < n_l0; ch++) {
        c->L0_ref[ch] = (cvvdp_ring_t*)calloc(plane_size, sizeof(cvvdp_ring_t));
        c->L0_del[ch] = (cvvdp_ring_t*)calloc(plane_size, sizeof(cvvdp_ring_t));
        if (!c->L0_ref[ch] || !c->L0_del[ch]) goto fail;
    }

    const int w1 = (width + 1) >> 1, h1 = (height + 1) >> 1, w2 = (w1 + 1) >> 1, h2 = (h1 + 1) >> 1;
    const size_t lev1_sz = (size_t)w1 * h1, lev2_sz = (size_t)w2 * h2, bsz = (size_t)(2 * (w1 + 2) + 2 * h1 + 8);
    // Reserve all frame storage before either temporal ring can advance.
    const bool long_filter = c->ring_ref.max_frames > CVVDP_MAX_TEMPORAL_TAPS;
    for (int s = 0; s < 8; s++) {
        c->pyr_scratch_a[s] = cvvdp_alloc_float(c->csf.num_bands == 1 ? plane_size : lev1_sz);
        c->pyr_scratch_b[s] = cvvdp_alloc_float(long_filter && (s == 0 || s == 4) ? plane_size : lev2_sz);
        c->pyr_border[s] = cvvdp_alloc_float(bsz);
        if (!c->pyr_scratch_a[s] || !c->pyr_scratch_b[s] || !c->pyr_border[s]) goto fail;
    }

    const int pcnt = c->thread_pool ? c->thread_pool->worker_count + 1 : 1;
    const size_t tile_stride = cvvdp_tile_stride(imin(width, CVVDP_TILE_W) + 2 * CVVDP_GAUSSIAN_SIZE);
    const size_t ts = CVVDP_TILE_ROWS * tile_stride, fs = (size_t)6 * (size_t)width + (size_t)30 * (size_t)w1 + 32;
    c->worker_scratch_floats = ts > fs ? ts : fs;
    for (int t = 0; t < pcnt; t++)
        if (!(c->worker_scratch[t] = cvvdp_alloc_float(c->worker_scratch_floats))) goto fail;

    *out_c = c;
    return CVVDP_OK;
fail:
    cvvdp_destroy(c);
    return err;
}

void cvvdp_destroy(FcvvdpCtx* const c) {
    if (!c) return;
    cvvdp_thread_pool_destroy(c->thread_pool);
    cvvdp_temporal_ring_destroy(&c->ring_ref);
    cvvdp_temporal_ring_destroy(&c->ring_dis);
    cvvdp_csf_destroy(&c->csf);
    for (int ch = 0; ch < 4; ch++) { free(c->L0_ref[ch]); free(c->L0_del[ch]); }
    for (int s = 0; s < 8; s++) { free(c->pyr_scratch_a[s]); free(c->pyr_scratch_b[s]); free(c->pyr_border[s]); }
    for (int t = 0; t < CVVDP_MAX_THREADS; t++) free(c->worker_scratch[t]);
    free(c);
}

FcvvdpError cvvdp_reset(FcvvdpCtx* const c) {
    if (!c) return CVVDP_ERROR_NULL_POINTER;
    c->num_frames = 0; c->score_square_sum = 0.0;
    cvvdp_temporal_ring_reset(&c->ring_ref);
    cvvdp_temporal_ring_reset(&c->ring_dis);
    return CVVDP_OK;
}

static int cvvdp_resolve_stride(const FcvvdpImage* const img, FcvvdpError* const err) {
    int bytes;
    switch (img->format) {
        case CVVDP_PIXEL_FORMAT_RGB_FLOAT:  bytes = sizeof(float); break;
        case CVVDP_PIXEL_FORMAT_RGB_UINT8:  bytes = 1; break;
        case CVVDP_PIXEL_FORMAT_RGB_UINT16: bytes = sizeof(uint16_t); break;
        default: *err = CVVDP_ERROR_INVALID_FORMAT; return 0;
    }
    const int row = img->width * 3 * bytes;
    const int stride = img->stride ? img->stride : row;
    if (stride < row || stride % bytes || (uintptr_t)img->data % bytes ||
        (size_t)(img->height - 1) > (SIZE_MAX - row) / stride ||
        (unsigned)img->colorspace > CVVDP_COLORSPACE_HLG)
        *err = CVVDP_ERROR_INVALID_FORMAT;
    return stride;
}

FcvvdpError cvvdp_process_frame(FcvvdpCtx* const c, const FcvvdpImage* const reference,
                                const FcvvdpImage* const distorted, FcvvdpResult* const result)
{
    if (!c || !reference || !distorted || !result || !reference->data || !distorted->data)
        return CVVDP_ERROR_NULL_POINTER;
    if (c->num_frames == UINT64_MAX) return CVVDP_ERROR_INVALID_DIMENSIONS;
    if (reference->width != c->width || reference->height != c->height ||
        distorted->width != c->width || distorted->height != c->height)
        return CVVDP_ERROR_DIMENSION_MISMATCH;

    FcvvdpError err = CVVDP_OK;
    const int ref_stride = cvvdp_resolve_stride(reference, &err);
    if (err != CVVDP_OK) return err;
    const int dis_stride = cvvdp_resolve_stride(distorted, &err);
    if (err != CVVDP_OK) return err;

    if (reference->format == CVVDP_PIXEL_FORMAT_RGB_UINT16 || distorted->format == CVVDP_PIXEL_FORMAT_RGB_UINT16) {
        pthread_once(&g_srgb_u16_once, cvvdp_init_srgb_u16_once);
    }

    const size_t plane_size = (size_t)c->width * c->height;
    const bool single_frame = (c->ring_ref.max_frames == 1);
    const int h1 = (c->height + 1) >> 1, pcnt = c->thread_pool ? c->thread_pool->worker_count + 1 : 1;
    bool l0_reduced = false;

    CvvdpIngestTaskData ingest = {
        .img = { reference, distorted },
        .dst_ref = { c->L0_ref[0], c->L0_ref[1], c->L0_ref[2] },
        .dst_del = { c->L0_del[0], c->L0_del[1], c->L0_del[2] },
        .worker_scratch = c->worker_scratch, .display = &c->display,
        .disp_u8_lut = c->disp_u8_lut, .srgb_u8_lut = g_srgb_u8_lut, .srgb_u16_lut = g_srgb_u16_lut,
        .width = c->width, .height = c->height, .stride = { ref_stride, dis_stride },
        .num_strips = 1, .is_hdr = c->display.is_hdr, .write_to_ring = !single_frame,
    };

    if (!single_frame) {
        cvvdp_ring_t* const rs = cvvdp_temporal_ring_advance(&c->ring_ref);
        cvvdp_ring_t* const ds = cvvdp_temporal_ring_advance(&c->ring_dis);
        ingest.ring_y[0] = rs; ingest.ring_rg[0] = rs + plane_size; ingest.ring_yv[0] = rs + 2 * plane_size;
        ingest.ring_y[1] = ds; ingest.ring_rg[1] = ds + plane_size; ingest.ring_yv[1] = ds + 2 * plane_size;
        cvvdp_parallel_for(c->thread_pool, c->height, 8, cvvdp_ingest_task, &ingest);
    } else if (c->csf.num_bands > 1) {
        for (int ch = 0; ch < 3; ch++) { ingest.red_l1_ref[ch] = c->pyr_scratch_a[ch]; ingest.red_l1_dst[ch] = c->pyr_scratch_a[4 + ch]; }
        if (c->thread_pool && plane_size >= CVVDP_LARGE_LEVEL_THRESHOLD) {
            ingest.num_strips = imin(imax(1, h1 / 20), pcnt * 2);
            cvvdp_parallel_for(c->thread_pool, ingest.num_strips, 1, cvvdp_ingest_task, &ingest);
        } else {
            cvvdp_ingest_task(&ingest, 0, 1, 0);
        }
        l0_reduced = true;
    } else {
        cvvdp_ingest_task(&ingest, 0, c->height, 0);
    }

    if (!single_frame) {
        const TemporalRingBuf* const rref = &c->ring_ref, *const rdis = &c->ring_dis;
        const int fsize = rref->filter.size, unique = imin(rref->num_frames, fsize);
        const bool first_frame = (rref->num_frames == 1);

        if (unique <= CVVDP_MAX_TEMPORAL_TAPS) {
            CvvdpTemporalPlaneTaskData tt = {
                .num_taps = unique, .compute_trans = !first_frame, .worker_scratch = c->worker_scratch,
                .plane_size = plane_size, .width = c->width, .height = c->height, .strips_p0 = 1, .strips_p12 = 1,
            };
            if (first_frame) {
                tt.frames_ref[0] = cvvdp_temporal_ring_get_frame(rref, 0);
                tt.frames_del[0] = cvvdp_temporal_ring_get_frame(rdis, 0);
                tt.w_y[0] = tt.w_rg[0] = tt.w_yv[0] = 1.0f; tt.w_yt[0] = 0.0f;
            } else {
                for (int k = 0; k < unique; k++) {
                    tt.frames_ref[k] = cvvdp_temporal_ring_get_frame(rref, k);
                    tt.frames_del[k] = cvvdp_temporal_ring_get_frame(rdis, k);
                    tt.w_y[k] = rref->filter.kernel[0][k]; tt.w_rg[k] = rref->filter.kernel[1][k];
                    tt.w_yv[k] = rref->filter.kernel[2][k]; tt.w_yt[k] = rref->filter.kernel[3][k];
                }
                for (int k = unique; k < fsize; k++) {
                    tt.w_y[unique - 1] += rref->filter.kernel[0][k]; tt.w_rg[unique - 1] += rref->filter.kernel[1][k];
                    tt.w_yv[unique - 1] += rref->filter.kernel[2][k]; tt.w_yt[unique - 1] += rref->filter.kernel[3][k];
                }
            }
            for (int ch = 0; ch < 4; ch++) {
                tt.out_ref[ch] = c->L0_ref[ch]; tt.out_del[ch] = c->L0_del[ch];
                tt.red_l1_ref[ch] = (c->csf.num_bands > 1) ? c->pyr_scratch_a[ch] : NULL;
                tt.red_l1_dst[ch] = (c->csf.num_bands > 1) ? c->pyr_scratch_a[4 + ch] : NULL;
            }
            if (c->csf.num_bands > 1) {
                if (c->thread_pool && plane_size >= CVVDP_LARGE_LEVEL_THRESHOLD) {
                    int s12 = imax(1, (pcnt * 3 + 3) / 4);
                    const int s0 = imin(s12 * 2, imax(1, h1 / 24));
                    s12 = imax(1, imin(s12, (s0 + 1) / 2));
                    tt.strips_p0 = s0; tt.strips_p12 = s12;
                    cvvdp_parallel_for(c->thread_pool, s0 + 2 * s12, 1, cvvdp_temporal_plane_task, &tt);
                } else {
                    cvvdp_temporal_plane_task(&tt, 0, 3, 0);
                }
                l0_reduced = true;
            } else {
                cvvdp_temporal_plane_task(&tt, 0, 1, 0);
            }
        } else {
            for (size_t i = 0; i < plane_size; i++) {
                float sr[4] = {0}, sd[4] = {0};
                for (int k = 0; k < fsize; k++) {
                    const cvvdp_ring_t* const fr = cvvdp_temporal_ring_get_frame(rref, k);
                    const cvvdp_ring_t* const fd = cvvdp_temporal_ring_get_frame(rdis, k);
                    for (int ch = 0; ch < 4; ch++) {
                        const size_t po = (ch == 3 ? 0 : (size_t)ch * plane_size) + i;
                        sr[ch] += (float)fr[po] * rref->filter.kernel[ch][k];
                        sd[ch] += (float)fd[po] * rref->filter.kernel[ch][k];
                    }
                }
                for (int ch = 0; ch < 4; ch++) { c->L0_ref[ch][i] = (cvvdp_ring_t)sr[ch]; c->L0_del[ch][i] = (cvvdp_ring_t)sd[ch]; }
            }
        }
    }

    const double current_score = cvvdp_process_pyramid(c, l0_reduced);
    c->num_frames++;
    c->score_square_sum += pow(current_score, CVVDP_BETA_T);
    const double resQ = (c->num_frames == 1) ? (current_score * CVVDP_IMAGE_INT)
                                             : pow(c->score_square_sum / (double)c->num_frames, 1.0 / CVVDP_BETA_T);
    result->quality = resQ;
    result->jod = cvvdp_to_jod((float)resQ);
    return CVVDP_OK;
}

FcvvdpError cvvdp_compare_images(const FcvvdpImage* const reference, const FcvvdpImage* const distorted,
                                 FcvvdpDisplayModel display_model, const unsigned threads,
                                 const FcvvdpDisplayParams* const custom_params, FcvvdpResult* const result)
{
    if (!reference || !distorted || !result || !reference->data || !distorted->data) return CVVDP_ERROR_NULL_POINTER;
    if (reference->width != distorted->width || reference->height != distorted->height) return CVVDP_ERROR_DIMENSION_MISMATCH;
    FcvvdpCtx* c;
    FcvvdpError err = cvvdp_create(reference->width, reference->height, 0, display_model, threads, custom_params, &c);
    if (err != CVVDP_OK) return err;
    err = cvvdp_process_frame(c, reference, distorted, result);
    cvvdp_destroy(c);
    return err;
}
