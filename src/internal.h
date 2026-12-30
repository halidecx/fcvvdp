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
#ifndef FCVVDP_INTERNAL_H
#define FCVVDP_INTERNAL_H

#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <stdatomic.h>
#include "cvvdp.h"
#include "lut.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846f
#endif
#define TAU (2.0 * M_PI)

#define CVVDP_MAX_LEVELS 14 // maximum pyramid levels
#define CVVDP_LUT_SIZE 32 // CSF LUT size
#define CVVDP_CSF_FINE_SIZE 512 // fine pre-exponentiated CSF LUT intervals
#define CVVDP_GAUSSIAN_SIZE 8 // gaussian kernel size
#define CVVDP_NUM_CHANNELS 4 // number of color channels
#define CVVDP_MAX_THREADS 32 // max thread cnt
#define CVVDP_MAX_TEMPORAL_TAPS 256 // max temporal filter taps in fast path

/* Use fp16 for temporal ring and L0 storage on aarch64 and x86-64 to halve DRAM
 * traffic. ring_ref stores ref DKL; ring_dis stores delta = (dis - ref) DKL so
 * tiny differences retain full 11-bit fp16 precision regardless of luminance. */
#if defined(__aarch64__)
typedef __fp16 cvvdp_ring_t;
#define CVVDP_RING_FP16 1
static inline float cvvdp_ring_to_f32(const cvvdp_ring_t x) { return (float)x; }
static inline cvvdp_ring_t cvvdp_f32_to_ring(const float x) { return (__fp16)x; }
#elif defined(__x86_64__)
typedef uint16_t cvvdp_ring_t;
#define CVVDP_RING_FP16 1
#if defined(__F16C__)
#include <immintrin.h>
static inline float cvvdp_ring_to_f32(const cvvdp_ring_t h) { return _cvtsh_ss(h); }
static inline cvvdp_ring_t cvvdp_f32_to_ring(const float f) { return _cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT); }
#else
static inline float cvvdp_ring_to_f32(const cvvdp_ring_t h) {
    const uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu, mant = h & 0x03ffu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else { const float v = (float)mant * (1.0f / 16777216.0f); return sign ? -v : v; }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}
static inline cvvdp_ring_t cvvdp_f32_to_ring(const float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u, abs_b = bits & 0x7fffffffu;
    if (abs_b >= 0x47800000u) return (uint16_t)(sign | (abs_b > 0x7f800000u ? 0x7e00u : 0x7c00u));
    if (abs_b < 0x38800000u) {
        if (abs_b < 0x33000000u) return (uint16_t)sign;
        const uint32_t e = 126u - (abs_b >> 23), m = 0x00800000u | (abs_b & 0x007fffffu);
        return (uint16_t)(sign | ((m + (1u << (e - 1u)) - 1u + ((m >> e) & 1u)) >> e));
    }
    const uint32_t b = abs_b - 0x38000000u;
    return (uint16_t)(sign | ((b + 0x00000fffu + ((b >> 13) & 1u)) >> 13));
}
#endif
#else
typedef float cvvdp_ring_t;
#define CVVDP_RING_FP16 0
static inline float cvvdp_ring_to_f32(const cvvdp_ring_t x) { return x; }
static inline cvvdp_ring_t cvvdp_f32_to_ring(const float x) { return x; }
#endif

#if defined(__GNUC__) || defined(__clang__)
#define CV_INLINE static inline __attribute__((always_inline))
#define CV_NOINLINE __attribute__((noinline))
#else
#define CV_INLINE static inline
#define CV_NOINLINE
#endif

#if defined(__clang__)
#define CV_NO_UNROLL _Pragma("clang loop unroll(disable)")
#else
#define CV_NO_UNROLL
#endif

static const float GAUSS_PYR_KERNEL[5] = {
    0.25f - 0.4f/2.0f, 0.25f, 0.4f, 0.25f, 0.25f - 0.4f/2.0f
};

/* Precomputed combined RGB (linear display nits) -> DKL 3x3 matrix */
static const float CVVDP_RGB_TO_DKL[9] = {
    /* LUM */ 0.233125658569058f,  0.728879503581861f,  0.089025613918306f,
    /* RG  */ 0.127622061711428f, -0.087073910669127f, -0.036775986901641f,
    /* YV  */ -0.214779178867064f, -0.626295517617501f, 0.851567475592869f
};

/* Precomputed max_v = 10^CVVDP_D_MAX and scaled cross-channel weights:
 * CVVDP_XCM_SCALED[src][dst] = max_v * 2^CVVDP_XCM_WEIGHTS[src*4+dst] * (10^CVVDP_MASK_C)^CVVDP_MASK_Q[src] */
#define CVVDP_MAX_V 366.6447430102f
static const float CVVDP_XCM_SCALED[4][4] = {
    {29.5779027477f, 0.5410365077f, 1.6906791284f, 8.8384304417f},
    {10.9317608677f, 2.3439822430f, 0.2803397176f, 1.3084438703f},
    {6.0768678237f,  0.2155837187f, 0.3019021764f, 0.2924224415f},
    {0.0038519237f,  0.0111054806f, 0.0449331639f, 0.1204508420f},
};

/* Exact 4-weight representation of CVVDP's 17-tap blur kernel:
 * d = -4..+4 -> w0, d = +-5 -> w1, d = +-6,+-7 -> w2, d = +-8 -> w3 */
#define CVVDP_BLUR_W0 0.0963699915f
#define CVVDP_BLUR_W1 0.0354525386f
#define CVVDP_BLUR_W2 0.0130422601f
#define CVVDP_BLUR_W3 0.0047979794f

static const float CVVDP_BLUR_K17[17] = {
    CVVDP_BLUR_W3, CVVDP_BLUR_W2, CVVDP_BLUR_W2, CVVDP_BLUR_W1,
    CVVDP_BLUR_W0, CVVDP_BLUR_W0, CVVDP_BLUR_W0, CVVDP_BLUR_W0,
    CVVDP_BLUR_W0, CVVDP_BLUR_W0, CVVDP_BLUR_W0, CVVDP_BLUR_W0,
    CVVDP_BLUR_W0, CVVDP_BLUR_W1, CVVDP_BLUR_W2, CVVDP_BLUR_W2,
    CVVDP_BLUR_W3
};

typedef void (*CvvdpTaskFn)(void* user_data, int start, int end, int worker_id);

typedef struct Display {
    unsigned resolution_width, resolution_height;
    float viewing_distance_meters, diagonal_size_inches, max_luminance, contrast;
    float ambient_light, reflectivity, exposure;
    bool is_hdr;
    float ppd, black_level, refl_level;
} Display;

typedef struct TemporalFilter {
    float* kernel[4];
    int size;
} TemporalFilter;

typedef struct TemporalRingBuf {
    int width, height, max_frames, num_frames, current_index;
    cvvdp_ring_t* data;
    TemporalFilter filter;
} TemporalRingBuf;

typedef struct Csf {
    float* log_S_LUT;
    float* S_fine_LUT;
    float log2_scale, log2_bias;
    int num_bands;
} Csf;

struct CvvdpThreadPool;
typedef struct CvvdpWorkerArg { struct CvvdpThreadPool* pool; int worker_id; } CvvdpWorkerArg;

typedef struct CvvdpThreadPool {
    int worker_count, item_count, chunk_size;
    pthread_t threads[CVVDP_MAX_THREADS - 1];
    CvvdpWorkerArg worker_args[CVVDP_MAX_THREADS - 1];
    pthread_mutex_t mutex;
    pthread_cond_t work_cond, done_cond;
    CvvdpTaskFn task;
    void* task_data;
    _Alignas(64) atomic_int next_index;
    _Alignas(64) atomic_int generation;
    _Alignas(64) atomic_int remaining;
    _Alignas(64) atomic_int sleeping_workers;
    _Alignas(64) atomic_bool main_sleeping;
    atomic_bool stop;
} CvvdpThreadPool;

typedef struct FcvvdpCtx {
    int width, height;
    uint64_t num_frames;
    Display display;
    TemporalRingBuf ring_ref, ring_dis;
    Csf csf;
    double score_square_sum;
    CvvdpThreadPool* thread_pool;
    cvvdp_ring_t* L0_ref[4];
    cvvdp_ring_t* L0_del[4];
    float* pyr_scratch_a[8];
    float* pyr_scratch_b[8];
    float* pyr_border[8];
    float* worker_scratch[CVVDP_MAX_THREADS];
    size_t worker_scratch_floats;
    float disp_u8_lut[256];
} FcvvdpCtx;

typedef struct CvvdpIngestTaskData {
    const FcvvdpImage* img[2];
    cvvdp_ring_t* dst_ref[3];
    cvvdp_ring_t* dst_del[3];
    cvvdp_ring_t* ring_y[2];
    cvvdp_ring_t* ring_rg[2];
    cvvdp_ring_t* ring_yv[2];
    float* red_l1_ref[3];
    float* red_l1_dst[3];
    float* const* worker_scratch;
    const Display* display;
    const float* disp_u8_lut, *srgb_u8_lut, *srgb_u16_lut;
    int width, height, stride[2], num_strips;
    bool is_hdr, write_to_ring;
} CvvdpIngestTaskData;

typedef struct CvvdpTemporalPlaneTaskData {
    const cvvdp_ring_t* frames_ref[CVVDP_MAX_TEMPORAL_TAPS];
    const cvvdp_ring_t* frames_del[CVVDP_MAX_TEMPORAL_TAPS];
    float w_y[CVVDP_MAX_TEMPORAL_TAPS], w_rg[CVVDP_MAX_TEMPORAL_TAPS];
    float w_yv[CVVDP_MAX_TEMPORAL_TAPS], w_yt[CVVDP_MAX_TEMPORAL_TAPS];
    cvvdp_ring_t* out_ref[4];
    cvvdp_ring_t* out_del[4];
    float* red_l1_ref[4];
    float* red_l1_dst[4];
    float* const* worker_scratch;
    size_t plane_size;
    int num_taps, width, height, strips_p0, strips_p12;
    bool compute_trans;
} CvvdpTemporalPlaneTaskData;

typedef struct CvvdpReduceTaskData {
    const float* src;
    float* dst;
    int src_w, src_h;
} CvvdpReduceTaskData;

typedef struct CvvdpPartialSq { _Alignas(64) double sum[4]; } CvvdpPartialSq;

#define CVVDP_TILE_W 640
#define CVVDP_BLUR_SLOTS 24
#define CVVDP_DIFF_SLOTS 16
// Per channel: six expansion rows, mask and two rings. Fixed: seven work rows and 4x4 outputs.
#define CVVDP_TILE_ROWS (4 * (7 + CVVDP_BLUR_SLOTS + CVVDP_DIFF_SLOTS) + 7 + 16)
_Static_assert(CVVDP_GAUSSIAN_SIZE == 8 && CVVDP_BLUR_SLOTS >= 21 && CVVDP_DIFF_SLOTS >= 13,
               "four-row blur plus one extra row from paired expansion");

static inline int cvvdp_strip_boundary(int i, int rows, int strips) {
    return (int)((int64_t)i * rows / strips);
}

static inline int cvvdp_tile_stride(int width_with_halo) {
    return (width_with_halo + 23) & ~7;
}

typedef struct CvvdpLevelScoreTaskData {
    const float* src_ref[4], *src_dst[4], *red_ref[4], *red_dst[4], *border_ref[4], *border_dst[4];
    const cvvdp_ring_t* src_ref_l0[4], *src_del_l0[4];
    const float* S_fine_LUT;
    float log2_scale, log2_bias, contrast_scale;
    int width, height, num_channels, tile_w, tile_h, tiles_x;
    bool src_is_l0_pair;
    CvvdpPartialSq* partials;
    float* const* worker_scratch;
} CvvdpLevelScoreTaskData;

typedef struct CvvdpBasebandNormTaskData {
    const float* ref_level[4], *dst_level[4];
    float ref_denom, dst_denom, sensitivity[4];
    int lev_size, num_channels;
    double sum_sq[4];
} CvvdpBasebandNormTaskData;

typedef struct CvvdpSimdDispatch {
    void (*ingest_rows)(const CvvdpIngestTaskData*, int, int, int worker_id);
    void (*temporal_plane_chunk)(const CvvdpTemporalPlaneTaskData*, int, int, int worker_id);
    void (*gauss_pyr_reduce_rows)(const CvvdpReduceTaskData*, int, int, float* scratch);
    void (*compute_expand_border_l0)(const cvvdp_ring_t* ref, const cvvdp_ring_t* del,
                                     float* border_ref, float* border_dst, int w, int h);
    void (*level_score_tile)(const CvvdpLevelScoreTaskData*, int x0, int x1, int y0, int y1, int worker_id);
    void (*baseband_norm)(CvvdpBasebandNormTaskData*);
} CvvdpSimdDispatch;

extern const CvvdpSimdDispatch cvvdp_dispatch_c;
#if defined(__x86_64__)
extern const CvvdpSimdDispatch cvvdp_dispatch_avx2;
#elif defined(__aarch64__)
extern const CvvdpSimdDispatch cvvdp_dispatch_neon;
#endif

const CvvdpSimdDispatch* cvvdp_resolve_dispatch(void);

#if defined(__x86_64__)
static int cvvdp_x86_has_avx2_fma(void) {
    unsigned int eax, ebx, ecx, edx, max_leaf;

    __asm__ volatile("cpuid"
        : "=a"(max_leaf), "=b"(ebx), "=c"(ecx), "=d"(edx)
        : "a"(0));
    if (max_leaf < 7) return 0;

    __asm__ volatile("cpuid"
        : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx)
        : "a"(1));
    if (!(ecx & (1u << 26))) return 0;
    if (!(ecx & (1u << 27))) return 0;
    if (!(ecx & (1u << 28))) return 0;
    if (!(ecx & (1u << 29))) return 0;
    if (!(ecx & (1u << 12))) return 0;

    unsigned int xcr0_lo, xcr0_hi;
    __asm__ volatile("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
    (void)xcr0_hi;
    if ((xcr0_lo & 0x6u) != 0x6u) return 0;

    __asm__ volatile("cpuid"
        : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx)
        : "a"(7), "c"(0));
    if (!(ebx & (1u << 5))) return 0;

    return 1;
}
#endif

#endif /* FCVVDP_INTERNAL_H */
