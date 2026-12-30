#include "internal.h"
#include <assert.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FHD CVVDP_DISPLAY_STANDARD_FHD

static void invalid_inputs(void) {
    FcvvdpCtx *c = NULL;
    FcvvdpDisplayParams d;
    for (int m = 0; m < CVVDP_DISPLAY_CUSTOM; ++m) {
        assert(cvvdp_get_display_params(m, &d) == CVVDP_OK);
        assert(cvvdp_create(1, 1, 0, CVVDP_DISPLAY_CUSTOM, 1, &d, &c) == CVVDP_OK);
        cvvdp_destroy(c);
    }
    assert(cvvdp_create(INT_MAX, 1, 0, FHD, 1, NULL, &c) == CVVDP_ERROR_INVALID_DIMENSIONS && !c);
    assert(cvvdp_create(65536, 65536, 0, FHD, 1, NULL, &c) == CVVDP_ERROR_INVALID_DIMENSIONS);
    float rates[] = {NAN, INFINITY, -1, 1e30f};
    for (int i = 0; i < 4; ++i)
        assert(cvvdp_create(1, 1, rates[i], FHD, 1, NULL, &c) == CVVDP_ERROR_INVALID_FORMAT && !c);
    assert(cvvdp_get_display_params(999, &d) == CVVDP_ERROR_INVALID_MODEL);
    assert(cvvdp_create(1, 1, 0, CVVDP_DISPLAY_CUSTOM, 1, NULL, &c) == CVVDP_ERROR_INVALID_MODEL);
    assert(cvvdp_get_display_params(FHD, &d) == CVVDP_OK);
    d.contrast = 0;
    assert(cvvdp_create(1, 1, 0, CVVDP_DISPLAY_CUSTOM, 1, &d, &c) == CVVDP_ERROR_INVALID_MODEL);
    d.contrast = NAN;
    assert(cvvdp_create(1, 1, 0, CVVDP_DISPLAY_CUSTOM, 1, &d, &c) == CVVDP_ERROR_INVALID_MODEL);
    assert(cvvdp_get_display_params(FHD, &d) == CVVDP_OK);
    d.max_luminance = 100000;
    assert(cvvdp_create(1, 1, 0, CVVDP_DISPLAY_CUSTOM, 1, &d, &c) == CVVDP_ERROR_INVALID_MODEL);
    assert(!strcmp(cvvdp_error_string(INT_MIN), "Unknown error"));
    assert(cvvdp_create(2, 2, 30, FHD, UINT_MAX, NULL, &c) == CVVDP_OK);
    assert(!c->thread_pool || (uintptr_t)c->thread_pool % _Alignof(CvvdpThreadPool) == 0);
    float buf[16] = {0};
    FcvvdpImage a = {2, 2, 32, buf, CVVDP_PIXEL_FORMAT_RGB_FLOAT, CVVDP_COLORSPACE_LINEAR}, b = a;
    FcvvdpResult r;
    int strides[] = {-1, 20, 25};
    for (int i = 0; i < 3; ++i) {
        b.stride = strides[i];
        assert(cvvdp_process_frame(c, &a, &b, &r) == CVVDP_ERROR_INVALID_FORMAT);
    }
    b = a;
    b.data = (char*)buf + 1;
    assert(cvvdp_process_frame(c, &b, &a, &r) == CVVDP_ERROR_INVALID_FORMAT);
    b = a;
    b.colorspace = (FcvvdpColorspace)999;
    assert(cvvdp_process_frame(c, &a, &b, &r) == CVVDP_ERROR_INVALID_FORMAT);
    assert(c->num_frames == 0 && !c->ring_ref.num_frames && !c->ring_dis.num_frames);
    assert(cvvdp_process_frame(c, &a, &a, &r) == CVVDP_OK && r.jod == 10);
    cvvdp_destroy(c);
}

static void sequence(int w, int h, int fps, int frames) {
    size_t n = (size_t)w*h*3;
    uint8_t *src = malloc(n), *dst = malloc(n);
    assert(src && dst);
    FcvvdpImage a = {w,h,0,src,CVVDP_PIXEL_FORMAT_RGB_UINT8,CVVDP_COLORSPACE_SRGB}, b = a;
    b.data = dst;
    FcvvdpCtx *single, *multi;
    assert(!cvvdp_create(w,h,fps,FHD,1,NULL,&single));
    assert(!cvvdp_create(w,h,fps,FHD,4,NULL,&multi));
    FcvvdpResult s, m, first;
    for (int f = 0; f < frames; ++f) {
        for (size_t i = 0; i < n; ++i) {
            src[i] = (uint8_t)(i*37 + f*13);
            dst[i] = src[i] ^ (i%7 == 0 ? 15 : 0);
        }
        assert(!cvvdp_process_frame(single, &a, &b, &s));
        assert(!cvvdp_process_frame(multi, &a, &b, &m));
        assert(isfinite(s.quality) && s.quality >= 0 && fabs(s.jod - m.jod) < 1e-4);
        if (!f) first = s;
    }
    assert(!cvvdp_reset(multi));
    for (size_t i = 0; i < n; ++i) {
        src[i] = (uint8_t)(i*37);
        dst[i] = src[i] ^ (i%7 == 0 ? 15 : 0);
    }
    assert(!cvvdp_process_frame(multi, &a, &b, &m) && fabs(m.jod-first.jod) < 1e-4);
    assert(!cvvdp_reset(multi));
    for (int f = 0; f < 3; ++f) {
        assert(!cvvdp_process_frame(multi, &a, &a, &m));
        assert(m.jod == 10 && m.quality < 1e-4);
    }
    cvvdp_destroy(single);
    cvvdp_destroy(multi);
    free(src);
    free(dst);
}

// Compare native reduction to the independent scalar interior across vector tails.
static void reductions(void) {
    float src[67*19], scalar[34*10], native[34*10], scratch[5*34];
    for (size_t i = 0; i < 67*19; ++i) src[i] = (float)((i*197) % 251) / 251;
    for (int w = 1; w <= 67; ++w) {
        CvvdpReduceTaskData job = {src, scalar, w, 19};
        cvvdp_dispatch_c.gauss_pyr_reduce_rows(&job, 0, 10, scratch);
        job.dst = native;
        cvvdp_resolve_dispatch()->gauss_pyr_reduce_rows(&job, 0, 10, scratch);
        for (int i = 0; i < ((w+1)/2)*10; ++i) assert(fabsf(scalar[i]-native[i]) < 1e-6f);
    }
}

int main(void) {
    reductions();
    assert(cvvdp_strip_boundary(64, 33554432, 64) == 33554432);
    invalid_inputs();
    for (int w = 1; w <= 34; ++w) sequence(w, 35-w, 30, 3);
    sequence(1, 257, 0, 1);
    sequence(257, 255, 24, 12);
    sequence(959, 81, 0, 1);
    sequence(960, 82, 30, 3);
    sequence(961, 83, 60, 3);
    sequence(1921, 129, 30, 3);
    sequence(9, 9, 1024, 259);
    puts("C invariants passed");
}
