/*
 * Gate-P profiling shim wrapping stock libtomo-recon.so project/fbp/art to
 * measure exact kernel wall-time share f inside unmodified TomoPy.
 * Used ONLY during Gate P profiling; never loaded during Gate M A/B timing.
 */

#include <stdint.h>
#include <time.h>

#include "libtomo/project.h"
#include "libtomo/recon.h"

extern void stock_project(const float* obj, int oy, int ox, int oz, float* data,
                          int dy, int dt, int dx, const float* center,
                          const float* theta);
extern void stock_fbp(const float* data, int dy, int dt, int dx,
                      const float* center, const float* theta, float* recon,
                      int ngridx, int ngridy, const char* fname,
                      const float* filter_par);
extern void stock_art(const float* data, int dy, int dt, int dx,
                      const float* center, const float* theta, float* recon,
                      int ngridx, int ngridy, int num_iter);

static _Atomic uint64_t g_project_ns = 0;
static _Atomic uint64_t g_fbp_ns = 0;
static _Atomic uint64_t g_art_ns = 0;
static _Atomic uint64_t g_project_calls = 0;
static _Atomic uint64_t g_fbp_calls = 0;
static _Atomic uint64_t g_art_calls = 0;

static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

const char* tomopy_demo_variant(void) {
    return "stock-profile";
}

void tomopy_prof_reset(void) {
    g_project_ns = 0;
    g_fbp_ns = 0;
    g_art_ns = 0;
    g_project_calls = 0;
    g_fbp_calls = 0;
    g_art_calls = 0;
}

uint64_t tomopy_prof_project_ns(void) { return g_project_ns; }
uint64_t tomopy_prof_fbp_ns(void) { return g_fbp_ns; }
uint64_t tomopy_prof_art_ns(void) { return g_art_ns; }
uint64_t tomopy_prof_project_calls(void) { return g_project_calls; }
uint64_t tomopy_prof_fbp_calls(void) { return g_fbp_calls; }
uint64_t tomopy_prof_art_calls(void) { return g_art_calls; }

void project(const float* obj, int oy, int ox, int oz, float* data,
             int dy, int dt, int dx, const float* center, const float* theta) {
    uint64_t t0 = now_ns();
    stock_project(obj, oy, ox, oz, data, dy, dt, dx, center, theta);
    g_project_ns += now_ns() - t0;
    g_project_calls += 1;
}

void fbp(const float* data, int dy, int dt, int dx, const float* center,
         const float* theta, float* recon, int ngridx, int ngridy,
         const char* fname, const float* filter_par) {
    uint64_t t0 = now_ns();
    stock_fbp(data, dy, dt, dx, center, theta, recon, ngridx, ngridy, fname,
              filter_par);
    g_fbp_ns += now_ns() - t0;
    g_fbp_calls += 1;
}

void art(const float* data, int dy, int dt, int dx, const float* center,
         const float* theta, float* recon, int ngridx, int ngridy,
         int num_iter) {
    uint64_t t0 = now_ns();
    stock_art(data, dy, dt, dx, center, theta, recon, ngridx, ngridy, num_iter);
    g_art_ns += now_ns() - t0;
    g_art_calls += 1;
}
