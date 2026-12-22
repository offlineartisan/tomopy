/*
 * Thin C ABI adapter replacing ONLY project(), fbp(), and art() in TomoPy's
 * libtomo-recon.so with the proved 0-axiom Rattle AVX2 kernels from
 * libtomopy_libtomo_rattle.so. All other exports (bart, osem, ospml_*, tikh,
 * tv, grad, vector*, project2, project3, utils) remain untouched upstream C.
 *
 * Runtime CPU dispatch: checks __builtin_cpu_supports("avx2") plus kernel
 * dimension preconditions, falling back transparently to stock_* C routines.
 * Thread-safe via C11 _Thread_local reusable workspace (supports ncore > 1).
 */

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#include "libtomo/project.h"
#include "libtomo/recon.h"
#include "utils.h"

/* Renamed unmodified upstream implementations compiled from stock .c files */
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

/* Proved Rattle C ABI symbols from libtomopy_libtomo_rattle.so */
extern void tomopy_rattle_project_opt(
    const float* obj_ptr, size_t obj_len, size_t ox, size_t oz,
    float* data_ptr, size_t data_len, size_t dy, size_t dt, size_t dx,
    const float* gridx_ptr, size_t gridx_len,
    const float* gridy_ptr, size_t gridy_len,
    const float* sin_t_ptr, size_t sin_t_len,
    const float* cos_t_ptr, size_t cos_t_len,
    const int32_t* quad_t_ptr, size_t quad_t_len,
    const float* yi_t_ptr, size_t yi_t_len,
    float* scratch_f32_ptr, size_t scratch_f32_len,
    int32_t* scratch_i32_ptr, size_t scratch_i32_len);

extern void tomopy_rattle_fbp_opt(
    const float* data_ptr, size_t data_len, size_t dy, size_t dt, size_t dx,
    float* recon_ptr, size_t recon_len, size_t ox, size_t oz,
    const float* gridx_ptr, size_t gridx_len,
    const float* gridy_ptr, size_t gridy_len,
    const float* sin_t_ptr, size_t sin_t_len,
    const float* cos_t_ptr, size_t cos_t_len,
    const int32_t* quad_t_ptr, size_t quad_t_len,
    const float* yi_t_ptr, size_t yi_t_len,
    float* scratch_f32_ptr, size_t scratch_f32_len,
    int32_t* scratch_i32_ptr, size_t scratch_i32_len);

extern void tomopy_rattle_art_opt(
    const float* data_ptr, size_t data_len, size_t dy, size_t dt, size_t dx,
    float* recon_ptr, size_t recon_len, size_t ox, size_t oz, size_t num_iter,
    const float* gridx_ptr, size_t gridx_len,
    const float* gridy_ptr, size_t gridy_len,
    const float* sin_t_ptr, size_t sin_t_len,
    const float* cos_t_ptr, size_t cos_t_len,
    const int32_t* quad_t_ptr, size_t quad_t_len,
    const float* yi_t_ptr, size_t yi_t_len,
    float* scratch_f32_ptr, size_t scratch_f32_len,
    int32_t* cache_indi_ptr, size_t cache_indi_len,
    float* cache_dist_ptr, size_t cache_dist_len,
    size_t* ray_off_ptr, size_t ray_off_len,
    size_t* ray_len_ptr, size_t ray_len_len,
    float* ray_sum2_ptr, size_t ray_sum2_len);

typedef struct {
    float* gridx;      size_t cap_gridx;
    float* gridy;      size_t cap_gridy;
    float* sin_t;      size_t cap_sin_t;
    float* cos_t;      size_t cap_cos_t;
    int32_t* quad_t;   size_t cap_quad_t;
    float* yi_t;       size_t cap_yi_t;
    float* scratch_f;  size_t cap_scratch_f;
    int32_t* scratch_i; size_t cap_scratch_i;
    int32_t* cache_i;  size_t cap_cache_i;
    float* cache_d;    size_t cap_cache_d;
    size_t* ray_off;   size_t cap_ray_off;
    size_t* ray_len;   size_t cap_ray_len;
    float* ray_sum2;   size_t cap_ray_sum2;
} RattleWs;

static _Thread_local RattleWs g_ws;

static int ensure_f32(float** ptr, size_t* cap, size_t need) {
    if (*cap >= need) return 1;
    float* p = (float*)realloc(*ptr, need * sizeof(float));
    if (!p) return 0;
    *ptr = p;
    *cap = need;
    return 1;
}

static int ensure_i32(int32_t** ptr, size_t* cap, size_t need) {
    if (*cap >= need) return 1;
    int32_t* p = (int32_t*)realloc(*ptr, need * sizeof(int32_t));
    if (!p) return 0;
    *ptr = p;
    *cap = need;
    return 1;
}

static int ensure_usize(size_t** ptr, size_t* cap, size_t need) {
    if (*cap >= need) return 1;
    size_t* p = (size_t*)realloc(*ptr, need * sizeof(size_t));
    if (!p) return 0;
    *ptr = p;
    *cap = need;
    return 1;
}

static inline int has_avx2(void) {
#if defined(__x86_64__) || defined(_M_X64)
    return __builtin_cpu_supports("avx2");
#else
    return 0;
#endif
}

static inline int dims_in_range(int dy, int dt, int dx, int nx, int ny) {
    return dy > 0 && dy <= 4096 && dt > 0 && dt <= 16384 &&
           dx > 0 && dx <= 16384 && nx >= 1 && nx <= 16384 &&
           ny >= 1 && ny <= 16384;
}

const char* tomopy_demo_variant(void) {
    return "rattle-opt";
}

void project(const float* obj, int oy, int ox, int oz, float* data,
             int dy, int dt, int dx, const float* center, const float* theta) {
    if (dy == 0 || dt == 0 || dx == 0) return;
    if (!has_avx2() || oy < dy || !dims_in_range(dy, dt, dx, ox, oz)) {
        stock_project(obj, oy, ox, oz, data, dy, dt, dx, center, theta);
        return;
    }

    size_t u_ox = (size_t)ox, u_oz = (size_t)oz;
    size_t u_dy = (size_t)dy, u_dt = (size_t)dt, u_dx = (size_t)dx;
    size_t cap = u_ox + u_oz + 2;

    if (!ensure_f32(&g_ws.gridx, &g_ws.cap_gridx, u_ox + 1) ||
        !ensure_f32(&g_ws.gridy, &g_ws.cap_gridy, u_oz + 1) ||
        !ensure_f32(&g_ws.sin_t, &g_ws.cap_sin_t, u_dt) ||
        !ensure_f32(&g_ws.cos_t, &g_ws.cap_cos_t, u_dt) ||
        !ensure_i32(&g_ws.quad_t, &g_ws.cap_quad_t, u_dt) ||
        !ensure_f32(&g_ws.yi_t, &g_ws.cap_yi_t, u_dx) ||
        !ensure_f32(&g_ws.scratch_f, &g_ws.cap_scratch_f, 7 * cap) ||
        !ensure_i32(&g_ws.scratch_i, &g_ws.cap_scratch_i, cap)) {
        stock_project(obj, oy, ox, oz, data, dy, dt, dx, center, theta);
        return;
    }

    float mov = 0.0f;
    preprocessing(ox, oz, dx, center[0], &mov, g_ws.gridx, g_ws.gridy);

    const double two_pi = 2.0 * M_PI;
    for (size_t p = 0; p < u_dt; p++) {
        float theta_p = (float)fmod((double)theta[p], two_pi);
        g_ws.quad_t[p] = (int32_t)calc_quadrant(theta_p);
        g_ws.sin_t[p] = sinf(theta_p);
        g_ws.cos_t[p] = cosf(theta_p);
    }

    const double base_yi = (double)(1 - dx) / 2.0;
    const double mov_d = (double)mov;
    for (size_t d = 0; d < u_dx; d++) {
        g_ws.yi_t[d] = (float)(base_yi + (double)d + mov_d);
    }

    tomopy_rattle_project_opt(
        obj, (size_t)oy * u_ox * u_oz, u_ox, u_oz,
        data, u_dy * u_dt * u_dx, u_dy, u_dt, u_dx,
        g_ws.gridx, u_ox + 1,
        g_ws.gridy, u_oz + 1,
        g_ws.sin_t, u_dt,
        g_ws.cos_t, u_dt,
        g_ws.quad_t, u_dt,
        g_ws.yi_t, u_dx,
        g_ws.scratch_f, 7 * cap,
        g_ws.scratch_i, cap);
}

void fbp(const float* data, int dy, int dt, int dx, const float* center,
         const float* theta, float* recon, int ngridx, int ngridy,
         const char* fname, const float* filter_par) {
    (void)fname;
    (void)filter_par;
    if (dy == 0 || dt == 0 || dx == 0) return;
    if (!has_avx2() || !dims_in_range(dy, dt, dx, ngridx, ngridy)) {
        stock_fbp(data, dy, dt, dx, center, theta, recon, ngridx, ngridy, fname,
                  filter_par);
        return;
    }

    size_t u_nx = (size_t)ngridx, u_ny = (size_t)ngridy;
    size_t u_dy = (size_t)dy, u_dt = (size_t)dt, u_dx = (size_t)dx;
    size_t cap = u_nx + u_ny + 2;

    if (!ensure_f32(&g_ws.gridx, &g_ws.cap_gridx, u_nx + 1) ||
        !ensure_f32(&g_ws.gridy, &g_ws.cap_gridy, u_ny + 1) ||
        !ensure_f32(&g_ws.sin_t, &g_ws.cap_sin_t, u_dt) ||
        !ensure_f32(&g_ws.cos_t, &g_ws.cap_cos_t, u_dt) ||
        !ensure_i32(&g_ws.quad_t, &g_ws.cap_quad_t, u_dt) ||
        !ensure_f32(&g_ws.yi_t, &g_ws.cap_yi_t, u_dy * u_dx) ||
        !ensure_f32(&g_ws.scratch_f, &g_ws.cap_scratch_f, 7 * cap) ||
        !ensure_i32(&g_ws.scratch_i, &g_ws.cap_scratch_i, cap)) {
        stock_fbp(data, dy, dt, dx, center, theta, recon, ngridx, ngridy, fname,
                  filter_par);
        return;
    }

    const float two_pi_f = 2.0f * (float)M_PI;
    for (size_t p = 0; p < u_dt; p++) {
        float theta_p = fmodf(theta[p], two_pi_f);
        g_ws.quad_t[p] = (int32_t)calc_quadrant(theta_p);
        g_ws.sin_t[p] = sinf(theta_p);
        g_ws.cos_t[p] = cosf(theta_p);
    }

    const float base_yi = 0.5f * (float)(1 - dx);
    for (size_t s = 0; s < u_dy; s++) {
        float mov = 0.0f;
        preprocessing(ngridx, ngridy, dx, center[s], &mov, g_ws.gridx,
                      g_ws.gridy);
        float* row = g_ws.yi_t + s * u_dx;
        for (size_t d = 0; d < u_dx; d++) {
            row[d] = base_yi + (float)d + mov;
        }
    }

    tomopy_rattle_fbp_opt(
        data, u_dy * u_dt * u_dx, u_dy, u_dt, u_dx,
        recon, u_dy * u_nx * u_ny, u_nx, u_ny,
        g_ws.gridx, u_nx + 1,
        g_ws.gridy, u_ny + 1,
        g_ws.sin_t, u_dt,
        g_ws.cos_t, u_dt,
        g_ws.quad_t, u_dt,
        g_ws.yi_t, u_dy * u_dx,
        g_ws.scratch_f, 7 * cap,
        g_ws.scratch_i, cap);
}

void art(const float* data, int dy, int dt, int dx, const float* center,
         const float* theta, float* recon, int ngridx, int ngridy,
         int num_iter) {
    if (dy == 0 || dt == 0 || dx == 0 || num_iter <= 0) return;
    if (!has_avx2() || !dims_in_range(dy, dt, dx, ngridx, ngridy)) {
        stock_art(data, dy, dt, dx, center, theta, recon, ngridx, ngridy,
                  num_iter);
        return;
    }

    size_t u_nx = (size_t)ngridx, u_ny = (size_t)ngridy;
    size_t u_dy = (size_t)dy, u_dt = (size_t)dt, u_dx = (size_t)dx;
    size_t cap = u_nx + u_ny + 2;
    size_t nrays = u_dt * u_dx;
    size_t cache_need = nrays * cap;

    if (!ensure_f32(&g_ws.gridx, &g_ws.cap_gridx, u_nx + 1) ||
        !ensure_f32(&g_ws.gridy, &g_ws.cap_gridy, u_ny + 1) ||
        !ensure_f32(&g_ws.sin_t, &g_ws.cap_sin_t, u_dt) ||
        !ensure_f32(&g_ws.cos_t, &g_ws.cap_cos_t, u_dt) ||
        !ensure_i32(&g_ws.quad_t, &g_ws.cap_quad_t, u_dt) ||
        !ensure_f32(&g_ws.yi_t, &g_ws.cap_yi_t, u_dx) ||
        !ensure_f32(&g_ws.scratch_f, &g_ws.cap_scratch_f, 6 * cap) ||
        !ensure_i32(&g_ws.cache_i, &g_ws.cap_cache_i, cache_need) ||
        !ensure_f32(&g_ws.cache_d, &g_ws.cap_cache_d, cache_need) ||
        !ensure_usize(&g_ws.ray_off, &g_ws.cap_ray_off, nrays) ||
        !ensure_usize(&g_ws.ray_len, &g_ws.cap_ray_len, nrays) ||
        !ensure_f32(&g_ws.ray_sum2, &g_ws.cap_ray_sum2, nrays)) {
        stock_art(data, dy, dt, dx, center, theta, recon, ngridx, ngridy,
                  num_iter);
        return;
    }

    float mov = 0.0f;
    preprocessing(ngridx, ngridy, dx, center[0], &mov, g_ws.gridx, g_ws.gridy);

    const float two_pi_f = 2.0f * (float)M_PI;
    for (size_t p = 0; p < u_dt; p++) {
        float theta_p = fmodf(theta[p], two_pi_f);
        g_ws.quad_t[p] = (int32_t)calc_quadrant(theta_p);
        g_ws.sin_t[p] = sinf(theta_p);
        g_ws.cos_t[p] = cosf(theta_p);
    }

    const float base_yi = 0.5f * (float)(1 - dx);
    for (size_t d = 0; d < u_dx; d++) {
        g_ws.yi_t[d] = base_yi + (float)d + mov;
    }

    tomopy_rattle_art_opt(
        data, u_dy * nrays, u_dy, u_dt, u_dx,
        recon, u_dy * u_nx * u_ny, u_nx, u_ny, (size_t)num_iter,
        g_ws.gridx, u_nx + 1,
        g_ws.gridy, u_ny + 1,
        g_ws.sin_t, u_dt,
        g_ws.cos_t, u_dt,
        g_ws.quad_t, u_dt,
        g_ws.yi_t, u_dx,
        g_ws.scratch_f, 6 * cap,
        g_ws.cache_i, cache_need,
        g_ws.cache_d, cache_need,
        g_ws.ray_off, nrays,
        g_ws.ray_len, nrays,
        g_ws.ray_sum2, nrays);
}
