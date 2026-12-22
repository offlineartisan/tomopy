/*
 * Thin C ABI adapter replacing ONLY project(), fbp(), and art() in TomoPy's
 * libtomo-recon.so with the pure-Rust Bucket-A backport staticlib
 * (tomopy_libtomo_gedk, zero Rattle dependency, runtime AVX2 dispatch).
 */

#include <stddef.h>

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

extern void tomopy_backport_project(const float* obj, int oy, int ox, int oz,
                                    float* data, int dy, int dt, int dx,
                                    const float* center, const float* theta);
extern void tomopy_backport_fbp(const float* data, int dy, int dt, int dx,
                                const float* center, const float* theta,
                                float* recon, int ngridx, int ngridy);
extern void tomopy_backport_art(const float* data, int dy, int dt, int dx,
                                const float* center, const float* theta,
                                float* recon, int ngridx, int ngridy,
                                int num_iter);

const char* tomopy_demo_variant(void) {
    return "rust-backport";
}

void project(const float* obj, int oy, int ox, int oz, float* data,
             int dy, int dt, int dx, const float* center, const float* theta) {
    if (dy <= 0 || dt <= 0 || dx <= 0 || oy < dy || ox <= 0 || oz <= 0) {
        stock_project(obj, oy, ox, oz, data, dy, dt, dx, center, theta);
        return;
    }
    tomopy_backport_project(obj, oy, ox, oz, data, dy, dt, dx, center, theta);
}

void fbp(const float* data, int dy, int dt, int dx, const float* center,
         const float* theta, float* recon, int ngridx, int ngridy,
         const char* fname, const float* filter_par) {
    (void)fname;
    (void)filter_par;
    if (dy <= 0 || dt <= 0 || dx <= 0 || ngridx <= 0 || ngridy <= 0) {
        stock_fbp(data, dy, dt, dx, center, theta, recon, ngridx, ngridy, fname,
                  filter_par);
        return;
    }
    tomopy_backport_fbp(data, dy, dt, dx, center, theta, recon, ngridx, ngridy);
}

void art(const float* data, int dy, int dt, int dx, const float* center,
         const float* theta, float* recon, int ngridx, int ngridy,
         int num_iter) {
    if (dy <= 0 || dt <= 0 || dx <= 0 || ngridx <= 0 || ngridy <= 0 ||
        num_iter <= 0) {
        stock_art(data, dy, dt, dx, center, theta, recon, ngridx, ngridy,
                  num_iter);
        return;
    }
    tomopy_backport_art(data, dy, dt, dx, center, theta, recon, ngridx, ngridy,
                        num_iter);
}
