//! Pure-Rust port of `tomopy/tomopy` `source/libtomo/recon/{utils,project,fbp,art}.c`.
//! Implements Siddon ray-tracing Radon forward projection (`project`), back-projection (`fbp`),
//! and Algebraic Reconstruction Technique (`art`) with exact `0 ULP` IEEE-754 binary32 parity.
//!
//! Stage 6 pure-Rust backport transfers all portable Bucket A wins from `tomopy_libtomo_opt`:
//! - Reusable thread-local scratch workspace (zero steady-state hot-path allocations)
//! - Hoisted per-angle `(quadrant, sin_p, cos_p)` and per-detector `yi` lookup tables
//! - Fused `calc_and_trim_coords` (eliminating `coordx`/`coordy` arrays) with AVX2 `f32x8`
//!   non-FMA vectorization (`vmovmskps` 8-lane skip / 8-lane bulk store)
//! - Early `asize + bsize < 2` ray skip
//! - AVX2 `f32x8` + `i32x8` `calc_dist` (`vsqrtps`, `vroundps`, `vcvttps2dq`, `vpmulld`, `vpaddd`)
//! - Zero-`simdata` `art` with flat ray-geometry caching across `num_iter` and fused `sum_dist2` +
//!   slice-0 forward projection

use std::cell::RefCell;

const M_PI_F64: f64 = 3.14159265358979323846264338327_f64;

#[derive(Default)]
struct PureRustWorkspace {
    gridx: Vec<f32>,
    gridy: Vec<f32>,
    sin_t: Vec<f32>,
    cos_t: Vec<f32>,
    quad_t: Vec<i32>,
    yi_t: Vec<f32>,
    ax: Vec<f32>,
    ay: Vec<f32>,
    bx: Vec<f32>,
    by: Vec<f32>,
    coorx: Vec<f32>,
    coory: Vec<f32>,
    dist: Vec<f32>,
    indi: Vec<i32>,
    cache_indi: Vec<i32>,
    cache_dist: Vec<f32>,
    ray_off: Vec<usize>,
    ray_len: Vec<usize>,
    ray_sum2: Vec<f32>,
}

thread_local! {
    static RUST_WS: RefCell<PureRustWorkspace> = RefCell::new(PureRustWorkspace::default());
}

#[inline]
fn ensure_len<T: Default + Copy>(v: &mut Vec<T>, n: usize) {
    if v.len() < n {
        v.resize(n, T::default());
    }
}

pub fn preprocessing(
    ry: usize,
    rz: usize,
    num_pixels: usize,
    center: f32,
    gridx: &mut [f32],
    gridy: &mut [f32],
) -> f32 {
    for (i, gx) in gridx.iter_mut().enumerate().take(ry + 1) {
        *gx = -(ry as f32) * 0.5_f32 + (i as f32);
    }
    for (i, gy) in gridy.iter_mut().enumerate().take(rz + 1) {
        *gy = -(rz as f32) * 0.5_f32 + (i as f32);
    }
    let mut mov = ((num_pixels as f32) - 1.0_f32) * 0.5_f32 - center;
    if ((mov as f64) - (mov as f64).floor()) < (0.01_f32 as f64) {
        mov += 0.01_f32;
    }
    ((mov as f64) + 0.5_f64) as f32
}

pub fn calc_quadrant(theta_p: f32) -> i32 {
    const IPI_C: i32 = 340_870_420;
    let mut theta_i: i32 = (theta_p * (IPI_C as f32)) as i32;
    if theta_i < 0 {
        let add = (2.0_f32 as f64) * M_PI_F64 * (IPI_C as f64);
        theta_i = ((theta_i as f64) + add) as i32;
    }
    let ti = theta_i as f64;
    let half_pi = (0.5_f32 as f64) * M_PI_F64 * (IPI_C as f64);
    let one_pi = (1.0_f32 as f64) * M_PI_F64 * (IPI_C as f64);
    let three_half_pi = (1.5_f32 as f64) * M_PI_F64 * (IPI_C as f64);
    if (theta_i >= 0 && ti < half_pi) || (ti >= one_pi && ti < three_half_pi) {
        1
    } else {
        0
    }
}

#[allow(clippy::too_many_arguments)]
pub fn calc_coords(
    ry: usize,
    rz: usize,
    xi: f32,
    yi: f32,
    sin_p: f32,
    cos_p: f32,
    gridx: &[f32],
    gridy: &[f32],
    coordx: &mut [f32],
    coordy: &mut [f32],
) {
    let srcx = xi * cos_p - yi * sin_p;
    let srcy = xi * sin_p + yi * cos_p;
    let detx = -xi * cos_p - yi * sin_p;
    let dety = -xi * sin_p + yi * cos_p;
    let slope = (srcy - dety) / (srcx - detx);
    let islope = (srcx - detx) / (srcy - dety);

    for n in 0..=rz {
        coordx[n] = islope * (gridy[n] - srcy) + srcx;
    }
    for n in 0..=ry {
        coordy[n] = slope * (gridx[n] - srcx) + srcy;
    }
}

#[allow(clippy::too_many_arguments)]
pub fn trim_coords(
    ry: usize,
    rz: usize,
    coordx: &[f32],
    coordy: &[f32],
    gridx: &[f32],
    gridy: &[f32],
    ax: &mut [f32],
    ay: &mut [f32],
    bx: &mut [f32],
    by: &mut [f32],
) -> (usize, usize) {
    let mut asize = 0usize;
    let mut bsize = 0usize;
    let gridx_gt = gridx[0] + 0.01_f32;
    let gridx_le = gridx[ry] - 0.01_f32;
    for n in 0..=rz {
        let cx = coordx[n];
        if cx >= gridx_gt && cx <= gridx_le {
            ax[asize] = cx;
            ay[asize] = gridy[n];
            asize += 1;
        }
    }
    let gridy_gt = gridy[0] + 0.01_f32;
    let gridy_le = gridy[rz] - 0.01_f32;
    for n in 0..=ry {
        let cy = coordy[n];
        if cy >= gridy_gt && cy <= gridy_le {
            bx[bsize] = gridx[n];
            by[bsize] = cy;
            bsize += 1;
        }
    }
    (asize, bsize)
}

#[allow(clippy::too_many_arguments)]
fn calc_and_trim_coords_scalar(
    ry: usize,
    rz: usize,
    xi: f32,
    yi: f32,
    sin_p: f32,
    cos_p: f32,
    gridx: &[f32],
    gridy: &[f32],
    ax: &mut [f32],
    ay: &mut [f32],
    bx: &mut [f32],
    by: &mut [f32],
) -> (usize, usize) {
    let srcx = xi * cos_p - yi * sin_p;
    let srcy = xi * sin_p + yi * cos_p;
    let detx = -xi * cos_p - yi * sin_p;
    let dety = -xi * sin_p + yi * cos_p;
    let dy_sd = srcy - dety;
    let dx_sd = srcx - detx;
    let slope = dy_sd / dx_sd;
    let islope = dx_sd / dy_sd;

    let mut asize = 0usize;
    let gridx_gt = gridx[0] + 0.01_f32;
    let gridx_le = gridx[ry] - 0.01_f32;
    for &gy in &gridy[..=rz] {
        let cx = islope * (gy - srcy) + srcx;
        if cx >= gridx_gt && cx <= gridx_le {
            ax[asize] = cx;
            ay[asize] = gy;
            asize += 1;
        }
    }

    let mut bsize = 0usize;
    let gridy_gt = gridy[0] + 0.01_f32;
    let gridy_le = gridy[rz] - 0.01_f32;
    for &gx in &gridx[..=ry] {
        let cy = slope * (gx - srcx) + srcy;
        if cy >= gridy_gt && cy <= gridy_le {
            bx[bsize] = gx;
            by[bsize] = cy;
            bsize += 1;
        }
    }

    (asize, bsize)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn calc_and_trim_coords_avx2(
    ry: usize,
    rz: usize,
    xi: f32,
    yi: f32,
    sin_p: f32,
    cos_p: f32,
    gridx: &[f32],
    gridy: &[f32],
    ax: &mut [f32],
    ay: &mut [f32],
    bx: &mut [f32],
    by: &mut [f32],
) -> (usize, usize) {
    use std::arch::x86_64::*;

    let srcx = xi * cos_p - yi * sin_p;
    let srcy = xi * sin_p + yi * cos_p;
    let detx = -xi * cos_p - yi * sin_p;
    let dety = -xi * sin_p + yi * cos_p;
    let dy_sd = srcy - dety;
    let dx_sd = srcx - detx;
    let slope = dy_sd / dx_sd;
    let islope = dx_sd / dy_sd;

    let gridx_gt = gridx[0] + 0.01_f32;
    let gridx_le = gridx[ry] - 0.01_f32;
    let v_islope = _mm256_set1_ps(islope);
    let v_srcy = _mm256_set1_ps(srcy);
    let v_srcx = _mm256_set1_ps(srcx);
    let v_gx_gt = _mm256_set1_ps(gridx_gt);
    let v_gx_le = _mm256_set1_ps(gridx_le);

    let nz = rz + 1;
    let mut asize = 0usize;
    let mut n = 0usize;
    while n + 8 <= nz {
        let v_gy = unsafe { _mm256_loadu_ps(gridy.as_ptr().add(n)) };
        let v_cx = _mm256_add_ps(_mm256_mul_ps(v_islope, _mm256_sub_ps(v_gy, v_srcy)), v_srcx);
        let cmp = _mm256_and_ps(
            _mm256_cmp_ps::<_CMP_GE_OQ>(v_cx, v_gx_gt),
            _mm256_cmp_ps::<_CMP_LE_OQ>(v_cx, v_gx_le),
        );
        let mask = _mm256_movemask_ps(cmp) as u32;
        if mask == 0xFF {
            unsafe {
                _mm256_storeu_ps(ax.as_mut_ptr().add(asize), v_cx);
                _mm256_storeu_ps(ay.as_mut_ptr().add(asize), v_gy);
            }
            asize += 8;
        } else if mask != 0 {
            let mut cx_arr = [0.0f32; 8];
            let mut gy_arr = [0.0f32; 8];
            unsafe {
                _mm256_storeu_ps(cx_arr.as_mut_ptr(), v_cx);
                _mm256_storeu_ps(gy_arr.as_mut_ptr(), v_gy);
            }
            let mut m = mask;
            while m != 0 {
                let lane = m.trailing_zeros() as usize;
                ax[asize] = cx_arr[lane];
                ay[asize] = gy_arr[lane];
                asize += 1;
                m &= m - 1;
            }
        }
        n += 8;
    }
    while n < nz {
        let gy = gridy[n];
        let cx = islope * (gy - srcy) + srcx;
        if cx >= gridx_gt && cx <= gridx_le {
            ax[asize] = cx;
            ay[asize] = gy;
            asize += 1;
        }
        n += 1;
    }

    let gridy_gt = gridy[0] + 0.01_f32;
    let gridy_le = gridy[rz] - 0.01_f32;
    let v_slope = _mm256_set1_ps(slope);
    let v_gy_gt = _mm256_set1_ps(gridy_gt);
    let v_gy_le = _mm256_set1_ps(gridy_le);

    let ny = ry + 1;
    let mut bsize = 0usize;
    let mut m = 0usize;
    while m + 8 <= ny {
        let v_gx = unsafe { _mm256_loadu_ps(gridx.as_ptr().add(m)) };
        let v_cy = _mm256_add_ps(_mm256_mul_ps(v_slope, _mm256_sub_ps(v_gx, v_srcx)), v_srcy);
        let cmp = _mm256_and_ps(
            _mm256_cmp_ps::<_CMP_GE_OQ>(v_cy, v_gy_gt),
            _mm256_cmp_ps::<_CMP_LE_OQ>(v_cy, v_gy_le),
        );
        let mask = _mm256_movemask_ps(cmp) as u32;
        if mask == 0xFF {
            unsafe {
                _mm256_storeu_ps(bx.as_mut_ptr().add(bsize), v_gx);
                _mm256_storeu_ps(by.as_mut_ptr().add(bsize), v_cy);
            }
            bsize += 8;
        } else if mask != 0 {
            let mut gx_arr = [0.0f32; 8];
            let mut cy_arr = [0.0f32; 8];
            unsafe {
                _mm256_storeu_ps(gx_arr.as_mut_ptr(), v_gx);
                _mm256_storeu_ps(cy_arr.as_mut_ptr(), v_cy);
            }
            let mut bits = mask;
            while bits != 0 {
                let lane = bits.trailing_zeros() as usize;
                bx[bsize] = gx_arr[lane];
                by[bsize] = cy_arr[lane];
                bsize += 1;
                bits &= bits - 1;
            }
        }
        m += 8;
    }
    while m < ny {
        let gx = gridx[m];
        let cy = slope * (gx - srcx) + srcy;
        if cy >= gridy_gt && cy <= gridy_le {
            bx[bsize] = gx;
            by[bsize] = cy;
            bsize += 1;
        }
        m += 1;
    }

    (asize, bsize)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn calc_and_trim_coords_fast(
    use_avx2: bool,
    ry: usize,
    rz: usize,
    xi: f32,
    yi: f32,
    sin_p: f32,
    cos_p: f32,
    gridx: &[f32],
    gridy: &[f32],
    ax: &mut [f32],
    ay: &mut [f32],
    bx: &mut [f32],
    by: &mut [f32],
) -> (usize, usize) {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        assert!(gridx.len() > ry && gridy.len() > rz);
        assert!(ax.len() > rz && ay.len() > rz && bx.len() > ry && by.len() > ry);
        return unsafe {
            calc_and_trim_coords_avx2(ry, rz, xi, yi, sin_p, cos_p, gridx, gridy, ax, ay, bx, by)
        };
    }
    let _ = use_avx2;
    calc_and_trim_coords_scalar(ry, rz, xi, yi, sin_p, cos_p, gridx, gridy, ax, ay, bx, by)
}

#[allow(clippy::too_many_arguments)]
pub fn sort_intersections(
    ind_condition: i32,
    asize: usize,
    ax: &[f32],
    ay: &[f32],
    bsize: usize,
    bx: &[f32],
    by: &[f32],
    coorx: &mut [f32],
    coory: &mut [f32],
) -> usize {
    let mut i = 0usize;
    let mut j = 0usize;
    let mut k = 0usize;
    if ind_condition == 0 {
        while i < asize && j < bsize {
            let ai = asize - 1 - i;
            if ax[ai] < bx[j] {
                coorx[k] = ax[ai];
                coory[k] = ay[ai];
                i += 1;
            } else {
                coorx[k] = bx[j];
                coory[k] = by[j];
                j += 1;
            }
            k += 1;
        }
        while i < asize {
            let ai = asize - 1 - i;
            coorx[k] = ax[ai];
            coory[k] = ay[ai];
            i += 1;
            k += 1;
        }
        while j < bsize {
            coorx[k] = bx[j];
            coory[k] = by[j];
            j += 1;
            k += 1;
        }
    } else {
        while i < asize && j < bsize {
            if ax[i] < bx[j] {
                coorx[k] = ax[i];
                coory[k] = ay[i];
                i += 1;
            } else {
                coorx[k] = bx[j];
                coory[k] = by[j];
                j += 1;
            }
            k += 1;
        }
        while i < asize {
            coorx[k] = ax[i];
            coory[k] = ay[i];
            i += 1;
            k += 1;
        }
        while j < bsize {
            coorx[k] = bx[j];
            coory[k] = by[j];
            j += 1;
            k += 1;
        }
    }
    asize + bsize
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn calc_dist_avx2(
    ry: usize,
    rz: usize,
    csize: usize,
    coorx: &[f32],
    coory: &[f32],
    indi: &mut [i32],
    dist: &mut [f32],
) {
    use std::arch::x86_64::*;

    if csize < 2 {
        return;
    }
    let size = csize - 1;
    let half_ry = 0.5_f32 * (ry as f32);
    let half_rz = 0.5_f32 * (rz as f32);
    let rz_i = rz as i32;

    let v_half = _mm256_set1_ps(0.5_f32);
    let v_half_ry = _mm256_set1_ps(half_ry);
    let v_half_rz = _mm256_set1_ps(half_rz);
    let v_rz = _mm256_set1_epi32(rz_i);

    let mut n = 0usize;
    while n + 8 <= size {
        let cx0 = unsafe { _mm256_loadu_ps(coorx.as_ptr().add(n)) };
        let cx1 = unsafe { _mm256_loadu_ps(coorx.as_ptr().add(n + 1)) };
        let cy0 = unsafe { _mm256_loadu_ps(coory.as_ptr().add(n)) };
        let cy1 = unsafe { _mm256_loadu_ps(coory.as_ptr().add(n + 1)) };

        let dx = _mm256_sub_ps(cx1, cx0);
        let dy = _mm256_sub_ps(cy1, cy0);
        let d2 = _mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy));
        let vd = _mm256_sqrt_ps(d2);
        unsafe { _mm256_storeu_ps(dist.as_mut_ptr().add(n), vd) };

        let x1 = _mm256_add_ps(_mm256_mul_ps(v_half, _mm256_add_ps(cx1, cx0)), v_half_ry);
        let x2 = _mm256_add_ps(_mm256_mul_ps(v_half, _mm256_add_ps(cy1, cy0)), v_half_rz);
        let ix = _mm256_cvttps_epi32(_mm256_floor_ps(x1));
        let iy = _mm256_cvttps_epi32(_mm256_floor_ps(x2));
        let v_idx = _mm256_add_epi32(iy, _mm256_mullo_epi32(ix, v_rz));
        unsafe { _mm256_storeu_si256(indi.as_mut_ptr().add(n) as *mut __m256i, v_idx) };

        n += 8;
    }

    while n < size {
        let dx = coorx[n + 1] - coorx[n];
        let dy = coory[n + 1] - coory[n];
        dist[n] = (dx * dx + dy * dy).sqrt();

        let midx = 0.5_f32 * (coorx[n + 1] + coorx[n]);
        let x1 = midx + half_ry;
        let indx = x1.floor() as i32;

        let midy = 0.5_f32 * (coory[n + 1] + coory[n]);
        let x2 = midy + half_rz;
        let indy = x2.floor() as i32;

        indi[n] = indy.wrapping_add(indx.wrapping_mul(rz_i));
        n += 1;
    }
}

pub fn calc_dist(
    ry: usize,
    rz: usize,
    csize: usize,
    coorx: &[f32],
    coory: &[f32],
    indi: &mut [i32],
    dist: &mut [f32],
) {
    if csize < 2 {
        return;
    }
    let size = csize - 1;
    let half_ry = 0.5_f32 * (ry as f32);
    let half_rz = 0.5_f32 * (rz as f32);
    let rz_i = rz as i32;
    for n in 0..size {
        let dx = coorx[n + 1] - coorx[n];
        let dy = coory[n + 1] - coory[n];
        dist[n] = (dx * dx + dy * dy).sqrt();

        let midx = 0.5_f32 * (coorx[n + 1] + coorx[n]);
        let x1 = midx + half_ry;
        let i1 = x1 as i32;
        let indx = i1 - if (i1 as f32) > x1 { 1 } else { 0 };

        let midy = 0.5_f32 * (coory[n + 1] + coory[n]);
        let x2 = midy + half_rz;
        let i2 = x2 as i32;
        let indy = i2 - if (i2 as f32) > x2 { 1 } else { 0 };

        indi[n] = indy + indx * rz_i;
    }
}

#[inline]
fn calc_dist_fast(
    use_avx2: bool,
    ry: usize,
    rz: usize,
    csize: usize,
    coorx: &[f32],
    coory: &[f32],
    indi: &mut [i32],
    dist: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 && csize >= 2 {
        assert!(coorx.len() >= csize && coory.len() >= csize);
        assert!(indi.len() >= csize - 1 && dist.len() >= csize - 1);
        unsafe { calc_dist_avx2(ry, rz, csize, coorx, coory, indi, dist) };
        return;
    }
    let _ = use_avx2;
    calc_dist(ry, rz, csize, coorx, coory, indi, dist);
}

#[allow(clippy::too_many_arguments)]
pub fn calc_simdata(
    s: usize,
    p: usize,
    d: usize,
    ry: usize,
    rz: usize,
    dt: usize,
    dx: usize,
    csize: usize,
    indi: &[i32],
    dist: &[f32],
    model: &[f32],
    simdata: &mut [f32],
) {
    if csize < 2 {
        return;
    }
    let index_model = s * ry * rz;
    let index_data = d + p * dx + s * dt * dx;
    let mut acc = simdata[index_data];
    for n in 0..(csize - 1) {
        acc += model[(indi[n] as usize) + index_model] * dist[n];
    }
    simdata[index_data] = acc;
}

#[inline]
fn has_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Forward Radon projection matching `libtomo/recon/project.c:project`.
#[allow(clippy::too_many_arguments)]
pub fn project(
    obj: &[f32],
    oy: usize,
    ox: usize,
    oz: usize,
    data: &mut [f32],
    dy: usize,
    dt: usize,
    dx: usize,
    center: &[f32],
    theta: &[f32],
) {
    if dy == 0 || dt == 0 || dx == 0 {
        return;
    }
    assert_eq!(obj.len(), oy * ox * oz);
    assert_eq!(data.len(), dy * dt * dx);

    #[cfg(feature = "rattle")]
    {
        use crate::rattle_bridge::{RattleMode, current_mode, project_dispatch};
        if (1..=16384).contains(&ox)
            && (1..=16384).contains(&oz)
            && dy <= 4096
            && dt <= 16384
            && dx <= 16384
        {
            match current_mode() {
                RattleMode::Base | RattleMode::All => {
                    project_dispatch(false, obj, ox, oz, data, dy, dt, dx, center, theta);
                    return;
                }
                RattleMode::Opt | RattleMode::ProjectOnly => {
                    project_dispatch(true, obj, ox, oz, data, dy, dt, dx, center, theta);
                    return;
                }
                RattleMode::Rust | RattleMode::FbpOnly | RattleMode::ArtOnly => {}
            }
        }
    }

    let use_avx2 = has_avx2();
    let plane_len = ox * oz;
    let sino_plane = dt * dx;
    let xi = -((ox + oz) as f32);

    RUST_WS.with(|cell| {
        let mut ws = cell.borrow_mut();
        let cap = ox + oz + 2;
        ensure_len(&mut ws.gridx, ox + 1);
        ensure_len(&mut ws.gridy, oz + 1);
        ensure_len(&mut ws.sin_t, dt);
        ensure_len(&mut ws.cos_t, dt);
        ensure_len(&mut ws.quad_t, dt);
        ensure_len(&mut ws.yi_t, dx);
        ensure_len(&mut ws.ax, cap);
        ensure_len(&mut ws.ay, cap);
        ensure_len(&mut ws.bx, cap);
        ensure_len(&mut ws.by, cap);
        ensure_len(&mut ws.coorx, cap);
        ensure_len(&mut ws.coory, cap);
        ensure_len(&mut ws.dist, cap);
        ensure_len(&mut ws.indi, cap);

        let PureRustWorkspace {
            gridx,
            gridy,
            sin_t,
            cos_t,
            quad_t,
            yi_t,
            ax,
            ay,
            bx,
            by,
            coorx,
            coory,
            dist,
            indi,
            ..
        } = &mut *ws;

        let mov = preprocessing(ox, oz, dx, center[0], gridx, gridy);
        let two_pi = 2.0_f64 * M_PI_F64;
        for p in 0..dt {
            let theta_p = ((theta[p] as f64) % two_pi) as f32;
            quad_t[p] = calc_quadrant(theta_p);
            sin_t[p] = theta_p.sin();
            cos_t[p] = theta_p.cos();
        }
        let base_yi = ((1_isize - (dx as isize)) as f64) / 2.0_f64;
        let mov_f64 = mov as f64;
        for (d, slot) in yi_t.iter_mut().enumerate().take(dx) {
            *slot = (base_yi + (d as f64) + mov_f64) as f32;
        }

        for p in 0..dt {
            let quadrant = quad_t[p];
            let sin_p = sin_t[p];
            let cos_p = cos_t[p];
            let p_off = p * dx;

            for d in 0..dx {
                let yi = yi_t[d];
                let (asize, bsize) = calc_and_trim_coords_fast(
                    use_avx2, ox, oz, xi, yi, sin_p, cos_p, gridx, gridy, ax, ay, bx, by,
                );
                if asize + bsize < 2 {
                    continue;
                }
                let csize =
                    sort_intersections(quadrant, asize, ax, ay, bsize, bx, by, coorx, coory);
                calc_dist_fast(use_avx2, ox, oz, csize, coorx, coory, indi, dist);
                let segs = csize - 1;
                let ray_indi = &indi[..segs];
                let ray_dist = &dist[..segs];

                for s in 0..dy {
                    let obj_slice = &obj[s * plane_len..(s + 1) * plane_len];
                    let index_data = s * sino_plane + p_off + d;
                    let mut acc = data[index_data];
                    for (&idx_raw, &dn) in ray_indi.iter().zip(ray_dist.iter()) {
                        acc += obj_slice[idx_raw as usize] * dn;
                    }
                    data[index_data] = acc;
                }
            }
        }
    });
}

/// Filtered back-projection (unfiltered back-projection operator) matching `libtomo/recon/fbp.c:fbp`.
#[allow(clippy::too_many_arguments)]
pub fn fbp(
    data: &[f32],
    dy: usize,
    dt: usize,
    dx: usize,
    center: &[f32],
    theta: &[f32],
    recon: &mut [f32],
    ngridx: usize,
    ngridy: usize,
) {
    if dy == 0 || dt == 0 || dx == 0 {
        return;
    }
    assert_eq!(data.len(), dy * dt * dx);
    assert_eq!(recon.len(), dy * ngridx * ngridy);

    #[cfg(feature = "rattle")]
    {
        use crate::rattle_bridge::{RattleMode, current_mode, fbp_dispatch};
        if (1..=16384).contains(&ngridx)
            && (1..=16384).contains(&ngridy)
            && dy <= 4096
            && dt <= 16384
            && dx <= 16384
        {
            match current_mode() {
                RattleMode::Base | RattleMode::All => {
                    fbp_dispatch(
                        false, data, dy, dt, dx, center, theta, recon, ngridx, ngridy,
                    );
                    return;
                }
                RattleMode::Opt | RattleMode::FbpOnly => {
                    fbp_dispatch(true, data, dy, dt, dx, center, theta, recon, ngridx, ngridy);
                    return;
                }
                RattleMode::Rust | RattleMode::ProjectOnly | RattleMode::ArtOnly => {}
            }
        }
    }

    let use_avx2 = has_avx2();
    let plane_len = ngridx * ngridy;
    let sino_plane = dt * dx;
    let xi = -((ngridx + ngridy) as f32);

    RUST_WS.with(|cell| {
        let mut ws = cell.borrow_mut();
        let cap = ngridx + ngridy + 2;
        ensure_len(&mut ws.gridx, ngridx + 1);
        ensure_len(&mut ws.gridy, ngridy + 1);
        ensure_len(&mut ws.sin_t, dt);
        ensure_len(&mut ws.cos_t, dt);
        ensure_len(&mut ws.quad_t, dt);
        ensure_len(&mut ws.yi_t, dx);
        ensure_len(&mut ws.ax, cap);
        ensure_len(&mut ws.ay, cap);
        ensure_len(&mut ws.bx, cap);
        ensure_len(&mut ws.by, cap);
        ensure_len(&mut ws.coorx, cap);
        ensure_len(&mut ws.coory, cap);
        ensure_len(&mut ws.dist, cap);
        ensure_len(&mut ws.indi, cap);

        let PureRustWorkspace {
            gridx,
            gridy,
            sin_t,
            cos_t,
            quad_t,
            yi_t,
            ax,
            ay,
            bx,
            by,
            coorx,
            coory,
            dist,
            indi,
            ..
        } = &mut *ws;

        let two_pi_f32 = 2.0_f32 * (M_PI_F64 as f32);
        for p in 0..dt {
            let theta_p = theta[p] % two_pi_f32;
            quad_t[p] = calc_quadrant(theta_p);
            sin_t[p] = theta_p.sin();
            cos_t[p] = theta_p.cos();
        }
        let base_yi = 0.5_f32 * ((1_isize - (dx as isize)) as f32);

        for s in 0..dy {
            let mov = preprocessing(ngridx, ngridy, dx, center[s], gridx, gridy);
            for (d, slot) in yi_t.iter_mut().enumerate().take(dx) {
                *slot = base_yi + (d as f32) + mov;
            }
            let recon_slice = &mut recon[s * plane_len..(s + 1) * plane_len];
            let s_data = s * sino_plane;

            for p in 0..dt {
                let quadrant = quad_t[p];
                let sin_p = sin_t[p];
                let cos_p = cos_t[p];
                let p_data = s_data + p * dx;

                for d in 0..dx {
                    let yi = yi_t[d];
                    let (asize, bsize) = calc_and_trim_coords_fast(
                        use_avx2, ngridx, ngridy, xi, yi, sin_p, cos_p, gridx, gridy, ax, ay, bx,
                        by,
                    );
                    if asize + bsize < 2 {
                        continue;
                    }
                    let csize =
                        sort_intersections(quadrant, asize, ax, ay, bsize, bx, by, coorx, coory);
                    calc_dist_fast(use_avx2, ngridx, ngridy, csize, coorx, coory, indi, dist);
                    let segs = csize - 1;
                    let val = data[p_data + d];
                    for (&idx_raw, &dn) in indi[..segs].iter().zip(dist[..segs].iter()) {
                        recon_slice[idx_raw as usize] += val * dn;
                    }
                }
            }
        }
    });
}

/// Algebraic Reconstruction Technique (Kaczmarz) matching `libtomo/recon/art.c:art`.
#[allow(clippy::too_many_arguments)]
pub fn art(
    data: &[f32],
    dy: usize,
    dt: usize,
    dx: usize,
    center: &[f32],
    theta: &[f32],
    recon: &mut [f32],
    ngridx: usize,
    ngridy: usize,
    num_iter: usize,
) {
    if dy == 0 || dt == 0 || dx == 0 || num_iter == 0 {
        return;
    }
    assert_eq!(data.len(), dy * dt * dx);
    assert_eq!(recon.len(), dy * ngridx * ngridy);

    #[cfg(feature = "rattle")]
    {
        use crate::rattle_bridge::{RattleMode, art_dispatch, current_mode};
        if (1..=16384).contains(&ngridx)
            && (1..=16384).contains(&ngridy)
            && dy <= 4096
            && dt <= 16384
            && dx <= 16384
        {
            match current_mode() {
                RattleMode::Base | RattleMode::All => {
                    art_dispatch(
                        false, data, dy, dt, dx, center, theta, recon, ngridx, ngridy, num_iter,
                    );
                    return;
                }
                RattleMode::Opt | RattleMode::ArtOnly => {
                    art_dispatch(
                        true, data, dy, dt, dx, center, theta, recon, ngridx, ngridy, num_iter,
                    );
                    return;
                }
                RattleMode::Rust | RattleMode::ProjectOnly | RattleMode::FbpOnly => {}
            }
        }
    }

    let use_avx2 = has_avx2();
    let plane_len = ngridx * ngridy;
    let sino_plane = dt * dx;
    let xi = -((ngridx + ngridy) as f32);

    RUST_WS.with(|cell| {
        let mut ws = cell.borrow_mut();
        let cap = ngridx + ngridy + 2;
        let cache_need = sino_plane * cap;
        ensure_len(&mut ws.gridx, ngridx + 1);
        ensure_len(&mut ws.gridy, ngridy + 1);
        ensure_len(&mut ws.sin_t, dt);
        ensure_len(&mut ws.cos_t, dt);
        ensure_len(&mut ws.quad_t, dt);
        ensure_len(&mut ws.yi_t, dx);
        ensure_len(&mut ws.ax, cap);
        ensure_len(&mut ws.ay, cap);
        ensure_len(&mut ws.bx, cap);
        ensure_len(&mut ws.by, cap);
        ensure_len(&mut ws.coorx, cap);
        ensure_len(&mut ws.coory, cap);
        ensure_len(&mut ws.cache_indi, cache_need);
        ensure_len(&mut ws.cache_dist, cache_need);
        ensure_len(&mut ws.ray_off, sino_plane);
        ensure_len(&mut ws.ray_len, sino_plane);
        ensure_len(&mut ws.ray_sum2, sino_plane);

        let PureRustWorkspace {
            gridx,
            gridy,
            sin_t,
            cos_t,
            quad_t,
            yi_t,
            ax,
            ay,
            bx,
            by,
            coorx,
            coory,
            cache_indi,
            cache_dist,
            ray_off,
            ray_len,
            ray_sum2,
            ..
        } = &mut *ws;

        let mov = preprocessing(ngridx, ngridy, dx, center[0], gridx, gridy);
        let two_pi_f32 = 2.0_f32 * (M_PI_F64 as f32);
        for p in 0..dt {
            let theta_p = theta[p] % two_pi_f32;
            quad_t[p] = calc_quadrant(theta_p);
            sin_t[p] = theta_p.sin();
            cos_t[p] = theta_p.cos();
        }
        let base_yi = 0.5_f32 * ((1_isize - (dx as isize)) as f32);
        for (d, slot) in yi_t.iter_mut().enumerate().take(dx) {
            *slot = base_yi + (d as f32) + mov;
        }

        // Iteration 0: compute AVX2 ray geometry directly into flat cache + fused sum_dist2 & slice 0
        let mut cursor = 0usize;
        for p in 0..dt {
            let quadrant = quad_t[p];
            let sin_p = sin_t[p];
            let cos_p = cos_t[p];
            let p_off = p * dx;

            for d in 0..dx {
                let r = p_off + d;
                let yi = yi_t[d];
                let (asize, bsize) = calc_and_trim_coords_fast(
                    use_avx2, ngridx, ngridy, xi, yi, sin_p, cos_p, gridx, gridy, ax, ay, bx, by,
                );
                if asize + bsize < 2 {
                    ray_off[r] = cursor;
                    ray_len[r] = 0;
                    ray_sum2[r] = 0.0_f32;
                    continue;
                }
                let csize =
                    sort_intersections(quadrant, asize, ax, ay, bsize, bx, by, coorx, coory);
                let segs = csize - 1;
                let start = cursor;
                calc_dist_fast(
                    use_avx2,
                    ngridx,
                    ngridy,
                    csize,
                    coorx,
                    coory,
                    &mut cache_indi[start..start + segs],
                    &mut cache_dist[start..start + segs],
                );
                let ray_indi = &cache_indi[start..start + segs];
                let ray_dist = &cache_dist[start..start + segs];

                let mut sum_dist2 = 0.0_f32;
                let mut sim0 = 0.0_f32;
                {
                    let recon0 = &recon[..plane_len];
                    for (&idx_raw, &dn) in ray_indi.iter().zip(ray_dist.iter()) {
                        sum_dist2 += dn * dn;
                        sim0 += recon0[idx_raw as usize] * dn;
                    }
                }

                ray_off[r] = start;
                ray_len[r] = segs;
                ray_sum2[r] = sum_dist2;
                cursor += segs;

                if sum_dist2 != 0.0_f32 {
                    let upd0 = (data[r] - sim0) / sum_dist2;
                    let recon0 = &mut recon[..plane_len];
                    for (&idx_raw, &dn) in ray_indi.iter().zip(ray_dist.iter()) {
                        recon0[idx_raw as usize] += upd0 * dn;
                    }
                    for s in 1..dy {
                        let ind_data = s * sino_plane + r;
                        let recon_s = &mut recon[s * plane_len..(s + 1) * plane_len];
                        let mut sim = 0.0_f32;
                        for (&idx_raw, &dn) in ray_indi.iter().zip(ray_dist.iter()) {
                            sim += recon_s[idx_raw as usize] * dn;
                        }
                        let upd = (data[ind_data] - sim) / sum_dist2;
                        for (&idx_raw, &dn) in ray_indi.iter().zip(ray_dist.iter()) {
                            recon_s[idx_raw as usize] += upd * dn;
                        }
                    }
                }
            }
        }

        // Iterations 1..num_iter: pure cached replay (zero ray tracing / zero sqrt)
        for _ in 1..num_iter {
            for r in 0..sino_plane {
                let segs = ray_len[r];
                let sum_dist2 = ray_sum2[r];
                if segs == 0 || sum_dist2 == 0.0_f32 {
                    continue;
                }
                let start = ray_off[r];
                let ray_indi = &cache_indi[start..start + segs];
                let ray_dist = &cache_dist[start..start + segs];
                for s in 0..dy {
                    let ind_data = s * sino_plane + r;
                    let recon_s = &mut recon[s * plane_len..(s + 1) * plane_len];
                    let mut sim = 0.0_f32;
                    for (&idx_raw, &dn) in ray_indi.iter().zip(ray_dist.iter()) {
                        sim += recon_s[idx_raw as usize] * dn;
                    }
                    let upd = (data[ind_data] - sim) / sum_dist2;
                    for (&idx_raw, &dn) in ray_indi.iter().zip(ray_dist.iter()) {
                        recon_s[idx_raw as usize] += upd * dn;
                    }
                }
            }
        }
    });
}
