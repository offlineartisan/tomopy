//! Optional FFI bridge to the proved Rattle `tomopy_libtomo` kernels.
//!
//! Runtime selection via `TOMOPY_RATTLE`:
//! - `rust` (default): pure-Rust implementation
//! - `base` / `all`: proved baseline Rattle kernels (`tomopy_libtomo_base`)
//! - `opt`: proved AVX2 SIMD + geometry-cached Rattle kernels (`tomopy_libtomo_opt`)
//! - `project`, `fbp`, `art`: isolate one optimized Rattle kernel against pure Rust

use std::cell::RefCell;
use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RattleMode {
    Rust,
    Base,
    Opt,
    All,
    ProjectOnly,
    FbpOnly,
    ArtOnly,
}

#[inline]
pub fn current_mode() -> RattleMode {
    static MODE: OnceLock<RattleMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        match std::env::var("TOMOPY_RATTLE")
            .ok()
            .as_deref()
            .map(str::trim)
        {
            Some("base") => RattleMode::Base,
            Some("opt") => RattleMode::Opt,
            Some("all") => RattleMode::All,
            Some("project") => RattleMode::ProjectOnly,
            Some("fbp") => RattleMode::FbpOnly,
            Some("art") => RattleMode::ArtOnly,
            _ => RattleMode::Rust,
        }
    })
}

unsafe extern "C" {
    fn tomopy_rattle_project_base(
        obj_ptr: *const f32,
        obj_len: usize,
        ox: usize,
        oz: usize,
        data_ptr: *mut f32,
        data_len: usize,
        dy: usize,
        dt: usize,
        dx: usize,
        gridx_ptr: *const f32,
        gridx_len: usize,
        gridy_ptr: *const f32,
        gridy_len: usize,
        sin_t_ptr: *const f32,
        sin_t_len: usize,
        cos_t_ptr: *const f32,
        cos_t_len: usize,
        quad_t_ptr: *const i32,
        quad_t_len: usize,
        yi_t_ptr: *const f32,
        yi_t_len: usize,
        scratch_f32_ptr: *mut f32,
        scratch_f32_len: usize,
        scratch_i32_ptr: *mut i32,
        scratch_i32_len: usize,
    );

    fn tomopy_rattle_fbp_base(
        data_ptr: *const f32,
        data_len: usize,
        dy: usize,
        dt: usize,
        dx: usize,
        recon_ptr: *mut f32,
        recon_len: usize,
        ox: usize,
        oz: usize,
        gridx_ptr: *const f32,
        gridx_len: usize,
        gridy_ptr: *const f32,
        gridy_len: usize,
        sin_t_ptr: *const f32,
        sin_t_len: usize,
        cos_t_ptr: *const f32,
        cos_t_len: usize,
        quad_t_ptr: *const i32,
        quad_t_len: usize,
        yi_t_ptr: *const f32,
        yi_t_len: usize,
        scratch_f32_ptr: *mut f32,
        scratch_f32_len: usize,
        scratch_i32_ptr: *mut i32,
        scratch_i32_len: usize,
    );

    fn tomopy_rattle_art_base(
        data_ptr: *const f32,
        data_len: usize,
        dy: usize,
        dt: usize,
        dx: usize,
        recon_ptr: *mut f32,
        recon_len: usize,
        ox: usize,
        oz: usize,
        num_iter: usize,
        gridx_ptr: *const f32,
        gridx_len: usize,
        gridy_ptr: *const f32,
        gridy_len: usize,
        sin_t_ptr: *const f32,
        sin_t_len: usize,
        cos_t_ptr: *const f32,
        cos_t_len: usize,
        quad_t_ptr: *const i32,
        quad_t_len: usize,
        yi_t_ptr: *const f32,
        yi_t_len: usize,
        scratch_f32_ptr: *mut f32,
        scratch_f32_len: usize,
        scratch_i32_ptr: *mut i32,
        scratch_i32_len: usize,
    );

    fn tomopy_rattle_project_opt(
        obj_ptr: *const f32,
        obj_len: usize,
        ox: usize,
        oz: usize,
        data_ptr: *mut f32,
        data_len: usize,
        dy: usize,
        dt: usize,
        dx: usize,
        gridx_ptr: *const f32,
        gridx_len: usize,
        gridy_ptr: *const f32,
        gridy_len: usize,
        sin_t_ptr: *const f32,
        sin_t_len: usize,
        cos_t_ptr: *const f32,
        cos_t_len: usize,
        quad_t_ptr: *const i32,
        quad_t_len: usize,
        yi_t_ptr: *const f32,
        yi_t_len: usize,
        scratch_f32_ptr: *mut f32,
        scratch_f32_len: usize,
        scratch_i32_ptr: *mut i32,
        scratch_i32_len: usize,
    );

    fn tomopy_rattle_fbp_opt(
        data_ptr: *const f32,
        data_len: usize,
        dy: usize,
        dt: usize,
        dx: usize,
        recon_ptr: *mut f32,
        recon_len: usize,
        ox: usize,
        oz: usize,
        gridx_ptr: *const f32,
        gridx_len: usize,
        gridy_ptr: *const f32,
        gridy_len: usize,
        sin_t_ptr: *const f32,
        sin_t_len: usize,
        cos_t_ptr: *const f32,
        cos_t_len: usize,
        quad_t_ptr: *const i32,
        quad_t_len: usize,
        yi_t_ptr: *const f32,
        yi_t_len: usize,
        scratch_f32_ptr: *mut f32,
        scratch_f32_len: usize,
        scratch_i32_ptr: *mut i32,
        scratch_i32_len: usize,
    );

    fn tomopy_rattle_art_opt(
        data_ptr: *const f32,
        data_len: usize,
        dy: usize,
        dt: usize,
        dx: usize,
        recon_ptr: *mut f32,
        recon_len: usize,
        ox: usize,
        oz: usize,
        num_iter: usize,
        gridx_ptr: *const f32,
        gridx_len: usize,
        gridy_ptr: *const f32,
        gridy_len: usize,
        sin_t_ptr: *const f32,
        sin_t_len: usize,
        cos_t_ptr: *const f32,
        cos_t_len: usize,
        quad_t_ptr: *const i32,
        quad_t_len: usize,
        yi_t_ptr: *const f32,
        yi_t_len: usize,
        scratch_f32_ptr: *mut f32,
        scratch_f32_len: usize,
        cache_indi_ptr: *mut i32,
        cache_indi_len: usize,
        cache_dist_ptr: *mut f32,
        cache_dist_len: usize,
        ray_off_ptr: *mut usize,
        ray_off_len: usize,
        ray_len_ptr: *mut usize,
        ray_len_len: usize,
        ray_sum2_ptr: *mut f32,
        ray_sum2_len: usize,
    );
}

#[derive(Default)]
struct RattleWorkspace {
    gridx: Vec<f32>,
    gridy: Vec<f32>,
    sin_t: Vec<f32>,
    cos_t: Vec<f32>,
    quad_t: Vec<i32>,
    yi_t: Vec<f32>,
    scratch_f32: Vec<f32>,
    scratch_i32: Vec<i32>,
    cache_indi: Vec<i32>,
    cache_dist: Vec<f32>,
    ray_off: Vec<usize>,
    ray_len: Vec<usize>,
    ray_sum2: Vec<f32>,
}

thread_local! {
    static WORKSPACE: RefCell<RattleWorkspace> = RefCell::new(RattleWorkspace::default());
}

fn ensure_len<T: Default + Copy>(v: &mut Vec<T>, n: usize) {
    if v.len() < n {
        v.resize(n, T::default());
    }
}

#[allow(clippy::too_many_arguments)]
pub fn project_dispatch(
    use_opt: bool,
    obj: &[f32],
    ox: usize,
    oz: usize,
    data: &mut [f32],
    dy: usize,
    dt: usize,
    dx: usize,
    center: &[f32],
    theta: &[f32],
) {
    use crate::dsp::{calc_quadrant, preprocessing};
    const M_PI_F64: f64 = 3.14159265358979323846264338327_f64;

    WORKSPACE.with(|cell| {
        let mut ws = cell.borrow_mut();
        let cap = ox + oz + 2;
        ensure_len(&mut ws.gridx, ox + 1);
        ensure_len(&mut ws.gridy, oz + 1);
        ensure_len(&mut ws.sin_t, dt);
        ensure_len(&mut ws.cos_t, dt);
        ensure_len(&mut ws.quad_t, dt);
        ensure_len(&mut ws.yi_t, dx);
        ensure_len(&mut ws.scratch_f32, 9 * cap);
        ensure_len(&mut ws.scratch_i32, cap);

        let RattleWorkspace {
            gridx,
            gridy,
            sin_t,
            cos_t,
            quad_t,
            yi_t,
            scratch_f32,
            scratch_i32,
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
        for d in 0..dx {
            yi_t[d] = (base_yi + (d as f64) + mov_f64) as f32;
        }

        unsafe {
            if use_opt {
                tomopy_rattle_project_opt(
                    obj.as_ptr(),
                    obj.len(),
                    ox,
                    oz,
                    data.as_mut_ptr(),
                    data.len(),
                    dy,
                    dt,
                    dx,
                    gridx.as_ptr(),
                    ox + 1,
                    gridy.as_ptr(),
                    oz + 1,
                    sin_t.as_ptr(),
                    dt,
                    cos_t.as_ptr(),
                    dt,
                    quad_t.as_ptr(),
                    dt,
                    yi_t.as_ptr(),
                    dx,
                    scratch_f32.as_mut_ptr(),
                    7 * cap,
                    scratch_i32.as_mut_ptr(),
                    cap,
                );
            } else {
                tomopy_rattle_project_base(
                    obj.as_ptr(),
                    obj.len(),
                    ox,
                    oz,
                    data.as_mut_ptr(),
                    data.len(),
                    dy,
                    dt,
                    dx,
                    gridx.as_ptr(),
                    ox + 1,
                    gridy.as_ptr(),
                    oz + 1,
                    sin_t.as_ptr(),
                    dt,
                    cos_t.as_ptr(),
                    dt,
                    quad_t.as_ptr(),
                    dt,
                    yi_t.as_ptr(),
                    dx,
                    scratch_f32.as_mut_ptr(),
                    9 * cap,
                    scratch_i32.as_mut_ptr(),
                    cap,
                );
            }
        }
    });
}

#[allow(clippy::too_many_arguments)]
pub fn fbp_dispatch(
    use_opt: bool,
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
    use crate::dsp::{calc_quadrant, preprocessing};
    const M_PI_F64: f64 = 3.14159265358979323846264338327_f64;

    WORKSPACE.with(|cell| {
        let mut ws = cell.borrow_mut();
        let cap = ngridx + ngridy + 2;
        ensure_len(&mut ws.gridx, ngridx + 1);
        ensure_len(&mut ws.gridy, ngridy + 1);
        ensure_len(&mut ws.sin_t, dt);
        ensure_len(&mut ws.cos_t, dt);
        ensure_len(&mut ws.quad_t, dt);
        ensure_len(&mut ws.yi_t, dy * dx);
        ensure_len(&mut ws.scratch_f32, 9 * cap);
        ensure_len(&mut ws.scratch_i32, cap);

        let RattleWorkspace {
            gridx,
            gridy,
            sin_t,
            cos_t,
            quad_t,
            yi_t,
            scratch_f32,
            scratch_i32,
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
            let row = s * dx;
            for d in 0..dx {
                yi_t[row + d] = base_yi + (d as f32) + mov;
            }
        }

        unsafe {
            if use_opt {
                tomopy_rattle_fbp_opt(
                    data.as_ptr(),
                    data.len(),
                    dy,
                    dt,
                    dx,
                    recon.as_mut_ptr(),
                    recon.len(),
                    ngridx,
                    ngridy,
                    gridx.as_ptr(),
                    ngridx + 1,
                    gridy.as_ptr(),
                    ngridy + 1,
                    sin_t.as_ptr(),
                    dt,
                    cos_t.as_ptr(),
                    dt,
                    quad_t.as_ptr(),
                    dt,
                    yi_t.as_ptr(),
                    dy * dx,
                    scratch_f32.as_mut_ptr(),
                    7 * cap,
                    scratch_i32.as_mut_ptr(),
                    cap,
                );
            } else {
                tomopy_rattle_fbp_base(
                    data.as_ptr(),
                    data.len(),
                    dy,
                    dt,
                    dx,
                    recon.as_mut_ptr(),
                    recon.len(),
                    ngridx,
                    ngridy,
                    gridx.as_ptr(),
                    ngridx + 1,
                    gridy.as_ptr(),
                    ngridy + 1,
                    sin_t.as_ptr(),
                    dt,
                    cos_t.as_ptr(),
                    dt,
                    quad_t.as_ptr(),
                    dt,
                    yi_t.as_ptr(),
                    dy * dx,
                    scratch_f32.as_mut_ptr(),
                    9 * cap,
                    scratch_i32.as_mut_ptr(),
                    cap,
                );
            }
        }
    });
}

#[allow(clippy::too_many_arguments)]
pub fn art_dispatch(
    use_opt: bool,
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
    use crate::dsp::{calc_quadrant, preprocessing};
    const M_PI_F64: f64 = 3.14159265358979323846264338327_f64;

    WORKSPACE.with(|cell| {
        let mut ws = cell.borrow_mut();
        let cap = ngridx + ngridy + 2;
        let nrays = dt * dx;
        ensure_len(&mut ws.gridx, ngridx + 1);
        ensure_len(&mut ws.gridy, ngridy + 1);
        ensure_len(&mut ws.sin_t, dt);
        ensure_len(&mut ws.cos_t, dt);
        ensure_len(&mut ws.quad_t, dt);
        ensure_len(&mut ws.yi_t, dx);
        ensure_len(&mut ws.scratch_f32, 9 * cap);
        ensure_len(&mut ws.scratch_i32, cap);
        if use_opt {
            let cache_need = nrays * cap;
            ensure_len(&mut ws.cache_indi, cache_need);
            ensure_len(&mut ws.cache_dist, cache_need);
            ensure_len(&mut ws.ray_off, nrays);
            ensure_len(&mut ws.ray_len, nrays);
            ensure_len(&mut ws.ray_sum2, nrays);
        }

        let RattleWorkspace {
            gridx,
            gridy,
            sin_t,
            cos_t,
            quad_t,
            yi_t,
            scratch_f32,
            scratch_i32,
            cache_indi,
            cache_dist,
            ray_off,
            ray_len,
            ray_sum2,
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
        for d in 0..dx {
            yi_t[d] = base_yi + (d as f32) + mov;
        }

        unsafe {
            if use_opt {
                let cache_need = nrays * cap;
                tomopy_rattle_art_opt(
                    data.as_ptr(),
                    data.len(),
                    dy,
                    dt,
                    dx,
                    recon.as_mut_ptr(),
                    recon.len(),
                    ngridx,
                    ngridy,
                    num_iter,
                    gridx.as_ptr(),
                    ngridx + 1,
                    gridy.as_ptr(),
                    ngridy + 1,
                    sin_t.as_ptr(),
                    dt,
                    cos_t.as_ptr(),
                    dt,
                    quad_t.as_ptr(),
                    dt,
                    yi_t.as_ptr(),
                    dx,
                    scratch_f32.as_mut_ptr(),
                    6 * cap,
                    cache_indi.as_mut_ptr(),
                    cache_need,
                    cache_dist.as_mut_ptr(),
                    cache_need,
                    ray_off.as_mut_ptr(),
                    nrays,
                    ray_len.as_mut_ptr(),
                    nrays,
                    ray_sum2.as_mut_ptr(),
                    nrays,
                );
            } else {
                tomopy_rattle_art_base(
                    data.as_ptr(),
                    data.len(),
                    dy,
                    dt,
                    dx,
                    recon.as_mut_ptr(),
                    recon.len(),
                    ngridx,
                    ngridy,
                    num_iter,
                    gridx.as_ptr(),
                    ngridx + 1,
                    gridy.as_ptr(),
                    ngridy + 1,
                    sin_t.as_ptr(),
                    dt,
                    cos_t.as_ptr(),
                    dt,
                    quad_t.as_ptr(),
                    dt,
                    yi_t.as_ptr(),
                    dx,
                    scratch_f32.as_mut_ptr(),
                    9 * cap,
                    scratch_i32.as_mut_ptr(),
                    cap,
                );
            }
        }
    });
}
