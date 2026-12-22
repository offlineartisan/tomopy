//! C ABI staticlib wrapper exposing the pure-Rust Bucket-A backport in
//! `tomopy_libtomo_gedk` (zero Rattle dependency, runtime AVX2 dispatch).

use std::slice;

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tomopy_backport_project(
    obj: *const f32,
    oy: i32,
    ox: i32,
    oz: i32,
    data: *mut f32,
    dy: i32,
    dt: i32,
    dx: i32,
    center: *const f32,
    theta: *const f32,
) {
    let (oy, ox, oz) = (oy as usize, ox as usize, oz as usize);
    let (dy, dt, dx) = (dy as usize, dt as usize, dx as usize);
    let obj_s = unsafe { slice::from_raw_parts(obj, oy * ox * oz) };
    let data_s = unsafe { slice::from_raw_parts_mut(data, dy * dt * dx) };
    let center_s = unsafe { slice::from_raw_parts(center, dy) };
    let theta_s = unsafe { slice::from_raw_parts(theta, dt) };
    tomopy_libtomo_gedk::dsp::project(obj_s, oy, ox, oz, data_s, dy, dt, dx, center_s, theta_s);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tomopy_backport_fbp(
    data: *const f32,
    dy: i32,
    dt: i32,
    dx: i32,
    center: *const f32,
    theta: *const f32,
    recon: *mut f32,
    ngridx: i32,
    ngridy: i32,
) {
    let (dy, dt, dx) = (dy as usize, dt as usize, dx as usize);
    let (nx, ny) = (ngridx as usize, ngridy as usize);
    let data_s = unsafe { slice::from_raw_parts(data, dy * dt * dx) };
    let center_s = unsafe { slice::from_raw_parts(center, dy) };
    let theta_s = unsafe { slice::from_raw_parts(theta, dt) };
    let recon_s = unsafe { slice::from_raw_parts_mut(recon, dy * nx * ny) };
    tomopy_libtomo_gedk::dsp::fbp(data_s, dy, dt, dx, center_s, theta_s, recon_s, nx, ny);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tomopy_backport_art(
    data: *const f32,
    dy: i32,
    dt: i32,
    dx: i32,
    center: *const f32,
    theta: *const f32,
    recon: *mut f32,
    ngridx: i32,
    ngridy: i32,
    num_iter: i32,
) {
    let (dy, dt, dx) = (dy as usize, dt as usize, dx as usize);
    let (nx, ny) = (ngridx as usize, ngridy as usize);
    let data_s = unsafe { slice::from_raw_parts(data, dy * dt * dx) };
    let center_s = unsafe { slice::from_raw_parts(center, dy) };
    let theta_s = unsafe { slice::from_raw_parts(theta, dt) };
    let recon_s = unsafe { slice::from_raw_parts_mut(recon, dy * nx * ny) };
    tomopy_libtomo_gedk::dsp::art(
        data_s,
        dy,
        dt,
        dx,
        center_s,
        theta_s,
        recon_s,
        nx,
        ny,
        num_iter as usize,
    );
}
