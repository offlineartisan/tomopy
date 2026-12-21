use std::path::PathBuf;

use tomopy_libtomo_gedk::dsp::{art, fbp, project};
use tomopy_libtomo_gedk::ui::TomopyView;

fn oracle_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../oracle")
}

fn read_f32(rel: &str) -> Vec<f32> {
    let bytes = std::fs::read(oracle_dir().join(rel)).expect("read f32");
    assert_eq!(bytes.len() % 4, 0);
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn assert_f32_exact(name: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{name}: length mismatch");
    let mut max_ulp: u32 = 0;
    let mut max_abs: f32 = 0.0;
    let mut mismatches = 0usize;
    let mut non_finite = 0usize;
    for (&g, &w) in got.iter().zip(want.iter()) {
        if !g.is_finite() {
            non_finite += 1;
        }
        let abs = (g - w).abs();
        if abs > max_abs {
            max_abs = abs;
        }
        let gb = g.to_bits();
        let wb = w.to_bits();
        if gb != wb {
            mismatches += 1;
            let ulp = if (gb >> 31) == (wb >> 31) {
                gb.abs_diff(wb)
            } else {
                (gb & 0x7fff_ffff).saturating_add(wb & 0x7fff_ffff)
            };
            if ulp > max_ulp {
                max_ulp = ulp;
            }
        }
    }
    eprintln!(
        "[{name}] len={} max_abs={max_abs:.3e} max_ulp={max_ulp} mismatches={mismatches} non_finite={non_finite}",
        got.len()
    );
    assert_eq!(non_finite, 0);
    assert_eq!(mismatches, 0, "{name}: expected 0 ULP bit-exact parity");
}

#[test]
fn ui_anchor_constructs() {
    let v = TomopyView::new("TomoPy", 128, 128, 90);
    assert_eq!(v.ngridx, 128);
    assert_eq!(v.nangles, 90);
}

#[test]
fn case1_64x64_project_fbp_art_exact() {
    let obj = read_f32("inputs/phantom_2x64x64.bin");
    let theta = read_f32("inputs/theta_45.bin");
    let center_proj = [31.5f32, 31.5f32];
    let center_fbp = [31.5f32, 32.0f32];

    let mut sino = vec![0.0f32; 2 * 45 * 64];
    project(&obj, 2, 64, 64, &mut sino, 2, 45, 64, &center_proj, &theta);
    assert_f32_exact("sino_2x45x64", &sino, &read_f32("golden/sino_2x45x64.bin"));

    let mut fbp_rec = vec![0.0f32; 2 * 64 * 64];
    fbp(&sino, 2, 45, 64, &center_fbp, &theta, &mut fbp_rec, 64, 64);
    assert_f32_exact("fbp_2x64x64", &fbp_rec, &read_f32("golden/fbp_2x64x64.bin"));

    let mut art_rec = vec![0.0f32; 2 * 64 * 64];
    art(
        &sino,
        2,
        45,
        64,
        &center_proj,
        &theta,
        &mut art_rec,
        64,
        64,
        3,
    );
    assert_f32_exact(
        "art3_2x64x64",
        &art_rec,
        &read_f32("golden/art3_2x64x64.bin"),
    );
}

#[test]
fn case2_128x128_and_zero_exact() {
    let obj = read_f32("inputs/phantom_1x128x128.bin");
    let theta = read_f32("inputs/theta_90.bin");
    let center = [63.5f32];

    let mut sino = vec![0.0f32; 90 * 128];
    project(&obj, 1, 128, 128, &mut sino, 1, 90, 128, &center, &theta);
    assert_f32_exact(
        "sino_1x90x128",
        &sino,
        &read_f32("golden/sino_1x90x128.bin"),
    );

    let mut fbp_rec = vec![0.0f32; 128 * 128];
    fbp(&sino, 1, 90, 128, &center, &theta, &mut fbp_rec, 128, 128);
    assert_f32_exact(
        "fbp_1x128x128",
        &fbp_rec,
        &read_f32("golden/fbp_1x128x128.bin"),
    );

    let mut art_rec = vec![0.0f32; 128 * 128];
    art(
        &sino,
        1,
        90,
        128,
        &center,
        &theta,
        &mut art_rec,
        128,
        128,
        2,
    );
    assert_f32_exact(
        "art2_1x128x128",
        &art_rec,
        &read_f32("golden/art2_1x128x128.bin"),
    );

    // Zero check
    let obj_z = vec![0.0f32; 32 * 32];
    let mut sino_z = vec![0.0f32; 16 * 32];
    let mut fbp_z = vec![0.0f32; 32 * 32];
    let theta_z: Vec<f32> = (0..16)
        .map(|p| (p as f64 * std::f64::consts::PI / 16.0) as f32)
        .collect();
    project(&obj_z, 1, 32, 32, &mut sino_z, 1, 16, 32, &[15.5], &theta_z);
    fbp(&sino_z, 1, 16, 32, &[15.5], &theta_z, &mut fbp_z, 32, 32);
    assert_f32_exact(
        "zero_fbp_1x32x32",
        &fbp_z,
        &read_f32("golden/zero_fbp_1x32x32.bin"),
    );
}
