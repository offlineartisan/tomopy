use std::hint::black_box;
use std::path::PathBuf;
use std::time::Instant;

use tomopy_libtomo_gedk::dsp::{art, fbp, project};

fn oracle_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../oracle")
}

fn read_f32(rel: &str) -> Vec<f32> {
    let bytes = std::fs::read(oracle_dir().join(rel)).expect("read f32");
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn measure<F: FnMut() -> f64>(iters: usize, mut f: F) -> (f64, f64) {
    let mut sink = 0.0;
    for _ in 0..3 {
        sink += f();
    }
    black_box(sink);
    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let v = f();
        let dt = t0.elapsed().as_secs_f64() * 1e6;
        black_box(v);
        samples.push(dt);
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (
        samples[samples.len() / 2],
        samples[(samples.len() * 95) / 100],
    )
}

fn main() {
    let obj = read_f32("inputs/phantom_1x128x128.bin");
    let theta = read_f32("inputs/theta_90.bin");
    let sino_gold = read_f32("golden/sino_1x90x128.bin");
    let center = [63.5f32];

    let mut sino = vec![0.0f32; 90 * 128];
    let mut fbp_rec = vec![0.0f32; 128 * 128];
    let mut art_rec = vec![0.0f32; 128 * 128];

    let (m_proj, p_proj) = measure(25, || {
        sino.fill(0.0);
        project(&obj, 1, 128, 128, &mut sino, 1, 90, 128, &center, &theta);
        sino[0] as f64
    });
    let (m_fbp, p_fbp) = measure(25, || {
        fbp_rec.fill(0.0);
        fbp(
            &sino_gold,
            1,
            90,
            128,
            &center,
            &theta,
            &mut fbp_rec,
            128,
            128,
        );
        fbp_rec[0] as f64
    });
    let (m_art, p_art) = measure(15, || {
        art_rec.fill(0.0);
        art(
            &sino_gold,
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
        art_rec[0] as f64
    });

    let sum = m_proj + m_fbp + m_art;
    println!("project_1x128x128_90a: median={m_proj:.2} us p95={p_proj:.2} us");
    println!("fbp_1x128x128_90a:     median={m_fbp:.2} us p95={p_fbp:.2} us");
    println!("art2_1x128x128_90a:    median={m_art:.2} us p95={p_art:.2} us");
    println!("end_to_end_sum:        median={sum:.2} us");
}
