use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use ferrum_llm::quant::{
    matmul_scalar, GgmlType, QuantMatrix, BLOCK_Q4_0_BYTES, BLOCK_Q4_K_BYTES, BLOCK_Q6_K_BYTES,
    BLOCK_Q8_0_BYTES,
};
#[cfg(target_arch = "aarch64")]
use ferrum_llm::quant::{matmul_neon, matmul_neon_sdot};
use ferrum_llm::sam::SuffixAutomaton;
use half::f16;

const ROWS: usize = 4864;
const COLS: usize = 896;
const BATCH_SIZES: [usize; 4] = [1, 4, 8, 16];

fn next_u32(seed: &mut u64) -> u32 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    (*seed >> 16) as u32
}

fn make_q4_0_weights(rows: usize, cols: usize) -> Vec<u8> {
    let mut seed = 0x1122_3344_5566_7788u64;
    let row_bytes = (cols / 32) * BLOCK_Q4_0_BYTES;
    let mut data = vec![0u8; rows * row_bytes];
    for block in data.as_chunks_mut::<BLOCK_Q4_0_BYTES>().0 {
        let scale = ((next_u32(&mut seed) % 90) as f32 + 10.0) * 0.001;
        block[0..2].copy_from_slice(&f16::from_f32(scale).to_bits().to_le_bytes());
        for byte in &mut block[2..BLOCK_Q4_0_BYTES] {
            *byte = (next_u32(&mut seed) & 0xFF) as u8;
        }
    }
    data
}

fn make_q8_0_weights(rows: usize, cols: usize) -> Vec<u8> {
    let mut seed = 0x8877_6655_4433_2211u64;
    let row_bytes = (cols / 32) * BLOCK_Q8_0_BYTES;
    let mut data = vec![0u8; rows * row_bytes];
    for block in data.as_chunks_mut::<BLOCK_Q8_0_BYTES>().0 {
        let scale = ((next_u32(&mut seed) % 90) as f32 + 10.0) * 0.0002;
        block[0..2].copy_from_slice(&f16::from_f32(scale).to_bits().to_le_bytes());
        for byte in &mut block[2..BLOCK_Q8_0_BYTES] {
            *byte = (((next_u32(&mut seed) % 255) as i32) - 127) as i8 as u8;
        }
    }
    data
}

fn make_inputs(batch: usize, cols: usize) -> Vec<Vec<f32>> {
    let mut seed = 0xDEAD_BEEF_1234_5678u64;
    (0..batch)
        .map(|_| {
            (0..cols)
                .map(|_| ((next_u32(&mut seed) % 2001) as f32 - 1000.0) * 0.001)
                .collect()
        })
        .collect()
}

fn make_q4_k_weights(rows: usize, cols: usize) -> Vec<u8> {
    let mut seed = 0x2233_4455_6677_8899u64;
    let row_bytes = (cols / 256) * BLOCK_Q4_K_BYTES;
    let mut data = vec![0u8; rows * row_bytes];
    for block in data.as_chunks_mut::<BLOCK_Q4_K_BYTES>().0 {
        let d = ((next_u32(&mut seed) % 40) as f32 + 5.0) * 0.0005;
        let dmin = ((next_u32(&mut seed) % 20) as f32 + 1.0) * 0.0005;
        block[0..2].copy_from_slice(&f16::from_f32(d).to_bits().to_le_bytes());
        block[2..4].copy_from_slice(&f16::from_f32(dmin).to_bits().to_le_bytes());
        for byte in &mut block[4..BLOCK_Q4_K_BYTES] {
            *byte = (next_u32(&mut seed) & 0xFF) as u8;
        }
    }
    data
}

fn make_q6_k_weights(rows: usize, cols: usize) -> Vec<u8> {
    let mut seed = 0x9988_7766_5544_3322u64;
    let row_bytes = (cols / 256) * BLOCK_Q6_K_BYTES;
    let mut data = vec![0u8; rows * row_bytes];
    for block in data.as_chunks_mut::<BLOCK_Q6_K_BYTES>().0 {
        for byte in &mut block[0..192] {
            *byte = (next_u32(&mut seed) & 0xFF) as u8;
        }
        for byte in &mut block[192..208] {
            *byte = (((next_u32(&mut seed) % 127) as i32) - 63) as i8 as u8;
        }
        let d = ((next_u32(&mut seed) % 50) as f32 + 5.0) * 0.0005;
        block[208..210].copy_from_slice(&f16::from_f32(d).to_bits().to_le_bytes());
    }
    data
}

fn bench_matmul_group_sized(
    c: &mut Criterion,
    group_name: &str,
    dtype: GgmlType,
    rows: usize,
    cols: usize,
    weights_raw: &[u8],
) {
    let mat = QuantMatrix::new(weights_raw, rows, cols, dtype);
    let max_batch = *BATCH_SIZES.last().unwrap();
    let all_inputs = make_inputs(max_batch, cols);
    let mut group = c.benchmark_group(group_name);

    for &b in &BATCH_SIZES {
        let input_refs: Vec<&[f32]> = all_inputs[..b].iter().map(|v| v.as_slice()).collect();
        let mut outputs: Vec<Vec<f32>> = vec![vec![0.0f32; rows]; b];
        group.throughput(Throughput::Elements(b as u64));

        group.bench_with_input(BenchmarkId::new("scalar", b), &b, |bencher, _| {
            bencher.iter(|| {
                let mut out_refs: Vec<&mut [f32]> =
                    outputs.iter_mut().map(|v| v.as_mut_slice()).collect();
                matmul_scalar(black_box(&mat), black_box(&input_refs), black_box(&mut out_refs));
            });
        });

        #[cfg(target_arch = "aarch64")]
        group.bench_with_input(BenchmarkId::new("neon_f32", b), &b, |bencher, _| {
            bencher.iter(|| {
                let mut out_refs: Vec<&mut [f32]> =
                    outputs.iter_mut().map(|v| v.as_mut_slice()).collect();
                matmul_neon(black_box(&mat), black_box(&input_refs), black_box(&mut out_refs));
            });
        });

        #[cfg(target_arch = "aarch64")]
        group.bench_with_input(BenchmarkId::new("neon_sdot", b), &b, |bencher, _| {
            bencher.iter(|| {
                let mut out_refs: Vec<&mut [f32]> =
                    outputs.iter_mut().map(|v| v.as_mut_slice()).collect();
                matmul_neon_sdot(black_box(&mat), black_box(&input_refs), black_box(&mut out_refs));
            });
        });
    }

    group.finish();
}

fn bench_quant_q4_0(c: &mut Criterion) {
    let weights = make_q4_0_weights(ROWS, COLS);
    bench_matmul_group_sized(c, "quant_q4_0_matmul", GgmlType::Q4_0, ROWS, COLS, &weights);
}

fn bench_quant_q8_0(c: &mut Criterion) {
    let weights = make_q8_0_weights(ROWS, COLS);
    bench_matmul_group_sized(c, "quant_q8_0_matmul", GgmlType::Q8_0, ROWS, COLS, &weights);
}

fn bench_quant_q4_k(c: &mut Criterion) {
    let cols_k = 1024;
    let weights = make_q4_k_weights(ROWS, cols_k);
    bench_matmul_group_sized(c, "quant_q4_k_matmul", GgmlType::Q4_K, ROWS, cols_k, &weights);
}

fn bench_quant_q6_k(c: &mut Criterion) {
    let cols_k = 1024;
    let weights = make_q6_k_weights(ROWS, cols_k);
    bench_matmul_group_sized(c, "quant_q6_k_matmul", GgmlType::Q6_K, ROWS, cols_k, &weights);
}

fn bench_sam_ops(c: &mut Criterion) {
    // Realistic 1024-token stream with repeated structural code-like motifs.
    let mut seed = 0xCAFE_BABE_9988_7766u64;
    let motif: Vec<u32> = (100..116).collect();
    let mut tokens = Vec::with_capacity(1024);
    while tokens.len() < 1024 {
        if next_u32(&mut seed).is_multiple_of(3) {
            for &t in &motif {
                if tokens.len() < 1024 {
                    tokens.push(t);
                }
            }
        } else {
            tokens.push(next_u32(&mut seed) % 64);
        }
    }
    // End with an 8-token prefix of `motif` so `propose_draft` hits consistently.
    let len = tokens.len();
    tokens[len - 8..].copy_from_slice(&motif[..8]);

    let mut populated = SuffixAutomaton::with_capacity(1024);
    populated.extend_slice(&tokens);

    let mut group = c.benchmark_group("sam_ops");
    group.bench_function("sam_extend_1024", |bencher| {
        bencher.iter(|| {
            let mut sam = SuffixAutomaton::with_capacity(tokens.len());
            sam.extend_slice(black_box(&tokens));
            black_box(sam.num_states())
        });
    });

    group.bench_function("sam_propose_draft", |bencher| {
        bencher.iter(|| black_box(populated.propose_draft(16, 2)));
    });

    group.bench_function("sam_propose_adaptive_draft", |bencher| {
        bencher.iter(|| black_box(populated.propose_adaptive_draft(2, 16)));
    });
    group.finish();
}

criterion_group!(
    benches,
    bench_quant_q4_0,
    bench_quant_q8_0,
    bench_quant_q4_k,
    bench_quant_q6_k,
    bench_sam_ops
);
criterion_main!(benches);
