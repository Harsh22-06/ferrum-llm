use rayon::prelude::*;

pub const BLOCK_Q8_0_ELEMS: usize = 32;
pub const BLOCK_Q8_0_BYTES: usize = 34;

pub const BLOCK_Q4_0_ELEMS: usize = 32;
pub const BLOCK_Q4_0_BYTES: usize = 18;

pub const BLOCK_Q5_0_ELEMS: usize = 32;
pub const BLOCK_Q5_0_BYTES: usize = 22;

pub const BLOCK_Q4_K_ELEMS: usize = 256;
pub const BLOCK_Q4_K_BYTES: usize = 144;

pub const BLOCK_Q5_K_ELEMS: usize = 256;
pub const BLOCK_Q5_K_BYTES: usize = 176;

pub const BLOCK_Q6_K_ELEMS: usize = 256;
pub const BLOCK_Q6_K_BYTES: usize = 210;

/// Maximum batch size served by stack-allocated accumulator arrays inside Rayon workers
/// (zero heap allocation per 32-row chunk).
const STACK_BATCH_CAP: usize = 32;

/// Chunk size (output rows) aligned to Apple Silicon's 128-byte cache line (32 `f32`s)
/// to eliminate false sharing across Rayon workers.
const PARALLEL_ROW_CHUNK: usize = 32;
const PARALLEL_MIN_ROWS: usize = 64;
const PARALLEL_MIN_WORK: usize = 16_384;

/// Supported GGML tensor element / block quantization formats.
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgmlType {
    F32,
    F16,
    BF16,
    Q4_0,
    Q5_0,
    Q8_0,
    Q4_K,
    Q5_K,
    Q6_K,
}

impl GgmlType {
    /// Map a raw GGUF `enum ggml_type` integer identifier to a supported format.
    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::F32),
            1 => Some(Self::F16),
            2 => Some(Self::Q4_0),
            6 => Some(Self::Q5_0),
            8 => Some(Self::Q8_0),
            12 => Some(Self::Q4_K),
            13 => Some(Self::Q5_K),
            14 => Some(Self::Q6_K),
            30 => Some(Self::BF16),
            _ => None,
        }
    }

    /// Number of scalar elements per block.
    #[inline]
    pub const fn block_elems(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::BF16 => 1,
            Self::Q4_0 => BLOCK_Q4_0_ELEMS,
            Self::Q5_0 => BLOCK_Q5_0_ELEMS,
            Self::Q8_0 => BLOCK_Q8_0_ELEMS,
            Self::Q4_K => BLOCK_Q4_K_ELEMS,
            Self::Q5_K => BLOCK_Q5_K_ELEMS,
            Self::Q6_K => BLOCK_Q6_K_ELEMS,
        }
    }

    /// Number of bytes per block.
    #[inline]
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::Q4_0 => BLOCK_Q4_0_BYTES,
            Self::Q5_0 => BLOCK_Q5_0_BYTES,
            Self::Q8_0 => BLOCK_Q8_0_BYTES,
            Self::Q4_K => BLOCK_Q4_K_BYTES,
            Self::Q5_K => BLOCK_Q5_K_BYTES,
            Self::Q6_K => BLOCK_Q6_K_BYTES,
        }
    }

    /// Human-readable GGML type name.
    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::BF16 => "BF16",
            Self::Q4_0 => "Q4_0",
            Self::Q5_0 => "Q5_0",
            Self::Q8_0 => "Q8_0",
            Self::Q4_K => "Q4_K",
            Self::Q5_K => "Q5_K",
            Self::Q6_K => "Q6_K",
        }
    }
}

/// Convert raw IEEE-754 binary16 bits to `f32`, using hardware `fcvt` on Apple Silicon.
#[inline(always)]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    #[cfg(all(target_arch = "aarch64", target_feature = "fp16"))]
    {
        let out: f32;
        // SAFETY: `fmov h, w` + `fcvt s, h` is supported unconditionally when `fp16` is enabled.
        unsafe {
            core::arch::asm!(
                "fmov {h:h}, {w:w}",
                "fcvt {s:s}, {h:h}",
                w = in(reg) bits as u32,
                h = lateout(vreg) _,
                s = lateout(vreg) out,
                options(pure, nomem, nostack)
            );
        }
        out
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "fp16")))]
    {
        half::f16::from_bits(bits).to_f32()
    }
}

/// Convert `f32` to raw IEEE-754 binary16 bits, using hardware `fcvt` on Apple Silicon.
#[inline(always)]
pub fn f32_to_f16_bits(v: f32) -> u16 {
    #[cfg(all(target_arch = "aarch64", target_feature = "fp16"))]
    {
        let bits: u32;
        // SAFETY: `fcvt h, s` + `fmov w, h` is supported unconditionally when `fp16` is enabled.
        unsafe {
            core::arch::asm!(
                "fcvt {h:h}, {s:s}",
                "fmov {w:w}, {h:h}",
                s = in(vreg) v,
                h = lateout(vreg) _,
                w = lateout(reg) bits,
                options(pure, nomem, nostack)
            );
        }
        bits as u16
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "fp16")))]
    {
        half::f16::from_f32(v).to_bits()
    }
}

/// Convert a slice of `f32` values into IEEE-754 binary16 bits (`u16`), 4-wide via NEON `fcvtn`.
#[inline]
pub fn f32_slice_to_f16(src: &[f32], dst: &mut [u16]) {
    debug_assert_eq!(src.len(), dst.len());
    #[cfg(all(target_arch = "aarch64", target_feature = "fp16"))]
    unsafe {
        let n = src.len();
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        let mut i = 0usize;
        while i + 4 <= n {
            core::arch::asm!(
                "ldr q0, [{sp}]",
                "fcvtn v1.4h, v0.4s",
                "str d1, [{dp}]",
                sp = in(reg) sp.add(i),
                dp = in(reg) dp.add(i),
                out("v0") _,
                out("v1") _,
                options(nostack)
            );
            i += 4;
        }
        while i < n {
            *dp.add(i) = f32_to_f16_bits(*sp.add(i));
            i += 1;
        }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "fp16")))]
    {
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            *d = f32_to_f16_bits(s);
        }
    }
}

#[inline(always)]
fn read_f16_le(ptr: &[u8], offset: usize) -> f32 {
    f16_bits_to_f32(u16::from_le_bytes([ptr[offset], ptr[offset + 1]]))
}

#[inline(always)]
fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Borrowed view over a row-major 2D quantized (or floating-point) matrix.
///
/// Matches GGML's layout where `cols` (`ne[0]`) is the contiguous quantized
/// inner dimension and `rows` (`ne[1]`) is the output feature dimension.
#[derive(Debug, Clone, Copy)]
pub struct QuantMatrix<'a> {
    pub data: &'a [u8],
    pub rows: usize,
    pub cols: usize,
    pub dtype: GgmlType,
}

impl<'a> QuantMatrix<'a> {
    /// Construct a validated matrix view over `data`.
    pub fn new(data: &'a [u8], rows: usize, cols: usize, dtype: GgmlType) -> Self {
        let block_elems = dtype.block_elems();
        assert_eq!(
            cols % block_elems,
            0,
            "cols ({cols}) must be divisible by {} block size ({block_elems})",
            dtype.name()
        );
        let row_bytes = (cols / block_elems) * dtype.block_bytes();
        let expected = rows * row_bytes;
        assert_eq!(
            data.len(),
            expected,
            "data length ({}) does not match expected {} bytes for {rows}x{cols} {}",
            data.len(),
            expected,
            dtype.name()
        );
        Self {
            data,
            rows,
            cols,
            dtype,
        }
    }

    /// Byte stride of a single row.
    #[inline]
    pub fn row_bytes(&self) -> usize {
        (self.cols / self.dtype.block_elems()) * self.dtype.block_bytes()
    }

    /// Raw bytes for `row`.
    #[inline]
    pub fn row_slice(&self, row: usize) -> &'a [u8] {
        let rb = self.row_bytes();
        let start = row * rb;
        &self.data[start..start + rb]
    }

    /// Dequantize an entire row into `dst` (must have length `self.cols`).
    pub fn dequantize_row(&self, row: usize, dst: &mut [f32]) {
        assert_eq!(dst.len(), self.cols);
        let src = self.row_slice(row);
        match self.dtype {
            GgmlType::F32 => {
                for (i, chunk) in src.as_chunks::<4>().0.iter().enumerate() {
                    dst[i] = f32::from_le_bytes(*chunk);
                }
            }
            GgmlType::F16 => {
                for (i, chunk) in src.as_chunks::<2>().0.iter().enumerate() {
                    dst[i] = f16_bits_to_f32(u16::from_le_bytes(*chunk));
                }
            }
            GgmlType::BF16 => {
                for (i, chunk) in src.as_chunks::<2>().0.iter().enumerate() {
                    dst[i] = bf16_bits_to_f32(u16::from_le_bytes(*chunk));
                }
            }
            GgmlType::Q8_0 => {
                for (block, out) in src
                    .as_chunks::<BLOCK_Q8_0_BYTES>()
                    .0
                    .iter()
                    .zip(dst.as_chunks_mut::<BLOCK_Q8_0_ELEMS>().0.iter_mut())
                {
                    let d = f16_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
                    let qs = &block[2..BLOCK_Q8_0_BYTES];
                    for (dst_val, &q) in out.iter_mut().zip(qs.iter()) {
                        *dst_val = d * (q as i8 as f32);
                    }
                }
            }
            GgmlType::Q4_0 => {
                // CRITICAL: GGML Q4_0 uses split-nibble layout (NOT interleaved):
                // low nibbles -> elements 0..15, high nibbles -> elements 16..31.
                for (block, out) in src
                    .as_chunks::<BLOCK_Q4_0_BYTES>()
                    .0
                    .iter()
                    .zip(dst.as_chunks_mut::<BLOCK_Q4_0_ELEMS>().0.iter_mut())
                {
                    let d = f16_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
                    let qs = &block[2..BLOCK_Q4_0_BYTES];
                    for (j, &byte) in qs.iter().enumerate() {
                        out[j] = d * ((byte & 0x0F) as i32 - 8) as f32;
                        out[j + 16] = d * ((byte >> 4) as i32 - 8) as f32;
                    }
                }
            }
            GgmlType::Q5_0 => {
                for (block, out) in src
                    .as_chunks::<BLOCK_Q5_0_BYTES>()
                    .0
                    .iter()
                    .zip(dst.as_chunks_mut::<BLOCK_Q5_0_ELEMS>().0.iter_mut())
                {
                    dequantize_block_q5_0(block, out);
                }
            }
            GgmlType::Q4_K => {
                for (block, out) in src
                    .as_chunks::<BLOCK_Q4_K_BYTES>()
                    .0
                    .iter()
                    .zip(dst.as_chunks_mut::<BLOCK_Q4_K_ELEMS>().0.iter_mut())
                {
                    dequantize_block_q4_k(block, out);
                }
            }
            GgmlType::Q5_K => {
                for (block, out) in src
                    .as_chunks::<BLOCK_Q5_K_BYTES>()
                    .0
                    .iter()
                    .zip(dst.as_chunks_mut::<BLOCK_Q5_K_ELEMS>().0.iter_mut())
                {
                    dequantize_block_q5_k(block, out);
                }
            }
            GgmlType::Q6_K => {
                for (block, out) in src
                    .as_chunks::<BLOCK_Q6_K_BYTES>()
                    .0
                    .iter()
                    .zip(dst.as_chunks_mut::<BLOCK_Q6_K_ELEMS>().0.iter_mut())
                {
                    dequantize_block_q6_k(block, out);
                }
            }
        }
    }
}

/// Dequantize one 32-element GGML `Q5_0` block (22 bytes) into `out`.
#[inline]
fn dequantize_block_q5_0(block: &[u8], out: &mut [f32]) {
    let d = f16_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let qh = u32::from_le_bytes([block[2], block[3], block[4], block[5]]);
    let qs = &block[6..BLOCK_Q5_0_BYTES];
    for (j, &byte) in qs.iter().enumerate() {
        let xh_0 = ((qh >> j) << 4) & 0x10;
        let xh_1 = (qh >> (j + 12)) & 0x10;
        let x0 = (((byte & 0x0F) as u32 | xh_0) as i32) - 16;
        let x1 = (((byte >> 4) as u32 | xh_1) as i32) - 16;
        out[j] = d * (x0 as f32);
        out[j + 16] = d * (x1 as f32);
    }
}

/// Extract 6-bit `(scale, min)` pair for sub-block `j` (`0..8`) in a GGML `Q4_K`/`Q5_K` block.
#[inline]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// Dequantize one 256-element GGML `Q4_K` super-block (144 bytes) into `out`.
#[inline]
fn dequantize_block_q4_k(block: &[u8], out: &mut [f32]) {
    let d = f16_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let dmin = f16_bits_to_f32(u16::from_le_bytes([block[2], block[3]]));
    let scales = &block[4..16];
    let qs = &block[16..144];

    for c in 0..4 {
        let is = c * 2;
        let (sc1, m1) = get_scale_min_k4(is, scales);
        let (sc2, m2) = get_scale_min_k4(is + 1, scales);
        let d1 = d * (sc1 as f32);
        let min1 = dmin * (m1 as f32);
        let d2 = d * (sc2 as f32);
        let min2 = dmin * (m2 as f32);

        let q_chunk = &qs[c * 32..(c + 1) * 32];
        let y_base = c * 64;
        for (l, &byte) in q_chunk.iter().enumerate() {
            out[y_base + l] = d1 * ((byte & 0x0F) as f32) - min1;
            out[y_base + 32 + l] = d2 * ((byte >> 4) as f32) - min2;
        }
    }
}

/// Dequantize one 256-element GGML `Q5_K` super-block (176 bytes) into `out`.
#[inline]
fn dequantize_block_q5_k(block: &[u8], out: &mut [f32]) {
    let d = f16_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let dmin = f16_bits_to_f32(u16::from_le_bytes([block[2], block[3]]));
    let scales = &block[4..16];
    let qh = &block[16..48];
    let qs = &block[48..176];

    for c in 0..4 {
        let is = c * 2;
        let (sc1, m1) = get_scale_min_k4(is, scales);
        let (sc2, m2) = get_scale_min_k4(is + 1, scales);
        let d1 = d * (sc1 as f32);
        let min1 = dmin * (m1 as f32);
        let d2 = d * (sc2 as f32);
        let min2 = dmin * (m2 as f32);

        let u1 = 1u8 << (c * 2);
        let u2 = 2u8 << (c * 2);
        let q_chunk = &qs[c * 32..(c + 1) * 32];
        let y_base = c * 64;
        for l in 0..32 {
            let byte = q_chunk[l];
            let hb = qh[l];
            let q1 = (byte & 0x0F) + if (hb & u1) != 0 { 16 } else { 0 };
            let q2 = (byte >> 4) + if (hb & u2) != 0 { 16 } else { 0 };
            out[y_base + l] = d1 * (q1 as f32) - min1;
            out[y_base + 32 + l] = d2 * (q2 as f32) - min2;
        }
    }
}

/// Dequantize one 256-element GGML `Q6_K` super-block (210 bytes) into `out`.
#[inline]
fn dequantize_block_q6_k(block: &[u8], out: &mut [f32]) {
    let ql = &block[0..128];
    let qh = &block[128..192];
    let scales = &block[192..208];
    let d = f16_bits_to_f32(u16::from_le_bytes([block[208], block[209]]));

    for h in 0..2 {
        let n = h * 128;
        let ql_off = h * 64;
        let qh_off = h * 32;
        let sc_off = h * 8;
        for l in 0..32 {
            let is = l / 16;
            let qh_val = qh[qh_off + l];
            let ql0 = ql[ql_off + l];
            let ql1 = ql[ql_off + l + 32];

            let q1 = (((ql0 & 0x0F) | ((qh_val & 3) << 4)) as i32) - 32;
            let q2 = (((ql1 & 0x0F) | (((qh_val >> 2) & 3) << 4)) as i32) - 32;
            let q3 = (((ql0 >> 4) | (((qh_val >> 4) & 3) << 4)) as i32) - 32;
            let q4 = (((ql1 >> 4) | (((qh_val >> 6) & 3) << 4)) as i32) - 32;

            out[n + l] = d * (scales[sc_off + is] as i8 as f32) * (q1 as f32);
            out[n + l + 32] = d * (scales[sc_off + is + 2] as i8 as f32) * (q2 as f32);
            out[n + l + 64] = d * (scales[sc_off + is + 4] as i8 as f32) * (q3 as f32);
            out[n + l + 96] = d * (scales[sc_off + is + 6] as i8 as f32) * (q4 as f32);
        }
    }
}

/// Pre-quantized `Q8_0` activation batch stored in Structure-of-Arrays layout
/// so 4 consecutive block scales (and block sums for `Q4_K`) load in a single `vld1q_f32`.
#[derive(Debug, Clone, Default)]
pub struct QuantizedActBatch {
    pub batch: usize,
    pub cols: usize,
    pub n_blocks: usize,
    /// Contiguous `[batch][cols]` signed int8 quantized activations (32 bytes per block).
    pub qs: Vec<i8>,
    /// Contiguous `[batch][n_blocks]` per-block `f32` scales.
    pub scales: Vec<f32>,
    /// Contiguous `[batch][n_blocks]` per-block scaled sums `d * sum(qs[0..32])` for `Q4_K` mins.
    pub bsums: Vec<f32>,
}

impl QuantizedActBatch {
    pub fn new() -> Self {
        Self::default()
    }

    /// Quantize `inputs` (`[batch][cols]`, `cols % 32 == 0`) into reusable `Q8_0` buffers.
    pub fn quantize_from(&mut self, inputs: &[&[f32]]) {
        let batch = inputs.len();
        if batch == 0 {
            self.batch = 0;
            self.cols = 0;
            self.n_blocks = 0;
            return;
        }
        let cols = inputs[0].len();
        assert!(
            cols.is_multiple_of(BLOCK_Q8_0_ELEMS),
            "activation cols ({cols}) must be divisible by 32"
        );
        let n_blocks = cols / BLOCK_Q8_0_ELEMS;

        let total_qs = batch * cols;
        let total_sc = batch * n_blocks;
        if self.qs.len() < total_qs {
            self.qs.resize(total_qs, 0);
        }
        if self.scales.len() < total_sc {
            self.scales.resize(total_sc, 0.0);
        }
        if self.bsums.len() < total_sc {
            self.bsums.resize(total_sc, 0.0);
        }
        self.batch = batch;
        self.cols = cols;
        self.n_blocks = n_blocks;

        for (b, &inp) in inputs.iter().enumerate() {
            assert_eq!(inp.len(), cols, "input[{b}] len mismatch");
            let qs_dst = &mut self.qs[b * cols..(b + 1) * cols];
            let sc_dst = &mut self.scales[b * n_blocks..(b + 1) * n_blocks];
            let bs_dst = &mut self.bsums[b * n_blocks..(b + 1) * n_blocks];
            quantize_row_q8_0(inp, qs_dst, sc_dst, bs_dst);
        }
    }

    #[inline]
    fn qs_ptr(&self, b: usize) -> *const i8 {
        // SAFETY: `b < self.batch` is guaranteed by callers.
        unsafe { self.qs.as_ptr().add(b * self.cols) }
    }

    #[inline]
    fn sc_ptr(&self, b: usize) -> *const f32 {
        // SAFETY: `b < self.batch` is guaranteed by callers.
        unsafe { self.scales.as_ptr().add(b * self.n_blocks) }
    }

    #[inline]
    fn bsum_ptr(&self, b: usize) -> *const f32 {
        // SAFETY: `b < self.batch` is guaranteed by callers.
        unsafe { self.bsums.as_ptr().add(b * self.n_blocks) }
    }
}

#[inline]
fn quantize_row_q8_0(src: &[f32], qs_dst: &mut [i8], sc_dst: &mut [f32], bs_dst: &mut [f32]) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        for (blk, chunk) in src.as_chunks::<BLOCK_Q8_0_ELEMS>().0.iter().enumerate() {
            let p = chunk.as_ptr();
            let v0 = vld1q_f32(p);
            let v1 = vld1q_f32(p.add(4));
            let v2 = vld1q_f32(p.add(8));
            let v3 = vld1q_f32(p.add(12));
            let v4 = vld1q_f32(p.add(16));
            let v5 = vld1q_f32(p.add(20));
            let v6 = vld1q_f32(p.add(24));
            let v7 = vld1q_f32(p.add(28));

            let m01 = vmaxq_f32(vabsq_f32(v0), vabsq_f32(v1));
            let m23 = vmaxq_f32(vabsq_f32(v2), vabsq_f32(v3));
            let m45 = vmaxq_f32(vabsq_f32(v4), vabsq_f32(v5));
            let m67 = vmaxq_f32(vabsq_f32(v6), vabsq_f32(v7));
            let m03 = vmaxq_f32(m01, m23);
            let m47 = vmaxq_f32(m45, m67);
            let amax = vmaxvq_f32(vmaxq_f32(m03, m47));

            let d = amax / 127.0;
            let inv_d = if amax > 0.0 { 127.0 / amax } else { 0.0 };
            sc_dst[blk] = d;

            let q0 = vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v0, inv_d)));
            let q1 = vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v1, inv_d)));
            let q2 = vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v2, inv_d)));
            let q3 = vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v3, inv_d)));
            let q4 = vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v4, inv_d)));
            let q5 = vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v5, inv_d)));
            let q6 = vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v6, inv_d)));
            let q7 = vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v7, inv_d)));

            let q_lo = vcombine_s8(
                vqmovn_s16(vcombine_s16(q0, q1)),
                vqmovn_s16(vcombine_s16(q2, q3)),
            );
            let q_hi = vcombine_s8(
                vqmovn_s16(vcombine_s16(q4, q5)),
                vqmovn_s16(vcombine_s16(q6, q7)),
            );

            let qp = qs_dst.as_mut_ptr().add(blk * BLOCK_Q8_0_ELEMS);
            vst1q_s8(qp, q_lo);
            vst1q_s8(qp.add(16), q_hi);

            let sum_i = (vaddlvq_s8(q_lo) as i32) + (vaddlvq_s8(q_hi) as i32);
            bs_dst[blk] = d * (sum_i as f32);
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for (blk, chunk) in src.as_chunks::<BLOCK_Q8_0_ELEMS>().0.iter().enumerate() {
            let mut amax = 0.0f32;
            for &x in chunk {
                let a = x.abs();
                if a > amax {
                    amax = a;
                }
            }
            let d = amax / 127.0;
            let inv_d = if amax > 0.0 { 127.0 / amax } else { 0.0 };
            sc_dst[blk] = d;
            let base = blk * BLOCK_Q8_0_ELEMS;
            let mut sum_i = 0i32;
            for (j, &x) in chunk.iter().enumerate() {
                let q = (x * inv_d).round_ties_even().clamp(-127.0, 127.0) as i8;
                qs_dst[base + j] = q;
                sum_i += q as i32;
            }
            bs_dst[blk] = d * (sum_i as f32);
        }
    }
}

/// Audited wrapper allowing disjoint row writes across Rayon threads.
///
/// Safety invariant: callers must guarantee that each Rayon task writes exclusively
/// to its assigned disjoint `[r_start..r_end)` index range in every output buffer.
struct SendMutPtrs(Vec<*mut f32>);
unsafe impl Sync for SendMutPtrs {}

/// Audited wrapper allowing immutable pointer sharing across Rayon threads.
struct SendConstPtrs<T>(Vec<*const T>);
unsafe impl<T> Sync for SendConstPtrs<T> {}

fn validate_matmul(weights: &QuantMatrix<'_>, inputs: &[&[f32]], outputs: &mut [&mut [f32]]) {
    assert_eq!(
        inputs.len(),
        outputs.len(),
        "batch size mismatch: {} inputs vs {} outputs",
        inputs.len(),
        outputs.len()
    );
    for (i, inp) in inputs.iter().enumerate() {
        assert_eq!(
            inp.len(),
            weights.cols,
            "input[{i}] len ({}) != weight cols ({})",
            inp.len(),
            weights.cols
        );
    }
    for (i, out) in outputs.iter().enumerate() {
        assert_eq!(
            out.len(),
            weights.rows,
            "output[{i}] len ({}) != weight rows ({})",
            out.len(),
            weights.rows
        );
    }
}

#[inline]
fn should_parallelize(rows: usize, cols: usize, batch: usize) -> bool {
    rows >= PARALLEL_MIN_ROWS && rows.saturating_mul(cols).saturating_mul(batch) >= PARALLEL_MIN_WORK
}

/// Execute `f` with a stack-allocated accumulator slice when `batch <= STACK_BATCH_CAP`.
#[inline]
fn with_acc_buf(batch: usize, mut f: impl FnMut(&mut [f32])) {
    if batch <= STACK_BATCH_CAP {
        let mut stack = [0.0f32; STACK_BATCH_CAP];
        f(&mut stack[..batch]);
    } else {
        let mut heap = vec![0.0f32; batch];
        f(&mut heap);
    }
}

/// Scalar reference batched matrix multiplication (`outputs[b][r] = dot(weights[r], inputs[b])`).
pub fn matmul_scalar(weights: &QuantMatrix<'_>, inputs: &[&[f32]], outputs: &mut [&mut [f32]]) {
    validate_matmul(weights, inputs, outputs);
    let batch = inputs.len();
    if batch == 0 || weights.rows == 0 {
        return;
    }

    if should_parallelize(weights.rows, weights.cols, batch) {
        let out_ptrs = SendMutPtrs(outputs.iter_mut().map(|o| o.as_mut_ptr()).collect());
        let num_chunks = weights.rows.div_ceil(PARALLEL_ROW_CHUNK);
        (0..num_chunks).into_par_iter().for_each(|chunk_idx| {
            let r_start = chunk_idx * PARALLEL_ROW_CHUNK;
            let r_end = (r_start + PARALLEL_ROW_CHUNK).min(weights.rows);
            let ptrs = &out_ptrs;
            with_acc_buf(batch, |acc| {
                for r in r_start..r_end {
                    dot_row_scalar(weights.row_slice(r), weights.dtype, inputs, acc);
                    for (b, &val) in acc.iter().enumerate() {
                        // SAFETY: `chunk_idx` owns the disjoint `[r_start..r_end)` slice in every output buffer.
                        unsafe {
                            *ptrs.0[b].add(r) = val;
                        }
                    }
                }
            });
        });
    } else {
        with_acc_buf(batch, |acc| {
            for r in 0..weights.rows {
                dot_row_scalar(weights.row_slice(r), weights.dtype, inputs, acc);
                for (out, &val) in outputs.iter_mut().zip(acc.iter()) {
                    out[r] = val;
                }
            }
        });
    }
}

fn dot_row_scalar(row: &[u8], dtype: GgmlType, inputs: &[&[f32]], acc: &mut [f32]) {
    acc.fill(0.0);
    match dtype {
        GgmlType::F32 => {
            for (k, chunk) in row.as_chunks::<4>().0.iter().enumerate() {
                let w = f32::from_le_bytes(*chunk);
                for (b, inp) in inputs.iter().enumerate() {
                    acc[b] += w * inp[k];
                }
            }
        }
        GgmlType::F16 => {
            for (k, chunk) in row.as_chunks::<2>().0.iter().enumerate() {
                let w = f16_bits_to_f32(u16::from_le_bytes(*chunk));
                for (b, inp) in inputs.iter().enumerate() {
                    acc[b] += w * inp[k];
                }
            }
        }
        GgmlType::BF16 => {
            for (k, chunk) in row.as_chunks::<2>().0.iter().enumerate() {
                let w = bf16_bits_to_f32(u16::from_le_bytes(*chunk));
                for (b, inp) in inputs.iter().enumerate() {
                    acc[b] += w * inp[k];
                }
            }
        }
        GgmlType::Q8_0 => {
            for (blk_idx, block) in row.as_chunks::<BLOCK_Q8_0_BYTES>().0.iter().enumerate() {
                let d = read_f16_le(block, 0);
                let base = blk_idx * BLOCK_Q8_0_ELEMS;
                let qs = &block[2..BLOCK_Q8_0_BYTES];
                for (j, &q) in qs.iter().enumerate() {
                    let w = d * (q as i8 as f32);
                    let k = base + j;
                    for (b, inp) in inputs.iter().enumerate() {
                        acc[b] += w * inp[k];
                    }
                }
            }
        }
        GgmlType::Q4_0 => {
            for (blk_idx, block) in row.as_chunks::<BLOCK_Q4_0_BYTES>().0.iter().enumerate() {
                let d = read_f16_le(block, 0);
                let base = blk_idx * BLOCK_Q4_0_ELEMS;
                let qs = &block[2..BLOCK_Q4_0_BYTES];
                // Low nibbles -> 0..15, high nibbles -> 16..31.
                for (j, &byte) in qs.iter().enumerate() {
                    let w_lo = d * ((byte & 0x0F) as i32 - 8) as f32;
                    let w_hi = d * ((byte >> 4) as i32 - 8) as f32;
                    let k_lo = base + j;
                    let k_hi = base + j + 16;
                    for (b, inp) in inputs.iter().enumerate() {
                        acc[b] += w_lo * inp[k_lo] + w_hi * inp[k_hi];
                    }
                }
            }
        }
        GgmlType::Q5_0 => {
            let mut buf = [0.0f32; BLOCK_Q5_0_ELEMS];
            for (blk_idx, block) in row.as_chunks::<BLOCK_Q5_0_BYTES>().0.iter().enumerate() {
                dequantize_block_q5_0(block, &mut buf);
                let base = blk_idx * BLOCK_Q5_0_ELEMS;
                for (j, &w) in buf.iter().enumerate() {
                    let k = base + j;
                    for (b, inp) in inputs.iter().enumerate() {
                        acc[b] += w * inp[k];
                    }
                }
            }
        }
        GgmlType::Q4_K => {
            let mut buf = [0.0f32; BLOCK_Q4_K_ELEMS];
            for (blk_idx, block) in row.as_chunks::<BLOCK_Q4_K_BYTES>().0.iter().enumerate() {
                dequantize_block_q4_k(block, &mut buf);
                let base = blk_idx * BLOCK_Q4_K_ELEMS;
                for (j, &w) in buf.iter().enumerate() {
                    let k = base + j;
                    for (b, inp) in inputs.iter().enumerate() {
                        acc[b] += w * inp[k];
                    }
                }
            }
        }
        GgmlType::Q5_K => {
            let mut buf = [0.0f32; BLOCK_Q5_K_ELEMS];
            for (blk_idx, block) in row.as_chunks::<BLOCK_Q5_K_BYTES>().0.iter().enumerate() {
                dequantize_block_q5_k(block, &mut buf);
                let base = blk_idx * BLOCK_Q5_K_ELEMS;
                for (j, &w) in buf.iter().enumerate() {
                    let k = base + j;
                    for (b, inp) in inputs.iter().enumerate() {
                        acc[b] += w * inp[k];
                    }
                }
            }
        }
        GgmlType::Q6_K => {
            let mut buf = [0.0f32; BLOCK_Q6_K_ELEMS];
            for (blk_idx, block) in row.as_chunks::<BLOCK_Q6_K_BYTES>().0.iter().enumerate() {
                dequantize_block_q6_k(block, &mut buf);
                let base = blk_idx * BLOCK_Q6_K_ELEMS;
                for (j, &w) in buf.iter().enumerate() {
                    let k = base + j;
                    for (b, inp) in inputs.iter().enumerate() {
                        acc[b] += w * inp[k];
                    }
                }
            }
        }
    }
}

/// ARM NEON weight-stationary FP32-FMA batched matrix multiplication.
///
/// Guarantees **0-ULP batch invariance** across batch sizes.
#[cfg(target_arch = "aarch64")]
pub fn matmul_neon(weights: &QuantMatrix<'_>, inputs: &[&[f32]], outputs: &mut [&mut [f32]]) {
    validate_matmul(weights, inputs, outputs);
    let batch = inputs.len();
    if batch == 0 || weights.rows == 0 {
        return;
    }

    let in_ptrs = SendConstPtrs(inputs.iter().map(|s| s.as_ptr()).collect());

    if should_parallelize(weights.rows, weights.cols, batch) {
        let out_ptrs = SendMutPtrs(outputs.iter_mut().map(|o| o.as_mut_ptr()).collect());
        let num_chunks = weights.rows.div_ceil(PARALLEL_ROW_CHUNK);
        (0..num_chunks).into_par_iter().for_each(|chunk_idx| {
            let r_start = chunk_idx * PARALLEL_ROW_CHUNK;
            let r_end = (r_start + PARALLEL_ROW_CHUNK).min(weights.rows);
            let inp = &in_ptrs;
            let outp = &out_ptrs;
            with_acc_buf(batch, |acc| {
                for r in r_start..r_end {
                    // SAFETY: pointers are valid for `weights.cols`, rows `[r_start..r_end)` are disjoint.
                    unsafe {
                        dot_row_neon_tiled(
                            weights.row_slice(r),
                            weights.cols,
                            weights.dtype,
                            &inp.0,
                            acc,
                        );
                        for (b, &val) in acc.iter().enumerate() {
                            *outp.0[b].add(r) = val;
                        }
                    }
                }
            });
        });
    } else {
        with_acc_buf(batch, |acc| {
            for r in 0..weights.rows {
                // SAFETY: input pointers are valid for `weights.cols`.
                unsafe {
                    dot_row_neon_tiled(
                        weights.row_slice(r),
                        weights.cols,
                        weights.dtype,
                        &in_ptrs.0,
                        acc,
                    );
                }
                for (out, &val) in outputs.iter_mut().zip(acc.iter()) {
                    out[r] = val;
                }
            }
        });
    }
}

/// Returns `true` if `sdot` (`FEAT_DotProd`) is available and supports `dtype`/`cols`.
#[cfg(target_arch = "aarch64")]
#[inline]
fn can_use_sdot(dtype: GgmlType, cols: usize) -> bool {
    let aligned = match dtype {
        GgmlType::Q4_0 | GgmlType::Q8_0 => cols.is_multiple_of(BLOCK_Q8_0_ELEMS),
        GgmlType::Q4_K | GgmlType::Q6_K => cols.is_multiple_of(BLOCK_Q4_K_ELEMS),
        _ => false,
    };
    aligned && std::arch::is_aarch64_feature_detected!("dotprod")
}

/// ARMv8.2 `SDOT` (`vdotq_s32`) batched matrix multiplication with online `Q8_0` activation
/// quantization. Supports `Q4_0`, `Q8_0`, `Q4_K`, and `Q6_K`; falls back to `matmul_neon` otherwise.
///
/// Guarantees **0-ULP batch invariance** across batch sizes.
#[cfg(target_arch = "aarch64")]
pub fn matmul_neon_sdot(weights: &QuantMatrix<'_>, inputs: &[&[f32]], outputs: &mut [&mut [f32]]) {
    if !can_use_sdot(weights.dtype, weights.cols) {
        matmul_neon(weights, inputs, outputs);
        return;
    }
    validate_matmul(weights, inputs, outputs);
    if inputs.is_empty() || weights.rows == 0 {
        return;
    }
    let mut acts = QuantizedActBatch::new();
    acts.quantize_from(inputs);
    matmul_with_q8_acts(weights, &acts, inputs, outputs);
}

/// Batched matrix multiplication reusing a pre-quantized `QuantizedActBatch`.
pub fn matmul_with_q8_acts(
    weights: &QuantMatrix<'_>,
    acts: &QuantizedActBatch,
    raw_inputs: &[&[f32]],
    outputs: &mut [&mut [f32]],
) {
    validate_matmul(weights, raw_inputs, outputs);
    let batch = raw_inputs.len();
    if batch == 0 || weights.rows == 0 {
        return;
    }

    #[cfg(target_arch = "aarch64")]
    {
        if can_use_sdot(weights.dtype, weights.cols) {
            assert_eq!(acts.batch, batch);
            assert_eq!(acts.cols, weights.cols);
            let qs_ptrs = SendConstPtrs((0..batch).map(|b| acts.qs_ptr(b)).collect());
            let sc_ptrs = SendConstPtrs((0..batch).map(|b| acts.sc_ptr(b)).collect());
            let bs_ptrs = SendConstPtrs((0..batch).map(|b| acts.bsum_ptr(b)).collect());
            let n_blocks = acts.n_blocks;

            if should_parallelize(weights.rows, weights.cols, batch) {
                let out_ptrs = SendMutPtrs(outputs.iter_mut().map(|o| o.as_mut_ptr()).collect());
                let num_chunks = weights.rows.div_ceil(PARALLEL_ROW_CHUNK);
                (0..num_chunks).into_par_iter().for_each(|chunk_idx| {
                    let r_start = chunk_idx * PARALLEL_ROW_CHUNK;
                    let r_end = (r_start + PARALLEL_ROW_CHUNK).min(weights.rows);
                    let qp = &qs_ptrs;
                    let sp = &sc_ptrs;
                    let bp = &bs_ptrs;
                    let outp = &out_ptrs;
                    with_acc_buf(batch, |acc| {
                        for r in r_start..r_end {
                            // SAFETY: `dotprod` verified above; rows `[r_start..r_end)` are disjoint.
                            unsafe {
                                dot_row_sdot_tiled(
                                    weights.row_slice(r),
                                    weights.dtype,
                                    &qp.0,
                                    &sp.0,
                                    &bp.0,
                                    n_blocks,
                                    acc,
                                );
                                for (b, &val) in acc.iter().enumerate() {
                                    *outp.0[b].add(r) = val;
                                }
                            }
                        }
                    });
                });
            } else {
                with_acc_buf(batch, |acc| {
                    for r in 0..weights.rows {
                        // SAFETY: `dotprod` verified above.
                        unsafe {
                            dot_row_sdot_tiled(
                                weights.row_slice(r),
                                weights.dtype,
                                &qs_ptrs.0,
                                &sc_ptrs.0,
                                &bs_ptrs.0,
                                n_blocks,
                                acc,
                            );
                        }
                        for (out, &val) in outputs.iter_mut().zip(acc.iter()) {
                            out[r] = val;
                        }
                    }
                });
            }
            return;
        }
        matmul_neon(weights, raw_inputs, outputs);
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = acts;
        matmul_scalar(weights, raw_inputs, outputs);
    }
}

/// Fused Q/K/V projection over a single Rayon parallel dispatch (saves 2 barriers/layer).
/// Supports mixed quant types across Q/K/V (e.g., `Q4_K` for Q/K and `Q6_K`/`Q5_0` for V).
/// Optional biases (`bq`, `bk`, `bv`) are added immediately before storing each output element.
#[allow(clippy::too_many_arguments)]
pub fn batched_matmul_qkv(
    wq: &QuantMatrix<'_>,
    wk: &QuantMatrix<'_>,
    wv: &QuantMatrix<'_>,
    bq: Option<&[f32]>,
    bk: Option<&[f32]>,
    bv: Option<&[f32]>,
    acts: &QuantizedActBatch,
    raw_inputs: &[&[f32]],
    out_q: &mut [&mut [f32]],
    out_k: &mut [&mut [f32]],
    out_v: &mut [&mut [f32]],
) {
    let batch = raw_inputs.len();
    if batch == 0 {
        return;
    }
    let q_rows = wq.rows;
    let k_rows = wk.rows;
    let v_rows = wv.rows;
    let total_rows = q_rows + k_rows + v_rows;
    let cols = wq.cols;

    #[cfg(target_arch = "aarch64")]
    let (sdot_q, sdot_k, sdot_v) = (
        can_use_sdot(wq.dtype, cols),
        can_use_sdot(wk.dtype, cols),
        can_use_sdot(wv.dtype, cols),
    );
    #[cfg(target_arch = "aarch64")]
    let any_sdot = sdot_q || sdot_k || sdot_v;
    #[cfg(not(target_arch = "aarch64"))]
    let _ = acts;

    let raw_ptrs = SendConstPtrs(raw_inputs.iter().map(|s| s.as_ptr()).collect());
    let q_ptrs = SendMutPtrs(out_q.iter_mut().map(|o| o.as_mut_ptr()).collect());
    let k_ptrs = SendMutPtrs(out_k.iter_mut().map(|o| o.as_mut_ptr()).collect());
    let v_ptrs = SendMutPtrs(out_v.iter_mut().map(|o| o.as_mut_ptr()).collect());

    #[cfg(target_arch = "aarch64")]
    let qs_ptrs = SendConstPtrs(if any_sdot {
        (0..batch).map(|b| acts.qs_ptr(b)).collect()
    } else {
        Vec::new()
    });
    #[cfg(target_arch = "aarch64")]
    let sc_ptrs = SendConstPtrs(if any_sdot {
        (0..batch).map(|b| acts.sc_ptr(b)).collect()
    } else {
        Vec::new()
    });
    #[cfg(target_arch = "aarch64")]
    let bs_ptrs = SendConstPtrs(if any_sdot {
        (0..batch).map(|b| acts.bsum_ptr(b)).collect()
    } else {
        Vec::new()
    });
    #[cfg(target_arch = "aarch64")]
    let n_blocks = acts.n_blocks;

    let num_chunks = total_rows.div_ceil(PARALLEL_ROW_CHUNK);
    (0..num_chunks).into_par_iter().for_each(|chunk_idx| {
        let r_start = chunk_idx * PARALLEL_ROW_CHUNK;
        let r_end = (r_start + PARALLEL_ROW_CHUNK).min(total_rows);
        let rp = &raw_ptrs;
        let qp_out = &q_ptrs;
        let kp_out = &k_ptrs;
        let vp_out = &v_ptrs;
        #[cfg(target_arch = "aarch64")]
        let (qsp, scp, bsp) = (&qs_ptrs, &sc_ptrs, &bs_ptrs);

        with_acc_buf(batch, |acc| {
            for r in r_start..r_end {
                let (row_bytes, dtype, target_ptrs, local_r, bias_val, _use_sdot) = if r < q_rows {
                    (
                        wq.row_slice(r),
                        wq.dtype,
                        &qp_out.0,
                        r,
                        bq.map_or(0.0, |b| b[r]),
                        {
                            #[cfg(target_arch = "aarch64")]
                            {
                                sdot_q
                            }
                            #[cfg(not(target_arch = "aarch64"))]
                            {
                                false
                            }
                        },
                    )
                } else if r < q_rows + k_rows {
                    let lr = r - q_rows;
                    (
                        wk.row_slice(lr),
                        wk.dtype,
                        &kp_out.0,
                        lr,
                        bk.map_or(0.0, |b| b[lr]),
                        {
                            #[cfg(target_arch = "aarch64")]
                            {
                                sdot_k
                            }
                            #[cfg(not(target_arch = "aarch64"))]
                            {
                                false
                            }
                        },
                    )
                } else {
                    let lr = r - q_rows - k_rows;
                    (
                        wv.row_slice(lr),
                        wv.dtype,
                        &vp_out.0,
                        lr,
                        bv.map_or(0.0, |b| b[lr]),
                        {
                            #[cfg(target_arch = "aarch64")]
                            {
                                sdot_v
                            }
                            #[cfg(not(target_arch = "aarch64"))]
                            {
                                false
                            }
                        },
                    )
                };

                #[cfg(target_arch = "aarch64")]
                // SAFETY: pointers are valid for `cols` and each `r` writes a unique output slot.
                unsafe {
                    if _use_sdot {
                        dot_row_sdot_tiled(
                            row_bytes, dtype, &qsp.0, &scp.0, &bsp.0, n_blocks, acc,
                        );
                    } else {
                        dot_row_neon_tiled(row_bytes, cols, dtype, &rp.0, acc);
                    }
                    for (b, &val) in acc.iter().enumerate() {
                        *target_ptrs[b].add(local_r) = val + bias_val;
                    }
                }

                #[cfg(not(target_arch = "aarch64"))]
                {
                    let _ = (cols, rp, _use_sdot);
                    dot_row_scalar(row_bytes, dtype, raw_inputs, acc);
                    for (b, &val) in acc.iter().enumerate() {
                        // SAFETY: each `r` writes a unique output slot.
                        unsafe {
                            *target_ptrs[b].add(local_r) = val + bias_val;
                        }
                    }
                }
            }
        });
    });
}

/// Fused SwiGLU MLP gate+up projection: `out[b][r] = silu(dot(w_gate[r], x[b])) * dot(w_up[r], x[b])`.
/// Supports mixed quant types between `w_gate` and `w_up` in a single Rayon dispatch.
pub fn batched_matmul_swiglu(
    w_gate: &QuantMatrix<'_>,
    w_up: &QuantMatrix<'_>,
    acts: &QuantizedActBatch,
    raw_inputs: &[&[f32]],
    out_swiglu: &mut [&mut [f32]],
) {
    let batch = raw_inputs.len();
    if batch == 0 || w_gate.rows == 0 {
        return;
    }
    debug_assert_eq!(w_gate.rows, w_up.rows);
    debug_assert_eq!(w_gate.cols, w_up.cols);
    let rows = w_gate.rows;
    let cols = w_gate.cols;

    #[cfg(target_arch = "aarch64")]
    let (sdot_g, sdot_u) = (can_use_sdot(w_gate.dtype, cols), can_use_sdot(w_up.dtype, cols));
    #[cfg(target_arch = "aarch64")]
    let any_sdot = sdot_g || sdot_u;
    #[cfg(not(target_arch = "aarch64"))]
    let _ = acts;

    let raw_ptrs = SendConstPtrs(raw_inputs.iter().map(|s| s.as_ptr()).collect());
    let out_ptrs = SendMutPtrs(out_swiglu.iter_mut().map(|o| o.as_mut_ptr()).collect());

    #[cfg(target_arch = "aarch64")]
    let qs_ptrs = SendConstPtrs(if any_sdot {
        (0..batch).map(|b| acts.qs_ptr(b)).collect()
    } else {
        Vec::new()
    });
    #[cfg(target_arch = "aarch64")]
    let sc_ptrs = SendConstPtrs(if any_sdot {
        (0..batch).map(|b| acts.sc_ptr(b)).collect()
    } else {
        Vec::new()
    });
    #[cfg(target_arch = "aarch64")]
    let bs_ptrs = SendConstPtrs(if any_sdot {
        (0..batch).map(|b| acts.bsum_ptr(b)).collect()
    } else {
        Vec::new()
    });
    #[cfg(target_arch = "aarch64")]
    let n_blocks = acts.n_blocks;

    let num_chunks = rows.div_ceil(PARALLEL_ROW_CHUNK);
    (0..num_chunks).into_par_iter().for_each(|chunk_idx| {
        let r_start = chunk_idx * PARALLEL_ROW_CHUNK;
        let r_end = (r_start + PARALLEL_ROW_CHUNK).min(rows);
        let rp = &raw_ptrs;
        let outp = &out_ptrs;
        #[cfg(target_arch = "aarch64")]
        let (qsp, scp, bsp) = (&qs_ptrs, &sc_ptrs, &bs_ptrs);

        with_acc_buf(batch, |gate_acc| {
            with_acc_buf(batch, |up_acc| {
                for r in r_start..r_end {
                    #[cfg(target_arch = "aarch64")]
                    // SAFETY: pointers are valid for `cols` and rows `[r_start..r_end)` are disjoint.
                    unsafe {
                        if sdot_g {
                            dot_row_sdot_tiled(
                                w_gate.row_slice(r),
                                w_gate.dtype,
                                &qsp.0,
                                &scp.0,
                                &bsp.0,
                                n_blocks,
                                gate_acc,
                            );
                        } else {
                            dot_row_neon_tiled(
                                w_gate.row_slice(r),
                                cols,
                                w_gate.dtype,
                                &rp.0,
                                gate_acc,
                            );
                        }
                        if sdot_u {
                            dot_row_sdot_tiled(
                                w_up.row_slice(r),
                                w_up.dtype,
                                &qsp.0,
                                &scp.0,
                                &bsp.0,
                                n_blocks,
                                up_acc,
                            );
                        } else {
                            dot_row_neon_tiled(
                                w_up.row_slice(r),
                                cols,
                                w_up.dtype,
                                &rp.0,
                                up_acc,
                            );
                        }
                        for b in 0..batch {
                            let g = gate_acc[b];
                            let u = up_acc[b];
                            *outp.0[b].add(r) = (g / (1.0 + (-g).exp())) * u;
                        }
                    }

                    #[cfg(not(target_arch = "aarch64"))]
                    {
                        let _ = (cols, rp);
                        dot_row_scalar(w_gate.row_slice(r), w_gate.dtype, raw_inputs, gate_acc);
                        dot_row_scalar(w_up.row_slice(r), w_up.dtype, raw_inputs, up_acc);
                        for b in 0..batch {
                            let g = gate_acc[b];
                            let u = up_acc[b];
                            // SAFETY: rows `[r_start..r_end)` are disjoint.
                            unsafe {
                                *outp.0[b].add(r) = (g / (1.0 + (-g).exp())) * u;
                            }
                        }
                    }
                }
            });
        });
    });
}

/// Fused GeGLU (tanh-approximated GELU) MLP gate+up projection used by Gemma 1/2/3:
/// `out[b][r] = gelu_tanh(dot(w_gate[r], x[b])) * dot(w_up[r], x[b])`.
pub fn batched_matmul_geglu(
    w_gate: &QuantMatrix<'_>,
    w_up: &QuantMatrix<'_>,
    acts: &QuantizedActBatch,
    raw_inputs: &[&[f32]],
    out_geglu: &mut [&mut [f32]],
) {
    let batch = raw_inputs.len();
    if batch == 0 || w_gate.rows == 0 {
        return;
    }
    debug_assert_eq!(w_gate.rows, w_up.rows);
    debug_assert_eq!(w_gate.cols, w_up.cols);
    let rows = w_gate.rows;
    let cols = w_gate.cols;

    #[inline]
    fn gelu_tanh(g: f32) -> f32 {
        0.5 * g * (1.0 + (0.797_884_6_f32 * (g + 0.044_715 * g * g * g)).tanh())
    }

    #[cfg(target_arch = "aarch64")]
    let (sdot_g, sdot_u) = (can_use_sdot(w_gate.dtype, cols), can_use_sdot(w_up.dtype, cols));
    #[cfg(target_arch = "aarch64")]
    let any_sdot = sdot_g || sdot_u;
    #[cfg(not(target_arch = "aarch64"))]
    let _ = acts;

    let raw_ptrs = SendConstPtrs(raw_inputs.iter().map(|s| s.as_ptr()).collect());
    let out_ptrs = SendMutPtrs(out_geglu.iter_mut().map(|o| o.as_mut_ptr()).collect());

    #[cfg(target_arch = "aarch64")]
    let qs_ptrs = SendConstPtrs(if any_sdot {
        (0..batch).map(|b| acts.qs_ptr(b)).collect()
    } else {
        Vec::new()
    });
    #[cfg(target_arch = "aarch64")]
    let sc_ptrs = SendConstPtrs(if any_sdot {
        (0..batch).map(|b| acts.sc_ptr(b)).collect()
    } else {
        Vec::new()
    });
    #[cfg(target_arch = "aarch64")]
    let bs_ptrs = SendConstPtrs(if any_sdot {
        (0..batch).map(|b| acts.bsum_ptr(b)).collect()
    } else {
        Vec::new()
    });
    #[cfg(target_arch = "aarch64")]
    let n_blocks = acts.n_blocks;

    let num_chunks = rows.div_ceil(PARALLEL_ROW_CHUNK);
    (0..num_chunks).into_par_iter().for_each(|chunk_idx| {
        let r_start = chunk_idx * PARALLEL_ROW_CHUNK;
        let r_end = (r_start + PARALLEL_ROW_CHUNK).min(rows);
        let rp = &raw_ptrs;
        let outp = &out_ptrs;
        #[cfg(target_arch = "aarch64")]
        let (qsp, scp, bsp) = (&qs_ptrs, &sc_ptrs, &bs_ptrs);

        with_acc_buf(batch, |gate_acc| {
            with_acc_buf(batch, |up_acc| {
                for r in r_start..r_end {
                    #[cfg(target_arch = "aarch64")]
                    // SAFETY: pointers are valid for `cols` and rows `[r_start..r_end)` are disjoint.
                    unsafe {
                        if sdot_g {
                            dot_row_sdot_tiled(
                                w_gate.row_slice(r),
                                w_gate.dtype,
                                &qsp.0,
                                &scp.0,
                                &bsp.0,
                                n_blocks,
                                gate_acc,
                            );
                        } else {
                            dot_row_neon_tiled(
                                w_gate.row_slice(r),
                                cols,
                                w_gate.dtype,
                                &rp.0,
                                gate_acc,
                            );
                        }
                        if sdot_u {
                            dot_row_sdot_tiled(
                                w_up.row_slice(r),
                                w_up.dtype,
                                &qsp.0,
                                &scp.0,
                                &bsp.0,
                                n_blocks,
                                up_acc,
                            );
                        } else {
                            dot_row_neon_tiled(
                                w_up.row_slice(r),
                                cols,
                                w_up.dtype,
                                &rp.0,
                                up_acc,
                            );
                        }
                        for b in 0..batch {
                            *outp.0[b].add(r) = gelu_tanh(gate_acc[b]) * up_acc[b];
                        }
                    }

                    #[cfg(not(target_arch = "aarch64"))]
                    {
                        let _ = (cols, rp);
                        dot_row_scalar(w_gate.row_slice(r), w_gate.dtype, raw_inputs, gate_acc);
                        dot_row_scalar(w_up.row_slice(r), w_up.dtype, raw_inputs, up_acc);
                        for b in 0..batch {
                            // SAFETY: rows `[r_start..r_end)` are disjoint.
                            unsafe {
                                *outp.0[b].add(r) = gelu_tanh(gate_acc[b]) * up_acc[b];
                            }
                        }
                    }
                }
            });
        });
    });
}

/// Fused LM-head matmul + greedy argmax: returns `argmax_r(dot(weights[r], inputs[b]))`
/// for each token `b` **without allocating or writing the `[batch, vocab_size]` logits buffer**.
///
/// Deterministic tie-breaking selects the smallest row index `r`, matching sequential `argmax`
/// bit-for-bit.
pub fn batched_matmul_argmax(weights: &QuantMatrix<'_>, inputs: &[&[f32]]) -> Vec<u32> {
    let batch = inputs.len();
    if batch == 0 || weights.rows == 0 {
        return vec![0; batch];
    }

    #[cfg(target_arch = "aarch64")]
    let use_sdot = can_use_sdot(weights.dtype, weights.cols);
    #[cfg(target_arch = "aarch64")]
    let mut acts = QuantizedActBatch::new();
    #[cfg(target_arch = "aarch64")]
    if use_sdot {
        acts.quantize_from(inputs);
    }

    let raw_ptrs = SendConstPtrs(inputs.iter().map(|s| s.as_ptr()).collect());
    #[cfg(target_arch = "aarch64")]
    let qs_ptrs = SendConstPtrs(if use_sdot {
        (0..batch).map(|b| acts.qs_ptr(b)).collect()
    } else {
        Vec::new()
    });
    #[cfg(target_arch = "aarch64")]
    let sc_ptrs = SendConstPtrs(if use_sdot {
        (0..batch).map(|b| acts.sc_ptr(b)).collect()
    } else {
        Vec::new()
    });
    #[cfg(target_arch = "aarch64")]
    let bs_ptrs = SendConstPtrs(if use_sdot {
        (0..batch).map(|b| acts.bsum_ptr(b)).collect()
    } else {
        Vec::new()
    });
    #[cfg(target_arch = "aarch64")]
    let n_blocks = acts.n_blocks;

    let num_chunks = weights.rows.div_ceil(PARALLEL_ROW_CHUNK);

    if batch <= STACK_BATCH_CAP {
        let (_, idxs) = (0..num_chunks)
            .into_par_iter()
            .map(|chunk_idx| {
                let r_start = chunk_idx * PARALLEL_ROW_CHUNK;
                let r_end = (r_start + PARALLEL_ROW_CHUNK).min(weights.rows);
                let mut best_val = [f32::NEG_INFINITY; STACK_BATCH_CAP];
                let mut best_idx = [0u32; STACK_BATCH_CAP];
                let mut acc = [0.0f32; STACK_BATCH_CAP];
                let rp = &raw_ptrs;
                #[cfg(target_arch = "aarch64")]
                let (qsp, scp, bsp) = (&qs_ptrs, &sc_ptrs, &bs_ptrs);

                for r in r_start..r_end {
                    #[cfg(target_arch = "aarch64")]
                    // SAFETY: pointers are valid for `weights.cols`; `dotprod` checked when `use_sdot`.
                    unsafe {
                        if use_sdot {
                            dot_row_sdot_tiled(
                                weights.row_slice(r),
                                weights.dtype,
                                &qsp.0,
                                &scp.0,
                                &bsp.0,
                                n_blocks,
                                &mut acc[..batch],
                            );
                        } else {
                            dot_row_neon_tiled(
                                weights.row_slice(r),
                                weights.cols,
                                weights.dtype,
                                &rp.0,
                                &mut acc[..batch],
                            );
                        }
                    }
                    #[cfg(not(target_arch = "aarch64"))]
                    {
                        let _ = rp;
                        dot_row_scalar(
                            weights.row_slice(r),
                            weights.dtype,
                            inputs,
                            &mut acc[..batch],
                        );
                    }

                    let r_u32 = r as u32;
                    for b in 0..batch {
                        let v = acc[b];
                        if v > best_val[b] || (v == best_val[b] && r_u32 < best_idx[b]) {
                            best_val[b] = v;
                            best_idx[b] = r_u32;
                        }
                    }
                }
                (best_val, best_idx)
            })
            .reduce(
                || {
                    (
                        [f32::NEG_INFINITY; STACK_BATCH_CAP],
                        [0u32; STACK_BATCH_CAP],
                    )
                },
                |(mut lv, mut li), (rv, ri)| {
                    for b in 0..batch {
                        if rv[b] > lv[b] || (rv[b] == lv[b] && ri[b] < li[b]) {
                            lv[b] = rv[b];
                            li[b] = ri[b];
                        }
                    }
                    (lv, li)
                },
            );
        idxs[..batch].to_vec()
    } else {
        let (_, idxs) = (0..num_chunks)
            .into_par_iter()
            .map(|chunk_idx| {
                let r_start = chunk_idx * PARALLEL_ROW_CHUNK;
                let r_end = (r_start + PARALLEL_ROW_CHUNK).min(weights.rows);
                let mut best_val = vec![f32::NEG_INFINITY; batch];
                let mut best_idx = vec![0u32; batch];
                let mut acc = vec![0.0f32; batch];
                let rp = &raw_ptrs;
                #[cfg(target_arch = "aarch64")]
                let (qsp, scp, bsp) = (&qs_ptrs, &sc_ptrs, &bs_ptrs);

                for r in r_start..r_end {
                    #[cfg(target_arch = "aarch64")]
                    unsafe {
                        if use_sdot {
                            dot_row_sdot_tiled(
                                weights.row_slice(r),
                                weights.dtype,
                                &qsp.0,
                                &scp.0,
                                &bsp.0,
                                n_blocks,
                                &mut acc,
                            );
                        } else {
                            dot_row_neon_tiled(
                                weights.row_slice(r),
                                weights.cols,
                                weights.dtype,
                                &rp.0,
                                &mut acc,
                            );
                        }
                    }
                    #[cfg(not(target_arch = "aarch64"))]
                    {
                        let _ = rp;
                        dot_row_scalar(weights.row_slice(r), weights.dtype, inputs, &mut acc);
                    }

                    let r_u32 = r as u32;
                    for b in 0..batch {
                        let v = acc[b];
                        if v > best_val[b] || (v == best_val[b] && r_u32 < best_idx[b]) {
                            best_val[b] = v;
                            best_idx[b] = r_u32;
                        }
                    }
                }
                (best_val, best_idx)
            })
            .reduce(
                || (vec![f32::NEG_INFINITY; batch], vec![0u32; batch]),
                |(mut lv, mut li), (rv, ri)| {
                    for b in 0..batch {
                        if rv[b] > lv[b] || (rv[b] == lv[b] && ri[b] < li[b]) {
                            lv[b] = rv[b];
                            li[b] = ri[b];
                        }
                    }
                    (lv, li)
                },
            );
        idxs
    }
}

// ============================================================================
// ARMv8.2 SDOT (vdotq_s32) Kernels — Q4_0, Q8_0, Q4_K, Q6_K (0-ULP invariant)
// ============================================================================

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn dot_row_sdot_tiled(
    row: &[u8],
    dtype: GgmlType,
    qs_ptrs: &[*const i8],
    sc_ptrs: &[*const f32],
    bs_ptrs: &[*const f32],
    n_blocks: usize,
    acc: &mut [f32],
) {
    let mut b = 0usize;
    let total = qs_ptrs.len();
    while b < total {
        let rem = total - b;
        if rem >= 16 {
            let qp: [*const i8; 16] = qs_ptrs[b..b + 16].try_into().unwrap();
            let sp: [*const f32; 16] = sc_ptrs[b..b + 16].try_into().unwrap();
            let bp: [*const f32; 16] = bs_ptrs[b..b + 16].try_into().unwrap();
            let res = dispatch_sdot_tile::<16>(row, dtype, &qp, &sp, &bp, n_blocks);
            acc[b..b + 16].copy_from_slice(&res);
            b += 16;
        } else if rem >= 8 {
            let qp: [*const i8; 8] = qs_ptrs[b..b + 8].try_into().unwrap();
            let sp: [*const f32; 8] = sc_ptrs[b..b + 8].try_into().unwrap();
            let bp: [*const f32; 8] = bs_ptrs[b..b + 8].try_into().unwrap();
            let res = dispatch_sdot_tile::<8>(row, dtype, &qp, &sp, &bp, n_blocks);
            acc[b..b + 8].copy_from_slice(&res);
            b += 8;
        } else if rem >= 4 {
            let qp: [*const i8; 4] = qs_ptrs[b..b + 4].try_into().unwrap();
            let sp: [*const f32; 4] = sc_ptrs[b..b + 4].try_into().unwrap();
            let bp: [*const f32; 4] = bs_ptrs[b..b + 4].try_into().unwrap();
            let res = dispatch_sdot_tile::<4>(row, dtype, &qp, &sp, &bp, n_blocks);
            acc[b..b + 4].copy_from_slice(&res);
            b += 4;
        } else if rem >= 2 {
            let qp: [*const i8; 2] = qs_ptrs[b..b + 2].try_into().unwrap();
            let sp: [*const f32; 2] = sc_ptrs[b..b + 2].try_into().unwrap();
            let bp: [*const f32; 2] = bs_ptrs[b..b + 2].try_into().unwrap();
            let res = dispatch_sdot_tile::<2>(row, dtype, &qp, &sp, &bp, n_blocks);
            acc[b..b + 2].copy_from_slice(&res);
            b += 2;
        } else {
            let qp = [qs_ptrs[b]];
            let sp = [sc_ptrs[b]];
            let bp = [bs_ptrs[b]];
            let res = dispatch_sdot_tile::<1>(row, dtype, &qp, &sp, &bp, n_blocks);
            acc[b] = res[0];
            b += 1;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn dispatch_sdot_tile<const T: usize>(
    row: &[u8],
    dtype: GgmlType,
    qs_ptrs: &[*const i8; T],
    sc_ptrs: &[*const f32; T],
    bs_ptrs: &[*const f32; T],
    n_blocks: usize,
) -> [f32; T] {
    match dtype {
        GgmlType::Q4_0 => dot_row_q4_0_sdot::<T>(row, qs_ptrs, sc_ptrs, n_blocks),
        GgmlType::Q8_0 => dot_row_q8_0_sdot::<T>(row, qs_ptrs, sc_ptrs, n_blocks),
        GgmlType::Q4_K => dot_row_q4_k_sdot::<T>(row, qs_ptrs, sc_ptrs, bs_ptrs, n_blocks),
        GgmlType::Q6_K => dot_row_q6_k_sdot::<T>(row, qs_ptrs, sc_ptrs, n_blocks),
        _ => unreachable!("sdot dispatch called for unsupported dtype {}", dtype.name()),
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
#[inline]
unsafe fn dot_row_q4_0_sdot<const T: usize>(
    row: &[u8],
    qs_ptrs: &[*const i8; T],
    sc_ptrs: &[*const f32; T],
    n_blocks: usize,
) -> [f32; T] {
    use std::arch::aarch64::*;
    let zero = vdupq_n_s32(0);
    let mask = vdupq_n_u8(0x0F);
    let bias = vdupq_n_s8(8);
    let mut acc = [vdupq_n_f32(0.0); T];
    let mut ptr = row.as_ptr();
    let mut blk = 0usize;

    while blk + 4 <= n_blocks {
        let d_arr = [
            f16_bits_to_f32(u16::from_le_bytes([*ptr, *ptr.add(1)])),
            f16_bits_to_f32(u16::from_le_bytes([
                *ptr.add(BLOCK_Q4_0_BYTES),
                *ptr.add(BLOCK_Q4_0_BYTES + 1),
            ])),
            f16_bits_to_f32(u16::from_le_bytes([
                *ptr.add(2 * BLOCK_Q4_0_BYTES),
                *ptr.add(2 * BLOCK_Q4_0_BYTES + 1),
            ])),
            f16_bits_to_f32(u16::from_le_bytes([
                *ptr.add(3 * BLOCK_Q4_0_BYTES),
                *ptr.add(3 * BLOCK_Q4_0_BYTES + 1),
            ])),
        ];
        let dw = vld1q_f32(d_arr.as_ptr());

        let r0 = vld1q_u8(ptr.add(2));
        let r1 = vld1q_u8(ptr.add(BLOCK_Q4_0_BYTES + 2));
        let r2 = vld1q_u8(ptr.add(2 * BLOCK_Q4_0_BYTES + 2));
        let r3 = vld1q_u8(ptr.add(3 * BLOCK_Q4_0_BYTES + 2));

        let w0_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(r0, mask)), bias);
        let w0_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(r0)), bias);
        let w1_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(r1, mask)), bias);
        let w1_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(r1)), bias);
        let w2_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(r2, mask)), bias);
        let w2_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(r2)), bias);
        let w3_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(r3, mask)), bias);
        let w3_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(r3)), bias);

        let x_off = blk * BLOCK_Q4_0_ELEMS;
        for t in 0..T {
            let xp = qs_ptrs[t].add(x_off);
            let s0 = vdotq_s32(
                vdotq_s32(zero, w0_lo, vld1q_s8(xp)),
                w0_hi,
                vld1q_s8(xp.add(16)),
            );
            let s1 = vdotq_s32(
                vdotq_s32(zero, w1_lo, vld1q_s8(xp.add(32))),
                w1_hi,
                vld1q_s8(xp.add(48)),
            );
            let s2 = vdotq_s32(
                vdotq_s32(zero, w2_lo, vld1q_s8(xp.add(64))),
                w2_hi,
                vld1q_s8(xp.add(80)),
            );
            let s3 = vdotq_s32(
                vdotq_s32(zero, w3_lo, vld1q_s8(xp.add(96))),
                w3_hi,
                vld1q_s8(xp.add(112)),
            );

            let p01 = vpaddq_s32(s0, s1);
            let p23 = vpaddq_s32(s2, s3);
            let sums = vcvtq_f32_s32(vpaddq_s32(p01, p23));
            let dx = vld1q_f32(sc_ptrs[t].add(blk));
            acc[t] = vfmaq_f32(acc[t], sums, vmulq_f32(dw, dx));
        }

        ptr = ptr.add(4 * BLOCK_Q4_0_BYTES);
        blk += 4;
    }

    let mut out = [0.0f32; T];
    for t in 0..T {
        out[t] = vaddvq_f32(acc[t]);
    }

    while blk < n_blocks {
        let d = f16_bits_to_f32(u16::from_le_bytes([*ptr, *ptr.add(1)]));
        let raw = vld1q_u8(ptr.add(2));
        let w_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask)), bias);
        let w_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw)), bias);
        let x_off = blk * BLOCK_Q4_0_ELEMS;

        for t in 0..T {
            let xp = qs_ptrs[t].add(x_off);
            let isum = vdotq_s32(
                vdotq_s32(zero, w_lo, vld1q_s8(xp)),
                w_hi,
                vld1q_s8(xp.add(16)),
            );
            let dx = *sc_ptrs[t].add(blk);
            out[t] += (vaddvq_s32(isum) as f32) * (d * dx);
        }

        ptr = ptr.add(BLOCK_Q4_0_BYTES);
        blk += 1;
    }

    out
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
#[inline]
unsafe fn dot_row_q8_0_sdot<const T: usize>(
    row: &[u8],
    qs_ptrs: &[*const i8; T],
    sc_ptrs: &[*const f32; T],
    n_blocks: usize,
) -> [f32; T] {
    use std::arch::aarch64::*;
    let zero = vdupq_n_s32(0);
    let mut acc = [vdupq_n_f32(0.0); T];
    let mut ptr = row.as_ptr();
    let mut blk = 0usize;

    while blk + 4 <= n_blocks {
        let d_arr = [
            f16_bits_to_f32(u16::from_le_bytes([*ptr, *ptr.add(1)])),
            f16_bits_to_f32(u16::from_le_bytes([
                *ptr.add(BLOCK_Q8_0_BYTES),
                *ptr.add(BLOCK_Q8_0_BYTES + 1),
            ])),
            f16_bits_to_f32(u16::from_le_bytes([
                *ptr.add(2 * BLOCK_Q8_0_BYTES),
                *ptr.add(2 * BLOCK_Q8_0_BYTES + 1),
            ])),
            f16_bits_to_f32(u16::from_le_bytes([
                *ptr.add(3 * BLOCK_Q8_0_BYTES),
                *ptr.add(3 * BLOCK_Q8_0_BYTES + 1),
            ])),
        ];
        let dw = vld1q_f32(d_arr.as_ptr());

        let w0_lo = vld1q_s8(ptr.add(2) as *const i8);
        let w0_hi = vld1q_s8(ptr.add(18) as *const i8);
        let w1_lo = vld1q_s8(ptr.add(BLOCK_Q8_0_BYTES + 2) as *const i8);
        let w1_hi = vld1q_s8(ptr.add(BLOCK_Q8_0_BYTES + 18) as *const i8);
        let w2_lo = vld1q_s8(ptr.add(2 * BLOCK_Q8_0_BYTES + 2) as *const i8);
        let w2_hi = vld1q_s8(ptr.add(2 * BLOCK_Q8_0_BYTES + 18) as *const i8);
        let w3_lo = vld1q_s8(ptr.add(3 * BLOCK_Q8_0_BYTES + 2) as *const i8);
        let w3_hi = vld1q_s8(ptr.add(3 * BLOCK_Q8_0_BYTES + 18) as *const i8);

        let x_off = blk * BLOCK_Q8_0_ELEMS;
        for t in 0..T {
            let xp = qs_ptrs[t].add(x_off);
            let s0 = vdotq_s32(
                vdotq_s32(zero, w0_lo, vld1q_s8(xp)),
                w0_hi,
                vld1q_s8(xp.add(16)),
            );
            let s1 = vdotq_s32(
                vdotq_s32(zero, w1_lo, vld1q_s8(xp.add(32))),
                w1_hi,
                vld1q_s8(xp.add(48)),
            );
            let s2 = vdotq_s32(
                vdotq_s32(zero, w2_lo, vld1q_s8(xp.add(64))),
                w2_hi,
                vld1q_s8(xp.add(80)),
            );
            let s3 = vdotq_s32(
                vdotq_s32(zero, w3_lo, vld1q_s8(xp.add(96))),
                w3_hi,
                vld1q_s8(xp.add(112)),
            );

            let p01 = vpaddq_s32(s0, s1);
            let p23 = vpaddq_s32(s2, s3);
            let sums = vcvtq_f32_s32(vpaddq_s32(p01, p23));
            let dx = vld1q_f32(sc_ptrs[t].add(blk));
            acc[t] = vfmaq_f32(acc[t], sums, vmulq_f32(dw, dx));
        }

        ptr = ptr.add(4 * BLOCK_Q8_0_BYTES);
        blk += 4;
    }

    let mut out = [0.0f32; T];
    for t in 0..T {
        out[t] = vaddvq_f32(acc[t]);
    }

    while blk < n_blocks {
        let d = f16_bits_to_f32(u16::from_le_bytes([*ptr, *ptr.add(1)]));
        let w_lo = vld1q_s8(ptr.add(2) as *const i8);
        let w_hi = vld1q_s8(ptr.add(18) as *const i8);
        let x_off = blk * BLOCK_Q8_0_ELEMS;

        for t in 0..T {
            let xp = qs_ptrs[t].add(x_off);
            let isum = vdotq_s32(
                vdotq_s32(zero, w_lo, vld1q_s8(xp)),
                w_hi,
                vld1q_s8(xp.add(16)),
            );
            let dx = *sc_ptrs[t].add(blk);
            out[t] += (vaddvq_s32(isum) as f32) * (d * dx);
        }

        ptr = ptr.add(BLOCK_Q8_0_BYTES);
        blk += 1;
    }

    out
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
#[inline]
unsafe fn dot_row_q4_k_sdot<const T: usize>(
    row: &[u8],
    qs_ptrs: &[*const i8; T],
    sc_ptrs: &[*const f32; T],
    bs_ptrs: &[*const f32; T],
    n_blocks: usize,
) -> [f32; T] {
    use std::arch::aarch64::*;
    let zero = vdupq_n_s32(0);
    let mask = vdupq_n_u8(0x0F);
    let mut acc = [vdupq_n_f32(0.0); T];

    let n_super = n_blocks / 8;
    let mut ptr = row.as_ptr();

    for sb in 0..n_super {
        let d = f16_bits_to_f32(u16::from_le_bytes([*ptr, *ptr.add(1)]));
        let dmin = f16_bits_to_f32(u16::from_le_bytes([*ptr.add(2), *ptr.add(3)]));
        let scales = std::slice::from_raw_parts(ptr.add(4), 12);

        let mut sc_arr = [0.0f32; 8];
        let mut mn_arr = [0.0f32; 8];
        for j in 0..8 {
            let (s, m) = get_scale_min_k4(j, scales);
            sc_arr[j] = d * (s as f32);
            mn_arr[j] = dmin * (m as f32);
        }

        let qs_base = ptr.add(16);
        let blk_base = sb * 8;

        // Process 2 halves of 128 weights (4 sub-blocks of 32 weights per half).
        for half in 0..2 {
            let sc_v = vld1q_f32(sc_arr.as_ptr().add(half * 4));
            let mn_v = vld1q_f32(mn_arr.as_ptr().add(half * 4));
            let qp = qs_base.add(half * 64);

            let r0 = vld1q_u8(qp);
            let r1 = vld1q_u8(qp.add(16));
            let r2 = vld1q_u8(qp.add(32));
            let r3 = vld1q_u8(qp.add(48));

            // Unsigned 4-bit nibbles (0..=15) fit directly in signed int8 without bias subtraction.
            let w0a = vreinterpretq_s8_u8(vandq_u8(r0, mask));
            let w0b = vreinterpretq_s8_u8(vandq_u8(r1, mask));
            let w1a = vreinterpretq_s8_u8(vshrq_n_u8::<4>(r0));
            let w1b = vreinterpretq_s8_u8(vshrq_n_u8::<4>(r1));
            let w2a = vreinterpretq_s8_u8(vandq_u8(r2, mask));
            let w2b = vreinterpretq_s8_u8(vandq_u8(r3, mask));
            let w3a = vreinterpretq_s8_u8(vshrq_n_u8::<4>(r2));
            let w3b = vreinterpretq_s8_u8(vshrq_n_u8::<4>(r3));

            let blk = blk_base + half * 4;
            let x_off = blk * BLOCK_Q8_0_ELEMS;

            for t in 0..T {
                let xp = qs_ptrs[t].add(x_off);
                let s0 = vdotq_s32(vdotq_s32(zero, w0a, vld1q_s8(xp)), w0b, vld1q_s8(xp.add(16)));
                let s1 = vdotq_s32(
                    vdotq_s32(zero, w1a, vld1q_s8(xp.add(32))),
                    w1b,
                    vld1q_s8(xp.add(48)),
                );
                let s2 = vdotq_s32(
                    vdotq_s32(zero, w2a, vld1q_s8(xp.add(64))),
                    w2b,
                    vld1q_s8(xp.add(80)),
                );
                let s3 = vdotq_s32(
                    vdotq_s32(zero, w3a, vld1q_s8(xp.add(96))),
                    w3b,
                    vld1q_s8(xp.add(112)),
                );

                let p01 = vpaddq_s32(s0, s1);
                let p23 = vpaddq_s32(s2, s3);
                let sums = vcvtq_f32_s32(vpaddq_s32(p01, p23));
                let dx = vld1q_f32(sc_ptrs[t].add(blk));
                let bx = vld1q_f32(bs_ptrs[t].add(blk));
                acc[t] = vfmaq_f32(acc[t], sums, vmulq_f32(sc_v, dx));
                acc[t] = vfmsq_f32(acc[t], mn_v, bx);
            }
        }

        ptr = ptr.add(BLOCK_Q4_K_BYTES);
    }

    let mut out = [0.0f32; T];
    for t in 0..T {
        out[t] = vaddvq_f32(acc[t]);
    }
    out
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
#[inline]
unsafe fn dot_row_q6_k_sdot<const T: usize>(
    row: &[u8],
    qs_ptrs: &[*const i8; T],
    sc_ptrs: &[*const f32; T],
    n_blocks: usize,
) -> [f32; T] {
    use std::arch::aarch64::*;
    let zero = vdupq_n_s32(0);
    let m4 = vdupq_n_u8(0x0F);
    let bias = vdupq_n_s8(32);

    let mut acc = [vdupq_n_f32(0.0); T];
    let n_super = n_blocks / 8;
    let mut ptr = row.as_ptr();

    for sb in 0..n_super {
        let ql_base = ptr;
        let qh_base = ptr.add(128);
        let sc_base = ptr.add(192) as *const i8;
        let d = f16_bits_to_f32(u16::from_le_bytes([*ptr.add(208), *ptr.add(209)]));

        for half in 0..2 {
            let ql_h = ql_base.add(half * 64);
            let qh_h = qh_base.add(half * 32);
            let sc_h = sc_base.add(half * 8);
            let blk = sb * 8 + half * 4;
            let x_off = blk * BLOCK_Q8_0_ELEMS;

            let qh_0 = vld1q_u8(qh_h);
            let qh_1 = vld1q_u8(qh_h.add(16));

            // Group A: sub-blocks q1 & q2 (only 4 live weight regs across T lanes).
            {
                let sc_a = [
                    d * (*sc_h.add(0) as f32),
                    d * (*sc_h.add(1) as f32),
                    d * (*sc_h.add(2) as f32),
                    d * (*sc_h.add(3) as f32),
                ];
                let wsc_a = vld1q_f32(sc_a.as_ptr());

                let ql0_0 = vld1q_u8(ql_h);
                let ql0_1 = vld1q_u8(ql_h.add(16));
                let ql1_0 = vld1q_u8(ql_h.add(32));
                let ql1_1 = vld1q_u8(ql_h.add(48));

                let q1_0 = vsubq_s8(
                    vreinterpretq_s8_u8(vorrq_u8(
                        vandq_u8(ql0_0, m4),
                        vshlq_n_u8::<4>(vandq_u8(qh_0, vdupq_n_u8(0x03))),
                    )),
                    bias,
                );
                let q1_1 = vsubq_s8(
                    vreinterpretq_s8_u8(vorrq_u8(
                        vandq_u8(ql0_1, m4),
                        vshlq_n_u8::<4>(vandq_u8(qh_1, vdupq_n_u8(0x03))),
                    )),
                    bias,
                );
                let q2_0 = vsubq_s8(
                    vreinterpretq_s8_u8(vorrq_u8(
                        vandq_u8(ql1_0, m4),
                        vshlq_n_u8::<2>(vandq_u8(qh_0, vdupq_n_u8(0x0C))),
                    )),
                    bias,
                );
                let q2_1 = vsubq_s8(
                    vreinterpretq_s8_u8(vorrq_u8(
                        vandq_u8(ql1_1, m4),
                        vshlq_n_u8::<2>(vandq_u8(qh_1, vdupq_n_u8(0x0C))),
                    )),
                    bias,
                );

                for t in 0..T {
                    let xp = qs_ptrs[t].add(x_off);
                    let sp = sc_ptrs[t].add(blk);
                    let s10 = vdotq_s32(zero, q1_0, vld1q_s8(xp));
                    let s11 = vdotq_s32(zero, q1_1, vld1q_s8(xp.add(16)));
                    let s20 = vdotq_s32(zero, q2_0, vld1q_s8(xp.add(32)));
                    let s21 = vdotq_s32(zero, q2_1, vld1q_s8(xp.add(48)));
                    let sums_a =
                        vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(s10, s11), vpaddq_s32(s20, s21)));
                    let dx_a_arr = [*sp.add(0), *sp.add(0), *sp.add(1), *sp.add(1)];
                    acc[t] =
                        vfmaq_f32(acc[t], sums_a, vmulq_f32(wsc_a, vld1q_f32(dx_a_arr.as_ptr())));
                }
            }

            // Group B: sub-blocks q3 & q4 (only 4 live weight regs across T lanes).
            {
                let sc_b = [
                    d * (*sc_h.add(4) as f32),
                    d * (*sc_h.add(5) as f32),
                    d * (*sc_h.add(6) as f32),
                    d * (*sc_h.add(7) as f32),
                ];
                let wsc_b = vld1q_f32(sc_b.as_ptr());

                let ql0_0 = vld1q_u8(ql_h);
                let ql0_1 = vld1q_u8(ql_h.add(16));
                let ql1_0 = vld1q_u8(ql_h.add(32));
                let ql1_1 = vld1q_u8(ql_h.add(48));

                let q3_0 = vsubq_s8(
                    vreinterpretq_s8_u8(vorrq_u8(
                        vshrq_n_u8::<4>(ql0_0),
                        vandq_u8(qh_0, vdupq_n_u8(0x30)),
                    )),
                    bias,
                );
                let q3_1 = vsubq_s8(
                    vreinterpretq_s8_u8(vorrq_u8(
                        vshrq_n_u8::<4>(ql0_1),
                        vandq_u8(qh_1, vdupq_n_u8(0x30)),
                    )),
                    bias,
                );
                let q4_0 = vsubq_s8(
                    vreinterpretq_s8_u8(vorrq_u8(
                        vshrq_n_u8::<4>(ql1_0),
                        vshrq_n_u8::<2>(vandq_u8(qh_0, vdupq_n_u8(0xC0))),
                    )),
                    bias,
                );
                let q4_1 = vsubq_s8(
                    vreinterpretq_s8_u8(vorrq_u8(
                        vshrq_n_u8::<4>(ql1_1),
                        vshrq_n_u8::<2>(vandq_u8(qh_1, vdupq_n_u8(0xC0))),
                    )),
                    bias,
                );

                for t in 0..T {
                    let xp = qs_ptrs[t].add(x_off);
                    let sp = sc_ptrs[t].add(blk);
                    let s30 = vdotq_s32(zero, q3_0, vld1q_s8(xp.add(64)));
                    let s31 = vdotq_s32(zero, q3_1, vld1q_s8(xp.add(80)));
                    let s40 = vdotq_s32(zero, q4_0, vld1q_s8(xp.add(96)));
                    let s41 = vdotq_s32(zero, q4_1, vld1q_s8(xp.add(112)));
                    let sums_b =
                        vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(s30, s31), vpaddq_s32(s40, s41)));
                    let dx_b_arr = [*sp.add(2), *sp.add(2), *sp.add(3), *sp.add(3)];
                    acc[t] =
                        vfmaq_f32(acc[t], sums_b, vmulq_f32(wsc_b, vld1q_f32(dx_b_arr.as_ptr())));
                }
            }
        }

        ptr = ptr.add(BLOCK_Q6_K_BYTES);
    }

    let mut out = [0.0f32; T];
    for t in 0..T {
        out[t] = vaddvq_f32(acc[t]);
    }
    out
}

// ============================================================================
// ARM NEON FP32-FMA Kernels (reference SIMD + F32/F16/BF16/Q5_0/Q5_K support)
// ============================================================================

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn dot_row_neon_tiled(
    row: &[u8],
    cols: usize,
    dtype: GgmlType,
    in_ptrs: &[*const f32],
    acc: &mut [f32],
) {
    let mut b = 0usize;
    let total = in_ptrs.len();
    while b < total {
        let rem = total - b;
        if rem >= 8 {
            let tile_in: [*const f32; 8] = in_ptrs[b..b + 8].try_into().unwrap();
            let res = dispatch_tile::<8>(row, cols, dtype, &tile_in);
            acc[b..b + 8].copy_from_slice(&res);
            b += 8;
        } else if rem >= 4 {
            let tile_in: [*const f32; 4] = in_ptrs[b..b + 4].try_into().unwrap();
            let res = dispatch_tile::<4>(row, cols, dtype, &tile_in);
            acc[b..b + 4].copy_from_slice(&res);
            b += 4;
        } else if rem >= 2 {
            let tile_in: [*const f32; 2] = in_ptrs[b..b + 2].try_into().unwrap();
            let res = dispatch_tile::<2>(row, cols, dtype, &tile_in);
            acc[b..b + 2].copy_from_slice(&res);
            b += 2;
        } else {
            let tile_in = [in_ptrs[b]];
            let res = dispatch_tile::<1>(row, cols, dtype, &tile_in);
            acc[b] = res[0];
            b += 1;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn dispatch_tile<const T: usize>(
    row: &[u8],
    cols: usize,
    dtype: GgmlType,
    in_ptrs: &[*const f32; T],
) -> [f32; T] {
    match dtype {
        GgmlType::Q8_0 => dot_row_q8_0_neon::<T>(row, in_ptrs),
        GgmlType::Q4_0 => dot_row_q4_0_neon::<T>(row, in_ptrs),
        GgmlType::Q5_0 => dot_row_q5_0_neon::<T>(row, in_ptrs),
        GgmlType::F32 => dot_row_f32_neon::<T>(row, cols, in_ptrs),
        GgmlType::F16 => dot_row_f16_neon::<T>(row, cols, in_ptrs),
        GgmlType::BF16 => dot_row_bf16_neon::<T>(row, cols, in_ptrs),
        GgmlType::Q4_K => dot_row_q4_k_neon::<T>(row, in_ptrs),
        GgmlType::Q5_K => dot_row_q5_k_neon::<T>(row, in_ptrs),
        GgmlType::Q6_K => dot_row_q6_k_neon::<T>(row, in_ptrs),
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn fma_16_s8<const T: usize>(
    q: std::arch::aarch64::int8x16_t,
    vd: std::arch::aarch64::float32x4_t,
    x_offset: usize,
    in_ptrs: &[*const f32; T],
    acc0: &mut [std::arch::aarch64::float32x4_t; T],
    acc1: &mut [std::arch::aarch64::float32x4_t; T],
) {
    use std::arch::aarch64::*;
    let lo_i16 = vmovl_s8(vget_low_s8(q));
    let hi_i16 = vmovl_s8(vget_high_s8(q));

    let w0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo_i16))), vd);
    let w1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo_i16))), vd);
    let w2 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi_i16))), vd);
    let w3 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi_i16))), vd);

    for t in 0..T {
        let xp = in_ptrs[t].add(x_offset);
        acc0[t] = vfmaq_f32(acc0[t], w0, vld1q_f32(xp));
        acc1[t] = vfmaq_f32(acc1[t], w1, vld1q_f32(xp.add(4)));
        acc0[t] = vfmaq_f32(acc0[t], w2, vld1q_f32(xp.add(8)));
        acc1[t] = vfmaq_f32(acc1[t], w3, vld1q_f32(xp.add(12)));
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn finalize_acc<const T: usize>(
    acc0: [std::arch::aarch64::float32x4_t; T],
    acc1: [std::arch::aarch64::float32x4_t; T],
) -> [f32; T] {
    use std::arch::aarch64::*;
    let mut out = [0.0f32; T];
    for t in 0..T {
        out[t] = vaddvq_f32(vaddq_f32(acc0[t], acc1[t]));
    }
    out
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn dot_row_q8_0_neon<const T: usize>(row: &[u8], in_ptrs: &[*const f32; T]) -> [f32; T] {
    use std::arch::aarch64::*;
    let mut acc0 = [vdupq_n_f32(0.0); T];
    let mut acc1 = [vdupq_n_f32(0.0); T];
    let num_blocks = row.len() / BLOCK_Q8_0_BYTES;
    let mut ptr = row.as_ptr();

    for blk in 0..num_blocks {
        let bits = u16::from_le_bytes([*ptr, *ptr.add(1)]);
        let vd = vdupq_n_f32(f16_bits_to_f32(bits));
        let base = blk * BLOCK_Q8_0_ELEMS;

        let q0 = vld1q_s8(ptr.add(2) as *const i8);
        let q1 = vld1q_s8(ptr.add(18) as *const i8);

        fma_16_s8::<T>(q0, vd, base, in_ptrs, &mut acc0, &mut acc1);
        fma_16_s8::<T>(q1, vd, base + 16, in_ptrs, &mut acc0, &mut acc1);

        ptr = ptr.add(BLOCK_Q8_0_BYTES);
    }

    finalize_acc::<T>(acc0, acc1)
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn dot_row_q4_0_neon<const T: usize>(row: &[u8], in_ptrs: &[*const f32; T]) -> [f32; T] {
    use std::arch::aarch64::*;
    let mut acc0 = [vdupq_n_f32(0.0); T];
    let mut acc1 = [vdupq_n_f32(0.0); T];
    let mask = vdupq_n_u8(0x0F);
    let bias = vdupq_n_s8(8);
    let num_blocks = row.len() / BLOCK_Q4_0_BYTES;
    let mut ptr = row.as_ptr();

    for blk in 0..num_blocks {
        let bits = u16::from_le_bytes([*ptr, *ptr.add(1)]);
        let vd = vdupq_n_f32(f16_bits_to_f32(bits));
        let base = blk * BLOCK_Q4_0_ELEMS;

        let raw = vld1q_u8(ptr.add(2));
        let lo_s8 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask)), bias);
        let hi_s8 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw)), bias);

        fma_16_s8::<T>(lo_s8, vd, base, in_ptrs, &mut acc0, &mut acc1);
        fma_16_s8::<T>(hi_s8, vd, base + 16, in_ptrs, &mut acc0, &mut acc1);

        ptr = ptr.add(BLOCK_Q4_0_BYTES);
    }

    finalize_acc::<T>(acc0, acc1)
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn dot_row_q5_0_neon<const T: usize>(row: &[u8], in_ptrs: &[*const f32; T]) -> [f32; T] {
    use std::arch::aarch64::*;
    let mut acc0 = [vdupq_n_f32(0.0); T];
    let mut acc1 = [vdupq_n_f32(0.0); T];
    let mut buf = [0.0f32; BLOCK_Q5_0_ELEMS];

    for (blk_idx, block) in row.as_chunks::<BLOCK_Q5_0_BYTES>().0.iter().enumerate() {
        dequantize_block_q5_0(block, &mut buf);
        let base = blk_idx * BLOCK_Q5_0_ELEMS;
        fma_slice_f32_neon::<T>(buf.as_ptr(), BLOCK_Q5_0_ELEMS, base, in_ptrs, &mut acc0, &mut acc1);
    }

    finalize_acc::<T>(acc0, acc1)
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn fma_slice_f32_neon<const T: usize>(
    w_ptr: *const f32,
    len: usize,
    x_offset: usize,
    in_ptrs: &[*const f32; T],
    acc0: &mut [std::arch::aarch64::float32x4_t; T],
    acc1: &mut [std::arch::aarch64::float32x4_t; T],
) {
    use std::arch::aarch64::*;
    let mut k = 0usize;
    while k + 8 <= len {
        let w0 = vld1q_f32(w_ptr.add(k));
        let w1 = vld1q_f32(w_ptr.add(k + 4));
        for t in 0..T {
            let xp = in_ptrs[t].add(x_offset + k);
            acc0[t] = vfmaq_f32(acc0[t], w0, vld1q_f32(xp));
            acc1[t] = vfmaq_f32(acc1[t], w1, vld1q_f32(xp.add(4)));
        }
        k += 8;
    }
    if k + 4 <= len {
        let w0 = vld1q_f32(w_ptr.add(k));
        for t in 0..T {
            let xp = in_ptrs[t].add(x_offset + k);
            acc0[t] = vfmaq_f32(acc0[t], w0, vld1q_f32(xp));
        }
        k += 4;
    }
    if k < len {
        let mut tail_w = [0.0f32; 4];
        for (i, slot) in tail_w.iter_mut().take(len - k).enumerate() {
            *slot = *w_ptr.add(k + i);
        }
        let w0 = vld1q_f32(tail_w.as_ptr());
        for t in 0..T {
            let mut tail_x = [0.0f32; 4];
            for (i, slot) in tail_x.iter_mut().take(len - k).enumerate() {
                *slot = *in_ptrs[t].add(x_offset + k + i);
            }
            acc0[t] = vfmaq_f32(acc0[t], w0, vld1q_f32(tail_x.as_ptr()));
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn dot_row_f32_neon<const T: usize>(
    row: &[u8],
    cols: usize,
    in_ptrs: &[*const f32; T],
) -> [f32; T] {
    use std::arch::aarch64::*;
    let mut acc0 = [vdupq_n_f32(0.0); T];
    let mut acc1 = [vdupq_n_f32(0.0); T];
    if (row.as_ptr() as usize).is_multiple_of(std::mem::align_of::<f32>()) {
        fma_slice_f32_neon::<T>(row.as_ptr() as *const f32, cols, 0, in_ptrs, &mut acc0, &mut acc1);
    } else {
        let mut buf = [0.0f32; 32];
        let mut k = 0usize;
        while k < cols {
            let n = (cols - k).min(32);
            for (i, slot) in buf.iter_mut().take(n).enumerate() {
                let off = (k + i) * 4;
                *slot = f32::from_le_bytes([row[off], row[off + 1], row[off + 2], row[off + 3]]);
            }
            fma_slice_f32_neon::<T>(buf.as_ptr(), n, k, in_ptrs, &mut acc0, &mut acc1);
            k += n;
        }
    }
    finalize_acc::<T>(acc0, acc1)
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn dot_row_f16_neon<const T: usize>(
    row: &[u8],
    cols: usize,
    in_ptrs: &[*const f32; T],
) -> [f32; T] {
    use std::arch::aarch64::*;
    let mut acc0 = [vdupq_n_f32(0.0); T];
    let mut acc1 = [vdupq_n_f32(0.0); T];
    let mut buf = [0.0f32; 32];
    let mut k = 0usize;
    while k < cols {
        let n = (cols - k).min(32);
        for (i, dst) in buf.iter_mut().take(n).enumerate() {
            *dst = read_f16_le(row, (k + i) * 2);
        }
        fma_slice_f32_neon::<T>(buf.as_ptr(), n, k, in_ptrs, &mut acc0, &mut acc1);
        k += n;
    }
    finalize_acc::<T>(acc0, acc1)
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn dot_row_bf16_neon<const T: usize>(
    row: &[u8],
    cols: usize,
    in_ptrs: &[*const f32; T],
) -> [f32; T] {
    use std::arch::aarch64::*;
    let mut acc0 = [vdupq_n_f32(0.0); T];
    let mut acc1 = [vdupq_n_f32(0.0); T];
    let mut buf = [0.0f32; 32];
    let mut k = 0usize;
    while k < cols {
        let n = (cols - k).min(32);
        for (i, dst) in buf.iter_mut().take(n).enumerate() {
            let off = (k + i) * 2;
            *dst = bf16_bits_to_f32(u16::from_le_bytes([row[off], row[off + 1]]));
        }
        fma_slice_f32_neon::<T>(buf.as_ptr(), n, k, in_ptrs, &mut acc0, &mut acc1);
        k += n;
    }
    finalize_acc::<T>(acc0, acc1)
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn dot_row_q4_k_neon<const T: usize>(row: &[u8], in_ptrs: &[*const f32; T]) -> [f32; T] {
    use std::arch::aarch64::*;
    let mut acc0 = [vdupq_n_f32(0.0); T];
    let mut acc1 = [vdupq_n_f32(0.0); T];
    let mut buf = [0.0f32; BLOCK_Q4_K_ELEMS];

    for (blk_idx, block) in row.as_chunks::<BLOCK_Q4_K_BYTES>().0.iter().enumerate() {
        dequantize_block_q4_k(block, &mut buf);
        let base = blk_idx * BLOCK_Q4_K_ELEMS;
        fma_slice_f32_neon::<T>(buf.as_ptr(), BLOCK_Q4_K_ELEMS, base, in_ptrs, &mut acc0, &mut acc1);
    }

    finalize_acc::<T>(acc0, acc1)
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn dot_row_q5_k_neon<const T: usize>(row: &[u8], in_ptrs: &[*const f32; T]) -> [f32; T] {
    use std::arch::aarch64::*;
    let mut acc0 = [vdupq_n_f32(0.0); T];
    let mut acc1 = [vdupq_n_f32(0.0); T];
    let mut buf = [0.0f32; BLOCK_Q5_K_ELEMS];

    for (blk_idx, block) in row.as_chunks::<BLOCK_Q5_K_BYTES>().0.iter().enumerate() {
        dequantize_block_q5_k(block, &mut buf);
        let base = blk_idx * BLOCK_Q5_K_ELEMS;
        fma_slice_f32_neon::<T>(buf.as_ptr(), BLOCK_Q5_K_ELEMS, base, in_ptrs, &mut acc0, &mut acc1);
    }

    finalize_acc::<T>(acc0, acc1)
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn dot_row_q6_k_neon<const T: usize>(row: &[u8], in_ptrs: &[*const f32; T]) -> [f32; T] {
    use std::arch::aarch64::*;
    let mut acc0 = [vdupq_n_f32(0.0); T];
    let mut acc1 = [vdupq_n_f32(0.0); T];
    let mut buf = [0.0f32; BLOCK_Q6_K_ELEMS];

    for (blk_idx, block) in row.as_chunks::<BLOCK_Q6_K_BYTES>().0.iter().enumerate() {
        dequantize_block_q6_k(block, &mut buf);
        let base = blk_idx * BLOCK_Q6_K_ELEMS;
        fma_slice_f32_neon::<T>(buf.as_ptr(), BLOCK_Q6_K_ELEMS, base, in_ptrs, &mut acc0, &mut acc1);
    }

    finalize_acc::<T>(acc0, acc1)
}

/// Primary batched matrix multiplication entry point.
/// Dispatches to ARMv8.2 `SDOT` for `Q4_0`/`Q8_0`/`Q4_K`/`Q6_K` when supported,
/// NEON FP32-FMA otherwise, and scalar reference on non-`aarch64`.
#[inline]
pub fn batched_matmul(weights: &QuantMatrix<'_>, inputs: &[&[f32]], outputs: &mut [&mut [f32]]) {
    #[cfg(target_arch = "aarch64")]
    {
        matmul_neon_sdot(weights, inputs, outputs);
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        matmul_scalar(weights, inputs, outputs);
    }
}

/// Dot product of two equal-length `f32` slices (NEON-accelerated on `aarch64`).
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let n = a.len();
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        let mut i = 0usize;
        while i + 8 <= n {
            acc0 = vfmaq_f32(acc0, vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i)));
            acc1 = vfmaq_f32(acc1, vld1q_f32(ap.add(i + 4)), vld1q_f32(bp.add(i + 4)));
            i += 8;
        }
        if i + 4 <= n {
            acc0 = vfmaq_f32(acc0, vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i)));
            i += 4;
        }
        let mut sum = vaddvq_f32(vaddq_f32(acc0, acc1));
        while i < n {
            sum += *ap.add(i) * *bp.add(i);
            i += 1;
        }
        sum
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
    }
}

/// Dot product of an `f32` query slice with an `f16` (`u16` bits) cached key slice,
/// using hardware `fcvtl` widening on Apple Silicon.
#[inline]
pub fn dot_f32_f16(a: &[f32], b_f16: &[u16]) -> f32 {
    debug_assert_eq!(a.len(), b_f16.len());
    #[cfg(all(target_arch = "aarch64", target_feature = "fp16"))]
    unsafe {
        use std::arch::aarch64::*;
        let n = a.len();
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let ap = a.as_ptr();
        let bp = b_f16.as_ptr();
        let mut i = 0usize;
        while i + 8 <= n {
            let b0: float32x4_t;
            let b1: float32x4_t;
            core::arch::asm!(
                "ldr d0, [{bp}]",
                "ldr d1, [{bp}, #8]",
                "fcvtl {b0:v}.4s, v0.4h",
                "fcvtl {b1:v}.4s, v1.4h",
                bp = in(reg) bp.add(i),
                b0 = lateout(vreg) b0,
                b1 = lateout(vreg) b1,
                out("v0") _,
                out("v1") _,
                options(pure, readonly, nostack)
            );
            acc0 = vfmaq_f32(acc0, vld1q_f32(ap.add(i)), b0);
            acc1 = vfmaq_f32(acc1, vld1q_f32(ap.add(i + 4)), b1);
            i += 8;
        }
        if i + 4 <= n {
            let b0: float32x4_t;
            core::arch::asm!(
                "ldr d0, [{bp}]",
                "fcvtl {b0:v}.4s, v0.4h",
                bp = in(reg) bp.add(i),
                b0 = lateout(vreg) b0,
                out("v0") _,
                options(pure, readonly, nostack)
            );
            acc0 = vfmaq_f32(acc0, vld1q_f32(ap.add(i)), b0);
            i += 4;
        }
        let mut sum = vaddvq_f32(vaddq_f32(acc0, acc1));
        while i < n {
            sum += *ap.add(i) * f16_bits_to_f32(*bp.add(i));
            i += 1;
        }
        sum
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "fp16")))]
    {
        a.iter()
            .zip(b_f16.iter())
            .map(|(&x, &y)| x * f16_bits_to_f32(y))
            .sum()
    }
}

/// In-place scaled vector accumulation: `dst[i] += a * src[i]` (NEON-accelerated on `aarch64`).
#[inline]
pub fn axpy_f32(dst: &mut [f32], a: f32, src: &[f32]) {
    debug_assert_eq!(dst.len(), src.len());
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let n = dst.len();
        let va = vdupq_n_f32(a);
        let dp = dst.as_mut_ptr();
        let sp = src.as_ptr();
        let mut i = 0usize;
        while i + 8 <= n {
            let d0 = vld1q_f32(dp.add(i));
            let d1 = vld1q_f32(dp.add(i + 4));
            vst1q_f32(dp.add(i), vfmaq_f32(d0, vld1q_f32(sp.add(i)), va));
            vst1q_f32(dp.add(i + 4), vfmaq_f32(d1, vld1q_f32(sp.add(i + 4)), va));
            i += 8;
        }
        if i + 4 <= n {
            let d0 = vld1q_f32(dp.add(i));
            vst1q_f32(dp.add(i), vfmaq_f32(d0, vld1q_f32(sp.add(i)), va));
            i += 4;
        }
        while i < n {
            *dp.add(i) += a * *sp.add(i);
            i += 1;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            *d += a * s;
        }
    }
}

/// In-place scaled accumulation from an `f16` (`u16` bits) cached value slice:
/// `dst[i] += a * f16_to_f32(src_f16[i])`, using hardware `fcvtl` on Apple Silicon.
#[inline]
pub fn axpy_f32_f16(dst: &mut [f32], a: f32, src_f16: &[u16]) {
    debug_assert_eq!(dst.len(), src_f16.len());
    #[cfg(all(target_arch = "aarch64", target_feature = "fp16"))]
    unsafe {
        use std::arch::aarch64::*;
        let n = dst.len();
        let va = vdupq_n_f32(a);
        let dp = dst.as_mut_ptr();
        let sp = src_f16.as_ptr();
        let mut i = 0usize;
        while i + 8 <= n {
            let s0: float32x4_t;
            let s1: float32x4_t;
            core::arch::asm!(
                "ldr d0, [{sp}]",
                "ldr d1, [{sp}, #8]",
                "fcvtl {s0:v}.4s, v0.4h",
                "fcvtl {s1:v}.4s, v1.4h",
                sp = in(reg) sp.add(i),
                s0 = lateout(vreg) s0,
                s1 = lateout(vreg) s1,
                out("v0") _,
                out("v1") _,
                options(pure, readonly, nostack)
            );
            let d0 = vld1q_f32(dp.add(i));
            let d1 = vld1q_f32(dp.add(i + 4));
            vst1q_f32(dp.add(i), vfmaq_f32(d0, s0, va));
            vst1q_f32(dp.add(i + 4), vfmaq_f32(d1, s1, va));
            i += 8;
        }
        if i + 4 <= n {
            let s0: float32x4_t;
            core::arch::asm!(
                "ldr d0, [{sp}]",
                "fcvtl {s0:v}.4s, v0.4h",
                sp = in(reg) sp.add(i),
                s0 = lateout(vreg) s0,
                out("v0") _,
                options(pure, readonly, nostack)
            );
            let d0 = vld1q_f32(dp.add(i));
            vst1q_f32(dp.add(i), vfmaq_f32(d0, s0, va));
            i += 4;
        }
        while i < n {
            *dp.add(i) += a * f16_bits_to_f32(*sp.add(i));
            i += 1;
        }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "fp16")))]
    {
        for (d, &s) in dst.iter_mut().zip(src_f16.iter()) {
            *d += a * f16_bits_to_f32(s);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::f16;

    fn next_u32(seed: &mut u64) -> u32 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        (*seed >> 16) as u32
    }

    fn make_random_matrix(rows: usize, cols: usize, dtype: GgmlType, seed: &mut u64) -> Vec<u8> {
        let row_bytes = (cols / dtype.block_elems()) * dtype.block_bytes();
        let mut data = vec![0u8; rows * row_bytes];
        match dtype {
            GgmlType::F32 => {
                for chunk in data.as_chunks_mut::<4>().0 {
                    let v = ((next_u32(seed) % 2001) as f32 - 1000.0) * 0.002;
                    chunk.copy_from_slice(&v.to_le_bytes());
                }
            }
            GgmlType::F16 => {
                for chunk in data.as_chunks_mut::<2>().0 {
                    let v = ((next_u32(seed) % 2001) as f32 - 1000.0) * 0.002;
                    chunk.copy_from_slice(&f16::from_f32(v).to_bits().to_le_bytes());
                }
            }
            GgmlType::BF16 => {
                for chunk in data.as_chunks_mut::<2>().0 {
                    let v = ((next_u32(seed) % 2001) as f32 - 1000.0) * 0.002;
                    let bits = (v.to_bits() >> 16) as u16;
                    chunk.copy_from_slice(&bits.to_le_bytes());
                }
            }
            GgmlType::Q8_0 => {
                for block in data.as_chunks_mut::<BLOCK_Q8_0_BYTES>().0 {
                    let scale = ((next_u32(seed) % 90) as f32 + 10.0) * 0.0002;
                    block[0..2].copy_from_slice(&f16::from_f32(scale).to_bits().to_le_bytes());
                    for byte in &mut block[2..BLOCK_Q8_0_BYTES] {
                        let q = ((next_u32(seed) % 255) as i32 - 127) as i8;
                        *byte = q as u8;
                    }
                }
            }
            GgmlType::Q4_0 => {
                for block in data.as_chunks_mut::<BLOCK_Q4_0_BYTES>().0 {
                    let scale = ((next_u32(seed) % 90) as f32 + 10.0) * 0.002;
                    block[0..2].copy_from_slice(&f16::from_f32(scale).to_bits().to_le_bytes());
                    for byte in &mut block[2..BLOCK_Q4_0_BYTES] {
                        *byte = (next_u32(seed) & 0xFF) as u8;
                    }
                }
            }
            GgmlType::Q5_0 => {
                for block in data.as_chunks_mut::<BLOCK_Q5_0_BYTES>().0 {
                    let scale = ((next_u32(seed) % 90) as f32 + 10.0) * 0.001;
                    block[0..2].copy_from_slice(&f16::from_f32(scale).to_bits().to_le_bytes());
                    for byte in &mut block[2..BLOCK_Q5_0_BYTES] {
                        *byte = (next_u32(seed) & 0xFF) as u8;
                    }
                }
            }
            GgmlType::Q4_K => {
                for block in data.as_chunks_mut::<BLOCK_Q4_K_BYTES>().0 {
                    let d = ((next_u32(seed) % 40) as f32 + 5.0) * 0.0005;
                    let dmin = ((next_u32(seed) % 20) as f32 + 1.0) * 0.0005;
                    block[0..2].copy_from_slice(&f16::from_f32(d).to_bits().to_le_bytes());
                    block[2..4].copy_from_slice(&f16::from_f32(dmin).to_bits().to_le_bytes());
                    for byte in &mut block[4..BLOCK_Q4_K_BYTES] {
                        *byte = (next_u32(seed) & 0xFF) as u8;
                    }
                }
            }
            GgmlType::Q5_K => {
                for block in data.as_chunks_mut::<BLOCK_Q5_K_BYTES>().0 {
                    let d = ((next_u32(seed) % 40) as f32 + 5.0) * 0.0005;
                    let dmin = ((next_u32(seed) % 20) as f32 + 1.0) * 0.0005;
                    block[0..2].copy_from_slice(&f16::from_f32(d).to_bits().to_le_bytes());
                    block[2..4].copy_from_slice(&f16::from_f32(dmin).to_bits().to_le_bytes());
                    for byte in &mut block[4..BLOCK_Q5_K_BYTES] {
                        *byte = (next_u32(seed) & 0xFF) as u8;
                    }
                }
            }
            GgmlType::Q6_K => {
                for block in data.as_chunks_mut::<BLOCK_Q6_K_BYTES>().0 {
                    for byte in &mut block[0..192] {
                        *byte = (next_u32(seed) & 0xFF) as u8;
                    }
                    for byte in &mut block[192..208] {
                        let s = ((next_u32(seed) % 127) as i32 - 63) as i8;
                        *byte = s as u8;
                    }
                    let scale = ((next_u32(seed) % 50) as f32 + 5.0) * 0.0005;
                    block[208..210].copy_from_slice(&f16::from_f32(scale).to_bits().to_le_bytes());
                }
            }
        }
        data
    }

    fn make_random_inputs(batch: usize, cols: usize, seed: &mut u64) -> Vec<Vec<f32>> {
        (0..batch)
            .map(|_| {
                (0..cols)
                    .map(|_| ((next_u32(seed) % 2001) as f32 - 1000.0) * 0.001)
                    .collect()
            })
            .collect()
    }

    #[test]
    fn f16_hardware_conversion_matches_half() {
        for bits in [0x0000u16, 0x3C00, 0xBC00, 0x3800, 0x0400, 0x0001, 0x7BFF, 0xC200] {
            assert_eq!(
                f16_bits_to_f32(bits).to_bits(),
                f16::from_bits(bits).to_f32().to_bits()
            );
        }
        for v in [0.0f32, 1.0, -1.5, 0.1234, 42.75, -0.0005, 65504.0] {
            assert_eq!(f32_to_f16_bits(v), f16::from_f32(v).to_bits());
        }
    }

    #[test]
    fn bf16_dequantize_layout() {
        let vals = [1.5f32, -2.25, 0.0, 3.5];
        let mut raw = Vec::new();
        for v in vals {
            let b = (v.to_bits() >> 16) as u16;
            raw.extend_from_slice(&b.to_le_bytes());
        }
        let mat = QuantMatrix::new(&raw, 1, 4, GgmlType::BF16);
        let mut out = [0.0f32; 4];
        mat.dequantize_row(0, &mut out);
        assert_eq!(out, vals);
    }

    #[test]
    fn q4_0_split_nibble_layout() {
        let mut block = [0u8; BLOCK_Q4_0_BYTES];
        block[0..2].copy_from_slice(&f16::from_f32(0.5).to_bits().to_le_bytes());
        for j in 0..16 {
            let lo = (j as u8) & 0x0F;
            let hi = ((15 - j) as u8) & 0x0F;
            block[2 + j] = lo | (hi << 4);
        }
        let mat = QuantMatrix::new(&block, 1, 32, GgmlType::Q4_0);
        let mut out = [0.0f32; 32];
        mat.dequantize_row(0, &mut out);
        for j in 0..16 {
            assert_eq!(out[j], 0.5 * (j as i32 - 8) as f32);
            assert_eq!(out[j + 16], 0.5 * ((15 - j) as i32 - 8) as f32);
        }
    }

    #[test]
    fn q5_0_dequantize_layout() {
        let mut block = [0u8; BLOCK_Q5_0_BYTES];
        block[0..2].copy_from_slice(&f16::from_f32(0.5).to_bits().to_le_bytes());
        // Set bit 0 (for index 0) and bit 16 (for index 16).
        let qh: u32 = (1 << 0) | (1 << 16);
        block[2..6].copy_from_slice(&qh.to_le_bytes());
        block[6..22].fill(0x23); // lo=3, hi=2
        let mat = QuantMatrix::new(&block, 1, 32, GgmlType::Q5_0);
        let mut out = [0.0f32; 32];
        mat.dequantize_row(0, &mut out);
        assert_eq!(out[0], 0.5 * ((3 + 16) - 16) as f32);
        assert_eq!(out[1], 0.5 * (3 - 16) as f32);
        assert_eq!(out[16], 0.5 * ((2 + 16) - 16) as f32);
        assert_eq!(out[17], 0.5 * (2 - 16) as f32);
    }

    #[test]
    fn q8_0_dequantize_layout() {
        let mut block = [0u8; BLOCK_Q8_0_BYTES];
        let d = f16::from_f32(0.25);
        block[0..2].copy_from_slice(&d.to_bits().to_le_bytes());
        for j in 0..32 {
            let q = (j as i8) - 16;
            block[2 + j] = q as u8;
        }
        let mat = QuantMatrix::new(&block, 1, 32, GgmlType::Q8_0);
        let mut out = [0.0f32; 32];
        mat.dequantize_row(0, &mut out);
        for (j, &val) in out.iter().enumerate() {
            assert_eq!(val, d.to_f32() * ((j as i32 - 16) as f32));
        }
    }

    #[test]
    fn q4_k_dequantize_layout() {
        let mut block = [0u8; BLOCK_Q4_K_BYTES];
        let d = f16::from_f32(0.5);
        let dmin = f16::from_f32(0.25);
        block[0..2].copy_from_slice(&d.to_bits().to_le_bytes());
        block[2..4].copy_from_slice(&dmin.to_bits().to_le_bytes());
        block[4] = 1;
        block[5] = 2;
        block[6] = 3;
        block[7] = 4;
        block[8] = 5;
        block[9] = 6;
        block[10] = 7;
        block[11] = 8;
        block[12] = 0x9 | (0xA << 4);
        block[13] = 0xB | (0xC << 4);
        block[14] = 0xD | (0xE << 4);
        block[15] = 0x1 | (0x2 << 4);
        block[16..144].fill(0x73);

        let mat = QuantMatrix::new(&block, 1, 256, GgmlType::Q4_K);
        let mut out = [0.0f32; 256];
        mat.dequantize_row(0, &mut out);

        assert_eq!(out[0], 0.5 * 1.0 * 3.0 - 0.25 * 5.0);
        assert_eq!(out[32], 0.5 * 2.0 * 7.0 - 0.25 * 6.0);
        assert_eq!(out[64], 0.5 * 3.0 * 3.0 - 0.25 * 7.0);
        assert_eq!(out[128], 0.5 * 9.0 * 3.0 - 0.25 * 10.0);
        assert_eq!(out[160], 0.5 * 11.0 * 7.0 - 0.25 * 12.0);
        assert_eq!(out[224], 0.5 * 1.0 * 7.0 - 0.25 * 2.0);
    }

    #[test]
    fn q5_k_dequantize_layout() {
        let mut block = [0u8; BLOCK_Q5_K_BYTES];
        block[0..2].copy_from_slice(&f16::from_f32(0.5).to_bits().to_le_bytes());
        block[2..4].copy_from_slice(&f16::from_f32(0.25).to_bits().to_le_bytes());
        block[4] = 1; // sc0=1
        block[5] = 2; // sc1=2
        block[8] = 3; // m0=3
        block[9] = 4; // m1=4
        // High bit set at l=0 for u1=1 (sub-block 0) and u2=2 (sub-block 1).
        block[16] = 0b0000_0011;
        block[48..176].fill(0x52); // lo=2, hi=5

        let mat = QuantMatrix::new(&block, 1, 256, GgmlType::Q5_K);
        let mut out = [0.0f32; 256];
        mat.dequantize_row(0, &mut out);

        assert_eq!(out[0], 0.5 * 1.0 * (2 + 16) as f32 - 0.25 * 3.0);
        assert_eq!(out[1], 0.5 * 1.0 * 2.0 - 0.25 * 3.0);
        assert_eq!(out[32], 0.5 * 2.0 * (5 + 16) as f32 - 0.25 * 4.0);
        assert_eq!(out[33], 0.5 * 2.0 * 5.0 - 0.25 * 4.0);
    }

    #[test]
    fn q6_k_dequantize_layout() {
        let mut block = [0u8; BLOCK_Q6_K_BYTES];
        block[0..128].fill(0x55);
        block[128..192].fill(0b11_10_01_00);
        for s in 0..16 {
            block[192 + s] = (s + 1) as u8;
        }
        let d = f16::from_f32(0.5);
        block[208..210].copy_from_slice(&d.to_bits().to_le_bytes());

        let mat = QuantMatrix::new(&block, 1, 256, GgmlType::Q6_K);
        let mut out = [0.0f32; 256];
        mat.dequantize_row(0, &mut out);

        assert_eq!(out[0], d.to_f32() * 1.0 * -27.0);
        assert_eq!(out[16], d.to_f32() * 2.0 * -27.0);
        assert_eq!(out[32], d.to_f32() * 3.0 * -11.0);
        assert_eq!(out[64], d.to_f32() * 5.0 * 5.0);
        assert_eq!(out[96], d.to_f32() * 7.0 * 21.0);
        assert_eq!(out[128], d.to_f32() * 9.0 * -27.0);
        assert_eq!(out[224], d.to_f32() * 15.0 * 21.0);
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_matches_scalar_all_dtypes_and_batches() {
        let mut seed = 0x1234_5678_9ABC_DEF0u64;
        let dtypes = [
            GgmlType::Q8_0,
            GgmlType::Q4_0,
            GgmlType::Q5_0,
            GgmlType::Q4_K,
            GgmlType::Q5_K,
            GgmlType::Q6_K,
            GgmlType::F16,
            GgmlType::BF16,
            GgmlType::F32,
        ];
        let batches = [1, 4, 7, 8, 16, 17];
        let rows = 96;
        let cols = 256;

        for &dtype in &dtypes {
            let weights_raw = make_random_matrix(rows, cols, dtype, &mut seed);
            let mat = QuantMatrix::new(&weights_raw, rows, cols, dtype);

            for &batch in &batches {
                let owned_inputs = make_random_inputs(batch, cols, &mut seed);
                let input_refs: Vec<&[f32]> = owned_inputs.iter().map(|v| v.as_slice()).collect();

                let mut out_scalar = vec![vec![0.0; rows]; batch];
                let mut out_neon = vec![vec![0.0; rows]; batch];
                let mut scalar_refs: Vec<&mut [f32]> =
                    out_scalar.iter_mut().map(|v| v.as_mut_slice()).collect();
                let mut neon_refs: Vec<&mut [f32]> =
                    out_neon.iter_mut().map(|v| v.as_mut_slice()).collect();

                matmul_scalar(&mat, &input_refs, &mut scalar_refs);
                matmul_neon(&mat, &input_refs, &mut neon_refs);

                for b in 0..batch {
                    for r in 0..rows {
                        let a = out_scalar[b][r];
                        let c = out_neon[b][r];
                        let denom = a.abs().max(c.abs()).max(1.0);
                        let rel = (a - c).abs() / denom;
                        assert!(
                            rel < 1e-4,
                            "mismatch dtype={} batch={batch} b={b} r={r}: scalar={a} neon={c} rel={rel}",
                            dtype.name()
                        );
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_sdot_matches_scalar_and_handles_tail_blocks() {
        let mut seed = 0x51A7_C0DE_0042_0007u64;
        for (dtype, cols_list) in [
            (GgmlType::Q4_0, vec![256usize, 224]),
            (GgmlType::Q8_0, vec![256usize, 224]),
            (GgmlType::Q4_K, vec![256usize, 512]),
            (GgmlType::Q6_K, vec![256usize, 512]),
        ] {
            for cols in cols_list {
                let rows = 96;
                let weights_raw = make_random_matrix(rows, cols, dtype, &mut seed);
                let mat = QuantMatrix::new(&weights_raw, rows, cols, dtype);

                for &batch in &[1, 4, 7, 8, 16, 17] {
                    let owned_inputs = make_random_inputs(batch, cols, &mut seed);
                    let input_refs: Vec<&[f32]> =
                        owned_inputs.iter().map(|v| v.as_slice()).collect();

                    let mut out_scalar = vec![vec![0.0; rows]; batch];
                    let mut out_sdot = vec![vec![0.0; rows]; batch];
                    let mut scalar_refs: Vec<&mut [f32]> =
                        out_scalar.iter_mut().map(|v| v.as_mut_slice()).collect();
                    let mut sdot_refs: Vec<&mut [f32]> =
                        out_sdot.iter_mut().map(|v| v.as_mut_slice()).collect();

                    matmul_scalar(&mat, &input_refs, &mut scalar_refs);
                    matmul_neon_sdot(&mat, &input_refs, &mut sdot_refs);

                    for b in 0..batch {
                        let x_norm = owned_inputs[b].iter().map(|v| v * v).sum::<f32>().sqrt();
                        let mut w_row = vec![0.0f32; cols];
                        for r in 0..rows {
                            mat.dequantize_row(r, &mut w_row);
                            let w_norm = w_row.iter().map(|v| v * v).sum::<f32>().sqrt();
                            let a = out_scalar[b][r];
                            let c = out_sdot[b][r];
                            let denom = (w_norm * x_norm).max(a.abs()).max(1.0);
                            let rel = (a - c).abs() / denom;
                            assert!(
                                rel < 5e-3,
                                "sdot mismatch dtype={} cols={cols} batch={batch} b={b} r={r}: scalar={a} sdot={c} rel={rel}",
                                dtype.name()
                            );
                        }
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_matmul_is_zero_ulp_batch_invariant() {
        let mut seed = 0xCAFE_BABE_1337_0001u64;
        let dtypes = [
            GgmlType::Q8_0,
            GgmlType::Q4_0,
            GgmlType::Q5_0,
            GgmlType::Q4_K,
            GgmlType::Q5_K,
            GgmlType::Q6_K,
            GgmlType::F16,
            GgmlType::BF16,
            GgmlType::F32,
        ];
        let rows = 80;
        let cols = 256;
        let max_batch = 17;
        let all_inputs = make_random_inputs(max_batch, cols, &mut seed);

        for &dtype in &dtypes {
            let weights_raw = make_random_matrix(rows, cols, dtype, &mut seed);
            let mat = QuantMatrix::new(&weights_raw, rows, cols, dtype);

            let mut single_outputs = Vec::with_capacity(max_batch);
            for inp in &all_inputs {
                let mut out = vec![0.0f32; rows];
                matmul_neon(&mat, &[inp.as_slice()], &mut [out.as_mut_slice()]);
                single_outputs.push(out);
            }

            for &batch in &[4, 8, 16, 17] {
                let input_refs: Vec<&[f32]> =
                    all_inputs[..batch].iter().map(|v| v.as_slice()).collect();
                let mut batch_outputs = vec![vec![0.0f32; rows]; batch];
                let mut out_refs: Vec<&mut [f32]> =
                    batch_outputs.iter_mut().map(|v| v.as_mut_slice()).collect();
                matmul_neon(&mat, &input_refs, &mut out_refs);

                for b in 0..batch {
                    for r in 0..rows {
                        assert_eq!(
                            single_outputs[b][r].to_bits(),
                            batch_outputs[b][r].to_bits(),
                            "0-ULP violation dtype={} batch={batch} b={b} r={r}",
                            dtype.name()
                        );
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_sdot_is_zero_ulp_batch_invariant() {
        let mut seed = 0xBADC_0FFE_E001_0002u64;
        let max_batch = 17;
        for (dtype, cols) in [
            (GgmlType::Q4_0, 256usize),
            (GgmlType::Q4_0, 224),
            (GgmlType::Q8_0, 256),
            (GgmlType::Q8_0, 224),
            (GgmlType::Q4_K, 256),
            (GgmlType::Q4_K, 512),
            (GgmlType::Q6_K, 256),
            (GgmlType::Q6_K, 512),
        ] {
            let all_inputs = make_random_inputs(max_batch, cols, &mut seed);
            let rows = 80;
            let weights_raw = make_random_matrix(rows, cols, dtype, &mut seed);
            let mat = QuantMatrix::new(&weights_raw, rows, cols, dtype);

            let mut single_outputs = Vec::with_capacity(max_batch);
            for inp in &all_inputs {
                let mut out = vec![0.0f32; rows];
                matmul_neon_sdot(&mat, &[inp.as_slice()], &mut [out.as_mut_slice()]);
                single_outputs.push(out);
            }

            for &batch in &[4, 8, 16, 17] {
                let input_refs: Vec<&[f32]> =
                    all_inputs[..batch].iter().map(|v| v.as_slice()).collect();
                let mut batch_outputs = vec![vec![0.0f32; rows]; batch];
                let mut out_refs: Vec<&mut [f32]> =
                    batch_outputs.iter_mut().map(|v| v.as_mut_slice()).collect();
                matmul_neon_sdot(&mat, &input_refs, &mut out_refs);

                for b in 0..batch {
                    for r in 0..rows {
                        assert_eq!(
                            single_outputs[b][r].to_bits(),
                            batch_outputs[b][r].to_bits(),
                            "SDOT 0-ULP violation dtype={} cols={cols} batch={batch} b={b} r={r}",
                            dtype.name()
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn fused_qkv_swiglu_argmax_match_unfused() {
        let mut seed = 0xF005_ED00_1234_5678u64;
        let cols = 256;
        let q_rows = 96;
        let k_rows = 48;
        let v_rows = 48;
        let ffn_rows = 128;
        let batch = 9;

        // Intentionally mix Q4_K, Q6_K, Q5_0 in the same fused QKV and SwiGLU dispatch!
        let raw_q = make_random_matrix(q_rows, cols, GgmlType::Q4_K, &mut seed);
        let raw_k = make_random_matrix(k_rows, cols, GgmlType::Q4_K, &mut seed);
        let raw_v = make_random_matrix(v_rows, cols, GgmlType::Q6_K, &mut seed);
        let raw_g = make_random_matrix(ffn_rows, cols, GgmlType::Q4_K, &mut seed);
        let raw_u = make_random_matrix(ffn_rows, cols, GgmlType::Q5_0, &mut seed);
        let raw_lm = make_random_matrix(200, cols, GgmlType::Q6_K, &mut seed);

        let wq = QuantMatrix::new(&raw_q, q_rows, cols, GgmlType::Q4_K);
        let wk = QuantMatrix::new(&raw_k, k_rows, cols, GgmlType::Q4_K);
        let wv = QuantMatrix::new(&raw_v, v_rows, cols, GgmlType::Q6_K);
        let wg = QuantMatrix::new(&raw_g, ffn_rows, cols, GgmlType::Q4_K);
        let wu = QuantMatrix::new(&raw_u, ffn_rows, cols, GgmlType::Q5_0);
        let wlm = QuantMatrix::new(&raw_lm, 200, cols, GgmlType::Q6_K);

        let bq: Vec<f32> = (0..q_rows).map(|i| i as f32 * 0.01).collect();
        let bk: Vec<f32> = (0..k_rows).map(|i| -(i as f32) * 0.02).collect();
        let bv: Vec<f32> = (0..v_rows).map(|i| i as f32 * 0.005).collect();

        let owned_inputs = make_random_inputs(batch, cols, &mut seed);
        let input_refs: Vec<&[f32]> = owned_inputs.iter().map(|v| v.as_slice()).collect();
        let mut acts = QuantizedActBatch::new();
        acts.quantize_from(&input_refs);

        let mut ref_q = vec![vec![0.0; q_rows]; batch];
        let mut ref_k = vec![vec![0.0; k_rows]; batch];
        let mut ref_v = vec![vec![0.0; v_rows]; batch];
        batched_matmul(&wq, &input_refs, &mut ref_q.iter_mut().map(|v| v.as_mut_slice()).collect::<Vec<_>>());
        batched_matmul(&wk, &input_refs, &mut ref_k.iter_mut().map(|v| v.as_mut_slice()).collect::<Vec<_>>());
        batched_matmul(&wv, &input_refs, &mut ref_v.iter_mut().map(|v| v.as_mut_slice()).collect::<Vec<_>>());
        for b in 0..batch {
            for r in 0..q_rows {
                ref_q[b][r] += bq[r];
            }
            for r in 0..k_rows {
                ref_k[b][r] += bk[r];
            }
            for r in 0..v_rows {
                ref_v[b][r] += bv[r];
            }
        }

        let mut got_q = vec![vec![0.0; q_rows]; batch];
        let mut got_k = vec![vec![0.0; k_rows]; batch];
        let mut got_v = vec![vec![0.0; v_rows]; batch];
        batched_matmul_qkv(
            &wq,
            &wk,
            &wv,
            Some(&bq),
            Some(&bk),
            Some(&bv),
            &acts,
            &input_refs,
            &mut got_q.iter_mut().map(|v| v.as_mut_slice()).collect::<Vec<_>>(),
            &mut got_k.iter_mut().map(|v| v.as_mut_slice()).collect::<Vec<_>>(),
            &mut got_v.iter_mut().map(|v| v.as_mut_slice()).collect::<Vec<_>>(),
        );
        assert_eq!(ref_q, got_q);
        assert_eq!(ref_k, got_k);
        assert_eq!(ref_v, got_v);

        let mut ref_g = vec![vec![0.0; ffn_rows]; batch];
        let mut ref_u = vec![vec![0.0; ffn_rows]; batch];
        batched_matmul(&wg, &input_refs, &mut ref_g.iter_mut().map(|v| v.as_mut_slice()).collect::<Vec<_>>());
        batched_matmul(&wu, &input_refs, &mut ref_u.iter_mut().map(|v| v.as_mut_slice()).collect::<Vec<_>>());
        for b in 0..batch {
            for r in 0..ffn_rows {
                let g = ref_g[b][r];
                ref_g[b][r] = (g / (1.0 + (-g).exp())) * ref_u[b][r];
            }
        }
        let mut got_sw = vec![vec![0.0; ffn_rows]; batch];
        batched_matmul_swiglu(
            &wg,
            &wu,
            &acts,
            &input_refs,
            &mut got_sw.iter_mut().map(|v| v.as_mut_slice()).collect::<Vec<_>>(),
        );
        assert_eq!(ref_g, got_sw);

        let mut ref_logits = vec![vec![0.0; 200]; batch];
        batched_matmul(
            &wlm,
            &input_refs,
            &mut ref_logits.iter_mut().map(|v| v.as_mut_slice()).collect::<Vec<_>>(),
        );
        let ref_argmax: Vec<u32> = ref_logits
            .iter()
            .map(|row| {
                let mut best_i = 0usize;
                let mut best_v = f32::NEG_INFINITY;
                for (i, &v) in row.iter().enumerate() {
                    if v > best_v {
                        best_v = v;
                        best_i = i;
                    }
                }
                best_i as u32
            })
            .collect();
        let got_argmax = batched_matmul_argmax(&wlm, &input_refs);
        assert_eq!(ref_argmax, got_argmax);
    }

    #[test]
    fn f16_kv_helpers_match_scalar() {
        let a: Vec<f32> = (0..67).map(|i| (i as f32) * 0.11 - 3.5).collect();
        let b: Vec<f32> = (0..67).map(|i| (i as f32) * -0.09 + 2.1).collect();
        let mut b_f16 = vec![0u16; 67];
        f32_slice_to_f16(&b, &mut b_f16);
        for (&orig, &bits) in b.iter().zip(&b_f16) {
            assert_eq!(bits, f16::from_f32(orig).to_bits());
        }

        let expected_dot: f32 = a
            .iter()
            .zip(&b_f16)
            .map(|(&x, &y)| x * f16::from_bits(y).to_f32())
            .sum();
        let got_dot = dot_f32_f16(&a, &b_f16);
        assert!((expected_dot - got_dot).abs() / expected_dot.abs().max(1.0) < 1e-5);

        let mut dst_ref = a.clone();
        let mut dst_got = a.clone();
        for (d, &y) in dst_ref.iter_mut().zip(&b_f16) {
            *d += 0.42 * f16::from_bits(y).to_f32();
        }
        axpy_f32_f16(&mut dst_got, 0.42, &b_f16);
        for (x, y) in dst_ref.iter().zip(&dst_got) {
            assert!((x - y).abs() < 1e-5);
        }
    }

    #[test]
    fn dot_and_axpy_match_scalar() {
        let a: Vec<f32> = (0..131).map(|i| (i as f32) * 0.13 - 8.0).collect();
        let b: Vec<f32> = (0..131).map(|i| (i as f32) * -0.07 + 3.0).collect();
        let expected_dot: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
        let got_dot = dot_f32(&a, &b);
        assert!((expected_dot - got_dot).abs() / expected_dot.abs().max(1.0) < 1e-5);

        let mut dst_ref = a.clone();
        let mut dst_got = a.clone();
        for (d, &s) in dst_ref.iter_mut().zip(&b) {
            *d += 0.37 * s;
        }
        axpy_f32(&mut dst_got, 0.37, &b);
        for (x, y) in dst_ref.iter().zip(&dst_got) {
            assert!((x - y).abs() < 1e-5);
        }
    }
}
