use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use half::f16;
use rayon::prelude::*;

use crate::gguf::GgufFile;
#[cfg(target_os = "macos")]
use crate::metal::{decode_image_rgb_f32, MetalBuffer, MetalCmd, MetalContext, MetalPipeline};
use crate::quant::{batched_matmul, GgmlType, QuantMatrix};

/// Vision encoder hyperparameters parsed from a Gemma-3 SigLIP `mmproj` GGUF file.
#[derive(Debug, Clone)]
pub struct VisionConfig {
    pub projector_type: String,
    pub image_size: usize,
    pub patch_size: usize,
    pub hidden_dim: usize,
    pub ffn_dim: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub proj_dim: usize,
    pub n_merge: usize,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    pub ln_eps: f32,
}

impl VisionConfig {
    #[inline]
    pub fn n_patches_side(&self) -> usize {
        self.image_size / self.patch_size
    }

    #[inline]
    pub fn n_patches(&self) -> usize {
        let s = self.n_patches_side();
        s * s
    }

    #[inline]
    pub fn n_output_side(&self) -> usize {
        self.n_patches_side() / self.n_merge
    }

    #[inline]
    pub fn n_output_tokens(&self) -> usize {
        let s = self.n_output_side();
        s * s
    }

    #[inline]
    pub fn patch_dim(&self) -> usize {
        3 * self.patch_size * self.patch_size
    }

    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, String> {
        let projector_type = gguf
            .get_str("clip.projector_type")
            .unwrap_or("gemma3")
            .to_string();
        if projector_type != "gemma3" {
            return Err(format!(
                "unsupported mmproj projector_type '{projector_type}' (only 'gemma3' SigLIP is supported)"
            ));
        }

        let image_size = gguf
            .get_usize("clip.vision.image_size")
            .ok_or_else(|| "missing metadata 'clip.vision.image_size'".to_string())?;
        let patch_size = gguf
            .get_usize("clip.vision.patch_size")
            .ok_or_else(|| "missing metadata 'clip.vision.patch_size'".to_string())?;
        let hidden_dim = gguf
            .get_usize("clip.vision.embedding_length")
            .ok_or_else(|| "missing metadata 'clip.vision.embedding_length'".to_string())?;
        let ffn_dim = gguf
            .get_usize("clip.vision.feed_forward_length")
            .ok_or_else(|| "missing metadata 'clip.vision.feed_forward_length'".to_string())?;
        let n_layers = gguf
            .get_usize("clip.vision.block_count")
            .ok_or_else(|| "missing metadata 'clip.vision.block_count'".to_string())?;
        let n_heads = gguf
            .get_usize("clip.vision.attention.head_count")
            .ok_or_else(|| "missing metadata 'clip.vision.attention.head_count'".to_string())?;
        let proj_dim = gguf
            .get_usize("clip.vision.projection_dim")
            .ok_or_else(|| "missing metadata 'clip.vision.projection_dim'".to_string())?;
        let ln_eps = gguf
            .get_f32("clip.vision.attention.layer_norm_epsilon")
            .unwrap_or(1e-6);

        let image_mean = read_rgb_triple(gguf, "clip.vision.image_mean", [0.5, 0.5, 0.5]);
        let image_std = read_rgb_triple(gguf, "clip.vision.image_std", [0.5, 0.5, 0.5]);

        if patch_size == 0 || !image_size.is_multiple_of(patch_size) {
            return Err(format!(
                "invalid image_size {image_size} for patch_size {patch_size}"
            ));
        }
        if n_heads == 0 || !hidden_dim.is_multiple_of(n_heads) {
            return Err(format!(
                "hidden_dim {hidden_dim} is not divisible by n_heads {n_heads}"
            ));
        }
        let head_dim = hidden_dim / n_heads;
        let n_merge = 4usize; // Gemma-3 SigLIP always uses 4x4 spatial avg pooling.
        let side = image_size / patch_size;
        if !side.is_multiple_of(n_merge) {
            return Err(format!(
                "patch grid side {side} is not divisible by n_merge {n_merge}"
            ));
        }

        Ok(Self {
            projector_type,
            image_size,
            patch_size,
            hidden_dim,
            ffn_dim,
            n_layers,
            n_heads,
            head_dim,
            proj_dim,
            n_merge,
            image_mean,
            image_std,
            ln_eps,
        })
    }
}

fn read_rgb_triple(gguf: &GgufFile, key: &str, default: [f32; 3]) -> [f32; 3] {
    if let Some(arr) = gguf.metadata.get(key).and_then(|v| v.as_f32_array()) {
        if arr.len() == 3 {
            return [arr[0], arr[1], arr[2]];
        }
    }
    default
}

/// Output of encoding a single image: `[n_output_tokens, proj_dim]` row-major `f32`.
pub struct EncodedImage {
    pub embeddings: Vec<f32>,
    pub n_tokens: usize,
    pub proj_dim: usize,
    pub encode_ms: f64,
}

#[derive(Debug, Clone, Copy)]
struct VisionTensorRef {
    offset: usize,
    byte_len: usize,
    rows: usize,
    cols: usize,
    dtype: GgmlType,
}

impl VisionTensorRef {
    fn from_gguf_2d(gguf: &GgufFile, name: &str) -> Result<Self, String> {
        let info = gguf
            .tensor_info(name)
            .ok_or_else(|| format!("missing mmproj tensor '{name}'"))?;
        if info.dims.len() != 2 {
            return Err(format!(
                "mmproj tensor '{name}' is {}D ({:?}), expected 2D",
                info.dims.len(),
                info.dims
            ));
        }
        let cols = info.dims[0] as usize;
        let rows = info.dims[1] as usize;
        let (offset, byte_len, dtype) = gguf.tensor_range(name)?;
        Ok(Self {
            offset,
            byte_len,
            rows,
            cols,
            dtype,
        })
    }

    #[inline]
    fn as_matrix<'a>(&self, raw: &'a [u8]) -> QuantMatrix<'a> {
        QuantMatrix {
            data: &raw[self.offset..self.offset + self.byte_len],
            rows: self.rows,
            cols: self.cols,
            dtype: self.dtype,
        }
    }
}

struct VisionLayerRefs {
    ln1_w: Vec<f32>,
    ln1_b: Vec<f32>,
    ln2_w: Vec<f32>,
    ln2_b: Vec<f32>,
    wq: VisionTensorRef,
    wk: VisionTensorRef,
    wv: VisionTensorRef,
    wo: VisionTensorRef,
    bq: Vec<f32>,
    bk: Vec<f32>,
    bv: Vec<f32>,
    bo: Vec<f32>,
    w_up: VisionTensorRef,
    b_up: Vec<f32>,
    w_down: VisionTensorRef,
    b_down: Vec<f32>,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
struct MatmulParams {
    rows: u32,
    cols: u32,
    batch: u32,
    has_bias: u32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
struct LayerNormParams {
    dim: u32,
    batch: u32,
    eps: f32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
struct VitAttnParams {
    seq_len: u32,
    n_heads: u32,
    head_dim: u32,
    hidden_dim: u32,
    scale: f32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
struct ElemParams {
    count: u32,
}

#[cfg(target_os = "macos")]
#[derive(Debug, Clone, Copy)]
struct GpuVisionLayer {
    ln1_w_off: usize,
    ln1_b_off: usize,
    ln2_w_off: usize,
    ln2_b_off: usize,
    wq: VisionTensorRef,
    wk: VisionTensorRef,
    wv: VisionTensorRef,
    wo: VisionTensorRef,
    bq_off: usize,
    bk_off: usize,
    bv_off: usize,
    bo_off: usize,
    w_up: VisionTensorRef,
    b_up_off: usize,
    w_down: VisionTensorRef,
    b_down_off: usize,
}

#[cfg(target_os = "macos")]
struct VisionGpu {
    weights_buf: MetalBuffer,
    patch_w_f16_buf: MetalBuffer,
    mm_input_proj_buf: MetalBuffer,
    patch_dim_pad: usize,
    patch_b_off: usize,
    pos_embd_off: usize,
    x_buf: MetalBuffer,
    norm_buf: MetalBuffer,
    x_half_buf: MetalBuffer,
    q_buf: MetalBuffer,
    k_buf: MetalBuffer,
    v_buf: MetalBuffer,
    attn_out_buf: Option<MetalBuffer>,
    proj_out_buf: MetalBuffer,
    ffn_buf: MetalBuffer,
    post_ln_w_off: usize,
    post_ln_b_off: usize,
    gpu_layers: Vec<GpuVisionLayer>,
    p_ln: MetalPipeline,
    p_ln_f16: Option<MetalPipeline>,
    p_add_ln: Option<MetalPipeline>,
    p_add_ln_f16: Option<MetalPipeline>,
    p_gelu: MetalPipeline,
    p_gelu_f16: Option<MetalPipeline>,
    p_gelu_f16_v4: Option<MetalPipeline>,
    p_add: MetalPipeline,
    p_vit_attn: MetalPipeline,
    p_vit_attn_m4: Option<MetalPipeline>,
    p_vit_attn_m4_f16: Option<MetalPipeline>,
    p_vit_attn_m4_h: Option<MetalPipeline>,
    p_cast_f16_v4: MetalPipeline,
    p_mm_f16: MetalPipeline,
    p_mm_f16_m4: Option<MetalPipeline>,
    p_mm_f16_m4_out_f16: Option<MetalPipeline>,
    ctx: Arc<MetalContext>,
}

#[cfg(target_os = "macos")]
impl VisionGpu {
    fn new(
        ctx: Arc<MetalContext>,
        gguf: &GgufFile,
        config: &VisionConfig,
        patch_embd_w: &[f32],
        mm_input_proj_t_f16: &[u8],
    ) -> Result<Self, String> {
        if config.head_dim > 128 || !config.head_dim.is_multiple_of(4) {
            return Err(format!(
                "Metal ViT attention requires head_dim <= 128 and divisible by 4 (got {})",
                config.head_dim
            ));
        }

        let weights_buf = unsafe { ctx.wrap_slice_nocopy(gguf.raw_data())? };

        let n_patches = config.n_patches();
        let h = config.hidden_dim;
        let ffn = config.ffn_dim;
        let patch_dim = config.patch_dim();
        let patch_dim_pad = patch_dim.next_multiple_of(32);
        let out_tokens = config.n_output_tokens();
        let proj_dim = config.proj_dim;

        // Pre-pack `v.patch_embd.weight` [h, patch_dim] -> padded [h, patch_dim_pad] F16 once at load
        // so both Metal 4 (`matmul_tensor_f16_t128`) and Metal 3 (`matmul_mm_f16`) run aligned with zero OOB reads.
        let mut patch_w_f16_host = vec![0u16; h * patch_dim_pad];
        for row in 0..h {
            let src = &patch_embd_w[row * patch_dim..(row + 1) * patch_dim];
            let dst = &mut patch_w_f16_host[row * patch_dim_pad..row * patch_dim_pad + patch_dim];
            for (d, &v) in dst.iter_mut().zip(src.iter()) {
                *d = f16::from_f32(v).to_bits();
            }
        }
        let mut patch_w_f16_buf = ctx.alloc_buffer(h * patch_dim_pad * 2)?;
        patch_w_f16_buf.write_slice(&patch_w_f16_host);

        let mut mm_input_proj_buf = ctx.alloc_buffer(mm_input_proj_t_f16.len())?;
        mm_input_proj_buf.write_slice(mm_input_proj_t_f16);

        let p_ln = ctx.pipeline("layer_norm")?;
        let p_ln_f16 = ctx.pipeline("layer_norm_f16").ok();
        let p_add_ln = ctx.pipeline("add_residual_layer_norm").ok();
        let p_add_ln_f16 = ctx.pipeline("add_residual_layer_norm_f16").ok();
        let p_gelu = ctx.pipeline("gelu_tanh_inplace")?;
        let p_gelu_f16 = ctx.pipeline("gelu_tanh_f16").ok();
        let p_gelu_f16_v4 = ctx.pipeline("gelu_tanh_f16_v4").ok();
        let p_add = ctx.pipeline("add_residual_inplace")?;
        let p_vit_attn = ctx.pipeline("vit_bidirectional_attention")?;
        let p_vit_attn_m4 = if ctx.has_tensor && config.head_dim == 72 {
            ctx.pipeline_m4("fa_vit_tensor_d72").ok()
        } else {
            None
        };
        let p_vit_attn_m4_f16 = if ctx.has_tensor && config.head_dim == 72 {
            ctx.pipeline_m4("fa_vit_tensor_d72_f16").ok()
        } else {
            None
        };
        let p_vit_attn_m4_h = if ctx.has_tensor && config.head_dim == 72 {
            ctx.pipeline_m4("fa_vit_tensor_d72_h").ok()
        } else {
            None
        };
        let p_cast_f16_v4 = ctx.pipeline("cast_f32_to_f16_v4")?;
        let p_mm_f16 = ctx.pipeline("matmul_mm_f16")?;
        let p_mm_f16_m4 = if ctx.has_tensor {
            ctx.pipeline_m4("matmul_tensor_f16_t128").ok()
        } else {
            None
        };
        let p_mm_f16_m4_out_f16 = if ctx.has_tensor {
            ctx.pipeline_m4("matmul_tensor_f16_t128_out_f16").ok()
        } else {
            None
        };

        let use_fp16_qkv = p_vit_attn_m4_h.is_some() && p_mm_f16_m4_out_f16.is_some();
        let attn_writes_f16 = use_fp16_qkv || p_vit_attn_m4_f16.is_some();
        let qkv_elem_bytes = if use_fp16_qkv { 2 } else { 4 };

        let x_buf = ctx.alloc_buffer(n_patches * h * 4)?;
        let norm_buf = ctx.alloc_buffer(n_patches * h * 4)?;
        let x_half_elems = (n_patches * ffn).max(n_patches * patch_dim_pad);
        let x_half_buf = ctx.alloc_buffer(x_half_elems * 2)?;
        let q_buf = ctx.alloc_buffer(n_patches * h * qkv_elem_bytes)?;
        let k_buf = ctx.alloc_buffer(n_patches * h * qkv_elem_bytes)?;
        let v_buf = ctx.alloc_buffer(n_patches * h * qkv_elem_bytes)?;
        let attn_out_buf = if attn_writes_f16 {
            None
        } else {
            Some(ctx.alloc_buffer(n_patches * h * 4)?)
        };
        let proj_out_elems = (n_patches * h).max(out_tokens * proj_dim);
        let proj_out_buf = ctx.alloc_buffer(proj_out_elems * 4)?;
        let ffn_elems = (n_patches * ffn).max(n_patches * patch_dim_pad);
        let ffn_buf = ctx.alloc_buffer(ffn_elems * 4)?;

        let mut gpu_layers = Vec::with_capacity(config.n_layers);
        for i in 0..config.n_layers {
            let p = format!("v.blk.{i}");
            let off_of = |suffix: &str| -> Result<usize, String> {
                Ok(gguf.tensor_range(&format!("{p}.{suffix}"))?.0)
            };
            gpu_layers.push(GpuVisionLayer {
                ln1_w_off: off_of("ln1.weight")?,
                ln1_b_off: off_of("ln1.bias")?,
                ln2_w_off: off_of("ln2.weight")?,
                ln2_b_off: off_of("ln2.bias")?,
                wq: VisionTensorRef::from_gguf_2d(gguf, &format!("{p}.attn_q.weight"))?,
                wk: VisionTensorRef::from_gguf_2d(gguf, &format!("{p}.attn_k.weight"))?,
                wv: VisionTensorRef::from_gguf_2d(gguf, &format!("{p}.attn_v.weight"))?,
                wo: VisionTensorRef::from_gguf_2d(gguf, &format!("{p}.attn_out.weight"))?,
                bq_off: off_of("attn_q.bias")?,
                bk_off: off_of("attn_k.bias")?,
                bv_off: off_of("attn_v.bias")?,
                bo_off: off_of("attn_out.bias")?,
                w_up: VisionTensorRef::from_gguf_2d(gguf, &format!("{p}.ffn_up.weight"))?,
                b_up_off: off_of("ffn_up.bias")?,
                w_down: VisionTensorRef::from_gguf_2d(gguf, &format!("{p}.ffn_down.weight"))?,
                b_down_off: off_of("ffn_down.bias")?,
            });
        }

        let patch_b_off = gguf.tensor_range("v.patch_embd.bias")?.0;
        let pos_embd_off = gguf.tensor_range("v.position_embd.weight")?.0;
        let post_ln_w_off = gguf.tensor_range("v.post_ln.weight")?.0;
        let post_ln_b_off = gguf.tensor_range("v.post_ln.bias")?.0;

        let mut residency = vec![
            weights_buf.raw(),
            patch_w_f16_buf.raw(),
            mm_input_proj_buf.raw(),
            x_buf.raw(),
            norm_buf.raw(),
            x_half_buf.raw(),
            q_buf.raw(),
            k_buf.raw(),
            v_buf.raw(),
            proj_out_buf.raw(),
            ffn_buf.raw(),
        ];
        if let Some(ref ab) = attn_out_buf {
            residency.push(ab.raw());
        }
        ctx.commit_residency(&residency);

        Ok(Self {
            weights_buf,
            patch_w_f16_buf,
            mm_input_proj_buf,
            patch_dim_pad,
            patch_b_off,
            pos_embd_off,
            x_buf,
            norm_buf,
            x_half_buf,
            q_buf,
            k_buf,
            v_buf,
            attn_out_buf,
            proj_out_buf,
            ffn_buf,
            post_ln_w_off,
            post_ln_b_off,
            gpu_layers,
            p_ln,
            p_ln_f16,
            p_add_ln,
            p_add_ln_f16,
            p_gelu,
            p_gelu_f16,
            p_gelu_f16_v4,
            p_add,
            p_vit_attn,
            p_vit_attn_m4,
            p_vit_attn_m4_f16,
            p_vit_attn_m4_h,
            p_cast_f16_v4,
            p_mm_f16,
            p_mm_f16_m4,
            p_mm_f16_m4_out_f16,
            ctx,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_mm_buf(
        &self,
        cmd: &mut MetalCmd,
        w_buf: &MetalBuffer,
        w_off: usize,
        rows: usize,
        cols: usize,
        x_f32_buf: &MetalBuffer,
        bias_off: usize,
        has_bias: bool,
        out_buf: &MetalBuffer,
        batch: usize,
        already_cast: bool,
    ) {
        let params = MatmulParams {
            rows: rows as u32,
            cols: cols as u32,
            batch: batch as u32,
            has_bias: u32::from(has_bias),
        };
        if let Some(ref pso_m4) = self.p_mm_f16_m4 {
            if !already_cast {
                let n4 = (batch * cols) / 4;
                cmd.dispatch(
                    &self.p_cast_f16_v4,
                    &[x_f32_buf.raw(), self.x_half_buf.raw()],
                    &[0, 0],
                    &ElemParams { count: n4 as u32 },
                    (n4.div_ceil(256) as u32, 1, 1),
                    (256, 1, 1),
                );
                cmd.barrier();
            }
            cmd.dispatch(
                pso_m4,
                &[
                    w_buf.raw(),
                    self.x_half_buf.raw(),
                    self.weights_buf.raw(),
                    out_buf.raw(),
                ],
                &[w_off, 0, bias_off, 0],
                &params,
                (rows.div_ceil(64) as u32, batch.div_ceil(128) as u32, 1),
                (32, 4, 1),
            );
        } else {
            cmd.dispatch(
                &self.p_mm_f16,
                &[
                    w_buf.raw(),
                    x_f32_buf.raw(),
                    self.weights_buf.raw(),
                    out_buf.raw(),
                ],
                &[w_off, 0, bias_off, 0],
                &params,
                (rows.div_ceil(64) as u32, batch.div_ceil(64) as u32, 1),
                (32, 4, 1),
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_mm(
        &self,
        cmd: &mut MetalCmd,
        w: VisionTensorRef,
        x_f32_buf: &MetalBuffer,
        bias_off: usize,
        out_buf: &MetalBuffer,
        batch: usize,
        already_cast: bool,
    ) {
        self.encode_mm_buf(
            cmd,
            &self.weights_buf,
            w.offset,
            w.rows,
            w.cols,
            x_f32_buf,
            bias_off,
            true,
            out_buf,
            batch,
            already_cast,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_mm_out_f16(
        &self,
        cmd: &mut MetalCmd,
        pso_m4_out_f16: &MetalPipeline,
        w: VisionTensorRef,
        bias_off: usize,
        out_buf: &MetalBuffer,
        batch: usize,
    ) {
        let params = MatmulParams {
            rows: w.rows as u32,
            cols: w.cols as u32,
            batch: batch as u32,
            has_bias: 1,
        };
        cmd.dispatch(
            pso_m4_out_f16,
            &[
                self.weights_buf.raw(),
                self.x_half_buf.raw(),
                self.weights_buf.raw(),
                out_buf.raw(),
            ],
            &[w.offset, 0, bias_off, 0],
            &params,
            (w.rows.div_ceil(64) as u32, batch.div_ceil(128) as u32, 1),
            (32, 4, 1),
        );
    }

    /// Encode `x_buf += residual` fused with LayerNorm writing `x_half_buf` (M4) or `norm_buf` (M3).
    #[allow(clippy::too_many_arguments)]
    fn encode_add_residual_ln(
        &self,
        cmd: &mut MetalCmd,
        res_buf: &MetalBuffer,
        res_off: usize,
        w_off: usize,
        b_off: usize,
        n: usize,
        h: usize,
        eps: f32,
        out_f16: bool,
    ) {
        let ln_params = LayerNormParams {
            dim: h as u32,
            batch: n as u32,
            eps,
        };
        if out_f16 {
            if let Some(ref p_add_ln_f16) = self.p_add_ln_f16 {
                cmd.dispatch(
                    p_add_ln_f16,
                    &[
                        self.x_buf.raw(),
                        res_buf.raw(),
                        self.weights_buf.raw(),
                        self.weights_buf.raw(),
                        self.x_half_buf.raw(),
                    ],
                    &[0, res_off, w_off, b_off, 0],
                    &ln_params,
                    (n as u32, 1, 1),
                    (32, 8, 1),
                );
                return;
            }
            let total_h = n * h;
            cmd.dispatch(
                &self.p_add,
                &[self.x_buf.raw(), res_buf.raw()],
                &[0, res_off],
                &ElemParams {
                    count: total_h as u32,
                },
                (total_h.div_ceil(256) as u32, 1, 1),
                (256, 1, 1),
            );
            cmd.barrier();
            if let Some(ref p_ln_f16) = self.p_ln_f16 {
                cmd.dispatch(
                    p_ln_f16,
                    &[
                        self.x_buf.raw(),
                        self.weights_buf.raw(),
                        self.weights_buf.raw(),
                        self.x_half_buf.raw(),
                    ],
                    &[0, w_off, b_off, 0],
                    &ln_params,
                    (n as u32, 1, 1),
                    (32, 8, 1),
                );
            } else {
                cmd.dispatch(
                    &self.p_ln,
                    &[
                        self.x_buf.raw(),
                        self.weights_buf.raw(),
                        self.weights_buf.raw(),
                        self.norm_buf.raw(),
                    ],
                    &[0, w_off, b_off, 0],
                    &ln_params,
                    (n as u32, 1, 1),
                    (32, 8, 1),
                );
                cmd.barrier();
                let n4 = total_h / 4;
                cmd.dispatch(
                    &self.p_cast_f16_v4,
                    &[self.norm_buf.raw(), self.x_half_buf.raw()],
                    &[0, 0],
                    &ElemParams { count: n4 as u32 },
                    (n4.div_ceil(256) as u32, 1, 1),
                    (256, 1, 1),
                );
            }
        } else if let Some(ref p_add_ln) = self.p_add_ln {
            cmd.dispatch(
                p_add_ln,
                &[
                    self.x_buf.raw(),
                    res_buf.raw(),
                    self.weights_buf.raw(),
                    self.weights_buf.raw(),
                    self.norm_buf.raw(),
                ],
                &[0, res_off, w_off, b_off, 0],
                &ln_params,
                (n as u32, 1, 1),
                (32, 8, 1),
            );
        } else {
            let total_h = n * h;
            cmd.dispatch(
                &self.p_add,
                &[self.x_buf.raw(), res_buf.raw()],
                &[0, res_off],
                &ElemParams {
                    count: total_h as u32,
                },
                (total_h.div_ceil(256) as u32, 1, 1),
                (256, 1, 1),
            );
            cmd.barrier();
            cmd.dispatch(
                &self.p_ln,
                &[
                    self.x_buf.raw(),
                    self.weights_buf.raw(),
                    self.weights_buf.raw(),
                    self.norm_buf.raw(),
                ],
                &[0, w_off, b_off, 0],
                &ln_params,
                (n as u32, 1, 1),
                (32, 8, 1),
            );
        }
    }

    /// Full GPU Gemma-3 SigLIP forward pass:
    /// parallel patch extraction -> GPU patch_embd + pos_embd -> 27 fused ViT layers + post_ln
    /// -> zero-copy UMA parallel 4x4 avg-pool + RMSNorm -> GPU mm_input_proj.
    fn encode_chw_gpu(
        &mut self,
        config: &VisionConfig,
        chw: &[f32],
        mm_soft_emb_norm_w: &[f32],
    ) -> Result<Vec<f32>, String> {
        let img = config.image_size;
        let psize = config.patch_size;
        let side = config.n_patches_side();
        let n = config.n_patches();
        let patch_dim = config.patch_dim();
        let patch_dim_pad = self.patch_dim_pad;
        let h = config.hidden_dim;
        let ffn = config.ffn_dim;
        let eps = config.ln_eps;
        let attn_scale = 1.0 / (config.head_dim as f32).sqrt();
        let plane = img * img;
        let is_m4 = self.p_mm_f16_m4.is_some();

        // 1. Parallel patch extraction directly into GPU UMA buffer (zero intermediate Vec).
        if is_m4 {
            let dst_all = self.x_half_buf.as_mut_slice::<u16>(n * patch_dim_pad);
            dst_all
                .par_chunks_mut(patch_dim_pad)
                .enumerate()
                .for_each(|(p_idx, dst)| {
                    let py = p_idx / side;
                    let px = p_idx % side;
                    let mut k = 0usize;
                    for c in 0..3 {
                        let c_base = c * plane;
                        for dy in 0..psize {
                            let row_base = c_base + (py * psize + dy) * img + px * psize;
                            for dx in 0..psize {
                                dst[k] = f16::from_f32(chw[row_base + dx]).to_bits();
                                k += 1;
                            }
                        }
                    }
                    dst[patch_dim..patch_dim_pad].fill(0);
                });
        } else {
            let dst_all = self.ffn_buf.as_mut_slice::<f32>(n * patch_dim_pad);
            dst_all
                .par_chunks_mut(patch_dim_pad)
                .enumerate()
                .for_each(|(p_idx, dst)| {
                    let py = p_idx / side;
                    let px = p_idx % side;
                    let mut k = 0usize;
                    for c in 0..3 {
                        let c_base = c * plane;
                        for dy in 0..psize {
                            let row_base = c_base + (py * psize + dy) * img + px * psize;
                            dst[k..k + psize].copy_from_slice(&chw[row_base..row_base + psize]);
                            k += psize;
                        }
                    }
                    dst[patch_dim..patch_dim_pad].fill(0.0);
                });
        }

        // 2. Single command buffer: GPU patch_embd + fused pos_embd/LN + 27 ViT layers + post_ln.
        let use_fp16_qkv =
            self.p_vit_attn_m4_h.is_some() && self.p_mm_f16_m4_out_f16.is_some();
        let vit_params = VitAttnParams {
            seq_len: n as u32,
            n_heads: config.n_heads as u32,
            head_dim: config.head_dim as u32,
            hidden_dim: h as u32,
            scale: attn_scale,
        };

        let mut cmd = self.ctx.begin_cmd()?;

        // GPU patch embedding projection (`patch_w_f16_buf` + `v.patch_embd.bias` -> `x_buf`).
        self.encode_mm_buf(
            &mut cmd,
            &self.patch_w_f16_buf,
            0,
            h,
            patch_dim_pad,
            &self.ffn_buf,
            self.patch_b_off,
            true,
            &self.x_buf,
            n,
            true,
        );
        cmd.barrier();

        if let Some(first) = self.gpu_layers.first() {
            // Fuse `x_buf += pos_embd` with layer 0's `ln1` (+ f16 cast on M4).
            self.encode_add_residual_ln(
                &mut cmd,
                &self.weights_buf,
                self.pos_embd_off,
                first.ln1_w_off,
                first.ln1_b_off,
                n,
                h,
                eps,
                is_m4,
            );
            cmd.barrier();
        } else {
            self.encode_add_residual_ln(
                &mut cmd,
                &self.weights_buf,
                self.pos_embd_off,
                self.post_ln_w_off,
                self.post_ln_b_off,
                n,
                h,
                eps,
                false,
            );
        }

        let n_layers = self.gpu_layers.len();
        for i in 0..n_layers {
            let layer = self.gpu_layers[i];

            // Q, K, V projections (concurrent in one encoder, zero barrier between them).
            if use_fp16_qkv {
                let pso_out_f16 = self.p_mm_f16_m4_out_f16.as_ref().unwrap();
                self.encode_mm_out_f16(&mut cmd, pso_out_f16, layer.wq, layer.bq_off, &self.q_buf, n);
                self.encode_mm_out_f16(&mut cmd, pso_out_f16, layer.wk, layer.bk_off, &self.k_buf, n);
                self.encode_mm_out_f16(&mut cmd, pso_out_f16, layer.wv, layer.bv_off, &self.v_buf, n);
            } else {
                self.encode_mm(&mut cmd, layer.wq, &self.norm_buf, layer.bq_off, &self.q_buf, n, true);
                self.encode_mm(&mut cmd, layer.wk, &self.norm_buf, layer.bk_off, &self.k_buf, n, true);
                self.encode_mm(&mut cmd, layer.wv, &self.norm_buf, layer.bv_off, &self.v_buf, n, true);
            }
            cmd.barrier();

            // Bidirectional multi-head self-attention (prefers FP16-QKV -> FP16 out on Metal 4).
            let attn_wrote_f16 = if use_fp16_qkv {
                let pso_fa_h = self.p_vit_attn_m4_h.as_ref().unwrap();
                cmd.dispatch(
                    pso_fa_h,
                    &[
                        self.q_buf.raw(),
                        self.k_buf.raw(),
                        self.v_buf.raw(),
                        self.x_half_buf.raw(),
                    ],
                    &[0, 0, 0, 0],
                    &vit_params,
                    (config.n_heads as u32, n.div_ceil(32) as u32, 1),
                    (32, 4, 1),
                );
                true
            } else if let Some(ref pso_fa_f16) = self.p_vit_attn_m4_f16 {
                cmd.dispatch(
                    pso_fa_f16,
                    &[
                        self.q_buf.raw(),
                        self.k_buf.raw(),
                        self.v_buf.raw(),
                        self.x_half_buf.raw(),
                    ],
                    &[0, 0, 0, 0],
                    &vit_params,
                    (config.n_heads as u32, n.div_ceil(32) as u32, 1),
                    (32, 4, 1),
                );
                true
            } else {
                let ab = self.attn_out_buf.as_ref().unwrap();
                if let Some(ref pso_fa_m4) = self.p_vit_attn_m4 {
                    cmd.dispatch(
                        pso_fa_m4,
                        &[
                            self.q_buf.raw(),
                            self.k_buf.raw(),
                            self.v_buf.raw(),
                            ab.raw(),
                        ],
                        &[0, 0, 0, 0],
                        &vit_params,
                        (config.n_heads as u32, n.div_ceil(32) as u32, 1),
                        (32, 4, 1),
                    );
                } else {
                    cmd.dispatch(
                        &self.p_vit_attn,
                        &[
                            self.q_buf.raw(),
                            self.k_buf.raw(),
                            self.v_buf.raw(),
                            ab.raw(),
                        ],
                        &[0, 0, 0, 0],
                        &vit_params,
                        (config.n_heads as u32, n.div_ceil(8) as u32, 1),
                        (32, 8, 1),
                    );
                }
                false
            };
            cmd.barrier();

            // Output projection `wo`.
            if attn_wrote_f16 {
                self.encode_mm(&mut cmd, layer.wo, &self.norm_buf, layer.bo_off, &self.proj_out_buf, n, true);
            } else {
                let ab = self.attn_out_buf.as_ref().unwrap();
                self.encode_mm(&mut cmd, layer.wo, ab, layer.bo_off, &self.proj_out_buf, n, false);
            }
            cmd.barrier();

            // Fused residual add + pre-FFN LayerNorm (`ln2`) (+ f16 cast on M4).
            self.encode_add_residual_ln(
                &mut cmd,
                &self.proj_out_buf,
                0,
                layer.ln2_w_off,
                layer.ln2_b_off,
                n,
                h,
                eps,
                is_m4,
            );
            cmd.barrier();

            // FFN up projection.
            self.encode_mm(&mut cmd, layer.w_up, &self.norm_buf, layer.b_up_off, &self.ffn_buf, n, is_m4);
            cmd.barrier();

            // Clamped GELU-tanh (fused directly into `x_half_buf` on M4, saving 140 MB/layer traffic).
            let total_ffn = n * ffn;
            let gelu_wrote_f16 = if is_m4 {
                if total_ffn.is_multiple_of(4) {
                    if let Some(ref p_g4) = self.p_gelu_f16_v4 {
                        let n4 = total_ffn / 4;
                        cmd.dispatch(
                            p_g4,
                            &[self.ffn_buf.raw(), self.x_half_buf.raw()],
                            &[0, 0],
                            &ElemParams { count: n4 as u32 },
                            (n4.div_ceil(256) as u32, 1, 1),
                            (256, 1, 1),
                        );
                        true
                    } else if let Some(ref p_g) = self.p_gelu_f16 {
                        cmd.dispatch(
                            p_g,
                            &[self.ffn_buf.raw(), self.x_half_buf.raw()],
                            &[0, 0],
                            &ElemParams {
                                count: total_ffn as u32,
                            },
                            (total_ffn.div_ceil(256) as u32, 1, 1),
                            (256, 1, 1),
                        );
                        true
                    } else {
                        cmd.dispatch(
                            &self.p_gelu,
                            &[self.ffn_buf.raw()],
                            &[0],
                            &ElemParams {
                                count: total_ffn as u32,
                            },
                            (total_ffn.div_ceil(256) as u32, 1, 1),
                            (256, 1, 1),
                        );
                        false
                    }
                } else if let Some(ref p_g) = self.p_gelu_f16 {
                    cmd.dispatch(
                        p_g,
                        &[self.ffn_buf.raw(), self.x_half_buf.raw()],
                        &[0, 0],
                        &ElemParams {
                            count: total_ffn as u32,
                        },
                        (total_ffn.div_ceil(256) as u32, 1, 1),
                        (256, 1, 1),
                    );
                    true
                } else {
                    cmd.dispatch(
                        &self.p_gelu,
                        &[self.ffn_buf.raw()],
                        &[0],
                        &ElemParams {
                            count: total_ffn as u32,
                        },
                        (total_ffn.div_ceil(256) as u32, 1, 1),
                        (256, 1, 1),
                    );
                    false
                }
            } else {
                cmd.dispatch(
                    &self.p_gelu,
                    &[self.ffn_buf.raw()],
                    &[0],
                    &ElemParams {
                        count: total_ffn as u32,
                    },
                    (total_ffn.div_ceil(256) as u32, 1, 1),
                    (256, 1, 1),
                );
                false
            };
            cmd.barrier();

            // FFN down projection.
            self.encode_mm(
                &mut cmd,
                layer.w_down,
                &self.ffn_buf,
                layer.b_down_off,
                &self.proj_out_buf,
                n,
                gelu_wrote_f16,
            );
            cmd.barrier();

            // Fuse residual add with NEXT layer's `ln1` (or final `post_ln` on last layer).
            if i + 1 < n_layers {
                let next = self.gpu_layers[i + 1];
                self.encode_add_residual_ln(
                    &mut cmd,
                    &self.proj_out_buf,
                    0,
                    next.ln1_w_off,
                    next.ln1_b_off,
                    n,
                    h,
                    eps,
                    is_m4,
                );
                cmd.barrier();
            } else {
                self.encode_add_residual_ln(
                    &mut cmd,
                    &self.proj_out_buf,
                    0,
                    self.post_ln_w_off,
                    self.post_ln_b_off,
                    n,
                    h,
                    eps,
                    false,
                );
            }
        }

        cmd.commit_and_wait()?;

        // 3. Zero-copy UMA parallel 4x4 avg-pool + RMSNorm -> GPU `mm_input_proj`.
        let out_side = config.n_output_side();
        let merge = config.n_merge;
        let out_tokens = config.n_output_tokens();
        let proj_dim = config.proj_dim;
        let inv_area = 1.0 / ((merge * merge) as f32);

        {
            let vit_out = self.norm_buf.as_slice::<f32>(n * h);
            if is_m4 {
                let pooled_f16 = self.x_half_buf.as_mut_slice::<u16>(out_tokens * h);
                pooled_f16
                    .par_chunks_mut(h)
                    .enumerate()
                    .for_each_init(
                        || vec![0.0f32; h],
                        |acc, (ot, dst)| {
                            let oy = ot / out_side;
                            let ox = ot % out_side;
                            acc.fill(0.0);
                            for dy in 0..merge {
                                let py = oy * merge + dy;
                                for dx in 0..merge {
                                    let px = ox * merge + dx;
                                    let src = &vit_out[(py * side + px) * h..(py * side + px + 1) * h];
                                    for d in 0..h {
                                        acc[d] += src[d];
                                    }
                                }
                            }
                            let mut sum_sq = 0.0f32;
                            for val in acc.iter_mut() {
                                *val *= inv_area;
                                sum_sq += *val * *val;
                            }
                            let scale = 1.0 / (sum_sq / (h as f32) + eps).sqrt();
                            for d in 0..h {
                                dst[d] = f16::from_f32(acc[d] * scale * mm_soft_emb_norm_w[d]).to_bits();
                            }
                        },
                    );
            } else {
                let pooled_f32 = self.x_buf.as_mut_slice::<f32>(out_tokens * h);
                pooled_f32
                    .par_chunks_mut(h)
                    .enumerate()
                    .for_each(|(ot, dst)| {
                        let oy = ot / out_side;
                        let ox = ot % out_side;
                        dst.fill(0.0);
                        for dy in 0..merge {
                            let py = oy * merge + dy;
                            for dx in 0..merge {
                                let px = ox * merge + dx;
                                let src = &vit_out[(py * side + px) * h..(py * side + px + 1) * h];
                                for d in 0..h {
                                    dst[d] += src[d];
                                }
                            }
                        }
                        let mut sum_sq = 0.0f32;
                        for val in dst.iter_mut() {
                            *val *= inv_area;
                            sum_sq += *val * *val;
                        }
                        let scale = 1.0 / (sum_sq / (h as f32) + eps).sqrt();
                        for (d, val) in dst.iter_mut().enumerate() {
                            *val = *val * scale * mm_soft_emb_norm_w[d];
                        }
                    });
            }
        }

        let mut cmd_proj = self.ctx.begin_cmd()?;
        self.encode_mm_buf(
            &mut cmd_proj,
            &self.mm_input_proj_buf,
            0,
            proj_dim,
            h,
            &self.x_buf,
            0,
            false,
            &self.proj_out_buf,
            out_tokens,
            is_m4,
        );
        cmd_proj.commit_and_wait()?;
        Ok(self.proj_out_buf.as_slice::<f32>(out_tokens * proj_dim).to_vec())
    }
}

/// Scratch Gemma-3 SigLIP vision encoder (`mmproj`).
///
/// Field order matters on macOS: `gpu` MUST be declared before `gguf` so Metal releases its
/// zero-copy mmap buffer handle before `gguf`'s `Mmap` is unmapped.
pub struct VisionEncoder {
    #[cfg(target_os = "macos")]
    gpu: Option<VisionGpu>,
    pub config: VisionConfig,
    pub model_name: String,
    patch_embd_w_ref: VisionTensorRef,
    patch_embd_b: Vec<f32>,
    pos_embd: Vec<f32>,
    post_ln_w: Vec<f32>,
    post_ln_b: Vec<f32>,
    mm_soft_emb_norm_w: Vec<f32>,
    /// Pre-transposed `mm.input_projection.weight` stored row-major as `[proj_dim, hidden_dim]` F16.
    mm_input_proj_t_f16: Vec<u8>,
    layers: Vec<VisionLayerRefs>,
    gguf: GgufFile,
}

impl VisionEncoder {
    pub fn open<P: AsRef<Path>>(
        path: P,
        #[cfg(target_os = "macos")] metal_ctx: Option<Arc<MetalContext>>,
    ) -> Result<Self, String> {
        let model_name = path
            .as_ref()
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "mmproj".to_string());
        let gguf = GgufFile::open(path)?;
        Self::from_gguf(
            gguf,
            model_name,
            #[cfg(target_os = "macos")]
            metal_ctx,
        )
    }

    pub fn from_gguf(
        gguf: GgufFile,
        model_name: String,
        #[cfg(target_os = "macos")] metal_ctx: Option<Arc<MetalContext>>,
    ) -> Result<Self, String> {
        let config = VisionConfig::from_gguf(&gguf)?;
        let (pw_off, pw_len, pw_dtype) = gguf.tensor_range("v.patch_embd.weight")?;
        let patch_embd_w_ref = VisionTensorRef {
            offset: pw_off,
            byte_len: pw_len,
            rows: config.hidden_dim,
            cols: config.patch_dim(),
            dtype: pw_dtype,
        };
        let patch_embd_w = gguf.tensor_f32("v.patch_embd.weight")?;
        let patch_embd_b = gguf.tensor_f32("v.patch_embd.bias")?;
        let pos_embd = gguf.tensor_f32("v.position_embd.weight")?;
        let post_ln_w = gguf.tensor_f32("v.post_ln.weight")?;
        let post_ln_b = gguf.tensor_f32("v.post_ln.bias")?;
        let mm_soft_emb_norm_w = gguf.tensor_f32("mm.soft_emb_norm.weight")?;

        // Verify `mm.input_projection.weight` shape `[proj_dim, hidden_dim]` and pre-transpose
        // to `[hidden_dim, proj_dim]` GGML (`rows = proj_dim, cols = hidden_dim`) for matmul.
        let proj_info = gguf
            .tensor_info("mm.input_projection.weight")
            .ok_or_else(|| "missing mmproj tensor 'mm.input_projection.weight'".to_string())?;
        if proj_info.dims.len() != 2 {
            return Err(format!(
                "mm.input_projection.weight is {}D ({:?}), expected 2D",
                proj_info.dims.len(),
                proj_info.dims
            ));
        }
        let ne0 = proj_info.dims[0] as usize;
        let ne1 = proj_info.dims[1] as usize;
        let proj_raw_f32 = gguf.tensor_f32("mm.input_projection.weight")?;
        let mut mm_input_proj_t_f16 = vec![0u8; config.proj_dim * config.hidden_dim * 2];
        if ne0 == config.proj_dim && ne1 == config.hidden_dim {
            // Transpose [hidden_dim, proj_dim] -> [proj_dim, hidden_dim].
            for i in 0..config.hidden_dim {
                for j in 0..config.proj_dim {
                    let bits = f16::from_f32(proj_raw_f32[i * config.proj_dim + j]).to_bits();
                    let dst = (j * config.hidden_dim + i) * 2;
                    mm_input_proj_t_f16[dst..dst + 2].copy_from_slice(&bits.to_le_bytes());
                }
            }
        } else if ne0 == config.hidden_dim && ne1 == config.proj_dim {
            // Already [proj_dim, hidden_dim].
            for (idx, &v) in proj_raw_f32.iter().enumerate() {
                let bits = f16::from_f32(v).to_bits();
                let dst = idx * 2;
                mm_input_proj_t_f16[dst..dst + 2].copy_from_slice(&bits.to_le_bytes());
            }
        } else {
            return Err(format!(
                "unexpected mm.input_projection.weight shape [{ne0}, {ne1}] (expected [{}, {}])",
                config.proj_dim, config.hidden_dim
            ));
        }

        let mut layers = Vec::with_capacity(config.n_layers);
        for i in 0..config.n_layers {
            let p = format!("v.blk.{i}");
            layers.push(VisionLayerRefs {
                ln1_w: gguf.tensor_f32(&format!("{p}.ln1.weight"))?,
                ln1_b: gguf.tensor_f32(&format!("{p}.ln1.bias"))?,
                ln2_w: gguf.tensor_f32(&format!("{p}.ln2.weight"))?,
                ln2_b: gguf.tensor_f32(&format!("{p}.ln2.bias"))?,
                wq: VisionTensorRef::from_gguf_2d(&gguf, &format!("{p}.attn_q.weight"))?,
                wk: VisionTensorRef::from_gguf_2d(&gguf, &format!("{p}.attn_k.weight"))?,
                wv: VisionTensorRef::from_gguf_2d(&gguf, &format!("{p}.attn_v.weight"))?,
                wo: VisionTensorRef::from_gguf_2d(&gguf, &format!("{p}.attn_out.weight"))?,
                bq: gguf.tensor_f32(&format!("{p}.attn_q.bias"))?,
                bk: gguf.tensor_f32(&format!("{p}.attn_k.bias"))?,
                bv: gguf.tensor_f32(&format!("{p}.attn_v.bias"))?,
                bo: gguf.tensor_f32(&format!("{p}.attn_out.bias"))?,
                w_up: VisionTensorRef::from_gguf_2d(&gguf, &format!("{p}.ffn_up.weight"))?,
                b_up: gguf.tensor_f32(&format!("{p}.ffn_up.bias"))?,
                w_down: VisionTensorRef::from_gguf_2d(&gguf, &format!("{p}.ffn_down.weight"))?,
                b_down: gguf.tensor_f32(&format!("{p}.ffn_down.bias"))?,
            });
        }

        #[cfg(target_os = "macos")]
        let gpu = match metal_ctx {
            Some(ctx) => match VisionGpu::new(
                ctx,
                &gguf,
                &config,
                &patch_embd_w,
                &mm_input_proj_t_f16,
            ) {
                Ok(g) => Some(g),
                Err(e) => {
                    eprintln!("[ferrum-vision] Metal init failed ({e}); falling back to CPU");
                    None
                }
            },
            None => None,
        };
        let _ = patch_embd_w;

        Ok(Self {
            #[cfg(target_os = "macos")]
            gpu,
            config,
            model_name,
            patch_embd_w_ref,
            patch_embd_b,
            pos_embd,
            post_ln_w,
            post_ln_b,
            mm_soft_emb_norm_w,
            mm_input_proj_t_f16,
            layers,
            gguf,
        })
    }

    pub fn is_metal(&self) -> bool {
        #[cfg(target_os = "macos")]
        {
            self.gpu.is_some()
        }
        #[cfg(not(target_os = "macos"))]
        {
            false
        }
    }

    /// Decode raw image bytes (PNG/JPEG/WebP/HEIC/TIFF/GIF) and encode into Gemma-3 soft tokens.
    pub fn encode_image_bytes(&mut self, bytes: &[u8]) -> Result<EncodedImage, String> {
        let t0 = Instant::now();
        let chw = self.decode_to_chw(bytes)?;
        let out = self.encode_chw(&chw)?;
        let encode_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(EncodedImage {
            embeddings: out,
            n_tokens: self.config.n_output_tokens(),
            proj_dim: self.config.proj_dim,
            encode_ms,
        })
    }

    /// Read an image file from disk and encode into Gemma-3 soft tokens.
    pub fn encode_image_file<P: AsRef<Path>>(&mut self, path: P) -> Result<EncodedImage, String> {
        let bytes = std::fs::read(path.as_ref()).map_err(|e| {
            format!(
                "failed to read image '{}': {e}",
                path.as_ref().display()
            )
        })?;
        self.encode_image_bytes(&bytes)
    }

    fn decode_to_chw(&self, bytes: &[u8]) -> Result<Vec<f32>, String> {
        #[cfg(target_os = "macos")]
        {
            decode_image_rgb_f32(
                bytes,
                self.config.image_size as u32,
                self.config.image_size as u32,
                self.config.image_mean,
                self.config.image_std,
            )
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = bytes;
            Err("native image decoding currently requires macOS ImageIO".to_string())
        }
    }

    /// Encode a pre-decoded planar CHW `[3, image_size, image_size]` tensor into `[n_output_tokens, proj_dim]`.
    pub fn encode_chw(&mut self, chw: &[f32]) -> Result<Vec<f32>, String> {
        let img = self.config.image_size;
        assert_eq!(chw.len(), 3 * img * img);

        // Full Metal GPU fast path: patch extraction -> GPU patch_embd -> 27 ViT layers -> GPU projector.
        #[cfg(target_os = "macos")]
        if let Some(ref mut gpu) = self.gpu {
            return gpu.encode_chw_gpu(&self.config, chw, &self.mm_soft_emb_norm_w);
        }

        let psize = self.config.patch_size;
        let side = self.config.n_patches_side();
        let n_patches = self.config.n_patches();
        let patch_dim = self.config.patch_dim();
        let h = self.config.hidden_dim;

        // Extract patches in CHW order [n_patches, 3 * psize * psize] in parallel.
        let plane = img * img;
        let mut patches = vec![0.0f32; n_patches * patch_dim];
        patches
            .par_chunks_mut(patch_dim)
            .enumerate()
            .for_each(|(p_idx, dst)| {
                let py = p_idx / side;
                let px = p_idx % side;
                let mut k = 0usize;
                for c in 0..3 {
                    let c_base = c * plane;
                    for dy in 0..psize {
                        let row_base = c_base + (py * psize + dy) * img + px * psize;
                        dst[k..k + psize].copy_from_slice(&chw[row_base..row_base + psize]);
                        k += psize;
                    }
                }
            });

        // Patch embedding projection (SIMD batched_matmul) + bias + learned positional embedding.
        let mut hidden = vec![0.0f32; n_patches * h];
        let patch_mat = self.patch_embd_w_ref.as_matrix(self.gguf.raw_data());
        let patch_in_refs: Vec<&[f32]> = (0..n_patches)
            .map(|i| &patches[i * patch_dim..(i + 1) * patch_dim])
            .collect();
        let mut hidden_out_refs: Vec<&mut [f32]> = hidden.chunks_mut(h).collect();
        batched_matmul(&patch_mat, &patch_in_refs, &mut hidden_out_refs);
        let patch_b = &self.patch_embd_b;
        let pos_e = &self.pos_embd;
        hidden
            .par_chunks_mut(h)
            .enumerate()
            .for_each(|(p_idx, out_row)| {
                let pos_row = &pos_e[p_idx * h..(p_idx + 1) * h];
                for d in 0..h {
                    out_row[d] += patch_b[d] + pos_row[d];
                }
            });

        let vit_out = self.run_vit_cpu(&hidden);
        Ok(self.project_gemma3(&vit_out))
    }

    fn run_vit_cpu(&self, hidden_in: &[f32]) -> Vec<f32> {
        let n = self.config.n_patches();
        let h = self.config.hidden_dim;
        let ffn = self.config.ffn_dim;
        let n_heads = self.config.n_heads;
        let head_dim = self.config.head_dim;
        let eps = self.config.ln_eps;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let raw = self.gguf.raw_data();

        let mut x = hidden_in.to_vec();
        let mut norm = vec![0.0f32; n * h];
        let mut q = vec![0.0f32; n * h];
        let mut k = vec![0.0f32; n * h];
        let mut v = vec![0.0f32; n * h];
        let mut attn_out = vec![0.0f32; n * h];
        let mut proj = vec![0.0f32; n * h];
        let mut ffn_buf = vec![0.0f32; n * ffn];

        for layer in &self.layers {
            layer_norm_batch(&x, &layer.ln1_w, &layer.ln1_b, n, h, eps, &mut norm);

            matmul_bias_cpu(&layer.wq.as_matrix(raw), &norm, &layer.bq, n, h, h, &mut q);
            matmul_bias_cpu(&layer.wk.as_matrix(raw), &norm, &layer.bk, n, h, h, &mut k);
            matmul_bias_cpu(&layer.wv.as_matrix(raw), &norm, &layer.bv, n, h, h, &mut v);

            // Bidirectional multi-head self-attention.
            attn_out
                .par_chunks_mut(h)
                .enumerate()
                .for_each(|(qi, out_row)| {
                    let q_row = &q[qi * h..(qi + 1) * h];
                    let mut scores = vec![0.0f32; n];
                    for head in 0..n_heads {
                        let hoff = head * head_dim;
                        let qh = &q_row[hoff..hoff + head_dim];
                        let mut max_s = f32::NEG_INFINITY;
                        for (ki, score_slot) in scores.iter_mut().enumerate() {
                            let kh = &k[ki * h + hoff..ki * h + hoff + head_dim];
                            let mut s = 0.0f32;
                            for d in 0..head_dim {
                                s += qh[d] * kh[d];
                            }
                            s *= scale;
                            *score_slot = s;
                            if s > max_s {
                                max_s = s;
                            }
                        }
                        let mut sum_e = 0.0f32;
                        for s in &mut scores {
                            let e = (*s - max_s).exp();
                            *s = e;
                            sum_e += e;
                        }
                        let inv_s = 1.0 / sum_e;
                        let oh = &mut out_row[hoff..hoff + head_dim];
                        oh.fill(0.0);
                        for (ki, &e) in scores.iter().enumerate() {
                            let prob = e * inv_s;
                            let vh = &v[ki * h + hoff..ki * h + hoff + head_dim];
                            for d in 0..head_dim {
                                oh[d] += prob * vh[d];
                            }
                        }
                    }
                });

            matmul_bias_cpu(&layer.wo.as_matrix(raw), &attn_out, &layer.bo, n, h, h, &mut proj);
            for (dst, &src) in x.iter_mut().zip(proj.iter()) {
                *dst += src;
            }

            layer_norm_batch(&x, &layer.ln2_w, &layer.ln2_b, n, h, eps, &mut norm);
            matmul_bias_cpu(&layer.w_up.as_matrix(raw), &norm, &layer.b_up, n, h, ffn, &mut ffn_buf);
            for val in &mut ffn_buf {
                let g = *val;
                let t = 0.797_884_6 * (g + 0.044_715 * g * g * g);
                *val = 0.5 * g * (1.0 + t.clamp(-10.0, 10.0).tanh());
            }
            matmul_bias_cpu(&layer.w_down.as_matrix(raw), &ffn_buf, &layer.b_down, n, ffn, h, &mut proj);
            for (dst, &src) in x.iter_mut().zip(proj.iter()) {
                *dst += src;
            }
        }

        layer_norm_batch(&x, &self.post_ln_w, &self.post_ln_b, n, h, eps, &mut norm);
        norm
    }

    /// Gemma-3 projector: 4x4 spatial avg_pool2d -> RMSNorm * mm.soft_emb_norm -> Linear.
    fn project_gemma3(&self, vit_out: &[f32]) -> Vec<f32> {
        let side = self.config.n_patches_side();
        let out_side = self.config.n_output_side();
        let merge = self.config.n_merge;
        let h = self.config.hidden_dim;
        let out_tokens = self.config.n_output_tokens();
        let proj_dim = self.config.proj_dim;
        let inv_area = 1.0 / ((merge * merge) as f32);

        // 4x4 average pooling over [side, side, h] -> [out_tokens, h] + RMSNorm in parallel.
        let mut pooled = vec![0.0f32; out_tokens * h];
        let soft_w = &self.mm_soft_emb_norm_w;
        let ln_eps = self.config.ln_eps;
        pooled
            .par_chunks_mut(h)
            .enumerate()
            .for_each(|(ot, dst)| {
                let oy = ot / out_side;
                let ox = ot % out_side;
                for dy in 0..merge {
                    let py = oy * merge + dy;
                    for dx in 0..merge {
                        let px = ox * merge + dx;
                        let src = &vit_out[(py * side + px) * h..(py * side + px + 1) * h];
                        for d in 0..h {
                            dst[d] += src[d];
                        }
                    }
                }
                let mut sum_sq = 0.0f32;
                for val in dst.iter_mut() {
                    *val *= inv_area;
                    sum_sq += *val * *val;
                }
                let scale = 1.0 / (sum_sq / (h as f32) + ln_eps).sqrt();
                for (d, val) in dst.iter_mut().enumerate() {
                    *val = *val * scale * soft_w[d];
                }
            });

        let proj_mat = QuantMatrix::new(
            &self.mm_input_proj_t_f16,
            proj_dim,
            h,
            GgmlType::F16,
        );
        let in_refs: Vec<&[f32]> = (0..out_tokens).map(|i| &pooled[i * h..(i + 1) * h]).collect();
        let mut out = vec![0.0f32; out_tokens * proj_dim];
        let mut out_refs: Vec<&mut [f32]> = out.chunks_mut(proj_dim).collect();
        batched_matmul(&proj_mat, &in_refs, &mut out_refs);
        out
    }
}

fn layer_norm_batch(
    x: &[f32],
    w: &[f32],
    b: &[f32],
    _batch: usize,
    dim: usize,
    eps: f32,
    out: &mut [f32],
) {
    out.par_chunks_mut(dim)
        .enumerate()
        .for_each(|(row, dst)| {
            let src = &x[row * dim..(row + 1) * dim];
            let mut sum = 0.0f32;
            for &v in src {
                sum += v;
            }
            let mean = sum / (dim as f32);
            let mut sq = 0.0f32;
            for &v in src {
                let d = v - mean;
                sq += d * d;
            }
            let inv_std = 1.0 / (sq / (dim as f32) + eps).sqrt();
            for i in 0..dim {
                dst[i] = (src[i] - mean) * inv_std * w[i] + b[i];
            }
        });
}

fn matmul_bias_cpu(
    w: &QuantMatrix<'_>,
    x: &[f32],
    bias: &[f32],
    batch: usize,
    in_dim: usize,
    out_dim: usize,
    out: &mut [f32],
) {
    let in_refs: Vec<&[f32]> = (0..batch).map(|i| &x[i * in_dim..(i + 1) * in_dim]).collect();
    let mut out_refs: Vec<&mut [f32]> = out.chunks_mut(out_dim).collect();
    batched_matmul(w, &in_refs, &mut out_refs);
    for row in out.chunks_mut(out_dim) {
        for (dst, &bv) in row.iter_mut().zip(bias.iter()) {
            *dst += bv;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vision_config_dimensions_match_gemma3_siglip() {
        let cfg = VisionConfig {
            projector_type: "gemma3".to_string(),
            image_size: 896,
            patch_size: 14,
            hidden_dim: 1152,
            ffn_dim: 4304,
            n_layers: 27,
            n_heads: 16,
            head_dim: 72,
            proj_dim: 2560,
            n_merge: 4,
            image_mean: [0.5; 3],
            image_std: [0.5; 3],
            ln_eps: 1e-6,
        };
        assert_eq!(cfg.n_patches_side(), 64);
        assert_eq!(cfg.n_patches(), 4096);
        assert_eq!(cfg.n_output_side(), 16);
        assert_eq!(cfg.n_output_tokens(), 256);
        assert_eq!(cfg.patch_dim(), 588);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn metal_vit_kernels_match_cpu() {
        let ctx = match MetalContext::new() {
            Ok(c) => c,
            Err(err) if err.contains("no Metal GPU device") => {
                eprintln!("Skipping Metal ViT kernel test: {err}");
                return;
            }
            Err(err) => panic!("MetalContext::new failed: {err}"),
        };

        let p_ln = ctx.pipeline("layer_norm").expect("layer_norm");
        let p_gelu = ctx.pipeline("gelu_tanh_inplace").expect("gelu_tanh_inplace");
        let p_attn = ctx
            .pipeline("vit_bidirectional_attention")
            .expect("vit_bidirectional_attention");

        // LayerNorm check (batch=4, dim=1152).
        let batch = 4usize;
        let dim = 1152usize;
        let eps = 1e-6f32;
        let x: Vec<f32> = (0..(batch * dim)).map(|i| ((i * 37) % 101) as f32 * 0.03 - 1.5).collect();
        let w: Vec<f32> = (0..dim).map(|i| 0.5 + ((i * 13) % 19) as f32 * 0.05).collect();
        let b: Vec<f32> = (0..dim).map(|i| ((i * 7) % 17) as f32 * 0.02 - 0.16).collect();
        let mut cpu_ln = vec![0.0f32; batch * dim];
        layer_norm_batch(&x, &w, &b, batch, dim, eps, &mut cpu_ln);

        let mut x_buf = ctx.alloc_buffer(x.len() * 4).unwrap();
        x_buf.write_slice(&x);
        let mut w_buf = ctx.alloc_buffer(w.len() * 4).unwrap();
        w_buf.write_slice(&w);
        let mut b_buf = ctx.alloc_buffer(b.len() * 4).unwrap();
        b_buf.write_slice(&b);
        let ln_out = ctx.alloc_buffer(x.len() * 4).unwrap();

        let mut cmd = ctx.begin_cmd().unwrap();
        cmd.dispatch(
            &p_ln,
            &[x_buf.raw(), w_buf.raw(), b_buf.raw(), ln_out.raw()],
            &[0, 0, 0, 0],
            &LayerNormParams {
                dim: dim as u32,
                batch: batch as u32,
                eps,
            },
            (batch as u32, 1, 1),
            (32, 8, 1),
        );
        cmd.commit_and_wait().unwrap();
        let gpu_ln = ln_out.as_slice::<f32>(batch * dim);
        let max_ln_err = cpu_ln
            .iter()
            .zip(gpu_ln.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_ln_err < 1e-4, "layer_norm max_err={max_ln_err}");

        // Clamped GELU-tanh check (including extreme values that would overflow fast tanh).
        let gx: Vec<f32> = vec![-50.0, -15.0, -3.0, -1.0, 0.0, 0.5, 2.0, 15.0, 50.0];
        let mut g_buf = ctx.alloc_buffer(gx.len() * 4).unwrap();
        g_buf.write_slice(&gx);
        let mut cmd = ctx.begin_cmd().unwrap();
        cmd.dispatch(
            &p_gelu,
            &[g_buf.raw()],
            &[0],
            &ElemParams {
                count: gx.len() as u32,
            },
            (1, 1, 1),
            (32, 1, 1),
        );
        cmd.commit_and_wait().unwrap();
        let gpu_g = g_buf.as_slice::<f32>(gx.len());
        for (&inp, &got) in gx.iter().zip(gpu_g.iter()) {
            let t = 0.797_884_6 * (inp + 0.044_715 * inp * inp * inp);
            let want = 0.5 * inp * (1.0 + t.clamp(-10.0, 10.0).tanh());
            assert!(got.is_finite(), "gelu NaN/Inf for inp={inp}: {got}");
            assert!((got - want).abs() < 1e-4, "gelu mismatch inp={inp}: {got} vs {want}");
        }

        // Bidirectional ViT attention check (seq_len=37, n_heads=4, head_dim=72).
        let seq = 37usize;
        let n_heads = 4usize;
        let head_dim = 72usize;
        let hidden = n_heads * head_dim;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let q: Vec<f32> = (0..(seq * hidden)).map(|i| (((i * 23) % 89) as f32 - 44.0) * 0.03).collect();
        let k: Vec<f32> = (0..(seq * hidden)).map(|i| (((i * 31) % 83) as f32 - 41.0) * 0.03).collect();
        let v: Vec<f32> = (0..(seq * hidden)).map(|i| (((i * 43) % 79) as f32 - 39.0) * 0.03).collect();

        let mut cpu_attn = vec![0.0f32; seq * hidden];
        for qi in 0..seq {
            for head in 0..n_heads {
                let hoff = head * head_dim;
                let qh = &q[qi * hidden + hoff..qi * hidden + hoff + head_dim];
                let mut scores = vec![0.0f32; seq];
                let mut max_s = f32::NEG_INFINITY;
                for (ki, sc) in scores.iter_mut().enumerate() {
                    let kh = &k[ki * hidden + hoff..ki * hidden + hoff + head_dim];
                    let s: f32 = qh.iter().zip(kh.iter()).map(|(a, b)| a * b).sum::<f32>() * scale;
                    *sc = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let sum_e: f32 = scores.iter().map(|s| (s - max_s).exp()).sum();
                for d in 0..head_dim {
                    let mut acc = 0.0f32;
                    for (ki, &s) in scores.iter().enumerate() {
                        acc += ((s - max_s).exp() / sum_e) * v[ki * hidden + hoff + d];
                    }
                    cpu_attn[qi * hidden + hoff + d] = acc;
                }
            }
        }

        let mut qb = ctx.alloc_buffer(q.len() * 4).unwrap();
        qb.write_slice(&q);
        let mut kb = ctx.alloc_buffer(k.len() * 4).unwrap();
        kb.write_slice(&k);
        let mut vb = ctx.alloc_buffer(v.len() * 4).unwrap();
        vb.write_slice(&v);
        let ob = ctx.alloc_buffer(q.len() * 4).unwrap();

        let mut cmd = ctx.begin_cmd().unwrap();
        cmd.dispatch(
            &p_attn,
            &[qb.raw(), kb.raw(), vb.raw(), ob.raw()],
            &[0, 0, 0, 0],
            &VitAttnParams {
                seq_len: seq as u32,
                n_heads: n_heads as u32,
                head_dim: head_dim as u32,
                hidden_dim: hidden as u32,
                scale,
            },
            (n_heads as u32, seq.div_ceil(8) as u32, 1),
            (32, 8, 1),
        );
        cmd.commit_and_wait().unwrap();
        let gpu_attn = ob.as_slice::<f32>(seq * hidden);
        let max_attn_err = cpu_attn
            .iter()
            .zip(gpu_attn.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_attn_err < 1e-4, "vit_bidirectional_attention max_err={max_attn_err}");
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn metal_m4_vit_attn_matches_cpu() {
        let ctx = match MetalContext::new() {
            Ok(c) => c,
            Err(err) if err.contains("no Metal GPU device") => {
                eprintln!("Skipping Metal 4 ViT attention test: {err}");
                return;
            }
            Err(err) => panic!("MetalContext::new failed: {err}"),
        };
        if !ctx.has_tensor {
            eprintln!("Skipping Metal 4 ViT attention test: device does not expose Metal 4 tensor ops");
            return;
        }
        let p_fa = ctx
            .pipeline_m4("fa_vit_tensor_d72")
            .expect("fa_vit_tensor_d72 must compile on Metal 4");

        let seq = 67usize;
        let n_heads = 4usize;
        let head_dim = 72usize;
        let hidden = n_heads * head_dim;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let q: Vec<f32> = (0..(seq * hidden))
            .map(|i| (((i * 23) % 89) as f32 - 44.0) * 0.03)
            .collect();
        let k: Vec<f32> = (0..(seq * hidden))
            .map(|i| (((i * 31) % 83) as f32 - 41.0) * 0.03)
            .collect();
        let v: Vec<f32> = (0..(seq * hidden))
            .map(|i| (((i * 43) % 79) as f32 - 39.0) * 0.03)
            .collect();

        let mut cpu_attn = vec![0.0f32; seq * hidden];
        for qi in 0..seq {
            for head in 0..n_heads {
                let hoff = head * head_dim;
                let qh = &q[qi * hidden + hoff..qi * hidden + hoff + head_dim];
                let mut scores = vec![0.0f32; seq];
                let mut max_s = f32::NEG_INFINITY;
                for (ki, sc) in scores.iter_mut().enumerate() {
                    let kh = &k[ki * hidden + hoff..ki * hidden + hoff + head_dim];
                    let s: f32 = qh.iter().zip(kh.iter()).map(|(a, b)| a * b).sum::<f32>() * scale;
                    *sc = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let sum_e: f32 = scores.iter().map(|s| (s - max_s).exp()).sum();
                for d in 0..head_dim {
                    let mut acc = 0.0f32;
                    for (ki, &s) in scores.iter().enumerate() {
                        acc += ((s - max_s).exp() / sum_e) * v[ki * hidden + hoff + d];
                    }
                    cpu_attn[qi * hidden + hoff + d] = acc;
                }
            }
        }

        let mut qb = ctx.alloc_buffer(q.len() * 4).unwrap();
        qb.write_slice(&q);
        let mut kb = ctx.alloc_buffer(k.len() * 4).unwrap();
        kb.write_slice(&k);
        let mut vb = ctx.alloc_buffer(v.len() * 4).unwrap();
        vb.write_slice(&v);
        let ob = ctx.alloc_buffer(q.len() * 4).unwrap();

        let mut cmd = ctx.begin_cmd().unwrap();
        cmd.dispatch(
            &p_fa,
            &[qb.raw(), kb.raw(), vb.raw(), ob.raw()],
            &[0, 0, 0, 0],
            &VitAttnParams {
                seq_len: seq as u32,
                n_heads: n_heads as u32,
                head_dim: head_dim as u32,
                hidden_dim: hidden as u32,
                scale,
            },
            (n_heads as u32, seq.div_ceil(32) as u32, 1),
            (32, 4, 1),
        );
        cmd.commit_and_wait().unwrap();
        let gpu_attn = ob.as_slice::<f32>(seq * hidden);
        let max_err = cpu_attn
            .iter()
            .zip(gpu_attn.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 5e-3, "fa_vit_tensor_d72 max_err={max_err}");
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn metal_vit_v5_fused_kernels_match_cpu() {
        let ctx = match MetalContext::new() {
            Ok(c) => c,
            Err(err) if err.contains("no Metal GPU device") => {
                eprintln!("Skipping Metal v5 ViT kernel test: {err}");
                return;
            }
            Err(err) => panic!("MetalContext::new failed: {err}"),
        };

        let p_ln_f16 = ctx.pipeline("layer_norm_f16").expect("layer_norm_f16");
        let p_add_ln = ctx
            .pipeline("add_residual_layer_norm")
            .expect("add_residual_layer_norm");
        let p_add_ln_f16 = ctx
            .pipeline("add_residual_layer_norm_f16")
            .expect("add_residual_layer_norm_f16");
        let p_gelu_f16 = ctx.pipeline("gelu_tanh_f16").expect("gelu_tanh_f16");
        let p_gelu_f16_v4 = ctx.pipeline("gelu_tanh_f16_v4").expect("gelu_tanh_f16_v4");

        let batch = 4usize;
        let dim = 1152usize;
        let eps = 1e-6f32;
        let x: Vec<f32> = (0..(batch * dim))
            .map(|i| ((i * 37) % 101) as f32 * 0.03 - 1.5)
            .collect();
        let proj: Vec<f32> = (0..(batch * dim))
            .map(|i| ((i * 29) % 89) as f32 * 0.02 - 0.9)
            .collect();
        let w: Vec<f32> = (0..dim)
            .map(|i| 0.5 + ((i * 13) % 19) as f32 * 0.05)
            .collect();
        let b: Vec<f32> = (0..dim)
            .map(|i| ((i * 7) % 17) as f32 * 0.02 - 0.16)
            .collect();

        // 1. layer_norm_f16
        let mut cpu_ln = vec![0.0f32; batch * dim];
        layer_norm_batch(&x, &w, &b, batch, dim, eps, &mut cpu_ln);

        let mut x_buf = ctx.alloc_buffer(x.len() * 4).unwrap();
        x_buf.write_slice(&x);
        let mut w_buf = ctx.alloc_buffer(w.len() * 4).unwrap();
        w_buf.write_slice(&w);
        let mut b_buf = ctx.alloc_buffer(b.len() * 4).unwrap();
        b_buf.write_slice(&b);
        let out_f16_buf = ctx.alloc_buffer(x.len() * 2).unwrap();

        let mut cmd = ctx.begin_cmd().unwrap();
        cmd.dispatch(
            &p_ln_f16,
            &[x_buf.raw(), w_buf.raw(), b_buf.raw(), out_f16_buf.raw()],
            &[0, 0, 0, 0],
            &LayerNormParams {
                dim: dim as u32,
                batch: batch as u32,
                eps,
            },
            (batch as u32, 1, 1),
            (32, 8, 1),
        );
        cmd.commit_and_wait().unwrap();
        let gpu_ln_f16 = out_f16_buf.as_slice::<u16>(batch * dim);
        let max_err = cpu_ln
            .iter()
            .zip(gpu_ln_f16.iter())
            .map(|(&a, &bits)| (a - f16::from_bits(bits).to_f32()).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 5e-3, "layer_norm_f16 max_err={max_err}");

        // 2. add_residual_layer_norm (F32 out) and add_residual_layer_norm_f16 (F16 out)
        let x_plus_proj: Vec<f32> = x.iter().zip(proj.iter()).map(|(a, p)| a + p).collect();
        let mut cpu_add_ln = vec![0.0f32; batch * dim];
        layer_norm_batch(&x_plus_proj, &w, &b, batch, dim, eps, &mut cpu_add_ln);

        let mut proj_buf = ctx.alloc_buffer(proj.len() * 4).unwrap();
        proj_buf.write_slice(&proj);
        let out_f32_buf = ctx.alloc_buffer(x.len() * 4).unwrap();

        x_buf.write_slice(&x);
        let mut cmd = ctx.begin_cmd().unwrap();
        cmd.dispatch(
            &p_add_ln,
            &[
                x_buf.raw(),
                proj_buf.raw(),
                w_buf.raw(),
                b_buf.raw(),
                out_f32_buf.raw(),
            ],
            &[0, 0, 0, 0, 0],
            &LayerNormParams {
                dim: dim as u32,
                batch: batch as u32,
                eps,
            },
            (batch as u32, 1, 1),
            (32, 8, 1),
        );
        cmd.commit_and_wait().unwrap();
        let max_res_err = x_plus_proj
            .iter()
            .zip(x_buf.as_slice::<f32>(batch * dim).iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_res_err < 1e-5, "add_residual_layer_norm residual err={max_res_err}");
        let max_out_err = cpu_add_ln
            .iter()
            .zip(out_f32_buf.as_slice::<f32>(batch * dim).iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_out_err < 1e-4, "add_residual_layer_norm out err={max_out_err}");

        x_buf.write_slice(&x);
        let mut cmd = ctx.begin_cmd().unwrap();
        cmd.dispatch(
            &p_add_ln_f16,
            &[
                x_buf.raw(),
                proj_buf.raw(),
                w_buf.raw(),
                b_buf.raw(),
                out_f16_buf.raw(),
            ],
            &[0, 0, 0, 0, 0],
            &LayerNormParams {
                dim: dim as u32,
                batch: batch as u32,
                eps,
            },
            (batch as u32, 1, 1),
            (32, 8, 1),
        );
        cmd.commit_and_wait().unwrap();
        let max_res_err16 = x_plus_proj
            .iter()
            .zip(x_buf.as_slice::<f32>(batch * dim).iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_res_err16 < 1e-5, "add_residual_layer_norm_f16 residual err={max_res_err16}");
        let max_out_err16 = cpu_add_ln
            .iter()
            .zip(out_f16_buf.as_slice::<u16>(batch * dim).iter())
            .map(|(&a, &bits)| (a - f16::from_bits(bits).to_f32()).abs())
            .fold(0.0f32, f32::max);
        assert!(max_out_err16 < 5e-3, "add_residual_layer_norm_f16 out err={max_out_err16}");

        // 3. gelu_tanh_f16 (arbitrary length) and gelu_tanh_f16_v4 (vectorized length % 4 == 0)
        let gx: Vec<f32> = vec![
            -50.0, -15.0, -3.0, -1.0, -0.5, 0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 15.0, 50.0, -2.5, 1.5,
            -0.1,
        ];
        let mut g_in = ctx.alloc_buffer(gx.len() * 4).unwrap();
        g_in.write_slice(&gx);
        let g_out = ctx.alloc_buffer(gx.len() * 2).unwrap();

        let mut cmd = ctx.begin_cmd().unwrap();
        cmd.dispatch(
            &p_gelu_f16,
            &[g_in.raw(), g_out.raw()],
            &[0, 0],
            &ElemParams {
                count: (gx.len() - 1) as u32, // test non-multiple-of-4 length
            },
            (1, 1, 1),
            (256, 1, 1),
        );
        cmd.commit_and_wait().unwrap();
        for (&inp, &bits) in gx[..gx.len() - 1]
            .iter()
            .zip(g_out.as_slice::<u16>(gx.len() - 1).iter())
        {
            let got = f16::from_bits(bits).to_f32();
            let t = 0.797_884_6 * (inp + 0.044_715 * inp * inp * inp);
            let want = 0.5 * inp * (1.0 + t.clamp(-10.0, 10.0).tanh());
            assert!(got.is_finite(), "gelu_tanh_f16 NaN/Inf for {inp}: {got}");
            let tol = 5e-3f32.max(want.abs() * 2e-3);
            assert!(
                (got - want).abs() <= tol,
                "gelu_tanh_f16 mismatch inp={inp}: {got} vs {want}"
            );
        }

        let mut cmd = ctx.begin_cmd().unwrap();
        cmd.dispatch(
            &p_gelu_f16_v4,
            &[g_in.raw(), g_out.raw()],
            &[0, 0],
            &ElemParams {
                count: (gx.len() / 4) as u32,
            },
            (1, 1, 1),
            (256, 1, 1),
        );
        cmd.commit_and_wait().unwrap();
        for (&inp, &bits) in gx.iter().zip(g_out.as_slice::<u16>(gx.len()).iter()) {
            let got = f16::from_bits(bits).to_f32();
            let t = 0.797_884_6 * (inp + 0.044_715 * inp * inp * inp);
            let want = 0.5 * inp * (1.0 + t.clamp(-10.0, 10.0).tanh());
            assert!(got.is_finite(), "gelu_tanh_f16_v4 NaN/Inf for {inp}: {got}");
            let tol = 5e-3f32.max(want.abs() * 2e-3);
            assert!(
                (got - want).abs() <= tol,
                "gelu_tanh_f16_v4 mismatch inp={inp}: {got} vs {want}"
            );
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn metal_m4_vit_fp16_qkv_and_attn_matches_cpu() {
        let ctx = match MetalContext::new() {
            Ok(c) => c,
            Err(err) if err.contains("no Metal GPU device") => {
                eprintln!("Skipping Metal 4 ViT FP16 test: {err}");
                return;
            }
            Err(err) => panic!("MetalContext::new failed: {err}"),
        };
        if !ctx.has_tensor {
            eprintln!("Skipping Metal 4 ViT FP16 test: no Metal 4 tensor ops");
            return;
        }

        let p_mm_out_f16 = ctx
            .pipeline_m4("matmul_tensor_f16_t128_out_f16")
            .expect("matmul_tensor_f16_t128_out_f16");
        let p_fa_f16 = ctx
            .pipeline_m4("fa_vit_tensor_d72_f16")
            .expect("fa_vit_tensor_d72_f16");
        let p_fa_h = ctx
            .pipeline_m4("fa_vit_tensor_d72_h")
            .expect("fa_vit_tensor_d72_h");

        // 1. Direct-tensor matmul_tensor_f16_t128_out_f16 check (batch=67, rows=128, cols=192)
        let batch = 67usize;
        let rows = 128usize;
        let cols = 192usize;
        let x_f32: Vec<f32> = (0..(batch * cols))
            .map(|i| (((i * 19) % 73) as f32 - 36.0) * 0.02)
            .collect();
        let w_f32: Vec<f32> = (0..(rows * cols))
            .map(|i| (((i * 29) % 83) as f32 - 41.0) * 0.02)
            .collect();
        let bias: Vec<f32> = (0..rows)
            .map(|i| (((i * 11) % 31) as f32 - 15.0) * 0.01)
            .collect();
        let x_h: Vec<u16> = x_f32.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
        let w_h: Vec<u16> = w_f32.iter().map(|&v| f16::from_f32(v).to_bits()).collect();

        let mut xb = ctx.alloc_buffer(x_h.len() * 2).unwrap();
        xb.write_slice(&x_h);
        let mut wb = ctx.alloc_buffer(w_h.len() * 2).unwrap();
        wb.write_slice(&w_h);
        let mut bb = ctx.alloc_buffer(bias.len() * 4).unwrap();
        bb.write_slice(&bias);
        let ob = ctx.alloc_buffer(batch * rows * 2).unwrap();

        let mut cmd = ctx.begin_cmd().unwrap();
        cmd.dispatch(
            &p_mm_out_f16,
            &[wb.raw(), xb.raw(), bb.raw(), ob.raw()],
            &[0, 0, 0, 0],
            &MatmulParams {
                rows: rows as u32,
                cols: cols as u32,
                batch: batch as u32,
                has_bias: 1,
            },
            (rows.div_ceil(64) as u32, batch.div_ceil(128) as u32, 1),
            (32, 4, 1),
        );
        cmd.commit_and_wait().unwrap();
        let gpu_mm = ob.as_slice::<u16>(batch * rows);
        let mut max_mm_err = 0.0f32;
        for b in 0..batch {
            for r in 0..rows {
                let mut acc = bias[r];
                for k in 0..cols {
                    acc += f16::from_bits(x_h[b * cols + k]).to_f32()
                        * f16::from_bits(w_h[r * cols + k]).to_f32();
                }
                let got = f16::from_bits(gpu_mm[b * rows + r]).to_f32();
                max_mm_err = max_mm_err.max((acc - got).abs());
            }
        }
        assert!(
            max_mm_err < 5e-3,
            "matmul_tensor_f16_t128_out_f16 max_err={max_mm_err}"
        );

        // 2. fa_vit_tensor_d72_f16 and fa_vit_tensor_d72_h (seq=131 > BKV=64, n_heads=4, head_dim=72)
        let seq = 131usize;
        let n_heads = 4usize;
        let head_dim = 72usize;
        let hidden = n_heads * head_dim;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let q: Vec<f32> = (0..(seq * hidden))
            .map(|i| (((i * 23) % 89) as f32 - 44.0) * 0.03)
            .collect();
        let k: Vec<f32> = (0..(seq * hidden))
            .map(|i| (((i * 31) % 83) as f32 - 41.0) * 0.03)
            .collect();
        let v: Vec<f32> = (0..(seq * hidden))
            .map(|i| (((i * 43) % 79) as f32 - 39.0) * 0.03)
            .collect();

        let mut cpu_attn = vec![0.0f32; seq * hidden];
        for qi in 0..seq {
            for head in 0..n_heads {
                let hoff = head * head_dim;
                let qh = &q[qi * hidden + hoff..qi * hidden + hoff + head_dim];
                let mut scores = vec![0.0f32; seq];
                let mut max_s = f32::NEG_INFINITY;
                for (ki, sc) in scores.iter_mut().enumerate() {
                    let kh = &k[ki * hidden + hoff..ki * hidden + hoff + head_dim];
                    let s: f32 = qh.iter().zip(kh.iter()).map(|(a, b)| a * b).sum::<f32>() * scale;
                    *sc = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let sum_e: f32 = scores.iter().map(|s| (s - max_s).exp()).sum();
                for d in 0..head_dim {
                    let mut acc = 0.0f32;
                    for (ki, &s) in scores.iter().enumerate() {
                        acc += ((s - max_s).exp() / sum_e) * v[ki * hidden + hoff + d];
                    }
                    cpu_attn[qi * hidden + hoff + d] = acc;
                }
            }
        }

        let mut qb = ctx.alloc_buffer(q.len() * 4).unwrap();
        qb.write_slice(&q);
        let mut kb = ctx.alloc_buffer(k.len() * 4).unwrap();
        kb.write_slice(&k);
        let mut vb = ctx.alloc_buffer(v.len() * 4).unwrap();
        vb.write_slice(&v);
        let ob_f16 = ctx.alloc_buffer(q.len() * 2).unwrap();

        let vit_params = VitAttnParams {
            seq_len: seq as u32,
            n_heads: n_heads as u32,
            head_dim: head_dim as u32,
            hidden_dim: hidden as u32,
            scale,
        };
        let mut cmd = ctx.begin_cmd().unwrap();
        cmd.dispatch(
            &p_fa_f16,
            &[qb.raw(), kb.raw(), vb.raw(), ob_f16.raw()],
            &[0, 0, 0, 0],
            &vit_params,
            (n_heads as u32, seq.div_ceil(32) as u32, 1),
            (32, 4, 1),
        );
        cmd.commit_and_wait().unwrap();
        let max_err_f16 = cpu_attn
            .iter()
            .zip(ob_f16.as_slice::<u16>(seq * hidden).iter())
            .map(|(&a, &bits)| (a - f16::from_bits(bits).to_f32()).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err_f16 < 5e-3, "fa_vit_tensor_d72_f16 max_err={max_err_f16}");

        let qh: Vec<u16> = q.iter().map(|&x| f16::from_f32(x).to_bits()).collect();
        let kh: Vec<u16> = k.iter().map(|&x| f16::from_f32(x).to_bits()).collect();
        let vh: Vec<u16> = v.iter().map(|&x| f16::from_f32(x).to_bits()).collect();
        let mut qhb = ctx.alloc_buffer(qh.len() * 2).unwrap();
        qhb.write_slice(&qh);
        let mut khb = ctx.alloc_buffer(kh.len() * 2).unwrap();
        khb.write_slice(&kh);
        let mut vhb = ctx.alloc_buffer(vh.len() * 2).unwrap();
        vhb.write_slice(&vh);

        let mut cmd = ctx.begin_cmd().unwrap();
        cmd.dispatch(
            &p_fa_h,
            &[qhb.raw(), khb.raw(), vhb.raw(), ob_f16.raw()],
            &[0, 0, 0, 0],
            &vit_params,
            (n_heads as u32, seq.div_ceil(32) as u32, 1),
            (32, 4, 1),
        );
        cmd.commit_and_wait().unwrap();
        let max_err_h = cpu_attn
            .iter()
            .zip(ob_f16.as_slice::<u16>(seq * hidden).iter())
            .map(|(&a, &bits)| (a - f16::from_bits(bits).to_f32()).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err_h < 5e-3, "fa_vit_tensor_d72_h max_err={max_err_h}");
    }
}
