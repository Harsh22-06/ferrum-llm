use rayon::prelude::*;

use crate::gguf::{GgufFile, ModelConfig};
use crate::kv_cache::KVCache;
use crate::quant::{
    axpy_f32_f16, batched_matmul, batched_matmul_argmax, batched_matmul_geglu, batched_matmul_qkv,
    batched_matmul_swiglu, dot_f32_f16, GgmlType, QuantMatrix, QuantizedActBatch,
};

const INITIAL_ROPE_POSITIONS: usize = 2048;
const PARALLEL_ATTN_THRESHOLD: usize = 65_536;

/// Lightweight non-borrowing reference to a 2D weight tensor inside `GgufFile`'s mmap.
#[derive(Debug, Clone, Copy)]
struct TensorRef {
    offset: usize,
    byte_len: usize,
    rows: usize,
    cols: usize,
    dtype: GgmlType,
}

impl TensorRef {
    fn from_gguf(gguf: &GgufFile, name: &str) -> Result<Self, String> {
        let info = gguf
            .tensor_info(name)
            .ok_or_else(|| format!("missing tensor '{name}'"))?;
        if info.dims.len() != 2 {
            return Err(format!(
                "tensor '{name}' has {} dims ({:?}), expected 2D",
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

struct LayerWeights {
    attn_norm: Vec<f32>,
    wq: TensorRef,
    wk: TensorRef,
    wv: TensorRef,
    wo: TensorRef,
    bq: Option<Vec<f32>>,
    bk: Option<Vec<f32>>,
    bv: Option<Vec<f32>>,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    post_attn_norm: Option<Vec<f32>>,
    ffn_norm: Vec<f32>,
    post_ffw_norm: Option<Vec<f32>>,
    w_gate: TensorRef,
    w_up: TensorRef,
    w_down: TensorRef,
}

struct ScratchBuffers {
    hidden: Vec<Vec<f32>>,
    norm_buf: Vec<Vec<f32>>,
    q: Vec<Vec<f32>>,
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    attn_out: Vec<Vec<f32>>,
    proj_out: Vec<Vec<f32>>,
    gate: Vec<Vec<f32>>,
    scores: Vec<f32>,
    act_q8: QuantizedActBatch,
}

impl ScratchBuffers {
    fn new() -> Self {
        Self {
            hidden: Vec::new(),
            norm_buf: Vec::new(),
            q: Vec::new(),
            k: Vec::new(),
            v: Vec::new(),
            attn_out: Vec::new(),
            proj_out: Vec::new(),
            gate: Vec::new(),
            scores: Vec::new(),
            act_q8: QuantizedActBatch::new(),
        }
    }

    fn ensure_capacity(
        &mut self,
        batch: usize,
        hidden_dim: usize,
        q_dim: usize,
        kv_dim: usize,
        ffn_dim: usize,
        max_ctx: usize,
    ) {
        let grow = |buf: &mut Vec<Vec<f32>>, dim: usize| {
            while buf.len() < batch {
                buf.push(vec![0.0f32; dim]);
            }
        };
        grow(&mut self.hidden, hidden_dim);
        grow(&mut self.norm_buf, hidden_dim);
        grow(&mut self.q, q_dim);
        grow(&mut self.k, kv_dim);
        grow(&mut self.v, kv_dim);
        grow(&mut self.attn_out, q_dim);
        grow(&mut self.proj_out, hidden_dim);
        grow(&mut self.gate, ffn_dim);
        if self.scores.len() < max_ctx {
            self.scores.resize(max_ctx, 0.0);
        }
    }
}

/// Unified batched Transformer supporting `qwen2`, `qwen3`, `llama`, and `gemma`/`gemma2`/`gemma3` GGUF models.
pub struct Transformer {
    gguf: GgufFile,
    pub config: ModelConfig,
    token_embd: TensorRef,
    layers: Vec<LayerWeights>,
    output_norm: Vec<f32>,
    output: TensorRef,
    rope_inv_freqs: Vec<f64>,
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
    rope_inv_freqs_swa: Option<Vec<f64>>,
    rope_cos_swa: Vec<f32>,
    rope_sin_swa: Vec<f32>,
    rope_table_len: usize,
    rope_neox: bool,
    scratch: ScratchBuffers,
}

impl Transformer {
    /// Load weights and hyperparameters from a parsed `GgufFile`.
    pub fn from_gguf(gguf: GgufFile) -> Result<Self, String> {
        let config = gguf.model_config()?;
        let token_embd = TensorRef::from_gguf(&gguf, "token_embd.weight")?;
        let output_norm = gguf.tensor_f32("output_norm.weight")?;
        // Tied-embedding fallback: reuse `token_embd.weight` when `output.weight` is absent.
        let output = if gguf.tensor_info("output.weight").is_some() {
            TensorRef::from_gguf(&gguf, "output.weight")?
        } else {
            token_embd
        };

        let mut layers = Vec::with_capacity(config.n_layers);
        for l in 0..config.n_layers {
            let attn_norm = gguf.tensor_f32(&format!("blk.{l}.attn_norm.weight"))?;
            let wq = TensorRef::from_gguf(&gguf, &format!("blk.{l}.attn_q.weight"))?;
            let wk = TensorRef::from_gguf(&gguf, &format!("blk.{l}.attn_k.weight"))?;
            let wv = TensorRef::from_gguf(&gguf, &format!("blk.{l}.attn_v.weight"))?;
            let wo = TensorRef::from_gguf(&gguf, &format!("blk.{l}.attn_output.weight"))?;

            let bq_name = format!("blk.{l}.attn_q.bias");
            let bk_name = format!("blk.{l}.attn_k.bias");
            let bv_name = format!("blk.{l}.attn_v.bias");
            let bq = if gguf.tensor_info(&bq_name).is_some() {
                Some(gguf.tensor_f32(&bq_name)?)
            } else {
                None
            };
            let bk = if gguf.tensor_info(&bk_name).is_some() {
                Some(gguf.tensor_f32(&bk_name)?)
            } else {
                None
            };
            let bv = if gguf.tensor_info(&bv_name).is_some() {
                Some(gguf.tensor_f32(&bv_name)?)
            } else {
                None
            };
            let q_norm_name = format!("blk.{l}.attn_q_norm.weight");
            let k_norm_name = format!("blk.{l}.attn_k_norm.weight");
            let q_norm = if gguf.tensor_info(&q_norm_name).is_some() {
                Some(gguf.tensor_f32(&q_norm_name)?)
            } else {
                None
            };
            let k_norm = if gguf.tensor_info(&k_norm_name).is_some() {
                Some(gguf.tensor_f32(&k_norm_name)?)
            } else {
                None
            };

            let post_attn_norm_name = format!("blk.{l}.post_attention_norm.weight");
            let post_attn_norm = if gguf.tensor_info(&post_attn_norm_name).is_some() {
                Some(gguf.tensor_f32(&post_attn_norm_name)?)
            } else {
                None
            };

            let ffn_norm = gguf.tensor_f32(&format!("blk.{l}.ffn_norm.weight"))?;
            let post_ffw_norm_name = format!("blk.{l}.post_ffw_norm.weight");
            let post_ffw_norm = if gguf.tensor_info(&post_ffw_norm_name).is_some() {
                Some(gguf.tensor_f32(&post_ffw_norm_name)?)
            } else {
                None
            };
            let w_gate = TensorRef::from_gguf(&gguf, &format!("blk.{l}.ffn_gate.weight"))?;
            let w_up = TensorRef::from_gguf(&gguf, &format!("blk.{l}.ffn_up.weight"))?;
            let w_down = TensorRef::from_gguf(&gguf, &format!("blk.{l}.ffn_down.weight"))?;

            layers.push(LayerWeights {
                attn_norm,
                wq,
                wk,
                wv,
                wo,
                bq,
                bk,
                bv,
                q_norm,
                k_norm,
                post_attn_norm,
                ffn_norm,
                post_ffw_norm,
                w_gate,
                w_up,
                w_down,
            });
        }

        let rope_half = config.rope_dim / 2;
        let rope_factors = if gguf.tensor_info("rope_freqs.weight").is_some() {
            Some(gguf.tensor_f32("rope_freqs.weight")?)
        } else {
            None
        };
        let base = config.rope_freq_base as f64;
        let rope_scale = config.rope_scaling_factor as f64;
        let mut rope_inv_freqs = Vec::with_capacity(rope_half);
        for i in 0..rope_half {
            let exponent = (2 * i) as f64 / config.rope_dim as f64;
            let mut inv_freq = 1.0 / (base.powf(exponent) * rope_scale);
            if let Some(ref factors) = rope_factors {
                if let Some(&f) = factors.get(i) {
                    inv_freq /= f as f64;
                }
            }
            rope_inv_freqs.push(inv_freq);
        }

        let need_swa_rope = config.sliding_window > 0
            && ((config.rope_freq_base_swa - config.rope_freq_base).abs() > 1e-3
                || (config.rope_scaling_factor - 1.0).abs() > 1e-6);
        let rope_inv_freqs_swa = if need_swa_rope {
            let swa_base = config.rope_freq_base_swa as f64;
            let mut freqs = Vec::with_capacity(rope_half);
            for i in 0..rope_half {
                let exponent = (2 * i) as f64 / config.rope_dim as f64;
                freqs.push(1.0 / swa_base.powf(exponent));
            }
            Some(freqs)
        } else {
            None
        };

        // Qwen2/Qwen3/Gemma use NeoX split-half RoPE pairing; Llama uses interleaved pairing.
        let rope_neox = matches!(
            config.arch.as_str(),
            "qwen2" | "qwen3" | "gemma" | "gemma2" | "gemma3"
        );

        let mut model = Self {
            gguf,
            config,
            token_embd,
            layers,
            output_norm,
            output,
            rope_inv_freqs,
            rope_cos: Vec::new(),
            rope_sin: Vec::new(),
            rope_inv_freqs_swa,
            rope_cos_swa: Vec::new(),
            rope_sin_swa: Vec::new(),
            rope_table_len: 0,
            rope_neox,
            scratch: ScratchBuffers::new(),
        };
        model.ensure_rope_table(INITIAL_ROPE_POSITIONS);
        Ok(model)
    }

    #[inline]
    pub fn gguf(&self) -> &GgufFile {
        &self.gguf
    }

    /// Lazily populate the precomputed RoPE `(cos, sin)` lookup table up to `needed_len`.
    fn ensure_rope_table(&mut self, needed_len: usize) {
        if needed_len <= self.rope_table_len {
            return;
        }
        let rope_half = self.rope_inv_freqs.len();
        let new_len = needed_len.max(self.rope_table_len.saturating_mul(2));
        self.rope_cos.reserve((new_len - self.rope_table_len) * rope_half);
        self.rope_sin.reserve((new_len - self.rope_table_len) * rope_half);
        for pos in self.rope_table_len..new_len {
            let p = pos as f64;
            for &inv_freq in &self.rope_inv_freqs {
                let angle = p * inv_freq;
                self.rope_cos.push(angle.cos() as f32);
                self.rope_sin.push(angle.sin() as f32);
            }
        }
        if let Some(ref swa_freqs) = self.rope_inv_freqs_swa {
            self.rope_cos_swa
                .reserve((new_len - self.rope_table_len) * rope_half);
            self.rope_sin_swa
                .reserve((new_len - self.rope_table_len) * rope_half);
            for pos in self.rope_table_len..new_len {
                let p = pos as f64;
                for &inv_freq in swa_freqs {
                    let angle = p * inv_freq;
                    self.rope_cos_swa.push(angle.cos() as f32);
                    self.rope_sin_swa.push(angle.sin() as f32);
                }
            }
        }
        self.rope_table_len = new_len;
    }

    /// Run all Transformer layers and leave final hidden states in `self.scratch.hidden[..batch]`.
    fn forward_hidden(&mut self, tokens: &[u32], start_pos: usize, kv_cache: &mut KVCache) {
        let batch = tokens.len();
        assert!(batch > 0, "forward_batch requires at least one token");
        let hidden_dim = self.config.hidden_dim;
        let q_dim = self.config.n_heads * self.config.head_dim;
        let kv_dim = self.config.n_kv_heads * self.config.head_dim;
        let ffn_dim = self.config.ffn_dim;
        self.scratch
            .ensure_capacity(batch, hidden_dim, q_dim, kv_dim, ffn_dim, start_pos + batch);
        let embd_scale = self.config.embd_scale;
        let raw = self.gguf.raw_data();
        let embd_mat = self.token_embd.as_matrix(raw);
        for (b, &tok_id) in tokens.iter().enumerate() {
            embd_mat.dequantize_row(tok_id as usize, &mut self.scratch.hidden[b]);
            if embd_scale != 1.0 {
                for v in &mut self.scratch.hidden[b] {
                    *v *= embd_scale;
                }
            }
        }
        self.forward_layers(batch, start_pos, 0, kv_cache);
    }

    fn forward_hidden_embeddings(
        &mut self,
        embs: &[f32],
        start_pos: usize,
        bidir_end: usize,
        kv_cache: &mut KVCache,
    ) -> usize {
        let hidden_dim = self.config.hidden_dim;
        assert_eq!(
            embs.len() % hidden_dim,
            0,
            "embeddings length {} must be divisible by hidden_dim {hidden_dim}",
            embs.len()
        );
        let batch = embs.len() / hidden_dim;
        assert!(batch > 0, "forward_embeddings requires at least one embedding");
        let q_dim = self.config.n_heads * self.config.head_dim;
        let kv_dim = self.config.n_kv_heads * self.config.head_dim;
        let ffn_dim = self.config.ffn_dim;
        self.scratch
            .ensure_capacity(batch, hidden_dim, q_dim, kv_dim, ffn_dim, start_pos + batch);
        // Copy raw vision embeddings directly (no embd_scale!).
        for b in 0..batch {
            self.scratch.hidden[b][..hidden_dim]
                .copy_from_slice(&embs[b * hidden_dim..(b + 1) * hidden_dim]);
        }
        self.forward_layers(batch, start_pos, bidir_end, kv_cache);
        batch
    }

    fn forward_layers(
        &mut self,
        batch: usize,
        start_pos: usize,
        bidir_end: usize,
        kv_cache: &mut KVCache,
    ) {
        assert!(
            start_pos + batch <= kv_cache.max_seq_len(),
            "sequence length {} exceeds KV cache capacity {}",
            start_pos + batch,
            kv_cache.max_seq_len()
        );

        let hidden_dim = self.config.hidden_dim;
        let n_heads = self.config.n_heads;
        let n_kv_heads = self.config.n_kv_heads;
        let head_dim = self.config.head_dim;
        let ffn_dim = self.config.ffn_dim;
        let eps = self.config.rms_norm_eps;
        let heads_per_kv = n_heads / n_kv_heads;
        let attn_scale = self.config.attn_scale;
        let attn_softcap = self.config.attn_logit_softcap;
        let rope_half = self.rope_inv_freqs.len();
        let can_quantize_acts = hidden_dim.is_multiple_of(32) && ffn_dim.is_multiple_of(32);

        self.ensure_rope_table(start_pos + batch);
        let raw = self.gguf.raw_data();

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            // Pre-attention RMSNorm.
            for b in 0..batch {
                rms_norm(
                    &self.scratch.hidden[b],
                    &layer.attn_norm,
                    eps,
                    &mut self.scratch.norm_buf[b],
                );
            }

            // Fused Q/K/V projection with single activation quantization + single Rayon dispatch.
            {
                let norm_refs: Vec<&[f32]> = self.scratch.norm_buf[..batch]
                    .iter()
                    .map(|v| v.as_slice())
                    .collect();
                if can_quantize_acts {
                    self.scratch.act_q8.quantize_from(&norm_refs);
                }
                let mut q_refs: Vec<&mut [f32]> = self.scratch.q[..batch]
                    .iter_mut()
                    .map(|v| v.as_mut_slice())
                    .collect();
                let mut k_refs: Vec<&mut [f32]> = self.scratch.k[..batch]
                    .iter_mut()
                    .map(|v| v.as_mut_slice())
                    .collect();
                let mut v_refs: Vec<&mut [f32]> = self.scratch.v[..batch]
                    .iter_mut()
                    .map(|v| v.as_mut_slice())
                    .collect();
                batched_matmul_qkv(
                    &layer.wq.as_matrix(raw),
                    &layer.wk.as_matrix(raw),
                    &layer.wv.as_matrix(raw),
                    layer.bq.as_deref(),
                    layer.bk.as_deref(),
                    layer.bv.as_deref(),
                    &self.scratch.act_q8,
                    &norm_refs,
                    &mut q_refs,
                    &mut k_refs,
                    &mut v_refs,
                );
            }

            let layer_swa = self.config.layer_sliding_window(layer_idx);
            let use_swa_rope = layer_swa > 0 && self.rope_inv_freqs_swa.is_some();
            let (cos_table, sin_table) = if use_swa_rope {
                (&self.rope_cos_swa, &self.rope_sin_swa)
            } else {
                (&self.rope_cos, &self.rope_sin)
            };

            // Optional per-head QK-Norm (Qwen3 / Gemma 3), then precomputed RoPE + KV cache write.
            for b in 0..batch {
                if let Some(ref qn) = layer.q_norm {
                    for h in 0..n_heads {
                        rms_norm_inplace(
                            &mut self.scratch.q[b][h * head_dim..(h + 1) * head_dim],
                            qn,
                            eps,
                        );
                    }
                }
                if let Some(ref kn) = layer.k_norm {
                    for h in 0..n_kv_heads {
                        rms_norm_inplace(
                            &mut self.scratch.k[b][h * head_dim..(h + 1) * head_dim],
                            kn,
                            eps,
                        );
                    }
                }

                let pos = start_pos + b;
                let rope_off = pos * rope_half;
                let cos = &cos_table[rope_off..rope_off + rope_half];
                let sin = &sin_table[rope_off..rope_off + rope_half];

                apply_rope(&mut self.scratch.q[b], n_heads, head_dim, cos, sin, self.rope_neox);
                apply_rope(&mut self.scratch.k[b], n_kv_heads, head_dim, cos, sin, self.rope_neox);

                kv_cache.write_kv(layer_idx, pos, &self.scratch.k[b], &self.scratch.v[b]);
            }

            // Causal Grouped-Query Attention (f16 KV cache, optional SWA & logit softcap).
            if batch * n_heads * (start_pos + batch) >= PARALLEL_ATTN_THRESHOLD {
                struct SendPtrs<T>(Vec<T>);
                unsafe impl<T> Sync for SendPtrs<T> {}
                let q_ptrs = SendPtrs(self.scratch.q[..batch].iter().map(|v| v.as_ptr()).collect());
                let out_ptrs = SendPtrs(
                    self.scratch.attn_out[..batch]
                        .iter_mut()
                        .map(|v| v.as_mut_ptr())
                        .collect(),
                );
                let total_bh = batch * n_heads;
                let kv_ref: &KVCache = kv_cache;
                (0..total_bh).into_par_iter().for_each(|bh| {
                    let b = bh / n_heads;
                    let h = bh % n_heads;
                    let kv_h = h / heads_per_kv;
                    let pos = start_pos + b;
                    let max_k = if bidir_end > 0 && pos < bidir_end {
                        pos.max(bidir_end - 1)
                    } else {
                        pos
                    };
                    let seq_len = max_k + 1;
                    let t_start = if layer_swa > 0 {
                        seq_len.saturating_sub(layer_swa)
                    } else {
                        0
                    };
                    let win_len = seq_len - t_start;
                    let mut scores = vec![0.0f32; win_len];
                    let qp = &q_ptrs;
                    let op = &out_ptrs;
                    // SAFETY: each `(b, h)` owns a disjoint `head_dim` slice of `attn_out[b]`.
                    unsafe {
                        let q_head = std::slice::from_raw_parts(qp.0[b].add(h * head_dim), head_dim);
                        let mut max_score = f32::NEG_INFINITY;
                        for (i, score_slot) in scores.iter_mut().enumerate() {
                            let t = t_start + i;
                            let mut s =
                                dot_f32_f16(q_head, kv_ref.key_head(layer_idx, t, kv_h)) * attn_scale;
                            if attn_softcap > 0.0 {
                                s = attn_softcap * (s / attn_softcap).tanh();
                            }
                            *score_slot = s;
                            if s > max_score {
                                max_score = s;
                            }
                        }

                        let mut sum_exp = 0.0f32;
                        for s in scores.iter_mut() {
                            let e = (*s - max_score).exp();
                            *s = e;
                            sum_exp += e;
                        }
                        let inv_sum = 1.0 / sum_exp;

                        let out_head =
                            std::slice::from_raw_parts_mut(op.0[b].add(h * head_dim), head_dim);
                        out_head.fill(0.0);
                        for (i, &e) in scores.iter().enumerate() {
                            let t = t_start + i;
                            let prob = e * inv_sum;
                            axpy_f32_f16(out_head, prob, kv_ref.value_head(layer_idx, t, kv_h));
                        }
                    }
                });
            } else {
                for b in 0..batch {
                    let pos = start_pos + b;
                    let max_k = if bidir_end > 0 && pos < bidir_end {
                        pos.max(bidir_end - 1)
                    } else {
                        pos
                    };
                    let seq_len = max_k + 1;
                    let t_start = if layer_swa > 0 {
                        seq_len.saturating_sub(layer_swa)
                    } else {
                        0
                    };
                    let win_len = seq_len - t_start;
                    let scores = &mut self.scratch.scores[..win_len];

                    for h in 0..n_heads {
                        let kv_h = h / heads_per_kv;
                        let q_head = &self.scratch.q[b][h * head_dim..(h + 1) * head_dim];

                        let mut max_score = f32::NEG_INFINITY;
                        for (i, score_slot) in scores.iter_mut().enumerate() {
                            let t = t_start + i;
                            let mut s =
                                dot_f32_f16(q_head, kv_cache.key_head(layer_idx, t, kv_h)) * attn_scale;
                            if attn_softcap > 0.0 {
                                s = attn_softcap * (s / attn_softcap).tanh();
                            }
                            *score_slot = s;
                            if s > max_score {
                                max_score = s;
                            }
                        }

                        let mut sum_exp = 0.0f32;
                        for s in scores.iter_mut() {
                            let e = (*s - max_score).exp();
                            *s = e;
                            sum_exp += e;
                        }
                        let inv_sum = 1.0 / sum_exp;

                        let out_head =
                            &mut self.scratch.attn_out[b][h * head_dim..(h + 1) * head_dim];
                        out_head.fill(0.0);
                        for (i, &e) in scores.iter().enumerate() {
                            let t = t_start + i;
                            let prob = e * inv_sum;
                            axpy_f32_f16(out_head, prob, kv_cache.value_head(layer_idx, t, kv_h));
                        }
                    }
                }
            }

            // Batched O projection + optional post-attention RMSNorm (Gemma 2/3) + residual add.
            {
                let attn_refs: Vec<&[f32]> = self.scratch.attn_out[..batch]
                    .iter()
                    .map(|v| v.as_slice())
                    .collect();
                let mut proj_refs: Vec<&mut [f32]> = self.scratch.proj_out[..batch]
                    .iter_mut()
                    .map(|v| v.as_mut_slice())
                    .collect();
                batched_matmul(&layer.wo.as_matrix(raw), &attn_refs, &mut proj_refs);
            }
            for b in 0..batch {
                if let Some(ref pn) = layer.post_attn_norm {
                    rms_norm_inplace(&mut self.scratch.proj_out[b], pn, eps);
                }
                add_inplace(&mut self.scratch.hidden[b], &self.scratch.proj_out[b]);
            }

            // Pre-FFN RMSNorm.
            for b in 0..batch {
                rms_norm(
                    &self.scratch.hidden[b],
                    &layer.ffn_norm,
                    eps,
                    &mut self.scratch.norm_buf[b],
                );
            }

            // Fused SwiGLU MLP: single activation quantization + single Rayon dispatch for gate*up.
            {
                let norm_refs: Vec<&[f32]> = self.scratch.norm_buf[..batch]
                    .iter()
                    .map(|v| v.as_slice())
                    .collect();
                if can_quantize_acts {
                    self.scratch.act_q8.quantize_from(&norm_refs);
                }
                let mut gate_refs: Vec<&mut [f32]> = self.scratch.gate[..batch]
                    .iter_mut()
                    .map(|v| v.as_mut_slice())
                    .collect();
                if self.config.use_geglu {
                    batched_matmul_geglu(
                        &layer.w_gate.as_matrix(raw),
                        &layer.w_up.as_matrix(raw),
                        &self.scratch.act_q8,
                        &norm_refs,
                        &mut gate_refs,
                    );
                } else {
                    batched_matmul_swiglu(
                        &layer.w_gate.as_matrix(raw),
                        &layer.w_up.as_matrix(raw),
                        &self.scratch.act_q8,
                        &norm_refs,
                        &mut gate_refs,
                    );
                }
            }

            {
                let gate_refs: Vec<&[f32]> = self.scratch.gate[..batch]
                    .iter()
                    .map(|v| v.as_slice())
                    .collect();
                let mut proj_refs: Vec<&mut [f32]> = self.scratch.proj_out[..batch]
                    .iter_mut()
                    .map(|v| v.as_mut_slice())
                    .collect();
                batched_matmul(&layer.w_down.as_matrix(raw), &gate_refs, &mut proj_refs);
            }
            for b in 0..batch {
                if let Some(ref pn) = layer.post_ffw_norm {
                    rms_norm_inplace(&mut self.scratch.proj_out[b], pn, eps);
                }
                add_inplace(&mut self.scratch.hidden[b], &self.scratch.proj_out[b]);
            }
        }

        kv_cache.set_len(start_pos + batch);
    }

    /// Unified batched forward pass returning full logit vectors (`[1, vocab]` when
    /// `return_all_logits == false`, `[B, vocab]` when `true`).
    pub fn forward_batch(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        kv_cache: &mut KVCache,
        return_all_logits: bool,
    ) -> Vec<Vec<f32>> {
        let batch = tokens.len();
        self.forward_hidden(tokens, start_pos, kv_cache);

        let eps = self.config.rms_norm_eps;
        let out_mat = self.output.as_matrix(self.gguf.raw_data());
        let vocab_size = out_mat.rows;

        let final_cap = self.config.final_logit_softcap;
        if return_all_logits {
            for b in 0..batch {
                rms_norm(
                    &self.scratch.hidden[b],
                    &self.output_norm,
                    eps,
                    &mut self.scratch.norm_buf[b],
                );
            }
            let norm_refs: Vec<&[f32]> = self.scratch.norm_buf[..batch]
                .iter()
                .map(|v| v.as_slice())
                .collect();
            let mut logits = vec![vec![0.0f32; vocab_size]; batch];
            let mut logit_refs: Vec<&mut [f32]> =
                logits.iter_mut().map(|v| v.as_mut_slice()).collect();
            batched_matmul(&out_mat, &norm_refs, &mut logit_refs);
            if final_cap > 0.0 {
                for row in &mut logits {
                    for v in row {
                        *v = final_cap * (*v / final_cap).tanh();
                    }
                }
            }
            logits
        } else {
            rms_norm(
                &self.scratch.hidden[batch - 1],
                &self.output_norm,
                eps,
                &mut self.scratch.norm_buf[0],
            );
            let mut logits = vec![0.0f32; vocab_size];
            batched_matmul(
                &out_mat,
                &[self.scratch.norm_buf[0].as_slice()],
                &mut [logits.as_mut_slice()],
            );
            if final_cap > 0.0 {
                for v in &mut logits {
                    *v = final_cap * (*v / final_cap).tanh();
                }
            }
            vec![logits]
        }
    }

    /// Unified batched forward pass for greedy decoding with fused LM-head argmax.
    /// Avoids allocating and writing the `[B, vocab_size]` logits matrix entirely.
    pub fn forward_batch_argmax(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        kv_cache: &mut KVCache,
        return_all: bool,
    ) -> Vec<u32> {
        let batch = tokens.len();
        self.forward_hidden(tokens, start_pos, kv_cache);

        let eps = self.config.rms_norm_eps;
        let out_mat = self.output.as_matrix(self.gguf.raw_data());

        if return_all {
            for b in 0..batch {
                rms_norm(
                    &self.scratch.hidden[b],
                    &self.output_norm,
                    eps,
                    &mut self.scratch.norm_buf[b],
                );
            }
            let norm_refs: Vec<&[f32]> = self.scratch.norm_buf[..batch]
                .iter()
                .map(|v| v.as_slice())
                .collect();
            batched_matmul_argmax(&out_mat, &norm_refs)
        } else {
            rms_norm(
                &self.scratch.hidden[batch - 1],
                &self.output_norm,
                eps,
                &mut self.scratch.norm_buf[0],
            );
            batched_matmul_argmax(&out_mat, &[self.scratch.norm_buf[0].as_slice()])
        }
    }

    /// Run a forward pass over pre-computed embeddings (e.g. vision soft tokens),
    /// bypassing token lookup and `embd_scale`, with optional bidirectional span ending at `bidir_end`.
    pub fn forward_embeddings(
        &mut self,
        embs: &[f32],
        start_pos: usize,
        bidir_end: usize,
        kv_cache: &mut KVCache,
        return_all_logits: bool,
    ) -> Vec<Vec<f32>> {
        let batch = self.forward_hidden_embeddings(embs, start_pos, bidir_end, kv_cache);
        let eps = self.config.rms_norm_eps;
        let out_mat = self.output.as_matrix(self.gguf.raw_data());
        let vocab_size = out_mat.rows;
        let final_cap = self.config.final_logit_softcap;

        if return_all_logits {
            for b in 0..batch {
                rms_norm(&self.scratch.hidden[b], &self.output_norm, eps, &mut self.scratch.norm_buf[b]);
            }
            let norm_refs: Vec<&[f32]> = self.scratch.norm_buf[..batch].iter().map(|v| v.as_slice()).collect();
            let mut logits = vec![vec![0.0f32; vocab_size]; batch];
            let mut logit_refs: Vec<&mut [f32]> = logits.iter_mut().map(|v| v.as_mut_slice()).collect();
            batched_matmul(&out_mat, &norm_refs, &mut logit_refs);
            if final_cap > 0.0 {
                for row in &mut logits {
                    for v in row {
                        *v = final_cap * (*v / final_cap).tanh();
                    }
                }
            }
            logits
        } else {
            rms_norm(&self.scratch.hidden[batch - 1], &self.output_norm, eps, &mut self.scratch.norm_buf[0]);
            let mut logits = vec![0.0f32; vocab_size];
            batched_matmul(
                &out_mat,
                &[self.scratch.norm_buf[0].as_slice()],
                &mut [logits.as_mut_slice()],
            );
            if final_cap > 0.0 {
                for v in &mut logits {
                    *v = final_cap * (*v / final_cap).tanh();
                }
            }
            vec![logits]
        }
    }

    /// Greedy argmax variant of `forward_embeddings`.
    pub fn forward_embeddings_argmax(
        &mut self,
        embs: &[f32],
        start_pos: usize,
        bidir_end: usize,
        kv_cache: &mut KVCache,
        return_all: bool,
    ) -> Vec<u32> {
        let batch = self.forward_hidden_embeddings(embs, start_pos, bidir_end, kv_cache);
        let eps = self.config.rms_norm_eps;
        let out_mat = self.output.as_matrix(self.gguf.raw_data());

        if return_all {
            for b in 0..batch {
                rms_norm(&self.scratch.hidden[b], &self.output_norm, eps, &mut self.scratch.norm_buf[b]);
            }
            let norm_refs: Vec<&[f32]> = self.scratch.norm_buf[..batch].iter().map(|v| v.as_slice()).collect();
            batched_matmul_argmax(&out_mat, &norm_refs)
        } else {
            rms_norm(&self.scratch.hidden[batch - 1], &self.output_norm, eps, &mut self.scratch.norm_buf[0]);
            batched_matmul_argmax(&out_mat, &[self.scratch.norm_buf[0].as_slice()])
        }
    }
}

#[inline]
fn rms_norm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let mut sum_sq = 0.0f32;
    for &v in x {
        sum_sq += v * v;
    }
    let scale = 1.0 / (sum_sq / x.len() as f32 + eps).sqrt();
    for ((dst, &xv), &wv) in out.iter_mut().zip(x.iter()).zip(weight.iter()) {
        *dst = xv * scale * wv;
    }
}

#[inline]
fn rms_norm_inplace(x: &mut [f32], weight: &[f32], eps: f32) {
    let mut sum_sq = 0.0f32;
    for &v in x.iter() {
        sum_sq += v * v;
    }
    let scale = 1.0 / (sum_sq / x.len() as f32 + eps).sqrt();
    for (xv, &wv) in x.iter_mut().zip(weight.iter()) {
        *xv = *xv * scale * wv;
    }
}

#[inline]
fn add_inplace(dst: &mut [f32], src: &[f32]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += s;
    }
}

#[inline]
fn apply_rope(
    vec: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    cos: &[f32],
    sin: &[f32],
    neox: bool,
) {
    let rope_half = cos.len();
    for h in 0..n_heads {
        let head = &mut vec[h * head_dim..(h + 1) * head_dim];
        if neox {
            // NeoX split-half pairing: `(i, i + rope_half)` (used by Qwen2).
            for i in 0..rope_half {
                let c = cos[i];
                let s = sin[i];
                let x0 = head[i];
                let x1 = head[i + rope_half];
                head[i] = x0 * c - x1 * s;
                head[i + rope_half] = x0 * s + x1 * c;
            }
        } else {
            // Interleaved pairing: `(2 * i, 2 * i + 1)` (used by Llama).
            for i in 0..rope_half {
                let c = cos[i];
                let s = sin[i];
                let x0 = head[2 * i];
                let x1 = head[2 * i + 1];
                head[2 * i] = x0 * c - x1 * s;
                head[2 * i + 1] = x0 * s + x1 * c;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rms_norm_inplace_matches_out_of_place() {
        let input = [1.0f32, -2.0, 3.0, -4.0, 0.5, 1.5, -0.25, 2.25];
        let weight = [0.5f32, 1.0, 1.5, 2.0, 0.75, 1.25, 0.9, 1.1];
        let eps = 1e-6;
        let mut out = [0.0f32; 8];
        rms_norm(&input, &weight, eps, &mut out);

        let mut inplace = input;
        rms_norm_inplace(&mut inplace, &weight, eps);

        for (a, b) in out.iter().zip(inplace.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
}
