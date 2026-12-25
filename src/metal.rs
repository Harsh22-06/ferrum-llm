#[cfg(target_os = "macos")]
mod imp {
    use std::ffi::{c_char, c_void, CStr, CString};
    use std::ptr;

    use crate::gguf::{GgufFile, ModelConfig};
    use crate::quant::GgmlType;

    const MSL_SOURCE: &str = include_str!("kernels.metal");
    const METAL_MAX_BATCH: usize = 256;
    const METAL_MAX_LOGIT_BATCH: usize = 32;
    const ERR_BUF_LEN: usize = 512;

    extern "C" {
        fn ferrum_metal_create(
            msl_source: *const c_char,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> *mut c_void;
        fn ferrum_metal_destroy(ctx: *mut c_void);
        fn ferrum_metal_device_name(ctx: *mut c_void, out: *mut c_char, cap: usize);
        fn ferrum_metal_buffer_alloc(ctx: *mut c_void, size_bytes: usize) -> *mut c_void;
        fn ferrum_metal_buffer_wrap_nocopy(
            ctx: *mut c_void,
            ptr: *mut c_void,
            len: usize,
        ) -> *mut c_void;
        fn ferrum_metal_buffer_contents(buf: *mut c_void) -> *mut c_void;
        fn ferrum_metal_buffer_free(buf: *mut c_void);
        fn ferrum_metal_pipeline_get(
            ctx: *mut c_void,
            fn_name: *const c_char,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> *mut c_void;
        fn ferrum_metal_pipeline_get_safe(
            ctx: *mut c_void,
            fn_name: *const c_char,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> *mut c_void;
        fn ferrum_metal_pipeline_free(pso: *mut c_void);
        fn ferrum_metal_begin_cmd(ctx: *mut c_void) -> *mut c_void;
        fn ferrum_metal_barrier(cmd: *mut c_void);
        #[allow(clippy::too_many_arguments)]
        fn ferrum_metal_dispatch(
            cmd: *mut c_void,
            pso: *mut c_void,
            bufs: *const *mut c_void,
            offsets: *const usize,
            num_bufs: u32,
            params: *const c_void,
            params_len: usize,
            params_idx: u32,
            gx: u32,
            gy: u32,
            gz: u32,
            tx: u32,
            ty: u32,
            tz: u32,
        );
        fn ferrum_metal_commit_and_wait(
            cmd: *mut c_void,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> i32;
    }

    fn read_c_err(buf: &[c_char]) -> String {
        // SAFETY: `ferrum_metal_*` always NUL-terminates `err_buf` when non-empty.
        unsafe { CStr::from_ptr(buf.as_ptr()) }
            .to_string_lossy()
            .into_owned()
    }

    pub struct MetalContext {
        ptr: *mut c_void,
        pub device_name: String,
    }

    // SAFETY: Metal device, command queue, and compiled library are thread-safe to move across threads.
    unsafe impl Send for MetalContext {}

    impl MetalContext {
        pub fn new() -> Result<Self, String> {
            let src = CString::new(MSL_SOURCE).map_err(|_| "MSL source contained NUL byte")?;
            let mut err_buf = [0 as c_char; ERR_BUF_LEN];
            let ptr =
                unsafe { ferrum_metal_create(src.as_ptr(), err_buf.as_mut_ptr(), ERR_BUF_LEN) };
            if ptr.is_null() {
                return Err(read_c_err(&err_buf));
            }
            let mut name_buf = [0 as c_char; 128];
            unsafe { ferrum_metal_device_name(ptr, name_buf.as_mut_ptr(), name_buf.len()) };
            let device_name = read_c_err(&name_buf);
            Ok(Self { ptr, device_name })
        }

        pub fn alloc_buffer(&self, size_bytes: usize) -> Result<MetalBuffer, String> {
            let ptr = unsafe { ferrum_metal_buffer_alloc(self.ptr, size_bytes) };
            if ptr.is_null() {
                return Err(format!("Metal buffer allocation failed ({size_bytes} bytes)"));
            }
            Ok(MetalBuffer {
                ptr,
                len: size_bytes,
            })
        }

        /// Wrap an existing slice as a Metal buffer (attempts zero-copy page-aligned wrap first).
        ///
        /// # Safety
        /// Caller must ensure `data` outlives the returned `MetalBuffer` and is not mutated while GPU reads it.
        pub unsafe fn wrap_slice_nocopy(&self, data: &[u8]) -> Result<MetalBuffer, String> {
            let ptr = ferrum_metal_buffer_wrap_nocopy(
                self.ptr,
                data.as_ptr() as *mut c_void,
                data.len(),
            );
            if ptr.is_null() {
                return Err(format!(
                    "Metal buffer wrap failed ({} bytes exceeds maxBufferLength or OOM)",
                    data.len()
                ));
            }
            Ok(MetalBuffer {
                ptr,
                len: data.len(),
            })
        }

        pub fn pipeline(&self, name: &str) -> Result<MetalPipeline, String> {
            let cname = CString::new(name).map_err(|_| "kernel name contained NUL byte")?;
            let mut err_buf = [0 as c_char; ERR_BUF_LEN];
            let ptr = unsafe {
                ferrum_metal_pipeline_get(
                    self.ptr,
                    cname.as_ptr(),
                    err_buf.as_mut_ptr(),
                    ERR_BUF_LEN,
                )
            };
            if ptr.is_null() {
                return Err(read_c_err(&err_buf));
            }
            Ok(MetalPipeline { ptr })
        }

        pub fn pipeline_safe(&self, name: &str) -> Result<MetalPipeline, String> {
            let cname = CString::new(name).map_err(|_| "kernel name contained NUL byte")?;
            let mut err_buf = [0 as c_char; ERR_BUF_LEN];
            let ptr = unsafe {
                ferrum_metal_pipeline_get_safe(
                    self.ptr,
                    cname.as_ptr(),
                    err_buf.as_mut_ptr(),
                    ERR_BUF_LEN,
                )
            };
            if ptr.is_null() {
                return Err(read_c_err(&err_buf));
            }
            Ok(MetalPipeline { ptr })
        }

        pub fn begin_cmd(&self) -> Result<MetalCmd, String> {
            let ptr = unsafe { ferrum_metal_begin_cmd(self.ptr) };
            if ptr.is_null() {
                return Err("failed to create Metal command buffer".to_string());
            }
            Ok(MetalCmd { ptr })
        }
    }

    impl Drop for MetalContext {
        fn drop(&mut self) {
            unsafe { ferrum_metal_destroy(self.ptr) };
        }
    }

    pub struct MetalBuffer {
        ptr: *mut c_void,
        len: usize,
    }

    unsafe impl Send for MetalBuffer {}

    impl MetalBuffer {
        #[inline]
        pub fn raw(&self) -> *mut c_void {
            self.ptr
        }

        #[inline]
        pub fn as_mut_slice<T: Copy>(&mut self, count: usize) -> &mut [T] {
            assert!(count * std::mem::size_of::<T>() <= self.len);
            let p = unsafe { ferrum_metal_buffer_contents(self.ptr) } as *mut T;
            assert!(!p.is_null());
            unsafe { std::slice::from_raw_parts_mut(p, count) }
        }

        #[inline]
        pub fn as_slice<T: Copy>(&self, count: usize) -> &[T] {
            assert!(count * std::mem::size_of::<T>() <= self.len);
            let p = unsafe { ferrum_metal_buffer_contents(self.ptr) } as *const T;
            assert!(!p.is_null());
            unsafe { std::slice::from_raw_parts(p, count) }
        }

        pub fn write_slice<T: Copy>(&mut self, data: &[T]) {
            let dst = self.as_mut_slice::<T>(data.len());
            dst.copy_from_slice(data);
        }
    }

    impl Drop for MetalBuffer {
        fn drop(&mut self) {
            unsafe { ferrum_metal_buffer_free(self.ptr) };
        }
    }

    pub struct MetalPipeline {
        ptr: *mut c_void,
    }

    unsafe impl Send for MetalPipeline {}

    impl Drop for MetalPipeline {
        fn drop(&mut self) {
            unsafe { ferrum_metal_pipeline_free(self.ptr) };
        }
    }

    pub struct MetalCmd {
        ptr: *mut c_void,
    }

    impl MetalCmd {
        #[inline]
        pub fn barrier(&mut self) {
            unsafe { ferrum_metal_barrier(self.ptr) };
        }

        #[allow(clippy::too_many_arguments)]
        pub fn dispatch<P>(
            &mut self,
            pso: &MetalPipeline,
            bufs: &[*mut c_void],
            offsets: &[usize],
            params: &P,
            grid: (u32, u32, u32),
            tg: (u32, u32, u32),
        ) {
            debug_assert_eq!(bufs.len(), offsets.len());
            unsafe {
                ferrum_metal_dispatch(
                    self.ptr,
                    pso.ptr,
                    bufs.as_ptr(),
                    offsets.as_ptr(),
                    bufs.len() as u32,
                    (params as *const P).cast(),
                    std::mem::size_of::<P>(),
                    bufs.len() as u32,
                    grid.0,
                    grid.1,
                    grid.2,
                    tg.0,
                    tg.1,
                    tg.2,
                );
            }
        }

        pub fn commit_and_wait(self) -> Result<(), String> {
            let ptr = self.ptr;
            std::mem::forget(self);
            let mut err_buf = [0 as c_char; ERR_BUF_LEN];
            let rc =
                unsafe { ferrum_metal_commit_and_wait(ptr, err_buf.as_mut_ptr(), ERR_BUF_LEN) };
            if rc != 0 {
                return Err(read_c_err(&err_buf));
            }
            Ok(())
        }
    }

    impl Drop for MetalCmd {
        fn drop(&mut self) {
            // If dropped without commit_and_wait, still drain safely to release Obj-C ref.
            let mut err_buf = [0 as c_char; ERR_BUF_LEN];
            if !self.ptr.is_null() {
                unsafe { ferrum_metal_commit_and_wait(self.ptr, err_buf.as_mut_ptr(), ERR_BUF_LEN) };
                self.ptr = ptr::null_mut();
            }
        }
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct EmbedParams {
        hidden_dim: u32,
        row_bytes: u32,
        dtype: u32,
        batch: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct RmsNormParams {
        dim: u32,
        eps: f32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct RopeParams {
        n_heads: u32,
        head_dim: u32,
        rope_half: u32,
        start_pos: u32,
        neox: u32,
        kv_dim: u32,
        layer_off: u32,
        has_norm: u32,
        eps: f32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct MatmulParams {
        rows: u32,
        cols: u32,
        batch: u32,
        has_bias: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct AttnParams {
        n_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        kv_dim: u32,
        start_pos: u32,
        layer_off: u32,
        scale: f32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct ElemParams {
        count: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct ArgmaxParams {
        vocab_size: u32,
    }

    struct MatmulPipelines {
        q4_0: MetalPipeline,
        q4_0_b1: MetalPipeline,
        q4_0_swiglu_b1: MetalPipeline,
        q4_0_mm: MetalPipeline,
        q8_0: MetalPipeline,
        q8_0_b1: MetalPipeline,
        q8_0_swiglu_b1: MetalPipeline,
        q8_0_mm: MetalPipeline,
        q5_0: MetalPipeline,
        q5_0_mm: MetalPipeline,
        q4_k: MetalPipeline,
        q4_k_b1: MetalPipeline,
        q4_k_swiglu_b1: MetalPipeline,
        q4_k_mm: MetalPipeline,
        q5_k: MetalPipeline,
        q5_k_mm: MetalPipeline,
        q6_k: MetalPipeline,
        q6_k_b1: MetalPipeline,
        q6_k_swiglu_b1: MetalPipeline,
        q6_k_mm: MetalPipeline,
        f16: MetalPipeline,
        f16_mm: MetalPipeline,
        bf16: MetalPipeline,
        bf16_mm: MetalPipeline,
        f32_p: MetalPipeline,
        f32_mm: MetalPipeline,
    }

    impl MatmulPipelines {
        fn load(ctx: &MetalContext) -> Result<Self, String> {
            Ok(Self {
                q4_0: ctx.pipeline_safe("matmul_q4_0")?,
                q4_0_b1: ctx.pipeline_safe("matmul_q4_0_b1")?,
                q4_0_swiglu_b1: ctx.pipeline_safe("matmul_swiglu_q4_0_b1")?,
                q4_0_mm: ctx.pipeline("matmul_mm_q4_0")?,
                q8_0: ctx.pipeline_safe("matmul_q8_0")?,
                q8_0_b1: ctx.pipeline_safe("matmul_q8_0_b1")?,
                q8_0_swiglu_b1: ctx.pipeline_safe("matmul_swiglu_q8_0_b1")?,
                q8_0_mm: ctx.pipeline("matmul_mm_q8_0")?,
                q5_0: ctx.pipeline_safe("matmul_q5_0")?,
                q5_0_mm: ctx.pipeline("matmul_mm_q5_0")?,
                q4_k: ctx.pipeline_safe("matmul_q4_k")?,
                q4_k_b1: ctx.pipeline_safe("matmul_q4_k_b1")?,
                q4_k_swiglu_b1: ctx.pipeline_safe("matmul_swiglu_q4_k_b1")?,
                q4_k_mm: ctx.pipeline("matmul_mm_q4_k")?,
                q5_k: ctx.pipeline_safe("matmul_q5_k")?,
                q5_k_mm: ctx.pipeline("matmul_mm_q5_k")?,
                q6_k: ctx.pipeline_safe("matmul_q6_k")?,
                q6_k_b1: ctx.pipeline_safe("matmul_q6_k_b1")?,
                q6_k_swiglu_b1: ctx.pipeline_safe("matmul_swiglu_q6_k_b1")?,
                q6_k_mm: ctx.pipeline("matmul_mm_q6_k")?,
                f16: ctx.pipeline_safe("matmul_f16")?,
                f16_mm: ctx.pipeline("matmul_mm_f16")?,
                bf16: ctx.pipeline_safe("matmul_bf16")?,
                bf16_mm: ctx.pipeline("matmul_mm_bf16")?,
                f32_p: ctx.pipeline_safe("matmul_f32")?,
                f32_mm: ctx.pipeline("matmul_mm_f32")?,
            })
        }

        fn for_dtype(&self, dtype: GgmlType) -> &MetalPipeline {
            match dtype {
                GgmlType::Q4_0 => &self.q4_0,
                GgmlType::Q8_0 => &self.q8_0,
                GgmlType::Q5_0 => &self.q5_0,
                GgmlType::Q4_K => &self.q4_k,
                GgmlType::Q5_K => &self.q5_k,
                GgmlType::Q6_K => &self.q6_k,
                GgmlType::F16 => &self.f16,
                GgmlType::BF16 => &self.bf16,
                GgmlType::F32 => &self.f32_p,
            }
        }

        fn for_dtype_b1(&self, dtype: GgmlType) -> Option<&MetalPipeline> {
            match dtype {
                GgmlType::Q4_0 => Some(&self.q4_0_b1),
                GgmlType::Q8_0 => Some(&self.q8_0_b1),
                GgmlType::Q4_K => Some(&self.q4_k_b1),
                GgmlType::Q6_K => Some(&self.q6_k_b1),
                _ => None,
            }
        }

        fn for_dtype_swiglu_b1(&self, dtype: GgmlType) -> Option<&MetalPipeline> {
            match dtype {
                GgmlType::Q4_0 => Some(&self.q4_0_swiglu_b1),
                GgmlType::Q8_0 => Some(&self.q8_0_swiglu_b1),
                GgmlType::Q4_K => Some(&self.q4_k_swiglu_b1),
                GgmlType::Q6_K => Some(&self.q6_k_swiglu_b1),
                _ => None,
            }
        }

        fn for_dtype_mm(&self, dtype: GgmlType) -> &MetalPipeline {
            match dtype {
                GgmlType::Q4_0 => &self.q4_0_mm,
                GgmlType::Q8_0 => &self.q8_0_mm,
                GgmlType::Q5_0 => &self.q5_0_mm,
                GgmlType::Q4_K => &self.q4_k_mm,
                GgmlType::Q5_K => &self.q5_k_mm,
                GgmlType::Q6_K => &self.q6_k_mm,
                GgmlType::F16 => &self.f16_mm,
                GgmlType::BF16 => &self.bf16_mm,
                GgmlType::F32 => &self.f32_mm,
            }
        }
    }

    #[derive(Clone, Copy)]
    struct GpuTensor {
        offset: usize,
        rows: usize,
        cols: usize,
        dtype: GgmlType,
    }

    impl GpuTensor {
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
            let (offset, _byte_len, dtype) = gguf.tensor_range(name)?;
            Ok(Self {
                offset,
                rows: info.dims[1] as usize,
                cols: info.dims[0] as usize,
                dtype,
            })
        }

        #[inline]
        fn row_bytes(&self) -> usize {
            (self.cols / self.dtype.block_elems()) * self.dtype.block_bytes()
        }
    }

    struct GpuLayer {
        attn_norm_off: usize,
        ffn_norm_off: usize,
        wq: GpuTensor,
        wk: GpuTensor,
        wv: GpuTensor,
        wo: GpuTensor,
        bq_off: Option<usize>,
        bk_off: Option<usize>,
        bv_off: Option<usize>,
        q_norm_off: Option<usize>,
        k_norm_off: Option<usize>,
        w_gate: GpuTensor,
        w_up: GpuTensor,
        w_down: GpuTensor,
    }

    fn dtype_id(dtype: GgmlType) -> u32 {
        match dtype {
            GgmlType::F32 => 0,
            GgmlType::F16 => 1,
            GgmlType::Q4_0 => 2,
            GgmlType::Q5_0 => 6,
            GgmlType::Q8_0 => 8,
            GgmlType::Q4_K => 12,
            GgmlType::Q5_K => 13,
            GgmlType::Q6_K => 14,
            GgmlType::BF16 => 30,
        }
    }

    /// Unified batched Transformer running completely on Apple Metal GPU with zero-copy weights.
    ///
    /// **CRITICAL DROP ORDER:** All Metal buffers (`weights_buf`, caches, scratch, norms),
    /// pipelines, and `ctx` are declared BEFORE `gguf: GgufFile` so Metal releases its
    /// `newBufferWithBytesNoCopy` handle before the mmap is unmapped.
    pub struct MetalTransformer {
        // Metal resources (dropped first, in declaration order).
        weights_buf: MetalBuffer,
        norms_buf: MetalBuffer,
        rope_cos_buf: MetalBuffer,
        rope_sin_buf: MetalBuffer,
        k_cache_buf: MetalBuffer,
        v_cache_buf: MetalBuffer,
        token_ids_buf: MetalBuffer,
        hidden_buf: MetalBuffer,
        norm_buf: MetalBuffer,
        q_buf: MetalBuffer,
        k_buf: MetalBuffer,
        v_buf: MetalBuffer,
        attn_out_buf: MetalBuffer,
        proj_out_buf: MetalBuffer,
        gate_buf: MetalBuffer,
        up_buf: MetalBuffer,
        logits_buf: MetalBuffer,
        argmax_out_buf: MetalBuffer,

        p_embed: MetalPipeline,
        p_rms_norm: MetalPipeline,
        p_rope_q: MetalPipeline,
        p_rope_k_kv: MetalPipeline,
        p_attn: MetalPipeline,
        p_swiglu: MetalPipeline,
        p_add_rms_norm: MetalPipeline,
        p_argmax: MetalPipeline,
        p_matmul: MatmulPipelines,
        ctx: MetalContext,

        // Metadata & model structure (dropped after Metal resources).
        pub config: ModelConfig,
        pub max_seq_len: usize,
        kv_len: usize,
        rope_neox: bool,
        token_embd: GpuTensor,
        output: GpuTensor,
        output_norm_off: usize,
        layers: Vec<GpuLayer>,
        gguf: GgufFile,
    }

    impl MetalTransformer {
        /// Construct a `MetalTransformer` from a parsed `GgufFile` and pre-allocate `f16` KV cache.
        pub fn from_gguf(gguf: GgufFile, max_seq_len: usize) -> Result<Self, String> {
            let config = gguf.model_config()?;
            if config.head_dim > 256 {
                return Err(format!(
                    "Metal backend supports head_dim <= 256 (got {})",
                    config.head_dim
                ));
            }
            if max_seq_len == 0 {
                return Err("max_seq_len must be > 0".to_string());
            }

            let ctx = MetalContext::new()?;

            let p_embed = ctx.pipeline("embed_lookup")?;
            let p_rms_norm = ctx.pipeline("rms_norm")?;
            let p_rope_q = ctx.pipeline("rope_q")?;
            let p_rope_k_kv = ctx.pipeline("rope_k_and_kv_write")?;
            let p_attn = ctx.pipeline("gqa_causal_attention")?;
            let p_swiglu = ctx.pipeline("swiglu_mul")?;
            let p_add_rms_norm = ctx.pipeline("add_residual_rms_norm")?;
            let p_argmax = ctx.pipeline("argmax_rows")?;
            let p_matmul = MatmulPipelines::load(&ctx)?;

            // Zero-copy wrap the entire GGUF mmap (falls back to copy only if unaligned).
            let raw = gguf.raw_data();
            let weights_buf = unsafe { ctx.wrap_slice_nocopy(raw)? };

            // Pack all 1D F32 weights (norms & optional biases) into one shared GPU buffer.
            // Offset 0 holds a 4-byte zero sentinel used when a bias tensor is absent.
            let mut packed_norms: Vec<f32> = vec![0.0f32];
            let mut push_norm = |data: &[f32]| -> usize {
                let off_bytes = packed_norms.len() * 4;
                packed_norms.extend_from_slice(data);
                off_bytes
            };

            let token_embd = GpuTensor::from_gguf(&gguf, "token_embd.weight")?;
            let output_norm_off = push_norm(&gguf.tensor_f32("output_norm.weight")?);
            let output = if gguf.tensor_info("output.weight").is_some() {
                GpuTensor::from_gguf(&gguf, "output.weight")?
            } else {
                token_embd
            };

            let mut layers = Vec::with_capacity(config.n_layers);
            for l in 0..config.n_layers {
                let attn_norm_off = push_norm(&gguf.tensor_f32(&format!("blk.{l}.attn_norm.weight"))?);
                let ffn_norm_off = push_norm(&gguf.tensor_f32(&format!("blk.{l}.ffn_norm.weight"))?);

                let wq = GpuTensor::from_gguf(&gguf, &format!("blk.{l}.attn_q.weight"))?;
                let wk = GpuTensor::from_gguf(&gguf, &format!("blk.{l}.attn_k.weight"))?;
                let wv = GpuTensor::from_gguf(&gguf, &format!("blk.{l}.attn_v.weight"))?;
                let wo = GpuTensor::from_gguf(&gguf, &format!("blk.{l}.attn_output.weight"))?;

                let mut opt_tensor = |suffix: &str| -> Result<Option<usize>, String> {
                    let name = format!("blk.{l}.{suffix}");
                    if gguf.tensor_info(&name).is_some() {
                        Ok(Some(push_norm(&gguf.tensor_f32(&name)?)))
                    } else {
                        Ok(None)
                    }
                };
                let bq_off = opt_tensor("attn_q.bias")?;
                let bk_off = opt_tensor("attn_k.bias")?;
                let bv_off = opt_tensor("attn_v.bias")?;
                let q_norm_off = opt_tensor("attn_q_norm.weight")?;
                let k_norm_off = opt_tensor("attn_k_norm.weight")?;

                let w_gate = GpuTensor::from_gguf(&gguf, &format!("blk.{l}.ffn_gate.weight"))?;
                let w_up = GpuTensor::from_gguf(&gguf, &format!("blk.{l}.ffn_up.weight"))?;
                let w_down = GpuTensor::from_gguf(&gguf, &format!("blk.{l}.ffn_down.weight"))?;

                layers.push(GpuLayer {
                    attn_norm_off,
                    ffn_norm_off,
                    wq,
                    wk,
                    wv,
                    wo,
                    bq_off,
                    bk_off,
                    bv_off,
                    q_norm_off,
                    k_norm_off,
                    w_gate,
                    w_up,
                    w_down,
                });
            }

            let mut norms_buf = ctx.alloc_buffer(packed_norms.len() * 4)?;
            norms_buf.write_slice(&packed_norms);

            // Precompute RoPE (cos, sin) tables in f64 for `max_seq_len` positions.
            let rope_half = config.rope_dim / 2;
            let rope_factors = if gguf.tensor_info("rope_freqs.weight").is_some() {
                Some(gguf.tensor_f32("rope_freqs.weight")?)
            } else {
                None
            };
            let base = config.rope_freq_base as f64;
            let mut inv_freqs = Vec::with_capacity(rope_half);
            for i in 0..rope_half {
                let mut inv = 1.0 / base.powf((2 * i) as f64 / config.rope_dim as f64);
                if let Some(ref factors) = rope_factors {
                    if let Some(&f) = factors.get(i) {
                        inv /= f as f64;
                    }
                }
                inv_freqs.push(inv);
            }
            let mut rope_cos = Vec::with_capacity(max_seq_len * rope_half);
            let mut rope_sin = Vec::with_capacity(max_seq_len * rope_half);
            for pos in 0..max_seq_len {
                let p = pos as f64;
                for &inv in &inv_freqs {
                    let angle = p * inv;
                    rope_cos.push(angle.cos() as f32);
                    rope_sin.push(angle.sin() as f32);
                }
            }
            let mut rope_cos_buf = ctx.alloc_buffer(rope_cos.len() * 4)?;
            rope_cos_buf.write_slice(&rope_cos);
            let mut rope_sin_buf = ctx.alloc_buffer(rope_sin.len() * 4)?;
            rope_sin_buf.write_slice(&rope_sin);

            // Allocate contiguous f16 KV caches: [n_layers, max_seq_len, kv_dim].
            let kv_dim = config.n_kv_heads * config.head_dim;
            let kv_elems = config.n_layers * max_seq_len * kv_dim;
            let k_cache_buf = ctx.alloc_buffer(kv_elems * 2)?;
            let v_cache_buf = ctx.alloc_buffer(kv_elems * 2)?;

            // Compact reusable scratch buffers sized for METAL_MAX_BATCH.
            let hidden_dim = config.hidden_dim;
            let q_dim = config.n_heads * config.head_dim;
            let ffn_dim = config.ffn_dim;
            let vocab_size = output.rows;
            let b = METAL_MAX_BATCH;

            let token_ids_buf = ctx.alloc_buffer(b * 4)?;
            let hidden_buf = ctx.alloc_buffer(b * hidden_dim * 4)?;
            let norm_buf = ctx.alloc_buffer(b * hidden_dim * 4)?;
            let q_buf = ctx.alloc_buffer(b * q_dim * 4)?;
            let k_buf = ctx.alloc_buffer(b * kv_dim * 4)?;
            let v_buf = ctx.alloc_buffer(b * kv_dim * 4)?;
            let attn_out_buf = ctx.alloc_buffer(b * q_dim * 4)?;
            let proj_out_buf = ctx.alloc_buffer(b * hidden_dim * 4)?;
            let gate_buf = ctx.alloc_buffer(b * ffn_dim * 4)?;
            let up_buf = ctx.alloc_buffer(b * ffn_dim * 4)?;
            let logits_buf = ctx.alloc_buffer(METAL_MAX_LOGIT_BATCH * vocab_size * 4)?;
            let argmax_out_buf = ctx.alloc_buffer(METAL_MAX_LOGIT_BATCH * 4)?;

            let rope_neox = matches!(config.arch.as_str(), "qwen2" | "qwen3");

            Ok(Self {
                weights_buf,
                norms_buf,
                rope_cos_buf,
                rope_sin_buf,
                k_cache_buf,
                v_cache_buf,
                token_ids_buf,
                hidden_buf,
                norm_buf,
                q_buf,
                k_buf,
                v_buf,
                attn_out_buf,
                proj_out_buf,
                gate_buf,
                up_buf,
                logits_buf,
                argmax_out_buf,
                p_embed,
                p_rms_norm,
                p_rope_q,
                p_rope_k_kv,
                p_attn,
                p_swiglu,
                p_add_rms_norm,
                p_argmax,
                p_matmul,
                ctx,
                config,
                max_seq_len,
                kv_len: 0,
                rope_neox,
                token_embd,
                output,
                output_norm_off,
                layers,
                gguf,
            })
        }

        #[inline]
        pub fn device_name(&self) -> &str {
            &self.ctx.device_name
        }

        #[inline]
        pub fn gguf(&self) -> &GgufFile {
            &self.gguf
        }

        #[inline]
        pub fn kv_len(&self) -> usize {
            self.kv_len
        }

        #[inline]
        pub fn kv_truncate(&mut self, new_len: usize) {
            debug_assert!(new_len <= self.kv_len);
            self.kv_len = new_len;
        }

        #[inline]
        pub fn kv_clear(&mut self) {
            self.kv_len = 0;
        }

        #[allow(clippy::too_many_arguments)]
        fn encode_matmul(
            &self,
            cmd: &mut MetalCmd,
            w: GpuTensor,
            x_buf: &MetalBuffer,
            x_off: usize,
            bias_off: Option<usize>,
            out_buf: &MetalBuffer,
            batch: usize,
        ) {
            let params = MatmulParams {
                rows: w.rows as u32,
                cols: w.cols as u32,
                batch: batch as u32,
                has_bias: u32::from(bias_off.is_some()),
            };
            let bufs = [
                self.weights_buf.raw(),
                x_buf.raw(),
                self.norms_buf.raw(),
                out_buf.raw(),
            ];
            let offsets = [w.offset, x_off, bias_off.unwrap_or(0), 0];
            if batch == 1 {
                if let Some(pso_b1) = self.p_matmul.for_dtype_b1(w.dtype) {
                    let gx = w.rows.div_ceil(8) as u32;
                    cmd.dispatch(pso_b1, &bufs, &offsets, &params, (gx, 1, 1), (32, 4, 1));
                    return;
                }
            }
            if batch >= 18 {
                let pso_mm = self.p_matmul.for_dtype_mm(w.dtype);
                let gx = w.rows.div_ceil(64) as u32;
                let gy = batch.div_ceil(32) as u32;
                cmd.dispatch(pso_mm, &bufs, &offsets, &params, (gx, gy, 1), (32, 4, 1));
                return;
            }
            let pso = self.p_matmul.for_dtype(w.dtype);
            let gx = w.rows.div_ceil(4) as u32;
            let gy = batch.div_ceil(8) as u32;
            cmd.dispatch(pso, &bufs, &offsets, &params, (gx, gy, 1), (32, 4, 1));
        }

        fn encode_layers(&self, cmd: &mut MetalCmd, batch: usize, start_pos: usize) {
            let hidden_dim = self.config.hidden_dim;
            let n_heads = self.config.n_heads;
            let n_kv_heads = self.config.n_kv_heads;
            let head_dim = self.config.head_dim;
            let kv_dim = n_kv_heads * head_dim;
            let ffn_dim = self.config.ffn_dim;
            let eps = self.config.rms_norm_eps;
            let rope_half = self.config.rope_dim / 2;
            let attn_scale = 1.0 / (head_dim as f32).sqrt();
            let neox = u32::from(self.rope_neox);
            let ffn_count = batch * ffn_dim;
            let ffn_gx = ffn_count.div_ceil(256) as u32;

            // Pre-attention RMSNorm for layer 0 (subsequent layers fuse residual + RMSNorm).
            if let Some(first) = self.layers.first() {
                cmd.dispatch(
                    &self.p_rms_norm,
                    &[
                        self.hidden_buf.raw(),
                        self.norms_buf.raw(),
                        self.norm_buf.raw(),
                    ],
                    &[0, first.attn_norm_off, 0],
                    &RmsNormParams {
                        dim: hidden_dim as u32,
                        eps,
                    },
                    (batch as u32, 1, 1),
                    (256, 1, 1),
                );
                cmd.barrier();
            }

            for (l, layer) in self.layers.iter().enumerate() {
                let layer_off = (l * self.max_seq_len * kv_dim) as u32;

                // Q/K/V projections (concurrent reads of norm_buf -> disjoint q/k/v buffers).
                self.encode_matmul(cmd, layer.wq, &self.norm_buf, 0, layer.bq_off, &self.q_buf, batch);
                self.encode_matmul(cmd, layer.wk, &self.norm_buf, 0, layer.bk_off, &self.k_buf, batch);
                self.encode_matmul(cmd, layer.wv, &self.norm_buf, 0, layer.bv_off, &self.v_buf, batch);
                cmd.barrier();

                // Fused optional per-head QK-Norm + RoPE + KV cache write (concurrent q vs k/v).
                cmd.dispatch(
                    &self.p_rope_q,
                    &[
                        self.q_buf.raw(),
                        self.rope_cos_buf.raw(),
                        self.rope_sin_buf.raw(),
                        self.norms_buf.raw(),
                    ],
                    &[0, 0, 0, layer.q_norm_off.unwrap_or(0)],
                    &RopeParams {
                        n_heads: n_heads as u32,
                        head_dim: head_dim as u32,
                        rope_half: rope_half as u32,
                        start_pos: start_pos as u32,
                        neox,
                        kv_dim: kv_dim as u32,
                        layer_off,
                        has_norm: u32::from(layer.q_norm_off.is_some()),
                        eps,
                    },
                    (n_heads as u32, batch as u32, 1),
                    (32, 1, 1),
                );
                cmd.dispatch(
                    &self.p_rope_k_kv,
                    &[
                        self.k_buf.raw(),
                        self.v_buf.raw(),
                        self.rope_cos_buf.raw(),
                        self.rope_sin_buf.raw(),
                        self.k_cache_buf.raw(),
                        self.v_cache_buf.raw(),
                        self.norms_buf.raw(),
                    ],
                    &[0, 0, 0, 0, 0, 0, layer.k_norm_off.unwrap_or(0)],
                    &RopeParams {
                        n_heads: n_kv_heads as u32,
                        head_dim: head_dim as u32,
                        rope_half: rope_half as u32,
                        start_pos: start_pos as u32,
                        neox,
                        kv_dim: kv_dim as u32,
                        layer_off,
                        has_norm: u32::from(layer.k_norm_off.is_some()),
                        eps,
                    },
                    (n_kv_heads as u32, batch as u32, 1),
                    (32, 1, 1),
                );
                cmd.barrier();

                // Vectorized causal GQA attention (half4/float4 KV loads, 8 simdgroups).
                cmd.dispatch(
                    &self.p_attn,
                    &[
                        self.q_buf.raw(),
                        self.k_cache_buf.raw(),
                        self.v_cache_buf.raw(),
                        self.attn_out_buf.raw(),
                    ],
                    &[0, 0, 0, 0],
                    &AttnParams {
                        n_heads: n_heads as u32,
                        n_kv_heads: n_kv_heads as u32,
                        head_dim: head_dim as u32,
                        kv_dim: kv_dim as u32,
                        start_pos: start_pos as u32,
                        layer_off,
                        scale: attn_scale,
                    },
                    (n_heads as u32, batch as u32, 1),
                    (32, 8, 1),
                );
                cmd.barrier();

                // O projection + fused residual add & pre-FFN RMSNorm.
                self.encode_matmul(cmd, layer.wo, &self.attn_out_buf, 0, None, &self.proj_out_buf, batch);
                cmd.barrier();
                cmd.dispatch(
                    &self.p_add_rms_norm,
                    &[
                        self.hidden_buf.raw(),
                        self.proj_out_buf.raw(),
                        self.norms_buf.raw(),
                        self.norm_buf.raw(),
                    ],
                    &[0, 0, layer.ffn_norm_off, 0],
                    &RmsNormParams {
                        dim: hidden_dim as u32,
                        eps,
                    },
                    (batch as u32, 1, 1),
                    (256, 1, 1),
                );
                cmd.barrier();

                // SwiGLU MLP: fused gate+up+silu for B=1 when dtypes match; concurrent gate/up otherwise.
                if batch == 1 && layer.w_gate.dtype == layer.w_up.dtype {
                    if let Some(pso_swiglu) = self.p_matmul.for_dtype_swiglu_b1(layer.w_gate.dtype) {
                        let gx = layer.w_gate.rows.div_ceil(8) as u32;
                        cmd.dispatch(
                            pso_swiglu,
                            &[
                                self.weights_buf.raw(),
                                self.weights_buf.raw(),
                                self.norm_buf.raw(),
                                self.gate_buf.raw(),
                            ],
                            &[layer.w_gate.offset, layer.w_up.offset, 0, 0],
                            &MatmulParams {
                                rows: layer.w_gate.rows as u32,
                                cols: layer.w_gate.cols as u32,
                                batch: 1,
                                has_bias: 0,
                            },
                            (gx, 1, 1),
                            (32, 4, 1),
                        );
                        cmd.barrier();
                    } else {
                        self.encode_matmul(cmd, layer.w_gate, &self.norm_buf, 0, None, &self.gate_buf, batch);
                        self.encode_matmul(cmd, layer.w_up, &self.norm_buf, 0, None, &self.up_buf, batch);
                        cmd.barrier();
                        cmd.dispatch(
                            &self.p_swiglu,
                            &[self.gate_buf.raw(), self.up_buf.raw()],
                            &[0, 0],
                            &ElemParams {
                                count: ffn_count as u32,
                            },
                            (ffn_gx, 1, 1),
                            (256, 1, 1),
                        );
                        cmd.barrier();
                    }
                } else {
                    self.encode_matmul(cmd, layer.w_gate, &self.norm_buf, 0, None, &self.gate_buf, batch);
                    self.encode_matmul(cmd, layer.w_up, &self.norm_buf, 0, None, &self.up_buf, batch);
                    cmd.barrier();
                    cmd.dispatch(
                        &self.p_swiglu,
                        &[self.gate_buf.raw(), self.up_buf.raw()],
                        &[0, 0],
                        &ElemParams {
                            count: ffn_count as u32,
                        },
                        (ffn_gx, 1, 1),
                        (256, 1, 1),
                    );
                    cmd.barrier();
                }

                self.encode_matmul(cmd, layer.w_down, &self.gate_buf, 0, None, &self.proj_out_buf, batch);
                cmd.barrier();
                if let Some(next_layer) = self.layers.get(l + 1) {
                    // Fuse residual add with next layer's pre-attention RMSNorm.
                    cmd.dispatch(
                        &self.p_add_rms_norm,
                        &[
                            self.hidden_buf.raw(),
                            self.proj_out_buf.raw(),
                            self.norms_buf.raw(),
                            self.norm_buf.raw(),
                        ],
                        &[0, 0, next_layer.attn_norm_off, 0],
                        &RmsNormParams {
                            dim: hidden_dim as u32,
                            eps,
                        },
                        (batch as u32, 1, 1),
                        (256, 1, 1),
                    );
                    cmd.barrier();
                }
                // For the last layer, `run_forward` fuses final residual add + output_norm
                // directly on only the token(s) that need logits (and skips it on non-last chunks).
            }
        }

        fn run_forward(
            &mut self,
            tokens: &[u32],
            start_pos: usize,
            return_all: bool,
            do_argmax: bool,
        ) -> Result<usize, String> {
            let total = tokens.len();
            assert!(total > 0, "forward_batch requires at least one token");
            assert!(
                start_pos + total <= self.max_seq_len,
                "sequence length {} exceeds Metal KV cache capacity {}",
                start_pos + total,
                self.max_seq_len
            );

            let hidden_dim = self.config.hidden_dim;
            let eps = self.config.rms_norm_eps;
            let vocab_size = self.output.rows;
            let embd_row_bytes = self.token_embd.row_bytes() as u32;
            let embd_dtype = dtype_id(self.token_embd.dtype);

            let mut processed = 0usize;
            let mut out_rows = 1usize;
            let max_chunk = if return_all {
                METAL_MAX_LOGIT_BATCH
            } else {
                METAL_MAX_BATCH
            };

            while processed < total {
                let chunk_end = (processed + max_chunk).min(total);
                let chunk = &tokens[processed..chunk_end];
                let chunk_len = chunk.len();
                let chunk_pos = start_pos + processed;
                let is_last_chunk = chunk_end == total;

                self.token_ids_buf.write_slice(chunk);

                let mut cmd = self.ctx.begin_cmd()?;

                // Embedding lookup.
                cmd.dispatch(
                    &self.p_embed,
                    &[
                        self.weights_buf.raw(),
                        self.token_ids_buf.raw(),
                        self.hidden_buf.raw(),
                    ],
                    &[self.token_embd.offset, 0, 0],
                    &EmbedParams {
                        hidden_dim: hidden_dim as u32,
                        row_bytes: embd_row_bytes,
                        dtype: embd_dtype,
                        batch: chunk_len as u32,
                    },
                    (chunk_len as u32, 1, 1),
                    (256, 1, 1),
                );
                cmd.barrier();

                // All Transformer layers in the same command buffer.
                self.encode_layers(&mut cmd, chunk_len, chunk_pos);

                // Fused final FFN residual add + RMSNorm + LM head only when needed.
                if is_last_chunk {
                    let (lm_hidden_off, lm_batch) = if return_all {
                        (0usize, chunk_len)
                    } else {
                        ((chunk_len - 1) * hidden_dim * 4, 1usize)
                    };
                    out_rows = lm_batch;

                    cmd.dispatch(
                        &self.p_add_rms_norm,
                        &[
                            self.hidden_buf.raw(),
                            self.proj_out_buf.raw(),
                            self.norms_buf.raw(),
                            self.norm_buf.raw(),
                        ],
                        &[lm_hidden_off, lm_hidden_off, self.output_norm_off, 0],
                        &RmsNormParams {
                            dim: hidden_dim as u32,
                            eps,
                        },
                        (lm_batch as u32, 1, 1),
                        (256, 1, 1),
                    );
                    cmd.barrier();
                    self.encode_matmul(
                        &mut cmd,
                        self.output,
                        &self.norm_buf,
                        0,
                        None,
                        &self.logits_buf,
                        lm_batch,
                    );
                    if do_argmax {
                        cmd.barrier();
                        cmd.dispatch(
                            &self.p_argmax,
                            &[self.logits_buf.raw(), self.argmax_out_buf.raw()],
                            &[0, 0],
                            &ArgmaxParams {
                                vocab_size: vocab_size as u32,
                            },
                            (lm_batch as u32, 1, 1),
                            (256, 1, 1),
                        );
                    }
                }

                cmd.commit_and_wait()?;
                processed = chunk_end;
            }

            self.kv_len = start_pos + total;
            Ok(out_rows)
        }

        pub fn forward_batch(
            &mut self,
            tokens: &[u32],
            start_pos: usize,
            return_all_logits: bool,
        ) -> Vec<Vec<f32>> {
            let out_rows = self
                .run_forward(tokens, start_pos, return_all_logits, false)
                .expect("Metal forward_batch failed");
            let vocab = self.output.rows;
            let flat = self.logits_buf.as_slice::<f32>(out_rows * vocab);
            (0..out_rows)
                .map(|b| flat[b * vocab..(b + 1) * vocab].to_vec())
                .collect()
        }

        pub fn forward_batch_argmax(
            &mut self,
            tokens: &[u32],
            start_pos: usize,
            return_all: bool,
        ) -> Vec<u32> {
            let out_rows = self
                .run_forward(tokens, start_pos, return_all, true)
                .expect("Metal forward_batch_argmax failed");
            self.argmax_out_buf.as_slice::<u32>(out_rows).to_vec()
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::kv_cache::KVCache;
        use crate::model::Transformer;
        use crate::quant::{matmul_scalar, QuantMatrix};
        use half::f16;
        use std::path::Path;

        fn l2_rel_err(a: &[f32], b: &[f32]) -> f32 {
            let mut max_err = 0.0f32;
            let norm_b: f32 = b.iter().map(|v| v * v).sum::<f32>().sqrt().max(1.0);
            for (&x, &y) in a.iter().zip(b.iter()) {
                let err = (x - y).abs() / norm_b;
                if err > max_err {
                    max_err = err;
                }
            }
            max_err
        }

        fn make_synthetic_weights(dtype: GgmlType, rows: usize, cols: usize) -> Vec<u8> {
            let row_bytes = (cols / dtype.block_elems()) * dtype.block_bytes();
            let mut data = vec![0u8; rows * row_bytes];
            let mut seed = 0x1234_5678_9ABC_DEF0u64 ^ (dtype_id(dtype) as u64);
            let mut next_u8 = || -> u8 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (seed >> 32) as u8
            };
            let f16_small = |s: u8| f16::from_f32(((s as i8) as f32) * 0.002).to_bits().to_le_bytes();

            for r in 0..rows {
                let row = &mut data[r * row_bytes..(r + 1) * row_bytes];
                match dtype {
                    GgmlType::F32 => {
                        for chunk in row.as_chunks_mut::<4>().0 {
                            let v = (((next_u8() as i8) as f32) * 0.01).to_le_bytes();
                            chunk.copy_from_slice(&v);
                        }
                    }
                    GgmlType::F16 => {
                        for chunk in row.as_chunks_mut::<2>().0 {
                            let v = f16::from_f32(((next_u8() as i8) as f32) * 0.01).to_bits().to_le_bytes();
                            chunk.copy_from_slice(&v);
                        }
                    }
                    GgmlType::BF16 => {
                        for chunk in row.as_chunks_mut::<2>().0 {
                            let f = (((next_u8() as i8) as f32) * 0.01).to_bits();
                            let bf = (f >> 16) as u16;
                            chunk.copy_from_slice(&bf.to_le_bytes());
                        }
                    }
                    GgmlType::Q4_0 => {
                        for blk in row.as_chunks_mut::<18>().0 {
                            let d = f16_small(next_u8());
                            blk[0..2].copy_from_slice(&d);
                            for b in &mut blk[2..18] {
                                *b = next_u8();
                            }
                        }
                    }
                    GgmlType::Q5_0 => {
                        for blk in row.as_chunks_mut::<22>().0 {
                            let d = f16_small(next_u8());
                            blk[0..2].copy_from_slice(&d);
                            for b in &mut blk[2..22] {
                                *b = next_u8();
                            }
                        }
                    }
                    GgmlType::Q8_0 => {
                        for blk in row.as_chunks_mut::<34>().0 {
                            let d = f16_small(next_u8());
                            blk[0..2].copy_from_slice(&d);
                            for b in &mut blk[2..34] {
                                *b = next_u8();
                            }
                        }
                    }
                    GgmlType::Q4_K => {
                        for blk in row.as_chunks_mut::<144>().0 {
                            let d = f16_small(next_u8());
                            let dmin = f16_small(next_u8());
                            blk[0..2].copy_from_slice(&d);
                            blk[2..4].copy_from_slice(&dmin);
                            for b in &mut blk[4..144] {
                                *b = next_u8();
                            }
                        }
                    }
                    GgmlType::Q5_K => {
                        for blk in row.as_chunks_mut::<176>().0 {
                            let d = f16_small(next_u8());
                            let dmin = f16_small(next_u8());
                            blk[0..2].copy_from_slice(&d);
                            blk[2..4].copy_from_slice(&dmin);
                            for b in &mut blk[4..176] {
                                *b = next_u8();
                            }
                        }
                    }
                    GgmlType::Q6_K => {
                        for blk in row.as_chunks_mut::<210>().0 {
                            for b in &mut blk[0..208] {
                                *b = next_u8();
                            }
                            let d = f16_small(next_u8());
                            blk[208..210].copy_from_slice(&d);
                        }
                    }
                }
            }
            data
        }

        #[test]
        fn metal_all_dtypes_match_scalar_and_zero_ulp_invariant() {
            let ctx = match MetalContext::new() {
                Ok(c) => c,
                Err(err) if err.contains("no Metal GPU device") => {
                    eprintln!("Skipping Metal kernel test: {err}");
                    return;
                }
                Err(err) => panic!("MetalContext::new failed: {err}"),
            };
            let matmuls = MatmulPipelines::load(&ctx).expect("load matmul pipelines");

            let dtypes = [
                GgmlType::F32,
                GgmlType::F16,
                GgmlType::BF16,
                GgmlType::Q4_0,
                GgmlType::Q5_0,
                GgmlType::Q8_0,
                GgmlType::Q4_K,
                GgmlType::Q5_K,
                GgmlType::Q6_K,
            ];
            let rows = 37;
            let cols = 512;
            let max_b = 12;

            let mut x_flat = vec![0.0f32; max_b * cols];
            for (i, v) in x_flat.iter_mut().enumerate() {
                *v = ((i * 37 % 101) as f32 - 50.0) * 0.02;
            }
            let bias: Vec<f32> = (0..rows).map(|r| (r as f32 - 18.0) * 0.01).collect();

            let mut x_buf = ctx.alloc_buffer(x_flat.len() * 4).unwrap();
            x_buf.write_slice(&x_flat);
            let mut bias_buf = ctx.alloc_buffer(bias.len() * 4).unwrap();
            bias_buf.write_slice(&bias);
            let out_buf = ctx.alloc_buffer(max_b * rows * 4).unwrap();

            for dtype in dtypes {
                let w_bytes = make_synthetic_weights(dtype, rows, cols);
                let mut w_buf = ctx.alloc_buffer(w_bytes.len()).unwrap();
                w_buf.write_slice(&w_bytes);
                let mat = QuantMatrix::new(&w_bytes, rows, cols, dtype);
                let pso = matmuls.for_dtype(dtype);

                let mut single_ref_b3 = Vec::new();
                for batch in [1usize, 4, 8, 12] {
                    let in_refs: Vec<&[f32]> = (0..batch)
                        .map(|b| &x_flat[b * cols..(b + 1) * cols])
                        .collect();
                    let mut ref_out = vec![vec![0.0f32; rows]; batch];
                    let mut ref_refs: Vec<&mut [f32]> =
                        ref_out.iter_mut().map(|v| v.as_mut_slice()).collect();
                    matmul_scalar(&mat, &in_refs, &mut ref_refs);
                    for row in &mut ref_out {
                        for (v, &bv) in row.iter_mut().zip(bias.iter()) {
                            *v += bv;
                        }
                    }

                    let mut cmd = ctx.begin_cmd().unwrap();
                    if batch == 1 {
                        if let Some(pso_b1) = matmuls.for_dtype_b1(dtype) {
                            cmd.dispatch(
                                pso_b1,
                                &[w_buf.raw(), x_buf.raw(), bias_buf.raw(), out_buf.raw()],
                                &[0, 0, 0, 0],
                                &MatmulParams {
                                    rows: rows as u32,
                                    cols: cols as u32,
                                    batch: 1,
                                    has_bias: 1,
                                },
                                (rows.div_ceil(8) as u32, 1, 1),
                                (32, 4, 1),
                            );
                        } else {
                            cmd.dispatch(
                                pso,
                                &[w_buf.raw(), x_buf.raw(), bias_buf.raw(), out_buf.raw()],
                                &[0, 0, 0, 0],
                                &MatmulParams {
                                    rows: rows as u32,
                                    cols: cols as u32,
                                    batch: 1,
                                    has_bias: 1,
                                },
                                (rows.div_ceil(4) as u32, 1, 1),
                                (32, 4, 1),
                            );
                        }
                    } else {
                        cmd.dispatch(
                            pso,
                            &[w_buf.raw(), x_buf.raw(), bias_buf.raw(), out_buf.raw()],
                            &[0, 0, 0, 0],
                            &MatmulParams {
                                rows: rows as u32,
                                cols: cols as u32,
                                batch: batch as u32,
                                has_bias: 1,
                            },
                            (rows.div_ceil(4) as u32, batch.div_ceil(8) as u32, 1),
                            (32, 4, 1),
                        );
                    }
                    cmd.commit_and_wait().unwrap();

                    let gpu = out_buf.as_slice::<f32>(batch * rows);
                    for b in 0..batch {
                        let g = &gpu[b * rows..(b + 1) * rows];
                        let err = l2_rel_err(g, &ref_out[b]);
                        assert!(
                            err < 1e-3,
                            "dtype {} batch={batch} b={b} L2 rel err {err}",
                            dtype.name()
                        );
                    }
                    if batch == 8 {
                        single_ref_b3 = gpu[3 * rows..4 * rows].to_vec();
                    }
                }

                // Exact 0-ULP batch invariance: row b=3 run alone via `_b1` (NR=2) == row b=3 inside B=8.
                let mut cmd = ctx.begin_cmd().unwrap();
                let (target_pso, gx) = if let Some(pso_b1) = matmuls.for_dtype_b1(dtype) {
                    (pso_b1, rows.div_ceil(8) as u32)
                } else {
                    (pso, rows.div_ceil(4) as u32)
                };
                cmd.dispatch(
                    target_pso,
                    &[w_buf.raw(), x_buf.raw(), bias_buf.raw(), out_buf.raw()],
                    &[0, 3 * cols * 4, 0, 0],
                    &MatmulParams {
                        rows: rows as u32,
                        cols: cols as u32,
                        batch: 1,
                        has_bias: 1,
                    },
                    (gx, 1, 1),
                    (32, 4, 1),
                );
                cmd.commit_and_wait().unwrap();
                let b1_gpu = out_buf.as_slice::<f32>(rows);
                for (r, (&a, &b)) in b1_gpu.iter().zip(single_ref_b3.iter()).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "0-ULP batch invariance violated for {} row={r}: {a} vs {b}",
                        dtype.name()
                    );
                }
            }
        }

        #[test]
        fn metal_gemm_matches_scalar() {
            let ctx = match MetalContext::new() {
                Ok(c) => c,
                Err(err) if err.contains("no Metal GPU device") => {
                    eprintln!("Skipping Metal GEMM test: {err}");
                    return;
                }
                Err(err) => panic!("MetalContext::new failed: {err}"),
            };
            let matmuls = MatmulPipelines::load(&ctx).expect("load matmul pipelines");

            let dtypes = [
                GgmlType::F32,
                GgmlType::F16,
                GgmlType::BF16,
                GgmlType::Q4_0,
                GgmlType::Q5_0,
                GgmlType::Q8_0,
                GgmlType::Q4_K,
                GgmlType::Q5_K,
                GgmlType::Q6_K,
            ];
            let shapes = [(37usize, 512usize, 29usize), (71usize, 256usize, 67usize)];

            for (rows, cols, batch) in shapes {
                let mut x_flat = vec![0.0f32; batch * cols];
                for (i, v) in x_flat.iter_mut().enumerate() {
                    *v = ((i * 37 % 101) as f32 - 50.0) * 0.02;
                }
                let bias: Vec<f32> = (0..rows).map(|r| (r as f32 - 18.0) * 0.01).collect();

                let mut x_buf = ctx.alloc_buffer(x_flat.len() * 4).unwrap();
                x_buf.write_slice(&x_flat);
                let mut bias_buf = ctx.alloc_buffer(bias.len() * 4).unwrap();
                bias_buf.write_slice(&bias);
                let out_buf = ctx.alloc_buffer(batch * rows * 4).unwrap();

                let in_refs: Vec<&[f32]> = (0..batch)
                    .map(|b| &x_flat[b * cols..(b + 1) * cols])
                    .collect();

                for dtype in dtypes {
                    let w_bytes = make_synthetic_weights(dtype, rows, cols);
                    let mut w_buf = ctx.alloc_buffer(w_bytes.len()).unwrap();
                    w_buf.write_slice(&w_bytes);
                    let mat = QuantMatrix::new(&w_bytes, rows, cols, dtype);
                    let pso_mm = matmuls.for_dtype_mm(dtype);

                    let mut ref_out = vec![vec![0.0f32; rows]; batch];
                    let mut ref_refs: Vec<&mut [f32]> =
                        ref_out.iter_mut().map(|v| v.as_mut_slice()).collect();
                    matmul_scalar(&mat, &in_refs, &mut ref_refs);
                    for row in &mut ref_out {
                        for (v, &bv) in row.iter_mut().zip(bias.iter()) {
                            *v += bv;
                        }
                    }

                    let mut cmd = ctx.begin_cmd().unwrap();
                    cmd.dispatch(
                        pso_mm,
                        &[w_buf.raw(), x_buf.raw(), bias_buf.raw(), out_buf.raw()],
                        &[0, 0, 0, 0],
                        &MatmulParams {
                            rows: rows as u32,
                            cols: cols as u32,
                            batch: batch as u32,
                            has_bias: 1,
                        },
                        (rows.div_ceil(64) as u32, batch.div_ceil(32) as u32, 1),
                        (32, 4, 1),
                    );
                    cmd.commit_and_wait().unwrap();

                    let gpu = out_buf.as_slice::<f32>(batch * rows);
                    for b in 0..batch {
                        let g = &gpu[b * rows..(b + 1) * rows];
                        let err = l2_rel_err(g, &ref_out[b]);
                        assert!(
                            err < 2e-3,
                            "GEMM dtype {} ({rows}x{cols}, B={batch}) b={b} L2 rel err {err}",
                            dtype.name()
                        );
                    }
                }
            }
        }

        #[test]
        fn metal_transformer_matches_cpu_logits() {
            let model_path = Path::new("models/qwen2.5-0.5b-instruct-q4_0.gguf");
            if !model_path.exists() {
                return;
            }
            match MetalContext::new() {
                Ok(_) => {}
                Err(err) if err.contains("no Metal GPU device") => {
                    eprintln!("Skipping Metal transformer test: {err}");
                    return;
                }
                Err(err) => panic!("MetalContext::new failed: {err}"),
            }
            let prompt = [151644u32, 872, 198, 9707, 151645, 198, 151644, 77091, 198];

            let gguf_cpu = GgufFile::open(model_path).unwrap();
            let mut cpu = Transformer::from_gguf(gguf_cpu).unwrap();
            let mut kv_cpu = KVCache::new(
                cpu.config.n_layers,
                128,
                cpu.config.n_kv_heads,
                cpu.config.head_dim,
            );
            let cpu_logits = cpu.forward_batch(&prompt, 0, &mut kv_cpu, false);

            let gguf_gpu = GgufFile::open(model_path).unwrap();
            let mut gpu = MetalTransformer::from_gguf(gguf_gpu, 128).unwrap();
            let gpu_logits = gpu.forward_batch(&prompt, 0, false);

            let c = &cpu_logits[0];
            let g = &gpu_logits[0];
            let err = l2_rel_err(g, c);
            assert!(err < 5e-3, "Metal vs CPU logit L2 rel err too high: {err}");

            let cpu_top = c
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .unwrap()
                .0;
            let gpu_top = g
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .unwrap()
                .0;
            assert_eq!(cpu_top, gpu_top, "top-1 token mismatch: CPU {cpu_top} vs GPU {gpu_top}");
        }
    }
}

#[cfg(target_os = "macos")]
pub use imp::{MetalContext, MetalTransformer};

#[cfg(not(target_os = "macos"))]
pub struct MetalContext;

#[cfg(not(target_os = "macos"))]
impl MetalContext {
    pub fn new() -> Result<Self, String> {
        Err("Metal backend is only available on macOS".to_string())
    }
}

#[cfg(not(target_os = "macos"))]
pub struct MetalTransformer;

#[cfg(not(target_os = "macos"))]
impl MetalTransformer {
    pub fn from_gguf(
        _gguf: crate::gguf::GgufFile,
        _max_seq_len: usize,
    ) -> Result<Self, String> {
        Err("Metal backend is only available on macOS".to_string())
    }
}
