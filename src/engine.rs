use std::fmt;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use clap::ValueEnum;

use crate::gguf::{GgufFile, ModelConfig};
use crate::kv_cache::KVCache;
#[cfg(target_os = "macos")]
use crate::metal::MetalTransformer;
use crate::model::Transformer;
use crate::sam::SuffixAutomaton;
use crate::tokenizer::{StreamDecoder, Tokenizer};
use crate::vision::{EncodedImage, VisionEncoder};

/// Compute backend selection for inference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum DeviceChoice {
    /// Prefer Apple Metal GPU when available, falling back to CPU ARM NEON.
    Auto,
    /// Force Apple Metal GPU backend (errors if unavailable).
    Metal,
    /// Force CPU backend (ARM NEON / SDOT with Rayon).
    Cpu,
}

enum Backend {
    Cpu {
        model: Box<Transformer>,
        kv_cache: KVCache,
    },
    #[cfg(target_os = "macos")]
    Metal(Box<MetalTransformer>),
}

impl Backend {
    #[inline]
    fn config(&self) -> &ModelConfig {
        match self {
            Backend::Cpu { model, .. } => &model.config,
            #[cfg(target_os = "macos")]
            Backend::Metal(m) => &m.config,
        }
    }

    #[inline]
    fn gguf(&self) -> &GgufFile {
        match self {
            Backend::Cpu { model, .. } => model.gguf(),
            #[cfg(target_os = "macos")]
            Backend::Metal(m) => m.gguf(),
        }
    }

    #[inline]
    fn kv_len(&self) -> usize {
        match self {
            Backend::Cpu { kv_cache, .. } => kv_cache.len(),
            #[cfg(target_os = "macos")]
            Backend::Metal(m) => m.kv_len(),
        }
    }

    #[inline]
    fn max_seq_len(&self) -> usize {
        match self {
            Backend::Cpu { kv_cache, .. } => kv_cache.max_seq_len(),
            #[cfg(target_os = "macos")]
            Backend::Metal(m) => m.max_seq_len,
        }
    }

    #[inline]
    fn kv_truncate(&mut self, new_len: usize) {
        match self {
            Backend::Cpu { kv_cache, .. } => kv_cache.truncate(new_len),
            #[cfg(target_os = "macos")]
            Backend::Metal(m) => m.kv_truncate(new_len),
        }
    }

    #[inline]
    fn kv_clear(&mut self) {
        match self {
            Backend::Cpu { kv_cache, .. } => kv_cache.clear(),
            #[cfg(target_os = "macos")]
            Backend::Metal(m) => m.kv_clear(),
        }
    }

    #[inline]
    fn forward_batch(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        return_all_logits: bool,
    ) -> Vec<Vec<f32>> {
        match self {
            Backend::Cpu { model, kv_cache } => {
                model.forward_batch(tokens, start_pos, kv_cache, return_all_logits)
            }
            #[cfg(target_os = "macos")]
            Backend::Metal(m) => m.forward_batch(tokens, start_pos, return_all_logits),
        }
    }

    #[inline]
    fn forward_batch_argmax(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        return_all: bool,
    ) -> Vec<u32> {
        match self {
            Backend::Cpu { model, kv_cache } => {
                model.forward_batch_argmax(tokens, start_pos, kv_cache, return_all)
            }
            #[cfg(target_os = "macos")]
            Backend::Metal(m) => m.forward_batch_argmax(tokens, start_pos, return_all),
        }
    }

    #[inline]
    fn forward_embeddings(
        &mut self,
        embs: &[f32],
        start_pos: usize,
        bidir_end: usize,
        return_all_logits: bool,
    ) -> Vec<Vec<f32>> {
        match self {
            Backend::Cpu { model, kv_cache } => {
                model.forward_embeddings(embs, start_pos, bidir_end, kv_cache, return_all_logits)
            }
            #[cfg(target_os = "macos")]
            Backend::Metal(m) => {
                m.forward_embeddings(embs, start_pos, bidir_end, return_all_logits)
            }
        }
    }

    #[inline]
    fn forward_embeddings_argmax(
        &mut self,
        embs: &[f32],
        start_pos: usize,
        bidir_end: usize,
        return_all: bool,
    ) -> Vec<u32> {
        match self {
            Backend::Cpu { model, kv_cache } => {
                model.forward_embeddings_argmax(embs, start_pos, bidir_end, kv_cache, return_all)
            }
            #[cfg(target_os = "macos")]
            Backend::Metal(m) => {
                m.forward_embeddings_argmax(embs, start_pos, bidir_end, return_all)
            }
        }
    }
}

/// Content item inside a multimodal chat message.
#[derive(Debug, Clone)]
pub enum ContentPart {
    Text(String),
    ImageBytes(Vec<u8>),
}

/// Interleaved text-token and encoded-image-embedding prompt segment.
#[derive(Clone)]
pub enum PromptSegment {
    Tokens(Vec<u32>),
    Image {
        hash: u64,
        embeddings: Arc<EncodedImage>,
    },
}

impl PromptSegment {
    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::Tokens(t) => t.len(),
            Self::Image { embeddings, .. } => embeddings.n_tokens,
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[inline]
fn fnv1a_hash(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

#[inline]
fn image_sentinel(hash: u64, idx: usize) -> u32 {
    0x8000_0000 | (((hash ^ (idx as u64)) as u32) & 0x7FFF_FFFF)
}

/// Decoding mode for the generation engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum GenerationMode {
    /// Standard autoregressive decode (1 token per forward pass).
    Vanilla,
    /// Lossless Suffix Automaton speculative decoding with O(1) KV rollback.
    Spec,
}

/// Provenance label for a streamed token emitted by the generation engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenOrigin {
    Prefill,
    Standard,
    DraftAccepted,
    TargetCorrection,
    Bonus,
}

impl TokenOrigin {
    #[inline]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Prefill => "prefill",
            Self::Standard => "standard",
            Self::DraftAccepted => "draft_accepted",
            Self::TargetCorrection => "target_correction",
            Self::Bonus => "bonus",
        }
    }
}

/// Streamed UTF-8 text chunk annotated with speculative verification provenance.
#[derive(Debug, Clone)]
pub struct StreamEvent<'a> {
    pub text: &'a str,
    pub origin: TokenOrigin,
    /// Decode forward pass index (`0` for prefill token).
    pub step: usize,
    /// Total tokens emitted in this forward pass (`1` for prefill/standard).
    pub step_emitted: usize,
    /// Number of draft tokens proposed in this step (`0` for prefill/standard).
    pub step_drafted: usize,
}

/// Sampling parameters (`temperature <= 0.0` selects deterministic greedy argmax).
#[derive(Debug, Clone, Copy)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub seed: u64,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_k: 40,
            top_p: 0.9,
            seed: 42,
        }
    }
}

/// Configuration parameters for a single generation call.
#[derive(Debug, Clone)]
pub struct GenerationConfig {
    pub mode: GenerationMode,
    pub max_new_tokens: usize,
    pub min_match_len: usize,
    pub max_draft_len: usize,
    pub sampling: SamplingParams,
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self {
            mode: GenerationMode::Spec,
            max_new_tokens: 128,
            min_match_len: 2,
            max_draft_len: 16,
            sampling: SamplingParams::default(),
        }
    }
}

/// Zero-dependency deterministic PRNG (`SplitMix64`) for reproducible sampling.
#[derive(Debug, Clone)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_f32(&mut self) -> f32 {
        // Uniform in [0.0, 1.0).
        ((self.next_u64() >> 40) as f32) * (1.0 / ((1u32 << 24) as f32))
    }
}

/// Performance and speculative-decoding telemetry collected for a run.
#[derive(Debug, Clone)]
pub struct Telemetry {
    pub mode: GenerationMode,
    pub prompt_tokens: usize,
    pub prefix_cache_hit: usize,
    pub generated_tokens: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub prefill_tok_per_sec: f64,
    pub decode_tok_per_sec: f64,
    pub decode_forward_passes: usize,
    pub total_forward_passes: usize,
    pub drafts_proposed: usize,
    pub draft_tokens_proposed: usize,
    pub draft_tokens_accepted: usize,
    pub acceptance_rate_pct: f64,
    pub mean_tokens_per_step: f64,
}

impl fmt::Display for Telemetry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mode_str = match self.mode {
            GenerationMode::Vanilla => "vanilla",
            GenerationMode::Spec => "spec",
        };
        writeln!(f, "--- Telemetry ({mode_str}) ---")?;
        writeln!(
            f,
            "  Prompt tokens       : {} ({:.2} ms, {:.2} tok/s)",
            self.prompt_tokens, self.prefill_ms, self.prefill_tok_per_sec
        )?;
        writeln!(
            f,
            "  Generated tokens    : {} ({:.2} ms, {:.2} tok/s decode)",
            self.generated_tokens, self.decode_ms, self.decode_tok_per_sec
        )?;
        writeln!(
            f,
            "  Forward passes      : {} total ({} decode)",
            self.total_forward_passes, self.decode_forward_passes
        )?;
        writeln!(
            f,
            "  Drafts proposed     : {} ({} draft tokens)",
            self.drafts_proposed, self.draft_tokens_proposed
        )?;
        writeln!(
            f,
            "  Drafts accepted     : {} ({:.2}% acceptance)",
            self.draft_tokens_accepted, self.acceptance_rate_pct
        )?;
        write!(
            f,
            "  Mean tokens / step  : {:.2}",
            self.mean_tokens_per_step
        )
    }
}

/// Output produced by a single generation run.
#[derive(Debug, Clone)]
pub struct GenerationOutput {
    pub tokens: Vec<u32>,
    pub text: String,
    pub telemetry: Telemetry,
}

/// Pre-allocated scratch buffers reused across decode steps to eliminate per-token heap churn.
#[derive(Default)]
struct SamplingScratch {
    indexed: Vec<(u32, f32)>,
    candidates: Vec<(u32, f32)>,
}

impl SamplingScratch {
    /// Populate `self.candidates` with normalized `(token_id, probability)` pairs for the
    /// kept top-k / top-p nucleus, reusing heap capacity across steps.
    fn populate_candidates(
        &mut self,
        logits: &[f32],
        temperature: f32,
        top_k: usize,
        top_p: f32,
    ) {
        let n = logits.len();
        self.candidates.clear();
        if n == 0 {
            return;
        }
        let inv_t = 1.0 / temperature.max(1e-6);

        self.indexed.clear();
        self.indexed.reserve(n.saturating_sub(self.indexed.capacity()));
        self.indexed
            .extend(logits.iter().enumerate().map(|(i, &v)| (i as u32, v)));

        if top_k > 0 && top_k < n {
            self.indexed
                .select_nth_unstable_by(top_k, |a, b| b.1.total_cmp(&a.1));
            self.indexed.truncate(top_k);
        }

        self.indexed.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

        let max_val = self.indexed[0].1 * inv_t;
        let mut sum = 0.0f32;
        for &(_, v) in &self.indexed {
            sum += (v * inv_t - max_val).exp();
        }
        let inv_sum = 1.0 / sum;

        let mut cum = 0.0f32;
        let mut kept_sum = 0.0f32;
        let use_top_p = top_p > 0.0 && top_p < 1.0;

        for &(idx, v) in &self.indexed {
            let p = (v * inv_t - max_val).exp() * inv_sum;
            self.candidates.push((idx, p));
            cum += p;
            kept_sum += p;
            if use_top_p && cum >= top_p {
                break;
            }
        }

        if kept_sum > 0.0 && (kept_sum - 1.0).abs() > 1e-6 {
            let renorm = 1.0 / kept_sum;
            for (_, p) in &mut self.candidates {
                *p *= renorm;
            }
        }
    }

    #[inline]
    fn sample(&self, rng: &mut SplitMix64) -> u32 {
        let target = rng.next_f32();
        let mut cum = 0.0f32;
        let mut last_tok = 0u32;
        for &(tok, p) in &self.candidates {
            if p > 0.0 {
                last_tok = tok;
                cum += p;
                if target < cum {
                    return tok;
                }
            }
        }
        last_tok
    }

    #[inline]
    fn prob_of(&self, token: u32) -> f32 {
        for &(tok, p) in &self.candidates {
            if tok == token {
                return p;
            }
        }
        0.0
    }

    /// Sample from the exact normalized residual distribution `p'(x) = p(x) / (1 - p_excluded)`
    /// for `x != excluded_tok`, without allocating or scanning a dense `vocab_size` array.
    #[inline]
    fn sample_excluding(&self, excluded_tok: u32, p_excluded: f32, rng: &mut SplitMix64) -> u32 {
        let rem = 1.0 - p_excluded;
        let target = rng.next_f32() * rem;
        let mut cum = 0.0f32;
        let mut last_tok = excluded_tok;
        for &(tok, p) in &self.candidates {
            if tok != excluded_tok && p > 0.0 {
                last_tok = tok;
                cum += p;
                if target < cum {
                    return tok;
                }
            }
        }
        last_tok
    }
}

/// Complete LLM inference engine holding model weights, tokenizer, KV cache,
/// optional vision encoder (`mmproj`), and a persistent Suffix Automaton for stateful sessions.
pub struct Engine {
    backend: Backend,
    vision: Option<VisionEncoder>,
    last_encoded_image: Option<(u64, Arc<EncodedImage>)>,
    pub tokenizer: Tokenizer,
    session_sam: SuffixAutomaton,
    cached_tokens: Vec<u32>,
    sampling_scratch: SamplingScratch,
    verify_input_scratch: Vec<u32>,
    accepted_scratch: Vec<u32>,
    device_name: String,
    is_metal: bool,
}

impl Engine {
    /// Load a GGUF model preferring Metal GPU on macOS with automatic fallback to CPU.
    pub fn load<P: AsRef<Path>>(model_path: P, max_seq_len: usize) -> Result<Self, String> {
        Self::load_with_device_and_mmproj(model_path, None::<&Path>, max_seq_len, DeviceChoice::Auto)
    }

    /// Load a GGUF model on the requested compute backend.
    pub fn load_with_device<P: AsRef<Path>>(
        model_path: P,
        max_seq_len: usize,
        device: DeviceChoice,
    ) -> Result<Self, String> {
        Self::load_with_device_and_mmproj(model_path, None::<&Path>, max_seq_len, device)
    }

    /// Load a GGUF model with an optional companion vision projector (`mmproj`) GGUF.
    pub fn load_with_device_and_mmproj<P: AsRef<Path>, Q: AsRef<Path>>(
        model_path: P,
        mmproj_path: Option<Q>,
        max_seq_len: usize,
        device: DeviceChoice,
    ) -> Result<Self, String> {
        let gguf = GgufFile::open(&model_path)?;
        let tokenizer = Tokenizer::from_gguf(&gguf)?;

        let mut engine = match device {
            DeviceChoice::Cpu => Self::from_cpu(gguf, tokenizer, max_seq_len),
            DeviceChoice::Metal => {
                #[cfg(target_os = "macos")]
                {
                    let metal = MetalTransformer::from_gguf(gguf, max_seq_len)?;
                    let device_name = format!("Metal GPU · {}", metal.device_name());
                    Ok(Self {
                        backend: Backend::Metal(Box::new(metal)),
                        vision: None,
                        last_encoded_image: None,
                        tokenizer,
                        session_sam: SuffixAutomaton::new(),
                        cached_tokens: Vec::new(),
                        sampling_scratch: SamplingScratch::default(),
                        verify_input_scratch: Vec::new(),
                        accepted_scratch: Vec::new(),
                        device_name,
                        is_metal: true,
                    })
                }
                #[cfg(not(target_os = "macos"))]
                {
                    let _ = (gguf, max_seq_len);
                    Err("Metal backend is only available on macOS".to_string())
                }
            }
            DeviceChoice::Auto => {
                #[cfg(target_os = "macos")]
                {
                    match MetalTransformer::from_gguf(gguf, max_seq_len) {
                        Ok(metal) => {
                            let device_name = format!("Metal GPU · {}", metal.device_name());
                            Ok(Self {
                                backend: Backend::Metal(Box::new(metal)),
                                vision: None,
                                last_encoded_image: None,
                                tokenizer,
                                session_sam: SuffixAutomaton::new(),
                                cached_tokens: Vec::new(),
                                sampling_scratch: SamplingScratch::default(),
                                verify_input_scratch: Vec::new(),
                                accepted_scratch: Vec::new(),
                                device_name,
                                is_metal: true,
                            })
                        }
                        Err(err) => {
                            eprintln!("Metal backend unavailable ({err}); falling back to CPU");
                            let gguf = GgufFile::open(&model_path)?;
                            Self::from_cpu(gguf, tokenizer, max_seq_len)
                        }
                    }
                }
                #[cfg(not(target_os = "macos"))]
                {
                    Self::from_cpu(gguf, tokenizer, max_seq_len)
                }
            }
        }?;

        if let Some(vp) = mmproj_path {
            #[cfg(target_os = "macos")]
            let shared_ctx = match &engine.backend {
                Backend::Metal(m) => Some(m.share_ctx()),
                Backend::Cpu { .. } => None,
            };
            let enc = VisionEncoder::open(
                vp.as_ref(),
                #[cfg(target_os = "macos")]
                shared_ctx,
            )?;
            let hidden_dim = engine.config().hidden_dim;
            if enc.config.proj_dim != hidden_dim {
                return Err(format!(
                    "mmproj projection_dim ({}) does not match model hidden_dim ({hidden_dim})",
                    enc.config.proj_dim
                ));
            }
            engine.vision = Some(enc);
        }

        Ok(engine)
    }

    fn from_cpu(gguf: GgufFile, tokenizer: Tokenizer, max_seq_len: usize) -> Result<Self, String> {
        let model = Transformer::from_gguf(gguf)?;
        let kv_cache = KVCache::new(
            model.config.n_layers,
            max_seq_len,
            model.config.n_kv_heads,
            model.config.head_dim,
        );
        let device_name = if cfg!(target_arch = "aarch64") {
            "CPU · ARM NEON".to_string()
        } else {
            "CPU · Scalar".to_string()
        };
        Ok(Self {
            backend: Backend::Cpu {
                model: Box::new(model),
                kv_cache,
            },
            vision: None,
            last_encoded_image: None,
            tokenizer,
            session_sam: SuffixAutomaton::new(),
            cached_tokens: Vec::new(),
            sampling_scratch: SamplingScratch::default(),
            verify_input_scratch: Vec::new(),
            accepted_scratch: Vec::new(),
            device_name,
            is_metal: false,
        })
    }

    #[inline]
    pub fn config(&self) -> &ModelConfig {
        self.backend.config()
    }

    #[inline]
    pub fn gguf(&self) -> &GgufFile {
        self.backend.gguf()
    }

    #[inline]
    pub fn kv_len(&self) -> usize {
        self.backend.kv_len()
    }

    #[inline]
    pub fn max_ctx(&self) -> usize {
        self.backend.max_seq_len()
    }

    #[inline]
    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    #[inline]
    pub fn is_metal(&self) -> bool {
        self.is_metal
    }

    #[inline]
    pub fn sam_state_count(&self) -> usize {
        self.session_sam.num_states()
    }

    #[inline]
    pub fn has_vision(&self) -> bool {
        self.vision.is_some()
    }

    #[inline]
    pub fn mmproj_name(&self) -> Option<&str> {
        self.vision.as_ref().map(|v| v.model_name.as_str())
    }

    /// Encode raw image bytes into Gemma-3 soft tokens with a 1-entry FNV-1a hash cache
    /// so follow-up turns in the same conversation skip re-running SigLIP.
    pub fn encode_image_bytes(&mut self, bytes: &[u8]) -> Result<(u64, Arc<EncodedImage>), String> {
        let hash = fnv1a_hash(bytes);
        if let Some((cached_hash, ref emb)) = self.last_encoded_image {
            if cached_hash == hash {
                return Ok((hash, Arc::clone(emb)));
            }
        }
        let encoder = self
            .vision
            .as_mut()
            .ok_or_else(|| "no vision projector (--mmproj) loaded for this model".to_string())?;
        let encoded = Arc::new(encoder.encode_image_bytes(bytes)?);
        self.last_encoded_image = Some((hash, Arc::clone(&encoded)));
        Ok((hash, encoded))
    }

    /// Format chat messages containing interleaved text and image bytes into `PromptSegment`s
    /// (for `gemma3`, inserts `\n\n<start_of_image>` + image embeddings + `<end_of_image>\n\n`).
    pub fn build_multimodal_segments(
        &mut self,
        arch: &str,
        messages: &[(String, Vec<ContentPart>)],
    ) -> Result<Vec<PromptSegment>, String> {
        let is_gemma = arch.starts_with("gemma");
        let mut segments: Vec<PromptSegment> = Vec::new();
        let mut pending_text = String::new();

        let flush_text = |tok: &Tokenizer, text: &mut String, segs: &mut Vec<PromptSegment>| {
            if text.is_empty() {
                return;
            }
            let ids = tok.encode(text, false);
            text.clear();
            if ids.is_empty() {
                return;
            }
            if let Some(PromptSegment::Tokens(last)) = segs.last_mut() {
                last.extend_from_slice(&ids);
            } else {
                segs.push(PromptSegment::Tokens(ids));
            }
        };

        if is_gemma {
            pending_text.push_str("<bos>");
            let mut sys_prefix = String::new();
            let mut first_user = true;
            for (role, parts) in messages {
                match role.as_str() {
                    "system" => {
                        for p in parts {
                            if let ContentPart::Text(t) = p {
                                if !sys_prefix.is_empty() {
                                    sys_prefix.push('\n');
                                }
                                sys_prefix.push_str(t);
                            }
                        }
                    }
                    "user" => {
                        pending_text.push_str("<start_of_turn>user\n");
                        if first_user && !sys_prefix.is_empty() {
                            pending_text.push_str(&sys_prefix);
                            pending_text.push_str("\n\n");
                            sys_prefix.clear();
                        }
                        first_user = false;
                        for p in parts {
                            match p {
                                ContentPart::Text(t) => pending_text.push_str(t),
                                ContentPart::ImageBytes(bytes) => {
                                    pending_text.push_str("\n\n<start_of_image>");
                                    flush_text(&self.tokenizer, &mut pending_text, &mut segments);
                                    let (hash, emb) = self.encode_image_bytes(bytes)?;
                                    segments.push(PromptSegment::Image {
                                        hash,
                                        embeddings: emb,
                                    });
                                    pending_text.push_str("<end_of_image>\n\n");
                                }
                            }
                        }
                        pending_text.push_str("<end_of_turn>\n");
                    }
                    "assistant" | "model" => {
                        pending_text.push_str("<start_of_turn>model\n");
                        for p in parts {
                            if let ContentPart::Text(t) = p {
                                pending_text.push_str(t);
                            }
                        }
                        pending_text.push_str("<end_of_turn>\n");
                    }
                    _ => {
                        pending_text.push_str("<start_of_turn>user\n");
                        pending_text.push_str(role);
                        pending_text.push_str(": ");
                        for p in parts {
                            if let ContentPart::Text(t) = p {
                                pending_text.push_str(t);
                            }
                        }
                        pending_text.push_str("<end_of_turn>\n");
                    }
                }
            }
            pending_text.push_str("<start_of_turn>model\n");
        } else {
            return Err(format!(
                "multimodal prompt formatting is not implemented for arch '{arch}'"
            ));
        }
        flush_text(&self.tokenizer, &mut pending_text, &mut segments);
        Ok(segments)
    }

    /// Reset KV cache, prefix-cache token tracking, and Suffix Automaton history.
    pub fn reset_session(&mut self) {
        self.backend.kv_clear();
        self.session_sam = SuffixAutomaton::new();
        self.cached_tokens.clear();
    }

    /// Generate text from a raw formatted prompt string (fresh session).
    pub fn generate(&mut self, prompt: &str, cfg: &GenerationConfig) -> GenerationOutput {
        let prompt_tokens = self.tokenizer.encode(prompt, true);
        self.generate_tokens(&prompt_tokens, cfg)
    }

    /// Generate text from a raw formatted prompt string with live UTF-8 streaming (fresh session).
    pub fn generate_streaming<F: FnMut(&str)>(
        &mut self,
        prompt: &str,
        cfg: &GenerationConfig,
        on_chunk: F,
    ) -> GenerationOutput {
        let prompt_tokens = self.tokenizer.encode(prompt, true);
        self.generate_tokens_streaming(&prompt_tokens, cfg, on_chunk)
    }

    /// Generate a continuation given pre-tokenized `prompt_tokens` (fresh session).
    pub fn generate_tokens(
        &mut self,
        prompt_tokens: &[u32],
        cfg: &GenerationConfig,
    ) -> GenerationOutput {
        self.generate_tokens_streaming(prompt_tokens, cfg, |_| {})
    }

    /// Generate a continuation with live streaming callback (fresh session).
    pub fn generate_tokens_streaming<F: FnMut(&str)>(
        &mut self,
        prompt_tokens: &[u32],
        cfg: &GenerationConfig,
        mut on_chunk: F,
    ) -> GenerationOutput {
        self.reset_session();
        self.session_sam =
            SuffixAutomaton::with_capacity(prompt_tokens.len() + cfg.max_new_tokens);
        self.generate_turn_events(prompt_tokens, cfg, |ev| {
            on_chunk(ev.text);
            true
        })
    }

    /// Generate a continuation reusing the longest common prefix already present in `kv_cache`
    /// (O(1) truncate + append-only `session_sam`). Produces identical output to a fresh run.
    pub fn generate_with_prefix_cache_streaming<F: FnMut(&str)>(
        &mut self,
        full_prompt_tokens: &[u32],
        cfg: &GenerationConfig,
        mut on_chunk: F,
    ) -> GenerationOutput {
        self.generate_with_prefix_cache_events(full_prompt_tokens, cfg, |ev| {
            on_chunk(ev.text);
            true
        })
    }

    /// Prefix-cache generation emitting speculative provenance events.
    /// Returning `false` from `on_event` cancels cleanly after committing the current step
    /// so `kv_len() == cached_tokens.len()` always holds.
    pub fn generate_with_prefix_cache_events<F: FnMut(StreamEvent<'_>) -> bool>(
        &mut self,
        full_prompt_tokens: &[u32],
        cfg: &GenerationConfig,
        on_event: F,
    ) -> GenerationOutput {
        let lcp = common_prefix_len(&self.cached_tokens, full_prompt_tokens)
            .min(self.backend.kv_len())
            .min(full_prompt_tokens.len().saturating_sub(1));
        if lcp == 0 {
            self.reset_session();
            self.session_sam =
                SuffixAutomaton::with_capacity(full_prompt_tokens.len() + cfg.max_new_tokens);
            return self.generate_turn_events(full_prompt_tokens, cfg, on_event);
        }
        self.backend.kv_truncate(lcp);
        self.cached_tokens.truncate(lcp);
        let mut out = self.generate_turn_events(&full_prompt_tokens[lcp..], cfg, on_event);
        out.telemetry.prefix_cache_hit = lcp;
        out.telemetry.prompt_tokens = full_prompt_tokens.len();
        out
    }

    /// Append `delta_tokens` onto the existing KV cache and persistent Suffix Automaton
    /// (stateful multi-turn chat) and stream the assistant response.
    pub fn generate_turn_streaming<F: FnMut(&str)>(
        &mut self,
        delta_tokens: &[u32],
        cfg: &GenerationConfig,
        mut on_chunk: F,
    ) -> GenerationOutput {
        self.generate_turn_events(delta_tokens, cfg, |ev| {
            on_chunk(ev.text);
            true
        })
    }

    /// Append `delta_tokens` and emit UTF-8 chunks with speculative provenance metadata.
    /// Returning `false` from `on_event` cancels cleanly after committing the current step.
    pub fn generate_turn_events<F: FnMut(StreamEvent<'_>) -> bool>(
        &mut self,
        delta_tokens: &[u32],
        cfg: &GenerationConfig,
        on_event: F,
    ) -> GenerationOutput {
        assert!(
            !delta_tokens.is_empty(),
            "prompt must contain at least one token"
        );
        let start_pos = self.backend.kv_len();
        assert!(
            start_pos + delta_tokens.len() < self.backend.max_seq_len(),
            "context length ({}) exceeds max_seq_len ({})",
            start_pos + delta_tokens.len(),
            self.backend.max_seq_len()
        );

        let greedy = cfg.sampling.temperature <= 0.0;
        let mut rng = SplitMix64::new(cfg.sampling.seed);

        // Shared prefill (uses fused LM-head argmax when greedy).
        let t_prefill = Instant::now();
        let first_tok = if greedy {
            self.backend
                .forward_batch_argmax(delta_tokens, start_pos, false)[0]
        } else {
            let logits = self.backend.forward_batch(delta_tokens, start_pos, false);
            self.sampling_scratch.populate_candidates(
                &logits[0],
                cfg.sampling.temperature,
                cfg.sampling.top_k,
                cfg.sampling.top_p,
            );
            self.sampling_scratch.sample(&mut rng)
        };
        self.cached_tokens.extend_from_slice(delta_tokens);
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

        self.decode_from_first_token(
            delta_tokens,
            first_tok,
            delta_tokens.len(),
            0,
            prefill_ms,
            rng,
            cfg,
            on_event,
        )
    }

    /// Generate from interleaved text token and image embedding segments with full
    /// prefix caching (using high-bit sentinels for image spans) and lossless SAM decoding.
    pub fn generate_multimodal_events<F: FnMut(StreamEvent<'_>) -> bool>(
        &mut self,
        segments: &[PromptSegment],
        cfg: &GenerationConfig,
        on_event: F,
    ) -> GenerationOutput {
        let total_pos: usize = segments.iter().map(|s| s.len()).sum();
        assert!(total_pos > 0, "multimodal prompt must contain at least one token or image");
        assert!(
            total_pos < self.backend.max_seq_len(),
            "multimodal context length ({total_pos}) exceeds max_seq_len ({})",
            self.backend.max_seq_len()
        );

        let max_common = self.backend.kv_len().min(total_pos.saturating_sub(1));
        let mut common = 0usize;
        let mut start_seg = 0usize;
        let mut start_tok_off = 0usize;

        // Walk segments to find the longest cached prefix without ever splitting inside an Image.
        for (si, seg) in segments.iter().enumerate() {
            if common >= max_common {
                break;
            }
            match seg {
                PromptSegment::Tokens(toks) => {
                    let avail = (max_common - common).min(toks.len());
                    let matched = common_prefix_len(&self.cached_tokens[common..], &toks[..avail]);
                    common += matched;
                    if matched < toks.len() {
                        start_seg = si;
                        start_tok_off = matched;
                        break;
                    }
                    start_seg = si + 1;
                    start_tok_off = 0;
                }
                PromptSegment::Image { hash, embeddings } => {
                    let n = embeddings.n_tokens;
                    if common + n > max_common {
                        start_seg = si;
                        start_tok_off = 0;
                        break;
                    }
                    let all_match = (0..n)
                        .all(|i| self.cached_tokens[common + i] == image_sentinel(*hash, i));
                    if all_match {
                        common += n;
                        start_seg = si + 1;
                        start_tok_off = 0;
                    } else {
                        start_seg = si;
                        start_tok_off = 0;
                        break;
                    }
                }
            }
        }

        if common == 0 {
            self.reset_session();
            self.session_sam = SuffixAutomaton::with_capacity(total_pos + cfg.max_new_tokens);
        } else {
            self.backend.kv_truncate(common);
            self.cached_tokens.truncate(common);
        }

        let greedy = cfg.sampling.temperature <= 0.0;
        let mut rng = SplitMix64::new(cfg.sampling.seed);
        let t_prefill = Instant::now();
        let mut sam_text_tokens: Vec<u32> = Vec::new();
        let mut first_tok: u32 = 0;

        for (si, seg) in segments.iter().enumerate().skip(start_seg) {
            let is_last = si + 1 == segments.len();
            let pos = self.backend.kv_len();
            match seg {
                PromptSegment::Tokens(toks) => {
                    let slice = if si == start_seg {
                        &toks[start_tok_off..]
                    } else {
                        toks.as_slice()
                    };
                    if slice.is_empty() {
                        continue;
                    }
                    sam_text_tokens.extend_from_slice(slice);
                    if is_last {
                        first_tok = if greedy {
                            self.backend.forward_batch_argmax(slice, pos, false)[0]
                        } else {
                            let logits = self.backend.forward_batch(slice, pos, false);
                            self.sampling_scratch.populate_candidates(
                                &logits[0],
                                cfg.sampling.temperature,
                                cfg.sampling.top_k,
                                cfg.sampling.top_p,
                            );
                            self.sampling_scratch.sample(&mut rng)
                        };
                    } else {
                        let _ = self.backend.forward_batch_argmax(slice, pos, false);
                    }
                    self.cached_tokens.extend_from_slice(slice);
                }
                PromptSegment::Image { hash, embeddings } => {
                    let bidir_end = pos + embeddings.n_tokens;
                    if is_last {
                        first_tok = if greedy {
                            self.backend.forward_embeddings_argmax(
                                &embeddings.embeddings,
                                pos,
                                bidir_end,
                                false,
                            )[0]
                        } else {
                            let logits = self.backend.forward_embeddings(
                                &embeddings.embeddings,
                                pos,
                                bidir_end,
                                false,
                            );
                            self.sampling_scratch.populate_candidates(
                                &logits[0],
                                cfg.sampling.temperature,
                                cfg.sampling.top_k,
                                cfg.sampling.top_p,
                            );
                            self.sampling_scratch.sample(&mut rng)
                        };
                    } else {
                        let _ = self.backend.forward_embeddings_argmax(
                            &embeddings.embeddings,
                            pos,
                            bidir_end,
                            false,
                        );
                    }
                    for i in 0..embeddings.n_tokens {
                        self.cached_tokens.push(image_sentinel(*hash, i));
                    }
                }
            }
        }
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

        self.decode_from_first_token(
            &sam_text_tokens,
            first_tok,
            total_pos,
            common,
            prefill_ms,
            rng,
            cfg,
            on_event,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_from_first_token<F: FnMut(StreamEvent<'_>) -> bool>(
        &mut self,
        delta_tokens: &[u32],
        first_tok: u32,
        prompt_tokens_total: usize,
        prefix_cache_hit: usize,
        prefill_ms: f64,
        mut rng: SplitMix64,
        cfg: &GenerationConfig,
        mut on_event: F,
    ) -> GenerationOutput {
        let greedy = cfg.sampling.temperature <= 0.0;
        let mut sampling_scratch = std::mem::take(&mut self.sampling_scratch);
        let mut verify_input = std::mem::take(&mut self.verify_input_scratch);
        let mut accepted = std::mem::take(&mut self.accepted_scratch);
        let mut stream = StreamDecoder::new();
        let mut generated = Vec::with_capacity(cfg.max_new_tokens);
        let mut decode_forward_passes = 0usize;
        let mut decode_tokens_produced = 0usize;
        let mut drafts_proposed = 0usize;
        let mut draft_tokens_proposed = 0usize;
        let mut draft_tokens_accepted = 0usize;
        let mut cancelled = false;
        let mut last_origin = TokenOrigin::Prefill;
        let mut last_step_emitted = 1usize;
        let mut last_step_drafted = 0usize;

        let t_decode = Instant::now();

        if cfg.max_new_tokens > 0 && !self.tokenizer.is_stop_token(first_tok) {
            generated.push(first_tok);
            let chunk = stream.push(&self.tokenizer, first_tok, true);
            if !chunk.is_empty()
                && !on_event(StreamEvent {
                    text: &chunk,
                    origin: TokenOrigin::Prefill,
                    step: 0,
                    step_emitted: 1,
                    step_drafted: 0,
                })
            {
                cancelled = true;
            }
            let mut last_token = first_tok;

            if !cancelled {
                match cfg.mode {
                    GenerationMode::Vanilla => {
                        while generated.len() < cfg.max_new_tokens
                            && self.backend.kv_len() < self.backend.max_seq_len()
                        {
                            let kv_pos = self.backend.kv_len();
                            let next_tok = if greedy {
                                self.backend
                                    .forward_batch_argmax(&[last_token], kv_pos, false)[0]
                            } else {
                                let logits =
                                    self.backend.forward_batch(&[last_token], kv_pos, false);
                                sampling_scratch.populate_candidates(
                                    &logits[0],
                                    cfg.sampling.temperature,
                                    cfg.sampling.top_k,
                                    cfg.sampling.top_p,
                                );
                                sampling_scratch.sample(&mut rng)
                            };
                            self.cached_tokens.push(last_token);
                            decode_forward_passes += 1;
                            decode_tokens_produced += 1;
                            if self.tokenizer.is_stop_token(next_tok) {
                                break;
                            }
                            generated.push(next_tok);
                            last_origin = TokenOrigin::Standard;
                            last_step_emitted = 1;
                            last_step_drafted = 0;
                            let chunk = stream.push(&self.tokenizer, next_tok, true);
                            if !chunk.is_empty()
                                && !on_event(StreamEvent {
                                    text: &chunk,
                                    origin: TokenOrigin::Standard,
                                    step: decode_forward_passes,
                                    step_emitted: 1,
                                    step_drafted: 0,
                                })
                            {
                                cancelled = true;
                                break;
                            }
                            last_token = next_tok;
                        }
                        // Keep persistent SAM synchronized for future speculative turns.
                        self.session_sam.extend_slice(delta_tokens);
                        self.session_sam.extend_slice(&generated);
                    }
                    GenerationMode::Spec => {
                        self.session_sam.extend_slice(delta_tokens);
                        // Feed prefill's first token so `session_sam` ends at `last_token`.
                        self.session_sam.extend(first_tok);

                        verify_input
                            .reserve((cfg.max_draft_len + 1).saturating_sub(verify_input.capacity()));
                        accepted
                            .reserve((cfg.max_draft_len + 1).saturating_sub(accepted.capacity()));
                        let mut cooldown_steps: usize = 0;
                        let mut cooldown_level: u8 = 0;
                        let mut consecutive_zero_matches: usize = 0;
                        let mut recent_drafts: usize = 0;
                        let mut recent_proposed: usize = 0;
                        let mut recent_matched: usize = 0;

                        while generated.len() < cfg.max_new_tokens
                            && self.backend.kv_len() < self.backend.max_seq_len()
                        {
                            let remaining_tokens = cfg.max_new_tokens - generated.len();
                            let remaining_kv = self.backend.max_seq_len() - self.backend.kv_len();
                            let effective_cap = cfg
                                .max_draft_len
                                .min(remaining_tokens.saturating_sub(1))
                                .min(remaining_kv.saturating_sub(1));

                            let effective_min_match = if cooldown_steps > 0 {
                                match cooldown_level {
                                    0 => cfg.min_match_len,
                                    1 => cfg.min_match_len.max(4),
                                    _ => cfg.min_match_len.max(6),
                                }
                            } else {
                                cfg.min_match_len
                            };

                            let draft_len = if effective_cap > 0 {
                                if let Some((draft_slice, match_len, _)) = self
                                    .session_sam
                                    .propose_adaptive_draft_slice(effective_min_match, effective_cap)
                                {
                                    // Metal v5 B=3 (k=2) costs ~1.42x of B=1 vs B=5 (k=4) at ~1.98x:
                                    // keep short 2-token matches lean (k<=2); if accepted, the next
                                    // step jumps directly to match_len>=4 and full k=7 (B=8).
                                    let tuned_len = if match_len <= 2 {
                                        draft_slice.len().min(2)
                                    } else {
                                        draft_slice.len()
                                    };
                                    verify_input.clear();
                                    verify_input.push(last_token);
                                    verify_input.extend_from_slice(&draft_slice[..tuned_len]);
                                    tuned_len
                                } else {
                                    0
                                }
                            } else {
                                0
                            };

                            if draft_len == 0 {
                                if cooldown_steps > 0 {
                                    cooldown_steps -= 1;
                                    if cooldown_steps == 0 {
                                        cooldown_level = cooldown_level.saturating_sub(1);
                                    }
                                }
                                let kv_pos = self.backend.kv_len();
                                let next_tok = if greedy {
                                    self.backend
                                        .forward_batch_argmax(&[last_token], kv_pos, false)[0]
                                } else {
                                    let logits = self
                                        .backend
                                        .forward_batch(&[last_token], kv_pos, false);
                                    sampling_scratch.populate_candidates(
                                        &logits[0],
                                        cfg.sampling.temperature,
                                        cfg.sampling.top_k,
                                        cfg.sampling.top_p,
                                    );
                                    sampling_scratch.sample(&mut rng)
                                };
                                self.cached_tokens.push(last_token);
                                decode_forward_passes += 1;
                                decode_tokens_produced += 1;
                                if self.tokenizer.is_stop_token(next_tok) {
                                    break;
                                }
                                generated.push(next_tok);
                                self.session_sam.extend(next_tok);
                                last_origin = TokenOrigin::Standard;
                                last_step_emitted = 1;
                                last_step_drafted = 0;
                                let chunk = stream.push(&self.tokenizer, next_tok, true);
                                if !chunk.is_empty()
                                    && !on_event(StreamEvent {
                                        text: &chunk,
                                        origin: TokenOrigin::Standard,
                                        step: decode_forward_passes,
                                        step_emitted: 1,
                                        step_drafted: 0,
                                    })
                                {
                                    cancelled = true;
                                    break;
                                }
                                last_token = next_tok;
                            } else {
                                let k = draft_len;
                                drafts_proposed += 1;
                                draft_tokens_proposed += k;

                                let kv_checkpoint = self.backend.kv_len();
                                accepted.clear();
                                let mut matched = 0usize;

                                if greedy {
                                    let target_tokens = self.backend.forward_batch_argmax(
                                        &verify_input,
                                        kv_checkpoint,
                                        true,
                                    );
                                    decode_forward_passes += 1;

                                    for (i, &draft_tok) in verify_input[1..=k].iter().enumerate() {
                                        let target_tok = target_tokens[i];
                                        accepted.push(target_tok);
                                        if target_tok != draft_tok {
                                            break;
                                        }
                                        matched += 1;
                                    }
                                    if matched == k {
                                        accepted.push(target_tokens[k]);
                                    }
                                } else {
                                    // Exact lossless speculative rejection sampling for deterministic SAM drafts.
                                    let logits = self.backend.forward_batch(
                                        &verify_input,
                                        kv_checkpoint,
                                        true,
                                    );
                                    decode_forward_passes += 1;

                                    for (i, &draft_tok) in verify_input[1..=k].iter().enumerate() {
                                        sampling_scratch.populate_candidates(
                                            &logits[i],
                                            cfg.sampling.temperature,
                                            cfg.sampling.top_k,
                                            cfg.sampling.top_p,
                                        );
                                        let p_draft = sampling_scratch.prob_of(draft_tok);
                                        if rng.next_f32() < p_draft {
                                            accepted.push(draft_tok);
                                            matched += 1;
                                        } else {
                                            let rem = 1.0 - p_draft;
                                            if rem > 1e-7 {
                                                accepted.push(sampling_scratch.sample_excluding(
                                                    draft_tok,
                                                    p_draft,
                                                    &mut rng,
                                                ));
                                            } else {
                                                accepted.push(draft_tok);
                                                matched += 1;
                                                continue;
                                            }
                                            break;
                                        }
                                    }
                                    if matched == k {
                                        sampling_scratch.populate_candidates(
                                            &logits[k],
                                            cfg.sampling.temperature,
                                            cfg.sampling.top_k,
                                            cfg.sampling.top_p,
                                        );
                                        accepted.push(sampling_scratch.sample(&mut rng));
                                    }
                                }

                                draft_tokens_accepted += matched;

                                if matched >= 2 || (matched == k && k >= 1) {
                                    // Productive draft: immediately exit cooldown and clear streak.
                                    cooldown_steps = 0;
                                    cooldown_level = 0;
                                    consecutive_zero_matches = 0;
                                } else if matched == 0 {
                                    consecutive_zero_matches += 1;
                                    if cooldown_steps > 0 {
                                        // Even a longer match missed during cooldown -> escalate.
                                        cooldown_level = 2;
                                        cooldown_steps = 32;
                                        recent_drafts = 0;
                                        recent_proposed = 0;
                                        recent_matched = 0;
                                    } else if consecutive_zero_matches >= 2 {
                                        cooldown_level = 1;
                                        cooldown_steps = 16;
                                        consecutive_zero_matches = 0;
                                        recent_drafts = 0;
                                        recent_proposed = 0;
                                        recent_matched = 0;
                                    }
                                } else {
                                    consecutive_zero_matches = 0;
                                }

                                recent_drafts += 1;
                                recent_proposed += k;
                                recent_matched += matched;
                                if recent_drafts >= 4 {
                                    if recent_matched * 100 < recent_proposed * 25 {
                                        cooldown_level = (cooldown_level + 1).min(2);
                                        cooldown_steps = if cooldown_level == 1 { 16 } else { 32 };
                                    }
                                    recent_drafts = 0;
                                    recent_proposed = 0;
                                    recent_matched = 0;
                                }

                                // O(1) KV cache rollback to match exact accepted prefix.
                                self.backend.kv_truncate(kv_checkpoint + accepted.len());
                                self.cached_tokens
                                    .extend_from_slice(&verify_input[..accepted.len()]);

                                let step_emitted = accepted.len();
                                let mut stopped = false;
                                for (idx, &tok) in accepted.iter().enumerate() {
                                    decode_tokens_produced += 1;
                                    if self.tokenizer.is_stop_token(tok) {
                                        stopped = true;
                                        break;
                                    }
                                    let origin = if idx < matched {
                                        TokenOrigin::DraftAccepted
                                    } else if matched == k {
                                        TokenOrigin::Bonus
                                    } else {
                                        TokenOrigin::TargetCorrection
                                    };
                                    generated.push(tok);
                                    self.session_sam.extend(tok);
                                    last_origin = origin;
                                    last_step_emitted = step_emitted;
                                    last_step_drafted = k;
                                    let chunk = stream.push(&self.tokenizer, tok, true);
                                    if !chunk.is_empty()
                                        && !on_event(StreamEvent {
                                            text: &chunk,
                                            origin,
                                            step: decode_forward_passes,
                                            step_emitted,
                                            step_drafted: k,
                                        })
                                    {
                                        cancelled = true;
                                        stopped = true;
                                        break;
                                    }
                                    if generated.len() >= cfg.max_new_tokens {
                                        stopped = true;
                                        break;
                                    }
                                }
                                if stopped {
                                    break;
                                }
                                last_token = *accepted.last().unwrap();
                            }
                        }
                    }
                }
            } else {
                self.session_sam.extend_slice(delta_tokens);
            }
        } else {
            self.session_sam.extend_slice(delta_tokens);
        }

        self.sampling_scratch = sampling_scratch;
        self.verify_input_scratch = verify_input;
        self.accepted_scratch = accepted;

        debug_assert_eq!(self.cached_tokens.len(), self.backend.kv_len());

        if !cancelled {
            let tail = stream.flush();
            if !tail.is_empty() {
                let _ = on_event(StreamEvent {
                    text: &tail,
                    origin: last_origin,
                    step: decode_forward_passes,
                    step_emitted: last_step_emitted,
                    step_drafted: last_step_drafted,
                });
            }
        }

        let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;
        let prefilled = prompt_tokens_total.saturating_sub(prefix_cache_hit);
        let prefill_tok_per_sec = if prefill_ms > 0.0 {
            prefilled as f64 / (prefill_ms / 1000.0)
        } else {
            0.0
        };
        let decode_tok_per_sec = if decode_ms > 0.0 {
            decode_tokens_produced as f64 / (decode_ms / 1000.0)
        } else {
            0.0
        };
        let acceptance_rate_pct = if draft_tokens_proposed > 0 {
            (draft_tokens_accepted as f64 / draft_tokens_proposed as f64) * 100.0
        } else {
            0.0
        };
        let mean_tokens_per_step = if decode_forward_passes > 0 {
            decode_tokens_produced as f64 / decode_forward_passes as f64
        } else {
            0.0
        };

        let text = self.tokenizer.decode(&generated, true);
        let telemetry = Telemetry {
            mode: cfg.mode,
            prompt_tokens: prompt_tokens_total,
            prefix_cache_hit,
            generated_tokens: generated.len(),
            prefill_ms,
            decode_ms,
            prefill_tok_per_sec,
            decode_tok_per_sec,
            decode_forward_passes,
            total_forward_passes: 1 + decode_forward_passes,
            drafts_proposed,
            draft_tokens_proposed,
            draft_tokens_accepted,
            acceptance_rate_pct,
            mean_tokens_per_step,
        };

        GenerationOutput {
            tokens: generated,
            text,
            telemetry,
        }
    }
}

#[inline]
fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

/// Convert raw logits into a normalized probability distribution with temperature,
/// top-k, and top-p (nucleus) filtering.
pub fn softmax_top_k_top_p(logits: &[f32], temperature: f32, top_k: usize, top_p: f32) -> Vec<f32> {
    let mut scratch = SamplingScratch::default();
    scratch.populate_candidates(logits, temperature, top_k, top_p);
    let mut probs = vec![0.0f32; logits.len()];
    for &(idx, p) in &scratch.candidates {
        probs[idx as usize] = p;
    }
    probs
}

#[inline]
pub fn argmax(logits: &[f32]) -> u32 {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    best_idx as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn softmax_top_k_top_p_normalizes_and_filters() {
        let logits = [1.0f32, 3.0, 2.0, -5.0, 0.5];
        let probs = softmax_top_k_top_p(&logits, 0.8, 2, 0.99);
        let nonzero: Vec<usize> = probs
            .iter()
            .enumerate()
            .filter_map(|(i, &p)| (p > 0.0).then_some(i))
            .collect();
        assert_eq!(nonzero, vec![1, 2]);
        let sum: f32 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5);
    }

    #[test]
    fn sampling_scratch_reuses_buffers_and_matches_dense_probs() {
        let logits = [0.2f32, 2.7, 1.9, -1.0, 2.1, 0.5, -3.0];
        let dense = softmax_top_k_top_p(&logits, 0.7, 3, 0.95);
        let mut scratch = SamplingScratch::default();
        scratch.populate_candidates(&logits, 0.7, 3, 0.95);

        let sum: f32 = scratch.candidates.iter().map(|&(_, p)| p).sum();
        assert!((sum - 1.0).abs() < 1e-5);
        for (i, &dp) in dense.iter().enumerate() {
            assert!((scratch.prob_of(i as u32) - dp).abs() < 1e-6);
        }

        // Verify sample_excluding never returns the excluded token when residual mass > 0.
        let p_top = scratch.prob_of(1);
        let mut rng = SplitMix64::new(12345);
        for _ in 0..64 {
            let tok = scratch.sample_excluding(1, p_top, &mut rng);
            assert_ne!(tok, 1);
            assert!(scratch.prob_of(tok) > 0.0);
        }

        // Reuse scratch across a second call with zero reallocation.
        let cap_before = scratch.indexed.capacity();
        scratch.populate_candidates(&logits, 0.5, 2, 0.99);
        assert_eq!(scratch.indexed.capacity(), cap_before);
        assert_eq!(scratch.candidates.len(), 2);
    }
}
