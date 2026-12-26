use std::collections::BTreeMap;
use std::fs::File;
use std::path::Path;

use half::f16;
use memmap2::Mmap;
use rustc_hash::FxHashMap;

use crate::quant::{GgmlType, QuantMatrix};

/// Parsed GGUF metadata value supporting all 13 GGUF value types.
#[derive(Debug, Clone)]
pub enum MetadataValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    U64(u64),
    I64(i64),
    F64(f64),
    StringArray(Vec<String>),
    F32Array(Vec<f32>),
    U32Array(Vec<u32>),
    I32Array(Vec<i32>),
    GenericArray(Vec<MetadataValue>),
}

impl MetadataValue {
    pub fn as_usize(&self) -> Option<usize> {
        match *self {
            Self::U8(v) => Some(v as usize),
            Self::I8(v) if v >= 0 => Some(v as usize),
            Self::U16(v) => Some(v as usize),
            Self::I16(v) if v >= 0 => Some(v as usize),
            Self::U32(v) => Some(v as usize),
            Self::I32(v) if v >= 0 => Some(v as usize),
            Self::U64(v) => usize::try_from(v).ok(),
            Self::I64(v) if v >= 0 => usize::try_from(v).ok(),
            _ => None,
        }
    }

    pub fn as_u32(&self) -> Option<u32> {
        match *self {
            Self::U8(v) => Some(v as u32),
            Self::U16(v) => Some(v as u32),
            Self::U32(v) => Some(v),
            Self::I32(v) if v >= 0 => Some(v as u32),
            Self::U64(v) => u32::try_from(v).ok(),
            Self::I64(v) if v >= 0 => u32::try_from(v).ok(),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(v) => Some(v),
            Self::F64(v) => Some(v as f32),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_string_array(&self) -> Option<&[String]> {
        match self {
            Self::StringArray(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn as_i32_array(&self) -> Option<&[i32]> {
        match self {
            Self::I32Array(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn as_f32_array(&self) -> Option<&[f32]> {
        match self {
            Self::F32Array(v) => Some(v.as_slice()),
            _ => None,
        }
    }
}

/// Metadata descriptor for a single tensor inside the GGUF file.
#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    /// GGML dimension order: `dims[0]` (`ne[0]`) is contiguous inner axis (`cols`),
    /// `dims[1]` (`ne[1]`) is outer axis (`rows`).
    pub dims: Vec<u64>,
    pub dtype_raw: u32,
    pub dtype: Option<GgmlType>,
    /// Offset relative to `tensor_data_offset`.
    pub offset: u64,
    /// Computed byte size when `dtype` is supported.
    pub byte_size: Option<usize>,
}

/// Architecture hyperparameters extracted from GGUF metadata by `{arch}.*` prefix.
#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub arch: String,
    pub n_layers: usize,
    pub hidden_dim: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub ffn_dim: usize,
    pub vocab_size: usize,
    pub context_length: usize,
    pub rms_norm_eps: f32,
    pub rope_freq_base: f32,
    pub rope_dim: usize,
    pub embd_scale: f32,
    pub use_geglu: bool,
    pub attn_scale: f32,
    pub attn_logit_softcap: f32,
    pub final_logit_softcap: f32,
    pub sliding_window: usize,
    pub sliding_window_pattern: usize,
    pub rope_freq_base_swa: f32,
    pub rope_scaling_factor: f32,
}

impl ModelConfig {
    /// Returns the sliding-window size for `layer_idx`, or `0` for full global attention.
    #[inline]
    pub fn layer_sliding_window(&self, layer_idx: usize) -> usize {
        if self.sliding_window == 0 {
            return 0;
        }
        match self.arch.as_str() {
            "gemma2" => {
                if layer_idx.is_multiple_of(2) {
                    self.sliding_window
                } else {
                    0
                }
            }
            "gemma3" => {
                let pat = self.sliding_window_pattern.max(1);
                if (layer_idx + 1).is_multiple_of(pat) {
                    0
                } else {
                    self.sliding_window
                }
            }
            _ => self.sliding_window,
        }
    }
}

/// Memory-mapped GGUF v2/v3 file with parsed metadata and tensor index.
pub struct GgufFile {
    mmap: Mmap,
    pub version: u32,
    pub metadata: FxHashMap<String, MetadataValue>,
    pub tensors: FxHashMap<String, TensorInfo>,
    pub tensor_order: Vec<String>,
    pub tensor_data_offset: usize,
    pub alignment: usize,
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| "GGUF cursor overflow".to_string())?;
        if end > self.data.len() {
            return Err(format!(
                "GGUF unexpected EOF at offset {} (need {n} bytes, total {})",
                self.pos,
                self.data.len()
            ));
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_i8(&mut self) -> Result<i8, String> {
        Ok(self.read_u8()? as i8)
    }

    fn read_u16(&mut self) -> Result<u16, String> {
        let b = self.read_bytes(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_i16(&mut self) -> Result<i16, String> {
        let b = self.read_bytes(2)?;
        Ok(i16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self) -> Result<u32, String> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_i32(&mut self) -> Result<i32, String> {
        let b = self.read_bytes(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> Result<u64, String> {
        let b = self.read_bytes(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_i64(&mut self) -> Result<i64, String> {
        let b = self.read_bytes(8)?;
        Ok(i64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_bits(self.read_u32()?))
    }

    fn read_f64(&mut self) -> Result<f64, String> {
        Ok(f64::from_bits(self.read_u64()?))
    }

    fn read_string(&mut self) -> Result<String, String> {
        let len = usize::try_from(self.read_u64()?)
            .map_err(|_| "GGUF string length exceeds usize".to_string())?;
        let bytes = self.read_bytes(len)?;
        std::str::from_utf8(bytes)
            .map(|s| s.to_owned())
            .map_err(|e| format!("GGUF invalid UTF-8 string: {e}"))
    }

    fn read_metadata_value(&mut self, value_type: u32) -> Result<MetadataValue, String> {
        match value_type {
            0 => Ok(MetadataValue::U8(self.read_u8()?)),
            1 => Ok(MetadataValue::I8(self.read_i8()?)),
            2 => Ok(MetadataValue::U16(self.read_u16()?)),
            3 => Ok(MetadataValue::I16(self.read_i16()?)),
            4 => Ok(MetadataValue::U32(self.read_u32()?)),
            5 => Ok(MetadataValue::I32(self.read_i32()?)),
            6 => Ok(MetadataValue::F32(self.read_f32()?)),
            7 => Ok(MetadataValue::Bool(self.read_u8()? != 0)),
            8 => Ok(MetadataValue::String(self.read_string()?)),
            9 => {
                let elem_type = self.read_u32()?;
                let len = usize::try_from(self.read_u64()?)
                    .map_err(|_| "GGUF array length exceeds usize".to_string())?;
                match elem_type {
                    8 => {
                        let mut out = Vec::with_capacity(len);
                        for _ in 0..len {
                            out.push(self.read_string()?);
                        }
                        Ok(MetadataValue::StringArray(out))
                    }
                    6 => {
                        let bytes = self.read_bytes(
                            len.checked_mul(4)
                                .ok_or_else(|| "GGUF F32 array overflow".to_string())?,
                        )?;
                        let mut out = Vec::with_capacity(len);
                        for chunk in bytes.as_chunks::<4>().0 {
                            out.push(f32::from_le_bytes(*chunk));
                        }
                        Ok(MetadataValue::F32Array(out))
                    }
                    4 => {
                        let bytes = self.read_bytes(
                            len.checked_mul(4)
                                .ok_or_else(|| "GGUF U32 array overflow".to_string())?,
                        )?;
                        let mut out = Vec::with_capacity(len);
                        for chunk in bytes.as_chunks::<4>().0 {
                            out.push(u32::from_le_bytes(*chunk));
                        }
                        Ok(MetadataValue::U32Array(out))
                    }
                    5 => {
                        let bytes = self.read_bytes(
                            len.checked_mul(4)
                                .ok_or_else(|| "GGUF I32 array overflow".to_string())?,
                        )?;
                        let mut out = Vec::with_capacity(len);
                        for chunk in bytes.as_chunks::<4>().0 {
                            out.push(i32::from_le_bytes(*chunk));
                        }
                        Ok(MetadataValue::I32Array(out))
                    }
                    _ => {
                        let mut out = Vec::with_capacity(len);
                        for _ in 0..len {
                            out.push(self.read_metadata_value(elem_type)?);
                        }
                        Ok(MetadataValue::GenericArray(out))
                    }
                }
            }
            10 => Ok(MetadataValue::U64(self.read_u64()?)),
            11 => Ok(MetadataValue::I64(self.read_i64()?)),
            12 => Ok(MetadataValue::F64(self.read_f64()?)),
            other => Err(format!("GGUF unsupported metadata value type {other}")),
        }
    }
}

#[inline]
fn align_up(offset: usize, alignment: usize) -> Result<usize, String> {
    if alignment == 0 || !alignment.is_power_of_two() {
        return Err(format!(
            "GGUF invalid alignment {alignment} (must be power of 2)"
        ));
    }
    let mask = alignment - 1;
    offset
        .checked_add(mask)
        .map(|v| v & !mask)
        .ok_or_else(|| "GGUF alignment overflow".to_string())
}

fn compute_tensor_bytes(dims: &[u64], dtype: GgmlType) -> Result<usize, String> {
    if dims.is_empty() {
        return Ok(0);
    }
    let ne0 = usize::try_from(dims[0]).map_err(|_| "tensor dim[0] exceeds usize".to_string())?;
    let block_elems = dtype.block_elems();
    if !ne0.is_multiple_of(block_elems) {
        return Err(format!(
            "tensor inner dim {ne0} not divisible by {} block size {block_elems}",
            dtype.name()
        ));
    }
    let row_bytes = (ne0 / block_elems)
        .checked_mul(dtype.block_bytes())
        .ok_or_else(|| "tensor row byte overflow".to_string())?;
    let mut rows = 1usize;
    for &d in &dims[1..] {
        let d_usize = usize::try_from(d).map_err(|_| "tensor dim exceeds usize".to_string())?;
        rows = rows
            .checked_mul(d_usize)
            .ok_or_else(|| "tensor row count overflow".to_string())?;
    }
    rows.checked_mul(row_bytes)
        .ok_or_else(|| "tensor total byte overflow".to_string())
}

fn ggml_type_raw_name(v: u32) -> String {
    if let Some(t) = GgmlType::from_u32(v) {
        return t.name().to_string();
    }
    match v {
        3 => "Q4_1".to_string(),
        6 => "Q5_0".to_string(),
        7 => "Q5_1".to_string(),
        9 => "Q8_1".to_string(),
        10 => "Q2_K".to_string(),
        11 => "Q3_K".to_string(),
        12 => "Q4_K".to_string(),
        13 => "Q5_K".to_string(),
        15 => "Q8_K".to_string(),
        30 => "BF16".to_string(),
        other => format!("UNKNOWN({other})"),
    }
}

impl GgufFile {
    /// Open and parse a GGUF v2/v3 file using zero-copy `memmap2`.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let file =
            File::open(path.as_ref()).map_err(|e| format!("failed to open GGUF file: {e}"))?;
        // SAFETY: read-only memory mapping of an immutable model file.
        let mmap = unsafe { Mmap::map(&file) }.map_err(|e| format!("failed to mmap GGUF: {e}"))?;
        Self::parse_mmap(mmap)
    }

    fn parse_mmap(mmap: Mmap) -> Result<Self, String> {
        let mut cursor = Cursor::new(&mmap);
        let magic = cursor.read_bytes(4)?;
        if magic != b"GGUF" {
            return Err(format!("invalid GGUF magic: {magic:?}"));
        }
        let version = cursor.read_u32()?;
        if version != 2 && version != 3 {
            return Err(format!("unsupported GGUF version: {version} (expected 2 or 3)"));
        }

        let tensor_count = usize::try_from(cursor.read_u64()?)
            .map_err(|_| "GGUF tensor count exceeds usize".to_string())?;
        let metadata_kv_count = usize::try_from(cursor.read_u64()?)
            .map_err(|_| "GGUF metadata KV count exceeds usize".to_string())?;

        let mut metadata = FxHashMap::with_capacity_and_hasher(metadata_kv_count, Default::default());
        for _ in 0..metadata_kv_count {
            let key = cursor.read_string()?;
            let value_type = cursor.read_u32()?;
            let val = cursor.read_metadata_value(value_type)?;
            metadata.insert(key, val);
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(|v| v.as_usize())
            .unwrap_or(32);

        let mut tensors = FxHashMap::with_capacity_and_hasher(tensor_count, Default::default());
        let mut tensor_order = Vec::with_capacity(tensor_count);
        for _ in 0..tensor_count {
            let name = cursor.read_string()?;
            let n_dims = cursor.read_u32()? as usize;
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(cursor.read_u64()?);
            }
            let dtype_raw = cursor.read_u32()?;
            let dtype = GgmlType::from_u32(dtype_raw);
            let offset = cursor.read_u64()?;
            let byte_size = match dtype {
                Some(t) => Some(compute_tensor_bytes(&dims, t)?),
                None => None,
            };
            tensor_order.push(name.clone());
            tensors.insert(
                name.clone(),
                TensorInfo {
                    name,
                    dims,
                    dtype_raw,
                    dtype,
                    offset,
                    byte_size,
                },
            );
        }

        let tensor_data_offset = align_up(cursor.pos, alignment)?;
        if tensor_data_offset > mmap.len() {
            return Err("GGUF tensor data offset exceeds file size".to_string());
        }

        // Bounds-check all supported tensors against mmap length.
        for info in tensors.values() {
            if let Some(size) = info.byte_size {
                let rel = usize::try_from(info.offset)
                    .map_err(|_| format!("tensor '{}' offset exceeds usize", info.name))?;
                let start = tensor_data_offset
                    .checked_add(rel)
                    .ok_or_else(|| format!("tensor '{}' start offset overflow", info.name))?;
                let end = start
                    .checked_add(size)
                    .ok_or_else(|| format!("tensor '{}' end offset overflow", info.name))?;
                if end > mmap.len() {
                    return Err(format!(
                        "tensor '{}' out of bounds: {start}..{end} > file len {}",
                        info.name,
                        mmap.len()
                    ));
                }
            }
        }

        Ok(Self {
            mmap,
            version,
            metadata,
            tensors,
            tensor_order,
            tensor_data_offset,
            alignment,
        })
    }

    #[inline]
    pub fn raw_data(&self) -> &[u8] {
        &self.mmap
    }

    #[inline]
    pub fn get_usize(&self, key: &str) -> Option<usize> {
        self.metadata.get(key).and_then(|v| v.as_usize())
    }

    #[inline]
    pub fn get_f32(&self, key: &str) -> Option<f32> {
        self.metadata.get(key).and_then(|v| v.as_f32())
    }

    #[inline]
    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).and_then(|v| v.as_str())
    }

    #[inline]
    pub fn get_bool(&self, key: &str) -> Option<bool> {
        self.metadata.get(key).and_then(|v| v.as_bool())
    }

    #[inline]
    pub fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.get(name)
    }

    /// Return the absolute mmap byte range `(start, len)` for a supported tensor.
    pub fn tensor_range(&self, name: &str) -> Result<(usize, usize, GgmlType), String> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor '{name}'"))?;
        let dtype = info.dtype.ok_or_else(|| {
            format!(
                "unsupported dtype {} for tensor '{name}'",
                ggml_type_raw_name(info.dtype_raw)
            )
        })?;
        let size = info
            .byte_size
            .ok_or_else(|| format!("unknown byte size for tensor '{name}'"))?;
        let start = self.tensor_data_offset + info.offset as usize;
        Ok((start, size, dtype))
    }

    /// Zero-copy raw byte slice for `name`.
    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8], String> {
        let (start, size, _) = self.tensor_range(name)?;
        Ok(&self.mmap[start..start + size])
    }

    /// Borrow a 2D tensor as a `QuantMatrix`.
    ///
    /// Note GGML dimension order: `cols = dims[0]` (`ne[0]`), `rows = dims[1]` (`ne[1]`).
    pub fn quant_matrix(&self, name: &str) -> Result<QuantMatrix<'_>, String> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor '{name}'"))?;
        if info.dims.len() != 2 {
            return Err(format!(
                "tensor '{name}' is {}D ({:?}), expected 2D",
                info.dims.len(),
                info.dims
            ));
        }
        let cols = info.dims[0] as usize;
        let rows = info.dims[1] as usize;
        let (start, size, dtype) = self.tensor_range(name)?;
        Ok(QuantMatrix::new(
            &self.mmap[start..start + size],
            rows,
            cols,
            dtype,
        ))
    }

    /// Load a 1D (or flattened) `F32`, `F16`, or `BF16` tensor into an aligned `Vec<f32>`.
    pub fn tensor_f32(&self, name: &str) -> Result<Vec<f32>, String> {
        let (start, size, dtype) = self.tensor_range(name)?;
        let bytes = &self.mmap[start..start + size];
        match dtype {
            GgmlType::F32 => Ok(bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect()),
            GgmlType::F16 => Ok(bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f16::from_bits(u16::from_le_bytes(*c)).to_f32())
                .collect()),
            GgmlType::BF16 => Ok(bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f32::from_bits((u16::from_le_bytes(*c) as u32) << 16))
                .collect()),
            other => Err(format!(
                "tensor '{name}' has dtype {}, expected F32, F16, or BF16",
                other.name()
            )),
        }
    }

    /// Extract Transformer architecture hyperparameters from `{arch}.*` metadata.
    pub fn model_config(&self) -> Result<ModelConfig, String> {
        let arch = self
            .get_str("general.architecture")
            .ok_or_else(|| "missing metadata 'general.architecture'".to_string())?
            .to_owned();

        let req_usize = |suffix: &str| -> Result<usize, String> {
            let key = format!("{arch}.{suffix}");
            self.get_usize(&key)
                .ok_or_else(|| format!("missing metadata '{key}'"))
        };

        let n_layers = req_usize("block_count")?;
        let hidden_dim = req_usize("embedding_length")?;
        let n_heads = req_usize("attention.head_count")?;
        let n_kv_heads = self
            .get_usize(&format!("{arch}.attention.head_count_kv"))
            .unwrap_or(n_heads);
        let head_dim = self
            .get_usize(&format!("{arch}.attention.key_length"))
            .unwrap_or(hidden_dim / n_heads);
        let ffn_dim = req_usize("feed_forward_length")?;
        let context_length = self
            .get_usize(&format!("{arch}.context_length"))
            .unwrap_or(4096);
        let rms_norm_eps = self
            .get_f32(&format!("{arch}.attention.layer_norm_rms_epsilon"))
            .unwrap_or(1e-5);
        let rope_freq_base = self
            .get_f32(&format!("{arch}.rope.freq_base"))
            .unwrap_or(10_000.0);
        let rope_dim = self
            .get_usize(&format!("{arch}.rope.dimension_count"))
            .unwrap_or(head_dim);

        let vocab_size = self
            .get_usize(&format!("{arch}.vocab_size"))
            .or_else(|| {
                self.metadata
                    .get("tokenizer.ggml.tokens")
                    .and_then(|v| v.as_string_array())
                    .map(|a| a.len())
            })
            .or_else(|| {
                self.tensors
                    .get("token_embd.weight")
                    .and_then(|t| t.dims.get(1).copied())
                    .map(|d| d as usize)
            })
            .ok_or_else(|| "unable to determine vocab_size".to_string())?;

        let is_gemma = matches!(arch.as_str(), "gemma" | "gemma2" | "gemma3");
        let embd_scale = if is_gemma {
            (hidden_dim as f32).sqrt()
        } else {
            1.0
        };
        let use_geglu = is_gemma;
        let attn_scale = if let Some(scalar) =
            self.get_f32(&format!("{arch}.attention.query_pre_attn_scalar"))
        {
            if scalar > 0.0 {
                1.0 / scalar.sqrt()
            } else {
                1.0 / (head_dim as f32).sqrt()
            }
        } else if (arch == "gemma2" && hidden_dim == 4608)
            || (arch == "gemma3" && hidden_dim == 5376)
        {
            1.0 / (hidden_dim as f32 / n_heads as f32).sqrt()
        } else {
            1.0 / (head_dim as f32).sqrt()
        };
        let attn_logit_softcap = self
            .get_f32(&format!("{arch}.attn_logit_softcapping"))
            .unwrap_or(0.0);
        let final_logit_softcap = self
            .get_f32(&format!("{arch}.final_logit_softcapping"))
            .unwrap_or(0.0);
        let sliding_window = self
            .get_usize(&format!("{arch}.attention.sliding_window"))
            .unwrap_or(0);
        let sliding_window_pattern = self
            .get_usize(&format!("{arch}.attention.sliding_window_pattern"))
            .unwrap_or(match arch.as_str() {
                "gemma2" => 2,
                "gemma3" => 6,
                _ => 0,
            });
        let rope_freq_base_swa = self
            .get_f32(&format!("{arch}.rope.freq_base_swa"))
            .unwrap_or(if arch == "gemma3" {
                10_000.0
            } else {
                rope_freq_base
            });
        let rope_scaling_factor = if self.get_str(&format!("{arch}.rope.scaling.type"))
            == Some("linear")
        {
            self.get_f32(&format!("{arch}.rope.scaling.factor"))
                .filter(|&f| f > 0.0)
                .unwrap_or(1.0)
        } else {
            1.0
        };

        Ok(ModelConfig {
            arch,
            n_layers,
            hidden_dim,
            n_heads,
            n_kv_heads,
            head_dim,
            ffn_dim,
            vocab_size,
            context_length,
            rms_norm_eps,
            rope_freq_base,
            rope_dim,
            embd_scale,
            use_geglu,
            attn_scale,
            attn_logit_softcap,
            final_logit_softcap,
            sliding_window,
            sliding_window_pattern,
            rope_freq_base_swa,
            rope_scaling_factor,
        })
    }

    /// Print a clean architectural and tensor summary (used by `--inspect`).
    pub fn print_summary(&self) {
        println!("GGUF Summary");
        println!("============");
        println!("  version            : {}", self.version);
        println!("  file size          : {:.2} MiB", self.mmap.len() as f64 / (1024.0 * 1024.0));
        println!("  alignment          : {} bytes", self.alignment);
        println!("  tensor data offset : {}", self.tensor_data_offset);
        println!("  metadata entries   : {}", self.metadata.len());
        println!("  tensor count       : {}", self.tensors.len());

        if let Ok(cfg) = self.model_config() {
            println!("\nArchitecture");
            println!("------------");
            println!("  arch               : {}", cfg.arch);
            println!("  layers             : {}", cfg.n_layers);
            println!("  hidden_dim         : {}", cfg.hidden_dim);
            println!("  n_heads            : {}", cfg.n_heads);
            println!("  n_kv_heads         : {}", cfg.n_kv_heads);
            println!("  head_dim           : {}", cfg.head_dim);
            println!("  ffn_dim            : {}", cfg.ffn_dim);
            println!("  vocab_size         : {}", cfg.vocab_size);
            println!("  context_length     : {}", cfg.context_length);
            println!("  rms_norm_eps       : {:e}", cfg.rms_norm_eps);
            println!("  rope_freq_base     : {}", cfg.rope_freq_base);
            println!("  rope_dim           : {}", cfg.rope_dim);
            if cfg.sliding_window > 0 {
                println!(
                    "  sliding_window     : {} (pattern={}, rope_swa={})",
                    cfg.sliding_window, cfg.sliding_window_pattern, cfg.rope_freq_base_swa
                );
            }
            if cfg.attn_logit_softcap > 0.0 || cfg.final_logit_softcap > 0.0 {
                println!(
                    "  softcapping        : attn={}, final={}",
                    cfg.attn_logit_softcap, cfg.final_logit_softcap
                );
            }
            if cfg.embd_scale != 1.0 || cfg.use_geglu {
                println!(
                    "  gemma features     : embd_scale={:.3}, geglu={}",
                    cfg.embd_scale, cfg.use_geglu
                );
            }
            println!(
                "  tied embeddings    : {}",
                !self.tensors.contains_key("output.weight")
            );
            println!(
                "  qkv bias present   : {}",
                self.tensors.contains_key("blk.0.attn_q.bias")
            );
        }

        if let Some(tokens) = self
            .metadata
            .get("tokenizer.ggml.tokens")
            .and_then(|v| v.as_string_array())
        {
            let merges_len = self
                .metadata
                .get("tokenizer.ggml.merges")
                .and_then(|v| v.as_string_array())
                .map(|m| m.len())
                .unwrap_or(0);
            println!("\nTokenizer");
            println!("---------");
            println!(
                "  model              : {}",
                self.get_str("tokenizer.ggml.model").unwrap_or("unknown")
            );
            println!(
                "  pre                : {}",
                self.get_str("tokenizer.ggml.pre").unwrap_or("unknown")
            );
            println!("  vocab tokens       : {}", tokens.len());
            println!("  merges             : {}", merges_len);
            println!(
                "  bos_token_id       : {:?}",
                self.get_usize("tokenizer.ggml.bos_token_id")
            );
            println!(
                "  eos_token_id       : {:?}",
                self.get_usize("tokenizer.ggml.eos_token_id")
            );
        }

        let mut dtype_counts: BTreeMap<String, usize> = BTreeMap::new();
        let mut unsupported = 0usize;
        for info in self.tensors.values() {
            let label = ggml_type_raw_name(info.dtype_raw);
            if info.dtype.is_none() {
                unsupported += 1;
            }
            *dtype_counts.entry(label).or_insert(0) += 1;
        }
        println!("\nTensor Dtypes");
        println!("-------------");
        for (dtype, count) in &dtype_counts {
            println!("  {dtype:<16} : {count}");
        }
        if unsupported > 0 {
            println!("  WARNING: {unsupported} tensor(s) use unsupported dtypes");
        }

        println!("\nSample Tensors");
        println!("--------------");
        let n = self.tensor_order.len();
        let head = n.min(6);
        for name in &self.tensor_order[..head] {
            let info = &self.tensors[name];
            println!(
                "  {:<36} {:?} {}",
                name,
                info.dims,
                ggml_type_raw_name(info.dtype_raw)
            );
        }
        if n > 10 {
            println!("  ...");
            for name in &self.tensor_order[n - 4..] {
                let info = &self.tensors[name];
                println!(
                    "  {:<36} {:?} {}",
                    name,
                    info.dims,
                    ggml_type_raw_name(info.dtype_raw)
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    #[test]
    fn parse_synthetic_gguf_v3() {
        let mut buf = Vec::new();
        // Header: magic, version=3, tensor_count=1, kv_count=5
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.extend_from_slice(&5u64.to_le_bytes());

        // KV 1: general.architecture = "qwen2"
        push_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_str(&mut buf, "qwen2");

        // KV 2: general.alignment = 64
        push_str(&mut buf, "general.alignment");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&64u32.to_le_bytes());

        // KV 3: qwen2.block_count = 2
        push_str(&mut buf, "qwen2.block_count");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&2u32.to_le_bytes());

        // KV 4: qwen2.attention.layer_norm_rms_epsilon = 1e-6f32
        push_str(&mut buf, "qwen2.attention.layer_norm_rms_epsilon");
        buf.extend_from_slice(&6u32.to_le_bytes());
        buf.extend_from_slice(&1e-6f32.to_le_bytes());

        // KV 5: tokenizer.ggml.tokens = ["a", "b"]
        push_str(&mut buf, "tokenizer.ggml.tokens");
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes());
        push_str(&mut buf, "a");
        push_str(&mut buf, "b");

        // Tensor 1: "w" dims=[4, 2] (cols=4, rows=2), F32, offset=0
        push_str(&mut buf, "w");
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&4u64.to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());

        // Pad to 64-byte alignment.
        let aligned = align_up(buf.len(), 64).unwrap();
        buf.resize(aligned, 0);

        // Write 8 f32 weights: 1..=8.
        for i in 1..=8 {
            buf.extend_from_slice(&(i as f32).to_le_bytes());
        }

        let tmp_path = std::env::temp_dir().join("ferrum_test_synthetic.gguf");
        {
            let mut f = File::create(&tmp_path).unwrap();
            f.write_all(&buf).unwrap();
        }

        let gguf = GgufFile::open(&tmp_path).unwrap();
        let _ = std::fs::remove_file(&tmp_path);

        assert_eq!(gguf.version, 3);
        assert_eq!(gguf.alignment, 64);
        assert_eq!(gguf.tensor_data_offset, aligned);
        assert_eq!(gguf.get_str("general.architecture"), Some("qwen2"));
        assert_eq!(gguf.get_usize("qwen2.block_count"), Some(2));
        assert_eq!(
            gguf.metadata
                .get("tokenizer.ggml.tokens")
                .unwrap()
                .as_string_array(),
            Some(["a".to_string(), "b".to_string()].as_slice())
        );

        let mat = gguf.quant_matrix("w").unwrap();
        assert_eq!(mat.cols, 4);
        assert_eq!(mat.rows, 2);
        let mut r0 = [0.0f32; 4];
        let mut r1 = [0.0f32; 4];
        mat.dequantize_row(0, &mut r0);
        mat.dequantize_row(1, &mut r1);
        assert_eq!(r0, [1.0, 2.0, 3.0, 4.0]);
        assert_eq!(r1, [5.0, 6.0, 7.0, 8.0]);
    }
}
