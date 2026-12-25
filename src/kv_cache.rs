use crate::quant::{f16_bits_to_f32, f32_slice_to_f16};

/// Contiguous pre-allocated `f16` Key/Value cache supporting O(1) rollback via `truncate`.
///
/// Stores IEEE-754 binary16 bit patterns (`u16`), halving memory footprint and attention
/// memory bandwidth compared to `f32`.
///
/// Memory layout: `[n_layers, max_seq_len, n_kv_heads, head_dim]`.
#[derive(Debug, Clone)]
pub struct KVCache {
    k: Vec<u16>,
    v: Vec<u16>,
    n_layers: usize,
    max_seq_len: usize,
    n_kv_heads: usize,
    head_dim: usize,
    cur_len: usize,
}

impl KVCache {
    /// Allocate a zero-initialized contiguous `f16` KV cache.
    pub fn new(n_layers: usize, max_seq_len: usize, n_kv_heads: usize, head_dim: usize) -> Self {
        let total = n_layers
            .checked_mul(max_seq_len)
            .and_then(|v| v.checked_mul(n_kv_heads))
            .and_then(|v| v.checked_mul(head_dim))
            .expect("KV cache size overflow");
        Self {
            k: vec![0u16; total],
            v: vec![0u16; total],
            n_layers,
            max_seq_len,
            n_kv_heads,
            head_dim,
            cur_len: 0,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.cur_len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.cur_len == 0
    }

    #[inline]
    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    #[inline]
    pub fn n_layers(&self) -> usize {
        self.n_layers
    }

    #[inline]
    pub fn n_kv_heads(&self) -> usize {
        self.n_kv_heads
    }

    #[inline]
    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    /// Total allocated KV buffer size in bytes.
    #[inline]
    pub fn size_bytes(&self) -> usize {
        (self.k.len() + self.v.len()) * std::mem::size_of::<u16>()
    }

    /// O(1) KV-cache rollback: moves the logical sequence cursor backward without
    /// zeroing or reallocating any memory.
    #[inline]
    pub fn truncate(&mut self, new_len: usize) {
        debug_assert!(
            new_len <= self.cur_len,
            "truncate({new_len}) exceeds current len ({})",
            self.cur_len
        );
        self.cur_len = new_len;
    }

    /// O(1) full reset of the logical cache length.
    #[inline]
    pub fn clear(&mut self) {
        self.cur_len = 0;
    }

    /// Set the logical sequence length after writing new KV entries.
    #[inline]
    pub fn set_len(&mut self, new_len: usize) {
        assert!(
            new_len <= self.max_seq_len,
            "set_len({new_len}) exceeds max_seq_len ({})",
            self.max_seq_len
        );
        self.cur_len = new_len;
    }

    #[inline]
    fn kv_stride(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }

    #[inline]
    fn pos_offset(&self, layer: usize, pos: usize) -> usize {
        debug_assert!(layer < self.n_layers);
        debug_assert!(pos < self.max_seq_len);
        (layer * self.max_seq_len + pos) * self.kv_stride()
    }

    #[inline]
    fn head_offset(&self, layer: usize, pos: usize, kv_head: usize) -> usize {
        debug_assert!(layer < self.n_layers);
        debug_assert!(pos < self.max_seq_len);
        debug_assert!(kv_head < self.n_kv_heads);
        ((layer * self.max_seq_len + pos) * self.n_kv_heads + kv_head) * self.head_dim
    }

    /// Quantize (`f32 -> f16`) and store one token's K and V vectors into `(layer, pos)`.
    #[inline]
    pub fn write_kv(&mut self, layer: usize, pos: usize, k_src: &[f32], v_src: &[f32]) {
        let stride = self.kv_stride();
        debug_assert_eq!(k_src.len(), stride);
        debug_assert_eq!(v_src.len(), stride);
        let off = self.pos_offset(layer, pos);
        f32_slice_to_f16(k_src, &mut self.k[off..off + stride]);
        f32_slice_to_f16(v_src, &mut self.v[off..off + stride]);
    }

    /// Borrow cached `f16` Key vector bits for `(layer, pos, kv_head)`.
    #[inline]
    pub fn key_head(&self, layer: usize, pos: usize, kv_head: usize) -> &[u16] {
        let off = self.head_offset(layer, pos, kv_head);
        &self.k[off..off + self.head_dim]
    }

    /// Borrow cached `f16` Value vector bits for `(layer, pos, kv_head)`.
    #[inline]
    pub fn value_head(&self, layer: usize, pos: usize, kv_head: usize) -> &[u16] {
        let off = self.head_offset(layer, pos, kv_head);
        &self.v[off..off + self.head_dim]
    }

    /// Helper to read a cached key head as `f32` (used in tests/diagnostics).
    pub fn key_head_f32(&self, layer: usize, pos: usize, kv_head: usize) -> Vec<f32> {
        self.key_head(layer, pos, kv_head)
            .iter()
            .map(|&b| f16_bits_to_f32(b))
            .collect()
    }

    /// Helper to read a cached value head as `f32` (used in tests/diagnostics).
    pub fn value_head_f32(&self, layer: usize, pos: usize, kv_head: usize) -> Vec<f32> {
        self.value_head(layer, pos, kv_head)
            .iter()
            .map(|&b| f16_bits_to_f32(b))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn write_read_and_o1_truncate() {
        let mut cache = KVCache::new(2, 16, 2, 4);
        assert_eq!(cache.len(), 0);
        assert!(cache.is_empty());
        assert_eq!(cache.size_bytes(), 2 * 16 * 2 * 4 * 2 * 2);

        let k0 = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let v0 = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0];
        cache.write_kv(0, 0, &k0, &v0);
        cache.write_kv(1, 0, &k0, &v0);
        cache.set_len(1);

        assert_eq!(cache.key_head_f32(0, 0, 0), vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(cache.key_head_f32(0, 0, 1), vec![5.0, 6.0, 7.0, 8.0]);
        assert_eq!(cache.value_head_f32(1, 0, 1), vec![50.0, 60.0, 70.0, 80.0]);

        let k1 = [9.0; 8];
        let v1 = [90.0; 8];
        cache.write_kv(0, 1, &k1, &v1);
        cache.write_kv(0, 2, &k1, &v1);
        cache.set_len(3);
        assert_eq!(cache.len(), 3);

        // O(1) rollback preserves position 0 and lets subsequent writes overwrite position 1.
        cache.truncate(1);
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.key_head_f32(0, 0, 0), vec![1.0, 2.0, 3.0, 4.0]);

        let k_new = [42.0; 8];
        let v_new = [84.0; 8];
        cache.write_kv(0, 1, &k_new, &v_new);
        cache.set_len(2);
        assert_eq!(cache.key_head_f32(0, 1, 0), vec![42.0; 4]);
        assert_eq!(cache.value_head_f32(0, 1, 1), vec![84.0; 4]);

        cache.clear();
        assert!(cache.is_empty());
    }
}
