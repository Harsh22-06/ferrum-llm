#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// ============================================================================
// Little-endian readers matching GGML binary layouts
// ============================================================================

static inline float read_f16_le(device const uchar *p) {
    ushort bits = ushort(p[0]) | (ushort(p[1]) << 8);
    return float(as_type<half>(bits));
}

static inline float read_f16_aligned(device const uchar *p) {
    return float(*(device const half *)p);
}

static inline float read_bf16_le(device const uchar *p) {
    uint bits = (uint(p[0]) | (uint(p[1]) << 8)) << 16;
    return as_type<float>(bits);
}

static inline float read_f32_le(device const uchar *p) {
    uint bits = uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16) | (uint(p[3]) << 24);
    return as_type<float>(bits);
}

static inline uint read_u32_le(device const uchar *p) {
    return uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16) | (uint(p[3]) << 24);
}

static inline uchar2 get_scale_min_k4(uint j, device const uchar *q) {
    uint is_hi = j >> 2;
    uint j4 = j & 3u;
    uchar sc = is_hi ? ((q[j + 4u] & 0x0Fu) | ((q[j4] >> 6) << 4)) : (q[j4] & 63u);
    uchar mn = is_hi ? ((q[j + 4u] >> 4) | ((q[j4 + 4u] >> 6) << 4)) : (q[j4 + 4u] & 63u);
    return uchar2(sc, mn);
}

// ============================================================================
// Parameter structs (must match Rust #[repr(C)] definitions)
// ============================================================================

struct EmbedParams {
    uint hidden_dim;
    uint row_bytes;
    uint dtype;
    uint batch;
    float scale;
};

struct RmsNormParams {
    uint dim;
    float eps;
};

struct RopeParams {
    uint n_heads;
    uint head_dim;
    uint rope_half;
    uint start_pos;
    uint neox;
    uint kv_dim;
    uint layer_off;
    uint has_norm;
    float eps;
};

struct MatmulParams {
    uint rows;
    uint cols;
    uint batch;
    uint has_bias;
};

struct AttnParams {
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint kv_dim;
    uint start_pos;
    uint layer_off;
    uint batch;
    uint window_size;
    float scale;
    float softcap;
};

struct SoftcapParams {
    uint count;
    float cap;
};

struct ElemParams {
    uint count;
};

struct ArgmaxParams {
    uint vocab_size;
};

// ============================================================================
// Embedding lookup (all 9 supported GGML dtypes)
// grid: (batch, 1, 1), tg: (256, 1, 1)
// ============================================================================

kernel void embed_lookup(
    device const uchar *weights [[buffer(0)]],
    device const uint *token_ids [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant EmbedParams &p [[buffer(3)]],
    uint b [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    if (b >= p.batch) return;
    uint tok = token_ids[b];
    device const uchar *row = weights + ulong(tok) * ulong(p.row_bytes);
    device float *dst = out + ulong(b) * ulong(p.hidden_dim);

    switch (p.dtype) {
        case 0u: { // F32
            for (uint i = tid; i < p.hidden_dim; i += 256u) {
                dst[i] = read_f32_le(row + i * 4u);
            }
            break;
        }
        case 1u: { // F16
            for (uint i = tid; i < p.hidden_dim; i += 256u) {
                dst[i] = read_f16_le(row + i * 2u);
            }
            break;
        }
        case 30u: { // BF16
            for (uint i = tid; i < p.hidden_dim; i += 256u) {
                dst[i] = read_bf16_le(row + i * 2u);
            }
            break;
        }
        case 2u: { // Q4_0 (18 bytes / 32 elems, split-nibble)
            uint n_blk = p.hidden_dim / 32u;
            for (uint blk = tid; blk < n_blk; blk += 256u) {
                device const uchar *bp = row + blk * 18u;
                float d = read_f16_le(bp);
                uint base = blk * 32u;
                for (uint j = 0u; j < 16u; ++j) {
                    uchar q = bp[2u + j];
                    dst[base + j] = d * float(int(q & 0x0Fu) - 8);
                    dst[base + j + 16u] = d * float(int(q >> 4) - 8);
                }
            }
            break;
        }
        case 6u: { // Q5_0 (22 bytes / 32 elems, split-nibble + qh)
            uint n_blk = p.hidden_dim / 32u;
            for (uint blk = tid; blk < n_blk; blk += 256u) {
                device const uchar *bp = row + blk * 22u;
                float d = read_f16_le(bp);
                uint qh = read_u32_le(bp + 2u);
                uint base = blk * 32u;
                for (uint j = 0u; j < 16u; ++j) {
                    uchar q = bp[6u + j];
                    uint xh0 = ((qh >> j) << 4) & 0x10u;
                    uint xh1 = (qh >> (j + 12u)) & 0x10u;
                    dst[base + j] = d * float(int((uint(q & 0x0Fu) | xh0)) - 16);
                    dst[base + j + 16u] = d * float(int((uint(q >> 4) | xh1)) - 16);
                }
            }
            break;
        }
        case 8u: { // Q8_0 (34 bytes / 32 elems)
            uint n_blk = p.hidden_dim / 32u;
            for (uint blk = tid; blk < n_blk; blk += 256u) {
                device const uchar *bp = row + blk * 34u;
                float d = read_f16_le(bp);
                uint base = blk * 32u;
                for (uint j = 0u; j < 32u; ++j) {
                    dst[base + j] = d * float(char(bp[2u + j]));
                }
            }
            break;
        }
        case 12u: { // Q4_K (144 bytes / 256 elems)
            uint n_sb = p.hidden_dim / 256u;
            uint total_sub = n_sb * 8u;
            for (uint idx = tid; idx < total_sub; idx += 256u) {
                uint sb = idx >> 3;
                uint sub = idx & 7u;
                device const uchar *bp = row + sb * 144u;
                float d = read_f16_le(bp);
                float dmin = read_f16_le(bp + 2u);
                uchar2 sm = get_scale_min_k4(sub, bp + 4u);
                float ds = d * float(sm.x);
                float mn = dmin * float(sm.y);
                uint c = sub >> 1;
                uint hi = sub & 1u;
                device const uchar *q_ptr = bp + 16u + c * 32u;
                uint base = sb * 256u + sub * 32u;
                for (uint l = 0u; l < 32u; ++l) {
                    uchar qv = hi ? (q_ptr[l] >> 4) : (q_ptr[l] & 0x0Fu);
                    dst[base + l] = ds * float(qv) - mn;
                }
            }
            break;
        }
        case 13u: { // Q5_K (176 bytes / 256 elems)
            uint n_sb = p.hidden_dim / 256u;
            uint total_sub = n_sb * 8u;
            for (uint idx = tid; idx < total_sub; idx += 256u) {
                uint sb = idx >> 3;
                uint sub = idx & 7u;
                device const uchar *bp = row + sb * 176u;
                float d = read_f16_le(bp);
                float dmin = read_f16_le(bp + 2u);
                uchar2 sm = get_scale_min_k4(sub, bp + 4u);
                float ds = d * float(sm.x);
                float mn = dmin * float(sm.y);
                uint c = sub >> 1;
                uint hi = sub & 1u;
                uchar u_mask = uchar(1u << sub);
                device const uchar *qh = bp + 16u;
                device const uchar *q_ptr = bp + 48u + c * 32u;
                uint base = sb * 256u + sub * 32u;
                for (uint l = 0u; l < 32u; ++l) {
                    uchar qv = hi ? (q_ptr[l] >> 4) : (q_ptr[l] & 0x0Fu);
                    if (qh[l] & u_mask) qv += 16u;
                    dst[base + l] = ds * float(qv) - mn;
                }
            }
            break;
        }
        case 14u: { // Q6_K (210 bytes / 256 elems)
            uint n_sb = p.hidden_dim / 256u;
            uint total_sub = n_sb * 8u;
            for (uint idx = tid; idx < total_sub; idx += 256u) {
                uint sb = idx >> 3;
                uint sub = idx & 7u;
                device const uchar *bp = row + sb * 210u;
                float d = read_f16_le(bp + 208u);
                uint h = sub >> 2;
                uint qg = sub & 3u;
                device const uchar *ql_ptr = bp + h * 64u + (qg & 1u) * 32u;
                uint ql_shift = (qg >= 2u) ? 4u : 0u;
                device const uchar *qh_ptr = bp + 128u + h * 32u;
                uint qh_shift = qg * 2u;
                device const uchar *sc_ptr = bp + 192u + h * 8u + qg * 2u;
                float s0 = d * float(char(sc_ptr[0]));
                float s1 = d * float(char(sc_ptr[1]));
                uint base = sb * 256u + sub * 32u;
                for (uint l = 0u; l < 16u; ++l) {
                    int q0 = int((ql_ptr[l] >> ql_shift) & 0x0Fu) | int(((qh_ptr[l] >> qh_shift) & 3u) << 4);
                    int q1 = int((ql_ptr[l + 16u] >> ql_shift) & 0x0Fu) | int(((qh_ptr[l + 16u] >> qh_shift) & 3u) << 4);
                    dst[base + l] = s0 * float(q0 - 32);
                    dst[base + l + 16u] = s1 * float(q1 - 32);
                }
            }
            break;
        }
        default:
            break;
    }
    if (p.scale != 1.0f) {
        threadgroup_barrier(mem_flags::mem_device);
        for (uint i = tid; i < p.hidden_dim; i += 256u) {
            dst[i] *= p.scale;
        }
    }
}

// ============================================================================
// RMSNorm (out-of-place)
// grid: (batch, 1, 1), tg: (256, 1, 1)
// ============================================================================

kernel void rms_norm(
    device const float *x [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant RmsNormParams &p [[buffer(3)]],
    uint b [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float shared_sum[8];
    device const float *xb = x + ulong(b) * ulong(p.dim);
    device float *ob = out + ulong(b) * ulong(p.dim);

    float sum_sq = 0.0f;
    if ((p.dim & 3u) == 0u) {
        uint dim4 = p.dim >> 2;
        device const float4 *xb4 = (device const float4 *)xb;
        for (uint i = tid; i < dim4; i += 256u) {
            float4 v = xb4[i];
            sum_sq += dot(v, v);
        }
    } else {
        for (uint i = tid; i < p.dim; i += 256u) {
            float v = xb[i];
            sum_sq += v * v;
        }
    }
    sum_sq = simd_sum(sum_sq);
    if (lane == 0u) {
        shared_sum[simd_id] = sum_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        float val = (lane < 8u) ? shared_sum[lane] : 0.0f;
        float total = simd_sum(val);
        if (lane == 0u) {
            shared_sum[0] = rsqrt(total / float(p.dim) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float scale = shared_sum[0];
    if ((p.dim & 3u) == 0u) {
        uint dim4 = p.dim >> 2;
        device const float4 *xb4 = (device const float4 *)xb;
        device const float4 *wb4 = (device const float4 *)w;
        device float4 *ob4 = (device float4 *)ob;
        for (uint i = tid; i < dim4; i += 256u) {
            ob4[i] = xb4[i] * scale * wb4[i];
        }
    } else {
        for (uint i = tid; i < p.dim; i += 256u) {
            ob[i] = xb[i] * scale * w[i];
        }
    }
}

kernel void rms_norm_f16(
    device const float *x [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device half *out [[buffer(2)]],
    constant RmsNormParams &p [[buffer(3)]],
    uint b [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float shared_sum[8];
    device const float *xb = x + ulong(b) * ulong(p.dim);
    device half *ob = out + ulong(b) * ulong(p.dim);

    float sum_sq = 0.0f;
    if ((p.dim & 3u) == 0u) {
        uint dim4 = p.dim >> 2;
        device const float4 *xb4 = (device const float4 *)xb;
        for (uint i = tid; i < dim4; i += 256u) {
            float4 v = xb4[i];
            sum_sq += dot(v, v);
        }
    } else {
        for (uint i = tid; i < p.dim; i += 256u) {
            float v = xb[i];
            sum_sq += v * v;
        }
    }
    sum_sq = simd_sum(sum_sq);
    if (lane == 0u) {
        shared_sum[simd_id] = sum_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        float val = (lane < 8u) ? shared_sum[lane] : 0.0f;
        float total = simd_sum(val);
        if (lane == 0u) {
            shared_sum[0] = rsqrt(total / float(p.dim) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float scale = shared_sum[0];
    if ((p.dim & 3u) == 0u) {
        uint dim4 = p.dim >> 2;
        device const float4 *xb4 = (device const float4 *)xb;
        device const float4 *wb4 = (device const float4 *)w;
        device half4 *ob4 = (device half4 *)ob;
        for (uint i = tid; i < dim4; i += 256u) {
            ob4[i] = half4(xb4[i] * scale * wb4[i]);
        }
    } else {
        for (uint i = tid; i < p.dim; i += 256u) {
            ob[i] = half(xb[i] * scale * w[i]);
        }
    }
}

kernel void rms_norm_inplace(
    device float *x [[buffer(0)]],
    device const float *w [[buffer(1)]],
    constant RmsNormParams &p [[buffer(2)]],
    uint b [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float shared_sum[8];
    device float *xb = x + ulong(b) * ulong(p.dim);

    float sum_sq = 0.0f;
    if ((p.dim & 3u) == 0u) {
        uint dim4 = p.dim >> 2;
        device const float4 *xb4 = (device const float4 *)xb;
        for (uint i = tid; i < dim4; i += 256u) {
            float4 v = xb4[i];
            sum_sq += dot(v, v);
        }
    } else {
        for (uint i = tid; i < p.dim; i += 256u) {
            float v = xb[i];
            sum_sq += v * v;
        }
    }
    sum_sq = simd_sum(sum_sq);
    if (lane == 0u) {
        shared_sum[simd_id] = sum_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        float val = (lane < 8u) ? shared_sum[lane] : 0.0f;
        float total = simd_sum(val);
        if (lane == 0u) {
            shared_sum[0] = rsqrt(total / float(p.dim) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float scale = shared_sum[0];
    if ((p.dim & 3u) == 0u) {
        uint dim4 = p.dim >> 2;
        device float4 *xb4 = (device float4 *)xb;
        device const float4 *wb4 = (device const float4 *)w;
        for (uint i = tid; i < dim4; i += 256u) {
            xb4[i] = xb4[i] * scale * wb4[i];
        }
    } else {
        for (uint i = tid; i < p.dim; i += 256u) {
            xb[i] = xb[i] * scale * w[i];
        }
    }
}

// ============================================================================
// Fused optional per-head QK-Norm + RoPE (zero TG barriers, 1 simdgroup/head)
// grid: (n_heads, batch, 1), tg: (32, 1, 1)
// ============================================================================

kernel void rope_q(
    device float *q [[buffer(0)]],
    device const float *rope_cos [[buffer(1)]],
    device const float *rope_sin [[buffer(2)]],
    device const float *norm_w [[buffer(3)]],
    constant RopeParams &p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tg_id.x;
    uint b = tg_id.y;
    uint pos = p.start_pos + b;
    device float *head = q + (ulong(b) * ulong(p.n_heads) + ulong(h)) * ulong(p.head_dim);
    device const float *cs = rope_cos + ulong(pos) * ulong(p.rope_half);
    device const float *sn = rope_sin + ulong(pos) * ulong(p.rope_half);

    float scale = 1.0f;
    if (p.has_norm != 0u) {
        float sum_sq = 0.0f;
        for (uint i = lane; i < p.head_dim; i += 32u) {
            float v = head[i];
            sum_sq += v * v;
        }
        float total = simd_sum(sum_sq);
        scale = rsqrt(total / float(p.head_dim) + p.eps);
        for (uint i = lane; i < p.head_dim; i += 32u) {
            head[i] = head[i] * scale * norm_w[i];
        }
        simdgroup_barrier(mem_flags::mem_device);
    }

    for (uint i = lane; i < p.rope_half; i += 32u) {
        float c = cs[i];
        float s = sn[i];
        if (p.neox != 0u) {
            float x0 = head[i];
            float x1 = head[i + p.rope_half];
            head[i] = x0 * c - x1 * s;
            head[i + p.rope_half] = x0 * s + x1 * c;
        } else {
            float x0 = head[2u * i];
            float x1 = head[2u * i + 1u];
            head[2u * i] = x0 * c - x1 * s;
            head[2u * i + 1u] = x0 * s + x1 * c;
        }
    }
}

kernel void rope_k_and_kv_write(
    device const float *k [[buffer(0)]],
    device const float *v [[buffer(1)]],
    device const float *rope_cos [[buffer(2)]],
    device const float *rope_sin [[buffer(3)]],
    device half *k_cache [[buffer(4)]],
    device half *v_cache [[buffer(5)]],
    device const float *norm_w [[buffer(6)]],
    constant RopeParams &p [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tg_id.x;
    uint b = tg_id.y;
    uint pos = p.start_pos + b;
    ulong src_off = ulong(b) * ulong(p.kv_dim) + ulong(h) * ulong(p.head_dim);
    ulong dst_off = ulong(p.layer_off) + ulong(pos) * ulong(p.kv_dim) + ulong(h) * ulong(p.head_dim);
    device const float *kh = k + src_off;
    device const float *vh = v + src_off;
    device half *kc = k_cache + dst_off;
    device half *vc = v_cache + dst_off;
    device const float *cs = rope_cos + ulong(pos) * ulong(p.rope_half);
    device const float *sn = rope_sin + ulong(pos) * ulong(p.rope_half);

    float scale = 1.0f;
    if (p.has_norm != 0u) {
        float sum_sq = 0.0f;
        for (uint i = lane; i < p.head_dim; i += 32u) {
            float val = kh[i];
            sum_sq += val * val;
        }
        float total = simd_sum(sum_sq);
        scale = rsqrt(total / float(p.head_dim) + p.eps);
    }

    for (uint i = lane; i < p.rope_half; i += 32u) {
        float c = cs[i];
        float s = sn[i];
        if (p.neox != 0u) {
            uint i0 = i;
            uint i1 = i + p.rope_half;
            float x0 = (p.has_norm != 0u) ? (kh[i0] * scale * norm_w[i0]) : kh[i0];
            float x1 = (p.has_norm != 0u) ? (kh[i1] * scale * norm_w[i1]) : kh[i1];
            kc[i0] = half(x0 * c - x1 * s);
            kc[i1] = half(x0 * s + x1 * c);
        } else {
            uint i0 = 2u * i;
            uint i1 = i0 + 1u;
            float x0 = (p.has_norm != 0u) ? (kh[i0] * scale * norm_w[i0]) : kh[i0];
            float x1 = (p.has_norm != 0u) ? (kh[i1] * scale * norm_w[i1]) : kh[i1];
            kc[i0] = half(x0 * c - x1 * s);
            kc[i1] = half(x0 * s + x1 * c);
        }
    }
    // Copy any unrotated dimensions (if rope_dim < head_dim) and full V head.
    for (uint d = p.rope_half * 2u + lane; d < p.head_dim; d += 32u) {
        float x0 = (p.has_norm != 0u) ? (kh[d] * scale * norm_w[d]) : kh[d];
        kc[d] = half(x0);
    }
    for (uint d = lane; d < p.head_dim; d += 32u) {
        vc[d] = half(vh[d]);
    }
}

// ============================================================================
// Coalesced NR=2 Decode (_b1), 0-ULP Batched (B=2..17), and Fused SwiGLU MLP
// ============================================================================

#define MATMUL_EPILOGUE(OUT_PTR, BIAS_PTR, P, ROW, B_BASE, TILE_B, ACC, LANE) \
    do { \
        for (uint tb = 0u; tb < (TILE_B); ++tb) { \
            float sum = simd_sum((ACC)[tb]); \
            if ((LANE) == 0u) { \
                if ((P).has_bias != 0u) { \
                    sum += (BIAS_PTR)[(ROW)]; \
                } \
                (OUT_PTR)[ulong((B_BASE) + tb) * ulong((P).rows) + ulong((ROW))] = sum; \
            } \
        } \
    } while (0)

// Exact per-lane block helpers shared by `_b1`, batched `B=2..17`, and fused SwiGLU
// so all three paths emit identical instruction trees (0-ULP batch invariance).

static inline float dot4_exact(float4 a, float4 b) {
    return fma(a.w, b.w, fma(a.z, b.z, fma(a.y, b.y, a.x * b.x)));
}

static inline float q4_0_blk_dot(
    device const uchar *bp,
    uint iq,
    float4 xl,
    float4 xh,
    float sx,
    float acc
) {
    float d = read_f16_aligned(bp);
    device const ushort *qs = (device const ushort *)(bp + 2u);
    ushort ua = qs[iq * 2u];
    ushort ub = qs[iq * 2u + 1u];
    float4 wlo = float4(ua & 0xFu, (ua >> 8) & 0xFu, ub & 0xFu, (ub >> 8) & 0xFu);
    float4 whi = float4((ua >> 4) & 0xFu, ua >> 12, (ub >> 4) & 0xFu, ub >> 12);
    float sq = dot4_exact(wlo, xl) + dot4_exact(whi, xh);
    return fma(d, fma(-8.0f, sx, sq), acc);
}

static inline float q8_0_blk_dot(
    device const uchar *bp,
    uint iq,
    float4 x0,
    float4 x1,
    float acc
) {
    float d = read_f16_aligned(bp);
    device const ushort *qs = (device const ushort *)(bp + 2u);
    uint qoff = iq * 4u;
    ushort u0 = qs[qoff];
    ushort u1 = qs[qoff + 1u];
    ushort u2 = qs[qoff + 2u];
    ushort u3 = qs[qoff + 3u];
    float4 w0 = float4(char(u0), char(u0 >> 8), char(u1), char(u1 >> 8));
    float4 w1 = float4(char(u2), char(u2 >> 8), char(u3), char(u3 >> 8));
    float sq = dot4_exact(w0, x0) + dot4_exact(w1, x1);
    return fma(d, sq, acc);
}

static inline float q4_k_sb_dot(
    device const uchar *bp,
    uint sub,
    uint half16,
    uint c,
    uint shift,
    float4 x0,
    float4 x1,
    float4 x2,
    float4 x3,
    float sx,
    float acc
) {
    uchar2 sm = get_scale_min_k4(sub, bp + 4u);
    half2 dm = *(device const half2 *)bp;
    float ds = float(dm.x) * float(sm.x);
    float mn = float(dm.y) * float(sm.y);
    device const uint *qp = (device const uint *)(bp + 16u + c * 32u + half16 * 16u);
    uint q0 = qp[0] >> shift;
    float d0 = dot4_exact(float4(q0 & 0xFu, (q0 >> 8) & 0xFu, (q0 >> 16) & 0xFu, (q0 >> 24) & 0xFu), x0);
    uint q1 = qp[1] >> shift;
    float d1 = dot4_exact(float4(q1 & 0xFu, (q1 >> 8) & 0xFu, (q1 >> 16) & 0xFu, (q1 >> 24) & 0xFu), x1);
    uint q2 = qp[2] >> shift;
    float d2 = dot4_exact(float4(q2 & 0xFu, (q2 >> 8) & 0xFu, (q2 >> 16) & 0xFu, (q2 >> 24) & 0xFu), x2);
    uint q3 = qp[3] >> shift;
    float d3 = dot4_exact(float4(q3 & 0xFu, (q3 >> 8) & 0xFu, (q3 >> 16) & 0xFu, (q3 >> 24) & 0xFu), x3);
    float sq = ((d0 + d1) + d2) + d3;
    return fma(ds, sq, fma(-mn, sx, acc));
}

static inline float q6_k_sb_dot(
    device const uchar *bp,
    uint sub16,
    uint ql_base,
    uint ql_shift,
    uint qh_base,
    uint qh_shift,
    float4 x0,
    float4 x1,
    float4 x2,
    float4 x3,
    float sx,
    float acc
) {
    float sc = read_f16_aligned(bp + 208u) * float(char(bp[192u + sub16]));
    device const ushort *ql = (device const ushort *)(bp + ql_base);
    device const ushort *qh = (device const ushort *)(bp + 128u + qh_base);
    float d0, d1, d2, d3;
    {
        ushort l0 = ql[0], l1 = ql[1], h0 = qh[0], h1 = qh[1];
        float4 q4 = float4(
            ((uint(l0 & 0xFFu) >> ql_shift) & 0xFu) | (((uint(h0 & 0xFFu) >> qh_shift) & 3u) << 4),
            ((uint(l0 >> 8)    >> ql_shift) & 0xFu) | (((uint(h0 >> 8)    >> qh_shift) & 3u) << 4),
            ((uint(l1 & 0xFFu) >> ql_shift) & 0xFu) | (((uint(h1 & 0xFFu) >> qh_shift) & 3u) << 4),
            ((uint(l1 >> 8)    >> ql_shift) & 0xFu) | (((uint(h1 >> 8)    >> qh_shift) & 3u) << 4)
        );
        d0 = dot4_exact(q4, x0);
    }
    {
        ushort l0 = ql[2], l1 = ql[3], h0 = qh[2], h1 = qh[3];
        float4 q4 = float4(
            ((uint(l0 & 0xFFu) >> ql_shift) & 0xFu) | (((uint(h0 & 0xFFu) >> qh_shift) & 3u) << 4),
            ((uint(l0 >> 8)    >> ql_shift) & 0xFu) | (((uint(h0 >> 8)    >> qh_shift) & 3u) << 4),
            ((uint(l1 & 0xFFu) >> ql_shift) & 0xFu) | (((uint(h1 & 0xFFu) >> qh_shift) & 3u) << 4),
            ((uint(l1 >> 8)    >> ql_shift) & 0xFu) | (((uint(h1 >> 8)    >> qh_shift) & 3u) << 4)
        );
        d1 = dot4_exact(q4, x1);
    }
    {
        ushort l0 = ql[4], l1 = ql[5], h0 = qh[4], h1 = qh[5];
        float4 q4 = float4(
            ((uint(l0 & 0xFFu) >> ql_shift) & 0xFu) | (((uint(h0 & 0xFFu) >> qh_shift) & 3u) << 4),
            ((uint(l0 >> 8)    >> ql_shift) & 0xFu) | (((uint(h0 >> 8)    >> qh_shift) & 3u) << 4),
            ((uint(l1 & 0xFFu) >> ql_shift) & 0xFu) | (((uint(h1 & 0xFFu) >> qh_shift) & 3u) << 4),
            ((uint(l1 >> 8)    >> ql_shift) & 0xFu) | (((uint(h1 >> 8)    >> qh_shift) & 3u) << 4)
        );
        d2 = dot4_exact(q4, x2);
    }
    {
        ushort l0 = ql[6], l1 = ql[7], h0 = qh[6], h1 = qh[7];
        float4 q4 = float4(
            ((uint(l0 & 0xFFu) >> ql_shift) & 0xFu) | (((uint(h0 & 0xFFu) >> qh_shift) & 3u) << 4),
            ((uint(l0 >> 8)    >> ql_shift) & 0xFu) | (((uint(h0 >> 8)    >> qh_shift) & 3u) << 4),
            ((uint(l1 & 0xFFu) >> ql_shift) & 0xFu) | (((uint(h1 & 0xFFu) >> qh_shift) & 3u) << 4),
            ((uint(l1 >> 8)    >> ql_shift) & 0xFu) | (((uint(h1 >> 8)    >> qh_shift) & 3u) << 4)
        );
        d3 = dot4_exact(q4, x3);
    }
    float sq = ((d0 + d1) + d2) + d3;
    return fma(sc, fma(-32.0f, sx, sq), acc);
}

// ---------- Q4_0 (4 lanes / block) ----------

kernel void matmul_q4_0_b1(
    device const uchar *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant MatmulParams &p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row0 = tg_id.x * 8u + simd_id * 2u;
    if (row0 >= p.rows) return;
    uint row1 = row0 + 1u;
    bool has_r1 = row1 < p.rows;

    uint n_blk = p.cols / 32u;
    uint row_bytes = n_blk * 18u;
    device const uchar *wr0 = w + ulong(row0) * ulong(row_bytes);
    device const uchar *wr1 = wr0 + ulong(row_bytes);
    uint iq = lane & 3u;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint blk = lane >> 2; blk < n_blk; blk += 8u) {
        device const float4 *xp4 = (device const float4 *)(x + blk * 32u);
        float4 xl = xp4[iq];
        float4 xh = xp4[iq + 4u];
        float sx = ((xl.x + xl.y) + (xl.z + xl.w)) + ((xh.x + xh.y) + (xh.z + xh.w));
        uint boff = blk * 18u;
        acc0 = q4_0_blk_dot(wr0 + boff, iq, xl, xh, sx, acc0);
        if (has_r1) {
            acc1 = q4_0_blk_dot(wr1 + boff, iq, xl, xh, sx, acc1);
        }
    }

    float s0 = simd_sum(acc0);
    float s1 = simd_sum(acc1);
    if (lane == 0u) {
        if (p.has_bias != 0u) s0 += bias[row0];
        out[row0] = s0;
        if (has_r1) {
            if (p.has_bias != 0u) s1 += bias[row1];
            out[row1] = s1;
        }
    }
}

kernel void matmul_q4_0(
    device const uchar *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant MatmulParams &p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    // tg: (32, 8, 1) -> 8 simdgroups, NR=2 rows/sg = 16 rows/TG, threadgroup-staged X (8 KB).
    uint b_base = tg_id.y * 8u;
    if (tg_id.x * 16u >= p.rows || b_base >= p.batch) return;
    uint tile_b = min(8u, p.batch - b_base);
    uint tid = simd_id * 32u + lane;
    uint row0 = tg_id.x * 16u + simd_id * 2u;
    uint row1 = row0 + 1u;
    bool has_r0 = row0 < p.rows;
    bool has_r1 = row1 < p.rows;

    uint n_blk = p.cols / 32u;
    uint cols4 = p.cols >> 2;
    uint row_bytes = n_blk * 18u;
    uint iq = lane & 3u;
    uint blk_in_tile = lane >> 2;
    uint sh_blk_off = blk_in_tile * 8u;
    device const uchar *wr0 = w + ulong(row0) * ulong(row_bytes);
    device const uchar *wr1 = wr0 + ulong(row_bytes);

    threadgroup float4 sh_x[8 * 64];
    float acc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    uint total_x4 = tile_b * 64u;
    for (uint blk_base = 0u; blk_base < n_blk; blk_base += 8u) {
        uint k4_base = blk_base * 8u;
        for (uint idx = tid; idx < total_x4; idx += 256u) {
            uint tb = idx >> 6;
            uint k4 = k4_base + (idx & 63u);
            sh_x[idx] = (k4 < cols4)
                ? *((device const float4 *)(x + ulong(b_base + tb) * ulong(p.cols) + (k4 << 2)))
                : float4(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint blk = blk_base + blk_in_tile;
        if (blk < n_blk) {
            uint boff = blk * 18u;
            if (has_r0) {
                device const uchar *bp = wr0 + boff;
                float d = read_f16_aligned(bp);
                device const ushort *qs = (device const ushort *)(bp + 2u);
                ushort ua = qs[iq * 2u];
                ushort ub = qs[iq * 2u + 1u];
                half4 wlo = half4(ua & 0xFu, (ua >> 8) & 0xFu, ub & 0xFu, (ub >> 8) & 0xFu);
                half4 whi = half4((ua >> 4) & 0xFu, ua >> 12, (ub >> 4) & 0xFu, ub >> 12);
                for (uint tb = 0u; tb < tile_b; ++tb) {
                    threadgroup const float4 *xp4 = sh_x + tb * 64u + sh_blk_off;
                    float4 xl = xp4[iq];
                    float4 xh = xp4[iq + 4u];
                    float sx = ((xl.x + xl.y) + (xl.z + xl.w)) + ((xh.x + xh.y) + (xh.z + xh.w));
                    float sq = dot4_exact(float4(wlo), xl) + dot4_exact(float4(whi), xh);
                    acc0[tb] = fma(d, fma(-8.0f, sx, sq), acc0[tb]);
                }
            }
            if (has_r1) {
                device const uchar *bp = wr1 + boff;
                float d = read_f16_aligned(bp);
                device const ushort *qs = (device const ushort *)(bp + 2u);
                ushort ua = qs[iq * 2u];
                ushort ub = qs[iq * 2u + 1u];
                half4 wlo = half4(ua & 0xFu, (ua >> 8) & 0xFu, ub & 0xFu, (ub >> 8) & 0xFu);
                half4 whi = half4((ua >> 4) & 0xFu, ua >> 12, (ub >> 4) & 0xFu, ub >> 12);
                for (uint tb = 0u; tb < tile_b; ++tb) {
                    threadgroup const float4 *xp4 = sh_x + tb * 64u + sh_blk_off;
                    float4 xl = xp4[iq];
                    float4 xh = xp4[iq + 4u];
                    float sx = ((xl.x + xl.y) + (xl.z + xl.w)) + ((xh.x + xh.y) + (xh.z + xh.w));
                    float sq = dot4_exact(float4(wlo), xl) + dot4_exact(float4(whi), xh);
                    acc1[tb] = fma(d, fma(-8.0f, sx, sq), acc1[tb]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (has_r0) {
        MATMUL_EPILOGUE(out, bias, p, row0, b_base, tile_b, acc0, lane);
    }
    if (has_r1) {
        MATMUL_EPILOGUE(out, bias, p, row1, b_base, tile_b, acc1, lane);
    }
}

kernel void matmul_swiglu_q4_0_b1(
    device const uchar *w_gate [[buffer(0)]],
    device const uchar *w_up [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant MatmulParams &p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row0 = tg_id.x * 8u + simd_id * 2u;
    if (row0 >= p.rows) return;
    uint row1 = row0 + 1u;
    bool has_r1 = row1 < p.rows;

    uint n_blk = p.cols / 32u;
    uint row_bytes = n_blk * 18u;
    device const uchar *gr0 = w_gate + ulong(row0) * ulong(row_bytes);
    device const uchar *ur0 = w_up + ulong(row0) * ulong(row_bytes);
    uint iq = lane & 3u;

    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
    for (uint blk = lane >> 2; blk < n_blk; blk += 8u) {
        device const float4 *xp4 = (device const float4 *)(x + blk * 32u);
        float4 xl = xp4[iq];
        float4 xh = xp4[iq + 4u];
        float sx = ((xl.x + xl.y) + (xl.z + xl.w)) + ((xh.x + xh.y) + (xh.z + xh.w));
        uint boff = blk * 18u;
        g0 = q4_0_blk_dot(gr0 + boff, iq, xl, xh, sx, g0);
        u0 = q4_0_blk_dot(ur0 + boff, iq, xl, xh, sx, u0);
        if (has_r1) {
            g1 = q4_0_blk_dot(gr0 + ulong(row_bytes) + boff, iq, xl, xh, sx, g1);
            u1 = q4_0_blk_dot(ur0 + ulong(row_bytes) + boff, iq, xl, xh, sx, u1);
        }
    }

    float sg0 = simd_sum(g0), su0 = simd_sum(u0);
    float sg1 = simd_sum(g1), su1 = simd_sum(u1);
    if (lane == 0u) {
        out[row0] = (sg0 / (1.0f + exp(-sg0))) * su0;
        if (has_r1) {
            out[row1] = (sg1 / (1.0f + exp(-sg1))) * su1;
        }
    }
}

// ---------- Q8_0 (4 lanes / block) ----------

kernel void matmul_q8_0_b1(
    device const uchar *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant MatmulParams &p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row0 = tg_id.x * 8u + simd_id * 2u;
    if (row0 >= p.rows) return;
    uint row1 = row0 + 1u;
    bool has_r1 = row1 < p.rows;

    uint n_blk = p.cols / 32u;
    uint row_bytes = n_blk * 34u;
    device const uchar *wr0 = w + ulong(row0) * ulong(row_bytes);
    device const uchar *wr1 = wr0 + ulong(row_bytes);
    uint iq = lane & 3u;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint blk = lane >> 2; blk < n_blk; blk += 8u) {
        device const float4 *xp4 = (device const float4 *)(x + blk * 32u);
        float4 x0 = xp4[iq * 2u];
        float4 x1 = xp4[iq * 2u + 1u];
        uint boff = blk * 34u;
        acc0 = q8_0_blk_dot(wr0 + boff, iq, x0, x1, acc0);
        if (has_r1) {
            acc1 = q8_0_blk_dot(wr1 + boff, iq, x0, x1, acc1);
        }
    }

    float s0 = simd_sum(acc0);
    float s1 = simd_sum(acc1);
    if (lane == 0u) {
        if (p.has_bias != 0u) s0 += bias[row0];
        out[row0] = s0;
        if (has_r1) {
            if (p.has_bias != 0u) s1 += bias[row1];
            out[row1] = s1;
        }
    }
}

kernel void matmul_q8_0(
    device const uchar *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant MatmulParams &p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    // tg: (32, 8, 1) -> 8 simdgroups, NR=2 rows/sg = 16 rows/TG, threadgroup-staged X (8 KB).
    uint b_base = tg_id.y * 8u;
    if (tg_id.x * 16u >= p.rows || b_base >= p.batch) return;
    uint tile_b = min(8u, p.batch - b_base);
    uint tid = simd_id * 32u + lane;
    uint row0 = tg_id.x * 16u + simd_id * 2u;
    uint row1 = row0 + 1u;
    bool has_r0 = row0 < p.rows;
    bool has_r1 = row1 < p.rows;

    uint n_blk = p.cols / 32u;
    uint cols4 = p.cols >> 2;
    uint row_bytes = n_blk * 34u;
    uint iq = lane & 3u;
    uint blk_in_tile = lane >> 2;
    uint sh_blk_off = blk_in_tile * 8u;
    device const uchar *wr0 = w + ulong(row0) * ulong(row_bytes);
    device const uchar *wr1 = wr0 + ulong(row_bytes);

    threadgroup float4 sh_x[8 * 64];
    float acc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    uint total_x4 = tile_b * 64u;
    for (uint blk_base = 0u; blk_base < n_blk; blk_base += 8u) {
        uint k4_base = blk_base * 8u;
        for (uint idx = tid; idx < total_x4; idx += 256u) {
            uint tb = idx >> 6;
            uint k4 = k4_base + (idx & 63u);
            sh_x[idx] = (k4 < cols4)
                ? *((device const float4 *)(x + ulong(b_base + tb) * ulong(p.cols) + (k4 << 2)))
                : float4(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint blk = blk_base + blk_in_tile;
        if (blk < n_blk) {
            uint boff = blk * 34u;
            uint qoff = iq * 4u;
            if (has_r0) {
                device const uchar *bp = wr0 + boff;
                float d = read_f16_aligned(bp);
                device const ushort *qs = (device const ushort *)(bp + 2u);
                ushort u0 = qs[qoff];
                ushort u1 = qs[qoff + 1u];
                ushort u2 = qs[qoff + 2u];
                ushort u3 = qs[qoff + 3u];
                half4 w0 = half4(char(u0), char(u0 >> 8), char(u1), char(u1 >> 8));
                half4 w1 = half4(char(u2), char(u2 >> 8), char(u3), char(u3 >> 8));
                for (uint tb = 0u; tb < tile_b; ++tb) {
                    threadgroup const float4 *xp4 = sh_x + tb * 64u + sh_blk_off;
                    float sq = dot4_exact(float4(w0), xp4[iq * 2u]) + dot4_exact(float4(w1), xp4[iq * 2u + 1u]);
                    acc0[tb] = fma(d, sq, acc0[tb]);
                }
            }
            if (has_r1) {
                device const uchar *bp = wr1 + boff;
                float d = read_f16_aligned(bp);
                device const ushort *qs = (device const ushort *)(bp + 2u);
                ushort u0 = qs[qoff];
                ushort u1 = qs[qoff + 1u];
                ushort u2 = qs[qoff + 2u];
                ushort u3 = qs[qoff + 3u];
                half4 w0 = half4(char(u0), char(u0 >> 8), char(u1), char(u1 >> 8));
                half4 w1 = half4(char(u2), char(u2 >> 8), char(u3), char(u3 >> 8));
                for (uint tb = 0u; tb < tile_b; ++tb) {
                    threadgroup const float4 *xp4 = sh_x + tb * 64u + sh_blk_off;
                    float sq = dot4_exact(float4(w0), xp4[iq * 2u]) + dot4_exact(float4(w1), xp4[iq * 2u + 1u]);
                    acc1[tb] = fma(d, sq, acc1[tb]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (has_r0) {
        MATMUL_EPILOGUE(out, bias, p, row0, b_base, tile_b, acc0, lane);
    }
    if (has_r1) {
        MATMUL_EPILOGUE(out, bias, p, row1, b_base, tile_b, acc1, lane);
    }
}

kernel void matmul_swiglu_q8_0_b1(
    device const uchar *w_gate [[buffer(0)]],
    device const uchar *w_up [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant MatmulParams &p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row0 = tg_id.x * 8u + simd_id * 2u;
    if (row0 >= p.rows) return;
    uint row1 = row0 + 1u;
    bool has_r1 = row1 < p.rows;

    uint n_blk = p.cols / 32u;
    uint row_bytes = n_blk * 34u;
    device const uchar *gr0 = w_gate + ulong(row0) * ulong(row_bytes);
    device const uchar *ur0 = w_up + ulong(row0) * ulong(row_bytes);
    uint iq = lane & 3u;

    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
    for (uint blk = lane >> 2; blk < n_blk; blk += 8u) {
        device const float4 *xp4 = (device const float4 *)(x + blk * 32u);
        float4 x0 = xp4[iq * 2u];
        float4 x1 = xp4[iq * 2u + 1u];
        uint boff = blk * 34u;
        g0 = q8_0_blk_dot(gr0 + boff, iq, x0, x1, g0);
        u0 = q8_0_blk_dot(ur0 + boff, iq, x0, x1, u0);
        if (has_r1) {
            g1 = q8_0_blk_dot(gr0 + ulong(row_bytes) + boff, iq, x0, x1, g1);
            u1 = q8_0_blk_dot(ur0 + ulong(row_bytes) + boff, iq, x0, x1, u1);
        }
    }

    float sg0 = simd_sum(g0), su0 = simd_sum(u0);
    float sg1 = simd_sum(g1), su1 = simd_sum(u1);
    if (lane == 0u) {
        out[row0] = (sg0 / (1.0f + exp(-sg0))) * su0;
        if (has_r1) {
            out[row1] = (sg1 / (1.0f + exp(-sg1))) * su1;
        }
    }
}

// ---------- Q5_0 ----------

kernel void matmul_q5_0(
    device const uchar *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant MatmulParams &p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tg_id.x * 4u + simd_id;
    uint b_base = tg_id.y * 8u;
    if (row >= p.rows || b_base >= p.batch) return;
    uint tile_b = min(8u, p.batch - b_base);

    uint n_blk = p.cols / 32u;
    device const uchar *w_row = w + ulong(row) * ulong(n_blk * 22u);

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint blk = lane; blk < n_blk; blk += 32u) {
        device const uchar *bp = w_row + blk * 22u;
        float d = read_f16_le(bp);
        uint qh = read_u32_le(bp + 2u);
        float wv[32];
        for (uint j = 0u; j < 16u; ++j) {
            uchar q = bp[6u + j];
            uint xh0 = ((qh >> j) << 4) & 0x10u;
            uint xh1 = (qh >> (j + 12u)) & 0x10u;
            wv[j] = d * float(int(uint(q & 0x0Fu) | xh0) - 16);
            wv[j + 16u] = d * float(int(uint(q >> 4) | xh1) - 16);
        }
        uint x_off = blk * 32u;
        for (uint tb = 0u; tb < tile_b; ++tb) {
            device const float *xp = x + ulong(b_base + tb) * ulong(p.cols) + x_off;
            float s = 0.0f;
            for (uint j = 0u; j < 32u; ++j) {
                s = fma(wv[j], xp[j], s);
            }
            acc[tb] += s;
        }
    }
    MATMUL_EPILOGUE(out, bias, p, row, b_base, tile_b, acc, lane);
}

// ---------- Q4_K (16 lanes / super-block) ----------

kernel void matmul_q4_k_b1(
    device const uchar *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant MatmulParams &p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row0 = tg_id.x * 8u + simd_id * 2u;
    if (row0 >= p.rows) return;
    uint row1 = row0 + 1u;
    bool has_r1 = row1 < p.rows;

    uint n_sb = p.cols / 256u;
    uint row_bytes = n_sb * 144u;
    uint sub16 = lane & 15u;
    uint sub = sub16 >> 1;
    uint half16 = sub16 & 1u;
    uint c = sub >> 1;
    uint shift = (sub & 1u) * 4u;
    device const uchar *wr0 = w + ulong(row0) * ulong(row_bytes);
    device const uchar *wr1 = wr0 + ulong(row_bytes);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint sb = lane >> 4; sb < n_sb; sb += 2u) {
        device const float4 *xp4 = (device const float4 *)(x + sb * 256u + sub16 * 16u);
        float4 x0 = xp4[0], x1 = xp4[1], x2 = xp4[2], x3 = xp4[3];
        float sx = ((x0.x + x0.y) + (x0.z + x0.w))
                 + ((x1.x + x1.y) + (x1.z + x1.w))
                 + ((x2.x + x2.y) + (x2.z + x2.w))
                 + ((x3.x + x3.y) + (x3.z + x3.w));
        uint sboff = sb * 144u;
        acc0 = q4_k_sb_dot(wr0 + sboff, sub, half16, c, shift, x0, x1, x2, x3, sx, acc0);
        if (has_r1) {
            acc1 = q4_k_sb_dot(wr1 + sboff, sub, half16, c, shift, x0, x1, x2, x3, sx, acc1);
        }
    }

    float s0 = simd_sum(acc0);
    float s1 = simd_sum(acc1);
    if (lane == 0u) {
        if (p.has_bias != 0u) s0 += bias[row0];
        out[row0] = s0;
        if (has_r1) {
            if (p.has_bias != 0u) s1 += bias[row1];
            out[row1] = s1;
        }
    }
}

kernel void matmul_q4_k(
    device const uchar *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant MatmulParams &p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    // tg: (32, 8, 1) -> 8 simdgroups, NR=2 rows/sg = 16 rows/TG, threadgroup-staged X (16 KB).
    uint b_base = tg_id.y * 8u;
    if (tg_id.x * 16u >= p.rows || b_base >= p.batch) return;
    uint tile_b = min(8u, p.batch - b_base);
    uint tid = simd_id * 32u + lane;
    uint row0 = tg_id.x * 16u + simd_id * 2u;
    uint row1 = row0 + 1u;
    bool has_r0 = row0 < p.rows;
    bool has_r1 = row1 < p.rows;

    uint n_sb = p.cols / 256u;
    uint cols4 = p.cols >> 2;
    uint row_bytes = n_sb * 144u;
    uint sub16 = lane & 15u;
    uint sub = sub16 >> 1;
    uint half16 = sub16 & 1u;
    uint c = sub >> 1;
    uint shift = (sub & 1u) * 4u;
    uint sb_in_tile = lane >> 4;
    uint sh_lane_off = sb_in_tile * 64u + sub16 * 4u;
    device const uchar *wr0 = w + ulong(row0) * ulong(row_bytes);
    device const uchar *wr1 = wr0 + ulong(row_bytes);

    threadgroup float4 sh_x[8 * 128];
    float acc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    uint total_x4 = tile_b * 128u;
    for (uint sb_base = 0u; sb_base < n_sb; sb_base += 2u) {
        uint k4_base = sb_base * 64u;
        for (uint idx = tid; idx < total_x4; idx += 256u) {
            uint tb = idx >> 7;
            uint k4 = k4_base + (idx & 127u);
            sh_x[idx] = (k4 < cols4)
                ? *((device const float4 *)(x + ulong(b_base + tb) * ulong(p.cols) + (k4 << 2)))
                : float4(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint sb = sb_base + sb_in_tile;
        if (sb < n_sb) {
            uint sboff = sb * 144u;
            if (has_r0) {
                device const uchar *bp = wr0 + sboff;
                uchar2 sm = get_scale_min_k4(sub, bp + 4u);
                half2 dm = *(device const half2 *)bp;
                float ds = float(dm.x) * float(sm.x);
                float mn = float(dm.y) * float(sm.y);
                device const uint *qp = (device const uint *)(bp + 16u + c * 32u + half16 * 16u);
                half4 wv[4];
                for (uint g = 0u; g < 4u; ++g) {
                    uint q = qp[g] >> shift;
                    wv[g] = half4(q & 0xFu, (q >> 8) & 0xFu, (q >> 16) & 0xFu, (q >> 24) & 0xFu);
                }
                for (uint tb = 0u; tb < tile_b; ++tb) {
                    threadgroup const float4 *xp4 = sh_x + tb * 128u + sh_lane_off;
                    float4 x0 = xp4[0], x1 = xp4[1], x2 = xp4[2], x3 = xp4[3];
                    float sx = ((x0.x + x0.y) + (x0.z + x0.w))
                             + ((x1.x + x1.y) + (x1.z + x1.w))
                             + ((x2.x + x2.y) + (x2.z + x2.w))
                             + ((x3.x + x3.y) + (x3.z + x3.w));
                    float d0 = dot4_exact(float4(wv[0]), x0);
                    float d1 = dot4_exact(float4(wv[1]), x1);
                    float d2 = dot4_exact(float4(wv[2]), x2);
                    float d3 = dot4_exact(float4(wv[3]), x3);
                    float sq = ((d0 + d1) + d2) + d3;
                    acc0[tb] = fma(ds, sq, fma(-mn, sx, acc0[tb]));
                }
            }
            if (has_r1) {
                device const uchar *bp = wr1 + sboff;
                uchar2 sm = get_scale_min_k4(sub, bp + 4u);
                half2 dm = *(device const half2 *)bp;
                float ds = float(dm.x) * float(sm.x);
                float mn = float(dm.y) * float(sm.y);
                device const uint *qp = (device const uint *)(bp + 16u + c * 32u + half16 * 16u);
                half4 wv[4];
                for (uint g = 0u; g < 4u; ++g) {
                    uint q = qp[g] >> shift;
                    wv[g] = half4(q & 0xFu, (q >> 8) & 0xFu, (q >> 16) & 0xFu, (q >> 24) & 0xFu);
                }
                for (uint tb = 0u; tb < tile_b; ++tb) {
                    threadgroup const float4 *xp4 = sh_x + tb * 128u + sh_lane_off;
                    float4 x0 = xp4[0], x1 = xp4[1], x2 = xp4[2], x3 = xp4[3];
                    float sx = ((x0.x + x0.y) + (x0.z + x0.w))
                             + ((x1.x + x1.y) + (x1.z + x1.w))
                             + ((x2.x + x2.y) + (x2.z + x2.w))
                             + ((x3.x + x3.y) + (x3.z + x3.w));
                    float d0 = dot4_exact(float4(wv[0]), x0);
                    float d1 = dot4_exact(float4(wv[1]), x1);
                    float d2 = dot4_exact(float4(wv[2]), x2);
                    float d3 = dot4_exact(float4(wv[3]), x3);
                    float sq = ((d0 + d1) + d2) + d3;
                    acc1[tb] = fma(ds, sq, fma(-mn, sx, acc1[tb]));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (has_r0) {
        MATMUL_EPILOGUE(out, bias, p, row0, b_base, tile_b, acc0, lane);
    }
    if (has_r1) {
        MATMUL_EPILOGUE(out, bias, p, row1, b_base, tile_b, acc1, lane);
    }
}

kernel void matmul_swiglu_q4_k_b1(
    device const uchar *w_gate [[buffer(0)]],
    device const uchar *w_up [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant MatmulParams &p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row0 = tg_id.x * 8u + simd_id * 2u;
    if (row0 >= p.rows) return;
    uint row1 = row0 + 1u;
    bool has_r1 = row1 < p.rows;

    uint n_sb = p.cols / 256u;
    uint row_bytes = n_sb * 144u;
    uint sub16 = lane & 15u;
    uint sub = sub16 >> 1;
    uint half16 = sub16 & 1u;
    uint c = sub >> 1;
    uint shift = (sub & 1u) * 4u;
    device const uchar *gr0 = w_gate + ulong(row0) * ulong(row_bytes);
    device const uchar *ur0 = w_up + ulong(row0) * ulong(row_bytes);

    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
    for (uint sb = lane >> 4; sb < n_sb; sb += 2u) {
        device const float4 *xp4 = (device const float4 *)(x + sb * 256u + sub16 * 16u);
        float4 x0 = xp4[0], x1 = xp4[1], x2 = xp4[2], x3 = xp4[3];
        float sx = ((x0.x + x0.y) + (x0.z + x0.w))
                 + ((x1.x + x1.y) + (x1.z + x1.w))
                 + ((x2.x + x2.y) + (x2.z + x2.w))
                 + ((x3.x + x3.y) + (x3.z + x3.w));
        uint sboff = sb * 144u;
        g0 = q4_k_sb_dot(gr0 + sboff, sub, half16, c, shift, x0, x1, x2, x3, sx, g0);
        u0 = q4_k_sb_dot(ur0 + sboff, sub, half16, c, shift, x0, x1, x2, x3, sx, u0);
        if (has_r1) {
            g1 = q4_k_sb_dot(gr0 + ulong(row_bytes) + sboff, sub, half16, c, shift, x0, x1, x2, x3, sx, g1);
            u1 = q4_k_sb_dot(ur0 + ulong(row_bytes) + sboff, sub, half16, c, shift, x0, x1, x2, x3, sx, u1);
        }
    }

    float sg0 = simd_sum(g0), su0 = simd_sum(u0);
    float sg1 = simd_sum(g1), su1 = simd_sum(u1);
    if (lane == 0u) {
        out[row0] = (sg0 / (1.0f + exp(-sg0))) * su0;
        if (has_r1) {
            out[row1] = (sg1 / (1.0f + exp(-sg1))) * su1;
        }
    }
}

// ---------- Q5_K ----------

kernel void matmul_q5_k(
    device const uchar *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant MatmulParams &p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tg_id.x * 4u + simd_id;
    uint b_base = tg_id.y * 8u;
    if (row >= p.rows || b_base >= p.batch) return;
    uint tile_b = min(8u, p.batch - b_base);

    uint n_sb = p.cols / 256u;
    uint sub = lane & 7u;
    uint c = sub >> 1;
    uint hi = sub & 1u;
    uchar u_mask = uchar(1u << sub);
    device const uchar *w_row = w + ulong(row) * ulong(n_sb * 176u);

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint sb = lane >> 3; sb < n_sb; sb += 4u) {
        device const uchar *bp = w_row + sb * 176u;
        float d = read_f16_le(bp);
        float dmin = read_f16_le(bp + 2u);
        uchar2 sm = get_scale_min_k4(sub, bp + 4u);
        float ds = d * float(sm.x);
        float mn = dmin * float(sm.y);
        device const uchar *qh = bp + 16u;
        device const uchar *q_ptr = bp + 48u + c * 32u;

        float wv[32];
        for (uint l = 0u; l < 32u; ++l) {
            uchar qv = hi ? (q_ptr[l] >> 4) : (q_ptr[l] & 0x0Fu);
            if (qh[l] & u_mask) qv += 16u;
            wv[l] = ds * float(qv) - mn;
        }
        uint x_off = sb * 256u + sub * 32u;
        for (uint tb = 0u; tb < tile_b; ++tb) {
            device const float *xp = x + ulong(b_base + tb) * ulong(p.cols) + x_off;
            float s = 0.0f;
            for (uint l = 0u; l < 32u; ++l) {
                s = fma(wv[l], xp[l], s);
            }
            acc[tb] += s;
        }
    }
    MATMUL_EPILOGUE(out, bias, p, row, b_base, tile_b, acc, lane);
}

// ---------- Q6_K (16 lanes / super-block, 2-byte aligned ushort loads) ----------

kernel void matmul_q6_k_b1(
    device const uchar *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant MatmulParams &p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row0 = tg_id.x * 8u + simd_id * 2u;
    if (row0 >= p.rows) return;
    uint row1 = row0 + 1u;
    bool has_r1 = row1 < p.rows;

    uint n_sb = p.cols / 256u;
    uint row_bytes = n_sb * 210u;
    uint sub16 = lane & 15u;
    uint h = sub16 >> 3;
    uint qg = (sub16 >> 1) & 3u;
    uint half16 = sub16 & 1u;
    uint ql_base = h * 64u + (qg & 1u) * 32u + half16 * 16u;
    uint ql_shift = (qg >= 2u) ? 4u : 0u;
    uint qh_base = h * 32u + half16 * 16u;
    uint qh_shift = qg * 2u;
    device const uchar *wr0 = w + ulong(row0) * ulong(row_bytes);
    device const uchar *wr1 = wr0 + ulong(row_bytes);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint sb = lane >> 4; sb < n_sb; sb += 2u) {
        device const float4 *xp4 = (device const float4 *)(x + sb * 256u + sub16 * 16u);
        float4 x0 = xp4[0], x1 = xp4[1], x2 = xp4[2], x3 = xp4[3];
        float sx = ((x0.x + x0.y) + (x0.z + x0.w))
                 + ((x1.x + x1.y) + (x1.z + x1.w))
                 + ((x2.x + x2.y) + (x2.z + x2.w))
                 + ((x3.x + x3.y) + (x3.z + x3.w));
        uint sboff = sb * 210u;
        acc0 = q6_k_sb_dot(wr0 + sboff, sub16, ql_base, ql_shift, qh_base, qh_shift, x0, x1, x2, x3, sx, acc0);
        if (has_r1) {
            acc1 = q6_k_sb_dot(wr1 + sboff, sub16, ql_base, ql_shift, qh_base, qh_shift, x0, x1, x2, x3, sx, acc1);
        }
    }

    float s0 = simd_sum(acc0);
    float s1 = simd_sum(acc1);
    if (lane == 0u) {
        if (p.has_bias != 0u) s0 += bias[row0];
        out[row0] = s0;
        if (has_r1) {
            if (p.has_bias != 0u) s1 += bias[row1];
            out[row1] = s1;
        }
    }
}

kernel void matmul_q6_k(
    device const uchar *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant MatmulParams &p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    // tg: (32, 8, 1) -> 8 simdgroups, NR=2 rows/sg = 16 rows/TG, threadgroup-staged X (16 KB).
    uint b_base = tg_id.y * 8u;
    if (tg_id.x * 16u >= p.rows || b_base >= p.batch) return;
    uint tile_b = min(8u, p.batch - b_base);
    uint tid = simd_id * 32u + lane;
    uint row0 = tg_id.x * 16u + simd_id * 2u;
    uint row1 = row0 + 1u;
    bool has_r0 = row0 < p.rows;
    bool has_r1 = row1 < p.rows;

    uint n_sb = p.cols / 256u;
    uint cols4 = p.cols >> 2;
    uint row_bytes = n_sb * 210u;
    uint sub16 = lane & 15u;
    uint h = sub16 >> 3;
    uint qg = (sub16 >> 1) & 3u;
    uint half16 = sub16 & 1u;
    uint ql_base = h * 64u + (qg & 1u) * 32u + half16 * 16u;
    uint ql_shift = (qg >= 2u) ? 4u : 0u;
    uint qh_base = h * 32u + half16 * 16u;
    uint qh_shift = qg * 2u;
    uint sb_in_tile = lane >> 4;
    uint sh_lane_off = sb_in_tile * 64u + sub16 * 4u;
    device const uchar *wr0 = w + ulong(row0) * ulong(row_bytes);
    device const uchar *wr1 = wr0 + ulong(row_bytes);

    threadgroup float4 sh_x[8 * 128];
    float acc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    uint total_x4 = tile_b * 128u;
    for (uint sb_base = 0u; sb_base < n_sb; sb_base += 2u) {
        uint k4_base = sb_base * 64u;
        for (uint idx = tid; idx < total_x4; idx += 256u) {
            uint tb = idx >> 7;
            uint k4 = k4_base + (idx & 127u);
            sh_x[idx] = (k4 < cols4)
                ? *((device const float4 *)(x + ulong(b_base + tb) * ulong(p.cols) + (k4 << 2)))
                : float4(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint sb = sb_base + sb_in_tile;
        if (sb < n_sb) {
            uint sboff = sb * 210u;
            if (has_r0) {
                device const uchar *bp = wr0 + sboff;
                float sc = read_f16_aligned(bp + 208u) * float(char(bp[192u + sub16]));
                device const ushort *ql = (device const ushort *)(bp + ql_base);
                device const ushort *qh = (device const ushort *)(bp + 128u + qh_base);
                half4 wv[4];
                for (uint g = 0u; g < 4u; ++g) {
                    uint idx = g * 2u;
                    ushort l0 = ql[idx], l1 = ql[idx + 1u], h0 = qh[idx], h1 = qh[idx + 1u];
                    wv[g] = half4(
                        ((uint(l0 & 0xFFu) >> ql_shift) & 0xFu) | (((uint(h0 & 0xFFu) >> qh_shift) & 3u) << 4),
                        ((uint(l0 >> 8)    >> ql_shift) & 0xFu) | (((uint(h0 >> 8)    >> qh_shift) & 3u) << 4),
                        ((uint(l1 & 0xFFu) >> ql_shift) & 0xFu) | (((uint(h1 & 0xFFu) >> qh_shift) & 3u) << 4),
                        ((uint(l1 >> 8)    >> ql_shift) & 0xFu) | (((uint(h1 >> 8)    >> qh_shift) & 3u) << 4)
                    );
                }
                for (uint tb = 0u; tb < tile_b; ++tb) {
                    threadgroup const float4 *xp4 = sh_x + tb * 128u + sh_lane_off;
                    float4 x0 = xp4[0], x1 = xp4[1], x2 = xp4[2], x3 = xp4[3];
                    float sx = ((x0.x + x0.y) + (x0.z + x0.w))
                             + ((x1.x + x1.y) + (x1.z + x1.w))
                             + ((x2.x + x2.y) + (x2.z + x2.w))
                             + ((x3.x + x3.y) + (x3.z + x3.w));
                    float d0 = dot4_exact(float4(wv[0]), x0);
                    float d1 = dot4_exact(float4(wv[1]), x1);
                    float d2 = dot4_exact(float4(wv[2]), x2);
                    float d3 = dot4_exact(float4(wv[3]), x3);
                    float sq = ((d0 + d1) + d2) + d3;
                    acc0[tb] = fma(sc, fma(-32.0f, sx, sq), acc0[tb]);
                }
            }
            if (has_r1) {
                device const uchar *bp = wr1 + sboff;
                float sc = read_f16_aligned(bp + 208u) * float(char(bp[192u + sub16]));
                device const ushort *ql = (device const ushort *)(bp + ql_base);
                device const ushort *qh = (device const ushort *)(bp + 128u + qh_base);
                half4 wv[4];
                for (uint g = 0u; g < 4u; ++g) {
                    uint idx = g * 2u;
                    ushort l0 = ql[idx], l1 = ql[idx + 1u], h0 = qh[idx], h1 = qh[idx + 1u];
                    wv[g] = half4(
                        ((uint(l0 & 0xFFu) >> ql_shift) & 0xFu) | (((uint(h0 & 0xFFu) >> qh_shift) & 3u) << 4),
                        ((uint(l0 >> 8)    >> ql_shift) & 0xFu) | (((uint(h0 >> 8)    >> qh_shift) & 3u) << 4),
                        ((uint(l1 & 0xFFu) >> ql_shift) & 0xFu) | (((uint(h1 & 0xFFu) >> qh_shift) & 3u) << 4),
                        ((uint(l1 >> 8)    >> ql_shift) & 0xFu) | (((uint(h1 >> 8)    >> qh_shift) & 3u) << 4)
                    );
                }
                for (uint tb = 0u; tb < tile_b; ++tb) {
                    threadgroup const float4 *xp4 = sh_x + tb * 128u + sh_lane_off;
                    float4 x0 = xp4[0], x1 = xp4[1], x2 = xp4[2], x3 = xp4[3];
                    float sx = ((x0.x + x0.y) + (x0.z + x0.w))
                             + ((x1.x + x1.y) + (x1.z + x1.w))
                             + ((x2.x + x2.y) + (x2.z + x2.w))
                             + ((x3.x + x3.y) + (x3.z + x3.w));
                    float d0 = dot4_exact(float4(wv[0]), x0);
                    float d1 = dot4_exact(float4(wv[1]), x1);
                    float d2 = dot4_exact(float4(wv[2]), x2);
                    float d3 = dot4_exact(float4(wv[3]), x3);
                    float sq = ((d0 + d1) + d2) + d3;
                    acc1[tb] = fma(sc, fma(-32.0f, sx, sq), acc1[tb]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (has_r0) {
        MATMUL_EPILOGUE(out, bias, p, row0, b_base, tile_b, acc0, lane);
    }
    if (has_r1) {
        MATMUL_EPILOGUE(out, bias, p, row1, b_base, tile_b, acc1, lane);
    }
}

kernel void matmul_swiglu_q6_k_b1(
    device const uchar *w_gate [[buffer(0)]],
    device const uchar *w_up [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant MatmulParams &p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row0 = tg_id.x * 8u + simd_id * 2u;
    if (row0 >= p.rows) return;
    uint row1 = row0 + 1u;
    bool has_r1 = row1 < p.rows;

    uint n_sb = p.cols / 256u;
    uint row_bytes = n_sb * 210u;
    uint sub16 = lane & 15u;
    uint h = sub16 >> 3;
    uint qg = (sub16 >> 1) & 3u;
    uint half16 = sub16 & 1u;
    uint ql_base = h * 64u + (qg & 1u) * 32u + half16 * 16u;
    uint ql_shift = (qg >= 2u) ? 4u : 0u;
    uint qh_base = h * 32u + half16 * 16u;
    uint qh_shift = qg * 2u;
    device const uchar *gr0 = w_gate + ulong(row0) * ulong(row_bytes);
    device const uchar *ur0 = w_up + ulong(row0) * ulong(row_bytes);

    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
    for (uint sb = lane >> 4; sb < n_sb; sb += 2u) {
        device const float4 *xp4 = (device const float4 *)(x + sb * 256u + sub16 * 16u);
        float4 x0 = xp4[0], x1 = xp4[1], x2 = xp4[2], x3 = xp4[3];
        float sx = ((x0.x + x0.y) + (x0.z + x0.w))
                 + ((x1.x + x1.y) + (x1.z + x1.w))
                 + ((x2.x + x2.y) + (x2.z + x2.w))
                 + ((x3.x + x3.y) + (x3.z + x3.w));
        uint sboff = sb * 210u;
        g0 = q6_k_sb_dot(gr0 + sboff, sub16, ql_base, ql_shift, qh_base, qh_shift, x0, x1, x2, x3, sx, g0);
        u0 = q6_k_sb_dot(ur0 + sboff, sub16, ql_base, ql_shift, qh_base, qh_shift, x0, x1, x2, x3, sx, u0);
        if (has_r1) {
            g1 = q6_k_sb_dot(gr0 + ulong(row_bytes) + sboff, sub16, ql_base, ql_shift, qh_base, qh_shift, x0, x1, x2, x3, sx, g1);
            u1 = q6_k_sb_dot(ur0 + ulong(row_bytes) + sboff, sub16, ql_base, ql_shift, qh_base, qh_shift, x0, x1, x2, x3, sx, u1);
        }
    }

    float sg0 = simd_sum(g0), su0 = simd_sum(u0);
    float sg1 = simd_sum(g1), su1 = simd_sum(u1);
    if (lane == 0u) {
        out[row0] = (sg0 / (1.0f + exp(-sg0))) * su0;
        if (has_r1) {
            out[row1] = (sg1 / (1.0f + exp(-sg1))) * su1;
        }
    }
}

// ---------- F16 / BF16 / F32 ----------

kernel void matmul_f16(
    device const uchar *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant MatmulParams &p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tg_id.x * 4u + simd_id;
    uint b_base = tg_id.y * 8u;
    if (row >= p.rows || b_base >= p.batch) return;
    uint tile_b = min(8u, p.batch - b_base);

    device const uchar *w_row = w + ulong(row) * ulong(p.cols * 2u);
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = lane * 4u; k < p.cols; k += 128u) {
        uint cnt = min(4u, p.cols - k);
        float wv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint i = 0u; i < cnt; ++i) {
            wv[i] = read_f16_le(w_row + (k + i) * 2u);
        }
        for (uint tb = 0u; tb < tile_b; ++tb) {
            device const float *xp = x + ulong(b_base + tb) * ulong(p.cols) + k;
            float s = 0.0f;
            for (uint i = 0u; i < cnt; ++i) {
                s = fma(wv[i], xp[i], s);
            }
            acc[tb] += s;
        }
    }
    MATMUL_EPILOGUE(out, bias, p, row, b_base, tile_b, acc, lane);
}

kernel void matmul_bf16(
    device const uchar *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant MatmulParams &p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tg_id.x * 4u + simd_id;
    uint b_base = tg_id.y * 8u;
    if (row >= p.rows || b_base >= p.batch) return;
    uint tile_b = min(8u, p.batch - b_base);

    device const uchar *w_row = w + ulong(row) * ulong(p.cols * 2u);
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = lane * 4u; k < p.cols; k += 128u) {
        uint cnt = min(4u, p.cols - k);
        float wv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint i = 0u; i < cnt; ++i) {
            wv[i] = read_bf16_le(w_row + (k + i) * 2u);
        }
        for (uint tb = 0u; tb < tile_b; ++tb) {
            device const float *xp = x + ulong(b_base + tb) * ulong(p.cols) + k;
            float s = 0.0f;
            for (uint i = 0u; i < cnt; ++i) {
                s = fma(wv[i], xp[i], s);
            }
            acc[tb] += s;
        }
    }
    MATMUL_EPILOGUE(out, bias, p, row, b_base, tile_b, acc, lane);
}

kernel void matmul_f32(
    device const uchar *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant MatmulParams &p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tg_id.x * 4u + simd_id;
    uint b_base = tg_id.y * 8u;
    if (row >= p.rows || b_base >= p.batch) return;
    uint tile_b = min(8u, p.batch - b_base);

    device const uchar *w_row = w + ulong(row) * ulong(p.cols * 4u);
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = lane * 4u; k < p.cols; k += 128u) {
        uint cnt = min(4u, p.cols - k);
        float wv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint i = 0u; i < cnt; ++i) {
            wv[i] = read_f32_le(w_row + (k + i) * 4u);
        }
        for (uint tb = 0u; tb < tile_b; ++tb) {
            device const float *xp = x + ulong(b_base + tb) * ulong(p.cols) + k;
            float s = 0.0f;
            for (uint i = 0u; i < cnt; ++i) {
                s = fma(wv[i], xp[i], s);
            }
            acc[tb] += s;
        }
    }
    MATMUL_EPILOGUE(out, bias, p, row, b_base, tile_b, acc, lane);
}

// ============================================================================
// Hardware simdgroup_matrix (8x8) Prefill GEMM (BM=64, BN=64, BK=32, 16 KB smem)
// tg: (32, 4, 1) -> 128 threads, grid: (ceil(rows / 64), ceil(batch / 64), 1)
// ============================================================================

#define DEFINE_MATMUL_MM(NAME, ROW_BYTES_EXPR, DEQUANT_16_BODY) \
kernel void NAME( \
    device const uchar *w [[buffer(0)]], \
    device const float *x [[buffer(1)]], \
    device const float *bias [[buffer(2)]], \
    device float *out [[buffer(3)]], \
    constant MatmulParams &p [[buffer(4)]], \
    uint2 tg_id [[threadgroup_position_in_grid]], \
    uint simd_id [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]] \
) { \
    threadgroup uint smem[4096]; \
    threadgroup half *sa = (threadgroup half *)smem; \
    threadgroup half *sb = (threadgroup half *)(smem + 1280u); \
    threadgroup float *sc = (threadgroup float *)smem; \
    uint tid = simd_id * 32u + lane; \
    uint r0 = tg_id.x * 64u; \
    uint b0 = tg_id.y * 64u; \
    if (r0 >= p.rows || b0 >= p.batch) return; \
    uint row_bytes = (ROW_BYTES_EXPR); \
    uint sg_n = simd_id & 1u; \
    uint sg_m = simd_id >> 1; \
    uint tb_a = tid >> 1; \
    uint tk_a = (tid & 1u) * 16u; \
    bool a_row_ok = (b0 + tb_a) < p.batch; \
    uint tr_b = tid >> 1; \
    uint half16 = tid & 1u; \
    uint row_b = r0 + tr_b; \
    bool b_row_ok = row_b < p.rows; \
    device const uchar *wr = w + ulong(row_b) * ulong(row_bytes); \
    threadgroup half *sb_dst = sb + tr_b * 40u + half16 * 16u; \
    threadgroup half4 *sb4 = (threadgroup half4 *)sb_dst; \
    threadgroup half4 *sa4 = (threadgroup half4 *)(sa + tb_a * 40u + tk_a); \
    simdgroup_float8x8 mc[4][4]; \
    for (uint i = 0u; i < 4u; ++i) { \
        for (uint j = 0u; j < 4u; ++j) { \
            mc[i][j] = simdgroup_float8x8(0.0f); \
        } \
    } \
    for (uint k0 = 0u; k0 < p.cols; k0 += 32u) { \
        if (a_row_ok && (k0 + tk_a) < p.cols) { \
            device const float4 *xp4 = (device const float4 *)(x + ulong(b0 + tb_a) * ulong(p.cols) + k0 + tk_a); \
            sa4[0] = half4(xp4[0]); \
            sa4[1] = half4(xp4[1]); \
            sa4[2] = half4(xp4[2]); \
            sa4[3] = half4(xp4[3]); \
        } else { \
            sa4[0] = half4(0.0h); \
            sa4[1] = half4(0.0h); \
            sa4[2] = half4(0.0h); \
            sa4[3] = half4(0.0h); \
        } \
        if (b_row_ok && (k0 + half16 * 16u) < p.cols) { \
            DEQUANT_16_BODY \
        } else { \
            sb4[0] = half4(0.0h); \
            sb4[1] = half4(0.0h); \
            sb4[2] = half4(0.0h); \
            sb4[3] = half4(0.0h); \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        simdgroup_half8x8 ma[4]; \
        simdgroup_half8x8 mb[4]; \
        for (uint ks = 0u; ks < 32u; ks += 8u) { \
            for (uint i = 0u; i < 4u; ++i) { \
                simdgroup_load(ma[i], sa + (sg_n * 32u + i * 8u) * 40u + ks, 40u, ulong2(0), false); \
            } \
            for (uint j = 0u; j < 4u; ++j) { \
                simdgroup_load(mb[j], sb + (sg_m * 32u + j * 8u) * 40u + ks, 40u, ulong2(0), true); \
            } \
            for (uint i = 0u; i < 4u; ++i) { \
                for (uint j = 0u; j < 4u; ++j) { \
                    simdgroup_multiply_accumulate(mc[i][j], ma[i], mb[j], mc[i][j]); \
                } \
            } \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
    } \
    for (uint i = 0u; i < 4u; ++i) { \
        for (uint j = 0u; j < 4u; ++j) { \
            simdgroup_store(mc[i][j], sc + (sg_n * 32u + i * 8u) * 64u + (sg_m * 32u + j * 8u), 64u, ulong2(0), false); \
        } \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    uint tb_c = tid >> 1; \
    uint tr_base = (tid & 1u) * 32u; \
    if ((b0 + tb_c) < p.batch) { \
        device float *dst_row = out + ulong(b0 + tb_c) * ulong(p.rows); \
        for (uint u = 0u; u < 32u; ++u) { \
            uint tr = tr_base + u; \
            uint r = r0 + tr; \
            if (r < p.rows) { \
                float v = sc[tb_c * 64u + tr]; \
                if (p.has_bias != 0u) v += bias[r]; \
                dst_row[r] = v; \
            } \
        } \
    } \
}

DEFINE_MATMUL_MM(matmul_mm_q4_0, (p.cols / 32u) * 18u, {
    device const uchar *bp = wr + (k0 >> 5) * 18u;
    float d = read_f16_aligned(bp);
    device const ushort *qs = (device const ushort *)(bp + 2u);
    uint sh = half16 * 4u;
    for (uint g = 0u; g < 4u; ++g) {
        ushort ua = qs[g * 2u];
        ushort ub = qs[g * 2u + 1u];
        float4 q4 = float4(
            (uint(ua) >> sh) & 0xFu,
            (uint(ua >> 8) >> sh) & 0xFu,
            (uint(ub) >> sh) & 0xFu,
            (uint(ub >> 8) >> sh) & 0xFu
        );
        sb4[g] = half4(d * (q4 - 8.0f));
    }
})

DEFINE_MATMUL_MM(matmul_mm_q8_0, (p.cols / 32u) * 34u, {
    device const uchar *bp = wr + (k0 >> 5) * 34u;
    float d = read_f16_aligned(bp);
    device const ushort *qs = (device const ushort *)(bp + 2u + half16 * 16u);
    for (uint g = 0u; g < 4u; ++g) {
        ushort ua = qs[g * 2u];
        ushort ub = qs[g * 2u + 1u];
        float4 q4 = float4(char(ua), char(ua >> 8), char(ub), char(ub >> 8));
        sb4[g] = half4(d * q4);
    }
})

DEFINE_MATMUL_MM(matmul_mm_q5_0, (p.cols / 32u) * 22u, {
    device const uchar *bp = wr + (k0 >> 5) * 22u;
    float d = read_f16_aligned(bp);
    uint qh = read_u32_le(bp + 2u);
    if (half16 == 0u) {
        for (uint l = 0u; l < 16u; ++l) {
            uint q = uint(bp[6u + l] & 0x0Fu);
            uint xh = ((qh >> l) << 4) & 0x10u;
            sb_dst[l] = half(d * float(int(q | xh) - 16));
        }
    } else {
        for (uint l = 0u; l < 16u; ++l) {
            uint q = uint(bp[6u + l] >> 4);
            uint xh = (qh >> (l + 12u)) & 0x10u;
            sb_dst[l] = half(d * float(int(q | xh) - 16));
        }
    }
})

DEFINE_MATMUL_MM(matmul_mm_q4_k, (p.cols / 256u) * 144u, {
    uint sb_idx = k0 >> 8;
    uint sub = (k0 & 255u) >> 5;
    device const uchar *bp = wr + sb_idx * 144u;
    uchar2 sm = get_scale_min_k4(sub, bp + 4u);
    half2 dm = *(device const half2 *)bp;
    float ds = float(dm.x) * float(sm.x);
    float mn = float(dm.y) * float(sm.y);
    uint c = sub >> 1;
    uint shift = (sub & 1u) * 4u;
    device const uint *qp = (device const uint *)(bp + 16u + c * 32u + half16 * 16u);
    for (uint g = 0u; g < 4u; ++g) {
        uint q = qp[g] >> shift;
        float4 q4 = float4(q & 0xFu, (q >> 8) & 0xFu, (q >> 16) & 0xFu, (q >> 24) & 0xFu);
        sb4[g] = half4(fma(float4(ds), q4, float4(-mn)));
    }
})

DEFINE_MATMUL_MM(matmul_mm_q5_k, (p.cols / 256u) * 176u, {
    uint sb_idx = k0 >> 8;
    uint sub = (k0 & 255u) >> 5;
    device const uchar *bp = wr + sb_idx * 176u;
    uchar2 sm = get_scale_min_k4(sub, bp + 4u);
    half2 dm = *(device const half2 *)bp;
    float ds = float(dm.x) * float(sm.x);
    float mn = float(dm.y) * float(sm.y);
    uint c = sub >> 1;
    uint hi = sub & 1u;
    uchar u_mask = uchar(1u << sub);
    device const uchar *qh = bp + 16u + half16 * 16u;
    device const uchar *qp = bp + 48u + c * 32u + half16 * 16u;
    for (uint l = 0u; l < 16u; ++l) {
        uchar qv = hi ? (qp[l] >> 4) : (qp[l] & 0x0Fu);
        if (qh[l] & u_mask) qv += 16u;
        sb_dst[l] = half(fma(ds, float(qv), -mn));
    }
})

DEFINE_MATMUL_MM(matmul_mm_q6_k, (p.cols / 256u) * 210u, {
    uint sb_idx = k0 >> 8;
    uint sub = (k0 & 255u) >> 5;
    uint sub16 = sub * 2u + half16;
    uint h = sub16 >> 3;
    uint qg = (sub16 >> 1) & 3u;
    uint ql_base = h * 64u + (qg & 1u) * 32u + half16 * 16u;
    uint ql_shift = (qg >= 2u) ? 4u : 0u;
    uint qh_base = h * 32u + half16 * 16u;
    uint qh_shift = qg * 2u;
    device const uchar *bp = wr + sb_idx * 210u;
    float sc_val = read_f16_aligned(bp + 208u) * float(char(bp[192u + sub16]));
    device const ushort *ql = (device const ushort *)(bp + ql_base);
    device const ushort *qh = (device const ushort *)(bp + 128u + qh_base);
    for (uint g = 0u; g < 4u; ++g) {
        uint idx = g * 2u;
        ushort l0 = ql[idx];
        ushort l1 = ql[idx + 1u];
        ushort h0 = qh[idx];
        ushort h1 = qh[idx + 1u];
        float4 q4 = float4(
            ((uint(l0 & 0xFFu) >> ql_shift) & 0xFu) | (((uint(h0 & 0xFFu) >> qh_shift) & 3u) << 4),
            ((uint(l0 >> 8)    >> ql_shift) & 0xFu) | (((uint(h0 >> 8)    >> qh_shift) & 3u) << 4),
            ((uint(l1 & 0xFFu) >> ql_shift) & 0xFu) | (((uint(h1 & 0xFFu) >> qh_shift) & 3u) << 4),
            ((uint(l1 >> 8)    >> ql_shift) & 0xFu) | (((uint(h1 >> 8)    >> qh_shift) & 3u) << 4)
        );
        sb4[g] = half4(sc_val * (q4 - 32.0f));
    }
})

DEFINE_MATMUL_MM(matmul_mm_f16, p.cols * 2u, {
    uint k_base = k0 + half16 * 16u;
    for (uint l = 0u; l < 16u; ++l) {
        uint k = k_base + l;
        sb_dst[l] = (k < p.cols) ? half(read_f16_le(wr + k * 2u)) : 0.0h;
    }
})

DEFINE_MATMUL_MM(matmul_mm_bf16, p.cols * 2u, {
    uint k_base = k0 + half16 * 16u;
    for (uint l = 0u; l < 16u; ++l) {
        uint k = k_base + l;
        sb_dst[l] = (k < p.cols) ? half(read_bf16_le(wr + k * 2u)) : 0.0h;
    }
})

DEFINE_MATMUL_MM(matmul_mm_f32, p.cols * 4u, {
    uint k_base = k0 + half16 * 16u;
    for (uint l = 0u; l < 16u; ++l) {
        uint k = k_base + l;
        sb_dst[l] = (k < p.cols) ? half(read_f32_le(wr + k * 4u)) : 0.0h;
    }
})

// ============================================================================
// Vectorized Causal GQA Attention (half4/float4 KV loads, 8 simdgroups, fast-math safe)
// grid: (n_heads, batch, 1), tg: (32, 8, 1), head_dim <= 256
// Fixed-order simdgroup merge guarantees 0-ULP batch invariance.
// ============================================================================

kernel void gqa_causal_attention(
    device const float *q [[buffer(0)]],
    device const half *k_cache [[buffer(1)]],
    device const half *v_cache [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant AttnParams &p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tg_id.x;
    uint b = tg_id.y;
    uint heads_per_kv = p.n_heads / p.n_kv_heads;
    uint kv_h = h / heads_per_kv;
    uint pos = p.start_pos + b;
    uint seq_len = pos + 1u;

    uint d4_cnt = p.head_dim >> 2;
    uint d4_iters = (d4_cnt + 31u) >> 5;
    uint kv_dim4 = p.kv_dim >> 2;
    ulong kv_base4 = (ulong(p.layer_off) + ulong(kv_h) * ulong(p.head_dim)) >> 2;

    device const float4 *qh4 = (device const float4 *)(q + (ulong(b) * ulong(p.n_heads) + ulong(h)) * ulong(p.head_dim));
    device const half4 *kc4 = (device const half4 *)k_cache;
    device const half4 *vc4 = (device const half4 *)v_cache;

    float4 q_reg[2] = {float4(0.0f), float4(0.0f)};
    float4 o_reg[2] = {float4(0.0f), float4(0.0f)};
    for (uint i = 0u; i < d4_iters; ++i) {
        uint d4 = lane + i * 32u;
        if (d4 < d4_cnt) {
            q_reg[i] = qh4[d4];
        }
    }

    float m_s = 0.0f;
    float l_s = 0.0f;
    uint t_start = (p.window_size > 0u && seq_len > p.window_size) ? (seq_len - p.window_size) : 0u;

    for (uint t = t_start + simd_id; t < seq_len; t += 8u) {
        ulong row_off4 = kv_base4 + ulong(t) * ulong(kv_dim4);
        device const half4 *kh4 = kc4 + row_off4;
        device const half4 *vh4 = vc4 + row_off4;

        float dt = 0.0f;
        for (uint i = 0u; i < d4_iters; ++i) {
            uint d4 = lane + i * 32u;
            if (d4 < d4_cnt) {
                dt += dot(q_reg[i], float4(kh4[d4]));
            }
        }
        float score = simd_sum(dt) * p.scale;
        if (p.softcap > 0.0f) {
            score = p.softcap * tanh(clamp(score / p.softcap, -10.0f, 10.0f));
        }

        if (l_s == 0.0f) {
            m_s = score;
            l_s = 1.0f;
            for (uint i = 0u; i < d4_iters; ++i) {
                uint d4 = lane + i * 32u;
                if (d4 < d4_cnt) {
                    o_reg[i] = float4(vh4[d4]);
                }
            }
        } else {
            float m_new = max(m_s, score);
            float alpha = exp(m_s - m_new);
            float beta = exp(score - m_new);
            l_s = fma(l_s, alpha, beta);
            for (uint i = 0u; i < d4_iters; ++i) {
                uint d4 = lane + i * 32u;
                if (d4 < d4_cnt) {
                    o_reg[i] = fma(float4(beta), float4(vh4[d4]), o_reg[i] * alpha);
                }
            }
            m_s = m_new;
        }
    }

    threadgroup float sh_m[8];
    threadgroup float sh_l[8];
    threadgroup float4 sh_o[8][64];

    if (lane == 0u) {
        sh_m[simd_id] = m_s;
        sh_l[simd_id] = l_s;
    }
    for (uint i = 0u; i < d4_iters; ++i) {
        uint d4 = lane + i * 32u;
        if (d4 < d4_cnt) {
            sh_o[simd_id][d4] = o_reg[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        // seq_len >= 1 guarantees simd_id == 0 processed t = 0 so sh_l[0] > 0.0f.
        float m_global = sh_m[0];
        for (uint s = 1u; s < 8u; ++s) {
            if (sh_l[s] > 0.0f) {
                m_global = max(m_global, sh_m[s]);
            }
        }
        float l_global = 0.0f;
        float factors[8];
        for (uint s = 0u; s < 8u; ++s) {
            if (sh_l[s] > 0.0f) {
                float f = exp(sh_m[s] - m_global);
                factors[s] = f;
                l_global += sh_l[s] * f;
            } else {
                factors[s] = 0.0f;
            }
        }
        float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;

        device float4 *oh4 = (device float4 *)(out + (ulong(b) * ulong(p.n_heads) + ulong(h)) * ulong(p.head_dim));
        for (uint d4 = lane; d4 < d4_cnt; d4 += 32u) {
            float4 acc = float4(0.0f);
            for (uint s = 0u; s < 8u; ++s) {
                if (sh_l[s] > 0.0f) {
                    acc = fma(sh_o[s][d4], float4(factors[s]), acc);
                }
            }
            oh4[d4] = acc * inv_l;
        }
    }
}

// ============================================================================
// Tiled Prefill Causal GQA FlashAttention (head_dim <= 128, 8 queries / TG)
// grid: (n_heads, ceil(batch / 8), 1), tg: (32, 8, 1)
// Shares 32-token K/V tiles across 8 query tokens in threadgroup memory (16 KB).
// Zero cross-simdgroup reduction barriers; early-exits causal upper triangle.
// ============================================================================

kernel void gqa_causal_attention_prefill(
    device const float *q [[buffer(0)]],
    device const half *k_cache [[buffer(1)]],
    device const half *v_cache [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant AttnParams &p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tg_id.x;
    uint b0 = tg_id.y * 8u;
    uint b = b0 + simd_id;
    bool valid_q = b < p.batch;
    uint pos = p.start_pos + b;
    uint max_pos_tg = p.start_pos + min(p.batch - 1u, b0 + 7u);

    uint heads_per_kv = p.n_heads / p.n_kv_heads;
    uint kv_h = h / heads_per_kv;
    uint d4_cnt = p.head_dim >> 2;
    uint kv_dim4 = p.kv_dim >> 2;
    ulong kv_base4 = (ulong(p.layer_off) + ulong(kv_h) * ulong(p.head_dim)) >> 2;

    device const half4 *kc4 = (device const half4 *)k_cache;
    device const half4 *vc4 = (device const half4 *)v_cache;

    threadgroup half4 sh_k4[32u * 32u];
    threadgroup half4 sh_v4[32u * 32u];

    float4 q_reg = float4(0.0f);
    float4 o_reg = float4(0.0f);
    if (valid_q && lane < d4_cnt) {
        device const float4 *qh4 = (device const float4 *)(q + (ulong(b) * ulong(p.n_heads) + ulong(h)) * ulong(p.head_dim));
        q_reg = qh4[lane];
    }

    float m_s = 0.0f;
    float l_s = 0.0f;
    uint tid = simd_id * 32u + lane;
    uint tile_elems4 = 32u * d4_cnt;
    uint min_kv_tg = (p.window_size > 0u && (p.start_pos + b0 + 1u) > p.window_size)
        ? (p.start_pos + b0 + 1u - p.window_size)
        : 0u;
    uint kv_start = (min_kv_tg / 32u) * 32u;
    uint t_start_q = (p.window_size > 0u && (pos + 1u) > p.window_size)
        ? (pos + 1u - p.window_size)
        : 0u;

    for (uint kv0 = kv_start; kv0 <= max_pos_tg; kv0 += 32u) {
        for (uint idx = tid; idx < tile_elems4; idx += 256u) {
            uint row = idx / d4_cnt;
            uint d4 = idx % d4_cnt;
            uint t_abs = kv0 + row;
            if (t_abs <= max_pos_tg) {
                ulong off4 = kv_base4 + ulong(t_abs) * ulong(kv_dim4) + d4;
                sh_k4[row * 32u + d4] = kc4[off4];
                sh_v4[row * 32u + d4] = vc4[off4];
            } else {
                sh_k4[row * 32u + d4] = half4(0.0h);
                sh_v4[row * 32u + d4] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_q && kv0 <= pos && (kv0 + 32u) > t_start_q) {
            uint t_beg = (t_start_q > kv0) ? (t_start_q - kv0) : 0u;
            uint t_end = min(32u, pos + 1u - kv0);
            for (uint t = t_beg; t < t_end; ++t) {
                uint base4 = t * 32u;
                float dt = (lane < d4_cnt) ? dot(q_reg, float4(sh_k4[base4 + lane])) : 0.0f;
                float score = simd_sum(dt) * p.scale;
                if (p.softcap > 0.0f) {
                    score = p.softcap * tanh(clamp(score / p.softcap, -10.0f, 10.0f));
                }
                if (l_s == 0.0f) {
                    m_s = score;
                    l_s = 1.0f;
                    if (lane < d4_cnt) {
                        o_reg = float4(sh_v4[base4 + lane]);
                    }
                } else {
                    float m_new = max(m_s, score);
                    float alpha = exp(m_s - m_new);
                    float beta = exp(score - m_new);
                    l_s = fma(l_s, alpha, beta);
                    if (lane < d4_cnt) {
                        o_reg = fma(float4(beta), float4(sh_v4[base4 + lane]), o_reg * alpha);
                    }
                    m_s = m_new;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid_q && lane < d4_cnt) {
        float inv_l = (l_s > 0.0f) ? (1.0f / l_s) : 0.0f;
        device float4 *oh4 = (device float4 *)(out + (ulong(b) * ulong(p.n_heads) + ulong(h)) * ulong(p.head_dim));
        oh4[lane] = o_reg * inv_l;
    }
}

// ============================================================================
// Elementwise SwiGLU & Residual Add
// ============================================================================

kernel void swiglu_mul(
    device float *gate [[buffer(0)]],
    device const float *up [[buffer(1)]],
    constant ElemParams &p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= p.count) return;
    float g = gate[tid];
    float silu = g / (1.0f + exp(-g));
    gate[tid] = silu * up[tid];
}

kernel void swiglu_mul_v4(
    device float4 *gate [[buffer(0)]],
    device const float4 *up [[buffer(1)]],
    constant ElemParams &p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= p.count) return;
    float4 g = gate[tid];
    float4 silu = g / (1.0f + exp(-g));
    gate[tid] = silu * up[tid];
}

kernel void swiglu_mul_f16_v4(
    device const float4 *gate [[buffer(0)]],
    device const float4 *up [[buffer(1)]],
    device half4 *out [[buffer(2)]],
    constant ElemParams &p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= p.count) return;
    float4 g = gate[tid];
    float4 silu = g / (1.0f + exp(-g));
    out[tid] = half4(silu * up[tid]);
}

kernel void cast_f32_to_f16(
    device const float *src [[buffer(0)]],
    device half *dst [[buffer(1)]],
    constant ElemParams &p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= p.count) return;
    dst[tid] = half(src[tid]);
}

kernel void cast_f32_to_f16_v4(
    device const float4 *src [[buffer(0)]],
    device half4 *dst [[buffer(1)]],
    constant ElemParams &p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= p.count) return;
    dst[tid] = half4(src[tid]);
}

kernel void geglu_mul(
    device float *gate [[buffer(0)]],
    device const float *up [[buffer(1)]],
    constant ElemParams &p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= p.count) return;
    float g = gate[tid];
    float t = clamp(0.79788456f * fma(0.044715f, g * g * g, g), -10.0f, 10.0f);
    float gelu = 0.5f * g * (1.0f + tanh(t));
    gate[tid] = gelu * up[tid];
}

kernel void geglu_mul_v4(
    device float4 *gate [[buffer(0)]],
    device const float4 *up [[buffer(1)]],
    constant ElemParams &p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= p.count) return;
    float4 g = gate[tid];
    float4 t = clamp(0.79788456f * fma(0.044715f, g * g * g, g), -10.0f, 10.0f);
    float4 gelu = 0.5f * g * (1.0f + tanh(t));
    gate[tid] = gelu * up[tid];
}

kernel void geglu_mul_f16_v4(
    device const float4 *gate [[buffer(0)]],
    device const float4 *up [[buffer(1)]],
    device half4 *out [[buffer(2)]],
    constant ElemParams &p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= p.count) return;
    float4 g = gate[tid];
    float4 t = clamp(0.79788456f * fma(0.044715f, g * g * g, g), -10.0f, 10.0f);
    float4 gelu = 0.5f * g * (1.0f + tanh(t));
    out[tid] = half4(gelu * up[tid]);
}

kernel void logit_softcap(
    device float *logits [[buffer(0)]],
    constant SoftcapParams &p [[buffer(1)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= p.count) return;
    float v = logits[tid];
    logits[tid] = p.cap * tanh(clamp(v / p.cap, -10.0f, 10.0f));
}

kernel void add_residual(
    device float *dst [[buffer(0)]],
    device const float *src [[buffer(1)]],
    constant ElemParams &p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= p.count) return;
    dst[tid] += src[tid];
}

// Fused residual add + RMSNorm: updates hidden[i] += proj[i] and writes normalized out[i].
// grid: (batch, 1, 1), tg: (256, 1, 1)
kernel void add_residual_rms_norm(
    device float *hidden [[buffer(0)]],
    device const float *proj [[buffer(1)]],
    device const float *w [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant RmsNormParams &p [[buffer(4)]],
    uint b [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float shared_sum[8];
    ulong base = ulong(b) * ulong(p.dim);
    device float *hb = hidden + base;
    device const float *pb = proj + base;
    device float *ob = out + base;

    float sum_sq = 0.0f;
    if ((p.dim & 3u) == 0u) {
        uint dim4 = p.dim >> 2;
        device float4 *hb4 = (device float4 *)hb;
        device const float4 *pb4 = (device const float4 *)pb;
        for (uint i = tid; i < dim4; i += 256u) {
            float4 v = hb4[i] + pb4[i];
            hb4[i] = v;
            sum_sq += dot(v, v);
        }
    } else {
        for (uint i = tid; i < p.dim; i += 256u) {
            float v = hb[i] + pb[i];
            hb[i] = v;
            sum_sq += v * v;
        }
    }
    sum_sq = simd_sum(sum_sq);
    if (lane == 0u) {
        shared_sum[simd_id] = sum_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        float val = (lane < 8u) ? shared_sum[lane] : 0.0f;
        float total = simd_sum(val);
        if (lane == 0u) {
            shared_sum[0] = rsqrt(total / float(p.dim) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float scale = shared_sum[0];
    if ((p.dim & 3u) == 0u) {
        uint dim4 = p.dim >> 2;
        device const float4 *hb4 = (device const float4 *)hb;
        device const float4 *wb4 = (device const float4 *)w;
        device float4 *ob4 = (device float4 *)ob;
        for (uint i = tid; i < dim4; i += 256u) {
            ob4[i] = hb4[i] * scale * wb4[i];
        }
    } else {
        for (uint i = tid; i < p.dim; i += 256u) {
            ob[i] = hb[i] * scale * w[i];
        }
    }
}

kernel void add_residual_rms_norm_f16(
    device float *hidden [[buffer(0)]],
    device const float *proj [[buffer(1)]],
    device const float *w [[buffer(2)]],
    device half *out [[buffer(3)]],
    constant RmsNormParams &p [[buffer(4)]],
    uint b [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float shared_sum[8];
    ulong base = ulong(b) * ulong(p.dim);
    device float *hb = hidden + base;
    device const float *pb = proj + base;
    device half *ob = out + base;

    float sum_sq = 0.0f;
    if ((p.dim & 3u) == 0u) {
        uint dim4 = p.dim >> 2;
        device float4 *hb4 = (device float4 *)hb;
        device const float4 *pb4 = (device const float4 *)pb;
        for (uint i = tid; i < dim4; i += 256u) {
            float4 v = hb4[i] + pb4[i];
            hb4[i] = v;
            sum_sq += dot(v, v);
        }
    } else {
        for (uint i = tid; i < p.dim; i += 256u) {
            float v = hb[i] + pb[i];
            hb[i] = v;
            sum_sq += v * v;
        }
    }
    sum_sq = simd_sum(sum_sq);
    if (lane == 0u) {
        shared_sum[simd_id] = sum_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        float val = (lane < 8u) ? shared_sum[lane] : 0.0f;
        float total = simd_sum(val);
        if (lane == 0u) {
            shared_sum[0] = rsqrt(total / float(p.dim) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float scale = shared_sum[0];
    if ((p.dim & 3u) == 0u) {
        uint dim4 = p.dim >> 2;
        device const float4 *hb4 = (device const float4 *)hb;
        device const float4 *wb4 = (device const float4 *)w;
        device half4 *ob4 = (device half4 *)ob;
        for (uint i = tid; i < dim4; i += 256u) {
            ob4[i] = half4(hb4[i] * scale * wb4[i]);
        }
    } else {
        for (uint i = tid; i < p.dim; i += 256u) {
            ob[i] = half(hb[i] * scale * w[i]);
        }
    }
}

// ============================================================================
// Exact tie-breaking row Argmax (fast-math safe, uses -FLT_MAX)
// grid: (batch, 1, 1), tg: (256, 1, 1)
// ============================================================================

kernel void argmax_rows(
    device const float *logits [[buffer(0)]],
    device uint *out_ids [[buffer(1)]],
    constant ArgmaxParams &p [[buffer(2)]],
    uint b [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sh_val[8];
    threadgroup uint sh_idx[8];

    device const float *row = logits + ulong(b) * ulong(p.vocab_size);
    float best_v = -FLT_MAX;
    uint best_i = 0u;
    for (uint i = tid; i < p.vocab_size; i += 256u) {
        float v = row[i];
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }

    for (ushort offset = 16u; offset > 0u; offset >>= 1) {
        float ov = simd_shuffle_down(best_v, offset);
        uint oi = simd_shuffle_down(best_i, offset);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0u) {
        sh_val[simd_id] = best_v;
        sh_idx[simd_id] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        float v = (lane < 8u) ? sh_val[lane] : sh_val[0];
        uint idx = (lane < 8u) ? sh_idx[lane] : sh_idx[0];
        for (ushort offset = 4u; offset > 0u; offset >>= 1) {
            float ov = simd_shuffle_down(v, offset);
            uint oi = simd_shuffle_down(idx, offset);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0u) {
            out_ids[b] = idx;
        }
    }
}
