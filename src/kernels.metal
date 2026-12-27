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

struct QkvMatmulParams {
    uint q_rows;
    uint k_rows;
    uint v_rows;
    uint cols;
    uint batch;
    uint has_bq;
    uint has_bk;
    uint has_bv;
    uint bq_f32_off;
    uint bk_f32_off;
    uint bv_f32_off;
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
    uint bidir_end;
};

struct LayerNormParams {
    uint dim;
    uint batch;
    float eps;
};

struct VitAttnParams {
    uint seq_len;
    uint n_heads;
    uint head_dim;
    uint hidden_dim;
    float scale;
};

struct BiasParams {
    uint dim;
    uint batch;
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

    if ((p.dim & 3u) == 0u && p.dim <= 4096u) {
        uint dim4 = p.dim >> 2;
        device const float4 *xb4 = (device const float4 *)xb;
        device const float4 *wb4 = (device const float4 *)w;
        device float4 *ob4 = (device float4 *)ob;
        float4 reg[4];
        float sum_sq = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            uint idx = tid + k * 256u;
            if (idx < dim4) {
                float4 v = xb4[idx];
                reg[k] = v;
                sum_sq += dot(v, v);
            }
        }
        sum_sq = simd_sum(sum_sq);
        if (lane == 0u) shared_sum[simd_id] = sum_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            float val = (lane < 8u) ? shared_sum[lane] : 0.0f;
            float total = simd_sum(val);
            if (lane == 0u) shared_sum[0] = rsqrt(total / float(p.dim) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float scale = shared_sum[0];
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            uint idx = tid + k * 256u;
            if (idx < dim4) {
                ob4[idx] = reg[k] * scale * wb4[idx];
            }
        }
        return;
    }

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

    if ((p.dim & 3u) == 0u && p.dim <= 4096u) {
        uint dim4 = p.dim >> 2;
        device const float4 *xb4 = (device const float4 *)xb;
        device const float4 *wb4 = (device const float4 *)w;
        device half4 *ob4 = (device half4 *)ob;
        float4 reg[4];
        float sum_sq = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            uint idx = tid + k * 256u;
            if (idx < dim4) {
                float4 v = xb4[idx];
                reg[k] = v;
                sum_sq += dot(v, v);
            }
        }
        sum_sq = simd_sum(sum_sq);
        if (lane == 0u) shared_sum[simd_id] = sum_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            float val = (lane < 8u) ? shared_sum[lane] : 0.0f;
            float total = simd_sum(val);
            if (lane == 0u) shared_sum[0] = rsqrt(total / float(p.dim) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float scale = shared_sum[0];
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            uint idx = tid + k * 256u;
            if (idx < dim4) {
                ob4[idx] = half4(reg[k] * scale * wb4[idx]);
            }
        }
        return;
    }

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

    if ((p.dim & 3u) == 0u && p.dim <= 4096u) {
        uint dim4 = p.dim >> 2;
        device float4 *xb4 = (device float4 *)xb;
        device const float4 *wb4 = (device const float4 *)w;
        float4 reg[4];
        float sum_sq = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            uint idx = tid + k * 256u;
            if (idx < dim4) {
                float4 v = xb4[idx];
                reg[k] = v;
                sum_sq += dot(v, v);
            }
        }
        sum_sq = simd_sum(sum_sq);
        if (lane == 0u) shared_sum[simd_id] = sum_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            float val = (lane < 8u) ? shared_sum[lane] : 0.0f;
            float total = simd_sum(val);
            if (lane == 0u) shared_sum[0] = rsqrt(total / float(p.dim) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float scale = shared_sum[0];
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            uint idx = tid + k * 256u;
            if (idx < dim4) {
                xb4[idx] = reg[k] * scale * wb4[idx];
            }
        }
        return;
    }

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

#define MATMUL_EPILOGUE_EX(OUT_PTR, BIAS_PTR, ROWS, HAS_BIAS, ROW, B_BASE, TILE_B, ACC, LANE) \
    do { \
        _Pragma("clang loop unroll(full)") \
        for (uint tb = 0u; tb < 8u; ++tb) { \
            if (tb < (TILE_B)) { \
                float sum = simd_sum((ACC)[tb]); \
                if ((LANE) == 0u) { \
                    if ((HAS_BIAS) != 0u) { \
                        sum += (BIAS_PTR)[(ROW)]; \
                    } \
                    (OUT_PTR)[ulong((B_BASE) + tb) * ulong((ROWS)) + ulong((ROW))] = sum; \
                } \
            } \
        } \
    } while (0)

#define MATMUL_EPILOGUE4_EX(OUT_PTR, BIAS_PTR, ROWS, HAS_BIAS, ROW, B_BASE, TILE_B, ACC, LANE) \
    do { \
        _Pragma("clang loop unroll(full)") \
        for (uint tb = 0u; tb < 4u; ++tb) { \
            if (tb < (TILE_B)) { \
                float sum = simd_sum((ACC)[tb]); \
                if ((LANE) == 0u) { \
                    if ((HAS_BIAS) != 0u) { \
                        sum += (BIAS_PTR)[(ROW)]; \
                    } \
                    (OUT_PTR)[ulong((B_BASE) + tb) * ulong((ROWS)) + ulong((ROW))] = sum; \
                } \
            } \
        } \
    } while (0)

#define MATMUL_EPILOGUE(OUT_PTR, BIAS_PTR, P, ROW, B_BASE, TILE_B, ACC, LANE) \
    MATMUL_EPILOGUE_EX((OUT_PTR), (BIAS_PTR), (P).rows, (P).has_bias, (ROW), (B_BASE), (TILE_B), (ACC), (LANE))

#define MATMUL_EPILOGUE4(OUT_PTR, BIAS_PTR, P, ROW, B_BASE, TILE_B, ACC, LANE) \
    MATMUL_EPILOGUE4_EX((OUT_PTR), (BIAS_PTR), (P).rows, (P).has_bias, (ROW), (B_BASE), (TILE_B), (ACC), (LANE))

// Exact per-lane block helpers shared by `_b1`, batched `B=2..17`, fused QKV, and fused SwiGLU/GeGLU
// so all paths emit identical instruction trees (0-ULP batch invariance).

static inline float dot4_exact(float4 a, float4 b) {
    return fma(a.w, b.w, fma(a.z, b.z, fma(a.y, b.y, a.x * b.x)));
}

static inline float silu_exact(float g) {
    return g / (1.0f + exp(-g));
}

static inline float gelu_tanh_exact(float g) {
    float t = clamp(0.79788456f * fma(0.044715f, g * g * g, g), -10.0f, 10.0f);
    return 0.5f * g * (1.0f + tanh(t));
}

static inline uchar2 get_scale_min_k4_hdr(uint j, uint4 hdr) {
    uint is_hi = j >> 2;
    uint j4 = j & 3u;
    uint sh = j4 * 8u;
    if (is_hi) {
        uint b = (hdr.w >> sh) & 0xFFu;
        uchar sc = uchar((b & 0x0Fu) | (((hdr.y >> (sh + 6u)) & 3u) << 4));
        uchar mn = uchar((b >> 4)    | (((hdr.z >> (sh + 6u)) & 3u) << 4));
        return uchar2(sc, mn);
    }
    uchar sc = uchar((hdr.y >> sh) & 63u);
    uchar mn = uchar((hdr.z >> sh) & 63u);
    return uchar2(sc, mn);
}

static inline float4 q6_k_unpack4(ushort l0, ushort l1, ushort h0, ushort h1, uint ql_shift, uint qh_shift) {
    return float4(
        ((uint(l0 & 0xFFu) >> ql_shift) & 0xFu) | (((uint(h0 & 0xFFu) >> qh_shift) & 3u) << 4),
        ((uint(l0 >> 8)    >> ql_shift) & 0xFu) | (((uint(h0 >> 8)    >> qh_shift) & 3u) << 4),
        ((uint(l1 & 0xFFu) >> ql_shift) & 0xFu) | (((uint(h1 & 0xFFu) >> qh_shift) & 3u) << 4),
        ((uint(l1 >> 8)    >> ql_shift) & 0xFu) | (((uint(h1 >> 8)    >> qh_shift) & 3u) << 4)
    );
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
    ushort2 u = ushort2(*(device const packed_ushort2 *)(bp + 2u + iq * 4u));
    ushort ua = u.x;
    ushort ub = u.y;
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
    ushort4 u = ushort4(*(device const packed_ushort4 *)(bp + 2u + iq * 8u));
    float4 w0 = float4(char(u.x), char(u.x >> 8), char(u.y), char(u.y >> 8));
    float4 w1 = float4(char(u.z), char(u.z >> 8), char(u.w), char(u.w >> 8));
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
    uint4 hdr = uint4(*(device const packed_uint4 *)bp);
    uchar2 sm = get_scale_min_k4_hdr(sub, hdr);
    half2 dm = as_type<half2>(hdr.x);
    float ds = float(dm.x) * float(sm.x);
    float mn = float(dm.y) * float(sm.y);
    uint4 qv = uint4(*(device const packed_uint4 *)(bp + 16u + c * 32u + half16 * 16u)) >> shift;
    float d0 = dot4_exact(float4(qv.x & 0xFu, (qv.x >> 8) & 0xFu, (qv.x >> 16) & 0xFu, (qv.x >> 24) & 0xFu), x0);
    float d1 = dot4_exact(float4(qv.y & 0xFu, (qv.y >> 8) & 0xFu, (qv.y >> 16) & 0xFu, (qv.y >> 24) & 0xFu), x1);
    float d2 = dot4_exact(float4(qv.z & 0xFu, (qv.z >> 8) & 0xFu, (qv.z >> 16) & 0xFu, (qv.z >> 24) & 0xFu), x2);
    float d3 = dot4_exact(float4(qv.w & 0xFu, (qv.w >> 8) & 0xFu, (qv.w >> 16) & 0xFu, (qv.w >> 24) & 0xFu), x3);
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
    ushort4 ql_a = ushort4(*(device const packed_ushort4 *)(bp + ql_base));
    ushort4 ql_b = ushort4(*(device const packed_ushort4 *)(bp + ql_base + 8u));
    ushort4 qh_a = ushort4(*(device const packed_ushort4 *)(bp + 128u + qh_base));
    ushort4 qh_b = ushort4(*(device const packed_ushort4 *)(bp + 128u + qh_base + 8u));
    float d0 = dot4_exact(q6_k_unpack4(ql_a.x, ql_a.y, qh_a.x, qh_a.y, ql_shift, qh_shift), x0);
    float d1 = dot4_exact(q6_k_unpack4(ql_a.z, ql_a.w, qh_a.z, qh_a.w, ql_shift, qh_shift), x1);
    float d2 = dot4_exact(q6_k_unpack4(ql_b.x, ql_b.y, qh_b.x, qh_b.y, ql_shift, qh_shift), x2);
    float d3 = dot4_exact(q6_k_unpack4(ql_b.z, ql_b.w, qh_b.z, qh_b.w, ql_shift, qh_shift), x3);
    float sq = ((d0 + d1) + d2) + d3;
    return fma(sc, fma(-32.0f, sx, sq), acc);
}

// ---------- Q4_0 (4 lanes / block) ----------

static inline void q4_0_b1_rows2(
    device const uchar *w,
    device const float *x,
    device const float *bias,
    device float *out,
    uint rows,
    uint cols,
    uint has_bias,
    uint row0,
    uint lane
) {
    if (row0 >= rows) return;
    uint row1 = row0 + 1u;
    bool has_r1 = row1 < rows;

    uint n_blk = cols / 32u;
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
        if (has_bias != 0u) s0 += bias[row0];
        out[row0] = s0;
        if (has_r1) {
            if (has_bias != 0u) s1 += bias[row1];
            out[row1] = s1;
        }
    }
}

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
    q4_0_b1_rows2(w, x, bias, out, p.rows, p.cols, p.has_bias, row0, lane);
}

kernel void matmul_qkv_q4_0_b1(
    device const uchar *wq [[buffer(0)]],
    device const uchar *wk [[buffer(1)]],
    device const uchar *wv [[buffer(2)]],
    device const float *x [[buffer(3)]],
    device const float *norms [[buffer(4)]],
    device float *out_q [[buffer(5)]],
    device float *out_k [[buffer(6)]],
    device float *out_v [[buffer(7)]],
    constant QkvMatmulParams &p [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint q_tgs = (p.q_rows + 7u) >> 3;
    uint k_tgs = (p.k_rows + 7u) >> 3;
    if (tg_id.x < q_tgs) {
        uint row0 = tg_id.x * 8u + simd_id * 2u;
        q4_0_b1_rows2(wq, x, norms + p.bq_f32_off, out_q, p.q_rows, p.cols, p.has_bq, row0, lane);
    } else if (tg_id.x < q_tgs + k_tgs) {
        uint row0 = (tg_id.x - q_tgs) * 8u + simd_id * 2u;
        q4_0_b1_rows2(wk, x, norms + p.bk_f32_off, out_k, p.k_rows, p.cols, p.has_bk, row0, lane);
    } else {
        uint row0 = (tg_id.x - q_tgs - k_tgs) * 8u + simd_id * 2u;
        q4_0_b1_rows2(wv, x, norms + p.bv_f32_off, out_v, p.v_rows, p.cols, p.has_bv, row0, lane);
    }
}

#define Q4_0_BATCH_BODY(W_ROW, X_PTR, COLS, B_BASE, TILE_B, LANE, ACC, NB) \
    do { \
        uint _n_blk = (COLS) / 32u; \
        uint _iq = (LANE) & 3u; \
        for (uint _blk = (LANE) >> 2; _blk < _n_blk; _blk += 8u) { \
            device const uchar *_bp = (W_ROW) + _blk * 18u; \
            float _d = read_f16_aligned(_bp); \
            ushort2 _u = ushort2(*(device const packed_ushort2 *)(_bp + 2u + _iq * 4u)); \
            half4 _wlo = half4(_u.x & 0xFu, (_u.x >> 8) & 0xFu, _u.y & 0xFu, (_u.y >> 8) & 0xFu); \
            half4 _whi = half4((_u.x >> 4) & 0xFu, _u.x >> 12, (_u.y >> 4) & 0xFu, _u.y >> 12); \
            uint _x_off = _blk * 32u; \
            _Pragma("clang loop unroll(full)") \
            for (uint _tb = 0u; _tb < (NB); ++_tb) { \
                if (_tb < (TILE_B)) { \
                    device const float4 *_xp4 = (device const float4 *)((X_PTR) + ulong((B_BASE) + _tb) * ulong((COLS)) + _x_off); \
                    float4 _xl = _xp4[_iq]; \
                    float4 _xh = _xp4[_iq + 4u]; \
                    float _sx = ((_xl.x + _xl.y) + (_xl.z + _xl.w)) + ((_xh.x + _xh.y) + (_xh.z + _xh.w)); \
                    float _sq = dot4_exact(float4(_wlo), _xl) + dot4_exact(float4(_whi), _xh); \
                    (ACC)[_tb] = fma(_d, fma(-8.0f, _sx, _sq), (ACC)[_tb]); \
                } \
            } \
        } \
    } while (0)

#define MATMUL_EPILOGUE_N(OUT_PTR, BIAS_PTR, ROWS, HAS_BIAS, ROW, B_BASE, TILE_B, ACC, LANE, NB) \
    do { \
        _Pragma("clang loop unroll(full)") \
        for (uint _tb = 0u; _tb < (NB); ++_tb) { \
            if (_tb < (TILE_B)) { \
                float _sum = simd_sum((ACC)[_tb]); \
                if ((LANE) == 0u) { \
                    if ((HAS_BIAS) != 0u) { \
                        _sum += (BIAS_PTR)[(ROW)]; \
                    } \
                    (OUT_PTR)[ulong((B_BASE) + _tb) * ulong((ROWS)) + ulong((ROW))] = _sum; \
                } \
            } \
        } \
    } while (0)

#define Q4_0_BATCH_BODY_NR2(W0_ROW, W1_ROW, HAS_R1, X_PTR, COLS, B_BASE, TILE_B, LANE, ACC0, ACC1, NB) \
    do { \
        uint _n_blk = (COLS) / 32u; \
        uint _iq = (LANE) & 3u; \
        for (uint _blk = (LANE) >> 2; _blk < _n_blk; _blk += 8u) { \
            uint _boff = _blk * 18u; \
            device const uchar *_bp0 = (W0_ROW) + _boff; \
            float _d0 = read_f16_aligned(_bp0); \
            ushort2 _u0 = ushort2(*(device const packed_ushort2 *)(_bp0 + 2u + _iq * 4u)); \
            half4 _a_lo = half4(_u0.x & 0xFu, (_u0.x >> 8) & 0xFu, _u0.y & 0xFu, (_u0.y >> 8) & 0xFu); \
            half4 _a_hi = half4((_u0.x >> 4) & 0xFu, _u0.x >> 12, (_u0.y >> 4) & 0xFu, _u0.y >> 12); \
            float _d1 = 0.0f; \
            half4 _b_lo = half4(0.0h), _b_hi = half4(0.0h); \
            if ((HAS_R1)) { \
                device const uchar *_bp1 = (W1_ROW) + _boff; \
                _d1 = read_f16_aligned(_bp1); \
                ushort2 _u1 = ushort2(*(device const packed_ushort2 *)(_bp1 + 2u + _iq * 4u)); \
                _b_lo = half4(_u1.x & 0xFu, (_u1.x >> 8) & 0xFu, _u1.y & 0xFu, (_u1.y >> 8) & 0xFu); \
                _b_hi = half4((_u1.x >> 4) & 0xFu, _u1.x >> 12, (_u1.y >> 4) & 0xFu, _u1.y >> 12); \
            } \
            uint _x_off = _blk * 32u; \
            _Pragma("clang loop unroll(full)") \
            for (uint _tb = 0u; _tb < (NB); ++_tb) { \
                if (_tb < (TILE_B)) { \
                    device const float4 *_xp4 = (device const float4 *)((X_PTR) + ulong((B_BASE) + _tb) * ulong((COLS)) + _x_off); \
                    float4 _xl = _xp4[_iq]; \
                    float4 _xh = _xp4[_iq + 4u]; \
                    float _sx = ((_xl.x + _xl.y) + (_xl.z + _xl.w)) + ((_xh.x + _xh.y) + (_xh.z + _xh.w)); \
                    float _sq0 = dot4_exact(float4(_a_lo), _xl) + dot4_exact(float4(_a_hi), _xh); \
                    (ACC0)[_tb] = fma(_d0, fma(-8.0f, _sx, _sq0), (ACC0)[_tb]); \
                    if ((HAS_R1)) { \
                        float _sq1 = dot4_exact(float4(_b_lo), _xl) + dot4_exact(float4(_b_hi), _xh); \
                        (ACC1)[_tb] = fma(_d1, fma(-8.0f, _sx, _sq1), (ACC1)[_tb]); \
                    } \
                } \
            } \
        } \
    } while (0)

#define MATMUL_EPILOGUE_NR2(OUT_PTR, BIAS_PTR, ROWS, HAS_BIAS, ROW0, HAS_R1, B_BASE, TILE_B, ACC0, ACC1, LANE, NB) \
    do { \
        _Pragma("clang loop unroll(full)") \
        for (uint _tb = 0u; _tb < (NB); ++_tb) { \
            if (_tb < (TILE_B)) { \
                float _s0 = simd_sum((ACC0)[_tb]); \
                float _s1 = (HAS_R1) ? simd_sum((ACC1)[_tb]) : 0.0f; \
                if ((LANE) == 0u) { \
                    ulong _out_off = ulong((B_BASE) + _tb) * ulong((ROWS)) + ulong((ROW0)); \
                    if ((HAS_BIAS) != 0u) _s0 += (BIAS_PTR)[(ROW0)]; \
                    (OUT_PTR)[_out_off] = _s0; \
                    if ((HAS_R1)) { \
                        if ((HAS_BIAS) != 0u) _s1 += (BIAS_PTR)[(ROW0) + 1u]; \
                        (OUT_PTR)[_out_off + 1u] = _s1; \
                    } \
                } \
            } \
        } \
    } while (0)

#define GLU_NR2_EPILOGUE(OUT_PTR, ROWS, ROW, B_BASE, TILE_B, G_ACC, U_ACC, LANE, NB, ACT_FN) \
    do { \
        _Pragma("clang loop unroll(full)") \
        for (uint _tb = 0u; _tb < (NB); ++_tb) { \
            if (_tb < (TILE_B)) { \
                float _sg = simd_sum((G_ACC)[_tb]); \
                float _su = simd_sum((U_ACC)[_tb]); \
                if ((LANE) == 0u) { \
                    (OUT_PTR)[ulong((B_BASE) + _tb) * ulong((ROWS)) + ulong((ROW))] = ACT_FN(_sg) * _su; \
                } \
            } \
        } \
    } while (0)

kernel void matmul_q4_0(
    device const uchar *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant MatmulParams &p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint b_base = tg_id.y * 8u;
    if (b_base >= p.batch) return;
    uint tile_b = min(8u, p.batch - b_base);
    uint row_bytes = (p.cols / 32u) * 18u;

    if (n_sg == 4u) {
        uint row0 = tg_id.x * 8u + simd_id * 2u;
        if (row0 >= p.rows) return;
        bool has_r1 = (row0 + 1u) < p.rows;
        device const uchar *w0 = w + ulong(row0) * ulong(row_bytes);
        device const uchar *w1 = w0 + ulong(row_bytes);
        if (tile_b <= 2u) {
            float acc0[2] = {0.0f, 0.0f}, acc1[2] = {0.0f, 0.0f};
            Q4_0_BATCH_BODY_NR2(w0, w1, has_r1, x, p.cols, b_base, tile_b, lane, acc0, acc1, 2u);
            MATMUL_EPILOGUE_NR2(out, bias, p.rows, p.has_bias, row0, has_r1, b_base, tile_b, acc0, acc1, lane, 2u);
        } else if (tile_b <= 4u) {
            float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            Q4_0_BATCH_BODY_NR2(w0, w1, has_r1, x, p.cols, b_base, tile_b, lane, acc0, acc1, 4u);
            MATMUL_EPILOGUE_NR2(out, bias, p.rows, p.has_bias, row0, has_r1, b_base, tile_b, acc0, acc1, lane, 4u);
        } else if (tile_b <= 6u) {
            float acc0[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}, acc1[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            Q4_0_BATCH_BODY_NR2(w0, w1, has_r1, x, p.cols, b_base, tile_b, lane, acc0, acc1, 6u);
            MATMUL_EPILOGUE_NR2(out, bias, p.rows, p.has_bias, row0, has_r1, b_base, tile_b, acc0, acc1, lane, 6u);
        } else {
            float acc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}, acc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            Q4_0_BATCH_BODY_NR2(w0, w1, has_r1, x, p.cols, b_base, tile_b, lane, acc0, acc1, 8u);
            MATMUL_EPILOGUE_NR2(out, bias, p.rows, p.has_bias, row0, has_r1, b_base, tile_b, acc0, acc1, lane, 8u);
        }
        return;
    }

    uint row = tg_id.x * n_sg + simd_id;
    if (row >= p.rows) return;
    device const uchar *w_row = w + ulong(row) * ulong(row_bytes);

    if (tile_b <= 2u) {
        float acc[2] = {0.0f, 0.0f};
        Q4_0_BATCH_BODY(w_row, x, p.cols, b_base, tile_b, lane, acc, 2u);
        MATMUL_EPILOGUE_N(out, bias, p.rows, p.has_bias, row, b_base, tile_b, acc, lane, 2u);
    } else if (tile_b <= 4u) {
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        Q4_0_BATCH_BODY(w_row, x, p.cols, b_base, tile_b, lane, acc, 4u);
        MATMUL_EPILOGUE_N(out, bias, p.rows, p.has_bias, row, b_base, tile_b, acc, lane, 4u);
    } else if (tile_b <= 6u) {
        float acc[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        Q4_0_BATCH_BODY(w_row, x, p.cols, b_base, tile_b, lane, acc, 6u);
        MATMUL_EPILOGUE_N(out, bias, p.rows, p.has_bias, row, b_base, tile_b, acc, lane, 6u);
    } else {
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        Q4_0_BATCH_BODY(w_row, x, p.cols, b_base, tile_b, lane, acc, 8u);
        MATMUL_EPILOGUE_N(out, bias, p.rows, p.has_bias, row, b_base, tile_b, acc, lane, 8u);
    }
}

kernel void matmul_qkv_q4_0(
    device const uchar *wq [[buffer(0)]],
    device const uchar *wk [[buffer(1)]],
    device const uchar *wv [[buffer(2)]],
    device const float *x [[buffer(3)]],
    device const float *norms [[buffer(4)]],
    device float *out_q [[buffer(5)]],
    device float *out_k [[buffer(6)]],
    device float *out_v [[buffer(7)]],
    constant QkvMatmulParams &p [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint b_base = tg_id.y * 8u;
    if (b_base >= p.batch) return;
    uint tile_b = min(8u, p.batch - b_base);

    uint q_tgs = (p.q_rows + 7u) >> 3;
    uint k_tgs = (p.k_rows + 7u) >> 3;
    device const uchar *w;
    device const float *bias;
    device float *out;
    uint rows, has_bias, local_tg;
    if (tg_id.x < q_tgs) {
        w = wq; bias = norms + p.bq_f32_off; out = out_q;
        rows = p.q_rows; has_bias = p.has_bq; local_tg = tg_id.x;
    } else if (tg_id.x < q_tgs + k_tgs) {
        w = wk; bias = norms + p.bk_f32_off; out = out_k;
        rows = p.k_rows; has_bias = p.has_bk; local_tg = tg_id.x - q_tgs;
    } else {
        w = wv; bias = norms + p.bv_f32_off; out = out_v;
        rows = p.v_rows; has_bias = p.has_bv; local_tg = tg_id.x - q_tgs - k_tgs;
    }
    uint row_bytes = (p.cols / 32u) * 18u;

    if (n_sg == 4u) {
        uint row0 = local_tg * 8u + simd_id * 2u;
        if (row0 >= rows) return;
        bool has_r1 = (row0 + 1u) < rows;
        device const uchar *w0 = w + ulong(row0) * ulong(row_bytes);
        device const uchar *w1 = w0 + ulong(row_bytes);
        if (tile_b <= 2u) {
            float acc0[2] = {0.0f, 0.0f}, acc1[2] = {0.0f, 0.0f};
            Q4_0_BATCH_BODY_NR2(w0, w1, has_r1, x, p.cols, b_base, tile_b, lane, acc0, acc1, 2u);
            MATMUL_EPILOGUE_NR2(out, bias, rows, has_bias, row0, has_r1, b_base, tile_b, acc0, acc1, lane, 2u);
        } else if (tile_b <= 4u) {
            float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            Q4_0_BATCH_BODY_NR2(w0, w1, has_r1, x, p.cols, b_base, tile_b, lane, acc0, acc1, 4u);
            MATMUL_EPILOGUE_NR2(out, bias, rows, has_bias, row0, has_r1, b_base, tile_b, acc0, acc1, lane, 4u);
        } else if (tile_b <= 6u) {
            float acc0[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}, acc1[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            Q4_0_BATCH_BODY_NR2(w0, w1, has_r1, x, p.cols, b_base, tile_b, lane, acc0, acc1, 6u);
            MATMUL_EPILOGUE_NR2(out, bias, rows, has_bias, row0, has_r1, b_base, tile_b, acc0, acc1, lane, 6u);
        } else {
            float acc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}, acc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            Q4_0_BATCH_BODY_NR2(w0, w1, has_r1, x, p.cols, b_base, tile_b, lane, acc0, acc1, 8u);
            MATMUL_EPILOGUE_NR2(out, bias, rows, has_bias, row0, has_r1, b_base, tile_b, acc0, acc1, lane, 8u);
        }
        return;
    }

    uint row = local_tg * 8u + simd_id;
    if (row >= rows) return;
    device const uchar *w_row = w + ulong(row) * ulong(row_bytes);

    if (tile_b <= 2u) {
        float acc[2] = {0.0f, 0.0f};
        Q4_0_BATCH_BODY(w_row, x, p.cols, b_base, tile_b, lane, acc, 2u);
        MATMUL_EPILOGUE_N(out, bias, rows, has_bias, row, b_base, tile_b, acc, lane, 2u);
    } else if (tile_b <= 4u) {
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        Q4_0_BATCH_BODY(w_row, x, p.cols, b_base, tile_b, lane, acc, 4u);
        MATMUL_EPILOGUE_N(out, bias, rows, has_bias, row, b_base, tile_b, acc, lane, 4u);
    } else if (tile_b <= 6u) {
        float acc[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        Q4_0_BATCH_BODY(w_row, x, p.cols, b_base, tile_b, lane, acc, 6u);
        MATMUL_EPILOGUE_N(out, bias, rows, has_bias, row, b_base, tile_b, acc, lane, 6u);
    } else {
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        Q4_0_BATCH_BODY(w_row, x, p.cols, b_base, tile_b, lane, acc, 8u);
        MATMUL_EPILOGUE_N(out, bias, rows, has_bias, row, b_base, tile_b, acc, lane, 8u);
    }
}

#define DEFINE_GLU_Q4_0_B1(NAME, ACT_FN) \
kernel void NAME( \
    device const uchar *w_gate [[buffer(0)]], \
    device const uchar *w_up [[buffer(1)]], \
    device const float *x [[buffer(2)]], \
    device float *out [[buffer(3)]], \
    constant MatmulParams &p [[buffer(4)]], \
    uint2 tg_id [[threadgroup_position_in_grid]], \
    uint simd_id [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]] \
) { \
    uint row0 = tg_id.x * 8u + simd_id * 2u; \
    if (row0 >= p.rows) return; \
    uint row1 = row0 + 1u; \
    bool has_r1 = row1 < p.rows; \
    uint n_blk = p.cols / 32u; \
    uint row_bytes = n_blk * 18u; \
    device const uchar *gr0 = w_gate + ulong(row0) * ulong(row_bytes); \
    device const uchar *ur0 = w_up + ulong(row0) * ulong(row_bytes); \
    uint iq = lane & 3u; \
    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f; \
    for (uint blk = lane >> 2; blk < n_blk; blk += 8u) { \
        device const float4 *xp4 = (device const float4 *)(x + blk * 32u); \
        float4 xl = xp4[iq]; \
        float4 xh = xp4[iq + 4u]; \
        float sx = ((xl.x + xl.y) + (xl.z + xl.w)) + ((xh.x + xh.y) + (xh.z + xh.w)); \
        uint boff = blk * 18u; \
        g0 = q4_0_blk_dot(gr0 + boff, iq, xl, xh, sx, g0); \
        u0 = q4_0_blk_dot(ur0 + boff, iq, xl, xh, sx, u0); \
        if (has_r1) { \
            g1 = q4_0_blk_dot(gr0 + ulong(row_bytes) + boff, iq, xl, xh, sx, g1); \
            u1 = q4_0_blk_dot(ur0 + ulong(row_bytes) + boff, iq, xl, xh, sx, u1); \
        } \
    } \
    float sg0 = simd_sum(g0), su0 = simd_sum(u0); \
    float sg1 = simd_sum(g1), su1 = simd_sum(u1); \
    if (lane == 0u) { \
        out[row0] = ACT_FN(sg0) * su0; \
        if (has_r1) { \
            out[row1] = ACT_FN(sg1) * su1; \
        } \
    } \
}

DEFINE_GLU_Q4_0_B1(matmul_swiglu_q4_0_b1, silu_exact)
DEFINE_GLU_Q4_0_B1(matmul_geglu_q4_0_b1, gelu_tanh_exact)

#define GLU_BATCH_EPILOGUE(SH_GATE, OUT_PTR, ROWS, ROW, LOCAL_R, IS_UP, VALID_ROW, B_BASE, TILE_B, ACC, LANE, NB, ACT_FN) \
    do { \
        if ((IS_UP) == 0u && (VALID_ROW)) { \
            _Pragma("clang loop unroll(full)") \
            for (uint _tb = 0u; _tb < (NB); ++_tb) { \
                if (_tb < (TILE_B)) { \
                    float _sg = simd_sum((ACC)[_tb]); \
                    if ((LANE) == 0u) { \
                        (SH_GATE)[(LOCAL_R) * 8u + _tb] = _sg; \
                    } \
                } \
            } \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        if ((IS_UP) != 0u && (VALID_ROW)) { \
            _Pragma("clang loop unroll(full)") \
            for (uint _tb = 0u; _tb < (NB); ++_tb) { \
                if (_tb < (TILE_B)) { \
                    float _su = simd_sum((ACC)[_tb]); \
                    if ((LANE) == 0u) { \
                        float _sg = (SH_GATE)[(LOCAL_R) * 8u + _tb]; \
                        (OUT_PTR)[ulong((B_BASE) + _tb) * ulong((ROWS)) + ulong((ROW))] = ACT_FN(_sg) * _su; \
                    } \
                } \
            } \
        } \
    } while (0)

#define DEFINE_GLU_Q4_0_BATCH(NAME, ACT_FN) \
kernel void NAME( \
    device const uchar *w_gate [[buffer(0)]], \
    device const uchar *w_up [[buffer(1)]], \
    device const float *x [[buffer(2)]], \
    device float *out [[buffer(3)]], \
    constant MatmulParams &p [[buffer(4)]], \
    uint2 tg_id [[threadgroup_position_in_grid]], \
    uint simd_id [[simdgroup_index_in_threadgroup]], \
    uint n_sg [[simdgroups_per_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]] \
) { \
    uint b_base = tg_id.y * 8u; \
    if (b_base >= p.batch) return; \
    uint tile_b = min(8u, p.batch - b_base); \
    uint row_bytes = (p.cols / 32u) * 18u; \
    if (n_sg == 4u) { \
        uint row = tg_id.x * 4u + simd_id; \
        if (row >= p.rows) return; \
        device const uchar *wg_row = w_gate + ulong(row) * ulong(row_bytes); \
        device const uchar *wu_row = w_up + ulong(row) * ulong(row_bytes); \
        if (tile_b <= 2u) { \
            float g_acc[2] = {0.0f, 0.0f}, u_acc[2] = {0.0f, 0.0f}; \
            Q4_0_BATCH_BODY_NR2(wg_row, wu_row, true, x, p.cols, b_base, tile_b, lane, g_acc, u_acc, 2u); \
            GLU_NR2_EPILOGUE(out, p.rows, row, b_base, tile_b, g_acc, u_acc, lane, 2u, ACT_FN); \
        } else if (tile_b <= 4u) { \
            float g_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f}, u_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f}; \
            Q4_0_BATCH_BODY_NR2(wg_row, wu_row, true, x, p.cols, b_base, tile_b, lane, g_acc, u_acc, 4u); \
            GLU_NR2_EPILOGUE(out, p.rows, row, b_base, tile_b, g_acc, u_acc, lane, 4u, ACT_FN); \
        } else if (tile_b <= 6u) { \
            float g_acc[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}, u_acc[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}; \
            Q4_0_BATCH_BODY_NR2(wg_row, wu_row, true, x, p.cols, b_base, tile_b, lane, g_acc, u_acc, 6u); \
            GLU_NR2_EPILOGUE(out, p.rows, row, b_base, tile_b, g_acc, u_acc, lane, 6u, ACT_FN); \
        } else { \
            float g_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}, u_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}; \
            Q4_0_BATCH_BODY_NR2(wg_row, wu_row, true, x, p.cols, b_base, tile_b, lane, g_acc, u_acc, 8u); \
            GLU_NR2_EPILOGUE(out, p.rows, row, b_base, tile_b, g_acc, u_acc, lane, 8u, ACT_FN); \
        } \
        return; \
    } \
    uint is_up = simd_id >> 2; \
    uint local_r = simd_id & 3u; \
    uint row = tg_id.x * 4u + local_r; \
    bool valid_row = row < p.rows; \
    device const uchar *w_row = (is_up ? w_up : w_gate) + ulong(row) * ulong(row_bytes); \
    threadgroup float sh_gate[32u]; \
    if (tile_b <= 2u) { \
        float acc[2] = {0.0f, 0.0f}; \
        if (valid_row) { Q4_0_BATCH_BODY(w_row, x, p.cols, b_base, tile_b, lane, acc, 2u); } \
        GLU_BATCH_EPILOGUE(sh_gate, out, p.rows, row, local_r, is_up, valid_row, b_base, tile_b, acc, lane, 2u, ACT_FN); \
    } else if (tile_b <= 4u) { \
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f}; \
        if (valid_row) { Q4_0_BATCH_BODY(w_row, x, p.cols, b_base, tile_b, lane, acc, 4u); } \
        GLU_BATCH_EPILOGUE(sh_gate, out, p.rows, row, local_r, is_up, valid_row, b_base, tile_b, acc, lane, 4u, ACT_FN); \
    } else if (tile_b <= 6u) { \
        float acc[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}; \
        if (valid_row) { Q4_0_BATCH_BODY(w_row, x, p.cols, b_base, tile_b, lane, acc, 6u); } \
        GLU_BATCH_EPILOGUE(sh_gate, out, p.rows, row, local_r, is_up, valid_row, b_base, tile_b, acc, lane, 6u, ACT_FN); \
    } else { \
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}; \
        if (valid_row) { Q4_0_BATCH_BODY(w_row, x, p.cols, b_base, tile_b, lane, acc, 8u); } \
        GLU_BATCH_EPILOGUE(sh_gate, out, p.rows, row, local_r, is_up, valid_row, b_base, tile_b, acc, lane, 8u, ACT_FN); \
    } \
}

DEFINE_GLU_Q4_0_BATCH(matmul_swiglu_q4_0, silu_exact)
DEFINE_GLU_Q4_0_BATCH(matmul_geglu_q4_0, gelu_tanh_exact)

// ---------- Q8_0 (4 lanes / block) ----------

static inline void q8_0_b1_rows2(
    device const uchar *w,
    device const float *x,
    device const float *bias,
    device float *out,
    uint rows,
    uint cols,
    uint has_bias,
    uint row0,
    uint lane
) {
    if (row0 >= rows) return;
    uint row1 = row0 + 1u;
    bool has_r1 = row1 < rows;

    uint n_blk = cols / 32u;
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
        if (has_bias != 0u) s0 += bias[row0];
        out[row0] = s0;
        if (has_r1) {
            if (has_bias != 0u) s1 += bias[row1];
            out[row1] = s1;
        }
    }
}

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
    q8_0_b1_rows2(w, x, bias, out, p.rows, p.cols, p.has_bias, row0, lane);
}

kernel void matmul_qkv_q8_0_b1(
    device const uchar *wq [[buffer(0)]],
    device const uchar *wk [[buffer(1)]],
    device const uchar *wv [[buffer(2)]],
    device const float *x [[buffer(3)]],
    device const float *norms [[buffer(4)]],
    device float *out_q [[buffer(5)]],
    device float *out_k [[buffer(6)]],
    device float *out_v [[buffer(7)]],
    constant QkvMatmulParams &p [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint q_tgs = (p.q_rows + 7u) >> 3;
    uint k_tgs = (p.k_rows + 7u) >> 3;
    if (tg_id.x < q_tgs) {
        uint row0 = tg_id.x * 8u + simd_id * 2u;
        q8_0_b1_rows2(wq, x, norms + p.bq_f32_off, out_q, p.q_rows, p.cols, p.has_bq, row0, lane);
    } else if (tg_id.x < q_tgs + k_tgs) {
        uint row0 = (tg_id.x - q_tgs) * 8u + simd_id * 2u;
        q8_0_b1_rows2(wk, x, norms + p.bk_f32_off, out_k, p.k_rows, p.cols, p.has_bk, row0, lane);
    } else {
        uint row0 = (tg_id.x - q_tgs - k_tgs) * 8u + simd_id * 2u;
        q8_0_b1_rows2(wv, x, norms + p.bv_f32_off, out_v, p.v_rows, p.cols, p.has_bv, row0, lane);
    }
}

#define Q8_0_BATCH_BODY(W_ROW, X_PTR, COLS, B_BASE, TILE_B, LANE, ACC, NB) \
    do { \
        uint _n_blk = (COLS) / 32u; \
        uint _iq = (LANE) & 3u; \
        for (uint _blk = (LANE) >> 2; _blk < _n_blk; _blk += 8u) { \
            device const uchar *_bp = (W_ROW) + _blk * 34u; \
            float _d = read_f16_aligned(_bp); \
            ushort4 _u = ushort4(*(device const packed_ushort4 *)(_bp + 2u + _iq * 8u)); \
            half4 _w0 = half4(char(_u.x), char(_u.x >> 8), char(_u.y), char(_u.y >> 8)); \
            half4 _w1 = half4(char(_u.z), char(_u.z >> 8), char(_u.w), char(_u.w >> 8)); \
            uint _x_off = _blk * 32u; \
            _Pragma("clang loop unroll(full)") \
            for (uint _tb = 0u; _tb < (NB); ++_tb) { \
                if (_tb < (TILE_B)) { \
                    device const float4 *_xp4 = (device const float4 *)((X_PTR) + ulong((B_BASE) + _tb) * ulong((COLS)) + _x_off); \
                    float _sq = dot4_exact(float4(_w0), _xp4[_iq * 2u]) + dot4_exact(float4(_w1), _xp4[_iq * 2u + 1u]); \
                    (ACC)[_tb] = fma(_d, _sq, (ACC)[_tb]); \
                } \
            } \
        } \
    } while (0)

#define Q8_0_BATCH_BODY_NR2(W0_ROW, W1_ROW, HAS_R1, X_PTR, COLS, B_BASE, TILE_B, LANE, ACC0, ACC1, NB) \
    do { \
        uint _n_blk = (COLS) / 32u; \
        uint _iq = (LANE) & 3u; \
        for (uint _blk = (LANE) >> 2; _blk < _n_blk; _blk += 8u) { \
            uint _boff = _blk * 34u; \
            device const uchar *_bp0 = (W0_ROW) + _boff; \
            float _d0 = read_f16_aligned(_bp0); \
            ushort4 _u0 = ushort4(*(device const packed_ushort4 *)(_bp0 + 2u + _iq * 8u)); \
            half4 _a0 = half4(char(_u0.x), char(_u0.x >> 8), char(_u0.y), char(_u0.y >> 8)); \
            half4 _a1 = half4(char(_u0.z), char(_u0.z >> 8), char(_u0.w), char(_u0.w >> 8)); \
            float _d1 = 0.0f; \
            half4 _b0 = half4(0.0h), _b1 = half4(0.0h); \
            if ((HAS_R1)) { \
                device const uchar *_bp1 = (W1_ROW) + _boff; \
                _d1 = read_f16_aligned(_bp1); \
                ushort4 _u1 = ushort4(*(device const packed_ushort4 *)(_bp1 + 2u + _iq * 8u)); \
                _b0 = half4(char(_u1.x), char(_u1.x >> 8), char(_u1.y), char(_u1.y >> 8)); \
                _b1 = half4(char(_u1.z), char(_u1.z >> 8), char(_u1.w), char(_u1.w >> 8)); \
            } \
            uint _x_off = _blk * 32u; \
            _Pragma("clang loop unroll(full)") \
            for (uint _tb = 0u; _tb < (NB); ++_tb) { \
                if (_tb < (TILE_B)) { \
                    device const float4 *_xp4 = (device const float4 *)((X_PTR) + ulong((B_BASE) + _tb) * ulong((COLS)) + _x_off); \
                    float4 _x0 = _xp4[_iq * 2u]; \
                    float4 _x1 = _xp4[_iq * 2u + 1u]; \
                    float _sq0 = dot4_exact(float4(_a0), _x0) + dot4_exact(float4(_a1), _x1); \
                    (ACC0)[_tb] = fma(_d0, _sq0, (ACC0)[_tb]); \
                    if ((HAS_R1)) { \
                        float _sq1 = dot4_exact(float4(_b0), _x0) + dot4_exact(float4(_b1), _x1); \
                        (ACC1)[_tb] = fma(_d1, _sq1, (ACC1)[_tb]); \
                    } \
                } \
            } \
        } \
    } while (0)

kernel void matmul_q8_0(
    device const uchar *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant MatmulParams &p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint b_base = tg_id.y * 8u;
    if (b_base >= p.batch) return;
    uint tile_b = min(8u, p.batch - b_base);
    uint row_bytes = (p.cols / 32u) * 34u;

    if (n_sg == 4u) {
        uint row0 = tg_id.x * 8u + simd_id * 2u;
        if (row0 >= p.rows) return;
        bool has_r1 = (row0 + 1u) < p.rows;
        device const uchar *w0 = w + ulong(row0) * ulong(row_bytes);
        device const uchar *w1 = w0 + ulong(row_bytes);
        if (tile_b <= 2u) {
            float acc0[2] = {0.0f, 0.0f}, acc1[2] = {0.0f, 0.0f};
            Q8_0_BATCH_BODY_NR2(w0, w1, has_r1, x, p.cols, b_base, tile_b, lane, acc0, acc1, 2u);
            MATMUL_EPILOGUE_NR2(out, bias, p.rows, p.has_bias, row0, has_r1, b_base, tile_b, acc0, acc1, lane, 2u);
        } else if (tile_b <= 4u) {
            float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            Q8_0_BATCH_BODY_NR2(w0, w1, has_r1, x, p.cols, b_base, tile_b, lane, acc0, acc1, 4u);
            MATMUL_EPILOGUE_NR2(out, bias, p.rows, p.has_bias, row0, has_r1, b_base, tile_b, acc0, acc1, lane, 4u);
        } else if (tile_b <= 6u) {
            float acc0[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}, acc1[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            Q8_0_BATCH_BODY_NR2(w0, w1, has_r1, x, p.cols, b_base, tile_b, lane, acc0, acc1, 6u);
            MATMUL_EPILOGUE_NR2(out, bias, p.rows, p.has_bias, row0, has_r1, b_base, tile_b, acc0, acc1, lane, 6u);
        } else {
            float acc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}, acc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            Q8_0_BATCH_BODY_NR2(w0, w1, has_r1, x, p.cols, b_base, tile_b, lane, acc0, acc1, 8u);
            MATMUL_EPILOGUE_NR2(out, bias, p.rows, p.has_bias, row0, has_r1, b_base, tile_b, acc0, acc1, lane, 8u);
        }
        return;
    }

    uint row = tg_id.x * n_sg + simd_id;
    if (row >= p.rows) return;
    device const uchar *w_row = w + ulong(row) * ulong(row_bytes);

    if (tile_b <= 2u) {
        float acc[2] = {0.0f, 0.0f};
        Q8_0_BATCH_BODY(w_row, x, p.cols, b_base, tile_b, lane, acc, 2u);
        MATMUL_EPILOGUE_N(out, bias, p.rows, p.has_bias, row, b_base, tile_b, acc, lane, 2u);
    } else if (tile_b <= 4u) {
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        Q8_0_BATCH_BODY(w_row, x, p.cols, b_base, tile_b, lane, acc, 4u);
        MATMUL_EPILOGUE_N(out, bias, p.rows, p.has_bias, row, b_base, tile_b, acc, lane, 4u);
    } else if (tile_b <= 6u) {
        float acc[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        Q8_0_BATCH_BODY(w_row, x, p.cols, b_base, tile_b, lane, acc, 6u);
        MATMUL_EPILOGUE_N(out, bias, p.rows, p.has_bias, row, b_base, tile_b, acc, lane, 6u);
    } else {
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        Q8_0_BATCH_BODY(w_row, x, p.cols, b_base, tile_b, lane, acc, 8u);
        MATMUL_EPILOGUE_N(out, bias, p.rows, p.has_bias, row, b_base, tile_b, acc, lane, 8u);
    }
}

kernel void matmul_qkv_q8_0(
    device const uchar *wq [[buffer(0)]],
    device const uchar *wk [[buffer(1)]],
    device const uchar *wv [[buffer(2)]],
    device const float *x [[buffer(3)]],
    device const float *norms [[buffer(4)]],
    device float *out_q [[buffer(5)]],
    device float *out_k [[buffer(6)]],
    device float *out_v [[buffer(7)]],
    constant QkvMatmulParams &p [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint b_base = tg_id.y * 8u;
    if (b_base >= p.batch) return;
    uint tile_b = min(8u, p.batch - b_base);

    uint q_tgs = (p.q_rows + 7u) >> 3;
    uint k_tgs = (p.k_rows + 7u) >> 3;
    device const uchar *w;
    device const float *bias;
    device float *out;
    uint rows, has_bias, local_tg;
    if (tg_id.x < q_tgs) {
        w = wq; bias = norms + p.bq_f32_off; out = out_q;
        rows = p.q_rows; has_bias = p.has_bq; local_tg = tg_id.x;
    } else if (tg_id.x < q_tgs + k_tgs) {
        w = wk; bias = norms + p.bk_f32_off; out = out_k;
        rows = p.k_rows; has_bias = p.has_bk; local_tg = tg_id.x - q_tgs;
    } else {
        w = wv; bias = norms + p.bv_f32_off; out = out_v;
        rows = p.v_rows; has_bias = p.has_bv; local_tg = tg_id.x - q_tgs - k_tgs;
    }
    uint row_bytes = (p.cols / 32u) * 34u;

    if (n_sg == 4u) {
        uint row0 = local_tg * 8u + simd_id * 2u;
        if (row0 >= rows) return;
        bool has_r1 = (row0 + 1u) < rows;
        device const uchar *w0 = w + ulong(row0) * ulong(row_bytes);
        device const uchar *w1 = w0 + ulong(row_bytes);
        if (tile_b <= 2u) {
            float acc0[2] = {0.0f, 0.0f}, acc1[2] = {0.0f, 0.0f};
            Q8_0_BATCH_BODY_NR2(w0, w1, has_r1, x, p.cols, b_base, tile_b, lane, acc0, acc1, 2u);
            MATMUL_EPILOGUE_NR2(out, bias, rows, has_bias, row0, has_r1, b_base, tile_b, acc0, acc1, lane, 2u);
        } else if (tile_b <= 4u) {
            float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            Q8_0_BATCH_BODY_NR2(w0, w1, has_r1, x, p.cols, b_base, tile_b, lane, acc0, acc1, 4u);
            MATMUL_EPILOGUE_NR2(out, bias, rows, has_bias, row0, has_r1, b_base, tile_b, acc0, acc1, lane, 4u);
        } else if (tile_b <= 6u) {
            float acc0[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}, acc1[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            Q8_0_BATCH_BODY_NR2(w0, w1, has_r1, x, p.cols, b_base, tile_b, lane, acc0, acc1, 6u);
            MATMUL_EPILOGUE_NR2(out, bias, rows, has_bias, row0, has_r1, b_base, tile_b, acc0, acc1, lane, 6u);
        } else {
            float acc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}, acc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            Q8_0_BATCH_BODY_NR2(w0, w1, has_r1, x, p.cols, b_base, tile_b, lane, acc0, acc1, 8u);
            MATMUL_EPILOGUE_NR2(out, bias, rows, has_bias, row0, has_r1, b_base, tile_b, acc0, acc1, lane, 8u);
        }
        return;
    }

    uint row = local_tg * 8u + simd_id;
    if (row >= rows) return;
    device const uchar *w_row = w + ulong(row) * ulong(row_bytes);

    if (tile_b <= 2u) {
        float acc[2] = {0.0f, 0.0f};
        Q8_0_BATCH_BODY(w_row, x, p.cols, b_base, tile_b, lane, acc, 2u);
        MATMUL_EPILOGUE_N(out, bias, rows, has_bias, row, b_base, tile_b, acc, lane, 2u);
    } else if (tile_b <= 4u) {
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        Q8_0_BATCH_BODY(w_row, x, p.cols, b_base, tile_b, lane, acc, 4u);
        MATMUL_EPILOGUE_N(out, bias, rows, has_bias, row, b_base, tile_b, acc, lane, 4u);
    } else if (tile_b <= 6u) {
        float acc[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        Q8_0_BATCH_BODY(w_row, x, p.cols, b_base, tile_b, lane, acc, 6u);
        MATMUL_EPILOGUE_N(out, bias, rows, has_bias, row, b_base, tile_b, acc, lane, 6u);
    } else {
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        Q8_0_BATCH_BODY(w_row, x, p.cols, b_base, tile_b, lane, acc, 8u);
        MATMUL_EPILOGUE_N(out, bias, rows, has_bias, row, b_base, tile_b, acc, lane, 8u);
    }
}

#define DEFINE_GLU_Q8_0_B1(NAME, ACT_FN) \
kernel void NAME( \
    device const uchar *w_gate [[buffer(0)]], \
    device const uchar *w_up [[buffer(1)]], \
    device const float *x [[buffer(2)]], \
    device float *out [[buffer(3)]], \
    constant MatmulParams &p [[buffer(4)]], \
    uint2 tg_id [[threadgroup_position_in_grid]], \
    uint simd_id [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]] \
) { \
    uint row0 = tg_id.x * 8u + simd_id * 2u; \
    if (row0 >= p.rows) return; \
    uint row1 = row0 + 1u; \
    bool has_r1 = row1 < p.rows; \
    uint n_blk = p.cols / 32u; \
    uint row_bytes = n_blk * 34u; \
    device const uchar *gr0 = w_gate + ulong(row0) * ulong(row_bytes); \
    device const uchar *ur0 = w_up + ulong(row0) * ulong(row_bytes); \
    uint iq = lane & 3u; \
    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f; \
    for (uint blk = lane >> 2; blk < n_blk; blk += 8u) { \
        device const float4 *xp4 = (device const float4 *)(x + blk * 32u); \
        float4 x0 = xp4[iq * 2u]; \
        float4 x1 = xp4[iq * 2u + 1u]; \
        uint boff = blk * 34u; \
        g0 = q8_0_blk_dot(gr0 + boff, iq, x0, x1, g0); \
        u0 = q8_0_blk_dot(ur0 + boff, iq, x0, x1, u0); \
        if (has_r1) { \
            g1 = q8_0_blk_dot(gr0 + ulong(row_bytes) + boff, iq, x0, x1, g1); \
            u1 = q8_0_blk_dot(ur0 + ulong(row_bytes) + boff, iq, x0, x1, u1); \
        } \
    } \
    float sg0 = simd_sum(g0), su0 = simd_sum(u0); \
    float sg1 = simd_sum(g1), su1 = simd_sum(u1); \
    if (lane == 0u) { \
        out[row0] = ACT_FN(sg0) * su0; \
        if (has_r1) { \
            out[row1] = ACT_FN(sg1) * su1; \
        } \
    } \
}

DEFINE_GLU_Q8_0_B1(matmul_swiglu_q8_0_b1, silu_exact)
DEFINE_GLU_Q8_0_B1(matmul_geglu_q8_0_b1, gelu_tanh_exact)

#define DEFINE_GLU_Q8_0_BATCH(NAME, ACT_FN) \
kernel void NAME( \
    device const uchar *w_gate [[buffer(0)]], \
    device const uchar *w_up [[buffer(1)]], \
    device const float *x [[buffer(2)]], \
    device float *out [[buffer(3)]], \
    constant MatmulParams &p [[buffer(4)]], \
    uint2 tg_id [[threadgroup_position_in_grid]], \
    uint simd_id [[simdgroup_index_in_threadgroup]], \
    uint n_sg [[simdgroups_per_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]] \
) { \
    uint b_base = tg_id.y * 8u; \
    if (b_base >= p.batch) return; \
    uint tile_b = min(8u, p.batch - b_base); \
    uint row_bytes = (p.cols / 32u) * 34u; \
    if (n_sg == 4u) { \
        uint row = tg_id.x * 4u + simd_id; \
        if (row >= p.rows) return; \
        device const uchar *wg_row = w_gate + ulong(row) * ulong(row_bytes); \
        device const uchar *wu_row = w_up + ulong(row) * ulong(row_bytes); \
        if (tile_b <= 2u) { \
            float g_acc[2] = {0.0f, 0.0f}, u_acc[2] = {0.0f, 0.0f}; \
            Q8_0_BATCH_BODY_NR2(wg_row, wu_row, true, x, p.cols, b_base, tile_b, lane, g_acc, u_acc, 2u); \
            GLU_NR2_EPILOGUE(out, p.rows, row, b_base, tile_b, g_acc, u_acc, lane, 2u, ACT_FN); \
        } else if (tile_b <= 4u) { \
            float g_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f}, u_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f}; \
            Q8_0_BATCH_BODY_NR2(wg_row, wu_row, true, x, p.cols, b_base, tile_b, lane, g_acc, u_acc, 4u); \
            GLU_NR2_EPILOGUE(out, p.rows, row, b_base, tile_b, g_acc, u_acc, lane, 4u, ACT_FN); \
        } else if (tile_b <= 6u) { \
            float g_acc[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}, u_acc[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}; \
            Q8_0_BATCH_BODY_NR2(wg_row, wu_row, true, x, p.cols, b_base, tile_b, lane, g_acc, u_acc, 6u); \
            GLU_NR2_EPILOGUE(out, p.rows, row, b_base, tile_b, g_acc, u_acc, lane, 6u, ACT_FN); \
        } else { \
            float g_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}, u_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}; \
            Q8_0_BATCH_BODY_NR2(wg_row, wu_row, true, x, p.cols, b_base, tile_b, lane, g_acc, u_acc, 8u); \
            GLU_NR2_EPILOGUE(out, p.rows, row, b_base, tile_b, g_acc, u_acc, lane, 8u, ACT_FN); \
        } \
        return; \
    } \
    uint is_up = simd_id >> 2; \
    uint local_r = simd_id & 3u; \
    uint row = tg_id.x * 4u + local_r; \
    bool valid_row = row < p.rows; \
    device const uchar *w_row = (is_up ? w_up : w_gate) + ulong(row) * ulong(row_bytes); \
    threadgroup float sh_gate[32u]; \
    if (tile_b <= 2u) { \
        float acc[2] = {0.0f, 0.0f}; \
        if (valid_row) { Q8_0_BATCH_BODY(w_row, x, p.cols, b_base, tile_b, lane, acc, 2u); } \
        GLU_BATCH_EPILOGUE(sh_gate, out, p.rows, row, local_r, is_up, valid_row, b_base, tile_b, acc, lane, 2u, ACT_FN); \
    } else if (tile_b <= 4u) { \
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f}; \
        if (valid_row) { Q8_0_BATCH_BODY(w_row, x, p.cols, b_base, tile_b, lane, acc, 4u); } \
        GLU_BATCH_EPILOGUE(sh_gate, out, p.rows, row, local_r, is_up, valid_row, b_base, tile_b, acc, lane, 4u, ACT_FN); \
    } else if (tile_b <= 6u) { \
        float acc[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}; \
        if (valid_row) { Q8_0_BATCH_BODY(w_row, x, p.cols, b_base, tile_b, lane, acc, 6u); } \
        GLU_BATCH_EPILOGUE(sh_gate, out, p.rows, row, local_r, is_up, valid_row, b_base, tile_b, acc, lane, 6u, ACT_FN); \
    } else { \
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}; \
        if (valid_row) { Q8_0_BATCH_BODY(w_row, x, p.cols, b_base, tile_b, lane, acc, 8u); } \
        GLU_BATCH_EPILOGUE(sh_gate, out, p.rows, row, local_r, is_up, valid_row, b_base, tile_b, acc, lane, 8u, ACT_FN); \
    } \
}

DEFINE_GLU_Q8_0_BATCH(matmul_swiglu_q8_0, silu_exact)
DEFINE_GLU_Q8_0_BATCH(matmul_geglu_q8_0, gelu_tanh_exact)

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
        #pragma clang loop unroll(full)
        for (uint tb = 0u; tb < 8u; ++tb) {
            if (tb < tile_b) {
                device const float *xp = x + ulong(b_base + tb) * ulong(p.cols) + x_off;
                float s = 0.0f;
                for (uint j = 0u; j < 32u; ++j) {
                    s = fma(wv[j], xp[j], s);
                }
                acc[tb] += s;
            }
        }
    }
    MATMUL_EPILOGUE(out, bias, p, row, b_base, tile_b, acc, lane);
}

// ---------- Q4_K (16 lanes / super-block) ----------

static inline void q4_k_b1_rows2(
    device const uchar *w,
    device const float *x,
    device const float *bias,
    device float *out,
    uint rows,
    uint cols,
    uint has_bias,
    uint row0,
    uint lane
) {
    if (row0 >= rows) return;
    uint row1 = row0 + 1u;
    bool has_r1 = row1 < rows;

    uint n_sb = cols / 256u;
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
        if (has_bias != 0u) s0 += bias[row0];
        out[row0] = s0;
        if (has_r1) {
            if (has_bias != 0u) s1 += bias[row1];
            out[row1] = s1;
        }
    }
}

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
    q4_k_b1_rows2(w, x, bias, out, p.rows, p.cols, p.has_bias, row0, lane);
}

kernel void matmul_qkv_q4_k_b1(
    device const uchar *wq [[buffer(0)]],
    device const uchar *wk [[buffer(1)]],
    device const uchar *wv [[buffer(2)]],
    device const float *x [[buffer(3)]],
    device const float *norms [[buffer(4)]],
    device float *out_q [[buffer(5)]],
    device float *out_k [[buffer(6)]],
    device float *out_v [[buffer(7)]],
    constant QkvMatmulParams &p [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint q_tgs = (p.q_rows + 7u) >> 3;
    uint k_tgs = (p.k_rows + 7u) >> 3;
    if (tg_id.x < q_tgs) {
        uint row0 = tg_id.x * 8u + simd_id * 2u;
        q4_k_b1_rows2(wq, x, norms + p.bq_f32_off, out_q, p.q_rows, p.cols, p.has_bq, row0, lane);
    } else if (tg_id.x < q_tgs + k_tgs) {
        uint row0 = (tg_id.x - q_tgs) * 8u + simd_id * 2u;
        q4_k_b1_rows2(wk, x, norms + p.bk_f32_off, out_k, p.k_rows, p.cols, p.has_bk, row0, lane);
    } else {
        uint row0 = (tg_id.x - q_tgs - k_tgs) * 8u + simd_id * 2u;
        q4_k_b1_rows2(wv, x, norms + p.bv_f32_off, out_v, p.v_rows, p.cols, p.has_bv, row0, lane);
    }
}

#define Q4_K_BATCH_BODY(W_ROW, X_PTR, COLS, B_BASE, TILE_B, LANE, ACC, NB) \
    do { \
        uint _n_sb = (COLS) / 256u; \
        uint _sub16 = (LANE) & 15u; \
        uint _sub = _sub16 >> 1; \
        uint _half16 = _sub16 & 1u; \
        uint _c = _sub >> 1; \
        uint _shift = (_sub & 1u) * 4u; \
        for (uint _sb = (LANE) >> 4; _sb < _n_sb; _sb += 2u) { \
            device const uchar *_bp = (W_ROW) + _sb * 144u; \
            uint4 _hdr = uint4(*(device const packed_uint4 *)_bp); \
            uchar2 _sm = get_scale_min_k4_hdr(_sub, _hdr); \
            half2 _dm = as_type<half2>(_hdr.x); \
            float _ds = float(_dm.x) * float(_sm.x); \
            float _mn = float(_dm.y) * float(_sm.y); \
            uint4 _qv = uint4(*(device const packed_uint4 *)(_bp + 16u + _c * 32u + _half16 * 16u)) >> _shift; \
            half4 _w0 = half4(_qv.x & 0xFu, (_qv.x >> 8) & 0xFu, (_qv.x >> 16) & 0xFu, (_qv.x >> 24) & 0xFu); \
            half4 _w1 = half4(_qv.y & 0xFu, (_qv.y >> 8) & 0xFu, (_qv.y >> 16) & 0xFu, (_qv.y >> 24) & 0xFu); \
            half4 _w2 = half4(_qv.z & 0xFu, (_qv.z >> 8) & 0xFu, (_qv.z >> 16) & 0xFu, (_qv.z >> 24) & 0xFu); \
            half4 _w3 = half4(_qv.w & 0xFu, (_qv.w >> 8) & 0xFu, (_qv.w >> 16) & 0xFu, (_qv.w >> 24) & 0xFu); \
            uint _x_off = _sb * 256u + _sub16 * 16u; \
            _Pragma("clang loop unroll(full)") \
            for (uint _tb = 0u; _tb < (NB); ++_tb) { \
                if (_tb < (TILE_B)) { \
                    device const float4 *_xp4 = (device const float4 *)((X_PTR) + ulong((B_BASE) + _tb) * ulong((COLS)) + _x_off); \
                    float4 _xv = _xp4[0]; \
                    float _sx = (_xv.x + _xv.y) + (_xv.z + _xv.w); \
                    float _sq = dot4_exact(float4(_w0), _xv); \
                    _xv = _xp4[1]; \
                    _sx += (_xv.x + _xv.y) + (_xv.z + _xv.w); \
                    _sq += dot4_exact(float4(_w1), _xv); \
                    _xv = _xp4[2]; \
                    _sx += (_xv.x + _xv.y) + (_xv.z + _xv.w); \
                    _sq += dot4_exact(float4(_w2), _xv); \
                    _xv = _xp4[3]; \
                    _sx += (_xv.x + _xv.y) + (_xv.z + _xv.w); \
                    _sq += dot4_exact(float4(_w3), _xv); \
                    (ACC)[_tb] = fma(_ds, _sq, fma(-_mn, _sx, (ACC)[_tb])); \
                } \
            } \
        } \
    } while (0)

#define Q4_K_BATCH_BODY_NR2(W0_ROW, W1_ROW, HAS_R1, X_PTR, COLS, B_BASE, TILE_B, LANE, ACC0, ACC1, NB) \
    do { \
        uint _n_sb = (COLS) / 256u; \
        uint _sub16 = (LANE) & 15u; \
        uint _sub = _sub16 >> 1; \
        uint _half16 = _sub16 & 1u; \
        uint _c = _sub >> 1; \
        uint _shift = (_sub & 1u) * 4u; \
        for (uint _sb = (LANE) >> 4; _sb < _n_sb; _sb += 2u) { \
            uint _sboff = _sb * 144u; \
            device const uchar *_bp0 = (W0_ROW) + _sboff; \
            uint4 _h0 = uint4(*(device const packed_uint4 *)_bp0); \
            uchar2 _sm0 = get_scale_min_k4_hdr(_sub, _h0); \
            half2 _dm0 = as_type<half2>(_h0.x); \
            float _ds0 = float(_dm0.x) * float(_sm0.x); \
            float _mn0 = float(_dm0.y) * float(_sm0.y); \
            uint4 _q0 = uint4(*(device const packed_uint4 *)(_bp0 + 16u + _c * 32u + _half16 * 16u)) >> _shift; \
            half4 _a0 = half4(_q0.x & 0xFu, (_q0.x >> 8) & 0xFu, (_q0.x >> 16) & 0xFu, (_q0.x >> 24) & 0xFu); \
            half4 _a1 = half4(_q0.y & 0xFu, (_q0.y >> 8) & 0xFu, (_q0.y >> 16) & 0xFu, (_q0.y >> 24) & 0xFu); \
            half4 _a2 = half4(_q0.z & 0xFu, (_q0.z >> 8) & 0xFu, (_q0.z >> 16) & 0xFu, (_q0.z >> 24) & 0xFu); \
            half4 _a3 = half4(_q0.w & 0xFu, (_q0.w >> 8) & 0xFu, (_q0.w >> 16) & 0xFu, (_q0.w >> 24) & 0xFu); \
            float _ds1 = 0.0f, _mn1 = 0.0f; \
            half4 _b0 = half4(0.0h), _b1 = half4(0.0h), _b2 = half4(0.0h), _b3 = half4(0.0h); \
            if ((HAS_R1)) { \
                device const uchar *_bp1 = (W1_ROW) + _sboff; \
                uint4 _h1 = uint4(*(device const packed_uint4 *)_bp1); \
                uchar2 _sm1 = get_scale_min_k4_hdr(_sub, _h1); \
                half2 _dm1 = as_type<half2>(_h1.x); \
                _ds1 = float(_dm1.x) * float(_sm1.x); \
                _mn1 = float(_dm1.y) * float(_sm1.y); \
                uint4 _q1 = uint4(*(device const packed_uint4 *)(_bp1 + 16u + _c * 32u + _half16 * 16u)) >> _shift; \
                _b0 = half4(_q1.x & 0xFu, (_q1.x >> 8) & 0xFu, (_q1.x >> 16) & 0xFu, (_q1.x >> 24) & 0xFu); \
                _b1 = half4(_q1.y & 0xFu, (_q1.y >> 8) & 0xFu, (_q1.y >> 16) & 0xFu, (_q1.y >> 24) & 0xFu); \
                _b2 = half4(_q1.z & 0xFu, (_q1.z >> 8) & 0xFu, (_q1.z >> 16) & 0xFu, (_q1.z >> 24) & 0xFu); \
                _b3 = half4(_q1.w & 0xFu, (_q1.w >> 8) & 0xFu, (_q1.w >> 16) & 0xFu, (_q1.w >> 24) & 0xFu); \
            } \
            uint _x_off = _sb * 256u + _sub16 * 16u; \
            _Pragma("clang loop unroll(full)") \
            for (uint _tb = 0u; _tb < (NB); ++_tb) { \
                if (_tb < (TILE_B)) { \
                    device const float4 *_xp4 = (device const float4 *)((X_PTR) + ulong((B_BASE) + _tb) * ulong((COLS)) + _x_off); \
                    float4 _xv = _xp4[0]; \
                    float _sx = (_xv.x + _xv.y) + (_xv.z + _xv.w); \
                    float _sq0 = dot4_exact(float4(_a0), _xv); \
                    float _sq1 = (HAS_R1) ? dot4_exact(float4(_b0), _xv) : 0.0f; \
                    _xv = _xp4[1]; \
                    _sx += (_xv.x + _xv.y) + (_xv.z + _xv.w); \
                    _sq0 += dot4_exact(float4(_a1), _xv); \
                    if ((HAS_R1)) _sq1 += dot4_exact(float4(_b1), _xv); \
                    _xv = _xp4[2]; \
                    _sx += (_xv.x + _xv.y) + (_xv.z + _xv.w); \
                    _sq0 += dot4_exact(float4(_a2), _xv); \
                    if ((HAS_R1)) _sq1 += dot4_exact(float4(_b2), _xv); \
                    _xv = _xp4[3]; \
                    _sx += (_xv.x + _xv.y) + (_xv.z + _xv.w); \
                    _sq0 += dot4_exact(float4(_a3), _xv); \
                    if ((HAS_R1)) _sq1 += dot4_exact(float4(_b3), _xv); \
                    (ACC0)[_tb] = fma(_ds0, _sq0, fma(-_mn0, _sx, (ACC0)[_tb])); \
                    if ((HAS_R1)) (ACC1)[_tb] = fma(_ds1, _sq1, fma(-_mn1, _sx, (ACC1)[_tb])); \
                } \
            } \
        } \
    } while (0)

kernel void matmul_q4_k(
    device const uchar *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant MatmulParams &p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint b_base = tg_id.y * 8u;
    if (b_base >= p.batch) return;
    uint tile_b = min(8u, p.batch - b_base);
    uint row_bytes = (p.cols / 256u) * 144u;

    if (n_sg == 4u) {
        uint row0 = tg_id.x * 8u + simd_id * 2u;
        if (row0 >= p.rows) return;
        bool has_r1 = (row0 + 1u) < p.rows;
        device const uchar *w0 = w + ulong(row0) * ulong(row_bytes);
        device const uchar *w1 = w0 + ulong(row_bytes);
        if (tile_b <= 2u) {
            float acc0[2] = {0.0f, 0.0f}, acc1[2] = {0.0f, 0.0f};
            Q4_K_BATCH_BODY_NR2(w0, w1, has_r1, x, p.cols, b_base, tile_b, lane, acc0, acc1, 2u);
            MATMUL_EPILOGUE_NR2(out, bias, p.rows, p.has_bias, row0, has_r1, b_base, tile_b, acc0, acc1, lane, 2u);
        } else if (tile_b <= 4u) {
            float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            Q4_K_BATCH_BODY_NR2(w0, w1, has_r1, x, p.cols, b_base, tile_b, lane, acc0, acc1, 4u);
            MATMUL_EPILOGUE_NR2(out, bias, p.rows, p.has_bias, row0, has_r1, b_base, tile_b, acc0, acc1, lane, 4u);
        } else if (tile_b <= 6u) {
            float acc0[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}, acc1[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            Q4_K_BATCH_BODY_NR2(w0, w1, has_r1, x, p.cols, b_base, tile_b, lane, acc0, acc1, 6u);
            MATMUL_EPILOGUE_NR2(out, bias, p.rows, p.has_bias, row0, has_r1, b_base, tile_b, acc0, acc1, lane, 6u);
        } else {
            float acc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}, acc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            Q4_K_BATCH_BODY_NR2(w0, w1, has_r1, x, p.cols, b_base, tile_b, lane, acc0, acc1, 8u);
            MATMUL_EPILOGUE_NR2(out, bias, p.rows, p.has_bias, row0, has_r1, b_base, tile_b, acc0, acc1, lane, 8u);
        }
        return;
    }

    uint row = tg_id.x * n_sg + simd_id;
    if (row >= p.rows) return;
    device const uchar *w_row = w + ulong(row) * ulong(row_bytes);

    if (tile_b <= 2u) {
        float acc[2] = {0.0f, 0.0f};
        Q4_K_BATCH_BODY(w_row, x, p.cols, b_base, tile_b, lane, acc, 2u);
        MATMUL_EPILOGUE_N(out, bias, p.rows, p.has_bias, row, b_base, tile_b, acc, lane, 2u);
    } else if (tile_b <= 4u) {
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        Q4_K_BATCH_BODY(w_row, x, p.cols, b_base, tile_b, lane, acc, 4u);
        MATMUL_EPILOGUE_N(out, bias, p.rows, p.has_bias, row, b_base, tile_b, acc, lane, 4u);
    } else if (tile_b <= 6u) {
        float acc[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        Q4_K_BATCH_BODY(w_row, x, p.cols, b_base, tile_b, lane, acc, 6u);
        MATMUL_EPILOGUE_N(out, bias, p.rows, p.has_bias, row, b_base, tile_b, acc, lane, 6u);
    } else {
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        Q4_K_BATCH_BODY(w_row, x, p.cols, b_base, tile_b, lane, acc, 8u);
        MATMUL_EPILOGUE_N(out, bias, p.rows, p.has_bias, row, b_base, tile_b, acc, lane, 8u);
    }
}

kernel void matmul_qkv_q4_k(
    device const uchar *wq [[buffer(0)]],
    device const uchar *wk [[buffer(1)]],
    device const uchar *wv [[buffer(2)]],
    device const float *x [[buffer(3)]],
    device const float *norms [[buffer(4)]],
    device float *out_q [[buffer(5)]],
    device float *out_k [[buffer(6)]],
    device float *out_v [[buffer(7)]],
    constant QkvMatmulParams &p [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint b_base = tg_id.y * 8u;
    if (b_base >= p.batch) return;
    uint tile_b = min(8u, p.batch - b_base);

    uint q_tgs = (p.q_rows + 7u) >> 3;
    uint k_tgs = (p.k_rows + 7u) >> 3;
    device const uchar *w;
    device const float *bias;
    device float *out;
    uint rows, has_bias, local_tg;
    if (tg_id.x < q_tgs) {
        w = wq; bias = norms + p.bq_f32_off; out = out_q;
        rows = p.q_rows; has_bias = p.has_bq; local_tg = tg_id.x;
    } else if (tg_id.x < q_tgs + k_tgs) {
        w = wk; bias = norms + p.bk_f32_off; out = out_k;
        rows = p.k_rows; has_bias = p.has_bk; local_tg = tg_id.x - q_tgs;
    } else {
        w = wv; bias = norms + p.bv_f32_off; out = out_v;
        rows = p.v_rows; has_bias = p.has_bv; local_tg = tg_id.x - q_tgs - k_tgs;
    }
    uint row_bytes = (p.cols / 256u) * 144u;

    if (n_sg == 4u) {
        uint row0 = local_tg * 8u + simd_id * 2u;
        if (row0 >= rows) return;
        bool has_r1 = (row0 + 1u) < rows;
        device const uchar *w0 = w + ulong(row0) * ulong(row_bytes);
        device const uchar *w1 = w0 + ulong(row_bytes);
        if (tile_b <= 2u) {
            float acc0[2] = {0.0f, 0.0f}, acc1[2] = {0.0f, 0.0f};
            Q4_K_BATCH_BODY_NR2(w0, w1, has_r1, x, p.cols, b_base, tile_b, lane, acc0, acc1, 2u);
            MATMUL_EPILOGUE_NR2(out, bias, rows, has_bias, row0, has_r1, b_base, tile_b, acc0, acc1, lane, 2u);
        } else if (tile_b <= 4u) {
            float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            Q4_K_BATCH_BODY_NR2(w0, w1, has_r1, x, p.cols, b_base, tile_b, lane, acc0, acc1, 4u);
            MATMUL_EPILOGUE_NR2(out, bias, rows, has_bias, row0, has_r1, b_base, tile_b, acc0, acc1, lane, 4u);
        } else if (tile_b <= 6u) {
            float acc0[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}, acc1[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            Q4_K_BATCH_BODY_NR2(w0, w1, has_r1, x, p.cols, b_base, tile_b, lane, acc0, acc1, 6u);
            MATMUL_EPILOGUE_NR2(out, bias, rows, has_bias, row0, has_r1, b_base, tile_b, acc0, acc1, lane, 6u);
        } else {
            float acc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}, acc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            Q4_K_BATCH_BODY_NR2(w0, w1, has_r1, x, p.cols, b_base, tile_b, lane, acc0, acc1, 8u);
            MATMUL_EPILOGUE_NR2(out, bias, rows, has_bias, row0, has_r1, b_base, tile_b, acc0, acc1, lane, 8u);
        }
        return;
    }

    uint row = local_tg * 8u + simd_id;
    if (row >= rows) return;
    device const uchar *w_row = w + ulong(row) * ulong(row_bytes);

    if (tile_b <= 2u) {
        float acc[2] = {0.0f, 0.0f};
        Q4_K_BATCH_BODY(w_row, x, p.cols, b_base, tile_b, lane, acc, 2u);
        MATMUL_EPILOGUE_N(out, bias, rows, has_bias, row, b_base, tile_b, acc, lane, 2u);
    } else if (tile_b <= 4u) {
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        Q4_K_BATCH_BODY(w_row, x, p.cols, b_base, tile_b, lane, acc, 4u);
        MATMUL_EPILOGUE_N(out, bias, rows, has_bias, row, b_base, tile_b, acc, lane, 4u);
    } else if (tile_b <= 6u) {
        float acc[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        Q4_K_BATCH_BODY(w_row, x, p.cols, b_base, tile_b, lane, acc, 6u);
        MATMUL_EPILOGUE_N(out, bias, rows, has_bias, row, b_base, tile_b, acc, lane, 6u);
    } else {
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        Q4_K_BATCH_BODY(w_row, x, p.cols, b_base, tile_b, lane, acc, 8u);
        MATMUL_EPILOGUE_N(out, bias, rows, has_bias, row, b_base, tile_b, acc, lane, 8u);
    }
}

#define DEFINE_GLU_Q4_K_B1(NAME, ACT_FN) \
kernel void NAME( \
    device const uchar *w_gate [[buffer(0)]], \
    device const uchar *w_up [[buffer(1)]], \
    device const float *x [[buffer(2)]], \
    device float *out [[buffer(3)]], \
    constant MatmulParams &p [[buffer(4)]], \
    uint2 tg_id [[threadgroup_position_in_grid]], \
    uint simd_id [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]] \
) { \
    uint row0 = tg_id.x * 8u + simd_id * 2u; \
    if (row0 >= p.rows) return; \
    uint row1 = row0 + 1u; \
    bool has_r1 = row1 < p.rows; \
    uint n_sb = p.cols / 256u; \
    uint row_bytes = n_sb * 144u; \
    uint sub16 = lane & 15u; \
    uint sub = sub16 >> 1; \
    uint half16 = sub16 & 1u; \
    uint c = sub >> 1; \
    uint shift = (sub & 1u) * 4u; \
    device const uchar *gr0 = w_gate + ulong(row0) * ulong(row_bytes); \
    device const uchar *ur0 = w_up + ulong(row0) * ulong(row_bytes); \
    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f; \
    for (uint sb = lane >> 4; sb < n_sb; sb += 2u) { \
        device const float4 *xp4 = (device const float4 *)(x + sb * 256u + sub16 * 16u); \
        float4 x0 = xp4[0], x1 = xp4[1], x2 = xp4[2], x3 = xp4[3]; \
        float sx = ((x0.x + x0.y) + (x0.z + x0.w)) \
                 + ((x1.x + x1.y) + (x1.z + x1.w)) \
                 + ((x2.x + x2.y) + (x2.z + x2.w)) \
                 + ((x3.x + x3.y) + (x3.z + x3.w)); \
        uint sboff = sb * 144u; \
        g0 = q4_k_sb_dot(gr0 + sboff, sub, half16, c, shift, x0, x1, x2, x3, sx, g0); \
        u0 = q4_k_sb_dot(ur0 + sboff, sub, half16, c, shift, x0, x1, x2, x3, sx, u0); \
        if (has_r1) { \
            g1 = q4_k_sb_dot(gr0 + ulong(row_bytes) + sboff, sub, half16, c, shift, x0, x1, x2, x3, sx, g1); \
            u1 = q4_k_sb_dot(ur0 + ulong(row_bytes) + sboff, sub, half16, c, shift, x0, x1, x2, x3, sx, u1); \
        } \
    } \
    float sg0 = simd_sum(g0), su0 = simd_sum(u0); \
    float sg1 = simd_sum(g1), su1 = simd_sum(u1); \
    if (lane == 0u) { \
        out[row0] = ACT_FN(sg0) * su0; \
        if (has_r1) { \
            out[row1] = ACT_FN(sg1) * su1; \
        } \
    } \
}

DEFINE_GLU_Q4_K_B1(matmul_swiglu_q4_k_b1, silu_exact)
DEFINE_GLU_Q4_K_B1(matmul_geglu_q4_k_b1, gelu_tanh_exact)

#define DEFINE_GLU_Q4_K_BATCH(NAME, ACT_FN) \
kernel void NAME( \
    device const uchar *w_gate [[buffer(0)]], \
    device const uchar *w_up [[buffer(1)]], \
    device const float *x [[buffer(2)]], \
    device float *out [[buffer(3)]], \
    constant MatmulParams &p [[buffer(4)]], \
    uint2 tg_id [[threadgroup_position_in_grid]], \
    uint simd_id [[simdgroup_index_in_threadgroup]], \
    uint n_sg [[simdgroups_per_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]] \
) { \
    uint b_base = tg_id.y * 8u; \
    if (b_base >= p.batch) return; \
    uint tile_b = min(8u, p.batch - b_base); \
    uint row_bytes = (p.cols / 256u) * 144u; \
    if (n_sg == 4u) { \
        uint row = tg_id.x * 4u + simd_id; \
        if (row >= p.rows) return; \
        device const uchar *wg_row = w_gate + ulong(row) * ulong(row_bytes); \
        device const uchar *wu_row = w_up + ulong(row) * ulong(row_bytes); \
        if (tile_b <= 2u) { \
            float g_acc[2] = {0.0f, 0.0f}, u_acc[2] = {0.0f, 0.0f}; \
            Q4_K_BATCH_BODY_NR2(wg_row, wu_row, true, x, p.cols, b_base, tile_b, lane, g_acc, u_acc, 2u); \
            GLU_NR2_EPILOGUE(out, p.rows, row, b_base, tile_b, g_acc, u_acc, lane, 2u, ACT_FN); \
        } else if (tile_b <= 4u) { \
            float g_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f}, u_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f}; \
            Q4_K_BATCH_BODY_NR2(wg_row, wu_row, true, x, p.cols, b_base, tile_b, lane, g_acc, u_acc, 4u); \
            GLU_NR2_EPILOGUE(out, p.rows, row, b_base, tile_b, g_acc, u_acc, lane, 4u, ACT_FN); \
        } else if (tile_b <= 6u) { \
            float g_acc[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}, u_acc[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}; \
            Q4_K_BATCH_BODY_NR2(wg_row, wu_row, true, x, p.cols, b_base, tile_b, lane, g_acc, u_acc, 6u); \
            GLU_NR2_EPILOGUE(out, p.rows, row, b_base, tile_b, g_acc, u_acc, lane, 6u, ACT_FN); \
        } else { \
            float g_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}, u_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}; \
            Q4_K_BATCH_BODY_NR2(wg_row, wu_row, true, x, p.cols, b_base, tile_b, lane, g_acc, u_acc, 8u); \
            GLU_NR2_EPILOGUE(out, p.rows, row, b_base, tile_b, g_acc, u_acc, lane, 8u, ACT_FN); \
        } \
        return; \
    } \
    uint is_up = simd_id >> 2; \
    uint local_r = simd_id & 3u; \
    uint row = tg_id.x * 4u + local_r; \
    bool valid_row = row < p.rows; \
    device const uchar *w_row = (is_up ? w_up : w_gate) + ulong(row) * ulong(row_bytes); \
    threadgroup float sh_gate[32u]; \
    if (tile_b <= 2u) { \
        float acc[2] = {0.0f, 0.0f}; \
        if (valid_row) { Q4_K_BATCH_BODY(w_row, x, p.cols, b_base, tile_b, lane, acc, 2u); } \
        GLU_BATCH_EPILOGUE(sh_gate, out, p.rows, row, local_r, is_up, valid_row, b_base, tile_b, acc, lane, 2u, ACT_FN); \
    } else if (tile_b <= 4u) { \
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f}; \
        if (valid_row) { Q4_K_BATCH_BODY(w_row, x, p.cols, b_base, tile_b, lane, acc, 4u); } \
        GLU_BATCH_EPILOGUE(sh_gate, out, p.rows, row, local_r, is_up, valid_row, b_base, tile_b, acc, lane, 4u, ACT_FN); \
    } else if (tile_b <= 6u) { \
        float acc[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}; \
        if (valid_row) { Q4_K_BATCH_BODY(w_row, x, p.cols, b_base, tile_b, lane, acc, 6u); } \
        GLU_BATCH_EPILOGUE(sh_gate, out, p.rows, row, local_r, is_up, valid_row, b_base, tile_b, acc, lane, 6u, ACT_FN); \
    } else { \
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}; \
        if (valid_row) { Q4_K_BATCH_BODY(w_row, x, p.cols, b_base, tile_b, lane, acc, 8u); } \
        GLU_BATCH_EPILOGUE(sh_gate, out, p.rows, row, local_r, is_up, valid_row, b_base, tile_b, acc, lane, 8u, ACT_FN); \
    } \
}

DEFINE_GLU_Q4_K_BATCH(matmul_swiglu_q4_k, silu_exact)
DEFINE_GLU_Q4_K_BATCH(matmul_geglu_q4_k, gelu_tanh_exact)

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
        #pragma clang loop unroll(full)
        for (uint tb = 0u; tb < 8u; ++tb) {
            if (tb < tile_b) {
                device const float *xp = x + ulong(b_base + tb) * ulong(p.cols) + x_off;
                float s = 0.0f;
                for (uint l = 0u; l < 32u; ++l) {
                    s = fma(wv[l], xp[l], s);
                }
                acc[tb] += s;
            }
        }
    }
    MATMUL_EPILOGUE(out, bias, p, row, b_base, tile_b, acc, lane);
}

// ---------- Q6_K (16 lanes / super-block, 2-byte aligned packed_ushort4 loads) ----------

static inline void q6_k_b1_rows2(
    device const uchar *w,
    device const float *x,
    device const float *bias,
    device float *out,
    uint rows,
    uint cols,
    uint has_bias,
    uint row0,
    uint lane
) {
    if (row0 >= rows) return;
    uint row1 = row0 + 1u;
    bool has_r1 = row1 < rows;

    uint n_sb = cols / 256u;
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
        if (has_bias != 0u) s0 += bias[row0];
        out[row0] = s0;
        if (has_r1) {
            if (has_bias != 0u) s1 += bias[row1];
            out[row1] = s1;
        }
    }
}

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
    q6_k_b1_rows2(w, x, bias, out, p.rows, p.cols, p.has_bias, row0, lane);
}

kernel void matmul_qkv_q6_k_b1(
    device const uchar *wq [[buffer(0)]],
    device const uchar *wk [[buffer(1)]],
    device const uchar *wv [[buffer(2)]],
    device const float *x [[buffer(3)]],
    device const float *norms [[buffer(4)]],
    device float *out_q [[buffer(5)]],
    device float *out_k [[buffer(6)]],
    device float *out_v [[buffer(7)]],
    constant QkvMatmulParams &p [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint q_tgs = (p.q_rows + 7u) >> 3;
    uint k_tgs = (p.k_rows + 7u) >> 3;
    if (tg_id.x < q_tgs) {
        uint row0 = tg_id.x * 8u + simd_id * 2u;
        q6_k_b1_rows2(wq, x, norms + p.bq_f32_off, out_q, p.q_rows, p.cols, p.has_bq, row0, lane);
    } else if (tg_id.x < q_tgs + k_tgs) {
        uint row0 = (tg_id.x - q_tgs) * 8u + simd_id * 2u;
        q6_k_b1_rows2(wk, x, norms + p.bk_f32_off, out_k, p.k_rows, p.cols, p.has_bk, row0, lane);
    } else {
        uint row0 = (tg_id.x - q_tgs - k_tgs) * 8u + simd_id * 2u;
        q6_k_b1_rows2(wv, x, norms + p.bv_f32_off, out_v, p.v_rows, p.cols, p.has_bv, row0, lane);
    }
}

#define Q6_K_BATCH_BODY(W_ROW, X_PTR, COLS, B_BASE, TILE_B, LANE, ACC, NB) \
    do { \
        uint _n_sb = (COLS) / 256u; \
        uint _sub16 = (LANE) & 15u; \
        uint _h = _sub16 >> 3; \
        uint _qg = (_sub16 >> 1) & 3u; \
        uint _half16 = _sub16 & 1u; \
        uint _ql_base = _h * 64u + (_qg & 1u) * 32u + _half16 * 16u; \
        uint _ql_shift = (_qg >= 2u) ? 4u : 0u; \
        uint _qh_base = _h * 32u + _half16 * 16u; \
        uint _qh_shift = _qg * 2u; \
        for (uint _sb = (LANE) >> 4; _sb < _n_sb; _sb += 2u) { \
            device const uchar *_bp = (W_ROW) + _sb * 210u; \
            float _sc = read_f16_aligned(_bp + 208u) * float(char(_bp[192u + _sub16])); \
            ushort4 _qla = ushort4(*(device const packed_ushort4 *)(_bp + _ql_base)); \
            ushort4 _qlb = ushort4(*(device const packed_ushort4 *)(_bp + _ql_base + 8u)); \
            ushort4 _qha = ushort4(*(device const packed_ushort4 *)(_bp + 128u + _qh_base)); \
            ushort4 _qhb = ushort4(*(device const packed_ushort4 *)(_bp + 128u + _qh_base + 8u)); \
            half4 _w0 = half4(q6_k_unpack4(_qla.x, _qla.y, _qha.x, _qha.y, _ql_shift, _qh_shift)); \
            half4 _w1 = half4(q6_k_unpack4(_qla.z, _qla.w, _qha.z, _qha.w, _ql_shift, _qh_shift)); \
            half4 _w2 = half4(q6_k_unpack4(_qlb.x, _qlb.y, _qhb.x, _qhb.y, _ql_shift, _qh_shift)); \
            half4 _w3 = half4(q6_k_unpack4(_qlb.z, _qlb.w, _qhb.z, _qhb.w, _ql_shift, _qh_shift)); \
            uint _x_off = _sb * 256u + _sub16 * 16u; \
            _Pragma("clang loop unroll(full)") \
            for (uint _tb = 0u; _tb < (NB); ++_tb) { \
                if (_tb < (TILE_B)) { \
                    device const float4 *_xp4 = (device const float4 *)((X_PTR) + ulong((B_BASE) + _tb) * ulong((COLS)) + _x_off); \
                    float4 _xv = _xp4[0]; \
                    float _sx = (_xv.x + _xv.y) + (_xv.z + _xv.w); \
                    float _sq = dot4_exact(float4(_w0), _xv); \
                    _xv = _xp4[1]; \
                    _sx += (_xv.x + _xv.y) + (_xv.z + _xv.w); \
                    _sq += dot4_exact(float4(_w1), _xv); \
                    _xv = _xp4[2]; \
                    _sx += (_xv.x + _xv.y) + (_xv.z + _xv.w); \
                    _sq += dot4_exact(float4(_w2), _xv); \
                    _xv = _xp4[3]; \
                    _sx += (_xv.x + _xv.y) + (_xv.z + _xv.w); \
                    _sq += dot4_exact(float4(_w3), _xv); \
                    (ACC)[_tb] = fma(_sc, fma(-32.0f, _sx, _sq), (ACC)[_tb]); \
                } \
            } \
        } \
    } while (0)

#define Q6_K_BATCH_BODY_NR2(W0_ROW, W1_ROW, HAS_R1, X_PTR, COLS, B_BASE, TILE_B, LANE, ACC0, ACC1, NB) \
    do { \
        uint _n_sb = (COLS) / 256u; \
        uint _sub16 = (LANE) & 15u; \
        uint _h = _sub16 >> 3; \
        uint _qg = (_sub16 >> 1) & 3u; \
        uint _half16 = _sub16 & 1u; \
        uint _ql_base = _h * 64u + (_qg & 1u) * 32u + _half16 * 16u; \
        uint _ql_shift = (_qg >= 2u) ? 4u : 0u; \
        uint _qh_base = _h * 32u + _half16 * 16u; \
        uint _qh_shift = _qg * 2u; \
        for (uint _sb = (LANE) >> 4; _sb < _n_sb; _sb += 2u) { \
            uint _sboff = _sb * 210u; \
            device const uchar *_bp0 = (W0_ROW) + _sboff; \
            float _sc0 = read_f16_aligned(_bp0 + 208u) * float(char(_bp0[192u + _sub16])); \
            ushort4 _qla0 = ushort4(*(device const packed_ushort4 *)(_bp0 + _ql_base)); \
            ushort4 _qlb0 = ushort4(*(device const packed_ushort4 *)(_bp0 + _ql_base + 8u)); \
            ushort4 _qha0 = ushort4(*(device const packed_ushort4 *)(_bp0 + 128u + _qh_base)); \
            ushort4 _qhb0 = ushort4(*(device const packed_ushort4 *)(_bp0 + 128u + _qh_base + 8u)); \
            half4 _a0 = half4(q6_k_unpack4(_qla0.x, _qla0.y, _qha0.x, _qha0.y, _ql_shift, _qh_shift)); \
            half4 _a1 = half4(q6_k_unpack4(_qla0.z, _qla0.w, _qha0.z, _qha0.w, _ql_shift, _qh_shift)); \
            half4 _a2 = half4(q6_k_unpack4(_qlb0.x, _qlb0.y, _qhb0.x, _qhb0.y, _ql_shift, _qh_shift)); \
            half4 _a3 = half4(q6_k_unpack4(_qlb0.z, _qlb0.w, _qhb0.z, _qhb0.w, _ql_shift, _qh_shift)); \
            float _sc1 = 0.0f; \
            half4 _b0 = half4(0.0h), _b1 = half4(0.0h), _b2 = half4(0.0h), _b3 = half4(0.0h); \
            if ((HAS_R1)) { \
                device const uchar *_bp1 = (W1_ROW) + _sboff; \
                _sc1 = read_f16_aligned(_bp1 + 208u) * float(char(_bp1[192u + _sub16])); \
                ushort4 _qla1 = ushort4(*(device const packed_ushort4 *)(_bp1 + _ql_base)); \
                ushort4 _qlb1 = ushort4(*(device const packed_ushort4 *)(_bp1 + _ql_base + 8u)); \
                ushort4 _qha1 = ushort4(*(device const packed_ushort4 *)(_bp1 + 128u + _qh_base)); \
                ushort4 _qhb1 = ushort4(*(device const packed_ushort4 *)(_bp1 + 128u + _qh_base + 8u)); \
                _b0 = half4(q6_k_unpack4(_qla1.x, _qla1.y, _qha1.x, _qha1.y, _ql_shift, _qh_shift)); \
                _b1 = half4(q6_k_unpack4(_qla1.z, _qla1.w, _qha1.z, _qha1.w, _ql_shift, _qh_shift)); \
                _b2 = half4(q6_k_unpack4(_qlb1.x, _qlb1.y, _qhb1.x, _qhb1.y, _ql_shift, _qh_shift)); \
                _b3 = half4(q6_k_unpack4(_qlb1.z, _qlb1.w, _qhb1.z, _qhb1.w, _ql_shift, _qh_shift)); \
            } \
            uint _x_off = _sb * 256u + _sub16 * 16u; \
            _Pragma("clang loop unroll(full)") \
            for (uint _tb = 0u; _tb < (NB); ++_tb) { \
                if (_tb < (TILE_B)) { \
                    device const float4 *_xp4 = (device const float4 *)((X_PTR) + ulong((B_BASE) + _tb) * ulong((COLS)) + _x_off); \
                    float4 _xv = _xp4[0]; \
                    float _sx = (_xv.x + _xv.y) + (_xv.z + _xv.w); \
                    float _sq0 = dot4_exact(float4(_a0), _xv); \
                    float _sq1 = (HAS_R1) ? dot4_exact(float4(_b0), _xv) : 0.0f; \
                    _xv = _xp4[1]; \
                    _sx += (_xv.x + _xv.y) + (_xv.z + _xv.w); \
                    _sq0 += dot4_exact(float4(_a1), _xv); \
                    if ((HAS_R1)) _sq1 += dot4_exact(float4(_b1), _xv); \
                    _xv = _xp4[2]; \
                    _sx += (_xv.x + _xv.y) + (_xv.z + _xv.w); \
                    _sq0 += dot4_exact(float4(_a2), _xv); \
                    if ((HAS_R1)) _sq1 += dot4_exact(float4(_b2), _xv); \
                    _xv = _xp4[3]; \
                    _sx += (_xv.x + _xv.y) + (_xv.z + _xv.w); \
                    _sq0 += dot4_exact(float4(_a3), _xv); \
                    if ((HAS_R1)) _sq1 += dot4_exact(float4(_b3), _xv); \
                    (ACC0)[_tb] = fma(_sc0, fma(-32.0f, _sx, _sq0), (ACC0)[_tb]); \
                    if ((HAS_R1)) (ACC1)[_tb] = fma(_sc1, fma(-32.0f, _sx, _sq1), (ACC1)[_tb]); \
                } \
            } \
        } \
    } while (0)

kernel void matmul_q6_k(
    device const uchar *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant MatmulParams &p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint b_base = tg_id.y * 8u;
    if (b_base >= p.batch) return;
    uint tile_b = min(8u, p.batch - b_base);
    uint row_bytes = (p.cols / 256u) * 210u;

    if (n_sg == 4u) {
        uint row0 = tg_id.x * 8u + simd_id * 2u;
        if (row0 >= p.rows) return;
        bool has_r1 = (row0 + 1u) < p.rows;
        device const uchar *w0 = w + ulong(row0) * ulong(row_bytes);
        device const uchar *w1 = w0 + ulong(row_bytes);
        if (tile_b <= 2u) {
            float acc0[2] = {0.0f, 0.0f}, acc1[2] = {0.0f, 0.0f};
            Q6_K_BATCH_BODY_NR2(w0, w1, has_r1, x, p.cols, b_base, tile_b, lane, acc0, acc1, 2u);
            MATMUL_EPILOGUE_NR2(out, bias, p.rows, p.has_bias, row0, has_r1, b_base, tile_b, acc0, acc1, lane, 2u);
        } else if (tile_b <= 4u) {
            float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            Q6_K_BATCH_BODY_NR2(w0, w1, has_r1, x, p.cols, b_base, tile_b, lane, acc0, acc1, 4u);
            MATMUL_EPILOGUE_NR2(out, bias, p.rows, p.has_bias, row0, has_r1, b_base, tile_b, acc0, acc1, lane, 4u);
        } else if (tile_b <= 6u) {
            float acc0[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}, acc1[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            Q6_K_BATCH_BODY_NR2(w0, w1, has_r1, x, p.cols, b_base, tile_b, lane, acc0, acc1, 6u);
            MATMUL_EPILOGUE_NR2(out, bias, p.rows, p.has_bias, row0, has_r1, b_base, tile_b, acc0, acc1, lane, 6u);
        } else {
            float acc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}, acc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            Q6_K_BATCH_BODY_NR2(w0, w1, has_r1, x, p.cols, b_base, tile_b, lane, acc0, acc1, 8u);
            MATMUL_EPILOGUE_NR2(out, bias, p.rows, p.has_bias, row0, has_r1, b_base, tile_b, acc0, acc1, lane, 8u);
        }
        return;
    }

    uint row = tg_id.x * n_sg + simd_id;
    if (row >= p.rows) return;
    device const uchar *w_row = w + ulong(row) * ulong(row_bytes);

    if (tile_b <= 2u) {
        float acc[2] = {0.0f, 0.0f};
        Q6_K_BATCH_BODY(w_row, x, p.cols, b_base, tile_b, lane, acc, 2u);
        MATMUL_EPILOGUE_N(out, bias, p.rows, p.has_bias, row, b_base, tile_b, acc, lane, 2u);
    } else if (tile_b <= 4u) {
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        Q6_K_BATCH_BODY(w_row, x, p.cols, b_base, tile_b, lane, acc, 4u);
        MATMUL_EPILOGUE_N(out, bias, p.rows, p.has_bias, row, b_base, tile_b, acc, lane, 4u);
    } else if (tile_b <= 6u) {
        float acc[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        Q6_K_BATCH_BODY(w_row, x, p.cols, b_base, tile_b, lane, acc, 6u);
        MATMUL_EPILOGUE_N(out, bias, p.rows, p.has_bias, row, b_base, tile_b, acc, lane, 6u);
    } else {
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        Q6_K_BATCH_BODY(w_row, x, p.cols, b_base, tile_b, lane, acc, 8u);
        MATMUL_EPILOGUE_N(out, bias, p.rows, p.has_bias, row, b_base, tile_b, acc, lane, 8u);
    }
}

kernel void matmul_qkv_q6_k(
    device const uchar *wq [[buffer(0)]],
    device const uchar *wk [[buffer(1)]],
    device const uchar *wv [[buffer(2)]],
    device const float *x [[buffer(3)]],
    device const float *norms [[buffer(4)]],
    device float *out_q [[buffer(5)]],
    device float *out_k [[buffer(6)]],
    device float *out_v [[buffer(7)]],
    constant QkvMatmulParams &p [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint b_base = tg_id.y * 8u;
    if (b_base >= p.batch) return;
    uint tile_b = min(8u, p.batch - b_base);

    uint q_tgs = (p.q_rows + 7u) >> 3;
    uint k_tgs = (p.k_rows + 7u) >> 3;
    device const uchar *w;
    device const float *bias;
    device float *out;
    uint rows, has_bias, local_tg;
    if (tg_id.x < q_tgs) {
        w = wq; bias = norms + p.bq_f32_off; out = out_q;
        rows = p.q_rows; has_bias = p.has_bq; local_tg = tg_id.x;
    } else if (tg_id.x < q_tgs + k_tgs) {
        w = wk; bias = norms + p.bk_f32_off; out = out_k;
        rows = p.k_rows; has_bias = p.has_bk; local_tg = tg_id.x - q_tgs;
    } else {
        w = wv; bias = norms + p.bv_f32_off; out = out_v;
        rows = p.v_rows; has_bias = p.has_bv; local_tg = tg_id.x - q_tgs - k_tgs;
    }
    uint row_bytes = (p.cols / 256u) * 210u;

    if (n_sg == 4u) {
        uint row0 = local_tg * 8u + simd_id * 2u;
        if (row0 >= rows) return;
        bool has_r1 = (row0 + 1u) < rows;
        device const uchar *w0 = w + ulong(row0) * ulong(row_bytes);
        device const uchar *w1 = w0 + ulong(row_bytes);
        if (tile_b <= 2u) {
            float acc0[2] = {0.0f, 0.0f}, acc1[2] = {0.0f, 0.0f};
            Q6_K_BATCH_BODY_NR2(w0, w1, has_r1, x, p.cols, b_base, tile_b, lane, acc0, acc1, 2u);
            MATMUL_EPILOGUE_NR2(out, bias, rows, has_bias, row0, has_r1, b_base, tile_b, acc0, acc1, lane, 2u);
        } else if (tile_b <= 4u) {
            float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            Q6_K_BATCH_BODY_NR2(w0, w1, has_r1, x, p.cols, b_base, tile_b, lane, acc0, acc1, 4u);
            MATMUL_EPILOGUE_NR2(out, bias, rows, has_bias, row0, has_r1, b_base, tile_b, acc0, acc1, lane, 4u);
        } else if (tile_b <= 6u) {
            float acc0[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}, acc1[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            Q6_K_BATCH_BODY_NR2(w0, w1, has_r1, x, p.cols, b_base, tile_b, lane, acc0, acc1, 6u);
            MATMUL_EPILOGUE_NR2(out, bias, rows, has_bias, row0, has_r1, b_base, tile_b, acc0, acc1, lane, 6u);
        } else {
            float acc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}, acc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            Q6_K_BATCH_BODY_NR2(w0, w1, has_r1, x, p.cols, b_base, tile_b, lane, acc0, acc1, 8u);
            MATMUL_EPILOGUE_NR2(out, bias, rows, has_bias, row0, has_r1, b_base, tile_b, acc0, acc1, lane, 8u);
        }
        return;
    }

    uint row = local_tg * 8u + simd_id;
    if (row >= rows) return;
    device const uchar *w_row = w + ulong(row) * ulong(row_bytes);

    if (tile_b <= 2u) {
        float acc[2] = {0.0f, 0.0f};
        Q6_K_BATCH_BODY(w_row, x, p.cols, b_base, tile_b, lane, acc, 2u);
        MATMUL_EPILOGUE_N(out, bias, rows, has_bias, row, b_base, tile_b, acc, lane, 2u);
    } else if (tile_b <= 4u) {
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        Q6_K_BATCH_BODY(w_row, x, p.cols, b_base, tile_b, lane, acc, 4u);
        MATMUL_EPILOGUE_N(out, bias, rows, has_bias, row, b_base, tile_b, acc, lane, 4u);
    } else if (tile_b <= 6u) {
        float acc[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        Q6_K_BATCH_BODY(w_row, x, p.cols, b_base, tile_b, lane, acc, 6u);
        MATMUL_EPILOGUE_N(out, bias, rows, has_bias, row, b_base, tile_b, acc, lane, 6u);
    } else {
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        Q6_K_BATCH_BODY(w_row, x, p.cols, b_base, tile_b, lane, acc, 8u);
        MATMUL_EPILOGUE_N(out, bias, rows, has_bias, row, b_base, tile_b, acc, lane, 8u);
    }
}

#define DEFINE_GLU_Q6_K_B1(NAME, ACT_FN) \
kernel void NAME( \
    device const uchar *w_gate [[buffer(0)]], \
    device const uchar *w_up [[buffer(1)]], \
    device const float *x [[buffer(2)]], \
    device float *out [[buffer(3)]], \
    constant MatmulParams &p [[buffer(4)]], \
    uint2 tg_id [[threadgroup_position_in_grid]], \
    uint simd_id [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]] \
) { \
    uint row0 = tg_id.x * 8u + simd_id * 2u; \
    if (row0 >= p.rows) return; \
    uint row1 = row0 + 1u; \
    bool has_r1 = row1 < p.rows; \
    uint n_sb = p.cols / 256u; \
    uint row_bytes = n_sb * 210u; \
    uint sub16 = lane & 15u; \
    uint h = sub16 >> 3; \
    uint qg = (sub16 >> 1) & 3u; \
    uint half16 = sub16 & 1u; \
    uint ql_base = h * 64u + (qg & 1u) * 32u + half16 * 16u; \
    uint ql_shift = (qg >= 2u) ? 4u : 0u; \
    uint qh_base = h * 32u + half16 * 16u; \
    uint qh_shift = qg * 2u; \
    device const uchar *gr0 = w_gate + ulong(row0) * ulong(row_bytes); \
    device const uchar *ur0 = w_up + ulong(row0) * ulong(row_bytes); \
    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f; \
    for (uint sb = lane >> 4; sb < n_sb; sb += 2u) { \
        device const float4 *xp4 = (device const float4 *)(x + sb * 256u + sub16 * 16u); \
        float4 x0 = xp4[0], x1 = xp4[1], x2 = xp4[2], x3 = xp4[3]; \
        float sx = ((x0.x + x0.y) + (x0.z + x0.w)) \
                 + ((x1.x + x1.y) + (x1.z + x1.w)) \
                 + ((x2.x + x2.y) + (x2.z + x2.w)) \
                 + ((x3.x + x3.y) + (x3.z + x3.w)); \
        uint sboff = sb * 210u; \
        g0 = q6_k_sb_dot(gr0 + sboff, sub16, ql_base, ql_shift, qh_base, qh_shift, x0, x1, x2, x3, sx, g0); \
        u0 = q6_k_sb_dot(ur0 + sboff, sub16, ql_base, ql_shift, qh_base, qh_shift, x0, x1, x2, x3, sx, u0); \
        if (has_r1) { \
            g1 = q6_k_sb_dot(gr0 + ulong(row_bytes) + sboff, sub16, ql_base, ql_shift, qh_base, qh_shift, x0, x1, x2, x3, sx, g1); \
            u1 = q6_k_sb_dot(ur0 + ulong(row_bytes) + sboff, sub16, ql_base, ql_shift, qh_base, qh_shift, x0, x1, x2, x3, sx, u1); \
        } \
    } \
    float sg0 = simd_sum(g0), su0 = simd_sum(u0); \
    float sg1 = simd_sum(g1), su1 = simd_sum(u1); \
    if (lane == 0u) { \
        out[row0] = ACT_FN(sg0) * su0; \
        if (has_r1) { \
            out[row1] = ACT_FN(sg1) * su1; \
        } \
    } \
}

DEFINE_GLU_Q6_K_B1(matmul_swiglu_q6_k_b1, silu_exact)
DEFINE_GLU_Q6_K_B1(matmul_geglu_q6_k_b1, gelu_tanh_exact)

#define DEFINE_GLU_Q6_K_BATCH(NAME, ACT_FN) \
kernel void NAME( \
    device const uchar *w_gate [[buffer(0)]], \
    device const uchar *w_up [[buffer(1)]], \
    device const float *x [[buffer(2)]], \
    device float *out [[buffer(3)]], \
    constant MatmulParams &p [[buffer(4)]], \
    uint2 tg_id [[threadgroup_position_in_grid]], \
    uint simd_id [[simdgroup_index_in_threadgroup]], \
    uint n_sg [[simdgroups_per_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]] \
) { \
    uint b_base = tg_id.y * 8u; \
    if (b_base >= p.batch) return; \
    uint tile_b = min(8u, p.batch - b_base); \
    uint row_bytes = (p.cols / 256u) * 210u; \
    if (n_sg == 4u) { \
        uint row = tg_id.x * 4u + simd_id; \
        if (row >= p.rows) return; \
        device const uchar *wg_row = w_gate + ulong(row) * ulong(row_bytes); \
        device const uchar *wu_row = w_up + ulong(row) * ulong(row_bytes); \
        if (tile_b <= 2u) { \
            float g_acc[2] = {0.0f, 0.0f}, u_acc[2] = {0.0f, 0.0f}; \
            Q6_K_BATCH_BODY_NR2(wg_row, wu_row, true, x, p.cols, b_base, tile_b, lane, g_acc, u_acc, 2u); \
            GLU_NR2_EPILOGUE(out, p.rows, row, b_base, tile_b, g_acc, u_acc, lane, 2u, ACT_FN); \
        } else if (tile_b <= 4u) { \
            float g_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f}, u_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f}; \
            Q6_K_BATCH_BODY_NR2(wg_row, wu_row, true, x, p.cols, b_base, tile_b, lane, g_acc, u_acc, 4u); \
            GLU_NR2_EPILOGUE(out, p.rows, row, b_base, tile_b, g_acc, u_acc, lane, 4u, ACT_FN); \
        } else if (tile_b <= 6u) { \
            float g_acc[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}, u_acc[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}; \
            Q6_K_BATCH_BODY_NR2(wg_row, wu_row, true, x, p.cols, b_base, tile_b, lane, g_acc, u_acc, 6u); \
            GLU_NR2_EPILOGUE(out, p.rows, row, b_base, tile_b, g_acc, u_acc, lane, 6u, ACT_FN); \
        } else { \
            float g_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}, u_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}; \
            Q6_K_BATCH_BODY_NR2(wg_row, wu_row, true, x, p.cols, b_base, tile_b, lane, g_acc, u_acc, 8u); \
            GLU_NR2_EPILOGUE(out, p.rows, row, b_base, tile_b, g_acc, u_acc, lane, 8u, ACT_FN); \
        } \
        return; \
    } \
    uint is_up = simd_id >> 2; \
    uint local_r = simd_id & 3u; \
    uint row = tg_id.x * 4u + local_r; \
    bool valid_row = row < p.rows; \
    device const uchar *w_row = (is_up ? w_up : w_gate) + ulong(row) * ulong(row_bytes); \
    threadgroup float sh_gate[32u]; \
    if (tile_b <= 2u) { \
        float acc[2] = {0.0f, 0.0f}; \
        if (valid_row) { Q6_K_BATCH_BODY(w_row, x, p.cols, b_base, tile_b, lane, acc, 2u); } \
        GLU_BATCH_EPILOGUE(sh_gate, out, p.rows, row, local_r, is_up, valid_row, b_base, tile_b, acc, lane, 2u, ACT_FN); \
    } else if (tile_b <= 4u) { \
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f}; \
        if (valid_row) { Q6_K_BATCH_BODY(w_row, x, p.cols, b_base, tile_b, lane, acc, 4u); } \
        GLU_BATCH_EPILOGUE(sh_gate, out, p.rows, row, local_r, is_up, valid_row, b_base, tile_b, acc, lane, 4u, ACT_FN); \
    } else if (tile_b <= 6u) { \
        float acc[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}; \
        if (valid_row) { Q6_K_BATCH_BODY(w_row, x, p.cols, b_base, tile_b, lane, acc, 6u); } \
        GLU_BATCH_EPILOGUE(sh_gate, out, p.rows, row, local_r, is_up, valid_row, b_base, tile_b, acc, lane, 6u, ACT_FN); \
    } else { \
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}; \
        if (valid_row) { Q6_K_BATCH_BODY(w_row, x, p.cols, b_base, tile_b, lane, acc, 8u); } \
        GLU_BATCH_EPILOGUE(sh_gate, out, p.rows, row, local_r, is_up, valid_row, b_base, tile_b, acc, lane, 8u, ACT_FN); \
    } \
}

DEFINE_GLU_Q6_K_BATCH(matmul_swiglu_q6_k, silu_exact)
DEFINE_GLU_Q6_K_BATCH(matmul_geglu_q6_k, gelu_tanh_exact)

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
        #pragma clang loop unroll(full)
        for (uint tb = 0u; tb < 8u; ++tb) {
            if (tb < tile_b) {
                device const float *xp = x + ulong(b_base + tb) * ulong(p.cols) + k;
                float s = 0.0f;
                for (uint i = 0u; i < cnt; ++i) {
                    s = fma(wv[i], xp[i], s);
                }
                acc[tb] += s;
            }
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
        #pragma clang loop unroll(full)
        for (uint tb = 0u; tb < 8u; ++tb) {
            if (tb < tile_b) {
                device const float *xp = x + ulong(b_base + tb) * ulong(p.cols) + k;
                float s = 0.0f;
                for (uint i = 0u; i < cnt; ++i) {
                    s = fma(wv[i], xp[i], s);
                }
                acc[tb] += s;
            }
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
        #pragma clang loop unroll(full)
        for (uint tb = 0u; tb < 8u; ++tb) {
            if (tb < tile_b) {
                device const float *xp = x + ulong(b_base + tb) * ulong(p.cols) + k;
                float s = 0.0f;
                for (uint i = 0u; i < cnt; ++i) {
                    s = fma(wv[i], xp[i], s);
                }
                acc[tb] += s;
            }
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
    uint max_k = (p.bidir_end > 0u && pos < p.bidir_end) ? max(pos, p.bidir_end - 1u) : pos;
    uint seq_len = max_k + 1u;

    uint d4_cnt = p.head_dim >> 2;
    uint kv_dim4 = p.kv_dim >> 2;
    ulong kv_base4 = (ulong(p.layer_off) + ulong(kv_h) * ulong(p.head_dim)) >> 2;

    device const float4 *qh4 = (device const float4 *)(q + (ulong(b) * ulong(p.n_heads) + ulong(h)) * ulong(p.head_dim));
    device const half4 *kc4 = (device const half4 *)k_cache;
    device const half4 *vc4 = (device const half4 *)v_cache;

    float m_s = 0.0f;
    float l_s = 0.0f;
    float4 o0 = float4(0.0f);
    float4 o1 = float4(0.0f);
    uint t_start = (p.window_size > 0u && seq_len > p.window_size) ? (seq_len - p.window_size) : 0u;
    uint t = t_start + simd_id;

    if (d4_cnt == 32u) {
        // Fast path: head_dim == 128 (Qwen3, Qwen2.5, Llama-3) — zero inner branches, 1 float4/lane.
        float4 q0 = qh4[lane];
        if (t < seq_len) {
            ulong row_off4 = kv_base4 + ulong(t) * ulong(kv_dim4);
            float score = simd_sum(dot(q0, float4(kc4[row_off4 + lane]))) * p.scale;
            if (p.softcap > 0.0f) {
                score = p.softcap * tanh(clamp(score / p.softcap, -10.0f, 10.0f));
            }
            m_s = score;
            l_s = 1.0f;
            o0 = float4(vc4[row_off4 + lane]);
            for (t += 8u; t < seq_len; t += 8u) {
                row_off4 = kv_base4 + ulong(t) * ulong(kv_dim4);
                score = simd_sum(dot(q0, float4(kc4[row_off4 + lane]))) * p.scale;
                if (p.softcap > 0.0f) {
                    score = p.softcap * tanh(clamp(score / p.softcap, -10.0f, 10.0f));
                }
                float m_new = max(m_s, score);
                float alpha = exp(m_s - m_new);
                float beta = exp(score - m_new);
                l_s = fma(l_s, alpha, beta);
                o0 = fma(float4(beta), float4(vc4[row_off4 + lane]), o0 * alpha);
                m_s = m_new;
            }
        }
    } else if (d4_cnt == 64u) {
        // Fast path: head_dim == 256 (Gemma-3) — unrolled 2x float4/lane, zero inner branches.
        float4 q0 = qh4[lane];
        float4 q1 = qh4[lane + 32u];
        if (t < seq_len) {
            ulong row_off4 = kv_base4 + ulong(t) * ulong(kv_dim4);
            float dt = dot(q0, float4(kc4[row_off4 + lane])) + dot(q1, float4(kc4[row_off4 + lane + 32u]));
            float score = simd_sum(dt) * p.scale;
            if (p.softcap > 0.0f) {
                score = p.softcap * tanh(clamp(score / p.softcap, -10.0f, 10.0f));
            }
            m_s = score;
            l_s = 1.0f;
            o0 = float4(vc4[row_off4 + lane]);
            o1 = float4(vc4[row_off4 + lane + 32u]);
            for (t += 8u; t < seq_len; t += 8u) {
                row_off4 = kv_base4 + ulong(t) * ulong(kv_dim4);
                dt = dot(q0, float4(kc4[row_off4 + lane])) + dot(q1, float4(kc4[row_off4 + lane + 32u]));
                score = simd_sum(dt) * p.scale;
                if (p.softcap > 0.0f) {
                    score = p.softcap * tanh(clamp(score / p.softcap, -10.0f, 10.0f));
                }
                float m_new = max(m_s, score);
                float alpha = exp(m_s - m_new);
                float beta = exp(score - m_new);
                l_s = fma(l_s, alpha, beta);
                o0 = fma(float4(beta), float4(vc4[row_off4 + lane]), o0 * alpha);
                o1 = fma(float4(beta), float4(vc4[row_off4 + lane + 32u]), o1 * alpha);
                m_s = m_new;
            }
        }
    } else {
        // Generic path: head_dim <= 256 (e.g., head_dim == 64).
        bool has0 = lane < d4_cnt;
        bool has1 = (lane + 32u) < d4_cnt;
        float4 q0 = has0 ? qh4[lane] : float4(0.0f);
        float4 q1 = has1 ? qh4[lane + 32u] : float4(0.0f);
        if (t < seq_len) {
            ulong row_off4 = kv_base4 + ulong(t) * ulong(kv_dim4);
            float dt = has0 ? dot(q0, float4(kc4[row_off4 + lane])) : 0.0f;
            if (has1) dt += dot(q1, float4(kc4[row_off4 + lane + 32u]));
            float score = simd_sum(dt) * p.scale;
            if (p.softcap > 0.0f) {
                score = p.softcap * tanh(clamp(score / p.softcap, -10.0f, 10.0f));
            }
            m_s = score;
            l_s = 1.0f;
            if (has0) o0 = float4(vc4[row_off4 + lane]);
            if (has1) o1 = float4(vc4[row_off4 + lane + 32u]);
            for (t += 8u; t < seq_len; t += 8u) {
                row_off4 = kv_base4 + ulong(t) * ulong(kv_dim4);
                dt = has0 ? dot(q0, float4(kc4[row_off4 + lane])) : 0.0f;
                if (has1) dt += dot(q1, float4(kc4[row_off4 + lane + 32u]));
                score = simd_sum(dt) * p.scale;
                if (p.softcap > 0.0f) {
                    score = p.softcap * tanh(clamp(score / p.softcap, -10.0f, 10.0f));
                }
                float m_new = max(m_s, score);
                float alpha = exp(m_s - m_new);
                float beta = exp(score - m_new);
                l_s = fma(l_s, alpha, beta);
                if (has0) o0 = fma(float4(beta), float4(vc4[row_off4 + lane]), o0 * alpha);
                if (has1) o1 = fma(float4(beta), float4(vc4[row_off4 + lane + 32u]), o1 * alpha);
                m_s = m_new;
            }
        }
    }

    threadgroup float sh_m[8];
    threadgroup float sh_l[8];
    threadgroup float4 sh_o[8][64];

    if (lane == 0u) {
        sh_m[simd_id] = m_s;
        sh_l[simd_id] = l_s;
    }
    if (lane < d4_cnt) sh_o[simd_id][lane] = o0;
    if (lane + 32u < d4_cnt) sh_o[simd_id][lane + 32u] = o1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        // seq_len >= 1 guarantees simd_id == 0 processed t = t_start so sh_l[0] > 0.0f.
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
    uint max_k = (p.bidir_end > 0u && pos < p.bidir_end) ? max(pos, p.bidir_end - 1u) : pos;
    uint max_pos_tg = p.start_pos + min(p.batch - 1u, b0 + 7u);
    if (p.bidir_end > 0u && (p.start_pos + b0) < p.bidir_end) {
        max_pos_tg = max(max_pos_tg, p.bidir_end - 1u);
    }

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
    uint seq_len_q = max_k + 1u;
    uint t_start_q = (p.window_size > 0u && seq_len_q > p.window_size)
        ? (seq_len_q - p.window_size)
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

        if (valid_q && kv0 <= max_k && (kv0 + 32u) > t_start_q) {
            uint t_beg = (t_start_q > kv0) ? (t_start_q - kv0) : 0u;
            uint t_end = min(32u, max_k + 1u - kv0);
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

    if ((p.dim & 3u) == 0u && p.dim <= 4096u) {
        uint dim4 = p.dim >> 2;
        device float4 *hb4 = (device float4 *)hb;
        device const float4 *pb4 = (device const float4 *)pb;
        device const float4 *wb4 = (device const float4 *)w;
        device float4 *ob4 = (device float4 *)ob;
        float4 reg[4];
        float sum_sq = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            uint idx = tid + k * 256u;
            if (idx < dim4) {
                float4 v = hb4[idx] + pb4[idx];
                hb4[idx] = v;
                reg[k] = v;
                sum_sq += dot(v, v);
            }
        }
        sum_sq = simd_sum(sum_sq);
        if (lane == 0u) shared_sum[simd_id] = sum_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            float val = (lane < 8u) ? shared_sum[lane] : 0.0f;
            float total = simd_sum(val);
            if (lane == 0u) shared_sum[0] = rsqrt(total / float(p.dim) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float scale = shared_sum[0];
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            uint idx = tid + k * 256u;
            if (idx < dim4) {
                ob4[idx] = reg[k] * scale * wb4[idx];
            }
        }
        return;
    }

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

    if ((p.dim & 3u) == 0u && p.dim <= 4096u) {
        uint dim4 = p.dim >> 2;
        device float4 *hb4 = (device float4 *)hb;
        device const float4 *pb4 = (device const float4 *)pb;
        device const float4 *wb4 = (device const float4 *)w;
        device half4 *ob4 = (device half4 *)ob;
        float4 reg[4];
        float sum_sq = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            uint idx = tid + k * 256u;
            if (idx < dim4) {
                float4 v = hb4[idx] + pb4[idx];
                hb4[idx] = v;
                reg[k] = v;
                sum_sq += dot(v, v);
            }
        }
        sum_sq = simd_sum(sum_sq);
        if (lane == 0u) shared_sum[simd_id] = sum_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            float val = (lane < 8u) ? shared_sum[lane] : 0.0f;
            float total = simd_sum(val);
            if (lane == 0u) shared_sum[0] = rsqrt(total / float(p.dim) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float scale = shared_sum[0];
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            uint idx = tid + k * 256u;
            if (idx < dim4) {
                ob4[idx] = half4(reg[k] * scale * wb4[idx]);
            }
        }
        return;
    }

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

// Fused Gemma-2/3 post-norm + residual add + next pre-norm:
//   hidden[i] += rmsnorm(proj, post_w)[i]
//   out[i]     = rmsnorm(hidden, next_w)[i]
// grid: (batch, 1, 1), tg: (256, 1, 1)
#define DEFINE_POST_NORM_ADD_RMS_NORM(NAME, OUT_TYPE, OUT_VEC4, CAST_VEC4, CAST_SCALAR) \
kernel void NAME( \
    device float *hidden [[buffer(0)]], \
    device const float *proj [[buffer(1)]], \
    device const float *post_w [[buffer(2)]], \
    device const float *next_w [[buffer(3)]], \
    device OUT_TYPE *out [[buffer(4)]], \
    constant RmsNormParams &p [[buffer(5)]], \
    uint b [[threadgroup_position_in_grid]], \
    uint tid [[thread_position_in_threadgroup]], \
    uint simd_id [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]] \
) { \
    threadgroup float sh_sum_p[8]; \
    threadgroup float sh_sum_h[8]; \
    ulong base = ulong(b) * ulong(p.dim); \
    device float *hb = hidden + base; \
    device const float *pb = proj + base; \
    device OUT_TYPE *ob = out + base; \
    if ((p.dim & 3u) == 0u && p.dim <= 4096u) { \
        uint dim4 = p.dim >> 2; \
        device float4 *hb4 = (device float4 *)hb; \
        device const float4 *pb4 = (device const float4 *)pb; \
        device const float4 *pw4 = (device const float4 *)post_w; \
        device const float4 *nw4 = (device const float4 *)next_w; \
        device OUT_VEC4 *ob4 = (device OUT_VEC4 *)ob; \
        float4 reg[4]; \
        float sum_sq_p = 0.0f; \
        _Pragma("clang loop unroll(full)") \
        for (uint k = 0u; k < 4u; ++k) { \
            uint idx = tid + k * 256u; \
            if (idx < dim4) { \
                float4 pv = pb4[idx]; \
                reg[k] = pv; \
                sum_sq_p += dot(pv, pv); \
            } \
        } \
        sum_sq_p = simd_sum(sum_sq_p); \
        if (lane == 0u) sh_sum_p[simd_id] = sum_sq_p; \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        if (simd_id == 0u) { \
            float val = (lane < 8u) ? sh_sum_p[lane] : 0.0f; \
            float total = simd_sum(val); \
            if (lane == 0u) sh_sum_p[0] = rsqrt(total / float(p.dim) + p.eps); \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        float scale_p = sh_sum_p[0]; \
        float sum_sq_h = 0.0f; \
        _Pragma("clang loop unroll(full)") \
        for (uint k = 0u; k < 4u; ++k) { \
            uint idx = tid + k * 256u; \
            if (idx < dim4) { \
                float4 v = hb4[idx] + reg[k] * scale_p * pw4[idx]; \
                hb4[idx] = v; \
                reg[k] = v; \
                sum_sq_h += dot(v, v); \
            } \
        } \
        sum_sq_h = simd_sum(sum_sq_h); \
        if (lane == 0u) sh_sum_h[simd_id] = sum_sq_h; \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        if (simd_id == 0u) { \
            float val = (lane < 8u) ? sh_sum_h[lane] : 0.0f; \
            float total = simd_sum(val); \
            if (lane == 0u) sh_sum_h[0] = rsqrt(total / float(p.dim) + p.eps); \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        float scale_h = sh_sum_h[0]; \
        _Pragma("clang loop unroll(full)") \
        for (uint k = 0u; k < 4u; ++k) { \
            uint idx = tid + k * 256u; \
            if (idx < dim4) { \
                ob4[idx] = CAST_VEC4(reg[k] * scale_h * nw4[idx]); \
            } \
        } \
        return; \
    } \
    float sum_sq_p = 0.0f; \
    for (uint i = tid; i < p.dim; i += 256u) { \
        float pv = pb[i]; \
        sum_sq_p += pv * pv; \
    } \
    sum_sq_p = simd_sum(sum_sq_p); \
    if (lane == 0u) sh_sum_p[simd_id] = sum_sq_p; \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    if (simd_id == 0u) { \
        float val = (lane < 8u) ? sh_sum_p[lane] : 0.0f; \
        float total = simd_sum(val); \
        if (lane == 0u) sh_sum_p[0] = rsqrt(total / float(p.dim) + p.eps); \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    float scale_p = sh_sum_p[0]; \
    float sum_sq_h = 0.0f; \
    for (uint i = tid; i < p.dim; i += 256u) { \
        float v = hb[i] + pb[i] * scale_p * post_w[i]; \
        hb[i] = v; \
        sum_sq_h += v * v; \
    } \
    sum_sq_h = simd_sum(sum_sq_h); \
    if (lane == 0u) sh_sum_h[simd_id] = sum_sq_h; \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    if (simd_id == 0u) { \
        float val = (lane < 8u) ? sh_sum_h[lane] : 0.0f; \
        float total = simd_sum(val); \
        if (lane == 0u) sh_sum_h[0] = rsqrt(total / float(p.dim) + p.eps); \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    float scale_h = sh_sum_h[0]; \
    for (uint i = tid; i < p.dim; i += 256u) { \
        ob[i] = CAST_SCALAR(hb[i] * scale_h * next_w[i]); \
    } \
}

DEFINE_POST_NORM_ADD_RMS_NORM(post_norm_add_rms_norm,     float, float4, float4, float)
DEFINE_POST_NORM_ADD_RMS_NORM(post_norm_add_rms_norm_f16, half,  half4,  half4,  half)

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

// ============================================================================
// Vision Encoder (SigLIP) Kernels
// ============================================================================

// Standard LayerNorm with weight & bias: y = (x - mean) / sqrt(var + eps) * w + b
// Register-cached float4 fast path for dim <= 2048 (covers SigLIP dim=1152 with 2 regs/thread).
// grid: (batch, 1, 1), tg: (32, 8, 1)
#define DEFINE_LAYER_NORM(NAME, OUT_TYPE, OUT_VEC4, CAST_VEC4, CAST_SCALAR) \
kernel void NAME( \
    device const float *x [[buffer(0)]], \
    device const float *w [[buffer(1)]], \
    device const float *b [[buffer(2)]], \
    device OUT_TYPE *out [[buffer(3)]], \
    constant LayerNormParams &p [[buffer(4)]], \
    uint tg_id [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]], \
    uint simd_id [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]] \
) { \
    if (tg_id >= p.batch) return; \
    threadgroup float sh_sum[8]; \
    threadgroup float sh_sq[8]; \
    device const float *xr = x + ulong(tg_id) * ulong(p.dim); \
    device OUT_TYPE *yr = out + ulong(tg_id) * ulong(p.dim); \
    if ((p.dim & 3u) == 0u && p.dim <= 2048u) { \
        uint dim4 = p.dim >> 2; \
        device const float4 *x4 = (device const float4 *)xr; \
        device const float4 *w4 = (device const float4 *)w; \
        device const float4 *b4 = (device const float4 *)b; \
        device OUT_VEC4 *y4 = (device OUT_VEC4 *)yr; \
        bool has0 = tid < dim4; \
        bool has1 = (tid + 256u) < dim4; \
        float4 v0 = has0 ? x4[tid] : float4(0.0f); \
        float4 v1 = has1 ? x4[tid + 256u] : float4(0.0f); \
        float local_sum = 0.0f; \
        if (has0) local_sum += (v0.x + v0.y) + (v0.z + v0.w); \
        if (has1) local_sum += (v1.x + v1.y) + (v1.z + v1.w); \
        local_sum = simd_sum(local_sum); \
        if (lane == 0u) sh_sum[simd_id] = local_sum; \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        if (simd_id == 0u) { \
            float v = (lane < 8u) ? sh_sum[lane] : 0.0f; \
            float mean = simd_sum(v) / float(p.dim); \
            if (lane == 0u) sh_sum[0] = mean; \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        float mean = sh_sum[0]; \
        float local_sq = 0.0f; \
        float4 d0 = v0 - mean; \
        float4 d1 = v1 - mean; \
        if (has0) local_sq += dot(d0, d0); \
        if (has1) local_sq += dot(d1, d1); \
        local_sq = simd_sum(local_sq); \
        if (lane == 0u) sh_sq[simd_id] = local_sq; \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        if (simd_id == 0u) { \
            float v = (lane < 8u) ? sh_sq[lane] : 0.0f; \
            float inv_std = rsqrt(simd_sum(v) / float(p.dim) + p.eps); \
            if (lane == 0u) sh_sq[0] = inv_std; \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        float inv_std = sh_sq[0]; \
        if (has0) y4[tid]        = CAST_VEC4(fma(d0 * inv_std, w4[tid],        b4[tid])); \
        if (has1) y4[tid + 256u] = CAST_VEC4(fma(d1 * inv_std, w4[tid + 256u], b4[tid + 256u])); \
        return; \
    } \
    float local_sum = 0.0f; \
    for (uint i = tid; i < p.dim; i += 256u) { \
        local_sum += xr[i]; \
    } \
    local_sum = simd_sum(local_sum); \
    if (lane == 0u) sh_sum[simd_id] = local_sum; \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    if (simd_id == 0u) { \
        float v = (lane < 8u) ? sh_sum[lane] : 0.0f; \
        float mean = simd_sum(v) / float(p.dim); \
        if (lane == 0u) sh_sum[0] = mean; \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    float mean = sh_sum[0]; \
    float local_sq = 0.0f; \
    for (uint i = tid; i < p.dim; i += 256u) { \
        float d = xr[i] - mean; \
        local_sq = fma(d, d, local_sq); \
    } \
    local_sq = simd_sum(local_sq); \
    if (lane == 0u) sh_sq[simd_id] = local_sq; \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    if (simd_id == 0u) { \
        float v = (lane < 8u) ? sh_sq[lane] : 0.0f; \
        float inv_std = rsqrt(simd_sum(v) / float(p.dim) + p.eps); \
        if (lane == 0u) sh_sq[0] = inv_std; \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    float inv_std = sh_sq[0]; \
    for (uint i = tid; i < p.dim; i += 256u) { \
        yr[i] = CAST_SCALAR(fma((xr[i] - mean) * inv_std, w[i], b[i])); \
    } \
}

DEFINE_LAYER_NORM(layer_norm,     float, float4, float4, float)
DEFINE_LAYER_NORM(layer_norm_f16, half,  half4,  half4,  half)

// Fused residual add + LayerNorm for ViT (SigLIP):
//   x[i]  += proj[i]
//   out[i] = (x[i] - mean) * inv_std * w[i] + b[i]
// grid: (batch, 1, 1), tg: (32, 8, 1)
#define DEFINE_ADD_RESIDUAL_LAYER_NORM(NAME, OUT_TYPE, OUT_VEC4, CAST_VEC4, CAST_SCALAR) \
kernel void NAME( \
    device float *x [[buffer(0)]], \
    device const float *proj [[buffer(1)]], \
    device const float *w [[buffer(2)]], \
    device const float *b [[buffer(3)]], \
    device OUT_TYPE *out [[buffer(4)]], \
    constant LayerNormParams &p [[buffer(5)]], \
    uint tg_id [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]], \
    uint simd_id [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]] \
) { \
    if (tg_id >= p.batch) return; \
    threadgroup float sh_sum[8]; \
    threadgroup float sh_sq[8]; \
    ulong base = ulong(tg_id) * ulong(p.dim); \
    device float *xr = x + base; \
    device const float *pr = proj + base; \
    device OUT_TYPE *yr = out + base; \
    if ((p.dim & 3u) == 0u && p.dim <= 2048u) { \
        uint dim4 = p.dim >> 2; \
        device float4 *x4 = (device float4 *)xr; \
        device const float4 *p4 = (device const float4 *)pr; \
        device const float4 *w4 = (device const float4 *)w; \
        device const float4 *b4 = (device const float4 *)b; \
        device OUT_VEC4 *y4 = (device OUT_VEC4 *)yr; \
        bool has0 = tid < dim4; \
        bool has1 = (tid + 256u) < dim4; \
        float4 v0 = has0 ? (x4[tid] + p4[tid]) : float4(0.0f); \
        float4 v1 = has1 ? (x4[tid + 256u] + p4[tid + 256u]) : float4(0.0f); \
        if (has0) x4[tid] = v0; \
        if (has1) x4[tid + 256u] = v1; \
        float local_sum = 0.0f; \
        if (has0) local_sum += (v0.x + v0.y) + (v0.z + v0.w); \
        if (has1) local_sum += (v1.x + v1.y) + (v1.z + v1.w); \
        local_sum = simd_sum(local_sum); \
        if (lane == 0u) sh_sum[simd_id] = local_sum; \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        if (simd_id == 0u) { \
            float v = (lane < 8u) ? sh_sum[lane] : 0.0f; \
            float mean = simd_sum(v) / float(p.dim); \
            if (lane == 0u) sh_sum[0] = mean; \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        float mean = sh_sum[0]; \
        float local_sq = 0.0f; \
        float4 d0 = v0 - mean; \
        float4 d1 = v1 - mean; \
        if (has0) local_sq += dot(d0, d0); \
        if (has1) local_sq += dot(d1, d1); \
        local_sq = simd_sum(local_sq); \
        if (lane == 0u) sh_sq[simd_id] = local_sq; \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        if (simd_id == 0u) { \
            float v = (lane < 8u) ? sh_sq[lane] : 0.0f; \
            float inv_std = rsqrt(simd_sum(v) / float(p.dim) + p.eps); \
            if (lane == 0u) sh_sq[0] = inv_std; \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        float inv_std = sh_sq[0]; \
        if (has0) y4[tid]        = CAST_VEC4(fma(d0 * inv_std, w4[tid],        b4[tid])); \
        if (has1) y4[tid + 256u] = CAST_VEC4(fma(d1 * inv_std, w4[tid + 256u], b4[tid + 256u])); \
        return; \
    } \
    float local_sum = 0.0f; \
    for (uint i = tid; i < p.dim; i += 256u) { \
        float v = xr[i] + pr[i]; \
        xr[i] = v; \
        local_sum += v; \
    } \
    local_sum = simd_sum(local_sum); \
    if (lane == 0u) sh_sum[simd_id] = local_sum; \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    if (simd_id == 0u) { \
        float v = (lane < 8u) ? sh_sum[lane] : 0.0f; \
        float mean = simd_sum(v) / float(p.dim); \
        if (lane == 0u) sh_sum[0] = mean; \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    float mean = sh_sum[0]; \
    float local_sq = 0.0f; \
    for (uint i = tid; i < p.dim; i += 256u) { \
        float d = xr[i] - mean; \
        local_sq = fma(d, d, local_sq); \
    } \
    local_sq = simd_sum(local_sq); \
    if (lane == 0u) sh_sq[simd_id] = local_sq; \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    if (simd_id == 0u) { \
        float v = (lane < 8u) ? sh_sq[lane] : 0.0f; \
        float inv_std = rsqrt(simd_sum(v) / float(p.dim) + p.eps); \
        if (lane == 0u) sh_sq[0] = inv_std; \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    float inv_std = sh_sq[0]; \
    for (uint i = tid; i < p.dim; i += 256u) { \
        yr[i] = CAST_SCALAR(fma((xr[i] - mean) * inv_std, w[i], b[i])); \
    } \
}

DEFINE_ADD_RESIDUAL_LAYER_NORM(add_residual_layer_norm,     float, float4, float4, float)
DEFINE_ADD_RESIDUAL_LAYER_NORM(add_residual_layer_norm_f16, half,  half4,  half4,  half)

// Clamped GELU-tanh in-place (safe under MTLMathModeFast).
kernel void gelu_tanh_inplace(
    device float *x [[buffer(0)]],
    constant ElemParams &p [[buffer(1)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= p.count) return;
    float g = x[tid];
    float t = 0.7978845608f * (g + 0.044715f * g * g * g);
    x[tid] = 0.5f * g * (1.0f + tanh(clamp(t, -10.0f, 10.0f)));
}

// Fused clamped GELU-tanh writing `half` directly (eliminates ffn_buf write + cast_f16).
// grid: (ceil(count / 256), 1, 1), tg: (256, 1, 1)
kernel void gelu_tanh_f16(
    device const float *x [[buffer(0)]],
    device half *out [[buffer(1)]],
    constant ElemParams &p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= p.count) return;
    float g = x[tid];
    float t = clamp(0.7978845608f * fma(0.044715f, g * g * g, g), -10.0f, 10.0f);
    out[tid] = half(0.5f * g * (1.0f + tanh(t)));
}

// Vectorized fused clamped GELU-tanh (float4 -> half4). `p.count` = elements / 4.
// grid: (ceil(count4 / 256), 1, 1), tg: (256, 1, 1)
kernel void gelu_tanh_f16_v4(
    device const float4 *x [[buffer(0)]],
    device half4 *out [[buffer(1)]],
    constant ElemParams &p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= p.count) return;
    float4 g = x[tid];
    float4 t = clamp(0.7978845608f * fma(0.044715f, g * g * g, g), -10.0f, 10.0f);
    out[tid] = half4(0.5f * g * (1.0f + tanh(t)));
}

// In-place residual add: dst[i] += src[i]
kernel void add_residual_inplace(
    device float *dst [[buffer(0)]],
    device const float *src [[buffer(1)]],
    constant ElemParams &p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= p.count) return;
    dst[tid] += src[tid];
}

// In-place row bias add: x[row * dim + col] += bias[col]
kernel void add_bias_inplace(
    device float *x [[buffer(0)]],
    device const float *bias [[buffer(1)]],
    constant BiasParams &p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint row = gid.y;
    if (col >= p.dim || row >= p.batch) return;
    x[ulong(row) * ulong(p.dim) + col] += bias[col];
}

// Tiled bidirectional multi-head self-attention for ViT (SigLIP) with O(1) memory.
// Supports head_dim <= 128 divisible by 4 (SigLIP head_dim = 72 -> d4 = 18).
// grid: (n_heads, ceil(seq_len / 8), 1), tg: (32, 8, 1)
kernel void vit_bidirectional_attention(
    device const float *q [[buffer(0)]],
    device const float *k [[buffer(1)]],
    device const float *v [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant VitAttnParams &p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tg_id.x;
    uint b0 = tg_id.y * 8u;
    uint b = b0 + simd_id;
    bool valid_q = b < p.seq_len;

    uint d4_cnt = p.head_dim >> 2;
    uint hidden4 = p.hidden_dim >> 2;
    ulong head_off4 = (ulong(h) * ulong(p.head_dim)) >> 2;

    device const float4 *kc4 = (device const float4 *)k;
    device const float4 *vc4 = (device const float4 *)v;

    // 16 KV tokens * 32 float4 = 8 KB K + 8 KB V = 16 KB total threadgroup memory.
    threadgroup float4 sh_k4[16u * 32u];
    threadgroup float4 sh_v4[16u * 32u];

    float4 q_reg = float4(0.0f);
    float4 o_reg = float4(0.0f);
    if (valid_q && lane < d4_cnt) {
        device const float4 *qh4 = (device const float4 *)q + ulong(b) * ulong(hidden4) + head_off4;
        q_reg = qh4[lane];
    }

    float m_s = 0.0f;
    float l_s = 0.0f;
    uint tid = simd_id * 32u + lane;
    uint tile_elems4 = 16u * d4_cnt;

    for (uint kv0 = 0u; kv0 < p.seq_len; kv0 += 16u) {
        uint kv_cnt = min(16u, p.seq_len - kv0);
        for (uint idx = tid; idx < tile_elems4; idx += 256u) {
            uint row = idx / d4_cnt;
            uint d4 = idx % d4_cnt;
            if (row < kv_cnt) {
                ulong off4 = ulong(kv0 + row) * ulong(hidden4) + head_off4 + d4;
                sh_k4[row * 32u + d4] = kc4[off4];
                sh_v4[row * 32u + d4] = vc4[off4];
            } else {
                sh_k4[row * 32u + d4] = float4(0.0f);
                sh_v4[row * 32u + d4] = float4(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_q) {
            for (uint t = 0u; t < kv_cnt; ++t) {
                uint base4 = t * 32u;
                float dt = (lane < d4_cnt) ? dot(q_reg, sh_k4[base4 + lane]) : 0.0f;
                float score = simd_sum(dt) * p.scale;
                if (l_s == 0.0f) {
                    m_s = score;
                    l_s = 1.0f;
                    if (lane < d4_cnt) {
                        o_reg = sh_v4[base4 + lane];
                    }
                } else {
                    float m_new = max(m_s, score);
                    float alpha = exp(m_s - m_new);
                    float beta = exp(score - m_new);
                    l_s = fma(l_s, alpha, beta);
                    if (lane < d4_cnt) {
                        o_reg = fma(float4(beta), sh_v4[base4 + lane], o_reg * alpha);
                    }
                    m_s = m_new;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid_q && lane < d4_cnt) {
        float inv_l = (l_s > 0.0f) ? (1.0f / l_s) : 0.0f;
        device float4 *oh4 = (device float4 *)out + ulong(b) * ulong(hidden4) + head_off4;
        oh4[lane] = o_reg * inv_l;
    }
}
