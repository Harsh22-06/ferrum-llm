#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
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

struct MatmulParams {
    uint rows;
    uint cols;
    uint batch;
    uint has_bias;
};

// ============================================================================
// Metal 4 Tensor Core GEMM (mpp::tensor_ops::matmul2d)
// tg: (32, 4, 1) -> 128 threads (execution_simdgroups<4>)
// grid: (ceil(rows / BM), ceil(batch / BN), 1)
// Only weights are staged into threadgroup half memory; activations stream directly.
// ============================================================================

#define DEFINE_MATMUL_TENSOR(NAME, BM, BN, BK, K_DESC, ROW_BYTES_EXPR, DEQUANT_16_BODY) \
kernel void NAME( \
    device const uchar *w [[buffer(0)]], \
    device const half *x [[buffer(1)]], \
    device const float *bias [[buffer(2)]], \
    device float *out [[buffer(3)]], \
    constant MatmulParams &p [[buffer(4)]], \
    uint2 tg_id [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]] \
) { \
    threadgroup half sw[(BM) * (BK)]; \
    uint r0 = tg_id.x * (BM); \
    uint b0 = tg_id.y * (BN); \
    if (r0 >= p.rows || b0 >= p.batch) return; \
    uint row_bytes = (ROW_BYTES_EXPR); \
    int valid_r = min(int(BM), int(p.rows - r0)); \
    int valid_b = min(int(BN), int(p.batch - b0)); \
    constexpr uint NK = (BK) / 16u; \
    constexpr uint WORK_ITEMS = (BM) * NK; \
    constexpr auto mm_desc = mpp::tensor_ops::matmul2d_descriptor( \
        (BN), (BM), (K_DESC), \
        false, true, true, \
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate \
    ); \
    mpp::tensor_ops::matmul2d<mm_desc, execution_simdgroups<4>> mm; \
    device half *x_nc = (device half *)x; \
    auto tX_proto = tensor( \
        x_nc, \
        dextents<int32_t, 2>(int(p.cols), int(p.batch)), \
        array<int, 2>({1, int(p.cols)}) \
    ); \
    auto tW_proto = tensor( \
        sw, \
        dextents<int32_t, 2>(int(BK), int(BM)), \
        array<int, 2>({1, int(BK)}) \
    ); \
    auto cT = mm.get_destination_cooperative_tensor<decltype(tX_proto), decltype(tW_proto), float>(); \
    _Pragma("clang loop unroll(full)") \
    for (uint16_t i = 0u; i < cT.get_capacity(); ++i) { \
        if (cT.is_valid_element(i)) { \
            cT[i] = 0.0f; \
        } \
    } \
    for (uint k0 = 0u; k0 < p.cols; k0 += (BK)) { \
        for (uint work = tid; work < WORK_ITEMS; work += 128u) { \
            uint row = work / NK; \
            uint k_chunk = work % NK; \
            uint k_pos = k0 + k_chunk * 16u; \
            uint half16 = (k_pos >> 4) & 1u; \
            (void)half16; \
            uint row_b = r0 + row; \
            threadgroup half *sw_dst = sw + row * (BK) + k_chunk * 16u; \
            threadgroup half4 *sw4 = (threadgroup half4 *)sw_dst; \
            if (row_b < p.rows && k_pos < p.cols) { \
                device const uchar *wr = w + ulong(row_b) * ulong(row_bytes); \
                DEQUANT_16_BODY \
            } else { \
                sw4[0] = half4(0.0h); \
                sw4[1] = half4(0.0h); \
                sw4[2] = half4(0.0h); \
                sw4[3] = half4(0.0h); \
            } \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        int k_ext = min(int(BK), int(p.cols - k0)); \
        auto tX = tensor( \
            x_nc + ulong(b0) * ulong(p.cols) + ulong(k0), \
            dextents<int32_t, 2>(k_ext, valid_b), \
            array<int, 2>({1, int(p.cols)}) \
        ); \
        auto tW = tensor( \
            sw, \
            dextents<int32_t, 2>(k_ext, int(BM)), \
            array<int, 2>({1, int(BK)}) \
        ); \
        mm.run(tX, tW, cT); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
    } \
    if (p.has_bias != 0u) { \
        _Pragma("clang loop unroll(full)") \
        for (uint16_t i = 0u; i < cT.get_capacity(); ++i) { \
            if (cT.is_valid_element(i)) { \
                auto idx = cT.get_multidimensional_index(i); \
                uint r = r0 + uint(idx[0]); \
                if (r < p.rows) { \
                    cT[i] += bias[r]; \
                } \
            } \
        } \
    } \
    auto tC = tensor( \
        out + ulong(b0) * ulong(p.rows) + ulong(r0), \
        dextents<int32_t, 2>(valid_r, valid_b), \
        array<int, 2>({1, int(p.rows)}) \
    ); \
    cT.store(tC); \
}

#define DEQUANT_Q4_0_BODY { \
    device const uchar *bp = wr + (k_pos >> 5) * 18u; \
    half d = *(device const half *)bp; \
    device const ushort *qs = (device const ushort *)(bp + 2u); \
    uint sh = half16 * 4u; \
    for (uint g = 0u; g < 4u; ++g) { \
        ushort ua = qs[g * 2u]; \
        ushort ub = qs[g * 2u + 1u]; \
        half4 q4 = half4( \
            (uint(ua) >> sh) & 0xFu, \
            (uint(ua >> 8) >> sh) & 0xFu, \
            (uint(ub) >> sh) & 0xFu, \
            (uint(ub >> 8) >> sh) & 0xFu \
        ); \
        sw4[g] = d * (q4 - 8.0h); \
    } \
}

#define DEQUANT_Q8_0_BODY { \
    device const uchar *bp = wr + (k_pos >> 5) * 34u; \
    half d = *(device const half *)bp; \
    device const ushort *qs = (device const ushort *)(bp + 2u + half16 * 16u); \
    for (uint g = 0u; g < 4u; ++g) { \
        ushort ua = qs[g * 2u]; \
        ushort ub = qs[g * 2u + 1u]; \
        half4 q4 = half4(char(ua), char(ua >> 8), char(ub), char(ub >> 8)); \
        sw4[g] = d * q4; \
    } \
}

#define DEQUANT_Q5_0_BODY { \
    device const uchar *bp = wr + (k_pos >> 5) * 22u; \
    float d = read_f16_aligned(bp); \
    uint qh = read_u32_le(bp + 2u); \
    if (half16 == 0u) { \
        for (uint l = 0u; l < 16u; ++l) { \
            uint q = uint(bp[6u + l] & 0x0Fu); \
            uint xh = ((qh >> l) << 4) & 0x10u; \
            sw_dst[l] = half(d * float(int(q | xh) - 16)); \
        } \
    } else { \
        for (uint l = 0u; l < 16u; ++l) { \
            uint q = uint(bp[6u + l] >> 4); \
            uint xh = (qh >> (l + 12u)) & 0x10u; \
            sw_dst[l] = half(d * float(int(q | xh) - 16)); \
        } \
    } \
}

#define DEQUANT_Q4_K_BODY { \
    uint sb_idx = k_pos >> 8; \
    uint sub = (k_pos & 255u) >> 5; \
    device const uchar *bp = wr + sb_idx * 144u; \
    uchar2 sm = get_scale_min_k4(sub, bp + 4u); \
    half2 dm = *(device const half2 *)bp; \
    half dsh = half(float(dm.x) * float(sm.x)); \
    half mnh = half(-(float(dm.y) * float(sm.y))); \
    uint c = sub >> 1; \
    uint shift = (sub & 1u) * 4u; \
    device const uint *qp = (device const uint *)(bp + 16u + c * 32u + half16 * 16u); \
    for (uint g = 0u; g < 4u; ++g) { \
        uint q = qp[g] >> shift; \
        half4 q4 = half4(q & 0xFu, (q >> 8) & 0xFu, (q >> 16) & 0xFu, (q >> 24) & 0xFu); \
        sw4[g] = fma(half4(dsh), q4, half4(mnh)); \
    } \
}

#define DEQUANT_Q5_K_BODY { \
    uint sb_idx = k_pos >> 8; \
    uint sub = (k_pos & 255u) >> 5; \
    device const uchar *bp = wr + sb_idx * 176u; \
    uchar2 sm = get_scale_min_k4(sub, bp + 4u); \
    half2 dm = *(device const half2 *)bp; \
    float ds = float(dm.x) * float(sm.x); \
    float mn = float(dm.y) * float(sm.y); \
    uint c = sub >> 1; \
    uint hi = sub & 1u; \
    uchar u_mask = uchar(1u << sub); \
    device const uchar *qh = bp + 16u + half16 * 16u; \
    device const uchar *qp = bp + 48u + c * 32u + half16 * 16u; \
    for (uint l = 0u; l < 16u; ++l) { \
        uchar qv = hi ? (qp[l] >> 4) : (qp[l] & 0x0Fu); \
        if (qh[l] & u_mask) qv += 16u; \
        sw_dst[l] = half(fma(ds, float(qv), -mn)); \
    } \
}

#define DEQUANT_Q6_K_BODY { \
    uint sb_idx = k_pos >> 8; \
    uint sub = (k_pos & 255u) >> 5; \
    uint sub16 = sub * 2u + half16; \
    uint h = sub16 >> 3; \
    uint qg = (sub16 >> 1) & 3u; \
    uint ql_base = h * 64u + (qg & 1u) * 32u + half16 * 16u; \
    uint ql_shift = (qg >= 2u) ? 4u : 0u; \
    uint qh_base = h * 32u + half16 * 16u; \
    uint qh_shift = qg * 2u; \
    device const uchar *bp = wr + sb_idx * 210u; \
    half sch = half(read_f16_aligned(bp + 208u) * float(char(bp[192u + sub16]))); \
    device const ushort *ql = (device const ushort *)(bp + ql_base); \
    device const ushort *qh = (device const ushort *)(bp + 128u + qh_base); \
    for (uint g = 0u; g < 4u; ++g) { \
        uint idx = g * 2u; \
        ushort l0 = ql[idx]; \
        ushort l1 = ql[idx + 1u]; \
        ushort h0 = qh[idx]; \
        ushort h1 = qh[idx + 1u]; \
        half4 q4 = half4( \
            ((uint(l0 & 0xFFu) >> ql_shift) & 0xFu) | (((uint(h0 & 0xFFu) >> qh_shift) & 3u) << 4), \
            ((uint(l0 >> 8)    >> ql_shift) & 0xFu) | (((uint(h0 >> 8)    >> qh_shift) & 3u) << 4), \
            ((uint(l1 & 0xFFu) >> ql_shift) & 0xFu) | (((uint(h1 & 0xFFu) >> qh_shift) & 3u) << 4), \
            ((uint(l1 >> 8)    >> ql_shift) & 0xFu) | (((uint(h1 >> 8)    >> qh_shift) & 3u) << 4) \
        ); \
        sw4[g] = sch * (q4 - 32.0h); \
    } \
}

#define DEQUANT_F16_BODY { \
    if (k_pos + 16u <= p.cols) { \
        device const packed_half4 *src4 = (device const packed_half4 *)(wr + k_pos * 2u); \
        sw4[0] = half4(src4[0]); \
        sw4[1] = half4(src4[1]); \
        sw4[2] = half4(src4[2]); \
        sw4[3] = half4(src4[3]); \
    } else { \
        for (uint l = 0u; l < 16u; ++l) { \
            uint k = k_pos + l; \
            sw_dst[l] = (k < p.cols) ? half(read_f16_le(wr + k * 2u)) : 0.0h; \
        } \
    } \
}

#define DEQUANT_BF16_BODY { \
    for (uint l = 0u; l < 16u; ++l) { \
        uint k = k_pos + l; \
        sw_dst[l] = (k < p.cols) ? half(read_bf16_le(wr + k * 2u)) : 0.0h; \
    } \
}

#define DEQUANT_F32_BODY { \
    for (uint l = 0u; l < 16u; ++l) { \
        uint k = k_pos + l; \
        sw_dst[l] = (k < p.cols) ? half(read_f32_le(wr + k * 4u)) : 0.0h; \
    } \
}

// Direct-tensor Metal 4 FP16 GEMM (zero threadgroup staging, zero K-loop, zero barriers).
// Hardware mpp::tensor_ops::matmul2d tiles K natively on Apple M5 Neural Accelerators.
#define DEFINE_MATMUL_TENSOR_F16_DIRECT(NAME, BM, BN, OUT_TYPE, STORE_BODY) \
kernel void NAME( \
    device const uchar *w [[buffer(0)]], \
    device const half *x [[buffer(1)]], \
    device const float *bias [[buffer(2)]], \
    device OUT_TYPE *out [[buffer(3)]], \
    constant MatmulParams &p [[buffer(4)]], \
    uint2 tg_id [[threadgroup_position_in_grid]] \
) { \
    uint r0 = tg_id.x * (BM); \
    uint b0 = tg_id.y * (BN); \
    if (r0 >= p.rows || b0 >= p.batch) return; \
    int valid_r = min(int(BM), int(p.rows - r0)); \
    int valid_b = min(int(BN), int(p.batch - b0)); \
    constexpr auto mm_desc = mpp::tensor_ops::matmul2d_descriptor( \
        (BN), (BM), static_cast<int>(dynamic_extent), \
        false, true, true, \
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply \
    ); \
    mpp::tensor_ops::matmul2d<mm_desc, execution_simdgroups<4>> mm; \
    device half *x_nc = (device half *)x; \
    device half *w_h = (device half *)w; \
    auto tX = tensor( \
        x_nc + ulong(b0) * ulong(p.cols), \
        dextents<int32_t, 2>(int(p.cols), valid_b), \
        array<int, 2>({1, int(p.cols)}) \
    ); \
    auto tW = tensor( \
        w_h + ulong(r0) * ulong(p.cols), \
        dextents<int32_t, 2>(int(p.cols), valid_r), \
        array<int, 2>({1, int(p.cols)}) \
    ); \
    auto cT = mm.get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>(); \
    mm.run(tX, tW, cT); \
    STORE_BODY \
}

#define STORE_F32_CT { \
    if (p.has_bias != 0u) { \
        _Pragma("clang loop unroll(full)") \
        for (uint16_t i = 0u; i < cT.get_capacity(); ++i) { \
            if (cT.is_valid_element(i)) { \
                auto idx = cT.get_multidimensional_index(i); \
                uint r = r0 + uint(idx[0]); \
                if (r < p.rows) { \
                    cT[i] += bias[r]; \
                } \
            } \
        } \
    } \
    auto tC = tensor( \
        out + ulong(b0) * ulong(p.rows) + ulong(r0), \
        dextents<int32_t, 2>(valid_r, valid_b), \
        array<int, 2>({1, int(p.rows)}) \
    ); \
    cT.store(tC); \
}

#define STORE_F16_CT { \
    _Pragma("clang loop unroll(full)") \
    for (uint16_t i = 0u; i < cT.get_capacity(); ++i) { \
        if (cT.is_valid_element(i)) { \
            auto idx = cT.get_multidimensional_index(i); \
            uint r = r0 + uint(idx[0]); \
            uint b = b0 + uint(idx[1]); \
            if (r < p.rows && b < p.batch) { \
                float v = cT[i]; \
                if (p.has_bias != 0u) v += bias[r]; \
                out[ulong(b) * ulong(p.rows) + ulong(r)] = half(v); \
            } \
        } \
    } \
}

// Tile 64x64: BK=32 (32-weight quants & floats), BK=64 (256-weight K-quants)
DEFINE_MATMUL_TENSOR(matmul_tensor_q4_0_t64, 64, 64, 32, 32,                                (p.cols / 32u) * 18u,  DEQUANT_Q4_0_BODY)
DEFINE_MATMUL_TENSOR(matmul_tensor_q8_0_t64, 64, 64, 32, 32,                                (p.cols / 32u) * 34u,  DEQUANT_Q8_0_BODY)
DEFINE_MATMUL_TENSOR(matmul_tensor_q5_0_t64, 64, 64, 32, 32,                                (p.cols / 32u) * 22u,  DEQUANT_Q5_0_BODY)
DEFINE_MATMUL_TENSOR(matmul_tensor_q4_k_t64, 64, 64, 64, 64,                                (p.cols / 256u) * 144u, DEQUANT_Q4_K_BODY)
DEFINE_MATMUL_TENSOR(matmul_tensor_q5_k_t64, 64, 64, 64, 64,                                (p.cols / 256u) * 176u, DEQUANT_Q5_K_BODY)
DEFINE_MATMUL_TENSOR(matmul_tensor_q6_k_t64, 64, 64, 64, 64,                                (p.cols / 256u) * 210u, DEQUANT_Q6_K_BODY)
DEFINE_MATMUL_TENSOR_F16_DIRECT(matmul_tensor_f16_t64,  64, 64, float, STORE_F32_CT)
DEFINE_MATMUL_TENSOR(matmul_tensor_bf16_t64, 64, 64, 32, static_cast<int>(dynamic_extent),  p.cols * 2u,           DEQUANT_BF16_BODY)
DEFINE_MATMUL_TENSOR(matmul_tensor_f32_t64,  64, 64, 32, static_cast<int>(dynamic_extent),  p.cols * 4u,           DEQUANT_F32_BODY)

// Tile 64x128: halves weight dequant work on large matrices (batch >= 96 && rows >= 2048)
DEFINE_MATMUL_TENSOR(matmul_tensor_q4_0_t128, 64, 128, 32, 32,                               (p.cols / 32u) * 18u,  DEQUANT_Q4_0_BODY)
DEFINE_MATMUL_TENSOR(matmul_tensor_q8_0_t128, 64, 128, 32, 32,                               (p.cols / 32u) * 34u,  DEQUANT_Q8_0_BODY)
DEFINE_MATMUL_TENSOR(matmul_tensor_q5_0_t128, 64, 128, 32, 32,                               (p.cols / 32u) * 22u,  DEQUANT_Q5_0_BODY)
DEFINE_MATMUL_TENSOR(matmul_tensor_q4_k_t128, 64, 128, 64, 64,                               (p.cols / 256u) * 144u, DEQUANT_Q4_K_BODY)
DEFINE_MATMUL_TENSOR(matmul_tensor_q5_k_t128, 64, 128, 64, 64,                               (p.cols / 256u) * 176u, DEQUANT_Q5_K_BODY)
DEFINE_MATMUL_TENSOR(matmul_tensor_q6_k_t128, 64, 128, 64, 64,                               (p.cols / 256u) * 210u, DEQUANT_Q6_K_BODY)
DEFINE_MATMUL_TENSOR_F16_DIRECT(matmul_tensor_f16_t128,         64, 128, float, STORE_F32_CT)
DEFINE_MATMUL_TENSOR_F16_DIRECT(matmul_tensor_f16_t128_out_f16, 64, 128, half,  STORE_F16_CT)
DEFINE_MATMUL_TENSOR(matmul_tensor_bf16_t128, 64, 128, 32, static_cast<int>(dynamic_extent), p.cols * 2u,           DEQUANT_BF16_BODY)
DEFINE_MATMUL_TENSOR(matmul_tensor_f32_t128,  64, 128, 32, static_cast<int>(dynamic_extent), p.cols * 4u,           DEQUANT_F32_BODY)

// ============================================================================
// Metal 4 Tensor Core FlashAttention (NSG=4, optional sliding window & softcap)
// grid: (n_heads, ceil(batch / BQ), 1), tg: (32, 4, 1)
// Computes S = Q_scaled * K^T and O += P * V on M5 Neural Accelerators;
// writes FP16 attention output directly into x_half_buf (zero cast for O proj).
// ============================================================================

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

#define DEFINE_FA_TENSOR(NAME, BQ, DK) \
kernel void NAME( \
    device const float *q [[buffer(0)]], \
    device const half *k_cache [[buffer(1)]], \
    device const half *v_cache [[buffer(2)]], \
    device half *out_h [[buffer(3)]], \
    constant AttnParams &p [[buffer(4)]], \
    uint2 tg_id [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]], \
    uint simd_id [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]] \
) { \
    constexpr uint ROWS_PER_SG = (BQ) / 4u; \
    uint b0 = tg_id.y * (BQ); \
    if (b0 >= p.batch) return; \
    uint h = tg_id.x; \
    uint heads_per_kv = p.n_heads / p.n_kv_heads; \
    uint kv_h = h / heads_per_kv; \
    uint max_pos_tg = p.start_pos + min(p.batch - 1u, b0 + (BQ) - 1u); \
    if (p.bidir_end > 0u && (p.start_pos + b0) < p.bidir_end) { \
        max_pos_tg = max(max_pos_tg, p.bidir_end - 1u); \
    } \
    uint min_kv_tg = (p.window_size > 0u && (p.start_pos + b0 + 1u) > p.window_size) \
        ? (p.start_pos + b0 + 1u - p.window_size) \
        : 0u; \
    uint kv_start = (min_kv_tg / 32u) * 32u; \
    threadgroup half sh_q[(BQ) * (DK)]; \
    threadgroup float sh_s[(BQ) * 32u]; \
    threadgroup half sh_p[(BQ) * 32u]; \
    threadgroup float sh_rescale[(BQ)]; \
    threadgroup float sh_inv_l[(BQ)]; \
    constexpr uint DK4 = (DK) / 4u; \
    constexpr uint Q_ITEMS4 = (BQ) * DK4; \
    for (uint i = tid; i < Q_ITEMS4; i += 128u) { \
        uint qr = i / DK4; \
        uint d4 = i % DK4; \
        threadgroup half4 *sh_q4 = (threadgroup half4 *)(sh_q + qr * (DK)); \
        if (b0 + qr < p.batch) { \
            device const float4 *qh4 = (device const float4 *)(q + (ulong(b0 + qr) * ulong(p.n_heads) + ulong(h)) * ulong(DK)); \
            sh_q4[d4] = half4(qh4[d4] * p.scale); \
        } else { \
            sh_q4[d4] = half4(0.0h); \
        } \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    device half *k_head = (device half *)(k_cache + ulong(p.layer_off) + ulong(kv_h) * ulong(DK)); \
    device half *v_head = (device half *)(v_cache + ulong(p.layer_off) + ulong(kv_h) * ulong(DK)); \
    constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor( \
        (BQ), 32, (DK), false, true, true, \
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply \
    ); \
    constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor( \
        (BQ), (DK), static_cast<int>(dynamic_extent), false, false, true, \
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate \
    ); \
    mpp::tensor_ops::matmul2d<qk_desc, execution_simdgroups<4>> mm_qk; \
    mpp::tensor_ops::matmul2d<pv_desc, execution_simdgroups<4>> mm_pv; \
    auto tQ = tensor(sh_q, dextents<int32_t, 2>((DK), (BQ)), array<int, 2>({1, (DK)})); \
    auto tS = tensor(sh_s, dextents<int32_t, 2>(32, (BQ)), array<int, 2>({1, 32})); \
    auto tP_proto = tensor(sh_p, dextents<int32_t, 2>(32, (BQ)), array<int, 2>({1, 32})); \
    auto tV_proto = tensor(v_head, dextents<int32_t, 2>((DK), 32), array<int, 2>({1, int(p.kv_dim)})); \
    auto oT = mm_pv.get_destination_cooperative_tensor<decltype(tP_proto), decltype(tV_proto), float>(); \
    _Pragma("clang loop unroll(full)") \
    for (uint16_t i = 0u; i < oT.get_capacity(); ++i) { \
        if (oT.is_valid_element(i)) { \
            oT[i] = 0.0f; \
        } \
    } \
    float m_row[ROWS_PER_SG]; \
    float l_row[ROWS_PER_SG]; \
    for (uint r = 0u; r < ROWS_PER_SG; ++r) { \
        m_row[r] = 0.0f; \
        l_row[r] = 0.0f; \
    } \
    for (uint kv0 = kv_start; kv0 <= max_pos_tg; kv0 += 32u) { \
        int kv_len = min(32, int(max_pos_tg + 1u - kv0)); \
        auto tK = tensor(k_head + ulong(kv0) * ulong(p.kv_dim), dextents<int32_t, 2>((DK), kv_len), array<int, 2>({1, int(p.kv_dim)})); \
        mm_qk.run(tQ, tK, tS); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        for (uint r = 0u; r < ROWS_PER_SG; ++r) { \
            uint qr = simd_id * ROWS_PER_SG + r; \
            uint b = b0 + qr; \
            uint pos = p.start_pos + b; \
            uint max_k = (p.bidir_end > 0u && pos < p.bidir_end) ? max(pos, p.bidir_end - 1u) : pos; \
            uint seq_len_q = max_k + 1u; \
            uint t_start_q = (p.window_size > 0u && seq_len_q > p.window_size) \
                ? (seq_len_q - p.window_size) \
                : 0u; \
            if (b < p.batch && kv0 <= max_k && (kv0 + 32u) > t_start_q) { \
                bool valid_col = (int(lane) < kv_len) && (kv0 + lane <= max_k) && (kv0 + lane >= t_start_q); \
                float s = valid_col ? sh_s[qr * 32u + lane] : -FLT_MAX; \
                if (valid_col && p.softcap > 0.0f) { \
                    s = p.softcap * tanh(clamp(s / p.softcap, -10.0f, 10.0f)); \
                } \
                float tile_max = simd_max(s); \
                float m_new = (l_row[r] == 0.0f) ? tile_max : max(m_row[r], tile_max); \
                float alpha = (l_row[r] == 0.0f) ? 0.0f : exp(m_row[r] - m_new); \
                float p_val = valid_col ? exp(s - m_new) : 0.0f; \
                float tile_sum = simd_sum(p_val); \
                l_row[r] = fma(l_row[r], alpha, tile_sum); \
                m_row[r] = m_new; \
                sh_p[qr * 32u + lane] = half(p_val); \
                if (lane == 0u) sh_rescale[qr] = alpha; \
            } else { \
                sh_p[qr * 32u + lane] = 0.0h; \
                if (lane == 0u) sh_rescale[qr] = 1.0f; \
            } \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        if (kv0 > kv_start) { \
            _Pragma("clang loop unroll(full)") \
            for (uint16_t i = 0u; i < oT.get_capacity(); ++i) { \
                if (oT.is_valid_element(i)) { \
                    oT[i] *= sh_rescale[oT.get_multidimensional_index(i)[1]]; \
                } \
            } \
        } \
        auto tP = tensor(sh_p, dextents<int32_t, 2>(kv_len, (BQ)), array<int, 2>({1, 32})); \
        auto tV = tensor(v_head + ulong(kv0) * ulong(p.kv_dim), dextents<int32_t, 2>((DK), kv_len), array<int, 2>({1, int(p.kv_dim)})); \
        mm_pv.run(tP, tV, oT); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
    } \
    if (lane == 0u) { \
        for (uint r = 0u; r < ROWS_PER_SG; ++r) { \
            sh_inv_l[simd_id * ROWS_PER_SG + r] = (l_row[r] > 0.0f) ? (1.0f / l_row[r]) : 0.0f; \
        } \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    _Pragma("clang loop unroll(full)") \
    for (uint16_t i = 0u; i < oT.get_capacity(); ++i) { \
        if (oT.is_valid_element(i)) { \
            auto idx = oT.get_multidimensional_index(i); \
            uint qr = uint(idx[1]); \
            uint d = uint(idx[0]); \
            if (b0 + qr < p.batch) { \
                out_h[(ulong(b0 + qr) * ulong(p.n_heads) + ulong(h)) * ulong(DK) + d] = \
                    half(oT[i] * sh_inv_l[qr]); \
            } \
        } \
    } \
}

DEFINE_FA_TENSOR(fa_tensor_d64,  32, 64)
DEFINE_FA_TENSOR(fa_tensor_d128, 32, 128)
DEFINE_FA_TENSOR(fa_tensor_d256, 16, 256)

// ============================================================================
// Metal 4 Tensor Core Bidirectional ViT FlashAttention (head_dim=72 -> pad 80)
// grid: (n_heads, ceil(seq_len / 32), 1), tg: (32, 4, 1)
// Computes S = Q_scaled * K^T and O += P * V on M5 Neural Accelerators.
// ============================================================================

struct VitAttnParams {
    uint seq_len;
    uint n_heads;
    uint head_dim;
    uint hidden_dim;
    float scale;
};

kernel void fa_vit_tensor_d72(
    device const float *q [[buffer(0)]],
    device const float *k [[buffer(1)]],
    device const float *v [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant VitAttnParams &p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BQ = 32u;
    constexpr uint BKV = 32u;
    constexpr uint DK_PAD = 80u;
    constexpr uint DK_PAD4 = DK_PAD / 4u; // 20 half4s (cols 0..17 valid, 18..19 zero-padded)
    constexpr uint DK_VAL4 = 18u;         // 72 / 4
    constexpr uint ROWS_PER_SG = BQ / 4u; // 8

    uint b0 = tg_id.y * BQ;
    if (b0 >= p.seq_len) return;
    uint h = tg_id.x;
    uint hidden4 = p.hidden_dim >> 2;
    ulong head_off4 = ulong(h) * ulong(DK_VAL4);

    // 21.25 KB total threadgroup memory.
    threadgroup half sh_q[BQ * DK_PAD];
    threadgroup half sh_k[BKV * DK_PAD];
    threadgroup half sh_v[BKV * DK_PAD];
    threadgroup float sh_s[BQ * BKV];
    threadgroup half sh_p[BQ * BKV];
    threadgroup float sh_rescale[BQ];
    threadgroup float sh_inv_l[BQ];

    device const float4 *q4_base = (device const float4 *)q + head_off4;
    device const float4 *k4_base = (device const float4 *)k + head_off4;
    device const float4 *v4_base = (device const float4 *)v + head_off4;

    constexpr uint ITEMS4 = BQ * DK_PAD4; // 640
    for (uint i = tid; i < ITEMS4; i += 128u) {
        uint qr = i / DK_PAD4;
        uint d4 = i % DK_PAD4;
        threadgroup half4 *dst = (threadgroup half4 *)(sh_q + qr * DK_PAD);
        if (b0 + qr < p.seq_len && d4 < DK_VAL4) {
            dst[d4] = half4(q4_base[ulong(b0 + qr) * ulong(hidden4) + d4] * p.scale);
        } else {
            dst[d4] = half4(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
        int(BQ), int(BKV), int(DK_PAD), false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply
    );
    constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(
        int(BQ), int(DK_PAD), int(BKV), false, false, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<qk_desc, execution_simdgroups<4>> mm_qk;
    mpp::tensor_ops::matmul2d<pv_desc, execution_simdgroups<4>> mm_pv;

    auto tQ = tensor(sh_q, dextents<int32_t, 2>(int(DK_PAD), int(BQ)), array<int, 2>({1, int(DK_PAD)}));
    auto tK = tensor(sh_k, dextents<int32_t, 2>(int(DK_PAD), int(BKV)), array<int, 2>({1, int(DK_PAD)}));
    auto tS = tensor(sh_s, dextents<int32_t, 2>(int(BKV), int(BQ)), array<int, 2>({1, int(BKV)}));
    auto tP = tensor(sh_p, dextents<int32_t, 2>(int(BKV), int(BQ)), array<int, 2>({1, int(BKV)}));
    auto tV = tensor(sh_v, dextents<int32_t, 2>(int(DK_PAD), int(BKV)), array<int, 2>({1, int(DK_PAD)}));

    auto oT = mm_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0u; i < oT.get_capacity(); ++i) {
        if (oT.is_valid_element(i)) {
            oT[i] = 0.0f;
        }
    }

    float m_row[ROWS_PER_SG];
    float l_row[ROWS_PER_SG];
    for (uint r = 0u; r < ROWS_PER_SG; ++r) {
        m_row[r] = 0.0f;
        l_row[r] = 0.0f;
    }

    for (uint kv0 = 0u; kv0 < p.seq_len; kv0 += BKV) {
        for (uint i = tid; i < ITEMS4; i += 128u) {
            uint kr = i / DK_PAD4;
            uint d4 = i % DK_PAD4;
            threadgroup half4 *kd = (threadgroup half4 *)(sh_k + kr * DK_PAD);
            threadgroup half4 *vd = (threadgroup half4 *)(sh_v + kr * DK_PAD);
            if (kv0 + kr < p.seq_len && d4 < DK_VAL4) {
                ulong off4 = ulong(kv0 + kr) * ulong(hidden4) + d4;
                kd[d4] = half4(k4_base[off4]);
                vd[d4] = half4(v4_base[off4]);
            } else {
                kd[d4] = half4(0.0h);
                vd[d4] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        mm_qk.run(tQ, tK, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool valid_col = (kv0 + lane) < p.seq_len;
        for (uint r = 0u; r < ROWS_PER_SG; ++r) {
            uint qr = simd_id * ROWS_PER_SG + r;
            if (b0 + qr < p.seq_len) {
                float s = valid_col ? sh_s[qr * BKV + lane] : -FLT_MAX;
                float tile_max = simd_max(s);
                float m_new = (l_row[r] == 0.0f) ? tile_max : max(m_row[r], tile_max);
                float alpha = (l_row[r] == 0.0f) ? 0.0f : exp(m_row[r] - m_new);
                float p_val = valid_col ? exp(s - m_new) : 0.0f;
                float tile_sum = simd_sum(p_val);
                l_row[r] = fma(l_row[r], alpha, tile_sum);
                m_row[r] = m_new;
                sh_p[qr * BKV + lane] = half(p_val);
                if (lane == 0u) sh_rescale[qr] = alpha;
            } else {
                sh_p[qr * BKV + lane] = 0.0h;
                if (lane == 0u) sh_rescale[qr] = 1.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (kv0 > 0u) {
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0u; i < oT.get_capacity(); ++i) {
                if (oT.is_valid_element(i)) {
                    oT[i] *= sh_rescale[oT.get_multidimensional_index(i)[1]];
                }
            }
        }

        mm_pv.run(tP, tV, oT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane == 0u) {
        for (uint r = 0u; r < ROWS_PER_SG; ++r) {
            sh_inv_l[simd_id * ROWS_PER_SG + r] = (l_row[r] > 0.0f) ? (1.0f / l_row[r]) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0u; i < oT.get_capacity(); ++i) {
        if (oT.is_valid_element(i)) {
            auto idx = oT.get_multidimensional_index(i);
            uint qr = uint(idx[1]);
            uint d = uint(idx[0]);
            if (b0 + qr < p.seq_len && d < 72u) {
                out[ulong(b0 + qr) * ulong(p.hidden_dim) + ulong(h) * 72ul + d] =
                    oT[i] * sh_inv_l[qr];
            }
        }
    }
}

// ============================================================================
// Metal 4 v5 ViT Bidirectional FlashAttention (BQ=32, BKV=64, DK=72)
// grid: (n_heads, ceil(seq_len / 32), 1), tg: (32, 4, 1)
// `fa_vit_tensor_d72_h`: direct device `half` tensor reads for Q/K/V (ZERO sh_q/sh_k/sh_v,
// 12.25 KB SMEM, zero register spill, 64 KV tokens/step, 1-cycle exp2).
// `fa_vit_tensor_d72_f16`: F32 Q/K/V -> F16 out fallback (BQ=32, BKV=32).
// ============================================================================

kernel void fa_vit_tensor_d72_h(
    device const half *q [[buffer(0)]],
    device const half *k [[buffer(1)]],
    device const half *v [[buffer(2)]],
    device half *out [[buffer(3)]],
    constant VitAttnParams &p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BQ = 32u;
    constexpr uint BKV = 128u;
    constexpr uint DK = 72u;
    constexpr uint ROWS_PER_SG = BQ / 4u; // 8

    uint b0 = tg_id.y * BQ;
    if (b0 >= p.seq_len) return;
    int valid_q = min(int(BQ), int(p.seq_len - b0));
    uint h = tg_id.x;
    float scale_log2 = p.scale * 1.4426950408889634f;

    // 16.25 KB total SMEM: sh_p aliases sh_s (row-disjoint across simdgroups, synced by simd_max).
    threadgroup float sh_s[BQ * BKV];
    threadgroup half *sh_p = (threadgroup half *)sh_s;
    threadgroup float sh_rescale[BQ];
    threadgroup float sh_inv_l[BQ];

    device half *q_head = (device half *)(q + ulong(h) * ulong(DK));
    device half *k_head = (device half *)(k + ulong(h) * ulong(DK));
    device half *v_head = (device half *)(v + ulong(h) * ulong(DK));

    constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
        int(BQ), int(BKV), static_cast<int>(dynamic_extent), false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply
    );
    constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(
        int(BQ), int(DK), int(BKV), false, false, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<qk_desc, execution_simdgroups<4>> mm_qk;
    mpp::tensor_ops::matmul2d<pv_desc, execution_simdgroups<4>> mm_pv;

    auto tQ = tensor(
        q_head + ulong(b0) * ulong(p.hidden_dim),
        dextents<int32_t, 2>(int(DK), valid_q),
        array<int, 2>({1, int(p.hidden_dim)})
    );
    auto tS = tensor(sh_s, dextents<int32_t, 2>(int(BKV), int(BQ)), array<int, 2>({1, int(BKV)}));
    auto tP = tensor(sh_p, dextents<int32_t, 2>(int(BKV), int(BQ)), array<int, 2>({1, int(BKV * 2u)}));
    auto tV_proto = tensor(v_head, dextents<int32_t, 2>(int(DK), int(BKV)), array<int, 2>({1, int(p.hidden_dim)}));

    auto oT = mm_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV_proto), float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0u; i < oT.get_capacity(); ++i) {
        if (oT.is_valid_element(i)) {
            oT[i] = 0.0f;
        }
    }

    float m_row[ROWS_PER_SG];
    float l_row[ROWS_PER_SG];
    for (uint r = 0u; r < ROWS_PER_SG; ++r) {
        m_row[r] = 0.0f;
        l_row[r] = 0.0f;
    }

    for (uint kv0 = 0u; kv0 < p.seq_len; kv0 += BKV) {
        int kv_len = min(int(BKV), int(p.seq_len - kv0));
        auto tK = tensor(
            k_head + ulong(kv0) * ulong(p.hidden_dim),
            dextents<int32_t, 2>(int(DK), kv_len),
            array<int, 2>({1, int(p.hidden_dim)})
        );
        mm_qk.run(tQ, tK, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool v0 = int(lane) < kv_len;
        bool v1 = int(lane + 32u) < kv_len;
        bool v2 = int(lane + 64u) < kv_len;
        bool v3 = int(lane + 96u) < kv_len;
        for (uint r = 0u; r < ROWS_PER_SG; ++r) {
            uint qr = simd_id * ROWS_PER_SG + r;
            uint s_off = qr * BKV + lane;
            uint p_off = qr * (BKV * 2u) + lane;
            if (b0 + qr < p.seq_len) {
                float s0 = v0 ? (sh_s[s_off]       * scale_log2) : -FLT_MAX;
                float s1 = v1 ? (sh_s[s_off + 32u] * scale_log2) : -FLT_MAX;
                float s2 = v2 ? (sh_s[s_off + 64u] * scale_log2) : -FLT_MAX;
                float s3 = v3 ? (sh_s[s_off + 96u] * scale_log2) : -FLT_MAX;
                float tile_max = simd_max(max(max(s0, s1), max(s2, s3)));
                float m_new = (l_row[r] == 0.0f) ? tile_max : max(m_row[r], tile_max);
                float alpha = (l_row[r] == 0.0f) ? 0.0f : exp2(m_row[r] - m_new);
                float p0 = v0 ? exp2(s0 - m_new) : 0.0f;
                float p1 = v1 ? exp2(s1 - m_new) : 0.0f;
                float p2 = v2 ? exp2(s2 - m_new) : 0.0f;
                float p3 = v3 ? exp2(s3 - m_new) : 0.0f;
                float tile_sum = simd_sum((p0 + p1) + (p2 + p3));
                l_row[r] = fma(l_row[r], alpha, tile_sum);
                m_row[r] = m_new;
                sh_p[p_off]       = half(p0);
                sh_p[p_off + 32u] = half(p1);
                sh_p[p_off + 64u] = half(p2);
                sh_p[p_off + 96u] = half(p3);
                if (lane == 0u) sh_rescale[qr] = alpha;
            } else {
                sh_p[p_off]       = 0.0h;
                sh_p[p_off + 32u] = 0.0h;
                sh_p[p_off + 64u] = 0.0h;
                sh_p[p_off + 96u] = 0.0h;
                if (lane == 0u) sh_rescale[qr] = 1.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (kv0 > 0u) {
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0u; i < oT.get_capacity(); ++i) {
                if (oT.is_valid_element(i)) {
                    oT[i] *= sh_rescale[oT.get_multidimensional_index(i)[1]];
                }
            }
        }

        auto tV = tensor(
            v_head + ulong(kv0) * ulong(p.hidden_dim),
            dextents<int32_t, 2>(int(DK), kv_len),
            array<int, 2>({1, int(p.hidden_dim)})
        );
        mm_pv.run(tP, tV, oT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane == 0u) {
        for (uint r = 0u; r < ROWS_PER_SG; ++r) {
            sh_inv_l[simd_id * ROWS_PER_SG + r] = (l_row[r] > 0.0f) ? (1.0f / l_row[r]) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0u; i < oT.get_capacity(); ++i) {
        if (oT.is_valid_element(i)) {
            auto idx = oT.get_multidimensional_index(i);
            uint qr = uint(idx[1]);
            uint d = uint(idx[0]);
            if (b0 + qr < p.seq_len && d < DK) {
                out[ulong(b0 + qr) * ulong(p.hidden_dim) + ulong(h) * ulong(DK) + d] =
                    half(oT[i] * sh_inv_l[qr]);
            }
        }
    }
}

kernel void fa_vit_tensor_d72_f16(
    device const float *q [[buffer(0)]],
    device const float *k [[buffer(1)]],
    device const float *v [[buffer(2)]],
    device half *out [[buffer(3)]],
    constant VitAttnParams &p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BQ = 32u;
    constexpr uint BKV = 32u;
    constexpr uint DK_PAD = 80u;
    constexpr uint DK_PAD4 = DK_PAD / 4u;
    constexpr uint DK_VAL4 = 18u;
    constexpr uint ROWS_PER_SG = BQ / 4u;

    uint b0 = tg_id.y * BQ;
    if (b0 >= p.seq_len) return;
    uint h = tg_id.x;
    uint hidden4 = p.hidden_dim >> 2;
    ulong head_off4 = ulong(h) * ulong(DK_VAL4);
    float scale_log2 = p.scale * 1.4426950408889634f;

    threadgroup half sh_q[BQ * DK_PAD];
    threadgroup half sh_kv[BKV * DK_PAD];
    threadgroup float sh_s[BQ * BKV];
    threadgroup half sh_p[BQ * BKV];
    threadgroup float sh_rescale[BQ];
    threadgroup float sh_inv_l[BQ];

    device const float4 *q4_base = (device const float4 *)q + head_off4;
    device const float4 *k4_base = (device const float4 *)k + head_off4;
    device const float4 *v4_base = (device const float4 *)v + head_off4;

    constexpr uint ITEMS4 = BQ * DK_PAD4;
    for (uint i = tid; i < ITEMS4; i += 128u) {
        uint qr = i / DK_PAD4;
        uint d4 = i % DK_PAD4;
        threadgroup half4 *dst = (threadgroup half4 *)(sh_q + qr * DK_PAD);
        if (b0 + qr < p.seq_len && d4 < DK_VAL4) {
            dst[d4] = half4(q4_base[ulong(b0 + qr) * ulong(hidden4) + d4] * scale_log2);
        } else {
            dst[d4] = half4(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
        int(BQ), int(BKV), int(DK_PAD), false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply
    );
    constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(
        int(BQ), int(DK_PAD), int(BKV), false, false, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<qk_desc, execution_simdgroups<4>> mm_qk;
    mpp::tensor_ops::matmul2d<pv_desc, execution_simdgroups<4>> mm_pv;

    auto tQ  = tensor(sh_q,  dextents<int32_t, 2>(int(DK_PAD), int(BQ)),  array<int, 2>({1, int(DK_PAD)}));
    auto tKV = tensor(sh_kv, dextents<int32_t, 2>(int(DK_PAD), int(BKV)), array<int, 2>({1, int(DK_PAD)}));
    auto tS  = tensor(sh_s,  dextents<int32_t, 2>(int(BKV),    int(BQ)),  array<int, 2>({1, int(BKV)}));
    auto tP  = tensor(sh_p,  dextents<int32_t, 2>(int(BKV),    int(BQ)),  array<int, 2>({1, int(BKV)}));

    auto oT = mm_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tKV), float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0u; i < oT.get_capacity(); ++i) {
        if (oT.is_valid_element(i)) {
            oT[i] = 0.0f;
        }
    }

    float m_row[ROWS_PER_SG];
    float l_row[ROWS_PER_SG];
    for (uint r = 0u; r < ROWS_PER_SG; ++r) {
        m_row[r] = 0.0f;
        l_row[r] = 0.0f;
    }

    for (uint kv0 = 0u; kv0 < p.seq_len; kv0 += BKV) {
        for (uint i = tid; i < ITEMS4; i += 128u) {
            uint kr = i / DK_PAD4;
            uint d4 = i % DK_PAD4;
            threadgroup half4 *kd = (threadgroup half4 *)(sh_kv + kr * DK_PAD);
            if (kv0 + kr < p.seq_len && d4 < DK_VAL4) {
                kd[d4] = half4(k4_base[ulong(kv0 + kr) * ulong(hidden4) + d4]);
            } else {
                kd[d4] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        mm_qk.run(tQ, tKV, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool valid_col = (kv0 + lane) < p.seq_len;
        for (uint r = 0u; r < ROWS_PER_SG; ++r) {
            uint qr = simd_id * ROWS_PER_SG + r;
            if (b0 + qr < p.seq_len) {
                float s = valid_col ? sh_s[qr * BKV + lane] : -FLT_MAX;
                float tile_max = simd_max(s);
                float m_new = (l_row[r] == 0.0f) ? tile_max : max(m_row[r], tile_max);
                float alpha = (l_row[r] == 0.0f) ? 0.0f : exp2(m_row[r] - m_new);
                float p_val = valid_col ? exp2(s - m_new) : 0.0f;
                float tile_sum = simd_sum(p_val);
                l_row[r] = fma(l_row[r], alpha, tile_sum);
                m_row[r] = m_new;
                sh_p[qr * BKV + lane] = half(p_val);
                if (lane == 0u) sh_rescale[qr] = alpha;
            } else {
                sh_p[qr * BKV + lane] = 0.0h;
                if (lane == 0u) sh_rescale[qr] = 1.0f;
            }
        }
        for (uint i = tid; i < ITEMS4; i += 128u) {
            uint kr = i / DK_PAD4;
            uint d4 = i % DK_PAD4;
            threadgroup half4 *vd = (threadgroup half4 *)(sh_kv + kr * DK_PAD);
            if (kv0 + kr < p.seq_len && d4 < DK_VAL4) {
                vd[d4] = half4(v4_base[ulong(kv0 + kr) * ulong(hidden4) + d4]);
            } else {
                vd[d4] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (kv0 > 0u) {
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0u; i < oT.get_capacity(); ++i) {
                if (oT.is_valid_element(i)) {
                    oT[i] *= sh_rescale[oT.get_multidimensional_index(i)[1]];
                }
            }
        }

        mm_pv.run(tP, tKV, oT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane == 0u) {
        for (uint r = 0u; r < ROWS_PER_SG; ++r) {
            sh_inv_l[simd_id * ROWS_PER_SG + r] = (l_row[r] > 0.0f) ? (1.0f / l_row[r]) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0u; i < oT.get_capacity(); ++i) {
        if (oT.is_valid_element(i)) {
            auto idx = oT.get_multidimensional_index(i);
            uint qr = uint(idx[1]);
            uint d = uint(idx[0]);
            if (b0 + qr < p.seq_len && d < 72u) {
                out[ulong(b0 + qr) * ulong(p.hidden_dim) + ulong(h) * 72ul + d] =
                    half(oT[i] * sh_inv_l[qr]);
            }
        }
    }
}
