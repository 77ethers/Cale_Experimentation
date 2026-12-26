// BB4 Fast Engine (Path C): Clean Zero-PyTorch C++20 mmap INT8xINT4 / INT8xINT3 / MoE Inference Engine.
//
// Features:
//  - Zero PyTorch, zero Python, zero heavy frameworks (~120 KB binary + libc/libgomp).
//  - Direct read-only mmap() of 64-byte-aligned .bb4 weights (Dense Qwen3/Qwen2.5 AND Sparse MoE).
//  - Pure-integer Q8_0 activation x {Q4_G32, Q4_G64, Q3_G32, Q8_G32} dot products:
//      * x86-64 AVX-512BW: 64 weights/iter via _mm512_maddubs_epi16 + _mm512_madd_epi16
//        using exact zero-overflow identity: sum((u - zp) * xq) = sum(u * xq) - zp * sum(xq).
//      * x86-64 AVX2 fallback + portable ARM64 NEON / SDOT path for smartphones.
//  - Batched M-token tiled prefill (streams each weight row once across up to 8 prompt tokens).
//  - Growable FP16 head-major KV-cache with O(1) zero-copy in-place Prefix KV reuse!
//  - Optional token shortlist for LM-head argmax + native Sparse MoE top-k expert dispatch.
//  - Dual build: shared library (C ABI) AND standalone CLI (`--bench`, `--serve`).

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <limits>
#include <omp.h>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace {

constexpr uint32_t BB4_VERSION = 1;
constexpr uint32_t BB4_F32 = 0;
constexpr uint32_t BB4_Q8_G32 = 1;
constexpr uint32_t BB4_Q4_G32 = 2;
constexpr uint32_t BB4_Q4_G64 = 3;
constexpr uint32_t BB4_Q3_G32 = 4;

constexpr uint32_t BB4_FLAG_QK_NORM = 1u << 0;
constexpr uint32_t BB4_FLAG_ATTN_BIAS = 1u << 1;
constexpr uint32_t BB4_FLAG_TIED_EMBED = 1u << 2;
constexpr uint32_t BB4_FLAG_IS_MOE = 1u << 3;

#pragma pack(push, 1)
struct BB4Header {
    char magic[4];
    uint32_t version;
    uint32_t vocab_size;
    uint32_t d_model;
    uint32_t intermediate_size;
    uint32_t n_layers;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t max_seq_len;
    uint32_t eos_id_0;
    uint32_t eos_id_1;
    uint32_t think_close_id;
    float rms_norm_eps;
    float rope_theta;
    uint32_t flags;
    uint32_t n_experts;
    uint32_t top_k;
    uint32_t moe_intermediate_size;
    uint32_t n_tensors;
    uint32_t reserved0;
    uint32_t reserved1;
    uint32_t reserved2;
    uint32_t reserved_pad;
    uint64_t toc_offset;
    uint64_t data_offset;
    uint64_t file_size;
    uint64_t reserved3;
};

struct BB4TocEntry {
    uint64_t name_hash;
    uint64_t data_offset;
    uint64_t data_nbytes;
    uint32_t rows;
    uint32_t cols;
    uint32_t qtype;
    uint32_t flags;
    uint64_t reserved;
};
#pragma pack(pop)

static_assert(sizeof(BB4Header) == 128, "BB4Header must be 128 bytes");
static_assert(sizeof(BB4TocEntry) == 48, "BB4TocEntry must be 48 bytes");

inline uint64_t fnv1a_64(const std::string& s) {
    uint64_t h = 0xCBF29CE484222325ULL;
    for (unsigned char c : s) {
        h ^= static_cast<uint64_t>(c);
        h *= 0x100000001B3ULL;
    }
    return h;
}

inline size_t row_bytes_for_qtype(uint32_t cols, uint32_t qtype) {
    switch (qtype) {
        case BB4_F32: return static_cast<size_t>(cols) * 4;
        case BB4_Q8_G32: return static_cast<size_t>(cols) + (cols / 32) * 2;
        case BB4_Q4_G32: return (cols / 2) + (cols / 32) * 2;
        case BB4_Q4_G64: return (cols / 2) + (cols / 64) * 2;
        case BB4_Q3_G32: return (cols / 32) * 12 + (cols / 32) * 2;
        default: return 0;
    }
}

inline float fp16_to_f32(uint16_t h) {
#if defined(__F16C__)
    return _cvtsh_ss(h);
#else
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 127 - 14;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
#endif
}

inline uint16_t f32_to_fp16(float f) {
#if defined(__F16C__)
    return static_cast<uint16_t>(_cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
#else
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant = (mant | 0x00800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x00001000u) >> 13));
    } else if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x00001000u) >> 13));
#endif
}

struct TensorView {
    const uint8_t* ptr = nullptr;
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint32_t qtype = BB4_F32;
    size_t row_bytes = 0;
    bool valid() const { return ptr != nullptr; }
};

struct ExpertWeights {
    TensorView gate_proj;
    TensorView up_proj;
    TensorView down_proj;
};

struct LayerWeights {
    const float* input_ln = nullptr;
    const float* post_attn_ln = nullptr;
    TensorView q_proj;
    TensorView k_proj;
    TensorView v_proj;
    TensorView o_proj;
    const float* q_bias = nullptr;
    const float* k_bias = nullptr;
    const float* v_bias = nullptr;
    const float* q_norm = nullptr;
    const float* k_norm = nullptr;
    // Dense MLP
    TensorView gate_proj;
    TensorView up_proj;
    TensorView down_proj;
    // Sparse MoE MLP (when n_experts > 0)
    const float* router_w = nullptr;  // [n_experts, d_model]
    std::vector<ExpertWeights> experts;
};

// Q8_0 quantized activation buffers for M tokens x K dims (block size = 32)
struct Q8ActBatch {
    std::vector<int8_t> q;     // [M * K]
    std::vector<float> s;      // [M * (K/32)]
    std::vector<int32_t> sum;  // [M * (K/32)]

    void ensure(int M, int K) {
        size_t qn = static_cast<size_t>(M) * K;
        size_t gn = static_cast<size_t>(M) * (K / 32);
        if (q.size() < qn) q.resize(qn);
        if (s.size() < gn) s.resize(gn);
        if (sum.size() < gn) sum.resize(gn);
    }
};

// Quantize one FP32 vector of length K (multiple of 32) to Q8_0 (int8 [-127..127] + fp32 scale + int32 block sum)
static void quantize_vec_q8(const float* __restrict__ x, int K,
                            int8_t* __restrict__ xq,
                            float* __restrict__ xs,
                            int32_t* __restrict__ xsum) {
    const int ng = K >> 5;
#if defined(__AVX512F__) && defined(__AVX512BW__)
    const __m512 v127 = _mm512_set1_ps(127.0f);
    const __m512 vn127 = _mm512_set1_ps(-127.0f);
    const __m512 vabs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    const __m256i ones16 = _mm256_set1_epi16(1);
    for (int g = 0; g < ng; ++g) {
        const float* xg = x + (g << 5);
        __m512 v0 = _mm512_loadu_ps(xg);
        __m512 v1 = _mm512_loadu_ps(xg + 16);
        __m512 am = _mm512_max_ps(_mm512_and_ps(v0, vabs_mask), _mm512_and_ps(v1, vabs_mask));
        float amax = _mm512_reduce_max_ps(am);
        if (amax < 1e-12f) {
            xs[g] = 0.0f;
            xsum[g] = 0;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(xq + (g << 5)), _mm256_setzero_si256());
            continue;
        }
        float scale = amax * (1.0f / 127.0f);
        float inv = 127.0f / amax;
        xs[g] = scale;
        __m512 vinv = _mm512_set1_ps(inv);
        __m512i i0 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(v0, vinv), vn127), v127));
        __m512i i1 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(v1, vinv), vn127), v127));
        __m128i b0 = _mm512_cvtepi32_epi8(i0);
        __m128i b1 = _mm512_cvtepi32_epi8(i1);
        __m256i b32 = _mm256_inserti128_si256(_mm256_castsi128_si256(b0), b1, 1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(xq + (g << 5)), b32);
        // Fast exact block sum via i0 + i1
        xsum[g] = _mm512_reduce_add_epi32(_mm512_add_epi32(i0, i1));
    }
    (void)ones16;
#else
    for (int g = 0; g < ng; ++g) {
        const float* xg = x + (g << 5);
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            float a = std::fabs(xg[j]);
            if (a > amax) amax = a;
        }
        if (amax < 1e-12f) {
            xs[g] = 0.0f;
            xsum[g] = 0;
            std::memset(xq + (g << 5), 0, 32);
            continue;
        }
        xs[g] = amax * (1.0f / 127.0f);
        float inv = 127.0f / amax;
        int32_t s = 0;
        int8_t* dst = xq + (g << 5);
        for (int j = 0; j < 32; ++j) {
            int v = static_cast<int>(std::lrintf(xg[j] * inv));
            if (v > 127) v = 127;
            if (v < -127) v = -127;
            dst[j] = static_cast<int8_t>(v);
            s += v;
        }
        xsum[g] = s;
    }
#endif
}

#if defined(__AVX512F__) && defined(__AVX512BW__)
static inline int32_t hsum8_epi32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

static inline __m512i unpack_q4_64(const uint8_t* p, const __m256i mask0f) {
    // p[0..15] = block g0 split-nibble (lo=0..15, hi=16..31)
    // p[16..31] = block g1 split-nibble (lo=0..15, hi=16..31)
    __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    __m256i lo = _mm256_and_si256(raw, mask0f);
    __m256i hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask0f);
    __m256i u0 = _mm256_permute2x128_si256(lo, hi, 0x20);
    __m256i u1 = _mm256_permute2x128_si256(lo, hi, 0x31);
    return _mm512_inserti64x4(_mm512_castsi256_si512(u0), u1, 1);
}

static inline __m256i unpack_q3_32(const uint8_t* blk, const __m128i mask03) {
    // blk[0..7]: low 2 bits split-lane (0..7, 8..15, 16..23, 24..31)
    // blk[8..11]: uint32 bitmask of bit 2
    __m128i raw8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(blk));
    __m128i b0 = _mm_and_si128(raw8, mask03);
    __m128i b1 = _mm_and_si128(_mm_srli_epi16(raw8, 2), mask03);
    __m128i b2 = _mm_and_si128(_mm_srli_epi16(raw8, 4), mask03);
    __m128i b3 = _mm_and_si128(_mm_srli_epi16(raw8, 6), mask03);
    __m128i lo16 = _mm_unpacklo_epi64(b0, b1);
    __m128i hi16 = _mm_unpacklo_epi64(b2, b3);
    __m256i lo32 = _mm256_inserti128_si256(_mm256_castsi128_si256(lo16), hi16, 1);
    uint32_t hm;
    std::memcpy(&hm, blk + 8, 4);
    __m256i top4 = _mm256_maskz_set1_epi8(static_cast<__mmask32>(hm), 4);
    return _mm256_or_si256(lo32, top4);
}
#endif

// Exact dot product between one quantized weight row and one Q8_0 activation vector
static inline float dot_row_q8(const uint8_t* __restrict__ row,
                               uint32_t qtype, int K,
                               const int8_t* __restrict__ xq,
                               const float* __restrict__ xs,
                               const int32_t* __restrict__ xsum,
                               const float* __restrict__ xf32_opt) {
    if (qtype == BB4_F32) {
        const float* wf = reinterpret_cast<const float*>(row);
        float acc = 0.0f;
#if defined(__AVX512F__)
        __m512 va = _mm512_setzero_ps();
        int k = 0;
        for (; k + 15 < K; k += 16) {
            va = _mm512_fmadd_ps(_mm512_loadu_ps(wf + k), _mm512_loadu_ps(xf32_opt + k), va);
        }
        acc = _mm512_reduce_add_ps(va);
        for (; k < K; ++k) acc += wf[k] * xf32_opt[k];
#else
        for (int k = 0; k < K; ++k) acc += wf[k] * xf32_opt[k];
#endif
        return acc;
    }

    const int ng32 = K >> 5;

    if (qtype == BB4_Q4_G64 || qtype == BB4_Q4_G32) {
        const uint16_t* scales = reinterpret_cast<const uint16_t*>(row + (K >> 1));
        const bool is_g64 = (qtype == BB4_Q4_G64);
        float acc = 0.0f;
#if defined(__AVX512F__) && defined(__AVX512BW__)
        const __m256i mask0f = _mm256_set1_epi8(0x0F);
        const __m512i ones16 = _mm512_set1_epi16(1);
        int g = 0;
        for (; g + 1 < ng32; g += 2) {
            __m512i u64 = unpack_q4_64(row + (g << 4), mask0f);
            __m512i x64 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xq + (g << 5)));
            __m512i p16 = _mm512_maddubs_epi16(u64, x64);
            __m512i p32 = _mm512_madd_epi16(p16, ones16);
            int32_t d0 = hsum8_epi32(_mm512_castsi512_si256(p32)) - (xsum[g] << 3);
            int32_t d1 = hsum8_epi32(_mm512_extracti64x4_epi64(p32, 1)) - (xsum[g + 1] << 3);
            if (is_g64) {
                float sw = fp16_to_f32(scales[g >> 1]);
                acc += sw * (static_cast<float>(d0) * xs[g] + static_cast<float>(d1) * xs[g + 1]);
            } else {
                acc += fp16_to_f32(scales[g]) * xs[g] * static_cast<float>(d0)
                     + fp16_to_f32(scales[g + 1]) * xs[g + 1] * static_cast<float>(d1);
            }
        }
        for (; g < ng32; ++g) {
            const uint8_t* p = row + (g << 4);
            const int8_t* xg = xq + (g << 5);
            int32_t d = 0;
            for (int j = 0; j < 16; ++j) {
                d += static_cast<int32_t>(p[j] & 0x0Fu) * xg[j]
                   + static_cast<int32_t>(p[j] >> 4) * xg[j + 16];
            }
            d -= (xsum[g] << 3);
            float sw = fp16_to_f32(is_g64 ? scales[g >> 1] : scales[g]);
            acc += sw * xs[g] * static_cast<float>(d);
        }
#elif defined(__aarch64__)
        const uint8x16_t mask0f = vdupq_n_u8(0x0F);
        const int8x16_t bias8 = vdupq_n_s8(8);
        for (int g = 0; g < ng32; ++g) {
            uint8x16_t b = vld1q_u8(row + (g << 4));
            int8x16_t w0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(b, mask0f)), bias8);
            int8x16_t w1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(b, 4)), bias8);
            int8x16_t x0 = vld1q_s8(xq + (g << 5));
            int8x16_t x1 = vld1q_s8(xq + (g << 5) + 16);
#if defined(__ARM_FEATURE_DOTPROD)
            int32x4_t acc4 = vdotq_s32(vdupq_n_s32(0), w0, x0);
            acc4 = vdotq_s32(acc4, w1, x1);
            int32_t d = vaddvq_s32(acc4);
#else
            int16x8_t p0 = vmull_s8(vget_low_s8(w0), vget_low_s8(x0));
            p0 = vmlal_s8(p0, vget_high_s8(w0), vget_high_s8(x0));
            int16x8_t p1 = vmull_s8(vget_low_s8(w1), vget_low_s8(x1));
            p1 = vmlal_s8(p1, vget_high_s8(w1), vget_high_s8(x1));
            int32_t d = vaddlvq_s16(p0) + vaddlvq_s16(p1);
#endif
            float sw = fp16_to_f32(is_g64 ? scales[g >> 1] : scales[g]);
            acc += sw * xs[g] * static_cast<float>(d);
        }
#else
        for (int g = 0; g < ng32; ++g) {
            const uint8_t* p = row + (g << 4);
            const int8_t* xg = xq + (g << 5);
            int32_t d = 0;
            for (int j = 0; j < 16; ++j) {
                d += static_cast<int32_t>(p[j] & 0x0Fu) * xg[j]
                   + static_cast<int32_t>(p[j] >> 4) * xg[j + 16];
            }
            d -= (xsum[g] << 3);
            float sw = fp16_to_f32(is_g64 ? scales[g >> 1] : scales[g]);
            acc += sw * xs[g] * static_cast<float>(d);
        }
#endif
        return acc;
    }

    if (qtype == BB4_Q3_G32) {
        const uint16_t* scales = reinterpret_cast<const uint16_t*>(row + static_cast<size_t>(ng32) * 12);
        float acc = 0.0f;
#if defined(__AVX512F__) && defined(__AVX512BW__)
        const __m128i mask03 = _mm_set1_epi8(0x03);
        const __m512i ones16 = _mm512_set1_epi16(1);
        int g = 0;
        for (; g + 1 < ng32; g += 2) {
            __m256i u0 = unpack_q3_32(row + static_cast<size_t>(g) * 12, mask03);
            __m256i u1 = unpack_q3_32(row + static_cast<size_t>(g + 1) * 12, mask03);
            __m512i u64 = _mm512_inserti64x4(_mm512_castsi256_si512(u0), u1, 1);
            __m512i x64 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xq + (g << 5)));
            __m512i p16 = _mm512_maddubs_epi16(u64, x64);
            __m512i p32 = _mm512_madd_epi16(p16, ones16);
            int32_t d0 = hsum8_epi32(_mm512_castsi512_si256(p32)) - (xsum[g] << 2);
            int32_t d1 = hsum8_epi32(_mm512_extracti64x4_epi64(p32, 1)) - (xsum[g + 1] << 2);
            acc += fp16_to_f32(scales[g]) * xs[g] * static_cast<float>(d0)
                 + fp16_to_f32(scales[g + 1]) * xs[g + 1] * static_cast<float>(d1);
        }
        for (; g < ng32; ++g) {
            const uint8_t* blk = row + static_cast<size_t>(g) * 12;
            uint32_t hm;
            std::memcpy(&hm, blk + 8, 4);
            const int8_t* xg = xq + (g << 5);
            int32_t d = 0;
            for (int j = 0; j < 8; ++j) {
                uint8_t b = blk[j];
                d += static_cast<int32_t>((b & 3u) | (((hm >> j) & 1u) << 2)) * xg[j];
                d += static_cast<int32_t>(((b >> 2) & 3u) | (((hm >> (j + 8)) & 1u) << 2)) * xg[j + 8];
                d += static_cast<int32_t>(((b >> 4) & 3u) | (((hm >> (j + 16)) & 1u) << 2)) * xg[j + 16];
                d += static_cast<int32_t>(((b >> 6) & 3u) | (((hm >> (j + 24)) & 1u) << 2)) * xg[j + 24];
            }
            d -= (xsum[g] << 2);
            acc += fp16_to_f32(scales[g]) * xs[g] * static_cast<float>(d);
        }
#else
        for (int g = 0; g < ng32; ++g) {
            const uint8_t* blk = row + static_cast<size_t>(g) * 12;
            uint32_t hm;
            std::memcpy(&hm, blk + 8, 4);
            const int8_t* xg = xq + (g << 5);
            int32_t d = 0;
            for (int j = 0; j < 8; ++j) {
                uint8_t b = blk[j];
                d += static_cast<int32_t>((b & 3u) | (((hm >> j) & 1u) << 2)) * xg[j];
                d += static_cast<int32_t>(((b >> 2) & 3u) | (((hm >> (j + 8)) & 1u) << 2)) * xg[j + 8];
                d += static_cast<int32_t>(((b >> 4) & 3u) | (((hm >> (j + 16)) & 1u) << 2)) * xg[j + 16];
                d += static_cast<int32_t>(((b >> 6) & 3u) | (((hm >> (j + 24)) & 1u) << 2)) * xg[j + 24];
            }
            d -= (xsum[g] << 2);
            acc += fp16_to_f32(scales[g]) * xs[g] * static_cast<float>(d);
        }
#endif
        return acc;
    }

    if (qtype == BB4_Q8_G32) {
        const int8_t* wq = reinterpret_cast<const int8_t*>(row);
        const uint16_t* scales = reinterpret_cast<const uint16_t*>(row + K);
        float acc = 0.0f;
#if defined(__AVX512F__) && defined(__AVX512BW__)
        const __m512i zero = _mm512_setzero_si512();
        const __m512i ones16 = _mm512_set1_epi16(1);
        int g = 0;
        for (; g + 1 < ng32; g += 2) {
            __m512i w64 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(wq + (g << 5)));
            __m512i x64 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xq + (g << 5)));
            __m512i aw = _mm512_abs_epi8(w64);
            __mmask64 neg = _mm512_movepi8_mask(w64);
            __m512i sx64 = _mm512_mask_sub_epi8(x64, neg, zero, x64);
            __m512i p16 = _mm512_maddubs_epi16(aw, sx64);
            __m512i p32 = _mm512_madd_epi16(p16, ones16);
            int32_t d0 = hsum8_epi32(_mm512_castsi512_si256(p32));
            int32_t d1 = hsum8_epi32(_mm512_extracti64x4_epi64(p32, 1));
            acc += fp16_to_f32(scales[g]) * xs[g] * static_cast<float>(d0)
                 + fp16_to_f32(scales[g + 1]) * xs[g + 1] * static_cast<float>(d1);
        }
        for (; g < ng32; ++g) {
            int32_t d = 0;
            for (int j = 0; j < 32; ++j) d += static_cast<int32_t>(wq[(g << 5) + j]) * xq[(g << 5) + j];
            acc += fp16_to_f32(scales[g]) * xs[g] * static_cast<float>(d);
        }
#else
        for (int g = 0; g < ng32; ++g) {
            int32_t d = 0;
            for (int j = 0; j < 32; ++j) d += static_cast<int32_t>(wq[(g << 5) + j]) * xq[(g << 5) + j];
            acc += fp16_to_f32(scales[g]) * xs[g] * static_cast<float>(d);
        }
#endif
        return acc;
    }

    return 0.0f;
}

#if defined(__AVX512F__) && defined(__AVX512BW__)
// Fast AVX-512 dequantization of one row into FP32 (for compute-bound M>=8 tiled prefill)
static inline void dequant_row_to_f32_avx512(const uint8_t* __restrict__ row, uint32_t qtype, int K, float* __restrict__ dst) {
    if (qtype == BB4_F32) {
        std::memcpy(dst, row, static_cast<size_t>(K) * sizeof(float));
        return;
    }
    const int ng32 = K >> 5;
    if (qtype == BB4_Q4_G64 || qtype == BB4_Q4_G32) {
        const uint16_t* scales = reinterpret_cast<const uint16_t*>(row + (K >> 1));
        const bool is_g64 = (qtype == BB4_Q4_G64);
        const __m128i mask0f = _mm_set1_epi8(0x0F);
        const __m128i bias8 = _mm_set1_epi8(8);
        for (int g = 0; g < ng32; ++g) {
            __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + (g << 4)));
            __m128i q0 = _mm_sub_epi8(_mm_and_si128(b, mask0f), bias8);
            __m128i q1 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(b, 4), mask0f), bias8);
            __m512 vs = _mm512_set1_ps(fp16_to_f32(is_g64 ? scales[g >> 1] : scales[g]));
            _mm512_storeu_ps(dst + (g << 5), _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q0)), vs));
            _mm512_storeu_ps(dst + (g << 5) + 16, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q1)), vs));
        }
        return;
    }
    if (qtype == BB4_Q3_G32) {
        const uint16_t* scales = reinterpret_cast<const uint16_t*>(row + static_cast<size_t>(ng32) * 12);
        const __m128i mask03 = _mm_set1_epi8(0x03);
        const __m256i bias4 = _mm256_set1_epi8(4);
        for (int g = 0; g < ng32; ++g) {
            __m256i u32 = _mm256_sub_epi8(unpack_q3_32(row + static_cast<size_t>(g) * 12, mask03), bias4);
            __m512 vs = _mm512_set1_ps(fp16_to_f32(scales[g]));
            __m128i lo = _mm256_castsi256_si128(u32);
            __m128i hi = _mm256_extracti128_si256(u32, 1);
            _mm512_storeu_ps(dst + (g << 5), _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo)), vs));
            _mm512_storeu_ps(dst + (g << 5) + 16, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi)), vs));
        }
        return;
    }
    if (qtype == BB4_Q8_G32) {
        const int8_t* wq = reinterpret_cast<const int8_t*>(row);
        const uint16_t* scales = reinterpret_cast<const uint16_t*>(row + K);
        for (int g = 0; g < ng32; ++g) {
            __m512 vs = _mm512_set1_ps(fp16_to_f32(scales[g]));
            __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wq + (g << 5)));
            __m128i q1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wq + (g << 5) + 16));
            _mm512_storeu_ps(dst + (g << 5), _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q0)), vs));
            _mm512_storeu_ps(dst + (g << 5) + 16, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q1)), vs));
        }
        return;
    }
}
#endif

// Zero-horizontal-sum 4-row unrolled GEMV (M=1 decode) for Q4_G64 / Q4_G32 / Q3_G32
static void matmul_m1_q8(const TensorView& W, const float* bias,
                         const int8_t* xq, const float* xs, const int32_t* xsum,
                         const float* xf32, float* y, int n_threads) {
    const int O = static_cast<int>(W.rows);
    const int K = static_cast<int>(W.cols);
    const size_t rb = W.row_bytes;
    const uint8_t* base = W.ptr;

#if defined(__AVX512F__) && defined(__AVX512BW__)
    if ((W.qtype == BB4_Q4_G64 || W.qtype == BB4_Q4_G32) && (K % 64 == 0)) {
        const int ng32 = K >> 5;
        const bool is_g64 = (W.qtype == BB4_Q4_G64);
        const size_t sc_off = static_cast<size_t>(K >> 1);
        const __m256i mask0f = _mm256_set1_epi8(0x0F);
        const __m512i ones16 = _mm512_set1_epi16(1);

        #pragma omp parallel for num_threads(n_threads) schedule(static)
        for (int o = 0; o < O; o += 4) {
            if (o + 3 < O) {
                const uint8_t* r0 = base + static_cast<size_t>(o + 0) * rb;
                const uint8_t* r1 = base + static_cast<size_t>(o + 1) * rb;
                const uint8_t* r2 = base + static_cast<size_t>(o + 2) * rb;
                const uint8_t* r3 = base + static_cast<size_t>(o + 3) * rb;
                const uint16_t* s0 = reinterpret_cast<const uint16_t*>(r0 + sc_off);
                const uint16_t* s1 = reinterpret_cast<const uint16_t*>(r1 + sc_off);
                const uint16_t* s2 = reinterpret_cast<const uint16_t*>(r2 + sc_off);
                const uint16_t* s3 = reinterpret_cast<const uint16_t*>(r3 + sc_off);
                __m512 va0 = _mm512_setzero_ps(), va1 = _mm512_setzero_ps();
                __m512 va2 = _mm512_setzero_ps(), va3 = _mm512_setzero_ps();
                float corr0 = 0.0f, corr1 = 0.0f, corr2 = 0.0f, corr3 = 0.0f;

                for (int g = 0; g < ng32; g += 2) {
                    const size_t bo = static_cast<size_t>(g) << 4;
                    if (g + 6 < ng32) {
                        _mm_prefetch(reinterpret_cast<const char*>(r0 + bo + 96), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(r1 + bo + 96), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(r2 + bo + 96), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(r3 + bo + 96), _MM_HINT_T0);
                    }
                    __m512i x64 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xq + (g << 5)));
                    const float sx0 = xs[g];
                    const float sx1 = xs[g + 1];
                    const float xc0 = static_cast<float>(xsum[g] << 3) * sx0;
                    const float xc1 = static_cast<float>(xsum[g + 1] << 3) * sx1;
                    const __m512 vsx = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(sx0)), _mm256_set1_ps(sx1), 1);

                    auto acc_one = [&](const uint8_t* rp, const uint16_t* sp, __m512& va, float& corr) {
                        __m512i u64 = unpack_q4_64(rp + bo, mask0f);
                        __m512i p32 = _mm512_madd_epi16(_mm512_maddubs_epi16(u64, x64), ones16);
                        if (is_g64) {
                            float sw = fp16_to_f32(sp[g >> 1]);
                            va = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p32), _mm512_mul_ps(vsx, _mm512_set1_ps(sw)), va);
                            corr += sw * (xc0 + xc1);
                        } else {
                            float sw0 = fp16_to_f32(sp[g]);
                            float sw1 = fp16_to_f32(sp[g + 1]);
                            __m512 vsc = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(sw0 * sx0)), _mm256_set1_ps(sw1 * sx1), 1);
                            va = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p32), vsc, va);
                            corr += sw0 * xc0 + sw1 * xc1;
                        }
                    };
                    acc_one(r0, s0, va0, corr0);
                    acc_one(r1, s1, va1, corr1);
                    acc_one(r2, s2, va2, corr2);
                    acc_one(r3, s3, va3, corr3);
                }
                float a0 = _mm512_reduce_add_ps(va0) - corr0;
                float a1 = _mm512_reduce_add_ps(va1) - corr1;
                float a2 = _mm512_reduce_add_ps(va2) - corr2;
                float a3 = _mm512_reduce_add_ps(va3) - corr3;
                if (bias) {
                    y[o + 0] = a0 + bias[o + 0];
                    y[o + 1] = a1 + bias[o + 1];
                    y[o + 2] = a2 + bias[o + 2];
                    y[o + 3] = a3 + bias[o + 3];
                } else {
                    y[o + 0] = a0; y[o + 1] = a1; y[o + 2] = a2; y[o + 3] = a3;
                }
            } else {
                for (int r = o; r < O; ++r) {
                    float a = dot_row_q8(base + static_cast<size_t>(r) * rb, W.qtype, K, xq, xs, xsum, xf32);
                    y[r] = bias ? (a + bias[r]) : a;
                }
            }
        }
        return;
    }

    if (W.qtype == BB4_Q3_G32 && (K % 64 == 0)) {
        const int ng32 = K >> 5;
        const size_t sc_off = static_cast<size_t>(ng32) * 12;
        const __m128i mask03 = _mm_set1_epi8(0x03);
        const __m512i ones16 = _mm512_set1_epi16(1);

        #pragma omp parallel for num_threads(n_threads) schedule(static)
        for (int o = 0; o < O; o += 4) {
            if (o + 3 < O) {
                const uint8_t* r0 = base + static_cast<size_t>(o + 0) * rb;
                const uint8_t* r1 = base + static_cast<size_t>(o + 1) * rb;
                const uint8_t* r2 = base + static_cast<size_t>(o + 2) * rb;
                const uint8_t* r3 = base + static_cast<size_t>(o + 3) * rb;
                const uint16_t* s0 = reinterpret_cast<const uint16_t*>(r0 + sc_off);
                const uint16_t* s1 = reinterpret_cast<const uint16_t*>(r1 + sc_off);
                const uint16_t* s2 = reinterpret_cast<const uint16_t*>(r2 + sc_off);
                const uint16_t* s3 = reinterpret_cast<const uint16_t*>(r3 + sc_off);
                __m512 va0 = _mm512_setzero_ps(), va1 = _mm512_setzero_ps();
                __m512 va2 = _mm512_setzero_ps(), va3 = _mm512_setzero_ps();
                float corr0 = 0.0f, corr1 = 0.0f, corr2 = 0.0f, corr3 = 0.0f;

                for (int g = 0; g < ng32; g += 2) {
                    const size_t bo = static_cast<size_t>(g) * 12;
                    __m512i x64 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xq + (g << 5)));
                    const float sx0 = xs[g];
                    const float sx1 = xs[g + 1];
                    const float xc0 = static_cast<float>(xsum[g] << 2) * sx0;
                    const float xc1 = static_cast<float>(xsum[g + 1] << 2) * sx1;

                    auto acc_one = [&](const uint8_t* rp, const uint16_t* sp, __m512& va, float& corr) {
                        __m256i u0 = unpack_q3_32(rp + bo, mask03);
                        __m256i u1 = unpack_q3_32(rp + bo + 12, mask03);
                        __m512i u64 = _mm512_inserti64x4(_mm512_castsi256_si512(u0), u1, 1);
                        __m512i p32 = _mm512_madd_epi16(_mm512_maddubs_epi16(u64, x64), ones16);
                        float sw0 = fp16_to_f32(sp[g]);
                        float sw1 = fp16_to_f32(sp[g + 1]);
                        __m512 vsc = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(sw0 * sx0)), _mm256_set1_ps(sw1 * sx1), 1);
                        va = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p32), vsc, va);
                        corr += sw0 * xc0 + sw1 * xc1;
                    };
                    acc_one(r0, s0, va0, corr0);
                    acc_one(r1, s1, va1, corr1);
                    acc_one(r2, s2, va2, corr2);
                    acc_one(r3, s3, va3, corr3);
                }
                float a0 = _mm512_reduce_add_ps(va0) - corr0;
                float a1 = _mm512_reduce_add_ps(va1) - corr1;
                float a2 = _mm512_reduce_add_ps(va2) - corr2;
                float a3 = _mm512_reduce_add_ps(va3) - corr3;
                if (bias) {
                    y[o + 0] = a0 + bias[o + 0];
                    y[o + 1] = a1 + bias[o + 1];
                    y[o + 2] = a2 + bias[o + 2];
                    y[o + 3] = a3 + bias[o + 3];
                } else {
                    y[o + 0] = a0; y[o + 1] = a1; y[o + 2] = a2; y[o + 3] = a3;
                }
            } else {
                for (int r = o; r < O; ++r) {
                    float a = dot_row_q8(base + static_cast<size_t>(r) * rb, W.qtype, K, xq, xs, xsum, xf32);
                    y[r] = bias ? (a + bias[r]) : a;
                }
            }
        }
        return;
    }
#endif

    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int o = 0; o < O; ++o) {
        float a = dot_row_q8(base + static_cast<size_t>(o) * rb, W.qtype, K, xq, xs, xsum, xf32);
        y[o] = bias ? (a + bias[o]) : a;
    }
}

// Compute-bound L1/L2-tiled 4x6 ZMM register-blocked AVX-512 FMA prefill (M >= 6),
// falling back cleanly to integer Q8 GEMV for small M (1..5)!
static void matmul_batch_q8(const TensorView& W, const float* bias,
                            const Q8ActBatch& act, const float* xf32,
                            int M, float* Y, int n_threads) {
    if (M == 1) {
        matmul_m1_q8(W, bias, act.q.data(), act.s.data(), act.sum.data(), xf32, Y, n_threads);
        return;
    }
    const int O = static_cast<int>(W.rows);
    const int K = static_cast<int>(W.cols);
    const int ng32 = K >> 5;
    const size_t rb = W.row_bytes;
    const uint8_t* base = W.ptr;

#if defined(__AVX512F__) && defined(__AVX512BW__)
    if (M >= 6 && xf32 != nullptr && (K % 32 == 0)) {
        // Compute-bound L1-tiled KC=128 8x32 outer-product AVX-512 FMA microkernel:
        // - Zero horizontal reductions (_mm512_reduce_add_ps)
        // - wt[128][32] (16 KB) + X[8][128] (4 KB) stay 100% L1d-resident!
        // - 16 ZMM accumulators per 8x32 block saturate both Skylake/IceLake FMA pipes!
        constexpr int KC = 64;
        const size_t w_stride = static_cast<size_t>(K) + 16;
        #pragma omp parallel num_threads(n_threads)
        {
            std::vector<float> wraw(static_cast<size_t>(32) * w_stride);
            alignas(64) float wt[KC * 32];

            #pragma omp for schedule(static)
            for (int o = 0; o < O; o += 32) {
                const int ob = std::min(32, O - o);
                for (int r = 0; r < ob; ++r) {
                    dequant_row_to_f32_avx512(base + static_cast<size_t>(o + r) * rb, W.qtype, K,
                                              wraw.data() + static_cast<size_t>(r) * w_stride);
                }

                // Initialize output strip Y[0..M-1, o..o+ob-1] with bias (or 0)
                if (ob == 32) {
                    __m512 vb0 = bias ? _mm512_loadu_ps(bias + o) : _mm512_setzero_ps();
                    __m512 vb1 = bias ? _mm512_loadu_ps(bias + o + 16) : _mm512_setzero_ps();
                    for (int m = 0; m < M; ++m) {
                        _mm512_storeu_ps(Y + static_cast<size_t>(m) * O + o, vb0);
                        _mm512_storeu_ps(Y + static_cast<size_t>(m) * O + o + 16, vb1);
                    }
                } else {
                    for (int m = 0; m < M; ++m) {
                        float* ym = Y + static_cast<size_t>(m) * O + o;
                        for (int r = 0; r < ob; ++r) ym[r] = bias ? bias[o + r] : 0.0f;
                    }
                }

                for (int k0 = 0; k0 < K; k0 += KC) {
                    const int kc = std::min(KC, K - k0);
                    // Pack/transpose [ob, kc] -> wt[kc, 32] in L1d (stride-padded to avoid 4KB aliasing)
                    if (ob == 32) {
                        for (int k = 0; k < kc; ++k) {
                            float* dst = wt + k * 32;
                            const int kk = k0 + k;
                            for (int r = 0; r < 32; ++r) {
                                dst[r] = wraw[static_cast<size_t>(r) * w_stride + kk];
                            }
                        }
                        int m = 0;
                        for (; m + 7 < M; m += 8) {
                            float* y0 = Y + static_cast<size_t>(m + 0) * O + o;
                            float* y1 = Y + static_cast<size_t>(m + 1) * O + o;
                            float* y2 = Y + static_cast<size_t>(m + 2) * O + o;
                            float* y3 = Y + static_cast<size_t>(m + 3) * O + o;
                            float* y4 = Y + static_cast<size_t>(m + 4) * O + o;
                            float* y5 = Y + static_cast<size_t>(m + 5) * O + o;
                            float* y6 = Y + static_cast<size_t>(m + 6) * O + o;
                            float* y7 = Y + static_cast<size_t>(m + 7) * O + o;
                            __m512 c00 = _mm512_loadu_ps(y0), c01 = _mm512_loadu_ps(y0 + 16);
                            __m512 c10 = _mm512_loadu_ps(y1), c11 = _mm512_loadu_ps(y1 + 16);
                            __m512 c20 = _mm512_loadu_ps(y2), c21 = _mm512_loadu_ps(y2 + 16);
                            __m512 c30 = _mm512_loadu_ps(y3), c31 = _mm512_loadu_ps(y3 + 16);
                            __m512 c40 = _mm512_loadu_ps(y4), c41 = _mm512_loadu_ps(y4 + 16);
                            __m512 c50 = _mm512_loadu_ps(y5), c51 = _mm512_loadu_ps(y5 + 16);
                            __m512 c60 = _mm512_loadu_ps(y6), c61 = _mm512_loadu_ps(y6 + 16);
                            __m512 c70 = _mm512_loadu_ps(y7), c71 = _mm512_loadu_ps(y7 + 16);

                            const float* x0 = xf32 + static_cast<size_t>(m + 0) * K + k0;
                            const float* x1 = xf32 + static_cast<size_t>(m + 1) * K + k0;
                            const float* x2 = xf32 + static_cast<size_t>(m + 2) * K + k0;
                            const float* x3 = xf32 + static_cast<size_t>(m + 3) * K + k0;
                            const float* x4 = xf32 + static_cast<size_t>(m + 4) * K + k0;
                            const float* x5 = xf32 + static_cast<size_t>(m + 5) * K + k0;
                            const float* x6 = xf32 + static_cast<size_t>(m + 6) * K + k0;
                            const float* x7 = xf32 + static_cast<size_t>(m + 7) * K + k0;

                            for (int k = 0; k < kc; ++k) {
                                const float* wk = wt + k * 32;
                                __m512 vw0 = _mm512_load_ps(wk);
                                __m512 vw1 = _mm512_load_ps(wk + 16);
                                __m512 vx;
                                vx = _mm512_set1_ps(x0[k]); c00 = _mm512_fmadd_ps(vw0, vx, c00); c01 = _mm512_fmadd_ps(vw1, vx, c01);
                                vx = _mm512_set1_ps(x1[k]); c10 = _mm512_fmadd_ps(vw0, vx, c10); c11 = _mm512_fmadd_ps(vw1, vx, c11);
                                vx = _mm512_set1_ps(x2[k]); c20 = _mm512_fmadd_ps(vw0, vx, c20); c21 = _mm512_fmadd_ps(vw1, vx, c21);
                                vx = _mm512_set1_ps(x3[k]); c30 = _mm512_fmadd_ps(vw0, vx, c30); c31 = _mm512_fmadd_ps(vw1, vx, c31);
                                vx = _mm512_set1_ps(x4[k]); c40 = _mm512_fmadd_ps(vw0, vx, c40); c41 = _mm512_fmadd_ps(vw1, vx, c41);
                                vx = _mm512_set1_ps(x5[k]); c50 = _mm512_fmadd_ps(vw0, vx, c50); c51 = _mm512_fmadd_ps(vw1, vx, c51);
                                vx = _mm512_set1_ps(x6[k]); c60 = _mm512_fmadd_ps(vw0, vx, c60); c61 = _mm512_fmadd_ps(vw1, vx, c61);
                                vx = _mm512_set1_ps(x7[k]); c70 = _mm512_fmadd_ps(vw0, vx, c70); c71 = _mm512_fmadd_ps(vw1, vx, c71);
                            }

                            _mm512_storeu_ps(y0, c00); _mm512_storeu_ps(y0 + 16, c01);
                            _mm512_storeu_ps(y1, c10); _mm512_storeu_ps(y1 + 16, c11);
                            _mm512_storeu_ps(y2, c20); _mm512_storeu_ps(y2 + 16, c21);
                            _mm512_storeu_ps(y3, c30); _mm512_storeu_ps(y3 + 16, c31);
                            _mm512_storeu_ps(y4, c40); _mm512_storeu_ps(y4 + 16, c41);
                            _mm512_storeu_ps(y5, c50); _mm512_storeu_ps(y5 + 16, c51);
                            _mm512_storeu_ps(y6, c60); _mm512_storeu_ps(y6 + 16, c61);
                            _mm512_storeu_ps(y7, c70); _mm512_storeu_ps(y7 + 16, c71);
                        }
                        for (; m < M; ++m) {
                            float* ym = Y + static_cast<size_t>(m) * O + o;
                            __m512 c0 = _mm512_loadu_ps(ym), c1 = _mm512_loadu_ps(ym + 16);
                            const float* xm = xf32 + static_cast<size_t>(m) * K + k0;
                            for (int k = 0; k < kc; ++k) {
                                const float* wk = wt + k * 32;
                                __m512 vx = _mm512_set1_ps(xm[k]);
                                c0 = _mm512_fmadd_ps(_mm512_load_ps(wk), vx, c0);
                                c1 = _mm512_fmadd_ps(_mm512_load_ps(wk + 16), vx, c1);
                            }
                            _mm512_storeu_ps(ym, c0);
                            _mm512_storeu_ps(ym + 16, c1);
                        }
                    } else {
                        for (int r = 0; r < ob; ++r) {
                            const float* wr = wraw.data() + static_cast<size_t>(r) * w_stride + k0;
                            for (int m = 0; m < M; ++m) {
                                const float* xm = xf32 + static_cast<size_t>(m) * K + k0;
                                __m512 a = _mm512_setzero_ps();
                                for (int k = 0; k < kc; k += 16) a = _mm512_fmadd_ps(_mm512_loadu_ps(wr + k), _mm512_loadu_ps(xm + k), a);
                                Y[static_cast<size_t>(m) * O + o + r] += _mm512_reduce_add_ps(a);
                            }
                        }
                    }
                }
            }
        }
        return;
    }
#endif

    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int o = 0; o < O; ++o) {
        const uint8_t* rp = base + static_cast<size_t>(o) * rb;
        const float bval = bias ? bias[o] : 0.0f;
        for (int m = 0; m < M; ++m) {
            const int8_t* xq = act.q.data() + static_cast<size_t>(m) * K;
            const float* xs = act.s.data() + static_cast<size_t>(m) * ng32;
            const int32_t* xsum = act.sum.data() + static_cast<size_t>(m) * ng32;
            const float* xf = xf32 ? (xf32 + static_cast<size_t>(m) * K) : nullptr;
            Y[static_cast<size_t>(m) * O + o] = dot_row_q8(rp, W.qtype, K, xq, xs, xsum, xf) + bval;
        }
    }
}

static void dequant_embed_row(const TensorView& emb, int token_id, float* out) {
    const int K = static_cast<int>(emb.cols);
    if (token_id < 0 || token_id >= static_cast<int>(emb.rows)) {
        std::memset(out, 0, static_cast<size_t>(K) * sizeof(float));
        return;
    }
    const uint8_t* row = emb.ptr + static_cast<size_t>(token_id) * emb.row_bytes;
    if (emb.qtype == BB4_F32) {
        std::memcpy(out, row, static_cast<size_t>(K) * sizeof(float));
        return;
    }
    const int ng32 = K >> 5;
    if (emb.qtype == BB4_Q8_G32) {
        const int8_t* wq = reinterpret_cast<const int8_t*>(row);
        const uint16_t* sc = reinterpret_cast<const uint16_t*>(row + K);
        for (int g = 0; g < ng32; ++g) {
            float s = fp16_to_f32(sc[g]);
            for (int j = 0; j < 32; ++j) out[(g << 5) + j] = static_cast<float>(wq[(g << 5) + j]) * s;
        }
    } else if (emb.qtype == BB4_Q4_G32 || emb.qtype == BB4_Q4_G64) {
        const uint16_t* sc = reinterpret_cast<const uint16_t*>(row + (K >> 1));
        const bool is_g64 = (emb.qtype == BB4_Q4_G64);
        for (int g = 0; g < ng32; ++g) {
            float s = fp16_to_f32(is_g64 ? sc[g >> 1] : sc[g]);
            const uint8_t* p = row + (g << 4);
            float* dst = out + (g << 5);
            for (int j = 0; j < 16; ++j) {
                dst[j] = (static_cast<float>(p[j] & 0x0Fu) - 8.0f) * s;
                dst[j + 16] = (static_cast<float>(p[j] >> 4) - 8.0f) * s;
            }
        }
    } else if (emb.qtype == BB4_Q3_G32) {
        const uint16_t* sc = reinterpret_cast<const uint16_t*>(row + static_cast<size_t>(ng32) * 12);
        for (int g = 0; g < ng32; ++g) {
            float s = fp16_to_f32(sc[g]);
            const uint8_t* blk = row + static_cast<size_t>(g) * 12;
            uint32_t hm;
            std::memcpy(&hm, blk + 8, 4);
            float* dst = out + (g << 5);
            for (int j = 0; j < 8; ++j) {
                uint8_t b = blk[j];
                dst[j] = (static_cast<float>((b & 3u) | (((hm >> j) & 1u) << 2)) - 4.0f) * s;
                dst[j + 8] = (static_cast<float>(((b >> 2) & 3u) | (((hm >> (j + 8)) & 1u) << 2)) - 4.0f) * s;
                dst[j + 16] = (static_cast<float>(((b >> 4) & 3u) | (((hm >> (j + 16)) & 1u) << 2)) - 4.0f) * s;
                dst[j + 24] = (static_cast<float>(((b >> 6) & 3u) | (((hm >> (j + 24)) & 1u) << 2)) - 4.0f) * s;
            }
        }
    }
}

static inline void rmsnorm_vec(const float* x, const float* w, float* out, int dim, float eps) {
    float ss = 0.0f;
#if defined(__AVX512F__)
    __m512 va = _mm512_setzero_ps();
    int i = 0;
    for (; i + 15 < dim; i += 16) {
        __m512 vx = _mm512_loadu_ps(x + i);
        va = _mm512_fmadd_ps(vx, vx, va);
    }
    ss = _mm512_reduce_add_ps(va);
    for (; i < dim; ++i) ss += x[i] * x[i];
    float inv = 1.0f / std::sqrt(ss / static_cast<float>(dim) + eps);
    __m512 vinv = _mm512_set1_ps(inv);
    i = 0;
    for (; i + 15 < dim; i += 16) {
        __m512 vx = _mm512_loadu_ps(x + i);
        __m512 vw = _mm512_loadu_ps(w + i);
        _mm512_storeu_ps(out + i, _mm512_mul_ps(_mm512_mul_ps(vx, vinv), vw));
    }
    for (; i < dim; ++i) out[i] = x[i] * inv * w[i];
#else
    for (int i = 0; i < dim; ++i) ss += x[i] * x[i];
    float inv = 1.0f / std::sqrt(ss / static_cast<float>(dim) + eps);
    for (int i = 0; i < dim; ++i) out[i] = x[i] * inv * w[i];
#endif
}

static inline void apply_rope_neox(float* vec, const float* cos_row, const float* sin_row, int head_dim) {
    const int half = head_dim >> 1;
    for (int j = 0; j < half; ++j) {
        float x0 = vec[j];
        float x1 = vec[j + half];
        float c = cos_row[j];
        float s = sin_row[j];
        vec[j] = x0 * c - x1 * s;
        vec[j + half] = x1 * c + x0 * s;
    }
}

static inline float dot_f32_fp16(const float* q, const uint16_t* k16, int dim) {
#if defined(__AVX512F__) && defined(__F16C__)
    __m512 acc = _mm512_setzero_ps();
    int j = 0;
    for (; j + 15 < dim; j += 16) {
        __m256i kh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(k16 + j));
        __m512 kf = _mm512_cvtph_ps(kh);
        __m512 qf = _mm512_loadu_ps(q + j);
        acc = _mm512_fmadd_ps(qf, kf, acc);
    }
    float s = _mm512_reduce_add_ps(acc);
    for (; j < dim; ++j) s += q[j] * fp16_to_f32(k16[j]);
    return s;
#else
    float s = 0.0f;
    for (int j = 0; j < dim; ++j) s += q[j] * fp16_to_f32(k16[j]);
    return s;
#endif
}

static inline void saxpy_fp16(float* out, const uint16_t* v16, float weight, int dim) {
#if defined(__AVX512F__) && defined(__F16C__)
    __m512 vw = _mm512_set1_ps(weight);
    int j = 0;
    for (; j + 15 < dim; j += 16) {
        __m256i vh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(v16 + j));
        __m512 vf = _mm512_cvtph_ps(vh);
        __m512 vo = _mm512_loadu_ps(out + j);
        _mm512_storeu_ps(out + j, _mm512_fmadd_ps(vw, vf, vo));
    }
    for (; j < dim; ++j) out[j] += weight * fp16_to_f32(v16[j]);
#else
    for (int j = 0; j < dim; ++j) out[j] += weight * fp16_to_f32(v16[j]);
#endif
}

static inline void store_f32_to_fp16(uint16_t* dst, const float* src, int dim) {
#if defined(__AVX512F__) && defined(__F16C__)
    int j = 0;
    for (; j + 15 < dim; j += 16) {
        __m512 vf = _mm512_loadu_ps(src + j);
        __m256i vh = _mm512_cvtps_ph(vf, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + j), vh);
    }
    for (; j < dim; ++j) dst[j] = f32_to_fp16(src[j]);
#else
    for (int j = 0; j < dim; ++j) dst[j] = f32_to_fp16(src[j]);
#endif
}

static double read_proc_mb(const char* key) {
    FILE* f = std::fopen("/proc/self/status", "r");
    if (!f) return -1.0;
    char line[256];
    double mb = -1.0;
    size_t klen = std::strlen(key);
    while (std::fgets(line, sizeof(line), f)) {
        if (std::strncmp(line, key, klen) == 0) {
            long kb = 0;
            if (std::sscanf(line + klen, "%ld", &kb) == 1) {
                mb = static_cast<double>(kb) / 1024.0;
            }
            break;
        }
    }
    std::fclose(f);
    return mb;
}

}  // namespace

struct BB4Engine {
    int fd = -1;
    void* mmap_ptr = MAP_FAILED;
    size_t mmap_size = 0;
    BB4Header hdr{};
    int n_threads = 4;

    TensorView embed_tokens;
    TensorView lm_head;
    const float* final_norm = nullptr;
    std::vector<LayerWeights> layers;

    // Precomputed RoPE tables [max_seq_len, head_dim/2]
    std::vector<float> rope_cos;
    std::vector<float> rope_sin;

    // Growable FP16 Head-Major KV-Cache:
    //   k_cache[layer][kv_head * kv_cap * head_dim + pos * head_dim]
    int kv_cap = 0;
    int kv_len = 0;
    int prefix_len = 0;
    std::string prefix_hash;
    std::vector<std::vector<uint16_t>> k_cache;
    std::vector<std::vector<uint16_t>> v_cache;

    // Reusable scratch buffers (zero decode allocations!)
    std::vector<float> h_buf;
    std::vector<float> norm_buf;
    std::vector<float> q_buf;
    std::vector<float> k_buf;
    std::vector<float> v_buf;
    std::vector<float> attn_out;
    std::vector<float> proj_out;
    std::vector<float> gate_buf;
    std::vector<float> up_buf;
    std::vector<float> expert_out;
    std::vector<float> attn_scores;
    Q8ActBatch q8_act;
    Q8ActBatch q8_attn;
    Q8ActBatch q8_mlp;

    // Optional verified shortlist token IDs for fast LM-head argmax
    std::vector<int32_t> shortlist;

    ~BB4Engine() { close_mmap(); }

    void close_mmap() {
        if (mmap_ptr != MAP_FAILED && mmap_ptr != nullptr) {
            munmap(mmap_ptr, mmap_size);
            mmap_ptr = MAP_FAILED;
        }
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
    }

    bool load(const std::string& path, int threads, int max_ctx_override) {
        n_threads = std::max(1, threads);
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        struct stat st{};
        if (fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(BB4Header))) {
            close_mmap();
            return false;
        }
        mmap_size = static_cast<size_t>(st.st_size);
        mmap_ptr = mmap(nullptr, mmap_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (mmap_ptr == MAP_FAILED) {
            close_mmap();
            return false;
        }
        madvise(mmap_ptr, mmap_size, MADV_NORMAL);

        const uint8_t* base = static_cast<const uint8_t*>(mmap_ptr);
        std::memcpy(&hdr, base, sizeof(BB4Header));
        if (std::memcmp(hdr.magic, "BB4\0", 4) != 0 || hdr.version != BB4_VERSION) {
            close_mmap();
            return false;
        }
        if (hdr.file_size > mmap_size || hdr.toc_offset + static_cast<uint64_t>(hdr.n_tensors) * sizeof(BB4TocEntry) > mmap_size) {
            close_mmap();
            return false;
        }
        if (max_ctx_override > 0 && static_cast<uint32_t>(max_ctx_override) < hdr.max_seq_len) {
            hdr.max_seq_len = static_cast<uint32_t>(max_ctx_override);
        }

        // Index TOC by FNV-1a hash
        std::unordered_map<uint64_t, TensorView> toc;
        toc.reserve(hdr.n_tensors * 2);
        const BB4TocEntry* entries = reinterpret_cast<const BB4TocEntry*>(base + hdr.toc_offset);
        for (uint32_t i = 0; i < hdr.n_tensors; ++i) {
            const BB4TocEntry& e = entries[i];
            if (e.data_offset + e.data_nbytes > mmap_size) {
                close_mmap();
                return false;
            }
            size_t rb = row_bytes_for_qtype(e.cols, e.qtype);
            if (rb * e.rows != e.data_nbytes) {
                close_mmap();
                return false;
            }
            TensorView tv;
            tv.ptr = base + e.data_offset;
            tv.rows = e.rows;
            tv.cols = e.cols;
            tv.qtype = e.qtype;
            tv.row_bytes = rb;
            toc[e.name_hash] = tv;
        }

        auto get_req = [&](const std::string& name, TensorView& dst) -> bool {
            auto it = toc.find(fnv1a_64(name));
            if (it == toc.end()) {
                std::fprintf(stderr, "[BB4] Missing required tensor: %s\n", name.c_str());
                return false;
            }
            dst = it->second;
            return true;
        };
        auto get_f32 = [&](const std::string& name, const float*& dst, bool required) -> bool {
            auto it = toc.find(fnv1a_64(name));
            if (it == toc.end()) {
                if (required) std::fprintf(stderr, "[BB4] Missing required f32 tensor: %s\n", name.c_str());
                dst = nullptr;
                return !required;
            }
            if (it->second.qtype != BB4_F32) return false;
            dst = reinterpret_cast<const float*>(it->second.ptr);
            return true;
        };

        if (!get_req("embed_tokens.weight", embed_tokens)) return false;
        if (!get_f32("norm.weight", final_norm, true)) return false;
        if (hdr.flags & BB4_FLAG_TIED_EMBED) {
            lm_head = embed_tokens;
        } else {
            if (!get_req("lm_head.weight", lm_head)) return false;
        }

        const bool qk_norm = (hdr.flags & BB4_FLAG_QK_NORM) != 0;
        const bool attn_bias = (hdr.flags & BB4_FLAG_ATTN_BIAS) != 0;
        const bool is_moe = hdr.n_experts > 0;

        layers.resize(hdr.n_layers);
        for (uint32_t l = 0; l < hdr.n_layers; ++l) {
            LayerWeights& lw = layers[l];
            std::string p = "layers." + std::to_string(l) + ".";
            if (!get_f32(p + "input_layernorm.weight", lw.input_ln, true)) return false;
            if (!get_f32(p + "post_attention_layernorm.weight", lw.post_attn_ln, true)) return false;
            if (!get_req(p + "self_attn.q_proj.weight", lw.q_proj)) return false;
            if (!get_req(p + "self_attn.k_proj.weight", lw.k_proj)) return false;
            if (!get_req(p + "self_attn.v_proj.weight", lw.v_proj)) return false;
            if (!get_req(p + "self_attn.o_proj.weight", lw.o_proj)) return false;
            if (!get_f32(p + "self_attn.q_proj.bias", lw.q_bias, attn_bias)) return false;
            if (!get_f32(p + "self_attn.k_proj.bias", lw.k_bias, attn_bias)) return false;
            if (!get_f32(p + "self_attn.v_proj.bias", lw.v_bias, attn_bias)) return false;
            if (!get_f32(p + "self_attn.q_norm.weight", lw.q_norm, qk_norm)) return false;
            if (!get_f32(p + "self_attn.k_norm.weight", lw.k_norm, qk_norm)) return false;

            if (!is_moe) {
                if (!get_req(p + "mlp.gate_proj.weight", lw.gate_proj)) return false;
                if (!get_req(p + "mlp.up_proj.weight", lw.up_proj)) return false;
                if (!get_req(p + "mlp.down_proj.weight", lw.down_proj)) return false;
            } else {
                if (!get_f32(p + "mlp.router.weight", lw.router_w, false)) return false;
                if (!lw.router_w && !get_f32(p + "mlp.gate.weight", lw.router_w, true)) return false;
                lw.experts.resize(hdr.n_experts);
                for (uint32_t e = 0; e < hdr.n_experts; ++e) {
                    std::string ep = p + "mlp.experts." + std::to_string(e) + ".";
                    if (!get_req(ep + "gate_proj.weight", lw.experts[e].gate_proj)) return false;
                    if (!get_req(ep + "up_proj.weight", lw.experts[e].up_proj)) return false;
                    if (!get_req(ep + "down_proj.weight", lw.experts[e].down_proj)) return false;
                }
            }
        }

        // Precompute RoPE cos/sin [max_seq_len, head_dim/2]
        const int half = static_cast<int>(hdr.head_dim / 2);
        rope_cos.resize(static_cast<size_t>(hdr.max_seq_len) * half);
        rope_sin.resize(static_cast<size_t>(hdr.max_seq_len) * half);
        std::vector<double> inv_freq(half);
        for (int j = 0; j < half; ++j) {
            inv_freq[j] = 1.0 / std::pow(static_cast<double>(hdr.rope_theta),
                                         static_cast<double>(2 * j) / static_cast<double>(hdr.head_dim));
        }
        for (uint32_t pos = 0; pos < hdr.max_seq_len; ++pos) {
            float* cr = rope_cos.data() + static_cast<size_t>(pos) * half;
            float* sr = rope_sin.data() + static_cast<size_t>(pos) * half;
            for (int j = 0; j < half; ++j) {
                double ang = static_cast<double>(pos) * inv_freq[j];
                cr[j] = static_cast<float>(std::cos(ang));
                sr[j] = static_cast<float>(std::sin(ang));
            }
        }

        k_cache.resize(hdr.n_layers);
        v_cache.resize(hdr.n_layers);
        kv_cap = 0;
        kv_len = 0;
        prefix_len = 0;
        ensure_kv_capacity(std::min<int>(512, static_cast<int>(hdr.max_seq_len)));
        return true;
    }

    void ensure_kv_capacity(int needed) {
        if (needed <= kv_cap) return;
        int new_cap = std::min<int>(static_cast<int>(hdr.max_seq_len),
                                    std::max(needed, ((needed + 255) / 256) * 256));
        if (new_cap < needed) new_cap = needed;
        const size_t n_kv = hdr.n_kv_heads;
        const size_t hd = hdr.head_dim;
        for (uint32_t l = 0; l < hdr.n_layers; ++l) {
            std::vector<uint16_t> nk(n_kv * new_cap * hd, 0);
            std::vector<uint16_t> nv(n_kv * new_cap * hd, 0);
            if (kv_len > 0 && kv_cap > 0) {
                for (size_t h = 0; h < n_kv; ++h) {
                    std::memcpy(nk.data() + h * new_cap * hd,
                                k_cache[l].data() + h * kv_cap * hd,
                                static_cast<size_t>(kv_len) * hd * sizeof(uint16_t));
                    std::memcpy(nv.data() + h * new_cap * hd,
                                v_cache[l].data() + h * kv_cap * hd,
                                static_cast<size_t>(kv_len) * hd * sizeof(uint16_t));
                }
            }
            k_cache[l].swap(nk);
            v_cache[l].swap(nv);
        }
        kv_cap = new_cap;
    }

    void ensure_scratch(int M) {
        const int D = static_cast<int>(hdr.d_model);
        const int QD = static_cast<int>(hdr.n_heads * hdr.head_dim);
        const int KVD = static_cast<int>(hdr.n_kv_heads * hdr.head_dim);
        const int INTER = static_cast<int>(hdr.n_experts > 0 ? hdr.moe_intermediate_size : hdr.intermediate_size);
        auto grow = [](std::vector<float>& v, size_t n) { if (v.size() < n) v.resize(n); };
        grow(h_buf, static_cast<size_t>(M) * D);
        grow(norm_buf, static_cast<size_t>(M) * D);
        grow(q_buf, static_cast<size_t>(M) * QD);
        grow(k_buf, static_cast<size_t>(M) * KVD);
        grow(v_buf, static_cast<size_t>(M) * KVD);
        grow(attn_out, static_cast<size_t>(M) * QD);
        grow(proj_out, static_cast<size_t>(M) * D);
        grow(gate_buf, static_cast<size_t>(M) * INTER);
        grow(up_buf, static_cast<size_t>(M) * INTER);
        if (hdr.n_experts > 0) grow(expert_out, static_cast<size_t>(D));
        q8_act.ensure(M, D);
        q8_attn.ensure(M, QD);
        q8_mlp.ensure(M, INTER);
    }

    void reset_kv() {
        kv_len = 0;
        prefix_len = 0;
        prefix_hash.clear();
    }

    void restore_prefix() {
        kv_len = prefix_len;
    }

    // Forward M tokens starting at current kv_len in L2-friendly 64-token chunks (keeps scratch RAM tiny!)
    bool forward_tokens(const int32_t* ids, int M) {
        if (M <= 0) return false;
        if (kv_len + M > static_cast<int>(hdr.max_seq_len)) {
            return false;
        }
        ensure_kv_capacity(kv_len + M);
        constexpr int PREFILL_CHUNK = 64;
        for (int off = 0; off < M; off += PREFILL_CHUNK) {
            const int cur = std::min(PREFILL_CHUNK, M - off);
            const bool is_last = (off + cur == M);
            if (!forward_tokens_chunk(ids + off, cur, is_last)) return false;
        }
        return true;
    }

    bool forward_tokens_chunk(const int32_t* ids, int M, bool compute_final_norm) {
        ensure_scratch(M);

        const int D = static_cast<int>(hdr.d_model);
        const int NH = static_cast<int>(hdr.n_heads);
        const int NKV = static_cast<int>(hdr.n_kv_heads);
        const int HD = static_cast<int>(hdr.head_dim);
        const int NREP = NH / NKV;
        const int QD = NH * HD;
        const int KVD = NKV * HD;
        const int INTER = static_cast<int>(hdr.n_experts > 0 ? hdr.moe_intermediate_size : hdr.intermediate_size);
        const int half = HD >> 1;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));
        const int start_pos = kv_len;

        // 1. Embed M tokens on demand (never materializes full 152K table!)
        for (int m = 0; m < M; ++m) {
            dequant_embed_row(embed_tokens, ids[m], h_buf.data() + static_cast<size_t>(m) * D);
        }

        // Ensure per-thread attention score scratch
        const int max_klen = start_pos + M;
        if (static_cast<int>(attn_scores.size()) < n_threads * max_klen) {
            attn_scores.resize(static_cast<size_t>(n_threads) * max_klen);
        }

        // 2. Transformer layers
        for (uint32_t l = 0; l < hdr.n_layers; ++l) {
            const LayerWeights& lw = layers[l];

            // Pre-attention RMSNorm + Q8 activation quantize
            for (int m = 0; m < M; ++m) {
                float* nb = norm_buf.data() + static_cast<size_t>(m) * D;
                rmsnorm_vec(h_buf.data() + static_cast<size_t>(m) * D, lw.input_ln, nb, D, hdr.rms_norm_eps);
                quantize_vec_q8(nb, D,
                                q8_act.q.data() + static_cast<size_t>(m) * D,
                                q8_act.s.data() + static_cast<size_t>(m) * (D / 32),
                                q8_act.sum.data() + static_cast<size_t>(m) * (D / 32));
            }

            // Q, K, V projections
            matmul_batch_q8(lw.q_proj, lw.q_bias, q8_act, norm_buf.data(), M, q_buf.data(), n_threads);
            matmul_batch_q8(lw.k_proj, lw.k_bias, q8_act, norm_buf.data(), M, k_buf.data(), n_threads);
            matmul_batch_q8(lw.v_proj, lw.v_bias, q8_act, norm_buf.data(), M, v_buf.data(), n_threads);

            // QK-RMSNorm + NeoX RoPE + store K/V into FP16 head-major KV cache
            uint16_t* kc = k_cache[l].data();
            uint16_t* vc = v_cache[l].data();
            for (int m = 0; m < M; ++m) {
                const int pos = start_pos + m;
                const float* cr = rope_cos.data() + static_cast<size_t>(pos) * half;
                const float* sr = rope_sin.data() + static_cast<size_t>(pos) * half;
                float* qm = q_buf.data() + static_cast<size_t>(m) * QD;
                float* km = k_buf.data() + static_cast<size_t>(m) * KVD;
                float* vm = v_buf.data() + static_cast<size_t>(m) * KVD;

                for (int h = 0; h < NH; ++h) {
                    float* qh = qm + h * HD;
                    if (lw.q_norm) rmsnorm_vec(qh, lw.q_norm, qh, HD, hdr.rms_norm_eps);
                    apply_rope_neox(qh, cr, sr, HD);
                }
                for (int kh = 0; kh < NKV; ++kh) {
                    float* khp = km + kh * HD;
                    if (lw.k_norm) rmsnorm_vec(khp, lw.k_norm, khp, HD, hdr.rms_norm_eps);
                    apply_rope_neox(khp, cr, sr, HD);
                    uint16_t* kdst = kc + (static_cast<size_t>(kh) * kv_cap + pos) * HD;
                    uint16_t* vdst = vc + (static_cast<size_t>(kh) * kv_cap + pos) * HD;
                    store_f32_to_fp16(kdst, khp, HD);
                    store_f32_to_fp16(vdst, vm + kh * HD, HD);
                }
            }

            // Parallel GQA Causal Attention across heads (and tokens when M > 1)
            const int total_jobs = M * NH;
            #pragma omp parallel for num_threads(n_threads) schedule(static)
            for (int job = 0; job < total_jobs; ++job) {
                const int tid = omp_get_thread_num();
                const int m = job / NH;
                const int h = job % NH;
                const int kh = h / NREP;
                const int klen = start_pos + m + 1;
                const float* qh = q_buf.data() + static_cast<size_t>(m) * QD + h * HD;
                const uint16_t* kh_base = kc + static_cast<size_t>(kh) * kv_cap * HD;
                const uint16_t* vh_base = vc + static_cast<size_t>(kh) * kv_cap * HD;
                float* sc = attn_scores.data() + static_cast<size_t>(tid) * max_klen;

                float max_s = -std::numeric_limits<float>::infinity();
                for (int t = 0; t < klen; ++t) {
                    float s = dot_f32_fp16(qh, kh_base + static_cast<size_t>(t) * HD, HD) * attn_scale;
                    sc[t] = s;
                    if (s > max_s) max_s = s;
                }
                float sum_e = 0.0f;
                for (int t = 0; t < klen; ++t) {
                    float e = std::exp(sc[t] - max_s);
                    sc[t] = e;
                    sum_e += e;
                }
                const float inv_e = 1.0f / sum_e;
                float* oh = attn_out.data() + static_cast<size_t>(m) * QD + h * HD;
                std::memset(oh, 0, static_cast<size_t>(HD) * sizeof(float));
                for (int t = 0; t < klen; ++t) {
                    saxpy_fp16(oh, vh_base + static_cast<size_t>(t) * HD, sc[t] * inv_e, HD);
                }
            }

            // Output projection + residual add
            for (int m = 0; m < M; ++m) {
                const float* ao = attn_out.data() + static_cast<size_t>(m) * QD;
                quantize_vec_q8(ao, QD,
                                q8_attn.q.data() + static_cast<size_t>(m) * QD,
                                q8_attn.s.data() + static_cast<size_t>(m) * (QD / 32),
                                q8_attn.sum.data() + static_cast<size_t>(m) * (QD / 32));
            }
            matmul_batch_q8(lw.o_proj, nullptr, q8_attn, attn_out.data(), M, proj_out.data(), n_threads);
            for (size_t i = 0; i < static_cast<size_t>(M) * D; ++i) h_buf[i] += proj_out[i];

            // Post-attention RMSNorm + Q8 activation quantize
            for (int m = 0; m < M; ++m) {
                float* nb = norm_buf.data() + static_cast<size_t>(m) * D;
                rmsnorm_vec(h_buf.data() + static_cast<size_t>(m) * D, lw.post_attn_ln, nb, D, hdr.rms_norm_eps);
                quantize_vec_q8(nb, D,
                                q8_act.q.data() + static_cast<size_t>(m) * D,
                                q8_act.s.data() + static_cast<size_t>(m) * (D / 32),
                                q8_act.sum.data() + static_cast<size_t>(m) * (D / 32));
            }

            if (hdr.n_experts == 0) {
                // Dense SwiGLU MLP
                matmul_batch_q8(lw.gate_proj, nullptr, q8_act, norm_buf.data(), M, gate_buf.data(), n_threads);
                matmul_batch_q8(lw.up_proj, nullptr, q8_act, norm_buf.data(), M, up_buf.data(), n_threads);
                const size_t mn = static_cast<size_t>(M) * INTER;
                #pragma omp parallel for num_threads(n_threads) schedule(static) if(mn >= 8192)
                for (size_t i = 0; i < mn; ++i) {
                    float g = gate_buf[i];
                    gate_buf[i] = (g / (1.0f + std::exp(-g))) * up_buf[i];
                }
                for (int m = 0; m < M; ++m) {
                    const float* gm = gate_buf.data() + static_cast<size_t>(m) * INTER;
                    quantize_vec_q8(gm, INTER,
                                    q8_mlp.q.data() + static_cast<size_t>(m) * INTER,
                                    q8_mlp.s.data() + static_cast<size_t>(m) * (INTER / 32),
                                    q8_mlp.sum.data() + static_cast<size_t>(m) * (INTER / 32));
                }
                matmul_batch_q8(lw.down_proj, nullptr, q8_mlp, gate_buf.data(), M, proj_out.data(), n_threads);
                for (size_t i = 0; i < static_cast<size_t>(M) * D; ++i) h_buf[i] += proj_out[i];
            } else {
                // Native Sparse MoE Top-K Routing (zero wasted compute on inactive experts!)
                const int NE = static_cast<int>(hdr.n_experts);
                const int TK = static_cast<int>(hdr.top_k);
                std::vector<float> rlogits(NE);
                std::vector<int> eidx(NE);

                if (M >= 6) {
                    // Batched per-expert MoE prefill: group tokens by expert so each expert's weights stream ONCE!
                    std::vector<std::vector<std::pair<int, float>>> buckets(NE);
                    for (int m = 0; m < M; ++m) {
                        const float* nb = norm_buf.data() + static_cast<size_t>(m) * D;
                        float max_r = -std::numeric_limits<float>::infinity();
                        for (int e = 0; e < NE; ++e) {
                            const float* rw = lw.router_w + static_cast<size_t>(e) * D;
                            float s = 0.0f;
                            for (int j = 0; j < D; ++j) s += rw[j] * nb[j];
                            rlogits[e] = s;
                            eidx[e] = e;
                            if (s > max_r) max_r = s;
                        }
                        float rsum = 0.0f;
                        for (int e = 0; e < NE; ++e) {
                            rlogits[e] = std::exp(rlogits[e] - max_r);
                            rsum += rlogits[e];
                        }
                        for (int e = 0; e < NE; ++e) rlogits[e] /= rsum;
                        std::partial_sort(eidx.begin(), eidx.begin() + TK, eidx.end(),
                                          [&](int a, int b) { return rlogits[a] > rlogits[b]; });
                        float ksum = 0.0f;
                        for (int k = 0; k < TK; ++k) ksum += rlogits[eidx[k]];
                        const float inv_ksum = 1.0f / std::max(ksum, 1e-12f);
                        for (int k = 0; k < TK; ++k) {
                            const int e = eidx[k];
                            buckets[e].emplace_back(m, rlogits[e] * inv_ksum);
                        }
                    }

                    std::vector<float> bx_f32;
                    Q8ActBatch bx_q8;
                    const int ng_d = D / 32;
                    for (int e = 0; e < NE; ++e) {
                        const int me = static_cast<int>(buckets[e].size());
                        if (me == 0) continue;
                        bx_f32.resize(static_cast<size_t>(me) * D);
                        bx_q8.ensure(me, D);
                        for (int idx = 0; idx < me; ++idx) {
                            const int m = buckets[e][idx].first;
                            std::memcpy(bx_f32.data() + static_cast<size_t>(idx) * D,
                                        norm_buf.data() + static_cast<size_t>(m) * D,
                                        static_cast<size_t>(D) * sizeof(float));
                            std::memcpy(bx_q8.q.data() + static_cast<size_t>(idx) * D,
                                        q8_act.q.data() + static_cast<size_t>(m) * D,
                                        static_cast<size_t>(D));
                            std::memcpy(bx_q8.s.data() + static_cast<size_t>(idx) * ng_d,
                                        q8_act.s.data() + static_cast<size_t>(m) * ng_d,
                                        static_cast<size_t>(ng_d) * sizeof(float));
                            std::memcpy(bx_q8.sum.data() + static_cast<size_t>(idx) * ng_d,
                                        q8_act.sum.data() + static_cast<size_t>(m) * ng_d,
                                        static_cast<size_t>(ng_d) * sizeof(int32_t));
                        }
                        const ExpertWeights& ex = lw.experts[e];
                        matmul_batch_q8(ex.gate_proj, nullptr, bx_q8, bx_f32.data(), me, gate_buf.data(), n_threads);
                        matmul_batch_q8(ex.up_proj, nullptr, bx_q8, bx_f32.data(), me, up_buf.data(), n_threads);
                        const size_t mn = static_cast<size_t>(me) * INTER;
                        #pragma omp parallel for num_threads(n_threads) schedule(static) if(mn >= 8192)
                        for (size_t i = 0; i < mn; ++i) {
                            float g = gate_buf[i];
                            gate_buf[i] = (g / (1.0f + std::exp(-g))) * up_buf[i];
                        }
                        for (int idx = 0; idx < me; ++idx) {
                            const float* gm = gate_buf.data() + static_cast<size_t>(idx) * INTER;
                            quantize_vec_q8(gm, INTER,
                                            q8_mlp.q.data() + static_cast<size_t>(idx) * INTER,
                                            q8_mlp.s.data() + static_cast<size_t>(idx) * (INTER / 32),
                                            q8_mlp.sum.data() + static_cast<size_t>(idx) * (INTER / 32));
                        }
                        matmul_batch_q8(ex.down_proj, nullptr, q8_mlp, gate_buf.data(), me, proj_out.data(), n_threads);
                        for (int idx = 0; idx < me; ++idx) {
                            const int m = buckets[e][idx].first;
                            const float ew = buckets[e][idx].second;
                            float* hm = h_buf.data() + static_cast<size_t>(m) * D;
                            const float* yo = proj_out.data() + static_cast<size_t>(idx) * D;
                            for (int j = 0; j < D; ++j) hm[j] += ew * yo[j];
                        }
                    }
                } else {
                    for (int m = 0; m < M; ++m) {
                        const float* nb = norm_buf.data() + static_cast<size_t>(m) * D;
                        float max_r = -std::numeric_limits<float>::infinity();
                        for (int e = 0; e < NE; ++e) {
                            const float* rw = lw.router_w + static_cast<size_t>(e) * D;
                            float s = 0.0f;
                            for (int j = 0; j < D; ++j) s += rw[j] * nb[j];
                            rlogits[e] = s;
                            eidx[e] = e;
                            if (s > max_r) max_r = s;
                        }
                        float rsum = 0.0f;
                        for (int e = 0; e < NE; ++e) {
                            rlogits[e] = std::exp(rlogits[e] - max_r);
                            rsum += rlogits[e];
                        }
                        for (int e = 0; e < NE; ++e) rlogits[e] /= rsum;
                        std::partial_sort(eidx.begin(), eidx.begin() + TK, eidx.end(),
                                          [&](int a, int b) { return rlogits[a] > rlogits[b]; });
                        float ksum = 0.0f;
                        for (int k = 0; k < TK; ++k) ksum += rlogits[eidx[k]];

                        const int8_t* xqm = q8_act.q.data() + static_cast<size_t>(m) * D;
                        const float* xsm = q8_act.s.data() + static_cast<size_t>(m) * (D / 32);
                        const int32_t* xumm = q8_act.sum.data() + static_cast<size_t>(m) * (D / 32);
                        float* hm = h_buf.data() + static_cast<size_t>(m) * D;

                        for (int k = 0; k < TK; ++k) {
                            const int e = eidx[k];
                            const float ew = rlogits[e] / std::max(ksum, 1e-12f);
                            const ExpertWeights& ex = lw.experts[e];
                            matmul_m1_q8(ex.gate_proj, nullptr, xqm, xsm, xumm, nb, gate_buf.data(), n_threads);
                            matmul_m1_q8(ex.up_proj, nullptr, xqm, xsm, xumm, nb, up_buf.data(), n_threads);
                            for (int i = 0; i < INTER; ++i) {
                                float g = gate_buf[i];
                                gate_buf[i] = (g / (1.0f + std::exp(-g))) * up_buf[i];
                            }
                            quantize_vec_q8(gate_buf.data(), INTER, q8_mlp.q.data(), q8_mlp.s.data(), q8_mlp.sum.data());
                            matmul_m1_q8(ex.down_proj, nullptr, q8_mlp.q.data(), q8_mlp.s.data(), q8_mlp.sum.data(),
                                         gate_buf.data(), expert_out.data(), n_threads);
                            for (int j = 0; j < D; ++j) hm[j] += ew * expert_out[j];
                        }
                    }
                }
            }
        }

        kv_len += M;
        if (compute_final_norm) {
            // Final RMSNorm on last token into norm_buf[0..D-1]
            rmsnorm_vec(h_buf.data() + static_cast<size_t>(M - 1) * D, final_norm, norm_buf.data(), D, hdr.rms_norm_eps);
        }
        return true;
    }

    // Compute full vocab logits into caller buffer [vocab_size] (for exact parity testing)
    void compute_logits_full(float* out_logits) {
        const int D = static_cast<int>(hdr.d_model);
        quantize_vec_q8(norm_buf.data(), D, q8_act.q.data(), q8_act.s.data(), q8_act.sum.data());
        matmul_m1_q8(lm_head, nullptr, q8_act.q.data(), q8_act.s.data(), q8_act.sum.data(),
                     norm_buf.data(), out_logits, n_threads);
    }

    // Zero-allocation parallel 4-row unrolled greedy argmax over full vocab OR optional shortlist
    int32_t sample_greedy() {
        const int D = static_cast<int>(hdr.d_model);
        quantize_vec_q8(norm_buf.data(), D, q8_act.q.data(), q8_act.s.data(), q8_act.sum.data());
        const int8_t* xq = q8_act.q.data();
        const float* xs = q8_act.s.data();
        const int32_t* xsum = q8_act.sum.data();
        const float* xf = norm_buf.data();
        const uint8_t* base = lm_head.ptr;
        const size_t rb = lm_head.row_bytes;

        const bool use_sl = !shortlist.empty();
        const int N = use_sl ? static_cast<int>(shortlist.size()) : static_cast<int>(lm_head.rows);
        std::vector<float> best_v(n_threads, -std::numeric_limits<float>::infinity());
        std::vector<int32_t> best_id(n_threads, 0);

#if defined(__AVX512F__) && defined(__AVX512BW__)
        if ((lm_head.qtype == BB4_Q4_G64 || lm_head.qtype == BB4_Q4_G32) && (D % 64 == 0)) {
            const int ng32 = D >> 5;
            const bool is_g64 = (lm_head.qtype == BB4_Q4_G64);
            const size_t sc_off = static_cast<size_t>(D >> 1);
            const __m256i mask0f = _mm256_set1_epi8(0x0F);
            const __m512i ones16 = _mm512_set1_epi16(1);

            #pragma omp parallel num_threads(n_threads)
            {
                const int tid = omp_get_thread_num();
                float lv = -std::numeric_limits<float>::infinity();
                int32_t lid = 0;

                #pragma omp for schedule(static)
                for (int i = 0; i < N; i += 4) {
                    if (i + 3 < N) {
                        const int32_t v0 = use_sl ? shortlist[i + 0] : (i + 0);
                        const int32_t v1 = use_sl ? shortlist[i + 1] : (i + 1);
                        const int32_t v2 = use_sl ? shortlist[i + 2] : (i + 2);
                        const int32_t v3 = use_sl ? shortlist[i + 3] : (i + 3);
                        const uint8_t* r0 = base + static_cast<size_t>(v0) * rb;
                        const uint8_t* r1 = base + static_cast<size_t>(v1) * rb;
                        const uint8_t* r2 = base + static_cast<size_t>(v2) * rb;
                        const uint8_t* r3 = base + static_cast<size_t>(v3) * rb;
                        const uint16_t* s0 = reinterpret_cast<const uint16_t*>(r0 + sc_off);
                        const uint16_t* s1 = reinterpret_cast<const uint16_t*>(r1 + sc_off);
                        const uint16_t* s2 = reinterpret_cast<const uint16_t*>(r2 + sc_off);
                        const uint16_t* s3 = reinterpret_cast<const uint16_t*>(r3 + sc_off);
                        __m512 va0 = _mm512_setzero_ps(), va1 = _mm512_setzero_ps();
                        __m512 va2 = _mm512_setzero_ps(), va3 = _mm512_setzero_ps();
                        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;

                        for (int g = 0; g < ng32; g += 2) {
                            const size_t bo = static_cast<size_t>(g) << 4;
                            __m512i x64 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xq + (g << 5)));
                            const float sx0 = xs[g], sx1 = xs[g + 1];
                            const float xc0 = static_cast<float>(xsum[g] << 3) * sx0;
                            const float xc1 = static_cast<float>(xsum[g + 1] << 3) * sx1;
                            const __m512 vsx = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(sx0)), _mm256_set1_ps(sx1), 1);
                            auto acc_one = [&](const uint8_t* rp, const uint16_t* sp, __m512& va, float& corr) {
                                __m512i u64 = unpack_q4_64(rp + bo, mask0f);
                                __m512i p32 = _mm512_madd_epi16(_mm512_maddubs_epi16(u64, x64), ones16);
                                if (is_g64) {
                                    float sw = fp16_to_f32(sp[g >> 1]);
                                    va = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p32), _mm512_mul_ps(vsx, _mm512_set1_ps(sw)), va);
                                    corr += sw * (xc0 + xc1);
                                } else {
                                    float sw0 = fp16_to_f32(sp[g]), sw1 = fp16_to_f32(sp[g + 1]);
                                    __m512 vsc = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(sw0 * sx0)), _mm256_set1_ps(sw1 * sx1), 1);
                                    va = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p32), vsc, va);
                                    corr += sw0 * xc0 + sw1 * xc1;
                                }
                            };
                            acc_one(r0, s0, va0, c0);
                            acc_one(r1, s1, va1, c1);
                            acc_one(r2, s2, va2, c2);
                            acc_one(r3, s3, va3, c3);
                        }
                        const float vals[4] = {
                            _mm512_reduce_add_ps(va0) - c0,
                            _mm512_reduce_add_ps(va1) - c1,
                            _mm512_reduce_add_ps(va2) - c2,
                            _mm512_reduce_add_ps(va3) - c3,
                        };
                        const int32_t vids[4] = {v0, v1, v2, v3};
                        for (int k = 0; k < 4; ++k) {
                            if (vals[k] > lv || (vals[k] == lv && vids[k] < lid)) {
                                lv = vals[k];
                                lid = vids[k];
                            }
                        }
                    } else {
                        for (int j = i; j < N; ++j) {
                            const int32_t vid = use_sl ? shortlist[j] : j;
                            float s = dot_row_q8(base + static_cast<size_t>(vid) * rb, lm_head.qtype, D, xq, xs, xsum, xf);
                            if (s > lv || (s == lv && vid < lid)) { lv = s; lid = vid; }
                        }
                    }
                }
                best_v[tid] = lv;
                best_id[tid] = lid;
            }
        } else
#endif
        {
            #pragma omp parallel num_threads(n_threads)
            {
                const int tid = omp_get_thread_num();
                float lv = -std::numeric_limits<float>::infinity();
                int32_t lid = 0;

                #pragma omp for schedule(static)
                for (int i = 0; i < N; ++i) {
                    const int32_t vid = use_sl ? shortlist[i] : i;
                    float s = dot_row_q8(base + static_cast<size_t>(vid) * rb, lm_head.qtype, D, xq, xs, xsum, xf);
                    if (s > lv || (s == lv && vid < lid)) {
                        lv = s;
                        lid = vid;
                    }
                }
                best_v[tid] = lv;
                best_id[tid] = lid;
            }
        }

        float gv = -std::numeric_limits<float>::infinity();
        int32_t gid = 0;
        for (int t = 0; t < n_threads; ++t) {
            if (best_v[t] > gv || (best_v[t] == gv && best_id[t] < gid)) {
                gv = best_v[t];
                gid = best_id[t];
            }
        }
        return gid;
    }

    // Set immutable prefix once per task (if prefix_hash differs, prefill from pos 0 and lock prefix_len)
    bool ensure_prefix(const std::string& phash, const int32_t* p_ids, int p_len, bool& hit_out) {
        if (!phash.empty() && phash == prefix_hash && prefix_len == p_len && p_len > 0) {
            kv_len = prefix_len;
            hit_out = true;
            return true;
        }
        hit_out = false;
        kv_len = 0;
        prefix_len = 0;
        prefix_hash.clear();
        if (p_len <= 0) return true;
        if (!forward_tokens(p_ids, p_len)) return false;
        prefix_len = p_len;
        prefix_hash = phash;
        return true;
    }
};

// ============================================================================
// C ABI for Python ctypes / mobile JNI / Swift FFI
// ============================================================================
extern "C" {

void* bb4_create(const char* path, int n_threads, int max_ctx) {
    auto* eng = new BB4Engine();
    if (!eng->load(path ? path : "", n_threads, max_ctx)) {
        delete eng;
        return nullptr;
    }
    return eng;
}

void bb4_destroy(void* handle) {
    delete static_cast<BB4Engine*>(handle);
}

void bb4_reset(void* handle) {
    if (handle) static_cast<BB4Engine*>(handle)->reset_kv();
}

void bb4_set_shortlist(void* handle, const int32_t* ids, int n_ids) {
    if (!handle) return;
    auto* eng = static_cast<BB4Engine*>(handle);
    if (!ids || n_ids <= 0) {
        eng->shortlist.clear();
    } else {
        eng->shortlist.assign(ids, ids + n_ids);
    }
}

int bb4_forward_logits(void* handle, const int32_t* ids, int n_tokens, float* out_logits) {
    if (!handle || !ids || n_tokens <= 0 || !out_logits) return -1;
    auto* eng = static_cast<BB4Engine*>(handle);
    if (!eng->forward_tokens(ids, n_tokens)) return -2;
    eng->compute_logits_full(out_logits);
    return 0;
}

// Budgeted <think> ... </think> -> JSON generation matching V4QwenCausalLM.generate_think_then_json!
int bb4_generate_think_json(
    void* handle,
    const char* prefix_hash,
    const int32_t* prefix_ids, int prefix_len,
    const int32_t* suffix_ids, int suffix_len,
    int max_think_tokens,
    int max_action_tokens,
    int32_t think_close_id,
    const int32_t* force_close_ids, int force_close_len,
    const int32_t* eos_ids, int n_eos,
    int32_t* out_think_ids, int* out_think_len,
    int32_t* out_action_ids, int* out_action_len,
    int* out_prefix_hit,
    int* out_think_truncated,
    double* out_prefill_ms,
    double* out_decode_ms
) {
    if (!handle || !suffix_ids || suffix_len <= 0) return -1;
    auto* eng = static_cast<BB4Engine*>(handle);
    auto is_eos = [&](int32_t t) -> bool {
        for (int i = 0; i < n_eos; ++i) if (eos_ids[i] == t) return true;
        return false;
    };

    auto t0 = std::chrono::steady_clock::now();
    bool phit = false;
    if (prefix_ids && prefix_len > 0) {
        if (!eng->ensure_prefix(prefix_hash ? prefix_hash : "", prefix_ids, prefix_len, phit)) return -2;
    } else {
        eng->reset_kv();
    }
    if (!eng->forward_tokens(suffix_ids, suffix_len)) return -3;
    auto t1 = std::chrono::steady_clock::now();

    int32_t next_tok = eng->sample_greedy();
    int n_think = 0;
    int n_act = 0;
    bool closed_think = false;
    const int max_ctx = static_cast<int>(eng->hdr.max_seq_len);

    // Phase 1: Think tokens up to max_think_tokens or </think>
    for (int i = 0; i < max_think_tokens; ++i) {
        if (eng->kv_len >= max_ctx - 8 || is_eos(next_tok)) break;
        if (think_close_id >= 0 && next_tok == think_close_id) {
            closed_think = true;
            if (!eng->forward_tokens(&next_tok, 1)) break;
            next_tok = eng->sample_greedy();
            break;
        }
        out_think_ids[n_think++] = next_tok;
        if (!eng->forward_tokens(&next_tok, 1)) break;
        next_tok = eng->sample_greedy();
    }

    if (!closed_think && !is_eos(next_tok) && eng->kv_len < max_ctx - 8 && force_close_ids && force_close_len > 0) {
        if (eng->forward_tokens(force_close_ids, force_close_len)) {
            next_tok = eng->sample_greedy();
        }
    }

    // Phase 2: Action tokens up to max_action_tokens or EOS
    // (Balanced brace early-stopping is performed inside the caller OR via C++ single-step callback;
    //  here we stop cleanly at EOS or max_action_tokens — caller passes a lightweight byte-table if desired.)
    for (int i = 0; i < max_action_tokens; ++i) {
        if (eng->kv_len >= max_ctx - 2 || is_eos(next_tok)) break;
        out_action_ids[n_act++] = next_tok;
        if (!eng->forward_tokens(&next_tok, 1)) break;
        next_tok = eng->sample_greedy();
    }

    auto t2 = std::chrono::steady_clock::now();
    *out_think_len = n_think;
    *out_action_len = n_act;
    if (out_prefix_hit) *out_prefix_hit = phit ? 1 : 0;
    if (out_think_truncated) *out_think_truncated = closed_think ? 0 : 1;
    if (out_prefill_ms) *out_prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (out_decode_ms) *out_decode_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    return 0;
}

// Single-step incremental API so Python/C++ callers can check exact balanced JSON '}' on every token
// with ZERO extra compute and ZERO copy overhead!
int bb4_prefill_step(void* handle, const char* prefix_hash,
                     const int32_t* prefix_ids, int prefix_len,
                     const int32_t* suffix_ids, int suffix_len,
                     int* out_prefix_hit) {
    if (!handle || !suffix_ids || suffix_len <= 0) return -1;
    auto* eng = static_cast<BB4Engine*>(handle);
    bool phit = false;
    if (prefix_ids && prefix_len > 0) {
        if (!eng->ensure_prefix(prefix_hash ? prefix_hash : "", prefix_ids, prefix_len, phit)) return -2;
    } else {
        eng->reset_kv();
    }
    if (out_prefix_hit) *out_prefix_hit = phit ? 1 : 0;
    if (!eng->forward_tokens(suffix_ids, suffix_len)) return -3;
    return eng->sample_greedy();
}

int bb4_decode_tokens(void* handle, const int32_t* ids, int n_tokens) {
    if (!handle || !ids || n_tokens <= 0) return -1;
    auto* eng = static_cast<BB4Engine*>(handle);
    if (!eng->forward_tokens(ids, n_tokens)) return -2;
    return eng->sample_greedy();
}

int bb4_kv_len(void* handle) {
    return handle ? static_cast<BB4Engine*>(handle)->kv_len : 0;
}

void bb4_get_mem_mb(double* rss_mb, double* hwm_mb) {
    if (rss_mb) *rss_mb = read_proc_mb("VmRSS:");
    if (hwm_mb) *hwm_mb = read_proc_mb("VmHWM:");
}

}  // extern "C"

// ============================================================================
// Standalone Zero-PyTorch Binary Mode (`-DBB4_BUILD_CLI`)
// ============================================================================
#ifdef BB4_BUILD_CLI

static std::vector<int32_t> parse_csv_ids(const std::string& s) {
    std::vector<int32_t> out;
    if (s.empty() || s == "-") return out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(static_cast<int32_t>(std::stoi(tok)));
    }
    return out;
}

int main(int argc, char** argv) {
    std::string model_path;
    int threads = 4;
    int max_ctx = 1536;
    bool bench = false;
    bool serve = false;
    int bench_pp = 128;
    int bench_tg = 64;
    std::string shortlist_file;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-m" && i + 1 < argc) model_path = argv[++i];
        else if (a == "-t" && i + 1 < argc) threads = std::stoi(argv[++i]);
        else if (a == "-c" && i + 1 < argc) max_ctx = std::stoi(argv[++i]);
        else if (a == "--bench") bench = true;
        else if (a == "--serve") serve = true;
        else if (a == "--pp" && i + 1 < argc) bench_pp = std::stoi(argv[++i]);
        else if (a == "--tg" && i + 1 < argc) bench_tg = std::stoi(argv[++i]);
        else if (a == "--shortlist" && i + 1 < argc) shortlist_file = argv[++i];
    }

    if (model_path.empty()) {
        std::fprintf(stderr, "Usage: bb4_cli -m model.bb4 [-t 4] [-c 1536] [--shortlist ids.bin] [--bench|--serve]\n");
        return 2;
    }

    auto t_load0 = std::chrono::steady_clock::now();
    BB4Engine eng;
    if (!eng.load(model_path, threads, max_ctx)) {
        std::fprintf(stderr, "Failed to load %s\n", model_path.c_str());
        return 1;
    }
    double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_load0).count();

    if (!shortlist_file.empty()) {
        FILE* sf = std::fopen(shortlist_file.c_str(), "rb");
        if (sf) {
            std::fseek(sf, 0, SEEK_END);
            long sz = std::ftell(sf);
            std::fseek(sf, 0, SEEK_SET);
            if (sz > 0 && (sz % 4 == 0)) {
                eng.shortlist.resize(static_cast<size_t>(sz / 4));
                size_t got = std::fread(eng.shortlist.data(), 4, eng.shortlist.size(), sf);
                eng.shortlist.resize(got);
            }
            std::fclose(sf);
        }
    }

    if (bench) {
        std::vector<int32_t> prompt(bench_pp, 100);
        for (int i = 0; i < bench_pp; ++i) prompt[i] = 100 + (i % 500);
        // Warmup 1 token
        eng.reset_kv();
        eng.forward_tokens(prompt.data(), 1);
        (void)eng.sample_greedy();

        eng.reset_kv();
        auto t0 = std::chrono::steady_clock::now();
        eng.forward_tokens(prompt.data(), bench_pp);
        int32_t tok = eng.sample_greedy();
        auto t1 = std::chrono::steady_clock::now();
        std::vector<int32_t> gen;
        gen.reserve(bench_tg);
        gen.push_back(tok);
        for (int i = 1; i < bench_tg; ++i) {
            eng.forward_tokens(&tok, 1);
            tok = eng.sample_greedy();
            gen.push_back(tok);
        }
        auto t2 = std::chrono::steady_clock::now();

        double pp_s = std::chrono::duration<double>(t1 - t0).count();
        double tg_s = std::chrono::duration<double>(t2 - t1).count();
        double rss = read_proc_mb("VmRSS:");
        double hwm = read_proc_mb("VmHWM:");
        std::printf(
            "{\"model\":\"%s\",\"file_mb\":%.2f,\"threads\":%d,\"max_ctx\":%d,"
            "\"shortlist\":%zu,\"load_ms\":%.1f,"
            "\"pp_tokens\":%d,\"pp_tok_s\":%.2f,\"pp_ms\":%.1f,"
            "\"tg_tokens\":%d,\"tg_tok_s\":%.2f,\"tg_ms\":%.1f,"
            "\"vm_rss_mb\":%.2f,\"vm_hwm_mb\":%.2f,\"first_toks\":[%d,%d,%d,%d]}\n",
            model_path.c_str(),
            static_cast<double>(eng.mmap_size) / (1024.0 * 1024.0),
            threads, eng.hdr.max_seq_len, eng.shortlist.size(), load_ms,
            bench_pp, bench_pp / std::max(pp_s, 1e-9), pp_s * 1000.0,
            bench_tg - 1, (bench_tg - 1) / std::max(tg_s, 1e-9), tg_s * 1000.0,
            rss, hwm,
            gen.size() > 0 ? gen[0] : -1,
            gen.size() > 1 ? gen[1] : -1,
            gen.size() > 2 ? gen[2] : -1,
            gen.size() > 3 ? gen[3] : -1
        );
        return 0;
    }

    if (serve) {
        // Ultra-fast line-based resident IPC server (ZERO PyTorch in this process!)
        // Commands:
        //   RESET
        //   MEM
        //   PREFILL <prefix_hash> <prefix_csv_or_-> <suffix_csv>
        //   STEP <ids_csv>
        //   SHORTLIST <ids_csv_or_->
        //   QUIT
        std::string line;
        std::printf("READY %.2f %.2f %.2f\n",
                    static_cast<double>(eng.mmap_size) / (1024.0 * 1024.0),
                    read_proc_mb("VmRSS:"), read_proc_mb("VmHWM:"));
        std::fflush(stdout);

        while (std::getline(std::cin, line)) {
            if (line.empty()) continue;
            std::stringstream ss(line);
            std::string cmd;
            ss >> cmd;
            if (cmd == "QUIT") {
                std::printf("BYE\n");
                std::fflush(stdout);
                break;
            } else if (cmd == "RESET") {
                eng.reset_kv();
                std::printf("OK\n");
            } else if (cmd == "MEM") {
                std::printf("MEM %.2f %.2f %d %d\n",
                            read_proc_mb("VmRSS:"), read_proc_mb("VmHWM:"), eng.kv_len, eng.kv_cap);
            } else if (cmd == "SHORTLIST") {
                std::string csv;
                ss >> csv;
                eng.shortlist = parse_csv_ids(csv);
                std::printf("OK %zu\n", eng.shortlist.size());
            } else if (cmd == "PREFILL") {
                std::string ph, pcsv, scsv;
                ss >> ph >> pcsv >> scsv;
                auto pids = parse_csv_ids(pcsv);
                auto sids = parse_csv_ids(scsv);
                auto t0 = std::chrono::steady_clock::now();
                bool phit = false;
                bool ok = true;
                if (!pids.empty()) {
                    ok = eng.ensure_prefix(ph == "-" ? "" : ph, pids.data(), static_cast<int>(pids.size()), phit);
                } else {
                    eng.reset_kv();
                }
                if (ok && !sids.empty()) {
                    ok = eng.forward_tokens(sids.data(), static_cast<int>(sids.size()));
                }
                if (!ok) {
                    std::printf("ERR prefill_failed\n");
                } else {
                    int32_t tok = eng.sample_greedy();
                    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                    std::printf("TOK %d %d %.2f %.2f %.2f\n",
                                tok, phit ? 1 : 0, ms, read_proc_mb("VmRSS:"), read_proc_mb("VmHWM:"));
                }
            } else if (cmd == "STEP") {
                std::string csv;
                ss >> csv;
                auto ids = parse_csv_ids(csv);
                if (ids.empty() || !eng.forward_tokens(ids.data(), static_cast<int>(ids.size()))) {
                    std::printf("ERR step_failed\n");
                } else {
                    int32_t tok = eng.sample_greedy();
                    std::printf("TOK %d\n", tok);
                }
            } else {
                std::printf("ERR unknown_cmd\n");
            }
            std::fflush(stdout);
        }
        return 0;
    }

    return 0;
}
#endif
