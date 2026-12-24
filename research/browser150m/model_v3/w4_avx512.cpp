// BrowserBrain-v3: Fused AVX-512 Split-Nibble W4-G32 / W4-G64 Weight-Only CPU Kernel.
//
// Packing layout per 32-weight sub-block (16 bytes):
//   byte[j] = (u[j] & 0x0F) | ((u[j + 16] & 0x0F) << 4),  for j = 0..15
//   where u = clamp(round(w / scale), -7, 7) + 8  (in [1..15], exact 0 at u=8).
//
// Why Split-Nibble (lo=0..15, hi=16..31) instead of interleaved even/odd:
//   One 16-byte load + 2 masks + 2 sign-extends unpacks 32 weights into TWO full
//   512-bit ZMM FP32 vectors with ZERO shuffles and ZERO scratch heap allocations!
//
// Supports:
//   - G = 32 (4.50 bits/param with FP16 scales) and G = 64 (4.25 bits/param).
//   - Fused M=1..4 GEMV (decode / small-batch) reading ~0.53-0.56 B/param from RAM.
//   - Fast AVX-512 in-place dequant into a single reusable FP32 scratch buffer for
//     large-M prefill -> Intel oneDNN AVX-512 SGEMM.
//   - Fast subset-row GEMV for shortlist LM-head decoding on large vocabularies (152K).
#include <immintrin.h>
#include <omp.h>
#include <cstdint>
#include <cstring>

static inline float fp16_to_f32(uint16_t h) {
#if defined(__F16C__)
    return _cvtsh_ss(h);
#else
    uint32_t sign = ((uint32_t)(h & 0x8000)) << 16;
    uint32_t exp  = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x03FF;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 127 - 14;
            while ((mant & 0x0400) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FF;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000 | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
#endif
}

extern "C" {

// Fused M=1..4 AVX-512 W4-G32 / W4-G64 GEMV:
//   y[m, o] = sum_g scale_f16[o, g] * sum_{j in group g} x[m, g*G + j] * q[o, g*G + j] + bias[o]
// Requires K % group_size == 0 and group_size in {32, 64}.
void w4_group_gemv_avx512(
    const float* __restrict__ x,          // [M, K]
    const uint8_t* __restrict__ packed,   // [O, K/2] split-nibble 32-weight blocks
    const uint16_t* __restrict__ scales,  // [O, K/group_size] IEEE-754 float16
    const float* __restrict__ bias,       // [O] or nullptr
    float* __restrict__ y,                // [M, O]
    int M, int O, int K, int group_size, int n_threads
) {
    const int k_bytes = K >> 1;
    const int n_groups = K / group_size;

#if defined(__AVX512F__) && defined(__AVX512BW__)
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    const __m128i bias_8  = _mm_set1_epi8(8);

    if (M == 1 && group_size == 32) {
        // 4 output rows unrolled to reuse x[k..k+31] across 4 ZMM FMA pipelines!
        #pragma omp parallel for num_threads(n_threads) schedule(static)
        for (int o = 0; o < O; o += 4) {
            int rem = O - o;
            if (rem >= 4) {
                __m512 a0 = _mm512_setzero_ps();
                __m512 a1 = _mm512_setzero_ps();
                __m512 a2 = _mm512_setzero_ps();
                __m512 a3 = _mm512_setzero_ps();
                const uint8_t* p0 = packed + (size_t)(o + 0) * k_bytes;
                const uint8_t* p1 = packed + (size_t)(o + 1) * k_bytes;
                const uint8_t* p2 = packed + (size_t)(o + 2) * k_bytes;
                const uint8_t* p3 = packed + (size_t)(o + 3) * k_bytes;
                const uint16_t* s0 = scales + (size_t)(o + 0) * n_groups;
                const uint16_t* s1 = scales + (size_t)(o + 1) * n_groups;
                const uint16_t* s2 = scales + (size_t)(o + 2) * n_groups;
                const uint16_t* s3 = scales + (size_t)(o + 3) * n_groups;

                for (int g = 0; g < n_groups; ++g) {
                    const float* xg = x + (size_t)g * 32;
                    __m512 vx0 = _mm512_loadu_ps(xg);
                    __m512 vx1 = _mm512_loadu_ps(xg + 16);
                    int boff = g * 16;

                    __m128i b0 = _mm_loadu_si128((const __m128i*)(p0 + boff));
                    __m512 d0 = _mm512_fmadd_ps(
                        vx0, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_sub_epi8(_mm_and_si128(b0, mask_0f), bias_8))),
                        _mm512_mul_ps(vx1, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(b0, 4), mask_0f), bias_8))))
                    );
                    a0 = _mm512_fmadd_ps(d0, _mm512_set1_ps(fp16_to_f32(s0[g])), a0);

                    __m128i b1 = _mm_loadu_si128((const __m128i*)(p1 + boff));
                    __m512 d1 = _mm512_fmadd_ps(
                        vx0, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_sub_epi8(_mm_and_si128(b1, mask_0f), bias_8))),
                        _mm512_mul_ps(vx1, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(b1, 4), mask_0f), bias_8))))
                    );
                    a1 = _mm512_fmadd_ps(d1, _mm512_set1_ps(fp16_to_f32(s1[g])), a1);

                    __m128i b2 = _mm_loadu_si128((const __m128i*)(p2 + boff));
                    __m512 d2 = _mm512_fmadd_ps(
                        vx0, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_sub_epi8(_mm_and_si128(b2, mask_0f), bias_8))),
                        _mm512_mul_ps(vx1, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(b2, 4), mask_0f), bias_8))))
                    );
                    a2 = _mm512_fmadd_ps(d2, _mm512_set1_ps(fp16_to_f32(s2[g])), a2);

                    __m128i b3 = _mm_loadu_si128((const __m128i*)(p3 + boff));
                    __m512 d3 = _mm512_fmadd_ps(
                        vx0, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_sub_epi8(_mm_and_si128(b3, mask_0f), bias_8))),
                        _mm512_mul_ps(vx1, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(b3, 4), mask_0f), bias_8))))
                    );
                    a3 = _mm512_fmadd_ps(d3, _mm512_set1_ps(fp16_to_f32(s3[g])), a3);
                }
                y[o + 0] = _mm512_reduce_add_ps(a0) + (bias ? bias[o + 0] : 0.0f);
                y[o + 1] = _mm512_reduce_add_ps(a1) + (bias ? bias[o + 1] : 0.0f);
                y[o + 2] = _mm512_reduce_add_ps(a2) + (bias ? bias[o + 2] : 0.0f);
                y[o + 3] = _mm512_reduce_add_ps(a3) + (bias ? bias[o + 3] : 0.0f);
            } else {
                for (int r = 0; r < rem; ++r) {
                    __m512 acc = _mm512_setzero_ps();
                    const uint8_t* pr = packed + (size_t)(o + r) * k_bytes;
                    const uint16_t* sr = scales + (size_t)(o + r) * n_groups;
                    for (int g = 0; g < n_groups; ++g) {
                        const float* xg = x + (size_t)g * 32;
                        __m512 vx0 = _mm512_loadu_ps(xg);
                        __m512 vx1 = _mm512_loadu_ps(xg + 16);
                        __m128i b = _mm_loadu_si128((const __m128i*)(pr + g * 16));
                        __m512 d = _mm512_fmadd_ps(
                            vx0, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_sub_epi8(_mm_and_si128(b, mask_0f), bias_8))),
                            _mm512_mul_ps(vx1, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(b, 4), mask_0f), bias_8))))
                        );
                        acc = _mm512_fmadd_ps(d, _mm512_set1_ps(fp16_to_f32(sr[g])), acc);
                    }
                    y[o + r] = _mm512_reduce_add_ps(acc) + (bias ? bias[o + r] : 0.0f);
                }
            }
        }
        return;
    }

    if (M == 1 && group_size == 64) {
        // 4 output rows x 64 weights/group (only 1 scale multiply per 64 weights!)
        #pragma omp parallel for num_threads(n_threads) schedule(static)
        for (int o = 0; o < O; o += 4) {
            int rem = O - o;
            if (rem >= 4) {
                __m512 a0 = _mm512_setzero_ps();
                __m512 a1 = _mm512_setzero_ps();
                __m512 a2 = _mm512_setzero_ps();
                __m512 a3 = _mm512_setzero_ps();
                const uint8_t* p0 = packed + (size_t)(o + 0) * k_bytes;
                const uint8_t* p1 = packed + (size_t)(o + 1) * k_bytes;
                const uint8_t* p2 = packed + (size_t)(o + 2) * k_bytes;
                const uint8_t* p3 = packed + (size_t)(o + 3) * k_bytes;
                const uint16_t* s0 = scales + (size_t)(o + 0) * n_groups;
                const uint16_t* s1 = scales + (size_t)(o + 1) * n_groups;
                const uint16_t* s2 = scales + (size_t)(o + 2) * n_groups;
                const uint16_t* s3 = scales + (size_t)(o + 3) * n_groups;

                for (int g = 0; g < n_groups; ++g) {
                    const float* xg = x + (size_t)g * 64;
                    __m512 vx0 = _mm512_loadu_ps(xg +  0);
                    __m512 vx1 = _mm512_loadu_ps(xg + 16);
                    __m512 vx2 = _mm512_loadu_ps(xg + 32);
                    __m512 vx3 = _mm512_loadu_ps(xg + 48);
                    int boff = g * 32;

                    #define ACC_G64_ROW(pr, sr, acc) do { \
                        __m128i ba = _mm_loadu_si128((const __m128i*)((pr) + boff)); \
                        __m128i bb = _mm_loadu_si128((const __m128i*)((pr) + boff + 16)); \
                        __m512 d0 = _mm512_mul_ps(vx0, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_sub_epi8(_mm_and_si128(ba, mask_0f), bias_8)))); \
                        __m512 d1 = _mm512_mul_ps(vx1, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(ba, 4), mask_0f), bias_8)))); \
                        d0 = _mm512_fmadd_ps(vx2, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_sub_epi8(_mm_and_si128(bb, mask_0f), bias_8))), d0); \
                        d1 = _mm512_fmadd_ps(vx3, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(bb, 4), mask_0f), bias_8))), d1); \
                        (acc) = _mm512_fmadd_ps(_mm512_add_ps(d0, d1), _mm512_set1_ps(fp16_to_f32((sr)[g])), (acc)); \
                    } while (0)

                    ACC_G64_ROW(p0, s0, a0);
                    ACC_G64_ROW(p1, s1, a1);
                    ACC_G64_ROW(p2, s2, a2);
                    ACC_G64_ROW(p3, s3, a3);
                    #undef ACC_G64_ROW
                }
                y[o + 0] = _mm512_reduce_add_ps(a0) + (bias ? bias[o + 0] : 0.0f);
                y[o + 1] = _mm512_reduce_add_ps(a1) + (bias ? bias[o + 1] : 0.0f);
                y[o + 2] = _mm512_reduce_add_ps(a2) + (bias ? bias[o + 2] : 0.0f);
                y[o + 3] = _mm512_reduce_add_ps(a3) + (bias ? bias[o + 3] : 0.0f);
            } else {
                for (int r = 0; r < rem; ++r) {
                    __m512 acc = _mm512_setzero_ps();
                    const uint8_t* pr = packed + (size_t)(o + r) * k_bytes;
                    const uint16_t* sr = scales + (size_t)(o + r) * n_groups;
                    for (int g = 0; g < n_groups; ++g) {
                        const float* xg = x + (size_t)g * 64;
                        __m512 vx0 = _mm512_loadu_ps(xg +  0);
                        __m512 vx1 = _mm512_loadu_ps(xg + 16);
                        __m512 vx2 = _mm512_loadu_ps(xg + 32);
                        __m512 vx3 = _mm512_loadu_ps(xg + 48);
                        __m128i ba = _mm_loadu_si128((const __m128i*)(pr + g * 32));
                        __m128i bb = _mm_loadu_si128((const __m128i*)(pr + g * 32 + 16));
                        __m512 d = _mm512_mul_ps(vx0, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_sub_epi8(_mm_and_si128(ba, mask_0f), bias_8))));
                        d = _mm512_fmadd_ps(vx1, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(ba, 4), mask_0f), bias_8))), d);
                        d = _mm512_fmadd_ps(vx2, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_sub_epi8(_mm_and_si128(bb, mask_0f), bias_8))), d);
                        d = _mm512_fmadd_ps(vx3, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(bb, 4), mask_0f), bias_8))), d);
                        acc = _mm512_fmadd_ps(d, _mm512_set1_ps(fp16_to_f32(sr[g])), acc);
                    }
                    y[o + r] = _mm512_reduce_add_ps(acc) + (bias ? bias[o + r] : 0.0f);
                }
            }
        }
        return;
    }

    // General M <= 4 path (supports both G=32 and G=64)
    const int sub_per_group = group_size / 32;
    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int o = 0; o < O; ++o) {
        const uint8_t* po = packed + (size_t)o * k_bytes;
        const uint16_t* so = scales + (size_t)o * n_groups;
        float bo = bias ? bias[o] : 0.0f;
        for (int m = 0; m < M; ++m) {
            const float* xm = x + (size_t)m * K;
            __m512 acc = _mm512_setzero_ps();
            for (int g = 0; g < n_groups; ++g) {
                __m512 d = _mm512_setzero_ps();
                for (int sb = 0; sb < sub_per_group; ++sb) {
                    int bidx = g * sub_per_group + sb;
                    const float* xs = xm + (size_t)bidx * 32;
                    __m128i b = _mm_loadu_si128((const __m128i*)(po + bidx * 16));
                    d = _mm512_fmadd_ps(
                        _mm512_loadu_ps(xs),
                        _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_sub_epi8(_mm_and_si128(b, mask_0f), bias_8))),
                        d
                    );
                    d = _mm512_fmadd_ps(
                        _mm512_loadu_ps(xs + 16),
                        _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(b, 4), mask_0f), bias_8))),
                        d
                    );
                }
                acc = _mm512_fmadd_ps(d, _mm512_set1_ps(fp16_to_f32(so[g])), acc);
            }
            y[(size_t)m * O + o] = _mm512_reduce_add_ps(acc) + bo;
        }
    }
#else
    const int sub_per_group = group_size / 32;
    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int o = 0; o < O; ++o) {
        const uint8_t* po = packed + (size_t)o * k_bytes;
        const uint16_t* so = scales + (size_t)o * n_groups;
        float bo = bias ? bias[o] : 0.0f;
        for (int m = 0; m < M; ++m) {
            const float* xm = x + (size_t)m * K;
            float acc = 0.0f;
            for (int g = 0; g < n_groups; ++g) {
                float d = 0.0f;
                for (int sb = 0; sb < sub_per_group; ++sb) {
                    int bidx = g * sub_per_group + sb;
                    const uint8_t* pb = po + bidx * 16;
                    const float* xs = xm + (size_t)bidx * 32;
                    for (int j = 0; j < 16; ++j) {
                        int lo = (int)(pb[j] & 0x0F) - 8;
                        int hi = (int)((pb[j] >> 4) & 0x0F) - 8;
                        d += xs[j] * (float)lo + xs[j + 16] * (float)hi;
                    }
                }
                acc += d * fp16_to_f32(so[g]);
            }
            y[(size_t)m * O + o] = acc + bo;
        }
    }
#endif
}

// Fast AVX-512 in-place W4-G32 / W4-G64 dequantization into a single reusable FP32 scratch buffer!
void w4_group_dequant_avx512(
    const uint8_t* __restrict__ packed,   // [O, K/2]
    const uint16_t* __restrict__ scales,  // [O, K/group_size] float16
    float* __restrict__ out,              // [O, K]
    int O, int K, int group_size, int n_threads
) {
    const int k_bytes = K >> 1;
    const int n_groups = K / group_size;
    const int sub_per_group = group_size / 32;

#if defined(__AVX512F__) && defined(__AVX512BW__)
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    const __m128i bias_8  = _mm_set1_epi8(8);

    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int o = 0; o < O; ++o) {
        const uint8_t* po = packed + (size_t)o * k_bytes;
        const uint16_t* so = scales + (size_t)o * n_groups;
        float* yo = out + (size_t)o * K;

        for (int g = 0; g < n_groups; ++g) {
            __m512 vsc = _mm512_set1_ps(fp16_to_f32(so[g]));
            for (int sb = 0; sb < sub_per_group; ++sb) {
                int bidx = g * sub_per_group + sb;
                __m128i b = _mm_loadu_si128((const __m128i*)(po + bidx * 16));
                __m512 wf0 = _mm512_mul_ps(
                    _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_sub_epi8(_mm_and_si128(b, mask_0f), bias_8))),
                    vsc
                );
                __m512 wf1 = _mm512_mul_ps(
                    _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(b, 4), mask_0f), bias_8))),
                    vsc
                );
                _mm512_storeu_ps(yo + bidx * 32 +  0, wf0);
                _mm512_storeu_ps(yo + bidx * 32 + 16, wf1);
            }
        }
    }
#else
    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int o = 0; o < O; ++o) {
        const uint8_t* po = packed + (size_t)o * k_bytes;
        const uint16_t* so = scales + (size_t)o * n_groups;
        float* yo = out + (size_t)o * K;
        for (int g = 0; g < n_groups; ++g) {
            float sc = fp16_to_f32(so[g]);
            for (int sb = 0; sb < sub_per_group; ++sb) {
                int bidx = g * sub_per_group + sb;
                const uint8_t* pb = po + bidx * 16;
                float* ys = yo + bidx * 32;
                for (int j = 0; j < 16; ++j) {
                    ys[j]      = (float)((int)(pb[j] & 0x0F) - 8) * sc;
                    ys[j + 16] = (float)((int)((pb[j] >> 4) & 0x0F) - 8) * sc;
                }
            }
        }
    }
#endif
}

// Fast subset-row W4 GEMV for shortlist LM-head decoding (zero full-vocab scan!)
void w4_group_gemv_subset_avx512(
    const float* __restrict__ x,          // [M, K]
    const uint8_t* __restrict__ packed,   // [V, K/2]
    const uint16_t* __restrict__ scales,  // [V, K/group_size] float16
    const int64_t* __restrict__ row_ids,  // [S] row indices into [0..V-1]
    float* __restrict__ y,                // [M, S]
    int M, int S, int K, int group_size, int n_threads
) {
    const int k_bytes = K >> 1;
    const int n_groups = K / group_size;
    const int sub_per_group = group_size / 32;

#if defined(__AVX512F__) && defined(__AVX512BW__)
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    const __m128i bias_8  = _mm_set1_epi8(8);

    #pragma omp parallel for num_threads(n_threads) schedule(static) if (S >= 128)
    for (int s = 0; s < S; ++s) {
        int64_t o = row_ids[s];
        const uint8_t* po = packed + (size_t)o * k_bytes;
        const uint16_t* so = scales + (size_t)o * n_groups;
        for (int m = 0; m < M; ++m) {
            const float* xm = x + (size_t)m * K;
            __m512 acc = _mm512_setzero_ps();
            for (int g = 0; g < n_groups; ++g) {
                __m512 d = _mm512_setzero_ps();
                for (int sb = 0; sb < sub_per_group; ++sb) {
                    int bidx = g * sub_per_group + sb;
                    const float* xs = xm + (size_t)bidx * 32;
                    __m128i b = _mm_loadu_si128((const __m128i*)(po + bidx * 16));
                    d = _mm512_fmadd_ps(
                        _mm512_loadu_ps(xs),
                        _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_sub_epi8(_mm_and_si128(b, mask_0f), bias_8))),
                        d
                    );
                    d = _mm512_fmadd_ps(
                        _mm512_loadu_ps(xs + 16),
                        _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(b, 4), mask_0f), bias_8))),
                        d
                    );
                }
                acc = _mm512_fmadd_ps(d, _mm512_set1_ps(fp16_to_f32(so[g])), acc);
            }
            y[(size_t)m * S + s] = _mm512_reduce_add_ps(acc);
        }
    }
#else
    #pragma omp parallel for num_threads(n_threads) schedule(static) if (S >= 128)
    for (int s = 0; s < S; ++s) {
        int64_t o = row_ids[s];
        const uint8_t* po = packed + (size_t)o * k_bytes;
        const uint16_t* so = scales + (size_t)o * n_groups;
        for (int m = 0; m < M; ++m) {
            const float* xm = x + (size_t)m * K;
            float acc = 0.0f;
            for (int g = 0; g < n_groups; ++g) {
                float d = 0.0f;
                for (int sb = 0; sb < sub_per_group; ++sb) {
                    int bidx = g * sub_per_group + sb;
                    const uint8_t* pb = po + bidx * 16;
                    const float* xs = xm + (size_t)bidx * 32;
                    for (int j = 0; j < 16; ++j) {
                        int lo = (int)(pb[j] & 0x0F) - 8;
                        int hi = (int)((pb[j] >> 4) & 0x0F) - 8;
                        d += xs[j] * (float)lo + xs[j + 16] * (float)hi;
                    }
                }
                acc += d * fp16_to_f32(so[g]);
            }
            y[(size_t)m * S + s] = acc;
        }
    }
#endif
}

// Single-libgomp AVX-512 W8-PC GEMV & Dequant (eliminates dual-libgomp contention with PyTorch!)
void w8_pc_gemv_v3_avx512(
    const float* __restrict__ x,
    const int8_t* __restrict__ qw,
    const float* __restrict__ scale,
    const float* __restrict__ bias,
    float* __restrict__ y,
    int M, int O, int K, int n_threads
) {
#if defined(__AVX512F__) && defined(__AVX512BW__)
    if (M == 1) {
        #pragma omp parallel for num_threads(n_threads) schedule(static)
        for (int o = 0; o < O; o += 4) {
            int rem = O - o;
            if (rem >= 4) {
                __m512 a0 = _mm512_setzero_ps(), b0 = _mm512_setzero_ps();
                __m512 a1 = _mm512_setzero_ps(), b1 = _mm512_setzero_ps();
                __m512 a2 = _mm512_setzero_ps(), b2 = _mm512_setzero_ps();
                __m512 a3 = _mm512_setzero_ps(), b3 = _mm512_setzero_ps();
                const int8_t* w0 = qw + (size_t)(o + 0) * K;
                const int8_t* w1 = qw + (size_t)(o + 1) * K;
                const int8_t* w2 = qw + (size_t)(o + 2) * K;
                const int8_t* w3 = qw + (size_t)(o + 3) * K;
                int k = 0;
                for (; k + 32 <= K; k += 32) {
                    __m512 vx0 = _mm512_loadu_ps(x + k);
                    __m512 vx1 = _mm512_loadu_ps(x + k + 16);
                    a0 = _mm512_fmadd_ps(vx0, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(w0 + k)))), a0);
                    b0 = _mm512_fmadd_ps(vx1, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(w0 + k + 16)))), b0);
                    a1 = _mm512_fmadd_ps(vx0, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(w1 + k)))), a1);
                    b1 = _mm512_fmadd_ps(vx1, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(w1 + k + 16)))), b1);
                    a2 = _mm512_fmadd_ps(vx0, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(w2 + k)))), a2);
                    b2 = _mm512_fmadd_ps(vx1, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(w2 + k + 16)))), b2);
                    a3 = _mm512_fmadd_ps(vx0, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(w3 + k)))), a3);
                    b3 = _mm512_fmadd_ps(vx1, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(w3 + k + 16)))), b3);
                }
                for (; k < K; k += 16) {
                    __m512 vx = _mm512_loadu_ps(x + k);
                    a0 = _mm512_fmadd_ps(vx, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(w0 + k)))), a0);
                    a1 = _mm512_fmadd_ps(vx, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(w1 + k)))), a1);
                    a2 = _mm512_fmadd_ps(vx, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(w2 + k)))), a2);
                    a3 = _mm512_fmadd_ps(vx, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(w3 + k)))), a3);
                }
                y[o + 0] = _mm512_reduce_add_ps(_mm512_add_ps(a0, b0)) * scale[o + 0] + (bias ? bias[o + 0] : 0.0f);
                y[o + 1] = _mm512_reduce_add_ps(_mm512_add_ps(a1, b1)) * scale[o + 1] + (bias ? bias[o + 1] : 0.0f);
                y[o + 2] = _mm512_reduce_add_ps(_mm512_add_ps(a2, b2)) * scale[o + 2] + (bias ? bias[o + 2] : 0.0f);
                y[o + 3] = _mm512_reduce_add_ps(_mm512_add_ps(a3, b3)) * scale[o + 3] + (bias ? bias[o + 3] : 0.0f);
            } else {
                for (int r = 0; r < rem; ++r) {
                    __m512 acc = _mm512_setzero_ps();
                    const int8_t* wr = qw + (size_t)(o + r) * K;
                    for (int k = 0; k < K; k += 16) {
                        __m512 vx = _mm512_loadu_ps(x + k);
                        acc = _mm512_fmadd_ps(vx, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(wr + k)))), acc);
                    }
                    y[o + r] = _mm512_reduce_add_ps(acc) * scale[o + r] + (bias ? bias[o + r] : 0.0f);
                }
            }
        }
        return;
    }
    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int o = 0; o < O; ++o) {
        const int8_t* wo = qw + (size_t)o * K;
        float sc = scale[o];
        float bo = bias ? bias[o] : 0.0f;
        for (int m = 0; m < M; ++m) {
            const float* xm = x + (size_t)m * K;
            __m512 acc = _mm512_setzero_ps();
            for (int k = 0; k < K; k += 16) {
                __m512 vx = _mm512_loadu_ps(xm + k);
                acc = _mm512_fmadd_ps(vx, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(wo + k)))), acc);
            }
            y[(size_t)m * O + o] = _mm512_reduce_add_ps(acc) * sc + bo;
        }
    }
#else
    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int o = 0; o < O; ++o) {
        const int8_t* wo = qw + (size_t)o * K;
        float sc = scale[o];
        float bo = bias ? bias[o] : 0.0f;
        for (int m = 0; m < M; ++m) {
            const float* xm = x + (size_t)m * K;
            float s = 0.0f;
            for (int k = 0; k < K; ++k) s += xm[k] * (float)wo[k];
            y[(size_t)m * O + o] = s * sc + bo;
        }
    }
#endif
}

void w8_pc_dequant_v3_avx512(
    const int8_t* __restrict__ qw,
    const float* __restrict__ scale,
    float* __restrict__ out,
    int O, int K, int n_threads
) {
#if defined(__AVX512F__) && defined(__AVX512BW__)
    #pragma omp parallel for num_threads(n_threads) schedule(static) if (O * K >= 32768)
    for (int o = 0; o < O; ++o) {
        const int8_t* wo = qw + (size_t)o * K;
        float* yo = out + (size_t)o * K;
        __m512 vsc = _mm512_set1_ps(scale[o]);
        int k = 0;
        for (; k + 64 <= K; k += 64) {
            _mm512_storeu_ps(yo + k +  0, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(wo + k +  0)))), vsc));
            _mm512_storeu_ps(yo + k + 16, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(wo + k + 16)))), vsc));
            _mm512_storeu_ps(yo + k + 32, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(wo + k + 32)))), vsc));
            _mm512_storeu_ps(yo + k + 48, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(wo + k + 48)))), vsc));
        }
        for (; k < K; k += 16) {
            _mm512_storeu_ps(yo + k, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(wo + k)))), vsc));
        }
    }
#else
    #pragma omp parallel for num_threads(n_threads) schedule(static) if (O * K >= 32768)
    for (int o = 0; o < O; ++o) {
        const int8_t* wo = qw + (size_t)o * K;
        float* yo = out + (size_t)o * K;
        float sc = scale[o];
        for (int k = 0; k < K; ++k) yo[k] = (float)wo[k] * sc;
    }
#endif
}

// ============================================================================
// Asymmetric Affine Q4_1 (W4A-G32 / W4A-G64): q in [0..15], w = q * scale + zero
// Uses ALL 16 unsigned levels with exact per-group [w_min, w_max], avoiding
// symmetric zero-point bias on skewed SwiGLU / looped weights — AND skips
// _mm_sub_epi8(bias_8) in the AVX-512 inner unpack!
// ============================================================================
void w4a_group_gemv_avx512(
    const float* __restrict__ x,          // [M, K]
    const uint8_t* __restrict__ packed,   // [O, K/2] split-nibble unsigned [0..15]
    const uint16_t* __restrict__ scales,  // [O, K/group_size] float16
    const uint16_t* __restrict__ zeros,   // [O, K/group_size] float16
    const float* __restrict__ bias,       // [O] or nullptr
    float* __restrict__ y,                // [M, O]
    int M, int O, int K, int group_size, int n_threads
) {
    const int k_bytes = K >> 1;
    const int n_groups = K / group_size;

#if defined(__AVX512F__) && defined(__AVX512BW__)
    const __m128i mask_0f = _mm_set1_epi8(0x0F);

    if (M == 1 && group_size == 32) {
        #pragma omp parallel for num_threads(n_threads) schedule(static)
        for (int o = 0; o < O; o += 4) {
            int rem = O - o;
            if (rem >= 4) {
                __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
                __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
                const uint8_t* p0 = packed + (size_t)(o + 0) * k_bytes;
                const uint8_t* p1 = packed + (size_t)(o + 1) * k_bytes;
                const uint8_t* p2 = packed + (size_t)(o + 2) * k_bytes;
                const uint8_t* p3 = packed + (size_t)(o + 3) * k_bytes;
                const uint16_t* s0 = scales + (size_t)(o + 0) * n_groups;
                const uint16_t* s1 = scales + (size_t)(o + 1) * n_groups;
                const uint16_t* s2 = scales + (size_t)(o + 2) * n_groups;
                const uint16_t* s3 = scales + (size_t)(o + 3) * n_groups;
                const uint16_t* z0 = zeros + (size_t)(o + 0) * n_groups;
                const uint16_t* z1 = zeros + (size_t)(o + 1) * n_groups;
                const uint16_t* z2 = zeros + (size_t)(o + 2) * n_groups;
                const uint16_t* z3 = zeros + (size_t)(o + 3) * n_groups;

                for (int g = 0; g < n_groups; ++g) {
                    const float* xg = x + (size_t)g * 32;
                    __m512 vx0 = _mm512_loadu_ps(xg);
                    __m512 vx1 = _mm512_loadu_ps(xg + 16);
                    __m512 sx = _mm512_add_ps(vx0, vx1);
                    int boff = g * 16;

                    #define ACC_A32(pr, sr, zr, acc) do { \
                        __m128i bb = _mm_loadu_si128((const __m128i*)((pr) + boff)); \
                        __m512 d = _mm512_fmadd_ps( \
                            vx0, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(bb, mask_0f))), \
                            _mm512_mul_ps(vx1, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(bb, 4), mask_0f)))) \
                        ); \
                        (acc) = _mm512_fmadd_ps(sx, _mm512_set1_ps(fp16_to_f32((zr)[g])), (acc)); \
                        (acc) = _mm512_fmadd_ps(d, _mm512_set1_ps(fp16_to_f32((sr)[g])), (acc)); \
                    } while (0)

                    ACC_A32(p0, s0, z0, a0);
                    ACC_A32(p1, s1, z1, a1);
                    ACC_A32(p2, s2, z2, a2);
                    ACC_A32(p3, s3, z3, a3);
                    #undef ACC_A32
                }
                y[o + 0] = _mm512_reduce_add_ps(a0) + (bias ? bias[o + 0] : 0.0f);
                y[o + 1] = _mm512_reduce_add_ps(a1) + (bias ? bias[o + 1] : 0.0f);
                y[o + 2] = _mm512_reduce_add_ps(a2) + (bias ? bias[o + 2] : 0.0f);
                y[o + 3] = _mm512_reduce_add_ps(a3) + (bias ? bias[o + 3] : 0.0f);
            } else {
                for (int r = 0; r < rem; ++r) {
                    __m512 acc = _mm512_setzero_ps();
                    const uint8_t* pr = packed + (size_t)(o + r) * k_bytes;
                    const uint16_t* sr = scales + (size_t)(o + r) * n_groups;
                    const uint16_t* zr = zeros + (size_t)(o + r) * n_groups;
                    for (int g = 0; g < n_groups; ++g) {
                        const float* xg = x + (size_t)g * 32;
                        __m512 vx0 = _mm512_loadu_ps(xg);
                        __m512 vx1 = _mm512_loadu_ps(xg + 16);
                        __m512 sx = _mm512_add_ps(vx0, vx1);
                        __m128i bb = _mm_loadu_si128((const __m128i*)(pr + g * 16));
                        __m512 d = _mm512_fmadd_ps(
                            vx0, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(bb, mask_0f))),
                            _mm512_mul_ps(vx1, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(bb, 4), mask_0f))))
                        );
                        acc = _mm512_fmadd_ps(sx, _mm512_set1_ps(fp16_to_f32(zr[g])), acc);
                        acc = _mm512_fmadd_ps(d, _mm512_set1_ps(fp16_to_f32(sr[g])), acc);
                    }
                    y[o + r] = _mm512_reduce_add_ps(acc) + (bias ? bias[o + r] : 0.0f);
                }
            }
        }
        return;
    }

    if (M == 1 && group_size == 64) {
        #pragma omp parallel for num_threads(n_threads) schedule(static)
        for (int o = 0; o < O; o += 4) {
            int rem = O - o;
            if (rem >= 4) {
                __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
                __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
                const uint8_t* p0 = packed + (size_t)(o + 0) * k_bytes;
                const uint8_t* p1 = packed + (size_t)(o + 1) * k_bytes;
                const uint8_t* p2 = packed + (size_t)(o + 2) * k_bytes;
                const uint8_t* p3 = packed + (size_t)(o + 3) * k_bytes;
                const uint16_t* s0 = scales + (size_t)(o + 0) * n_groups;
                const uint16_t* s1 = scales + (size_t)(o + 1) * n_groups;
                const uint16_t* s2 = scales + (size_t)(o + 2) * n_groups;
                const uint16_t* s3 = scales + (size_t)(o + 3) * n_groups;
                const uint16_t* z0 = zeros + (size_t)(o + 0) * n_groups;
                const uint16_t* z1 = zeros + (size_t)(o + 1) * n_groups;
                const uint16_t* z2 = zeros + (size_t)(o + 2) * n_groups;
                const uint16_t* z3 = zeros + (size_t)(o + 3) * n_groups;

                for (int g = 0; g < n_groups; ++g) {
                    const float* xg = x + (size_t)g * 64;
                    __m512 vx0 = _mm512_loadu_ps(xg +  0);
                    __m512 vx1 = _mm512_loadu_ps(xg + 16);
                    __m512 vx2 = _mm512_loadu_ps(xg + 32);
                    __m512 vx3 = _mm512_loadu_ps(xg + 48);
                    __m512 sx = _mm512_add_ps(_mm512_add_ps(vx0, vx1), _mm512_add_ps(vx2, vx3));
                    int boff = g * 32;

                    #define ACC_A64(pr, sr, zr, acc) do { \
                        __m128i ba = _mm_loadu_si128((const __m128i*)((pr) + boff)); \
                        __m128i bb = _mm_loadu_si128((const __m128i*)((pr) + boff + 16)); \
                        __m512 d0 = _mm512_mul_ps(vx0, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(ba, mask_0f)))); \
                        __m512 d1 = _mm512_mul_ps(vx1, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(ba, 4), mask_0f)))); \
                        d0 = _mm512_fmadd_ps(vx2, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(bb, mask_0f))), d0); \
                        d1 = _mm512_fmadd_ps(vx3, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(bb, 4), mask_0f))), d1); \
                        (acc) = _mm512_fmadd_ps(sx, _mm512_set1_ps(fp16_to_f32((zr)[g])), (acc)); \
                        (acc) = _mm512_fmadd_ps(_mm512_add_ps(d0, d1), _mm512_set1_ps(fp16_to_f32((sr)[g])), (acc)); \
                    } while (0)

                    ACC_A64(p0, s0, z0, a0);
                    ACC_A64(p1, s1, z1, a1);
                    ACC_A64(p2, s2, z2, a2);
                    ACC_A64(p3, s3, z3, a3);
                    #undef ACC_A64
                }
                y[o + 0] = _mm512_reduce_add_ps(a0) + (bias ? bias[o + 0] : 0.0f);
                y[o + 1] = _mm512_reduce_add_ps(a1) + (bias ? bias[o + 1] : 0.0f);
                y[o + 2] = _mm512_reduce_add_ps(a2) + (bias ? bias[o + 2] : 0.0f);
                y[o + 3] = _mm512_reduce_add_ps(a3) + (bias ? bias[o + 3] : 0.0f);
            } else {
                for (int r = 0; r < rem; ++r) {
                    __m512 acc = _mm512_setzero_ps();
                    const uint8_t* pr = packed + (size_t)(o + r) * k_bytes;
                    const uint16_t* sr = scales + (size_t)(o + r) * n_groups;
                    const uint16_t* zr = zeros + (size_t)(o + r) * n_groups;
                    for (int g = 0; g < n_groups; ++g) {
                        const float* xg = x + (size_t)g * 64;
                        __m512 vx0 = _mm512_loadu_ps(xg + 0), vx1 = _mm512_loadu_ps(xg + 16);
                        __m512 vx2 = _mm512_loadu_ps(xg + 32), vx3 = _mm512_loadu_ps(xg + 48);
                        __m512 sx = _mm512_add_ps(_mm512_add_ps(vx0, vx1), _mm512_add_ps(vx2, vx3));
                        __m128i ba = _mm_loadu_si128((const __m128i*)(pr + g * 32));
                        __m128i bb = _mm_loadu_si128((const __m128i*)(pr + g * 32 + 16));
                        __m512 d0 = _mm512_mul_ps(vx0, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(ba, mask_0f))));
                        __m512 d1 = _mm512_mul_ps(vx1, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(ba, 4), mask_0f))));
                        d0 = _mm512_fmadd_ps(vx2, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(bb, mask_0f))), d0);
                        d1 = _mm512_fmadd_ps(vx3, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(bb, 4), mask_0f))), d1);
                        acc = _mm512_fmadd_ps(sx, _mm512_set1_ps(fp16_to_f32(zr[g])), acc);
                        acc = _mm512_fmadd_ps(_mm512_add_ps(d0, d1), _mm512_set1_ps(fp16_to_f32(sr[g])), acc);
                    }
                    y[o + r] = _mm512_reduce_add_ps(acc) + (bias ? bias[o + r] : 0.0f);
                }
            }
        }
        return;
    }

    const int sub_per_group = group_size / 32;
    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int o = 0; o < O; ++o) {
        const uint8_t* po = packed + (size_t)o * k_bytes;
        const uint16_t* so = scales + (size_t)o * n_groups;
        const uint16_t* zo = zeros + (size_t)o * n_groups;
        float bo = bias ? bias[o] : 0.0f;
        for (int m = 0; m < M; ++m) {
            const float* xm = x + (size_t)m * K;
            __m512 acc = _mm512_setzero_ps();
            for (int g = 0; g < n_groups; ++g) {
                __m512 d = _mm512_setzero_ps();
                __m512 sx = _mm512_setzero_ps();
                for (int sb = 0; sb < sub_per_group; ++sb) {
                    int bidx = g * sub_per_group + sb;
                    const float* xs = xm + (size_t)bidx * 32;
                    __m512 vx0 = _mm512_loadu_ps(xs);
                    __m512 vx1 = _mm512_loadu_ps(xs + 16);
                    __m128i b = _mm_loadu_si128((const __m128i*)(po + bidx * 16));
                    sx = _mm512_add_ps(sx, _mm512_add_ps(vx0, vx1));
                    d = _mm512_fmadd_ps(vx0, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(b, mask_0f))), d);
                    d = _mm512_fmadd_ps(vx1, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(b, 4), mask_0f))), d);
                }
                acc = _mm512_fmadd_ps(sx, _mm512_set1_ps(fp16_to_f32(zo[g])), acc);
                acc = _mm512_fmadd_ps(d, _mm512_set1_ps(fp16_to_f32(so[g])), acc);
            }
            y[(size_t)m * O + o] = _mm512_reduce_add_ps(acc) + bo;
        }
    }
#else
    const int sub_per_group = group_size / 32;
    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int o = 0; o < O; ++o) {
        const uint8_t* po = packed + (size_t)o * k_bytes;
        const uint16_t* so = scales + (size_t)o * n_groups;
        const uint16_t* zo = zeros + (size_t)o * n_groups;
        float bo = bias ? bias[o] : 0.0f;
        for (int m = 0; m < M; ++m) {
            const float* xm = x + (size_t)m * K;
            float acc = 0.0f;
            for (int g = 0; g < n_groups; ++g) {
                float d = 0.0f, sx = 0.0f;
                for (int sb = 0; sb < sub_per_group; ++sb) {
                    int bidx = g * sub_per_group + sb;
                    const uint8_t* pb = po + bidx * 16;
                    const float* xs = xm + (size_t)bidx * 32;
                    for (int j = 0; j < 16; ++j) {
                        sx += xs[j] + xs[j + 16];
                        d += xs[j] * (float)(pb[j] & 0x0F) + xs[j + 16] * (float)((pb[j] >> 4) & 0x0F);
                    }
                }
                acc += d * fp16_to_f32(so[g]) + sx * fp16_to_f32(zo[g]);
            }
            y[(size_t)m * O + o] = acc + bo;
        }
    }
#endif
}

void w4a_group_dequant_avx512(
    const uint8_t* __restrict__ packed,
    const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ zeros,
    float* __restrict__ out,
    int O, int K, int group_size, int n_threads
) {
    const int k_bytes = K >> 1;
    const int n_groups = K / group_size;
    const int sub_per_group = group_size / 32;

#if defined(__AVX512F__) && defined(__AVX512BW__)
    const __m128i mask_0f = _mm_set1_epi8(0x0F);

    #pragma omp parallel for num_threads(n_threads) schedule(static) if (O * K >= 32768)
    for (int o = 0; o < O; ++o) {
        const uint8_t* po = packed + (size_t)o * k_bytes;
        const uint16_t* so = scales + (size_t)o * n_groups;
        const uint16_t* zo = zeros + (size_t)o * n_groups;
        float* yo = out + (size_t)o * K;

        for (int g = 0; g < n_groups; ++g) {
            __m512 vsc = _mm512_set1_ps(fp16_to_f32(so[g]));
            __m512 vzp = _mm512_set1_ps(fp16_to_f32(zo[g]));
            for (int sb = 0; sb < sub_per_group; ++sb) {
                int bidx = g * sub_per_group + sb;
                __m128i b = _mm_loadu_si128((const __m128i*)(po + bidx * 16));
                __m512 wf0 = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(b, mask_0f))),
                    vsc, vzp
                );
                __m512 wf1 = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(b, 4), mask_0f))),
                    vsc, vzp
                );
                _mm512_storeu_ps(yo + bidx * 32 +  0, wf0);
                _mm512_storeu_ps(yo + bidx * 32 + 16, wf1);
            }
        }
    }
#else
    #pragma omp parallel for num_threads(n_threads) schedule(static) if (O * K >= 32768)
    for (int o = 0; o < O; ++o) {
        const uint8_t* po = packed + (size_t)o * k_bytes;
        const uint16_t* so = scales + (size_t)o * n_groups;
        const uint16_t* zo = zeros + (size_t)o * n_groups;
        float* yo = out + (size_t)o * K;
        for (int g = 0; g < n_groups; ++g) {
            float sc = fp16_to_f32(so[g]);
            float zp = fp16_to_f32(zo[g]);
            for (int sb = 0; sb < sub_per_group; ++sb) {
                int bidx = g * sub_per_group + sb;
                const uint8_t* pb = po + bidx * 16;
                float* ys = yo + bidx * 32;
                for (int j = 0; j < 16; ++j) {
                    ys[j]      = (float)(pb[j] & 0x0F) * sc + zp;
                    ys[j + 16] = (float)((pb[j] >> 4) & 0x0F) * sc + zp;
                }
            }
        }
    }
#endif
}

void w4a_group_gemv_subset_avx512(
    const float* __restrict__ x,
    const uint8_t* __restrict__ packed,
    const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ zeros,
    const int64_t* __restrict__ row_ids,
    float* __restrict__ y,
    int M, int S, int K, int group_size, int n_threads
) {
    const int k_bytes = K >> 1;
    const int n_groups = K / group_size;
    const int sub_per_group = group_size / 32;

#if defined(__AVX512F__) && defined(__AVX512BW__)
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    #pragma omp parallel for num_threads(n_threads) schedule(static) if (S >= 128)
    for (int s = 0; s < S; ++s) {
        int64_t o = row_ids[s];
        const uint8_t* po = packed + (size_t)o * k_bytes;
        const uint16_t* so = scales + (size_t)o * n_groups;
        const uint16_t* zo = zeros + (size_t)o * n_groups;
        for (int m = 0; m < M; ++m) {
            const float* xm = x + (size_t)m * K;
            __m512 acc = _mm512_setzero_ps();
            for (int g = 0; g < n_groups; ++g) {
                __m512 d = _mm512_setzero_ps();
                __m512 sx = _mm512_setzero_ps();
                for (int sb = 0; sb < sub_per_group; ++sb) {
                    int bidx = g * sub_per_group + sb;
                    const float* xs = xm + (size_t)bidx * 32;
                    __m512 vx0 = _mm512_loadu_ps(xs);
                    __m512 vx1 = _mm512_loadu_ps(xs + 16);
                    __m128i b = _mm_loadu_si128((const __m128i*)(po + bidx * 16));
                    sx = _mm512_add_ps(sx, _mm512_add_ps(vx0, vx1));
                    d = _mm512_fmadd_ps(vx0, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(b, mask_0f))), d);
                    d = _mm512_fmadd_ps(vx1, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(b, 4), mask_0f))), d);
                }
                acc = _mm512_fmadd_ps(sx, _mm512_set1_ps(fp16_to_f32(zo[g])), acc);
                acc = _mm512_fmadd_ps(d, _mm512_set1_ps(fp16_to_f32(so[g])), acc);
            }
            y[(size_t)m * S + s] = _mm512_reduce_add_ps(acc);
        }
    }
#else
    #pragma omp parallel for num_threads(n_threads) schedule(static) if (S >= 128)
    for (int s = 0; s < S; ++s) {
        int64_t o = row_ids[s];
        const uint8_t* po = packed + (size_t)o * k_bytes;
        const uint16_t* so = scales + (size_t)o * n_groups;
        const uint16_t* zo = zeros + (size_t)o * n_groups;
        for (int m = 0; m < M; ++m) {
            const float* xm = x + (size_t)m * K;
            float acc = 0.0f;
            for (int g = 0; g < n_groups; ++g) {
                float d = 0.0f, sx = 0.0f;
                for (int sb = 0; sb < sub_per_group; ++sb) {
                    int bidx = g * sub_per_group + sb;
                    const uint8_t* pb = po + bidx * 16;
                    const float* xs = xm + (size_t)bidx * 32;
                    for (int j = 0; j < 16; ++j) {
                        sx += xs[j] + xs[j + 16];
                        d += xs[j] * (float)(pb[j] & 0x0F) + xs[j + 16] * (float)((pb[j] >> 4) & 0x0F);
                    }
                }
                acc += d * fp16_to_f32(so[g]) + sx * fp16_to_f32(zo[g]);
            }
            y[(size_t)m * S + s] = acc;
        }
    }
#endif
}

}  // extern "C"
