// Nut 8d: Fused AVX-512 Weight-Only Per-Channel INT8 x FP32 Linear Kernel for 4-Core CPU.
// Zero activation quantization error (SwiGLU-safe!) + 4x smaller weight RAM + zero temp weight alloc on decode!
#include <immintrin.h>
#include <omp.h>
#include <cstdint>
#include <cstring>

extern "C" {

// Fused M=1..4 AVX-512 GEMV: y[m, o] = sum_k x[m, k] * (float(qw[o, k]) * scale[o]) + bias[o]
// Requires K % 16 == 0 (true for all BrowserNet-150M hidden dims: 192, 576, 1536!).
void w8_pc_gemv_avx512(
    const float* __restrict__ x,      // [M, K]
    const int8_t* __restrict__ qw,    // [O, K]
    const float* __restrict__ scale,  // [O]
    const float* __restrict__ bias,   // [O] or nullptr
    float* __restrict__ y,            // [M, O]
    int M, int O, int K, int n_threads
) {
#if defined(__AVX512F__) && defined(__AVX512BW__)
    if (M == 1) {
        // Unroll 4 output rows x 2 K-vectors (32 elements/iter) to saturate both AVX-512 FMA ports!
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

// Fast 4x-unrolled AVX-512 in-place dequant into a pre-allocated reusable L2/L3 scratch buffer
void w8_pc_dequant_avx512(
    const int8_t* __restrict__ qw,    // [O, K]
    const float* __restrict__ scale,  // [O]
    float* __restrict__ out,          // [O, K]
    int O, int K, int n_threads
) {
#if defined(__AVX512F__) && defined(__AVX512BW__)
    #pragma omp parallel for num_threads(n_threads) schedule(static)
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
    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int o = 0; o < O; ++o) {
        const int8_t* wo = qw + (size_t)o * K;
        float* yo = out + (size_t)o * K;
        float sc = scale[o];
        for (int k = 0; k < K; ++k) yo[k] = (float)wo[k] * sc;
    }
#endif
}

}  // extern "C"
