#include "distance.hpp"
#include "ivf_u8.hpp"

// AVX2 + FMA verzije udaljenosti. Kompajliraju se sa -mavx2 -mfma (samo na
// x86, CMakeLists.txt); poziva ih se samo ako cpu_has_avx2_fma() (ivf-bench).
// Obje koriste FMA i razlikuju se SAMO po broju akumulatora:
//  - l2_avx2_fma1: jedan vektorski akumulator. Svaki _mm256_fmadd_ps čeka
//    prethodni, pa je i ovdje lanac zavisnosti (kašnjenje FMA po koraku od 8).
//  - l2_avx2_fma4: četiri akumulatora, četiri lanca paralelno.
// Učitavanja su neporavnata (loadu): redovi baze jesu poravnati na 32 B, ali
// funkcija ne smije to pretpostavljati (npr. testovi sa std::vector).
//
// Tačnost: za SIFT (cijeli brojevi 0..255) su sve međusume tačne u floatu, pa
// je rezultat bit-identičan l2_scalar bez obzira na redoslijed i FMA.

#if defined(__x86_64__) || defined(__i386__)

#include <immintrin.h>

namespace ann
{
    namespace
    {
        // Zbir 8 traka registra (horizontalna suma).
        inline float horizontal_sum(__m256 v)
        {
            __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
            s = _mm_add_ps(s, _mm_movehl_ps(s, s));
            s = _mm_add_ss(s, _mm_movehdup_ps(s));
            return _mm_cvtss_f32(s);
        }

        inline __m256 fma_step(const float* a, const float* b, __m256 acc)
        {
            const __m256 diff = _mm256_sub_ps(_mm256_loadu_ps(a), _mm256_loadu_ps(b));
            return _mm256_fmadd_ps(diff, diff, acc);
        }

        inline float scalar_tail(const float* a, const float* b, std::size_t i, std::size_t d, float sum)
        {
            for (; i < d; ++i)
            {
                const float diff = a[i] - b[i];
                sum += diff * diff;
            }
            return sum;
        }
    }

    float l2_avx2_fma1(const float* a, const float* b, std::size_t d)
    {
        __m256 acc = _mm256_setzero_ps();
        std::size_t i = 0;
        for (; i + 8 <= d; i += 8)
            acc = fma_step(a + i, b + i, acc);
        return scalar_tail(a, b, i, d, horizontal_sum(acc));
    }

    float l2_avx2_fma4(const float* a, const float* b, std::size_t d)
    {
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
        std::size_t i = 0;
        for (; i + 32 <= d; i += 32)
        {
            acc0 = fma_step(a + i, b + i, acc0);
            acc1 = fma_step(a + i + 8, b + i + 8, acc1);
            acc2 = fma_step(a + i + 16, b + i + 16, acc2);
            acc3 = fma_step(a + i + 24, b + i + 24, acc3);
        }
        __m256 acc = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
        for (; i + 8 <= d; i += 8)
            acc = fma_step(a + i, b + i, acc);
        return scalar_tail(a, b, i, d, horizontal_sum(acc));
    }

    namespace
    {
        // Eksperiment razmotavanja: K vektorskih akumulatora, 8 * K elemenata po
        // koraku (K = 8: 64, K = 16: 128, tj. cijeli SIFT vektor u jednom koraku).
        // AVX2 ima 16 ymm registara: sa 16 akumulatora nema mjesta za učitane
        // vrijednosti i razlike, pa kompajler dio akumulatora drži na steku.
        template <std::size_t K>
        float l2_avx2_fma_k(const float* a, const float* b, std::size_t d)
        {
            __m256 acc[K];
            for (std::size_t k = 0; k < K; ++k)
                acc[k] = _mm256_setzero_ps();
            std::size_t i = 0;
            for (; i + 8 * K <= d; i += 8 * K)
            {
#pragma GCC unroll 16
                for (std::size_t k = 0; k < K; ++k)
                    acc[k] = fma_step(a + i + 8 * k, b + i + 8 * k, acc[k]);
            }
            for (std::size_t w = K / 2; w > 0; w /= 2)
                for (std::size_t k = 0; k < w; ++k)
                    acc[k] = _mm256_add_ps(acc[k], acc[k + w]);
            for (; i + 8 <= d; i += 8)
                acc[0] = fma_step(a + i, b + i, acc[0]);
            return scalar_tail(a, b, i, d, horizontal_sum(acc[0]));
        }
    }

    float l2_avx2_fma8(const float* a, const float* b, std::size_t d) { return l2_avx2_fma_k<8>(a, b, d); }
    float l2_avx2_fma16(const float* a, const float* b, std::size_t d) { return l2_avx2_fma_k<16>(a, b, d); }

    // uint8 verzija (ivf_u8.hpp): 16 bajtova se proširi u 16 × int16
    // (vpmovzxbw), razlika je u int16 (-255..255), a vpmaddwd kvadrira i sabere
    // susjedne parove u int32 (najviše 2 · 255² po traci). Četiri akumulatora,
    // 64 elementa po koraku (SIFT d = 128: dva koraka). Sve je cjelobrojno i
    // tačno; po elementu se čita 1 bajt umjesto 4.
    std::uint32_t l2_u8_avx2(const std::uint8_t* a, const std::uint8_t* b, std::size_t d)
    {
        const auto step = [&](std::size_t off, __m256i acc)
        {
            const __m256i va = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + off)));
            const __m256i vb = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + off)));
            const __m256i diff = _mm256_sub_epi16(va, vb);
            return _mm256_add_epi32(acc, _mm256_madd_epi16(diff, diff));
        };
        __m256i acc0 = _mm256_setzero_si256(), acc1 = _mm256_setzero_si256();
        __m256i acc2 = _mm256_setzero_si256(), acc3 = _mm256_setzero_si256();
        std::size_t i = 0;
        for (; i + 64 <= d; i += 64)
        {
            acc0 = step(i, acc0);
            acc1 = step(i + 16, acc1);
            acc2 = step(i + 32, acc2);
            acc3 = step(i + 48, acc3);
        }
        __m256i acc = _mm256_add_epi32(_mm256_add_epi32(acc0, acc1), _mm256_add_epi32(acc2, acc3));
        for (; i + 16 <= d; i += 16)
            acc = step(i, acc);
        // Horizontalni zbir 8 traka int32.
        __m128i s = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
        auto sum = static_cast<std::uint32_t>(_mm_cvtsi128_si32(s));
        for (; i < d; ++i)
        {
            const int diff = static_cast<int>(a[i]) - static_cast<int>(b[i]);
            sum += static_cast<std::uint32_t>(diff * diff);
        }
        return sum;
    }
}

#endif
