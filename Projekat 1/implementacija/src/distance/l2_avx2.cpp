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

    namespace
    {
        // Kvadrat razlike 16 bajtova vektora i 16 vrijednosti upita (int16),
        // sabran u parove int32 i dodat akumulatoru.
        inline __m256i u8_step(const std::uint8_t* v, __m256i q, __m256i acc)
        {
            const __m256i diff =
                _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(v))), q);
            return _mm256_add_epi32(acc, _mm256_madd_epi16(diff, diff));
        }

        inline std::uint32_t u8_tail(const std::int16_t* q, const std::uint8_t* v, std::size_t from, std::size_t d)
        {
            std::uint32_t sum = 0;
            for (std::size_t i = from; i < d; ++i)
            {
                const int diff = static_cast<int>(v[i]) - static_cast<int>(q[i]);
                sum += static_cast<std::uint32_t>(diff * diff);
            }
            return sum;
        }
    }

    // Blok-jezgro (ivf_u8.hpp, izvještaj sekcija 8b). U odnosu na l2_u8_avx2:
    //  - upit je već int16 (proširuje se jednom po upitu, ne u svakom koraku):
    //    jedan vpmovzxbw (port 5) po 16 elemenata umjesto dva;
    //  - 4 vektora odjednom: učitani dio upita dijele sva četiri, a četiri
    //    nezavisna akumulatora (po jedan za vektor) nemaju međusobnu zavisnost;
    //  - zajednički horizontalni zbir: tri vphaddd daju sva četiri zbira
    //    odjednom, umjesto zasebnog zbira 8 traka za svaki vektor;
    //  - jedan poziv za cijelu listu umjesto poziva po vektoru.
    void l2_u8_batch_avx2(const std::int16_t* q, const std::uint8_t* vectors, std::size_t count, std::size_t d,
                          std::uint32_t* out)
    {
        const std::size_t dv = d - d % 16; // dio koji ide u koracima od 16
        std::size_t j = 0;
        for (; j + 4 <= count; j += 4)
        {
            const std::uint8_t* v0 = vectors + j * d;
            const std::uint8_t* v1 = v0 + d;
            const std::uint8_t* v2 = v1 + d;
            const std::uint8_t* v3 = v2 + d;
            __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
            __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
            for (std::size_t i = 0; i < dv; i += 16)
            {
                const __m256i qq = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + i));
                a0 = u8_step(v0 + i, qq, a0);
                a1 = u8_step(v1 + i, qq, a1);
                a2 = u8_step(v2 + i, qq, a2);
                a3 = u8_step(v3 + i, qq, a3);
            }
            // Po 128-bitnoj polovini: [a0, a1, a2, a3] djelimični zbirovi; zbir polovina = konačni zbirovi.
            const __m256i s = _mm256_hadd_epi32(_mm256_hadd_epi32(a0, a1), _mm256_hadd_epi32(a2, a3));
            __m128i r = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
            if (dv < d)
            {
                const __m128i tail = _mm_setr_epi32(static_cast<int>(u8_tail(q, v0, dv, d)),
                                                    static_cast<int>(u8_tail(q, v1, dv, d)),
                                                    static_cast<int>(u8_tail(q, v2, dv, d)),
                                                    static_cast<int>(u8_tail(q, v3, dv, d)));
                r = _mm_add_epi32(r, tail);
            }
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + j), r);
        }
        for (; j < count; ++j)
        {
            const std::uint8_t* v = vectors + j * d;
            __m256i a = _mm256_setzero_si256();
            for (std::size_t i = 0; i < dv; i += 16)
                a = u8_step(v + i, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + i)), a);
            __m128i s = _mm_add_epi32(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1));
            s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
            s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
            out[j] = static_cast<std::uint32_t>(_mm_cvtsi128_si32(s)) + u8_tail(q, v, dv, d);
        }
    }
}

#endif
