#include "ivf_u8.hpp"

#include "bench.hpp"

// uint8 udaljenosti i njihov registar (ivf-bench bira po imenu). Skalarna
// verzija se kompajlira bez vektorizacije (-fno-tree-vectorize), kao l2_scalar:
// ona je referenca za cjelobrojnu aritmetiku. AVX2 verzija je u l2_avx2.cpp.

namespace ann
{
    std::uint32_t l2_u8_scalar(const std::uint8_t* a, const std::uint8_t* b, std::size_t d)
    {
        std::uint32_t sum = 0;
        PERF_NO_VECTORIZE
        for (std::size_t i = 0; i < d; ++i)
        {
            const int diff = static_cast<int>(a[i]) - static_cast<int>(b[i]);
            sum += static_cast<std::uint32_t>(diff * diff);
        }
        return sum;
    }

    const std::vector<U8DistanceVariant>& u8_distance_variants()
    {
        static const std::vector<U8DistanceVariant> variants = {
            { "u8", l2_u8_scalar, false },
#if defined(__x86_64__) || defined(__i386__)
            { "u8avx2", l2_u8_avx2, true },
            // sekcija 8b: blok-jezgro (4 vektora odjednom, upit proširen jednom,
            // filtriranje prije heapa) i, kod bq, upiti grupisani po listi
            { "u8avx2b", nullptr, true, l2_u8_batch_avx2, false },
            { "u8avx2bq", nullptr, true, l2_u8_batch_avx2, true },
#endif
        };
        return variants;
    }

    const U8DistanceVariant* find_u8_distance(std::string_view name)
    {
        for (const U8DistanceVariant& v : u8_distance_variants())
            if (name == v.name)
                return &v;
        return nullptr;
    }
}
