#pragma once
// IVF-Flat sa vektorima u uint8: 1 bajt po vrijednosti umjesto 4.
//
// Zašto (docs/vtune/izvjestaj.md, sekcija 8a): VTune za AVX2 pretragu označava
// Back-End Bound, Memory Bound, DRAM Bound, Memory Bandwidth i SQ Full. Uzrok
// je količina podataka: svaki upit čita ~64 MB vektora iz RAM-a, a jedno
// jezgro ne može imati više zahtjeva prema memoriji u toku (SQ Full). SIFT
// vrijednosti su cijeli brojevi 0..255, pa uint8 čuva iste vrijednosti bez
// gubitka, a pretraga čita 4× manje bajtova.
//
// Tačnost: udaljenost se računa cjelobrojno (zbir kvadrata razlika, najviše
// 257 · 255² < 2^24 za d do 257), pa je pretvaranje u float tačno i rezultat
// je identičan float pretrazi (isti ID-evi i udaljenosti).
#include "dataset.hpp"
#include "ivf_index.hpp"
#include "topk.hpp"

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

namespace ann
{
    using U8DistFn = std::uint32_t (*)(const std::uint8_t* a, const std::uint8_t* b, std::size_t d);

    // Kvadrat L2 udaljenosti nad uint8 vektorima (cjelobrojno, tačno).
    std::uint32_t l2_u8_scalar(const std::uint8_t* a, const std::uint8_t* b, std::size_t d);
    std::uint32_t l2_u8_avx2(const std::uint8_t* a, const std::uint8_t* b, std::size_t d); // samo x86, AVX2

    struct U8DistanceVariant
    {
        const char* name;  // ime za ivf-bench: "u8", "u8avx2"
        U8DistFn fn;
        bool needs_avx2;
    };

    const std::vector<U8DistanceVariant>& u8_distance_variants();
    const U8DistanceVariant* find_u8_distance(std::string_view name);

    // Pretvara n floatova u uint8. Vraća false ako neka vrijednost nije cijeli
    // broj u [0, 255] (tada sadržaj dst nije definisan).
    bool to_u8_exact(const float* src, std::size_t n, std::uint8_t* dst);

    class IvfFlatU8
    {
    public:
        // Kopira centroide, offset i ID-eve, a vektore pretvara u uint8.
        // Baca std::invalid_argument ako neka vrijednost nije cijeli broj 0..255.
        IvfFlatU8(const IvfLists& lists, U8DistFn dist);

        // Isto kao IvfFlatSeq::search: iste liste (l2_scalar do centroida),
        // isti top-k. Baca std::invalid_argument ako upit nije cijeli broj 0..255.
        SearchResult search(const FloatMatrix& queries, std::size_t k, std::size_t nprobe,
                            std::size_t* scanned = nullptr) const;

        std::size_t nlist() const { return _centroids.n; }

    private:
        FloatMatrix _centroids;
        std::vector<std::size_t> _offset;
        std::vector<std::int32_t> _ids;
        std::vector<std::uint8_t> _data; // N × d, liste redom kao u IvfLists
        std::size_t _d = 0;
        U8DistFn _dist;
    };
}
