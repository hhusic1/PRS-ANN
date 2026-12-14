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
#include "omp_config.hpp"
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

    // Blok-jezgro (docs/vtune/izvjestaj.md, sekcija 8b): udaljenosti jednog
    // upita do `count` uzastopnih vektora liste, upisane u out[0..count).
    // Upit je unaprijed proširen u int16 (jednom po upitu, ne u svakom koraku),
    // a AVX2 verzija obrađuje 4 vektora odjednom sa zajedničkim horizontalnim
    // zbirom. Jedan poziv po listi umjesto jednog po vektoru.
    using U8BatchFn = void (*)(const std::int16_t* q, const std::uint8_t* vectors, std::size_t count,
                               std::size_t d, std::uint32_t* out);

    void l2_u8_batch_scalar(const std::int16_t* q, const std::uint8_t* vectors, std::size_t count, std::size_t d,
                            std::uint32_t* out);
    void l2_u8_batch_avx2(const std::int16_t* q, const std::uint8_t* vectors, std::size_t count, std::size_t d,
                          std::uint32_t* out); // samo x86, AVX2

    struct U8DistanceVariant
    {
        const char* name;            // ime za ivf-bench: "u8", "u8avx2", "u8avx2b", "u8avx2bq"
        U8DistFn fn;                 // udaljenost po vektor (nullptr kod blok varijanti)
        bool needs_avx2;
        U8BatchFn batch = nullptr;   // blok-jezgro (nullptr: poziv po vektoru)
        bool group_queries = false;  // upiti grupisani po listi (lista se učita jednom za sve upite)
    };

    const std::vector<U8DistanceVariant>& u8_distance_variants();
    const U8DistanceVariant* find_u8_distance(std::string_view name);

    // Strategija OpenMP pretrage za varijante sa upitima grupisanim po listi
    // (u8avx2bq), docs/openmp/dizajn.md:
    //  - QueryBlocks: niti dobijaju blokove upita; unutar bloka grupisanje po listama,
    //  - Lists: niti dobijaju liste; svaka nit ima heap po upitu, a na kraju se
    //    heapovi niti spoje (top-k ima strogi poredak, pa je rezultat isti).
    // Za ostale varijante se ne koristi (tamo je pretraga paralelna po upitima).
    enum class U8GroupStrategy
    {
        QueryBlocks,
        Lists
    };

    // Pretvara n floatova u uint8. Vraća false ako neka vrijednost nije cijeli
    // broj u [0, 255] (tada sadržaj dst nije definisan).
    bool to_u8_exact(const float* src, std::size_t n, std::uint8_t* dst);

    class IvfFlatU8
    {
    public:
        // Kopira centroide, offset i ID-eve, a vektore pretvara u uint8.
        // Baca std::invalid_argument ako neka vrijednost nije cijeli broj 0..255.
        IvfFlatU8(const IvfLists& lists, U8DistFn dist);
        // Blok-jezgro; group_queries = true obrađuje listu po listu za sve
        // upite koji je traže (lista se iz RAM-a učita jednom, ostaje u kešu).
        IvfFlatU8(const IvfLists& lists, U8BatchFn batch, bool group_queries);

        // Isto kao IvfFlatSeq::search: iste liste (l2_scalar do centroida),
        // isti top-k. Baca std::invalid_argument ako upit nije cijeli broj 0..255.
        // Redoslijed obilaska se kod group_queries razlikuje, ali top-k ima
        // strogi poredak (udaljenost, pa ID), pa je rezultat identičan.
        SearchResult search(const FloatMatrix& queries, std::size_t k, std::size_t nprobe,
                            std::size_t* scanned = nullptr) const;

        // OpenMP verzija (src/omp/ivf_u8_omp.cpp): isti rezultat kao search.
        // Bez grupisanja paralelno po upitima; sa grupisanjem po strategiji
        // (QueryBlocks pravi omp.blocks_per_thread x niti blokova). trace != nullptr:
        // za svaku nit, šta je uradila u glavnoj petlji (objašnjenje raspoređivanja).
        SearchResult search_omp(const FloatMatrix& queries, std::size_t k, std::size_t nprobe, const OmpConfig& omp,
                                U8GroupStrategy strategy = U8GroupStrategy::QueryBlocks,
                                std::size_t* scanned = nullptr, std::vector<ThreadWork>* trace = nullptr) const;

        std::size_t nlist() const { return _centroids.n; }

    private:
        void init(const IvfLists& lists);

        FloatMatrix _centroids;
        std::vector<std::size_t> _offset;
        std::vector<std::int32_t> _ids;
        std::vector<std::uint8_t> _data; // N × d, liste redom kao u IvfLists
        std::size_t _d = 0;
        std::size_t _max_list = 0;       // najduža lista (veličina bafera udaljenosti)
        U8DistFn _dist = nullptr;
        U8BatchFn _batch = nullptr;
        bool _group = false;
    };

    // Pravi indeks za datu varijantu (poziv po vektoru ili blok-jezgro).
    IvfFlatU8 make_ivf_u8(const IvfLists& lists, const U8DistanceVariant& variant);
}
