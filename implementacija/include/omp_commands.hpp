#pragma once
// Komande za mjerenje OpenMP faze (docs/openmp/) i zajedničko učitavanje
// sačuvanog indeksa (koristi ga i ivf-bench).

#include "dataset.hpp"
#include "ivf_index.hpp"
#include "omp_config.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>

namespace ann::cli
{
    constexpr std::uint64_t index_seed = 20261107;

    // <folder>/<ime>_ivf_nlist<N>_seed20261107.bin (ime skupa = ime foldera).
    std::filesystem::path ivf_index_path(const std::filesystem::path& dir, std::size_t nlist);

    // Ako sačuvani indeks ne postoji, napravi ga SKALARNOM sekvencijalnom
    // verzijom (k-means na learn skupu, punjenje sa base) i sačuva; ispisuje šta je uradio.
    void ensure_ivf_index(const std::filesystem::path& dir, std::size_t nlist, const FloatMatrix& base);

    // Učita sačuvani indeks i provjeri da odgovara nlist-u i bazi (inače std::runtime_error).
    IvfLists load_ivf_index(const std::filesystem::path& dir, std::size_t nlist, const FloatMatrix& base);

    // omp-bench: pretraga sa varijantom udaljenosti za svaki broj niti iz liste.
    int run_omp_bench(const std::filesystem::path& dir, std::size_t nlist, std::size_t nprobe,
                      std::size_t max_queries, int repeats, const std::string& variant, const std::string& threads,
                      const std::string& schedule, bool check);

    // build-bench: paralelni k-means (train) i punjenje listi (add) za svaki broj niti,
    // pa Recall@10 napravljenog indeksa (nprobe 32, prvih 1000 upita, sve niti procesa).
    int run_build_bench(const std::filesystem::path& dir, std::size_t nlist, const std::string& threads,
                        const std::string& schedule, const std::string& layout, int repeats, const std::string& dist,
                        bool save);

    // mem-bench: propusnost paralelnog čitanja bafera od `mb` megabajta.
    int run_mem_bench(std::size_t mb, const std::string& threads, int repeats);

    // Broj niti i raspoređivanje petlje u mem-bench-u.
    OmpConfig mem_bench_config(int threads);
}
