#pragma once
// Konfiguracija OpenMP izvršavanja (docs/openmp/dizajn.md): broj niti i
// raspoređivanje. Paralelne petlje koriste schedule(runtime), pa se
// raspoređivanje bira pri pokretanju (omp-bench), bez novog kompajliranja.

#include <cstddef>
#include <string_view>
#include <vector>

namespace ann
{
    enum class Schedule
    {
        Static,
        Dynamic,
        Guided
    };

    struct OmpConfig
    {
        int threads = 0;                     // 0: podrazumijevano (OMP_NUM_THREADS ili broj procesora)
        Schedule schedule = Schedule::Static;
        int chunk = 0;                       // 0: podrazumijevana veličina komada za dato raspoređivanje
        int blocks_per_thread = 4;           // pretraga po blokovima upita (u8avx2bq): broj blokova = ovo x niti
    };

    // "raspored[:komad][/blokova_po_niti]", npr. "dynamic", "guided:64",
    // "static:2/16", "dynamic/8". Broj niti ostaje 0. Komad i broj blokova
    // moraju biti >= 1; inače (i za nepoznato raspoređivanje) std::invalid_argument.
    OmpConfig parse_omp_spec(std::string_view spec);

    // Šta je jedna nit uradila u glavnoj petlji pretrage (IvfFlatU8::search_omp
    // sa praćenjem). Koristi se samo za objašnjenje raspoređivanja.
    struct ThreadWork
    {
        std::size_t units = 0;   // iteracija petlje koje je nit uzela: upit, blok upita ili lista
        std::size_t units_e = 0; // od toga završenih na E-jezgru
        double end_s = 0.0;      // kraj zadnje iteracije, u sekundama od ulaska u petlju (0: nit nije radila)
    };

    // true ako nit upravo radi na E-jezgru: logički procesor niže klase
    // efikasnosti od najjače (Windows, hibridni procesor). Inače false.
    bool on_efficiency_core();

    // "static" | "dynamic" | "guided"; inače std::invalid_argument.
    Schedule parse_schedule(std::string_view name);
    const char* schedule_name(Schedule s);

    // Postavlja broj niti (ako je threads > 0; ima prednost nad OMP_NUM_THREADS)
    // i raspoređivanje za petlje sa schedule(runtime).
    void apply_omp(const OmpConfig& c);

    // "1,2,4" ili "1-16" (može i kombinovano: "1-4,8,16"). Prazno, 0 ili
    // negativno baca std::invalid_argument.
    std::vector<int> parse_thread_list(std::string_view s);
}
