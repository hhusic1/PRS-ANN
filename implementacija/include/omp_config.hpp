#pragma once
// Konfiguracija OpenMP izvršavanja (docs/openmp/dizajn.md): broj niti i
// raspoređivanje. Paralelne petlje koriste schedule(runtime), pa se
// raspoređivanje bira pri pokretanju (omp-bench), bez novog kompajliranja.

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
    };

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
