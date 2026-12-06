// Testovi OpenMP verzija (docs/openmp/). Isti stil kao test_seq.cpp: svaka
// provjera ispisuje [ OK ] ili [FAIL], a program vraća 1 ako je ijedna pala.
// Glavna provjera svuda: paralelna verzija daje ISTI rezultat kao sekvencijalna.

#include "omp_config.hpp"

#include <cstdio>
#include <cstdlib>
#include <omp.h>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
    int failures = 0;

    void expect(bool condition, const char* what)
    {
        std::printf("  [%s] %s\n", condition ? " OK " : "FAIL", what);
        if (!condition)
            ++failures;
    }

    template <typename F>
    bool throws(F f)
    {
        try
        {
            f();
        }
        catch (const std::invalid_argument&)
        {
            return true;
        }
        return false;
    }

    void test_omp_config()
    {
        std::puts("OpenMP: konfiguracija (raspoređivanje, lista niti, broj niti)");
        expect(ann::parse_schedule("dynamic") == ann::Schedule::Dynamic &&
                   ann::parse_schedule("static") == ann::Schedule::Static &&
                   ann::parse_schedule("guided") == ann::Schedule::Guided,
               "parse_schedule prepoznaje static, dynamic, guided");
        expect(throws([] { ann::parse_schedule("nepostoji"); }), "nepoznato raspoređivanje baca izuzetak");
        expect(std::string(ann::schedule_name(ann::Schedule::Guided)) == "guided", "schedule_name");
        expect(ann::parse_thread_list("1-4") == std::vector<int>{ 1, 2, 3, 4 }, "lista niti \"1-4\"");
        expect(ann::parse_thread_list("1,2,8") == std::vector<int>{ 1, 2, 8 }, "lista niti \"1,2,8\"");
        expect(ann::parse_thread_list("1-2,8") == std::vector<int>{ 1, 2, 8 }, "lista niti \"1-2,8\"");
        expect(throws([] { ann::parse_thread_list("0"); }) && throws([] { ann::parse_thread_list(""); }) &&
                   throws([] { ann::parse_thread_list("4-2"); }),
               "lista niti: 0, prazno i obrnut opseg bacaju izuzetak");

        // OMP_NUM_THREADS u okruženju ne smije nadjačati izričit broj niti.
#ifdef _WIN32
        _putenv("OMP_NUM_THREADS=2");
#else
        setenv("OMP_NUM_THREADS", "2", 1);
#endif
        ann::apply_omp({ 3, ann::Schedule::Static, 0 });
        expect(omp_get_max_threads() == 3, "apply_omp(threads = 3) ima prednost nad OMP_NUM_THREADS");
        ann::apply_omp({ 0, ann::Schedule::Dynamic, 4 });
        omp_sched_t kind;
        int chunk = 0;
        omp_get_schedule(&kind, &chunk);
        expect(omp_get_max_threads() == 3 && kind == omp_sched_dynamic && chunk == 4,
               "threads = 0 ne mijenja broj niti; raspoređivanje dynamic, komad 4");
    }
}

int main()
{
    test_omp_config();
    std::printf("\n%s (%d gresaka)\n", failures == 0 ? "SVI TESTOVI PROSLI" : "NEKI TESTOVI NISU PROSLI", failures);
    return failures == 0 ? 0 : 1;
}
