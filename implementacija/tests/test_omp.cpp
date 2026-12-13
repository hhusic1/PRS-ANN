// Testovi OpenMP verzija (docs/openmp/). Isti stil kao test_seq.cpp: svaka
// provjera ispisuje [ OK ] ili [FAIL], a program vraća 1 ako je ijedna pala.
// Glavna provjera svuda: paralelna verzija daje ISTI rezultat kao sekvencijalna.

#include "ivf_omp.hpp"
#include "ivf_u8.hpp"
#include "kmeans_omp.hpp"
#include "omp_commands.hpp"
#include "omp_config.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <omp.h>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <process.h>
#else
#include <sys/wait.h>
#endif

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

    // Cijeli brojevi 0..255, kao SIFT (kopija iz test_seq.cpp).
    ann::FloatMatrix random_matrix(std::size_t n, std::size_t d, std::uint64_t seed)
    {
        ann::FloatMatrix m;
        m.n = n;
        m.d = d;
        m.values = simd::AlignedFloats(n * d);
        for (std::size_t i = 0; i < n * d; ++i)
        {
            seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
            m.values.data()[i] = static_cast<float>((seed >> 40) % 256);
        }
        return m;
    }

    // Skup sa mnogo duplikata (kao test_kmeans_empty_clusters u test_seq.cpp):
    // pravi prazne klastere, koje k-means mora premjestiti isto kao sekvencijalno.
    ann::FloatMatrix duplicates_matrix()
    {
        constexpr std::size_t n = 110, d = 8;
        ann::FloatMatrix m;
        m.n = n;
        m.d = d;
        m.values = simd::AlignedFloats(n * d);
        std::memset(m.values.data(), 0, n * d * sizeof(float));
        for (std::size_t i = 90; i < n; ++i)
            for (std::size_t j = 0; j < d; ++j)
                m.values.data()[i * d + j] = static_cast<float>((i - 89) * 10 + j);
        return m;
    }

    const ann::KMeansLayout all_layouts[] = { ann::KMeansLayout::Padded, ann::KMeansLayout::Unpadded,
                                              ann::KMeansLayout::SharedCounters,
                                              ann::KMeansLayout::SharedCountersPadded };

    bool same_kmeans(const ann::KMeansResult& a, const ann::KMeansResult& b)
    {
        bool objective_close = a.objective.size() == b.objective.size();
        for (std::size_t i = 0; objective_close && i < a.objective.size(); ++i)
            objective_close = std::fabs(a.objective[i] - b.objective[i]) <=
                              1e-12 * std::max(1.0, std::fabs(b.objective[i]));
        return a.centroids.n == b.centroids.n && a.centroids.d == b.centroids.d &&
               std::memcmp(a.centroids.values.data(), b.centroids.values.data(),
                           a.centroids.n * a.centroids.d * sizeof(float)) == 0 &&
               a.relocated == b.relocated && a.final_sizes == b.final_sizes && objective_close;
    }

    // Paralelni k-means: centroidi bit-identični sekvencijalnim za svaki broj
    // niti (i kad n nije djeljivo brojem niti), oba raspoređivanja i sva
    // četiri rasporeda lokalnih suma; prazni klasteri se premještaju isto.
    void test_kmeans_omp_identical()
    {
        std::puts("OpenMP k-means: isto kao sekvencijalni (centroidi bit-identicni)");
        struct Case
        {
            const char* name;
            ann::FloatMatrix data;
            ann::KMeansParams params;
        };
        Case cases[2];
        cases[0].name = "slucajni podaci, n = 1001";
        cases[0].data = random_matrix(1001, 16, 5);
        cases[0].params.nlist = 20;
        cases[0].params.iterations = 6;
        cases[1].name = "duplikati (prazni klasteri)";
        cases[1].data = duplicates_matrix();
        cases[1].params.nlist = 15;
        cases[1].params.iterations = 10;
        for (const Case& c : cases)
        {
            const ann::KMeansResult ref = ann::kmeans_train_seq(c.data, c.params);
            bool same = true;
            for (const int threads : { 1, 2, 3, 8 })
                for (const ann::Schedule s : { ann::Schedule::Static, ann::Schedule::Dynamic })
                    for (const ann::KMeansLayout layout : all_layouts)
                        same = same && same_kmeans(ann::kmeans_train_omp(c.data, c.params, { threads, s, 0 }, layout), ref);
            expect(same, (std::string(c.name) + ": niti 1/2/3/8 x static/dynamic x 4 rasporeda").c_str());
        }
        std::size_t relocated = 0;
        for (const std::size_t r : ann::kmeans_train_seq(cases[1].data, cases[1].params).relocated)
            relocated += r;
        expect(relocated > 0, "test sa duplikatima zaista pravi prazne klastere");
    }

    void test_kmeans_omp_deterministic()
    {
        std::puts("OpenMP k-means: ponovljivost i imena rasporeda");
        const ann::FloatMatrix data = random_matrix(777, 8, 9);
        ann::KMeansParams p;
        p.nlist = 12;
        p.iterations = 5;
        const ann::KMeansResult a = ann::kmeans_train_omp(data, p, { 4, ann::Schedule::Dynamic, 0 });
        const ann::KMeansResult b = ann::kmeans_train_omp(data, p, { 4, ann::Schedule::Dynamic, 0 });
        expect(same_kmeans(a, b) && a.objective == b.objective, "dva poziva sa istom konfiguracijom daju isto");
        expect(ann::parse_layout("shared-padded") == ann::KMeansLayout::SharedCountersPadded &&
                   ann::parse_layout("padded") == ann::KMeansLayout::Padded &&
                   std::string(ann::layout_name(ann::KMeansLayout::Unpadded)) == "unpadded",
               "parse_layout / layout_name");
        expect(throws([] { ann::parse_layout("nepostoji"); }), "nepoznat raspored baca izuzetak");
    }

#ifdef _WIN32
    // Ako tim neke iteracije ima manje niti od omp_get_max_threads() (OMP_DYNAMIC
    // i manja maska procesa; na Linuxu i opterećenje), lokalne sume niti koje ne
    // uđu u region ne smiju ostati iz prethodne iteracije. Udaljenost na kraju
    // prve dodjele suzi masku procesa na jedno jezgro, pa dalje iteracije dobiju
    // tim od jedne niti (libgomp na Windowsu tada broji jezgra iz maske).
    std::atomic<std::size_t> shrink_calls{ 0 };
    std::size_t shrink_at = 0;

    float l2_then_shrink_mask(const float* a, const float* b, std::size_t d)
    {
        if (shrink_calls.fetch_add(1) + 1 == shrink_at)
            SetProcessAffinityMask(GetCurrentProcess(), 1);
        return ann::l2_scalar(a, b, d);
    }

    void test_kmeans_omp_team_shrinks()
    {
        std::puts("OpenMP k-means: tim se smanji izmedju iteracija (OMP_DYNAMIC, manja maska procesa)");
        DWORD_PTR process_mask = 0, system_mask = 0;
        GetProcessAffinityMask(GetCurrentProcess(), &process_mask, &system_mask);
        if (omp_get_num_procs() < 4)
        {
            std::puts("  (preskoceno: proces ima manje od 4 procesora)");
            return;
        }
        const ann::FloatMatrix data = random_matrix(1001, 16, 5);
        ann::KMeansParams p;
        p.nlist = 20;
        p.iterations = 4;
        const ann::KMeansResult ref = ann::kmeans_train_seq(data, p);
        p.dist = l2_then_shrink_mask;
        bool same = true;
        for (const ann::KMeansLayout layout : all_layouts)
        {
            shrink_calls = 0;
            shrink_at = data.n * p.nlist; // zadnja udaljenost prve dodjele
            omp_set_dynamic(1);
            const ann::KMeansResult r = ann::kmeans_train_omp(data, p, { 4, ann::Schedule::Static, 0 }, layout);
            omp_set_dynamic(0);
            SetProcessAffinityMask(GetCurrentProcess(), process_mask);
            same = same && same_kmeans(r, ref);
        }
        expect(same, "4 niti, pa tim od 1 niti od druge iteracije: centroidi i dalje bit-identicni (4 rasporeda)");
    }
#endif

    bool same_lists(const ann::IvfLists& a, const ann::IvfLists& b)
    {
        return a.n == b.n && a.offset == b.offset && a.list_ids == b.list_ids &&
               a.list_data.size() == b.list_data.size() &&
               std::memcmp(a.list_data.data(), b.list_data.data(), a.list_data.size() * sizeof(float)) == 0;
    }

    // Paralelno punjenje listi: uz iste centroide offset, ID-evi i vektori su
    // bit-identični sekvencijalnim (n = 1003 nije djeljivo brojem niti).
    void test_ivf_omp_add_identical()
    {
        std::puts("IvfFlatOmp: add i train isto kao sekvencijalno");
        const ann::FloatMatrix base = random_matrix(1003, 8, 31);
        ann::KMeansParams km;
        km.iterations = 5;
        ann::IvfFlatSeq seq(ann::l2_scalar, km);
        seq.train(base, 10);
        seq.add(base);
        bool same = true;
        for (const int threads : { 1, 2, 3, 8 })
            for (const ann::Schedule s : { ann::Schedule::Static, ann::Schedule::Dynamic })
            {
                ann::IvfFlatOmp omp(ann::l2_scalar, km, { threads, s, 0 });
                omp.set_centroids(seq.lists().centroids);
                omp.add(base);
                same = same && same_lists(omp.lists(), seq.lists());
            }
        expect(same, "add: offset, ID-evi i vektori identicni (niti 1/2/3/8, static/dynamic)");

        ann::IvfFlatOmp trained(ann::l2_scalar, km, { 4, ann::Schedule::Dynamic, 0 });
        trained.train(base, 10);
        const ann::FloatMatrix& a = trained.lists().centroids;
        const ann::FloatMatrix& b = seq.lists().centroids;
        expect(a.n == b.n && std::memcmp(a.values.data(), b.values.data(), a.n * a.d * sizeof(float)) == 0,
               "train: centroidi bit-identicni sekvencijalnim");
        trained.add(base);
        expect(same_lists(trained.lists(), seq.lists()), "train + add: cijeli indeks identican");
    }

    const ann::Schedule all_schedules[] = { ann::Schedule::Static, ann::Schedule::Dynamic, ann::Schedule::Guided };

    // (k, nprobe): obično; manje kandidata od k (dopuna -1); nprobe > nlist.
    const std::pair<std::size_t, std::size_t> search_cases[] = { { 10, 3 }, { 100, 1 }, { 10, 1000 } };

    // Paralelna float pretraga po upitima: ID-evi, udaljenosti i broj
    // skeniranih isti kao sekvencijalni za svaki broj niti i raspoređivanje,
    // i za 1 upit sa 8 niti, i kad se broj niti mijenja između poziva.
    void test_ivf_omp_search_identical()
    {
        std::puts("IvfFlatOmp: pretraga isto kao sekvencijalno");
        const ann::FloatMatrix base = random_matrix(600, 32, 21);
        const ann::FloatMatrix queries = random_matrix(40, 32, 22);
        const ann::FloatMatrix one_query = random_matrix(1, 32, 77);
        ann::KMeansParams km;
        km.iterations = 5;
        std::vector<std::pair<const char*, ann::DistFn>> dists = { { "l2_scalar", ann::l2_scalar } };
#if defined(__x86_64__) || defined(__i386__)
        if (ann::cpu_has_avx2_fma())
            dists.push_back({ "l2_avx2_fma4", ann::l2_avx2_fma4 });
#endif
        for (const auto& [name, dist] : dists)
        {
            ann::IvfFlatSeq seq(dist, km);
            seq.train(base, 10);
            seq.add(base);
            ann::IvfFlatOmp omp(dist, km);
            omp.set_centroids(seq.lists().centroids);
            omp.add(base);

            auto same = [&](const ann::FloatMatrix& q, std::size_t k, std::size_t np)
            {
                std::size_t s1 = 0, s2 = 0;
                const ann::SearchResult ref = seq.search(q, k, np, &s1);
                const ann::SearchResult got = omp.search(q, k, np, &s2);
                return got.ids == ref.ids && got.distances == ref.distances && s1 == s2;
            };
            bool ok = true;
            for (const int threads : { 1, 2, 3, 8 })
                for (const ann::Schedule s : all_schedules)
                    for (const auto& [k, np] : search_cases)
                    {
                        omp.set_omp({ threads, s, 0 });
                        ok = ok && same(queries, k, np);
                    }
            expect(ok, (std::string(name) + ": niti 1/2/3/8 x static/dynamic/guided x 3 slucaja").c_str());

            omp.set_omp({ 8, ann::Schedule::Dynamic, 0 });
            expect(same(one_query, 10, 3), (std::string(name) + ": 1 upit sa 8 niti").c_str());

            bool repeated = true;
            for (const int threads : { 8, 2, 8 })
            {
                omp.set_omp({ threads, ann::Schedule::Static, 0 });
                repeated = repeated && same(queries, 10, 3);
            }
            expect(repeated, (std::string(name) + ": uzastopno 8, 2, 8 niti na istom objektu").c_str());
        }
    }

    // uint8 OpenMP pretraga: za svaku varijantu i obje strategije isto kao
    // sekvencijalna uint8 pretraga; i za 1 upit, i za indeks sa praznom listom
    // kad niti ima više nego listi (strategija po listama).
    void test_ivf_u8_omp_identical()
    {
        std::puts("IvfFlatU8: OpenMP pretraga isto kao sekvencijalna");
        const ann::FloatMatrix base = random_matrix(600, 32, 21);
        const ann::FloatMatrix queries = random_matrix(40, 32, 22);
        const ann::FloatMatrix one_query = random_matrix(1, 32, 77);
        ann::KMeansParams km;
        km.iterations = 5;
        ann::IvfFlatSeq index(ann::l2_scalar, km);
        index.train(base, 10);
        index.add(base);

        // Indeks sa 4 liste, od kojih je jedna prazna: četvrti centroid je
        // daleko od svih vektora (vrijednosti su 0..255).
        const ann::FloatMatrix small_base = random_matrix(60, 32, 5);
        ann::FloatMatrix cents;
        cents.n = 4;
        cents.d = 32;
        cents.values = simd::AlignedFloats(4 * 32);
        for (std::size_t c = 0; c < 3; ++c)
            std::memcpy(cents.values.data() + c * 32, small_base.row(c), 32 * sizeof(float));
        for (std::size_t j = 0; j < 32; ++j)
            cents.values.data()[3 * 32 + j] = 5000.0f;
        ann::IvfFlatSeq with_empty(ann::l2_scalar, km);
        with_empty.set_centroids(cents);
        with_empty.add(small_base);
        const bool has_empty = with_empty.lists().list_size(3) == 0;

        for (const ann::U8DistanceVariant& v : ann::u8_distance_variants())
        {
            if (v.needs_avx2 && !ann::cpu_has_avx2_fma())
                continue;
            const ann::IvfFlatU8 u8 = ann::make_ivf_u8(index.lists(), v);
            auto same = [&](const ann::IvfFlatU8& idx, const ann::FloatMatrix& q, std::size_t k, std::size_t np,
                            const ann::OmpConfig& c, ann::U8GroupStrategy st)
            {
                std::size_t s1 = 0, s2 = 0;
                const ann::SearchResult ref = idx.search(q, k, np, &s1);
                const ann::SearchResult got = idx.search_omp(q, k, np, c, st, &s2);
                return got.ids == ref.ids && got.distances == ref.distances && s1 == s2;
            };
            bool ok = true;
            for (const ann::U8GroupStrategy st : { ann::U8GroupStrategy::QueryBlocks, ann::U8GroupStrategy::Lists })
                for (const int threads : { 1, 2, 3, 8 })
                    for (const ann::Schedule s : all_schedules)
                        for (const auto& [k, np] : search_cases)
                            ok = ok && same(u8, queries, k, np, { threads, s, 0 }, st);
            expect(ok, (std::string(v.name) + ": 2 strategije x niti 1/2/3/8 x 3 rasporedjivanja x 3 slucaja").c_str());

            const ann::IvfFlatU8 u8_empty = ann::make_ivf_u8(with_empty.lists(), v);
            bool edge = has_empty;
            for (const ann::U8GroupStrategy st : { ann::U8GroupStrategy::QueryBlocks, ann::U8GroupStrategy::Lists })
            {
                edge = edge && same(u8, one_query, 10, 3, { 8, ann::Schedule::Dynamic, 0 }, st);
                edge = edge && same(u8_empty, queries, 10, 4, { 8, ann::Schedule::Static, 0 }, st);
            }
            expect(edge, (std::string(v.name) + ": 1 upit sa 8 niti; prazna lista i 8 niti na 4 liste").c_str());

            // Veličina komada i broj blokova po niti (samo QueryBlocks ih koristi):
            // 1 blok po niti, 3 i 64 (više blokova nego upita: blok od 1 upita).
            bool sizes = true;
            for (const ann::U8GroupStrategy st : { ann::U8GroupStrategy::QueryBlocks, ann::U8GroupStrategy::Lists })
                for (const ann::OmpConfig& c : { ann::OmpConfig{ 8, ann::Schedule::Dynamic, 64, 4 },
                                                 ann::OmpConfig{ 3, ann::Schedule::Guided, 2, 4 },
                                                 ann::OmpConfig{ 4, ann::Schedule::Dynamic, 0, 1 },
                                                 ann::OmpConfig{ 4, ann::Schedule::Static, 1, 3 },
                                                 ann::OmpConfig{ 8, ann::Schedule::Dynamic, 1, 64 } })
                    sizes = sizes && same(u8, queries, 10, 3, c, st);
            expect(sizes, (std::string(v.name) + ": komad 64/2/1 i 1, 3, 64 bloka po niti").c_str());

            // Praćenje niti: jedan zapis po niti, ukupno onoliko jedinica posla
            // koliko petlja ima iteracija (upiti, blokovi ili liste), isti rezultat.
            auto traced = [&](const ann::OmpConfig& c, ann::U8GroupStrategy st, std::size_t iterations)
            {
                std::vector<ann::ThreadWork> work;
                const ann::SearchResult ref = u8.search(queries, 10, 3);
                const ann::SearchResult got = u8.search_omp(queries, 10, 3, c, st, nullptr, &work);
                std::size_t units = 0;
                bool sane = work.size() == static_cast<std::size_t>(c.threads);
                for (const ann::ThreadWork& w : work)
                {
                    units += w.units;
                    sane = sane && w.units_e <= w.units && w.end_s >= 0.0 && (w.units > 0) == (w.end_s > 0.0);
                }
                return sane && units == iterations && got.ids == ref.ids && got.distances == ref.distances;
            };
            // 40 upita, 10 listi; blokovi: 4 niti x 2 bloka = 8 blokova po 5 upita.
            const bool grouped = v.batch != nullptr && v.group_queries;
            bool trace_ok = traced({ 4, ann::Schedule::Dynamic, 0, 2 }, ann::U8GroupStrategy::QueryBlocks, grouped ? 8 : 40) &&
                            traced({ 4, ann::Schedule::Dynamic, 0 }, ann::U8GroupStrategy::Lists, grouped ? 10 : 40);
            // Komad veći od petlje: sav posao uzme jedna nit, ostale ne rade ništa.
            std::vector<ann::ThreadWork> one;
            u8.search_omp(queries, 10, 3, { 4, ann::Schedule::Dynamic, 64 }, ann::U8GroupStrategy::Lists, nullptr, &one);
            trace_ok = trace_ok && std::count_if(one.begin(), one.end(), [](const ann::ThreadWork& w) { return w.units > 0; }) == 1;
            expect(trace_ok, (std::string(v.name) + ": pracenje niti (jedinice posla po niti, komad 64 = jedna nit)").c_str());
        }
    }

    void test_imbalance_factor()
    {
        std::puts("imbalance faktor listi");
        auto lists_with = [](std::vector<std::size_t> offset)
        {
            ann::IvfLists l;
            l.centroids.n = offset.size() - 1;
            l.centroids.d = 1;
            l.n = offset.back();
            l.offset = std::move(offset);
            return l;
        };
        expect(std::fabs(ann::imbalance_factor(lists_with({ 0, 25, 50, 75, 100 })) - 1.0) < 1e-12,
               "4 liste po 25 vektora: 1,0");
        expect(std::fabs(ann::imbalance_factor(lists_with({ 0, 4, 4, 4, 4 })) - 4.0) < 1e-12,
               "svi vektori u jednoj od 4 liste: 4,0");
        expect(throws([&] { ann::imbalance_factor(lists_with({ 0, 0, 0 })); }), "prazan indeks baca izuzetak");
    }

    constexpr const char* child_flag = "--dijete-omp-num-threads";

    // Novi proces (ovaj program sa child_flag): mora početi sa 2 niti iz
    // OMP_NUM_THREADS, a apply_omp sa threads = 3 mora dati tim od 3 niti.
    int child_omp_num_threads()
    {
        const int at_start = omp_get_max_threads();
        ann::apply_omp({ 3, ann::Schedule::Static, 0 });
        int team = 0;
#pragma omp parallel
        {
#pragma omp single
            team = omp_get_num_threads();
        }
        std::printf("    novi proces: na pocetku %d niti, poslije apply_omp(3): max %d, tim %d\n", at_start,
                    omp_get_max_threads(), team);
        return at_start == 2 && omp_get_max_threads() == 3 && team == 3 ? 0 : 1;
    }

    int run_child_with_omp_num_threads_2(const char* self)
    {
#ifdef _WIN32
        _putenv("OMP_NUM_THREADS=2");
        const std::string quoted = "\"" + std::string(self) + "\""; // argv[0] djeteta, i kad putanja ima razmake
        const intptr_t code = _spawnl(_P_WAIT, self, quoted.c_str(), child_flag, nullptr);
        _putenv("OMP_NUM_THREADS=");
        return static_cast<int>(code);
#else
        setenv("OMP_NUM_THREADS", "2", 1);
        const int code = std::system(("\"" + std::string(self) + "\" " + child_flag).c_str());
        unsetenv("OMP_NUM_THREADS");
        return code != -1 && WIFEXITED(code) ? WEXITSTATUS(code) : -1;
#endif
    }

    void test_omp_config(const char* self)
    {
        std::puts("OpenMP: konfiguracija (raspoređivanje, lista niti, broj niti)");
        expect(ann::parse_schedule("dynamic") == ann::Schedule::Dynamic &&
                   ann::parse_schedule("static") == ann::Schedule::Static &&
                   ann::parse_schedule("guided") == ann::Schedule::Guided,
               "parse_schedule prepoznaje static, dynamic, guided");
        expect(throws([] { ann::parse_schedule("nepostoji"); }), "nepoznato raspoređivanje baca izuzetak");
        expect(std::string(ann::schedule_name(ann::Schedule::Guided)) == "guided", "schedule_name");
        {
            const ann::OmpConfig a = ann::parse_omp_spec("dynamic");
            const ann::OmpConfig b = ann::parse_omp_spec("guided:64");
            const ann::OmpConfig c = ann::parse_omp_spec("static:2/16");
            const ann::OmpConfig d = ann::parse_omp_spec("dynamic/8");
            expect(a.schedule == ann::Schedule::Dynamic && a.chunk == 0 && a.blocks_per_thread == 4 && a.threads == 0 &&
                       b.schedule == ann::Schedule::Guided && b.chunk == 64 && b.blocks_per_thread == 4 &&
                       c.schedule == ann::Schedule::Static && c.chunk == 2 && c.blocks_per_thread == 16 &&
                       d.schedule == ann::Schedule::Dynamic && d.chunk == 0 && d.blocks_per_thread == 8,
                   "parse_omp_spec: dynamic, guided:64, static:2/16, dynamic/8");
            bool all_throw = true;
            for (const char* bad : { "dynamic:0", "dynamic:", "dynamic/0", "dynamic/", "x:4", "dynamic:4x", "dynamic:-1", "/4" })
                all_throw = all_throw && throws([bad] { ann::parse_omp_spec(bad); });
            expect(all_throw, "parse_omp_spec: komad/blokovi 0, prazno, negativno, smece i nepoznato bacaju izuzetak");
        }
        expect(ann::parse_thread_list("1-4") == std::vector<int>{ 1, 2, 3, 4 }, "lista niti \"1-4\"");
        expect(ann::parse_thread_list("1,2,8") == std::vector<int>{ 1, 2, 8 }, "lista niti \"1,2,8\"");
        expect(ann::parse_thread_list("1-2,8") == std::vector<int>{ 1, 2, 8 }, "lista niti \"1-2,8\"");
        expect(throws([] { ann::parse_thread_list("0"); }) && throws([] { ann::parse_thread_list(""); }) &&
                   throws([] { ann::parse_thread_list("4-2"); }),
               "lista niti: 0, prazno i obrnut opseg bacaju izuzetak");

        // OMP_NUM_THREADS u okruženju ne smije nadjačati izričit broj niti. libgomp
        // čita okruženje samo pri pokretanju programa, pa se to provjerava u novom
        // procesu (isti program, sa OMP_NUM_THREADS=2 u okruženju).
        expect(run_child_with_omp_num_threads_2(self) == 0,
               "novi proces sa OMP_NUM_THREADS=2: pocinje sa 2 niti, apply_omp(threads = 3) daje tim od 3");
        ann::apply_omp({ 3, ann::Schedule::Static, 0 });
        ann::apply_omp({ 0, ann::Schedule::Dynamic, 4 });
        omp_sched_t kind;
        int chunk = 0;
        omp_get_schedule(&kind, &chunk);
        expect(omp_get_max_threads() == 3 && kind == omp_sched_dynamic && chunk == 4,
               "threads = 0 ne mijenja broj niti; raspoređivanje dynamic, komad 4");

        // mem-bench: dynamic sa velikim komadima. Kod static svaka nit dobije isti
        // dio bafera, pa na hibridnom procesoru najsporija (E) nit određuje vrijeme
        // i dodavanje E-jezgara može smanjiti izmjerenu propusnost.
        const ann::OmpConfig mem = ann::cli::mem_bench_config(6);
        expect(mem.threads == 6 && mem.schedule == ann::Schedule::Dynamic && mem.chunk >= 4096,
               "mem-bench: dynamic raspoređivanje sa velikim komadima (>= 4096 elemenata)");
    }
}

int main(int argc, char** argv)
{
    if (argc > 1 && std::string(argv[1]) == child_flag)
        return child_omp_num_threads();
    test_omp_config(argv[0]);
    test_kmeans_omp_identical();
    test_kmeans_omp_deterministic();
#ifdef _WIN32
    test_kmeans_omp_team_shrinks();
#endif
    test_ivf_omp_add_identical();
    test_imbalance_factor();
    test_ivf_omp_search_identical();
    test_ivf_u8_omp_identical();
    std::printf("\n%s (%d gresaka)\n", failures == 0 ? "SVI TESTOVI PROSLI" : "NEKI TESTOVI NISU PROSLI", failures);
    return failures == 0 ? 0 : 1;
}
