// Komande za mjerenje OpenMP faze (docs/openmp/dizajn.md, plan, zadatak 6).
// Svaki red rezultata ima mašinski čitljiv par ("CSV-OMP:", "CSV-BUILD:",
// "CSV-MEM:"), iz kojeg skripte u scripts/openmp/ prave tabele i grafikone.

#include "omp_commands.hpp"

#include "bench.hpp"
#include "distance.hpp"
#include "eval.hpp"
#include "ivf_io.hpp"
#include "ivf_omp.hpp"
#include "ivf_u8.hpp"
#include "kmeans_omp.hpp"
#include "omp_config.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <omp.h>
#include <optional>
#include <stdexcept>
#include <vector>

namespace fs = std::filesystem;

namespace ann::cli
{
    namespace
    {
        std::string set_name(const fs::path& dir) { return fs::path(dir).filename().string(); }

        double seconds_since(std::chrono::steady_clock::time_point start)
        {
            return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        }

        double median(std::vector<double> v)
        {
            std::sort(v.begin(), v.end());
            const std::size_t m = v.size() / 2;
            return v.size() % 2 == 1 ? v[m] : 0.5 * (v[m - 1] + v[m]);
        }

        std::size_t identical_queries(const SearchResult& a, const SearchResult& b, std::size_t nq, std::size_t k)
        {
            std::size_t same = 0;
            for (std::size_t q = 0; q < nq; ++q)
            {
                const auto from = static_cast<std::ptrdiff_t>(q * k);
                const auto to = from + static_cast<std::ptrdiff_t>(k);
                same += std::equal(a.ids.begin() + from, a.ids.begin() + to, b.ids.begin() + from) &&
                                std::equal(a.distances.begin() + from, a.distances.begin() + to,
                                           b.distances.begin() + from)
                            ? 1
                            : 0;
            }
            return same;
        }
    }

    fs::path ivf_index_path(const fs::path& dir, std::size_t nlist)
    {
        const std::string name = set_name(dir);
        return dir / (name + "_ivf_nlist" + std::to_string(nlist) + "_seed" + std::to_string(index_seed) + ".bin");
    }

    void ensure_ivf_index(const fs::path& dir, std::size_t nlist, const FloatMatrix& base)
    {
        const fs::path path = ivf_index_path(dir, nlist);
        if (fs::exists(path))
        {
            std::printf("Indeks:    ucitan iz %s\n", path.string().c_str());
            return;
        }
        const FloatMatrix learn = read_fvecs(dir / (set_name(dir) + "_learn.fvecs"));
        KMeansParams km;
        km.seed = index_seed;
        IvfFlatSeq builder(l2_scalar, km);
        const auto t0 = std::chrono::steady_clock::now();
        builder.train(learn, nlist);
        builder.add(base);
        save_ivf_lists(builder.lists(), path);
        std::printf("Indeks:    napravljen skalarnom verzijom za %.1f s i sacuvan u %s\n", seconds_since(t0),
                    path.string().c_str());
    }

    IvfLists load_ivf_index(const fs::path& dir, std::size_t nlist, const FloatMatrix& base)
    {
        const fs::path path = ivf_index_path(dir, nlist);
        IvfLists lists = load_ivf_lists(path);
        if (!ivf_lists_match(lists, nlist, base.d, base.n) || !ivf_lists_match_base(lists, base))
            throw std::runtime_error("indeks " + path.string() +
                                     " ne odgovara nlist-u ili bazi; obrisati ga da se napravi ponovo");
        return lists;
    }

    int run_omp_bench(const fs::path& dir, std::size_t nlist, std::size_t nprobe, std::size_t max_queries, int repeats,
                      const std::string& variant, const std::string& threads, const std::string& schedule, bool check)
    {
        // Varijanta: float (distance.hpp), uint8 (ivf_u8.hpp) ili "u8avx2bq-liste"
        // (u8avx2bq sa strategijom po listama).
        const bool lists_strategy = variant == "u8avx2bq-liste";
        const std::string base_variant = lists_strategy ? "u8avx2bq" : variant;
        const DistanceVariant* fv = find_distance(base_variant);
        const U8DistanceVariant* uv = fv == nullptr ? find_u8_distance(base_variant) : nullptr;
        if (fv == nullptr && uv == nullptr)
        {
            std::fprintf(stderr, "Nepoznata varijanta '%s'. Moguce:", variant.c_str());
            for (const DistanceVariant& v : distance_variants())
                std::fprintf(stderr, " %s", v.name);
            for (const U8DistanceVariant& v : u8_distance_variants())
                std::fprintf(stderr, " %s", v.name);
            std::fputs(" u8avx2bq-liste\n", stderr);
            return 2;
        }
        if ((fv != nullptr ? fv->needs_avx2_fma : uv->needs_avx2) && !cpu_has_avx2_fma())
        {
            std::fprintf(stderr, "Varijanta '%s' trazi procesor sa AVX2 i FMA.\n", variant.c_str());
            return 2;
        }
        if (repeats < 1)
            throw std::invalid_argument("ponavljanja mora biti >= 1");
        const std::vector<int> thread_list = parse_thread_list(threads);
        // Raspoređivanje, opciono sa veličinom komada i brojem blokova po niti:
        // "dynamic", "dynamic:64", "guided:4/8" (parse_omp_spec).
        const OmpConfig spec = parse_omp_spec(schedule);
        const U8GroupStrategy strategy = lists_strategy ? U8GroupStrategy::Lists : U8GroupStrategy::QueryBlocks;

        const std::string name = set_name(dir);
        const FloatMatrix base = read_fvecs(dir / (name + "_base.fvecs"));
        const FloatMatrix queries = read_fvecs(dir / (name + "_query.fvecs"), max_queries);
        const IntMatrix gt = read_ivecs(dir / (name + "_groundtruth.ivecs"), max_queries);
        constexpr std::size_t k = 10;
        std::printf("Skup:      %s, base = %zu, upita = %zu, d = %zu, procesora dostupno = %d\n", name.c_str(), base.n,
                    queries.n, base.d, omp_get_num_procs());
        ensure_ivf_index(dir, nlist, base);

        SearchResult reference;
        if (check)
        {
            IvfFlatSeq seq(l2_scalar);
            seq.set_lists(load_ivf_index(dir, nlist, base));
            reference = seq.search(queries, k, nprobe);
        }

        std::optional<IvfFlatOmp> index_f;
        std::optional<IvfFlatU8> index_u;
        if (fv != nullptr)
        {
            index_f.emplace(fv->fn);
            index_f->set_lists(load_ivf_index(dir, nlist, base));
        }
        else
            index_u.emplace(make_ivf_u8(load_ivf_index(dir, nlist, base), *uv));
        const double bytes_per_value = uv != nullptr ? 1.0 : static_cast<double>(sizeof(float));

        for (const int t : thread_list)
        {
            OmpConfig cfg = spec;
            cfg.threads = t;
            if (index_f)
                index_f->set_omp(cfg);
            SearchResult result;
            std::size_t scanned = 0;
            perf::Config config;
            config.warmups = 1;
            config.repeats = repeats;
            const perf::Sample sample = perf::measure(
                config,
                [&]
                {
                    result = index_f ? index_f->search(queries, k, nprobe, &scanned)
                                     : index_u->search_omp(queries, k, nprobe, cfg, strategy, &scanned);
                },
                [&] { return perf::checksum(result.distances.data(), result.distances.size()); });

            const std::size_t identical = check ? identical_queries(result, reference, queries.n, k) : queries.n;
            const double nq = static_cast<double>(queries.n);
            const double per_query = static_cast<double>(scanned) / nq;
            const double distances = static_cast<double>(scanned) + nq * static_cast<double>(nlist);
            const double ns_per_dist = sample.median_s * 1e9 / distances;
            const double gbps =
                static_cast<double>(scanned) * static_cast<double>(base.d) * bytes_per_value / sample.median_s / 1e9;
            const double recall = recall_at_k(result, gt, k);
            std::printf("\nniti = %d (%s): medijan %.4f s, minimum %.4f s, QPS %.1f, %.2f GB/s, Recall@10 %.4f, "
                        "identicno %zu / %zu\n",
                        t, schedule.c_str(), sample.median_s, sample.min_s, nq / sample.median_s, gbps, recall,
                        identical, queries.n);
            std::printf("CSV-OMP: %s,%s,%zu,%zu,%zu,%d,%d,%s,%.6f,%.6f,%.1f,%.0f,%.3f,%.3f,%.4f,%zu,%d\n",
                        variant.c_str(), name.c_str(), nlist, nprobe, queries.n, repeats, t, schedule.c_str(),
                        sample.median_s, sample.min_s, nq / sample.median_s, per_query, ns_per_dist, gbps, recall,
                        identical, omp_get_num_procs());
            if (identical != queries.n)
                return 1;

            // Još jedno pokretanje (izvan mjerenja) sa praćenjem niti: koliko je
            // jedinica posla svaka nit uzela, koliko na E-jezgru i kad je završila.
            if (index_u)
            {
                std::vector<ThreadWork> work;
                index_u->search_omp(queries, k, nprobe, cfg, strategy, nullptr, &work);
                double last = 0.0, sum = 0.0;
                int idle = 0;
                for (std::size_t i = 0; i < work.size(); ++i)
                {
                    const ThreadWork& w = work[i];
                    last = std::max(last, w.end_s);
                    sum += w.end_s;
                    idle += w.units == 0 ? 1 : 0;
                    std::printf("NIT: %s,%s,%d,%zu,%zu,%zu,%.3f\n", variant.c_str(), schedule.c_str(), t, i, w.units,
                                w.units_e, w.end_s * 1e3);
                }
                const double mean = work.empty() ? 0.0 : sum / static_cast<double>(work.size());
                std::printf("pracenje niti (1 pokretanje): najkasnija nit %.1f ms, prosjek %.1f ms, "
                            "niti cekaju %.0f %% vremena, bez posla %d od %zu\n",
                            last * 1e3, mean * 1e3, last > 0.0 ? 100.0 * (1.0 - mean / last) : 0.0, idle, work.size());
            }
        }
        return 0;
    }

    int run_build_bench(const fs::path& dir, std::size_t nlist, const std::string& threads, const std::string& schedule,
                        const std::string& layout, int repeats, const std::string& dist, bool save)
    {
        const DistanceVariant* dv = find_distance(dist);
        if (dv == nullptr)
            throw std::invalid_argument("nepoznata udaljenost '" + dist + "' (float varijante iz ivf-bench)");
        if (dv->needs_avx2_fma && !cpu_has_avx2_fma())
            throw std::invalid_argument("udaljenost '" + dist + "' trazi AVX2 i FMA");
        if (repeats < 1)
            throw std::invalid_argument("ponavljanja mora biti >= 1");
        const std::vector<int> thread_list = parse_thread_list(threads);
        const Schedule sched = parse_schedule(schedule);
        const KMeansLayout lay = parse_layout(layout);

        const std::string name = set_name(dir);
        const FloatMatrix learn = read_fvecs(dir / (name + "_learn.fvecs"));
        const FloatMatrix base = read_fvecs(dir / (name + "_base.fvecs"));
        // Recall@10 napravljenog indeksa: pokazuje da li drugačiji centroidi (npr.
        // avx2x4 udaljenost) mijenjaju tačnost pretrage. Isti upiti i nprobe kao
        // mjerenja pretrage (mjeri.ps1: prvih 1000 upita, nprobe 32), pa je recall
        // scalar indeksa jednak onom iz omp-bench-a.
        constexpr std::size_t recall_queries = 1000;
        constexpr std::size_t recall_k = 10;
        constexpr std::size_t recall_nprobe = 32;
        const FloatMatrix queries = read_fvecs(dir / (name + "_query.fvecs"), recall_queries);
        const IntMatrix gt = read_ivecs(dir / (name + "_groundtruth.ivecs"), recall_queries);
        const fs::path path = ivf_index_path(dir, nlist);
        std::optional<IvfLists> saved;
        if (fs::exists(path))
            saved.emplace(load_ivf_index(dir, nlist, base));
        std::printf("Skup:      %s, learn = %zu, base = %zu, nlist = %zu, udaljenost = %s, raspored suma = %s, "
                    "procesora dostupno = %d\n",
                    name.c_str(), learn.n, base.n, nlist, dv->name, layout_name(lay), omp_get_num_procs());

        KMeansParams km;
        km.seed = index_seed;
        for (const int t : thread_list)
        {
            std::vector<double> kmeans_s, add_s;
            std::optional<IvfFlatOmp> index;
            for (int r = 0; r < repeats; ++r)
            {
                index.emplace(dv->fn, km, OmpConfig{ t, sched, 0 }, lay);
                const auto t0 = std::chrono::steady_clock::now();
                index->train(learn, nlist);
                kmeans_s.push_back(seconds_since(t0));
                const auto t1 = std::chrono::steady_clock::now();
                index->add(base);
                add_s.push_back(seconds_since(t1));
            }
            const IvfLists& built = index->lists();
            std::string same = "-";
            double max_diff = 0.0;
            if (saved)
            {
                const std::size_t nv = built.centroids.n * built.centroids.d;
                for (std::size_t i = 0; i < nv; ++i)
                    max_diff = std::max(max_diff, static_cast<double>(std::fabs(built.centroids.values.data()[i] -
                                                                               saved->centroids.values.data()[i])));
                const bool equal = max_diff == 0.0 && built.offset == saved->offset &&
                                   built.list_ids == saved->list_ids &&
                                   std::memcmp(built.list_data.data(), saved->list_data.data(),
                                               built.list_data.size() * sizeof(float)) == 0;
                same = equal ? "da" : "ne";
            }
            const double imbalance = imbalance_factor(built);
            index->set_omp({ omp_get_num_procs(), Schedule::Dynamic, 0 }); // pretraga: sve niti procesa
            const double recall = recall_at_k(index->search(queries, recall_k, recall_nprobe), gt, recall_k);
            std::printf("\nniti = %d (%s): k-means %.3f s, add %.3f s, imbalance %.4f, identicno sacuvanom %s, "
                        "max razlika centroida %g, Recall@10 (nprobe %zu, %zu upita) %.4f\n",
                        t, schedule_name(sched), median(kmeans_s), median(add_s), imbalance, same.c_str(), max_diff,
                        recall_nprobe, queries.n, recall);
            std::printf("CSV-BUILD: %s,%zu,%d,%s,%s,%s,%.4f,%.4f,%.6f,%s,%g,%d,%.4f\n", name.c_str(), nlist, t,
                        schedule_name(sched), layout_name(lay), dv->name, median(kmeans_s), median(add_s), imbalance,
                        same.c_str(), max_diff, omp_get_num_procs(), recall);
            if (save && !saved)
            {
                save_ivf_lists(built, path);
                saved.emplace(load_ivf_index(dir, nlist, base));
                std::printf("Indeks sacuvan u %s\n", path.string().c_str());
            }
        }
        return 0;
    }

    // dynamic sa komadima od 1 << 15 elemenata (256 KB; bafer od 1 GB = 4096
    // komada): brža P-jezgra uzmu više komada od E-jezgara. Kod static svaka nit
    // dobije isti dio, pa najsporija nit određuje vrijeme i dodavanje E-jezgara
    // može smanjiti izmjerenu propusnost platforme.
    OmpConfig mem_bench_config(int threads) { return { threads, Schedule::Dynamic, 1 << 15 }; }

    int run_mem_bench(std::size_t mb, const std::string& threads, int repeats)
    {
        if (mb == 0 || repeats < 1)
            throw std::invalid_argument("mem-bench: MB i ponavljanja moraju biti > 0");
        const std::vector<int> thread_list = parse_thread_list(threads);
        const std::size_t n = mb * 1024 * 1024 / sizeof(std::uint64_t);
        std::vector<std::uint64_t> buffer(n);
        for (std::size_t i = 0; i < n; ++i)
            buffer[i] = i;
        std::printf("mem-bench: bafer %zu MB, procesora dostupno = %d\n", mb, omp_get_num_procs());
        for (const int t : thread_list)
        {
            apply_omp(mem_bench_config(t));
            std::uint64_t sum = 0;
            perf::Config config;
            config.warmups = 1;
            config.repeats = repeats;
            const perf::Sample sample = perf::measure(
                config,
                [&]
                {
                    std::uint64_t s = 0;
                    // Cjelobrojni zbir: kompajler ga vektorizuje (AVX2), pa je
                    // ograničenje čitanje iz memorije, a ne sabiranje.
#pragma omp parallel for reduction(+ : s) schedule(runtime)
                    for (std::size_t i = 0; i < n; ++i)
                        s += buffer[i];
                    sum = s;
                },
                [&] { return static_cast<double>(sum); });
            const double gbps = static_cast<double>(n * sizeof(std::uint64_t)) / sample.median_s / 1e9;
            std::printf("niti = %d: %.2f GB/s (medijan %.4f s)\n", t, gbps, sample.median_s);
            std::printf("CSV-MEM: %zu,%d,%.6f,%.3f,%d\n", mb, t, sample.median_s, gbps, omp_get_num_procs());
        }
        return 0;
    }
}
