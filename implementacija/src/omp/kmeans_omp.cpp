#include "kmeans_omp.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <omp.h>
#include <stdexcept>
#include <string>
#include <vector>

namespace ann
{
    KMeansLayout parse_layout(std::string_view name)
    {
        if (name == "padded")
            return KMeansLayout::Padded;
        if (name == "unpadded")
            return KMeansLayout::Unpadded;
        if (name == "shared")
            return KMeansLayout::SharedCounters;
        if (name == "shared-padded")
            return KMeansLayout::SharedCountersPadded;
        throw std::invalid_argument("nepoznat raspored suma '" + std::string(name) +
                                    "' (padded, unpadded, shared, shared-padded)");
    }

    const char* layout_name(KMeansLayout layout)
    {
        switch (layout)
        {
        case KMeansLayout::Padded:
            return "padded";
        case KMeansLayout::Unpadded:
            return "unpadded";
        case KMeansLayout::SharedCounters:
            return "shared";
        case KMeansLayout::SharedCountersPadded:
            return "shared-padded";
        }
        return "?";
    }

    namespace
    {
        constexpr std::size_t line_doubles = 64 / sizeof(double); // keš linija = 8 double-ova

        // Niz od `count` blokova po `block` elemenata tipa T. Kod `padded`
        // svaki blok počinje na granici keš linije i dopunjen je do nje, pa dvije
        // niti nikad ne dijele liniju. Bez toga su blokovi jedan do drugog, a
        // početak niza nije poravnat (susjedni blokovi mogu dijeliti liniju).
        template <typename T>
        class ThreadBlocks
        {
        public:
            ThreadBlocks(std::size_t count, std::size_t block, bool padded)
            {
                const std::size_t per_line = 64 / sizeof(T);
                _stride = padded ? (block + per_line - 1) / per_line * per_line : block;
                _buffer.assign(count * _stride + 2 * per_line, T{});
                auto address = reinterpret_cast<std::uintptr_t>(_buffer.data());
                std::size_t skip = 0;
                if (padded)
                    skip = ((64 - address % 64) % 64) / sizeof(T);
                else if (address % 64 == 0)
                    skip = 1; // namjerno neporavnato: granica blokova pada usred linije
                _base = _buffer.data() + skip;
            }
            T* operator[](std::size_t t) { return _base + t * _stride; }

        private:
            std::vector<T> _buffer;
            T* _base = nullptr;
            std::size_t _stride = 0;
        };
    }

    KMeansResult kmeans_train_omp(const FloatMatrix& data, const KMeansParams& params, const OmpConfig& omp,
                                  KMeansLayout layout)
    {
        const std::size_t n = data.n;
        const std::size_t d = data.d;
        const std::size_t nlist = params.nlist;
        if (params.iterations < 1)
            throw std::invalid_argument("k-means: broj iteracija mora biti >= 1");

        apply_omp(omp);
        const auto threads = static_cast<std::size_t>(omp_get_max_threads());

        KMeansResult result;
        result.centroids.n = nlist;
        result.centroids.d = d;
        result.centroids.values = simd::AlignedFloats(nlist * d);
        float* cent = result.centroids.values.data();
        const std::vector<std::size_t> init = kmeans_init_indices(n, nlist, params.seed);
        for (std::size_t c = 0; c < nlist; ++c)
            std::memcpy(cent + c * d, data.row(init[c]), d * sizeof(float));

        std::vector<std::int32_t> labels(n);
        std::vector<float> dists(n);
        std::vector<double> sums(nlist * d);
        std::vector<std::size_t> counts(nlist);
        std::vector<std::size_t> order(n);

        // Lokalni podaci niti. Sume i brojači klastera: poravnati (Padded i
        // Shared*) ili zbijeni (Unpadded). Kod Shared* se uz to zbir ciljne
        // funkcije i broj tačaka svake niti drže u jednom zajedničkom nizu i
        // ažuriraju za SVAKU tačku (volatile, da kompajler ne drži vrijednost u
        // registru): kod SharedCounters su to susjedni elementi iste keš linije.
        const bool padded_blocks = layout != KMeansLayout::Unpadded;
        ThreadBlocks<double> local_sums(threads, nlist * d, padded_blocks);
        ThreadBlocks<std::size_t> local_counts(threads, nlist, padded_blocks);
        const bool shared = layout == KMeansLayout::SharedCounters || layout == KMeansLayout::SharedCountersPadded;
        const std::size_t shared_stride = layout == KMeansLayout::SharedCountersPadded ? line_doubles : 1;
        ThreadBlocks<double> shared_obj(1, threads * shared_stride, true);
        ThreadBlocks<double> shared_points(1, threads * shared_stride, true);
        std::vector<double> thread_obj(threads * line_doubles); // zbir niti, svaki u svojoj liniji
        // Stvarna veličina tima zadnje dodjele. Može biti manja od `threads`
        // (OMP_DYNAMIC, manja maska procesa, opterećenje), a tada blokovi niti
        // koje nisu ušle u region drže sume prethodne iteracije: sabiraju se
        // samo blokovi niti 0 .. team-1.
        std::size_t team = threads;

        // Dodjela svih tačaka (paralelno). with_sums: i lokalne sume (ažuriranje
        // centroida); bez njih samo labela i udaljenost (konačna dodjela).
        auto assign = [&](bool with_sums) -> double
        {
            std::fill(thread_obj.begin(), thread_obj.end(), 0.0);
            if (shared)
                for (std::size_t t = 0; t < threads; ++t)
                {
                    shared_obj[0][t * shared_stride] = 0.0;
                    shared_points[0][t * shared_stride] = 0.0;
                }
#pragma omp parallel
            {
                const auto t = static_cast<std::size_t>(omp_get_thread_num());
                if (t == 0)
                    team = static_cast<std::size_t>(omp_get_num_threads()); // čita se poslije barijere na kraju regiona
                double* s = local_sums[t];
                std::size_t* cnt = local_counts[t];
                if (with_sums)
                {
                    std::fill(s, s + nlist * d, 0.0);
                    std::fill(cnt, cnt + nlist, std::size_t{ 0 });
                }
                volatile double* v_obj = shared_obj[0] + t * shared_stride;
                volatile double* v_points = shared_points[0] + t * shared_stride;
                double obj = 0.0;
#pragma omp for schedule(runtime)
                for (std::size_t i = 0; i < n; ++i)
                {
                    float best = 0.0f;
                    const std::size_t c = nearest_centroid(data.row(i), result.centroids, params.dist, &best);
                    labels[i] = static_cast<std::int32_t>(c);
                    dists[i] = best;
                    if (shared)
                    {
                        *v_obj = *v_obj + best;
                        *v_points = *v_points + 1.0;
                    }
                    else
                        obj += best;
                    if (with_sums)
                    {
                        ++cnt[c];
                        const float* x = data.row(i);
                        double* sc = s + c * d;
                        for (std::size_t j = 0; j < d; ++j)
                            sc[j] += x[j];
                    }
                }
                thread_obj[t * line_doubles] = shared ? *v_obj : obj;
            }
            double objective = 0.0;
            double points = 0.0;
            for (std::size_t t = 0; t < team; ++t)
            {
                objective += thread_obj[t * line_doubles];
                if (shared)
                    points += shared_points[0][t * shared_stride];
            }
            if (shared && points != static_cast<double>(n))
                throw std::logic_error("kmeans_train_omp: broj dodijeljenih tacaka se ne slaze");
            return objective;
        };

        for (int it = 0; it < params.iterations; ++it)
        {
            result.objective.push_back(assign(true));

            // Lokalne sume niti u fiksnom redoslijedu niti; paralelno po klasterima.
#pragma omp parallel for schedule(static)
            for (std::size_t c = 0; c < nlist; ++c)
            {
                std::size_t count = 0;
                double* sc = sums.data() + c * d;
                std::fill(sc, sc + d, 0.0);
                for (std::size_t t = 0; t < team; ++t)
                {
                    count += local_counts[t][c];
                    const double* lt = local_sums[t] + c * d;
                    for (std::size_t j = 0; j < d; ++j)
                        sc[j] += lt[j];
                }
                counts[c] = count;
            }

            // Ažuriranje i prazni klasteri: isto kao kmeans_train_seq.
            std::vector<std::size_t> empty;
            for (std::size_t c = 0; c < nlist; ++c)
            {
                if (counts[c] == 0)
                {
                    empty.push_back(c);
                    continue;
                }
                const double inv = 1.0 / static_cast<double>(counts[c]);
                for (std::size_t j = 0; j < d; ++j)
                    cent[c * d + j] = static_cast<float>(sums[c * d + j] * inv);
            }
            if (!empty.empty())
            {
                std::iota(order.begin(), order.end(), std::size_t{ 0 });
                std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(empty.size()), order.end(),
                                  [&](std::size_t a, std::size_t b)
                                  { return dists[a] > dists[b] || (dists[a] == dists[b] && a < b); });
                for (std::size_t e = 0; e < empty.size(); ++e)
                    std::memcpy(cent + empty[e] * d, data.row(order[e]), d * sizeof(float));
            }
            result.relocated.push_back(empty.size());
        }

        result.objective.push_back(assign(false));
        result.final_sizes.assign(nlist, 0);
        for (std::size_t i = 0; i < n; ++i)
            ++result.final_sizes[static_cast<std::size_t>(labels[i])];
        return result;
    }
}
