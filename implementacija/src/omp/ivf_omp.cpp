#include "ivf_omp.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <omp.h>
#include <stdexcept>

namespace ann
{
    IvfFlatOmp::IvfFlatOmp(DistFn dist, KMeansParams kmeans, OmpConfig omp, KMeansLayout layout)
        : _dist(dist), _kmeans(kmeans), _omp(omp), _layout(layout)
    {
        _kmeans.dist = dist;
    }

    KMeansResult IvfFlatOmp::train(const FloatMatrix& learn, std::size_t nlist)
    {
        KMeansParams params = _kmeans;
        params.nlist = nlist;
        KMeansResult km = kmeans_train_omp(learn, params, _omp, _layout);
        _lists = IvfLists{};
        _lists.centroids = std::move(km.centroids);
        return km;
    }

    void IvfFlatOmp::set_centroids(const FloatMatrix& centroids)
    {
        _lists = IvfLists{};
        _lists.centroids.n = centroids.n;
        _lists.centroids.d = centroids.d;
        _lists.centroids.values = simd::AlignedFloats(centroids.n * centroids.d);
        std::memcpy(_lists.centroids.values.data(), centroids.values.data(),
                    centroids.n * centroids.d * sizeof(float));
    }

    void IvfFlatOmp::set_lists(IvfLists lists)
    {
        const std::size_t nlist = lists.nlist();
        const bool ok = nlist > 0 && lists.offset.size() == nlist + 1 && lists.offset.front() == 0 &&
                        lists.offset.back() == lists.n && lists.list_ids.size() == lists.n &&
                        lists.list_data.size() == lists.n * lists.d();
        if (!ok)
            throw std::invalid_argument("IvfFlatOmp::set_lists: liste nisu konzistentne (offset, n, d)");
        _lists = std::move(lists);
    }

    void IvfFlatOmp::add(const FloatMatrix& base)
    {
        if (!is_trained())
            throw std::logic_error("IvfFlatOmp::add: indeks nije treniran (pozvati train ili set_centroids)");
        if (_lists.n != 0)
            throw std::logic_error("IvfFlatOmp::add: baza je vec dodana (podrzano je jedno dodavanje)");
        if (base.d != _lists.d())
            throw std::invalid_argument("IvfFlatOmp::add: dimenzija baze se razlikuje od dimenzije centroida");
        if (base.n > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()))
            throw std::invalid_argument("IvfFlatOmp::add: ID-evi su int32 (kao u groundtruth.ivecs)");

        const std::size_t n = base.n;
        const std::size_t d = base.d;
        const std::size_t nlist = _lists.nlist();
        apply_omp(_omp);

        // 1. Dodjela (paralelno, raspoređivanje po izboru).
        std::vector<std::int32_t> labels(n);
#pragma omp parallel for schedule(runtime)
        for (std::size_t i = 0; i < n; ++i)
            labels[i] = static_cast<std::int32_t>(nearest_centroid(base.row(i), _lists.centroids, _dist));

        // 2-4. Svaka nit dobija uzastopan dio ID-eva [begin, end). Broji svoje
        // vektore po listama; onda (jedna nit) prefix sum daje offset i, za svaku
        // nit i listu, gdje počinje njen dio liste; onda svaka nit upisuje svoje
        // vektore rastućim ID-em. ID-evi niti t su manji od ID-eva niti t+1, pa
        // je redoslijed u listi isti kao kod IvfFlatSeq::add (rastući ID).
        std::size_t threads = 1;
        std::vector<std::size_t> counts; // threads × nlist
        std::vector<std::size_t> start;  // threads × nlist
#pragma omp parallel
        {
#pragma omp single
            {
                threads = static_cast<std::size_t>(omp_get_num_threads());
                counts.assign(threads * nlist, 0);
                start.assign(threads * nlist, 0);
            }
            const auto t = static_cast<std::size_t>(omp_get_thread_num());
            const std::size_t begin = n * t / threads;
            const std::size_t end = n * (t + 1) / threads;
            std::size_t* cnt = counts.data() + t * nlist;
            for (std::size_t i = begin; i < end; ++i)
                ++cnt[static_cast<std::size_t>(labels[i])];
#pragma omp barrier
#pragma omp single
            {
                _lists.offset.assign(nlist + 1, 0);
                for (std::size_t c = 0; c < nlist; ++c)
                {
                    std::size_t pos = _lists.offset[c];
                    for (std::size_t u = 0; u < threads; ++u)
                    {
                        start[u * nlist + c] = pos;
                        pos += counts[u * nlist + c];
                    }
                    _lists.offset[c + 1] = pos;
                }
                _lists.list_data = simd::AlignedFloats(n * d);
                _lists.list_ids.assign(n, -1);
            }
            std::size_t* cursor = start.data() + t * nlist;
            float* out = _lists.list_data.data();
            for (std::size_t i = begin; i < end; ++i)
            {
                const std::size_t pos = cursor[static_cast<std::size_t>(labels[i])]++;
                std::memcpy(out + pos * d, base.row(i), d * sizeof(float));
                _lists.list_ids[pos] = static_cast<std::int32_t>(i);
            }
        }
        _lists.n = n;
    }

    // Paralelno po upitima (kao FAISS): upiti su nezavisni, svaka nit ima svoj
    // top-k heap i svoj niz izabranih listi, a rezultat upita q se upisuje na
    // mjesto q. Raspoređivanje bira _omp (schedule(runtime)): liste su različite
    // dužine, pa upiti imaju različitu cijenu.
    SearchResult IvfFlatOmp::search(const FloatMatrix& queries, std::size_t k, std::size_t nprobe,
                                    std::size_t* scanned) const
    {
        if (!is_trained() || _lists.offset.empty())
            throw std::logic_error("IvfFlatOmp::search: indeks nije treniran ili baza nije dodana");
        if (queries.d != _lists.d())
            throw std::invalid_argument("IvfFlatOmp::search: dimenzija upita se razlikuje od dimenzije indeksa");
        if (k == 0 || nprobe == 0)
            throw std::invalid_argument("IvfFlatOmp::search: k i nprobe moraju biti > 0");

        apply_omp(_omp);
        const std::size_t d = _lists.d();
        SearchResult result(queries.n, k);
        std::size_t total_scanned = 0;

#pragma omp parallel reduction(+ : total_scanned)
        {
            TopK heap(k);
            std::vector<Neighbor> probes;
#pragma omp for schedule(runtime)
            for (std::size_t q = 0; q < queries.n; ++q)
            {
                const float* x = queries.row(q);
                select_probes(x, _lists.centroids, _dist, nprobe, probes);
                for (const Neighbor& probe : probes)
                {
                    const auto c = static_cast<std::size_t>(probe.id);
                    const float* vectors = _lists.list_vectors(c);
                    const std::int32_t* ids = _lists.list_vector_ids(c);
                    const std::size_t size = _lists.list_size(c);
                    for (std::size_t j = 0; j < size; ++j)
                        heap.push(_dist(x, vectors + j * d, d), ids[j]);
                    total_scanned += size;
                }
                heap.write_sorted(result.ids.data() + q * k, result.distances.data() + q * k);
            }
        }

        if (scanned != nullptr)
            *scanned = total_scanned;
        return result;
    }
}
