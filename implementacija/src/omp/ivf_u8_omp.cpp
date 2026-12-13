// OpenMP pretraga za uint8 indeks (docs/openmp/dizajn.md). Sekvencijalna
// verzija (src/seq/ivf_u8.cpp) se ne mijenja; ovdje je ista logika, raspoređena
// na niti. Rezultat je isti kao IvfFlatU8::search, jer su upiti nezavisni, a
// top-k ima strogi poredak (udaljenost, pa manji ID), pa redoslijed obilaska i
// spajanje heapova ne mijenjaju rezultat.

#include "ivf_u8.hpp"

#include "distance.hpp"

#include <algorithm>
#include <chrono>
#include <limits>
#include <omp.h>
#include <stdexcept>

namespace ann
{
    namespace
    {
        // Isto kao scan_into u ivf_u8.cpp: cjelobrojni prag prije heapa.
        void scan_into(TopK& heap, const std::uint32_t* dist, const std::int32_t* ids, std::size_t n)
        {
            std::uint32_t limit = heap.full() ? static_cast<std::uint32_t>(heap.worst())
                                              : std::numeric_limits<std::uint32_t>::max();
            for (std::size_t j = 0; j < n; ++j)
            {
                if (dist[j] <= limit)
                {
                    heap.push(static_cast<float>(dist[j]), ids[j]);
                    if (heap.full())
                        limit = static_cast<std::uint32_t>(heap.worst());
                }
            }
        }

        // Praćenje jedne niti u glavnoj petlji: unit() poslije svake iteracije,
        // save() poslije petlje. Bez praćenja (out == nullptr) ne radi ništa.
        class Tracer
        {
        public:
            Tracer(std::vector<ThreadWork>* out, std::chrono::steady_clock::time_point t0) : _out(out), _t0(t0) {}
            void unit()
            {
                if (_out == nullptr)
                    return;
                ++_w.units;
                _w.units_e += on_efficiency_core() ? 1 : 0;
                _w.end_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - _t0).count();
            }
            void save() const
            {
                if (_out != nullptr)
                    (*_out)[static_cast<std::size_t>(omp_get_thread_num())] = _w;
            }

        private:
            std::vector<ThreadWork>* _out;
            std::chrono::steady_clock::time_point _t0;
            ThreadWork _w;
        };
    }

    SearchResult IvfFlatU8::search_omp(const FloatMatrix& queries, std::size_t k, std::size_t nprobe,
                                       const OmpConfig& omp, U8GroupStrategy strategy, std::size_t* scanned,
                                       std::vector<ThreadWork>* trace) const
    {
        if (_offset.empty())
            throw std::logic_error("IvfFlatU8::search_omp: indeks je prazan");
        if (queries.d != _d)
            throw std::invalid_argument("IvfFlatU8::search_omp: dimenzija upita se razlikuje od dimenzije indeksa");
        if (k == 0 || nprobe == 0)
            throw std::invalid_argument("IvfFlatU8::search_omp: k i nprobe moraju biti > 0");

        apply_omp(omp);
        const std::size_t nq = queries.n;
        const std::size_t nlist = _centroids.n;
        const std::size_t np = std::min(nprobe, nlist);
        SearchResult result(nq, k);
        std::size_t total_scanned = 0;

        // 1. Svi upiti u uint8 (i int16 za blok-jezgro) i izbor listi, paralelno.
        //    Izuzetak ne smije izaći iz paralelnog regiona, pa se greška samo
        //    zabilježi i baci poslije.
        std::vector<std::uint8_t> xq(nq * _d);
        std::vector<std::int16_t> q16(_batch != nullptr ? nq * _d : 0);
        std::vector<std::uint32_t> probe_list(nq * np);
        bool bad_query = false;
#pragma omp parallel
        {
            std::vector<Neighbor> probes;
#pragma omp for schedule(runtime)
            for (std::size_t q = 0; q < nq; ++q)
            {
                const float* x = queries.row(q);
                if (!to_u8_exact(x, _d, xq.data() + q * _d))
                {
#pragma omp atomic write
                    bad_query = true;
                    continue;
                }
                if (_batch != nullptr)
                    std::copy(xq.begin() + static_cast<std::ptrdiff_t>(q * _d),
                              xq.begin() + static_cast<std::ptrdiff_t>((q + 1) * _d), q16.begin() + static_cast<std::ptrdiff_t>(q * _d));
                // Iste liste kao skalarna referenca (centroidi nisu cijeli brojevi).
                select_probes(x, _centroids, l2_scalar, nprobe, probes);
                for (std::size_t p = 0; p < np; ++p)
                    probe_list[q * np + p] = static_cast<std::uint32_t>(probes[p].id);
            }
        }
        if (bad_query)
            throw std::invalid_argument("IvfFlatU8::search_omp: upit nije cijeli broj 0..255");

        auto list_size = [&](std::size_t c) { return _offset[c + 1] - _offset[c]; };
        if (trace != nullptr)
        {
            trace->assign(static_cast<std::size_t>(omp_get_max_threads()), ThreadWork{});
            on_efficiency_core(); // tabela procesora se napravi prije petlje
        }

        if (!_group)
        {
            // 2a. Bez grupisanja (u8, u8avx2, u8avx2b): paralelno po upitima.
            const auto t0 = std::chrono::steady_clock::now();
#pragma omp parallel reduction(+ : total_scanned)
            {
                Tracer tracer(trace, t0);
                TopK heap(k);
                std::vector<std::uint32_t> dist(_batch != nullptr ? _max_list : 0);
#pragma omp for schedule(runtime)
                for (std::size_t q = 0; q < nq; ++q)
                {
                    for (std::size_t p = 0; p < np; ++p)
                    {
                        const std::size_t c = probe_list[q * np + p];
                        const std::uint8_t* vectors = _data.data() + _offset[c] * _d;
                        const std::int32_t* ids = _ids.data() + _offset[c];
                        const std::size_t size = list_size(c);
                        if (_batch == nullptr)
                        {
                            const std::uint8_t* x = xq.data() + q * _d;
                            for (std::size_t j = 0; j < size; ++j)
                                heap.push(static_cast<float>(_dist(x, vectors + j * _d, _d)), ids[j]);
                        }
                        else
                        {
                            _batch(q16.data() + q * _d, vectors, size, _d, dist.data());
                            scan_into(heap, dist.data(), ids, size);
                        }
                        total_scanned += size;
                    }
                    heap.write_sorted(result.ids.data() + q * k, result.distances.data() + q * k);
                    tracer.unit();
                }
                tracer.save();
            }
        }
        else if (strategy == U8GroupStrategy::QueryBlocks)
        {
            // 2b. Grupisano, po blokovima upita: svaka nit dobija blok upita i u
            //     njemu radi isto što i sekvencijalno grupisanje: lista po lista,
            //     za sve upite bloka koji je traže.
            //     Blokova ima omp.blocks_per_thread x niti (podrazumijevano 4): više
            //     blokova bolje dijeli posao, ali svaki blok ima manje upita po listi.
            const auto threads = static_cast<std::size_t>(std::max(1, omp_get_max_threads()));
            const std::size_t parts = static_cast<std::size_t>(std::max(1, omp.blocks_per_thread)) * threads;
            const std::size_t block = std::max<std::size_t>(1, (nq + parts - 1) / parts);
            const std::size_t blocks = (nq + block - 1) / block;
            const auto t0 = std::chrono::steady_clock::now();
#pragma omp parallel reduction(+ : total_scanned)
            {
                Tracer tracer(trace, t0);
                std::vector<std::size_t> start(nlist + 1);
                std::vector<std::uint32_t> queries_of;
                std::vector<std::size_t> fill;
                std::vector<TopK> heaps;
                std::vector<std::uint32_t> dist(_max_list);
#pragma omp for schedule(runtime)
                for (std::size_t b = 0; b < blocks; ++b)
                {
                    const std::size_t q0 = b * block;
                    const std::size_t q1 = std::min(nq, q0 + block);
                    std::fill(start.begin(), start.end(), std::size_t{ 0 });
                    for (std::size_t q = q0; q < q1; ++q)
                        for (std::size_t p = 0; p < np; ++p)
                            ++start[probe_list[q * np + p] + 1];
                    for (std::size_t c = 0; c < nlist; ++c)
                        start[c + 1] += start[c];
                    queries_of.resize((q1 - q0) * np);
                    fill.assign(start.begin(), start.end() - 1);
                    for (std::size_t q = q0; q < q1; ++q)
                        for (std::size_t p = 0; p < np; ++p)
                            queries_of[fill[probe_list[q * np + p]]++] = static_cast<std::uint32_t>(q);
                    heaps.assign(q1 - q0, TopK(k));
                    for (std::size_t c = 0; c < nlist; ++c)
                    {
                        const std::uint8_t* vectors = _data.data() + _offset[c] * _d;
                        const std::int32_t* ids = _ids.data() + _offset[c];
                        const std::size_t size = list_size(c);
                        for (std::size_t t = start[c]; t < start[c + 1]; ++t)
                        {
                            const std::size_t q = queries_of[t];
                            _batch(q16.data() + q * _d, vectors, size, _d, dist.data());
                            scan_into(heaps[q - q0], dist.data(), ids, size);
                            total_scanned += size;
                        }
                    }
                    for (std::size_t q = q0; q < q1; ++q)
                        heaps[q - q0].write_sorted(result.ids.data() + q * k, result.distances.data() + q * k);
                    tracer.unit();
                }
                tracer.save();
            }
        }
        else
        {
            // 2c. Grupisano, po listama: CSR lista -> upiti (sekvencijalno), pa
            //     niti dobijaju liste; svaka nit ima svoj heap za svaki upit. Na
            //     kraju se, paralelno po upitima, heapovi svih niti spoje.
            std::vector<std::size_t> start(nlist + 1, 0);
            for (const std::uint32_t c : probe_list)
                ++start[c + 1];
            for (std::size_t c = 0; c < nlist; ++c)
                start[c + 1] += start[c];
            std::vector<std::uint32_t> queries_of(probe_list.size());
            std::vector<std::size_t> fill(start.begin(), start.end() - 1);
            for (std::size_t q = 0; q < nq; ++q)
                for (std::size_t p = 0; p < np; ++p)
                    queries_of[fill[probe_list[q * np + p]]++] = static_cast<std::uint32_t>(q);

            std::vector<std::vector<TopK>*> thread_heaps;
            const auto t0 = std::chrono::steady_clock::now();
#pragma omp parallel reduction(+ : total_scanned)
            {
                Tracer tracer(trace, t0);
#pragma omp single
                thread_heaps.assign(static_cast<std::size_t>(omp_get_num_threads()), nullptr);
                std::vector<TopK> heaps(nq, TopK(k));
                thread_heaps[static_cast<std::size_t>(omp_get_thread_num())] = &heaps;
                std::vector<std::uint32_t> dist(_max_list);
#pragma omp for schedule(runtime)
                for (std::size_t c = 0; c < nlist; ++c)
                {
                    const std::uint8_t* vectors = _data.data() + _offset[c] * _d;
                    const std::int32_t* ids = _ids.data() + _offset[c];
                    const std::size_t size = list_size(c);
                    for (std::size_t t = start[c]; t < start[c + 1]; ++t)
                    {
                        const std::size_t q = queries_of[t];
                        _batch(q16.data() + q * _d, vectors, size, _d, dist.data());
                        scan_into(heaps[q], dist.data(), ids, size);
                        total_scanned += size;
                    }
                    tracer.unit();
                }
                tracer.save();
                // Implicitna barijera iza omp for: svi heapovi su popunjeni.
                std::vector<std::int32_t> ids(k);
                std::vector<float> dists(k);
#pragma omp for schedule(static)
                for (std::size_t q = 0; q < nq; ++q)
                {
                    TopK merged(k);
                    for (std::vector<TopK>* h : thread_heaps)
                    {
                        (*h)[q].write_sorted(ids.data(), dists.data());
                        for (std::size_t j = 0; j < k && ids[j] >= 0; ++j)
                            merged.push(dists[j], ids[j]);
                    }
                    merged.write_sorted(result.ids.data() + q * k, result.distances.data() + q * k);
                }
                // Implicitna barijera: nijedna nit ne uništava svoje heapove
                // dok ih druge još spajaju.
            }
        }

        if (scanned != nullptr)
            *scanned = total_scanned;
        return result;
    }
}
