#include "ivf_u8.hpp"

#include "distance.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace ann
{
    bool to_u8_exact(const float* src, std::size_t n, std::uint8_t* dst)
    {
        for (std::size_t i = 0; i < n; ++i)
        {
            const float v = src[i];
            // NaN ne prolazi ni jedno poređenje, pa se i on odbija.
            if (!(v >= 0.0f && v <= 255.0f) || v != std::floor(v))
                return false;
            dst[i] = static_cast<std::uint8_t>(v);
        }
        return true;
    }

    void l2_u8_batch_scalar(const std::int16_t* q, const std::uint8_t* vectors, std::size_t count, std::size_t d,
                            std::uint32_t* out)
    {
        for (std::size_t j = 0; j < count; ++j)
        {
            const std::uint8_t* v = vectors + j * d;
            std::uint32_t sum = 0;
            for (std::size_t i = 0; i < d; ++i)
            {
                const int diff = static_cast<int>(v[i]) - static_cast<int>(q[i]);
                sum += static_cast<std::uint32_t>(diff * diff);
            }
            out[j] = sum;
        }
    }

    namespace
    {
        // Ubacuje kandidate jedne liste u top-k. Dok heap nije pun ide sve;
        // poslije toga prag je najlošiji od k (cijeli broj, jer su sve
        // udaljenosti cijeli brojevi), pa se veliki dio kandidata odbaci
        // jednim cjelobrojnim poređenjem, bez pretvaranja u float i bez heapa.
        // `<=` (a ne `<`): pri jednakoj udaljenosti odlučuje ID, a to provjerava push.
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
    }

    void IvfFlatU8::init(const IvfLists& lists)
    {
        _offset = lists.offset;
        _ids = lists.list_ids;
        _d = lists.d();
        // FloatMatrix se ne kopira (poravnata memorija), pa ručno.
        _centroids.n = lists.centroids.n;
        _centroids.d = lists.centroids.d;
        _centroids.values = simd::AlignedFloats(_centroids.n * _centroids.d);
        std::memcpy(_centroids.values.data(), lists.centroids.values.data(),
                    _centroids.n * _centroids.d * sizeof(float));

        _data.resize(lists.n * _d);
        if (!to_u8_exact(lists.list_data.data(), lists.n * _d, _data.data()))
            throw std::invalid_argument(
                "IvfFlatU8: vektori indeksa nisu cijeli brojevi 0..255, uint8 bi izgubio vrijednosti");
        _max_list = 0;
        for (std::size_t c = 0; c + 1 < _offset.size(); ++c)
            _max_list = std::max(_max_list, _offset[c + 1] - _offset[c]);
    }

    IvfFlatU8::IvfFlatU8(const IvfLists& lists, U8DistFn dist) : _dist(dist)
    {
        init(lists);
    }

    IvfFlatU8::IvfFlatU8(const IvfLists& lists, U8BatchFn batch, bool group_queries)
        : _batch(batch), _group(group_queries)
    {
        init(lists);
    }

    IvfFlatU8 make_ivf_u8(const IvfLists& lists, const U8DistanceVariant& variant)
    {
        if (variant.batch != nullptr)
            return IvfFlatU8(lists, variant.batch, variant.group_queries);
        return IvfFlatU8(lists, variant.fn);
    }

    SearchResult IvfFlatU8::search(const FloatMatrix& queries, std::size_t k, std::size_t nprobe,
                                   std::size_t* scanned) const
    {
        if (_offset.empty())
            throw std::logic_error("IvfFlatU8::search: indeks je prazan");
        if (queries.d != _d)
            throw std::invalid_argument("IvfFlatU8::search: dimenzija upita se razlikuje od dimenzije indeksa");
        if (k == 0 || nprobe == 0)
            throw std::invalid_argument("IvfFlatU8::search: k i nprobe moraju biti > 0");

        const std::size_t nq = queries.n;
        SearchResult result(nq, k);
        std::vector<Neighbor> probes;
        std::vector<std::uint8_t> xq(_d);
        std::size_t total_scanned = 0;

        // Upit u uint8 (provjera) i, za blok-jezgro, proširen u int16 jednom.
        auto prepare = [&](std::size_t q, std::int16_t* q16)
        {
            const float* x = queries.row(q);
            if (!to_u8_exact(x, _d, xq.data()))
                throw std::invalid_argument("IvfFlatU8::search: upit nije cijeli broj 0..255");
            if (q16 != nullptr)
                std::copy(xq.begin(), xq.end(), q16);
            // Centroidi nisu cijeli brojevi (srednje vrijednosti k-meansa), pa
            // se liste biraju u floatu, istom funkcijom kao skalarna referenca:
            // iste liste, isti redoslijed skeniranja.
            select_probes(x, _centroids, l2_scalar, nprobe, probes);
        };

        if (_batch == nullptr)
        {
            // Poziv funkcije udaljenosti po vektoru (u8, u8avx2).
            TopK heap(k);
            for (std::size_t q = 0; q < nq; ++q)
            {
                prepare(q, nullptr);
                for (const Neighbor& probe : probes)
                {
                    const std::size_t c = static_cast<std::size_t>(probe.id);
                    const std::uint8_t* vectors = _data.data() + _offset[c] * _d;
                    const std::int32_t* ids = _ids.data() + _offset[c];
                    const std::size_t size = _offset[c + 1] - _offset[c];
                    // Cjelobrojni zbir < 2^24, pa je pretvaranje u float tačno.
                    for (std::size_t j = 0; j < size; ++j)
                        heap.push(static_cast<float>(_dist(xq.data(), vectors + j * _d, _d)), ids[j]);
                    total_scanned += size;
                }
                heap.write_sorted(result.ids.data() + q * k, result.distances.data() + q * k);
            }
        }
        else if (!_group)
        {
            // Blok-jezgro, upit po upit (u8avx2b): jedan poziv po listi.
            TopK heap(k);
            std::vector<std::int16_t> q16(_d);
            std::vector<std::uint32_t> dist(_max_list);
            for (std::size_t q = 0; q < nq; ++q)
            {
                prepare(q, q16.data());
                for (const Neighbor& probe : probes)
                {
                    const std::size_t c = static_cast<std::size_t>(probe.id);
                    const std::size_t size = _offset[c + 1] - _offset[c];
                    _batch(q16.data(), _data.data() + _offset[c] * _d, size, _d, dist.data());
                    scan_into(heap, dist.data(), _ids.data() + _offset[c], size);
                    total_scanned += size;
                }
                heap.write_sorted(result.ids.data() + q * k, result.distances.data() + q * k);
            }
        }
        else
        {
            // Blok-jezgro, upiti grupisani po listi (u8avx2bq). Prvo se za sve
            // upite izaberu liste; onda se svaka lista obradi jednom za sve
            // upite koji je traže: učita se iz RAM-a jednom i ostane u kešu.
            const std::size_t nlist = _centroids.n;
            std::vector<std::int16_t> q16(nq * _d);
            std::vector<std::uint32_t> probe_list;           // nq × np: liste po upitu
            std::size_t np = 0;
            for (std::size_t q = 0; q < nq; ++q)
            {
                prepare(q, q16.data() + q * _d);
                np = probes.size();
                for (const Neighbor& probe : probes)
                    probe_list.push_back(static_cast<std::uint32_t>(probe.id));
            }
            // CSR: za svaku listu upiti koji je traže, rastuće po upitu.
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

            std::vector<TopK> heaps(nq, TopK(k));
            std::vector<std::uint32_t> dist(_max_list);
            for (std::size_t c = 0; c < nlist; ++c)
            {
                const std::uint8_t* vectors = _data.data() + _offset[c] * _d;
                const std::int32_t* ids = _ids.data() + _offset[c];
                const std::size_t size = _offset[c + 1] - _offset[c];
                for (std::size_t t = start[c]; t < start[c + 1]; ++t)
                {
                    const std::size_t q = queries_of[t];
                    _batch(q16.data() + q * _d, vectors, size, _d, dist.data());
                    scan_into(heaps[q], dist.data(), ids, size);
                    total_scanned += size;
                }
            }
            for (std::size_t q = 0; q < nq; ++q)
                heaps[q].write_sorted(result.ids.data() + q * k, result.distances.data() + q * k);
        }

        if (scanned != nullptr)
            *scanned = total_scanned;
        return result;
    }
}
