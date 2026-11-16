#include "ivf_u8.hpp"

#include "distance.hpp"

#include <cmath>
#include <cstring>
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

    IvfFlatU8::IvfFlatU8(const IvfLists& lists, U8DistFn dist)
        : _offset(lists.offset), _ids(lists.list_ids), _d(lists.d()), _dist(dist)
    {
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

        SearchResult result(queries.n, k);
        TopK heap(k);
        std::vector<Neighbor> probes;
        std::vector<std::uint8_t> xq(_d);
        std::size_t total_scanned = 0;

        for (std::size_t q = 0; q < queries.n; ++q)
        {
            const float* x = queries.row(q);
            if (!to_u8_exact(x, _d, xq.data()))
                throw std::invalid_argument("IvfFlatU8::search: upit nije cijeli broj 0..255");

            // Centroidi nisu cijeli brojevi (srednje vrijednosti k-meansa), pa
            // se liste biraju u floatu, istom funkcijom kao skalarna referenca:
            // iste liste, isti redoslijed skeniranja.
            select_probes(x, _centroids, l2_scalar, nprobe, probes);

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

        if (scanned != nullptr)
            *scanned = total_scanned;
        return result;
    }
}
