#pragma once
// OpenMP verzija IVF-Flat indeksa (docs/openmp/dizajn.md). Isti interfejs i
// isti raspored podataka (IvfLists) kao IvfFlatSeq; sekvencijalna verzija
// ostaje referenca.
//  - train: kmeans_train_omp (centroidi bit-identični sekvencijalnim uz l2_scalar),
//  - add: paralelna dodjela, brojanje po niti, sekvencijalan prefix sum i
//    paralelno punjenje u istom redoslijedu kao IvfFlatSeq::add (bit-identične liste),
//  - search: paralelno po upitima (schedule(runtime)).

#include "ivf_index.hpp"
#include "kmeans_omp.hpp"
#include "omp_config.hpp"

namespace ann
{
    class IvfFlatOmp
    {
    public:
        explicit IvfFlatOmp(DistFn dist = l2_scalar, KMeansParams kmeans = {}, OmpConfig omp = {},
                            KMeansLayout layout = KMeansLayout::Padded);

        void set_omp(const OmpConfig& omp) { _omp = omp; }
        const OmpConfig& omp() const { return _omp; }

        KMeansResult train(const FloatMatrix& learn, std::size_t nlist);
        void set_centroids(const FloatMatrix& centroids);
        // Iste provjere kao IvfFlatSeq::set_lists (std::invalid_argument).
        void set_lists(IvfLists lists);
        void add(const FloatMatrix& base);
        SearchResult search(const FloatMatrix& queries, std::size_t k, std::size_t nprobe,
                            std::size_t* scanned = nullptr) const;

        bool is_trained() const { return _lists.centroids.n > 0; }
        const IvfLists& lists() const { return _lists; }

    private:
        DistFn _dist;
        KMeansParams _kmeans;
        OmpConfig _omp;
        KMeansLayout _layout;
        IvfLists _lists;
    };
}
