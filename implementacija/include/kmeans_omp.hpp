#pragma once
// Paralelni k-means (OpenMP), docs/openmp/dizajn.md.
//
// Ista inicijalizacija, isti broj iteracija i isto rješavanje praznih
// klastera kao kmeans_train_seq. Dodjela tačaka ide paralelno; svaka nit
// sabira svoje tačke u lokalne sume (double) i brojače, a na kraju iteracije
// se lokalne sume saberu u fiksnom redoslijedu niti.
//
// Za cjelobrojne podatke (SIFT: 0..255) su sve sume u double tačne bez obzira
// na redoslijed sabiranja, pa su centroidi BIT-IDENTIČNI sekvencijalnim za
// svaki broj niti i svako raspoređivanje (provjera u tests/test_omp.cpp).
// Ciljna funkcija (objective) sabira float udaljenosti drugim redoslijedom,
// pa smije odstupati u zadnjim bitima.

#include "kmeans.hpp"
#include "omp_config.hpp"

#include <string_view>

namespace ann
{
    // Raspored lokalnih podataka niti (eksperiment lažnog dijeljenja, dizajn §3).
    enum class KMeansLayout
    {
        Padded,               // sume i brojači svake niti u svom bloku, poravnatom na 64 B i dopunjenom do 64 B
        Unpadded,             // sve niti u jednom nizu, blok do bloka, bez poravnanja i dopune
        SharedCounters,       // kao Padded, ali brojač tačaka i zbir ciljne funkcije svih niti su u jednom
                              // zbijenom nizu i ažuriraju se za svaku tačku (namjerno lažno dijeljenje)
        SharedCountersPadded  // isto, ali svaki element tog niza u svojoj keš liniji (64 B)
    };

    // "padded" | "unpadded" | "shared" | "shared-padded"; inače std::invalid_argument.
    KMeansLayout parse_layout(std::string_view name);
    const char* layout_name(KMeansLayout layout);

    KMeansResult kmeans_train_omp(const FloatMatrix& data, const KMeansParams& params, const OmpConfig& omp,
                                  KMeansLayout layout = KMeansLayout::Padded);
}
