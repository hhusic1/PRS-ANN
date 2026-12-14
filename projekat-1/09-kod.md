# 9. Vodič kroz kod

Kod nije kopiran u ovaj folder. Nalazi se na jednom mjestu, u [`implementacija/`](../implementacija/), da ne bi postojale dvije verzije koje se razilaze. Ovaj vodič navodi šta je u kojem fajlu, ko koga poziva, i izdvaja najvažnije dijelove koda uz objašnjenje. Isječci su skraćeni (`...`), a pun kod je na vezama. Putanje su relativne na `implementacija/`.

## 9.1 Put jednog upita kroz program

Najlakše je kod čitati prateći jedan upit, od komande do rezultata:

```
src/main.cpp              komanda (npr. omp-bench) → poziva funkciju iz src/omp/commands.cpp
src/omp/commands.cpp      učita podatke i sačuvani indeks, izabere varijantu udaljenosti po imenu
src/common/dataset.cpp    read_fvecs: upiti i baza u ravne, poravnate nizove
src/common/ivf_io.cpp     load_ivf_lists: centroidi i CSR liste iz fajla
src/distance/registry.cpp ime ("avx2x4", "u8avx2bq"...) → funkcija udaljenosti
src/omp/ivf_omp.cpp       paralelno po upitima: za upit q ...
src/seq/ivf_seq.cpp         select_probes: nprobe najbližih centroida
src/distance/l2_avx2.cpp    udaljenost upita do svakog vektora izabranih listi (SIMD)
include/topk.hpp            heap čuva k najboljih; write_sorted upiše red q rezultata
src/common/eval.cpp       recall i provjera rezultata naspram reference
```

## 9.2 Fajlovi

### Zajednički dijelovi (`include/`, `src/common/`)

| fajl | šta je u njemu | ko ga koristi |
|---|---|---|
| [`include/simd_support.hpp`](../implementacija/include/simd_support.hpp) | `AlignedFloats`: niz poravnat na 32 B (iz Lab 1, prilagođen za Windows) | svi podaci i liste |
| [`include/bench.hpp`](../implementacija/include/bench.hpp), [`src/common/bench.cpp`](../implementacija/src/common/bench.cpp) | `perf::measure`: zagrijavanje, ponavljanja, medijan (iz Lab 1) | `ivf-bench`, `omp-bench`, `build-bench`, `mem-bench` |
| [`include/dataset.hpp`](../implementacija/include/dataset.hpp), [`src/common/dataset.cpp`](../implementacija/src/common/dataset.cpp) | `FloatMatrix`, `IntMatrix`, `read_fvecs`, `read_ivecs` | sve komande, testovi |
| [`include/eval.hpp`](../implementacija/include/eval.hpp), [`src/common/eval.cpp`](../implementacija/src/common/eval.cpp) | `recall_at_k`, `check_against_groundtruth`, `check_ivf_lists` | komande koraka 1–4, mjerenja |
| [`include/ivf_io.hpp`](../implementacija/include/ivf_io.hpp), [`src/common/ivf_io.cpp`](../implementacija/src/common/ivf_io.cpp) | čuvanje i učitavanje indeksa (format `PRSIVF01`), provjera da indeks pripada bazi | `ivf-bench`, `omp-bench`, FAISS skripta |
| [`include/topk.hpp`](../implementacija/include/topk.hpp) | `Neighbor`, `better` (strogi poredak), `TopK` (heap), `SearchResult` | sve pretrage |

### Funkcije udaljenosti (`src/distance/`)

| fajl | sadržaj | zastavice |
|---|---|---|
| [`l2_scalar.cpp`](../implementacija/src/distance/l2_scalar.cpp) | `l2_scalar`: referenca | `-fno-tree-vectorize` |
| [`l2_unrolled.cpp`](../implementacija/src/distance/l2_unrolled.cpp) | `l2_scalar4`, `l2_scalar8`, `l2_scalar16`: skalarno, više akumulatora | `-fno-tree-vectorize` |
| [`l2_auto.cpp`](../implementacija/src/distance/l2_auto.cpp) | `l2_auto`: kompajler sam vektorizuje | obične |
| [`l2_omp.cpp`](../implementacija/src/distance/l2_omp.cpp) | `l2_omp`: `#pragma omp simd reduction` | `-fopenmp-simd` |
| [`l2_avx2.cpp`](../implementacija/src/distance/l2_avx2.cpp) | `l2_avx2_fma1/4/8/16` (float), `l2_u8_avx2`, `l2_u8_batch_avx2` (`uint8`) | `-mavx2 -mfma`, samo x86 |
| [`l2_u8.cpp`](../implementacija/src/distance/l2_u8.cpp) | `l2_u8_scalar` i registar `uint8` varijanti | `-fno-tree-vectorize` |
| [`registry.cpp`](../implementacija/src/distance/registry.cpp) | registar float varijanti (ime → funkcija), `cpu_has_avx2_fma` | bez AVX2 zastavica |

Zastavice po fajlu su u [`CMakeLists.txt`](../implementacija/CMakeLists.txt) (`set_source_files_properties`).

### Sekvencijalni indeks (`src/seq/`)

| fajl | sadržaj |
|---|---|
| [`bruteforce_seq.cpp`](../implementacija/src/seq/bruteforce_seq.cpp) | `bruteforce_knn`: tačna pretraga |
| [`kmeans_seq.cpp`](../implementacija/src/seq/kmeans_seq.cpp) | `kmeans_init_indices`, `nearest_centroid`, `kmeans_train_seq` |
| [`ivf_seq.cpp`](../implementacija/src/seq/ivf_seq.cpp) | `IvfFlatSeq` (`train`, `set_centroids`, `set_lists`, `add`, `search`), `select_probes` |
| [`ivf_u8.cpp`](../implementacija/src/seq/ivf_u8.cpp) | `IvfFlatU8`: `uint8` kopija listi, `make_ivf_u8`, sekvencijalna pretraga sa grupisanjem |

### OpenMP (`src/omp/`)

| fajl | sadržaj |
|---|---|
| [`omp_config.cpp`](../implementacija/src/omp/omp_config.cpp) | `apply_omp`, `parse_omp_spec`, prepoznavanje E-jezgra |
| [`ivf_omp.cpp`](../implementacija/src/omp/ivf_omp.cpp) | `IvfFlatOmp`: paralelni `add` i float pretraga |
| [`kmeans_omp.cpp`](../implementacija/src/omp/kmeans_omp.cpp) | `kmeans_train_omp`: paralelni k-means, 4 rasporeda suma |
| [`ivf_u8_omp.cpp`](../implementacija/src/omp/ivf_u8_omp.cpp) | `IvfFlatU8::search_omp`: tri strategije, praćenje niti |
| [`imbalance.cpp`](../implementacija/src/omp/imbalance.cpp) | imbalance faktor listi |
| [`commands.cpp`](../implementacija/src/omp/commands.cpp) | `omp-bench`, `build-bench`, `mem-bench` |

### Program, testovi i skripte

| fajl | sadržaj |
|---|---|
| [`src/main.cpp`](../implementacija/src/main.cpp) | sve komande programa `prs_ann` (koraci 1–4, `ivf-bench` i pozivi OpenMP komandi) |
| [`tests/test_seq.cpp`](../implementacija/tests/test_seq.cpp) | `ann_tests` (86 provjera): granični slučajevi, SIMD varijante = referenca, `uint8`, čuvanje indeksa |
| [`tests/test_omp.cpp`](../implementacija/tests/test_omp.cpp) | `ann_omp_tests` (47 testova): identičnost za razne niti, rasporede, komade i strategije |
| [`scripts/vtune/`](../implementacija/scripts/vtune/) | VTune snimanje (`collect.ps1`), tabele, grafikoni, zastavice |
| [`scripts/openmp/`](../implementacija/scripts/openmp/) | serija mjerenja (`mjeri.ps1`), topologija, VTune, tabele, grafikoni |
| [`scripts/faiss/`](../implementacija/scripts/faiss/) | FAISS mjerenje i grafikoni |
| [`scripts/build-msys2.sh`](../implementacija/scripts/build-msys2.sh) | build bez CMake-a, sa istim zastavicama |

## 9.3 Najvažniji dijelovi koda

### Strogi poredak i heap (`include/topk.hpp`)

```cpp
inline bool better(const Neighbor& a, const Neighbor& b)
{
    return a.dist < b.dist || (a.dist == b.dist && a.id < b.id);
}

void push(float dist, std::int32_t id)
{
    const Neighbor candidate{ dist, id };
    if (_heap.size() < _k) { _heap.push_back(candidate); std::push_heap(..., better); }
    else if (better(candidate, _heap.front()))       // vrh = najlošiji od k najboljih
    {
        std::pop_heap(..., better);
        _heap.back() = candidate;
        std::push_heap(..., better);
    }
}
```
Pri jednakoj udaljenosti pobjeđuje manji ID, pa je top-k **jedinstven**, bez obzira na redoslijed kojim kandidati stižu. Na ovome počiva identičnost svih paralelnih i grupisanih verzija. Kandidat lošiji od vrha se odbaci jednim poređenjem.

### Izbor listi i sekvencijalna pretraga (`src/seq/ivf_seq.cpp`)

```cpp
void select_probes(const float* query, const FloatMatrix& centroids, DistFn dist,
                   std::size_t nprobe, std::vector<Neighbor>& probes)
{
    for (c = 0; c < nlist; ++c)
        probes[c] = Neighbor{ dist(query, centroids.row(c), centroids.d), c };
    std::partial_sort(probes.begin(), probes.begin() + nprobe, probes.end(), better);
    probes.resize(nprobe);
}

// IvfFlatSeq::search, za svaki upit q:
select_probes(x, _lists.centroids, _dist, nprobe, probes);
for (const Neighbor& probe : probes)
    for (j = 0; j < list_size(c); ++j)
        heap.push(_dist(x, vectors + j * d, d), ids[j]);   // _dist = izabrana varijanta
heap.write_sorted(result.ids.data() + q * k, result.distances.data() + q * k);
```
Udaljenost je pokazivač na funkciju (`DistFn`), pa isti kod radi sa svakom varijantom: skalarnom, AVX2 ili bilo kojom drugom.

### Skalarna referenca (`src/distance/l2_scalar.cpp`)

```cpp
float sum = 0.0f;
PERF_NO_VECTORIZE
for (std::size_t i = 0; i < d; ++i)
{
    const float diff = a[i] - b[i];
    sum += diff * diff;        // svako sabiranje čeka prethodno: lanac zavisnosti
}
```

### AVX2 + FMA, 4 akumulatora (`src/distance/l2_avx2.cpp`)

```cpp
inline __m256 fma_step(const float* a, const float* b, __m256 acc)
{
    const __m256 diff = _mm256_sub_ps(_mm256_loadu_ps(a), _mm256_loadu_ps(b));   // 8 razlika
    return _mm256_fmadd_ps(diff, diff, acc);                                      // acc += diff²
}

// l2_avx2_fma4: 32 elementa po koraku, 4 nezavisna lanca
for (; i + 32 <= d; i += 32)
{
    acc0 = fma_step(a + i,      b + i,      acc0);
    acc1 = fma_step(a + i + 8,  b + i + 8,  acc1);
    acc2 = fma_step(a + i + 16, b + i + 16, acc2);
    acc3 = fma_step(a + i + 24, b + i + 24, acc3);
}
// zbir akumulatora, horizontalni zbir 8 traka, skalarni ostatak
```

### `uint8` jezgro (`src/distance/l2_avx2.cpp`, `l2_u8_avx2`)

```cpp
const __m256i va   = _mm256_cvtepu8_epi16(_mm_loadu_si128(a + off));   // 16 bajtova → 16 × int16
const __m256i vb   = _mm256_cvtepu8_epi16(_mm_loadu_si128(b + off));
const __m256i diff = _mm256_sub_epi16(va, vb);                         // razlika: -255..255
acc = _mm256_add_epi32(acc, _mm256_madd_epi16(diff, diff));            // kvadrati, zbir parova u int32
```
Sve je cjelobrojno i tačno. Po elementu se čita 1 bajt umjesto 4.

### Blok-jezgro (`src/distance/l2_avx2.cpp`, `l2_u8_batch_avx2`)

```cpp
for (; j + 4 <= count; j += 4)                       // 4 vektora liste odjednom
{
    for (i = 0; i < dv; i += 16)
    {
        const __m256i qq = _mm256_loadu_si256(q + i);  // upit je već int16 (proširen jednom po upitu)
        a0 = u8_step(v0 + i, qq, a0);
        a1 = u8_step(v1 + i, qq, a1);
        a2 = u8_step(v2 + i, qq, a2);
        a3 = u8_step(v3 + i, qq, a3);
    }
    // zajednički horizontalni zbir: tri vphaddd daju sva četiri rezultata
    const __m256i s = _mm256_hadd_epi32(_mm256_hadd_epi32(a0, a1), _mm256_hadd_epi32(a2, a3));
    ...
}
```

### OpenMP: paralelna float pretraga (`src/omp/ivf_omp.cpp`)

```cpp
apply_omp(_omp);                                     // broj niti i raspoređivanje
#pragma omp parallel reduction(+ : total_scanned)
{
    TopK heap(k);                                    // privatno za nit
    std::vector<Neighbor> probes;                    // privatno za nit
#pragma omp for schedule(runtime)
    for (std::size_t q = 0; q < queries.n; ++q)
    {
        select_probes(x, _lists.centroids, _dist, nprobe, probes);
        ... skeniranje listi u heap ...
        heap.write_sorted(...red q...);              // svaka nit piše samo svoje redove
    }
}
```

### OpenMP: paralelni k-means, spajanje suma (`src/omp/kmeans_omp.cpp`)

```cpp
#pragma omp parallel
{
    double* s = local_sums[t];                       // sume ove niti
#pragma omp for schedule(runtime)
    for (std::size_t i = 0; i < n; ++i)
    {
        const std::size_t c = nearest_centroid(data.row(i), centroids, dist, &best);
        ++cnt[c];
        for (j = 0; j < d; ++j) s[c * d + j] += x[j];
    }
}
// spajanje: paralelno po klasterima, ali uvijek redom niti 0, 1, 2 ... → deterministički rezultat
#pragma omp parallel for schedule(static)
for (std::size_t c = 0; c < nlist; ++c)
    for (std::size_t t = 0; t < team; ++t)
        ... sums[c] += local_sums[t][c] ...
```

### OpenMP: paralelno punjenje listi (`src/omp/ivf_omp.cpp`, `add`)

```cpp
#pragma omp parallel for schedule(runtime)           // 1. dodjela
for (i = 0; i < n; ++i) labels[i] = nearest_centroid(base.row(i), centroids, _dist);

#pragma omp parallel
{
    // 2. nit t broji svoje vektore u uzastopnom opsegu ID-eva [begin, end)
    for (i = begin; i < end; ++i) ++cnt[labels[i]];
#pragma omp barrier
#pragma omp single
    { /* 3. prefix suma: početak svake liste i dio svake niti u njoj */ }
    // 4. nit t kopira svoje vektore na svoja mjesta → isti redoslijed kao sekvencijalno
    for (i = begin; i < end; ++i) { pos = cursor[labels[i]]++; memcpy(...); list_ids[pos] = i; }
}
```

### OpenMP: strategija po listama (`src/omp/ivf_u8_omp.cpp`)

```cpp
// obrnuta mapa lista → upiti (jedna nit), pa:
#pragma omp parallel reduction(+ : total_scanned)
{
    std::vector<TopK> heaps(nq, TopK(k));             // heap za svaki upit, u svakoj niti
#pragma omp for schedule(runtime)
    for (std::size_t c = 0; c < nlist; ++c)           // niti dijele LISTE
        for (svaki upit q koji traži listu c)
        {
            _batch(q16 + q * d, vectors, size, d, dist);   // blok-jezgro
            scan_into(heaps[q], dist, ids, size);          // cjelobrojni filter, pa heap
        }
    // implicitna barijera: svi heapovi su popunjeni
#pragma omp for schedule(static)
    for (std::size_t q = 0; q < nq; ++q)              // spajanje heapova svih niti za upit q
        ...
}
```

### Registar varijanti (`src/distance/registry.cpp`, `src/distance/l2_u8.cpp`)

```cpp
{ "scalar",  l2_scalar,     false },
{ "avx2x4",  l2_avx2_fma4,  true  },                   // true: traži AVX2 + FMA
...
{ "u8avx2b",  nullptr, true, l2_u8_batch_avx2, false }, // blok-jezgro, bez grupisanja
{ "u8avx2bq", nullptr, true, l2_u8_batch_avx2, true  }, // blok-jezgro + grupisanje po listi
```
Program bira varijantu po imenu iz komandne linije. Prije upotrebe provjeri da procesor ima AVX2 i FMA (`cpu_has_avx2_fma`).
