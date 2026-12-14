# OpenMP faza: plan implementacije

> **Za izvršioca:** potreban je superpowers:executing-plans (ili superpowers:subagent-driven-development). Koraci su u checkbox (`- [ ]`) obliku, za praćenje.

**Cilj:** OpenMP na svim verzijama pretrage (float i `uint8`, `u8avx2bq` u dvije strategije), na k-meansu i izgradnji listi, uz mjerenja i dokumentaciju iz dizajna.

**Arhitektura:**
- Novi kod u `src/omp/` i novim zaglavljima, sa istim interfejsom kao sekvencijalna verzija. Sekvencijalni kod se ne mijenja i ostaje referenca.
- Pretraga je paralelna po upitima, sa `schedule(runtime)`, da se raspoređivanje bira pri pokretanju.
- Nove komande `omp-bench`, `build-bench` i `mem-bench`, PowerShell skripte za seriju mjerenja (maske afiniteta) i Python skripte za tabele i SVG grafikone.

**Tehnologije:** C++20, GCC 13.2 (MSYS2 UCRT64), OpenMP (libgomp, statičko linkovanje), AVX2, PowerShell 5.1, Python 3 (bez dodatnih paketa), Intel VTune 2026.

**Dizajn:** [`docs/openmp/dizajn.md`](dizajn.md); izvršilac čita i njega.

## Globalna ograničenja

- Pretraga: rezultat (ID-evi i udaljenosti) **identičan** sekvencijalnom za svaki broj niti, raspoređivanje i strategiju.
- k-means sa `l2_scalar`: centroidi **bit-identični** sekvencijalnim (`kmeans_train_seq`) za svaki broj niti i raspoređivanje. `objective` može odstupati samo u zadnjim bitima.
- Izgradnja listi (`add`): uz iste centroide `offset`, `list_ids` i `list_data` bit-identični sekvencijalnim.
- Sekvencijalni fajlovi (`src/seq/*.cpp`, `src/distance/*.cpp`) se ne mijenjaju. Zaglavlja smiju dobiti nove deklaracije.
- Program ne sadrži Windows-specifičan kod. Maske afiniteta i topologiju procesora rade skripte.
- Statičko linkovanje (`-static`), OpenMP preko `-fopenmp`. MSVC nije podržan.
- Mjerenja: režim Best performance, na punjaču, bez zahtjevnih programa; stanje se provjerava prije svake serije.
- Osnovna konfiguracija: SIFT1M, `nlist` 256, `nprobe` 32, 1000 upita, k = 10, najmanje 5 ponavljanja.
- Commitovi i PR bez atribucije alata.
- Logička jezgra 0–7 su P-jezgra (provjeriti u zadatku 8 prije mjerenja afiniteta).

## Na šta posebno paziti (Review Focus)

1. **Manje upita nego niti** (1 upit, 8 niti): mora raditi i dati isti rezultat. Test je u zadacima 4 i 5.
2. **Prazne liste i više niti nego listi** (npr. `nlist` 4, 8 niti, strategija po listama): bez pada, isti rezultat. Test je u zadatku 5.
3. **`n` nije djeljivo brojem niti i postoje prazni klasteri** u k-meansu: centroidi bit-identični, premještanje praznih klastera isto kao sekvencijalno. Test je u zadatku 2.
4. **`OMP_NUM_THREADS` postavljen u okruženju:** `OmpConfig::threads > 0` uvijek ima prednost. Test je u zadatku 1.
5. **Ponovljeni pozivi sa različitim brojem niti u istom procesu** (`omp-bench` mijenja broj niti između mjerenja): svaki poziv daje isti rezultat. Test je u zadatku 4.

---

### Zadatak 1: Build, OpenMP konfiguracija i testni program

**Fajlovi:**
- Napraviti: `implementacija/include/omp_config.hpp`, `implementacija/src/omp/omp_config.cpp`
- Napraviti: `implementacija/scripts/build-msys2.sh`: direktan build bez CMake-a, iste zastavice kao `CMakeLists.txt`, plus `-fopenmp` za `src/omp/*.cpp` i za linkovanje. Pravi `prs_ann.exe`, `ann_tests.exe` i `ann_omp_tests.exe`.
- Izmijeniti: `implementacija/CMakeLists.txt`: `find_package(OpenMP REQUIRED)`, `src/omp/*.cpp` u `ann_core`, `target_link_libraries(ann_core PUBLIC OpenMP::OpenMP_CXX)`, novi `add_executable(ann_omp_tests tests/test_omp.cpp)` i `add_test`.
- Napraviti: `implementacija/tests/test_omp.cpp`: isti stil kao `test_seq.cpp` (`expect`, `[ OK ]`/`[FAIL]`, izlazni kod 1 pri grešci); `random_matrix` se kopira iz `test_seq.cpp`.

**Interfejsi koje zadatak pravi:**
```cpp
namespace ann {
    enum class Schedule { Static, Dynamic, Guided };
    struct OmpConfig { int threads = 0; Schedule schedule = Schedule::Static; int chunk = 0; }; // 0: podrazumijevano
    Schedule parse_schedule(std::string_view name);         // "static" | "dynamic" | "guided", inače std::invalid_argument
    const char* schedule_name(Schedule s);
    void apply_omp(const OmpConfig& c);                     // omp_set_num_threads (ako threads > 0) + omp_set_schedule
    std::vector<int> parse_thread_list(std::string_view s); // "1,2,4" ili "1-16"; prazno ili <1 -> std::invalid_argument
}
```

- [ ] **Korak 1: testovi** `test_omp_config`:
  - `parse_schedule("dynamic") == Schedule::Dynamic`;
  - `"nepostoji"` baca izuzetak;
  - `parse_thread_list("1-4") == {1,2,3,4}` i `parse_thread_list("1,2,8") == {1,2,8}`;
  - `"0"` baca izuzetak;
  - poslije `_putenv("OMP_NUM_THREADS=2")` (ili `setenv`), `apply_omp({3, Static, 0})` daje `omp_get_max_threads() == 3`.
- [ ] **Korak 2:** `bash implementacija/scripts/build-msys2.sh implementacija build/provjera` pada na linkovanju (nema implementacije).
- [ ] **Korak 3:** implementacija u `omp_config.cpp`. `apply_omp` za `chunk == 0` daje `omp_set_schedule(kind, 0)`.
- [ ] **Korak 4:** build, pa `./build/provjera/ann_omp_tests.exe` (izlaz 0) i `./build/provjera/ann_tests.exe` (86 OK, 0 FAIL).
- [ ] **Korak 5:** commit "OpenMP: konfiguracija, build i testni program".

### Zadatak 2: Paralelni k-means

**Fajlovi:** napraviti `implementacija/include/kmeans_omp.hpp` i `implementacija/src/omp/kmeans_omp.cpp`; testovi u `tests/test_omp.cpp`.

**Interfejsi:**
- Koristi `KMeansParams`, `KMeansResult`, `kmeans_init_indices`, `nearest_centroid` (`kmeans.hpp`) i `OmpConfig`, `apply_omp` (zadatak 1).
- Pravi:
```cpp
namespace ann {
    enum class KMeansLayout {
        Padded,             // lokalne sume i brojači svake niti u svom bloku, poravnatom na 64 B i dopunjenom do 64 B
        Unpadded,           // sve niti u jednom nizu, blok do bloka, bez dopune
        SharedCounters,     // kao Padded, ali brojač tačaka i zbir funkcije cilja svih niti u jednom zbijenom nizu,
                            // ažuriran za svaku tačku (namjerno lažno dijeljenje)
        SharedCountersPadded // isto, ali svaki element tog niza u svojoj keš liniji
    };
    KMeansLayout parse_layout(std::string_view); // "padded" | "unpadded" | "shared" | "shared-padded"
    KMeansResult kmeans_train_omp(const FloatMatrix& data, const KMeansParams& params,
                                  const OmpConfig& omp, KMeansLayout layout = KMeansLayout::Padded);
}
```

**Algoritam** (jedna iteracija):
1. Paralelna dodjela (`schedule(runtime)`): za svaku tačku `labels[i]` i `dists[i]` sa `nearest_centroid`; lokalne sume i brojači po niti po izabranom rasporedu.
2. Lokalne sume niti se saberu u `sums` u redoslijedu niti 0..T−1 (tačno, jer su vrijednosti cijeli brojevi).
3. Novi centroidi, a za prazne klastere ista logika "najdalja tačka" kao u `kmeans_train_seq` (sekvencijalno, nad cijelim `dists`).
4. `objective` je zbir lokalnih zbirova.

- [ ] **Korak 1: testovi** `test_kmeans_omp_identical`. Podaci: `random_matrix(1001, 16, 5)` (n nije djeljivo brojem niti) i skup sa duplikatima iz `test_kmeans_empty_clusters` (prazni klasteri). Za sve kombinacije `threads ∈ {1, 2, 3, 8}` × `Schedule ∈ {Static, Dynamic}` × sve četiri `KMeansLayout`:
  - centroidi `memcmp == 0` u odnosu na `kmeans_train_seq`;
  - `relocated` i `final_sizes` jednaki;
  - `objective` relativno < 1e-12.

  Testovi `test_kmeans_omp_deterministic` (dva poziva sa istom konfiguracijom daju isto) i `parse_layout` (nepoznato ime baca izuzetak).
- [ ] **Korak 2:** testovi padaju.
- [ ] **Korak 3:** implementacija.
- [ ] **Korak 4:** testovi prolaze; `ann_tests` 86 OK.
- [ ] **Korak 5:** commit "OpenMP: paralelni k-means (rasporedi lokalnih suma)".

### Zadatak 3: `IvfFlatOmp`: train, add, imbalance faktor

**Fajlovi:** napraviti `implementacija/include/ivf_omp.hpp` i `implementacija/src/omp/ivf_omp.cpp`; izmijeniti `implementacija/include/ivf_index.hpp` (samo deklaracija `imbalance_factor`) i dodati `src/omp/imbalance.cpp`; testovi u `tests/test_omp.cpp`.

**Interfejsi:**
- Koristi `IvfLists`, `select_probes` (`ivf_index.hpp`), `kmeans_train_omp` (zadatak 2), `OmpConfig`.
- Pravi:
```cpp
namespace ann {
    double imbalance_factor(const IvfLists& lists); // nlist · Σ|L_i|² / N²; prazan indeks -> std::invalid_argument
    class IvfFlatOmp {
    public:
        explicit IvfFlatOmp(DistFn dist = l2_scalar, KMeansParams kmeans = {}, OmpConfig omp = {},
                            KMeansLayout layout = KMeansLayout::Padded);
        void set_omp(const OmpConfig& omp);
        KMeansResult train(const FloatMatrix& learn, std::size_t nlist);
        void set_centroids(const FloatMatrix& centroids);
        void set_lists(IvfLists lists);  // iste provjere kao IvfFlatSeq::set_lists
        void add(const FloatMatrix& base);
        SearchResult search(const FloatMatrix& queries, std::size_t k, std::size_t nprobe,
                            std::size_t* scanned = nullptr) const; // zadatak 4
        bool is_trained() const;
        const IvfLists& lists() const;
    };
}
```

**Algoritam `add`:**
1. Paralelna dodjela labela.
2. Nit t (statički, uzastopan dio ID-eva) broji `counts_t[c]`.
3. Sekvencijalno: `offset` iz zbira brojača, pa za svaku nit i listu početak `start_t[c] = offset[c] + Σ_{u<t} counts_u[c]`.
4. Paralelno punjenje: svaka nit svoj dio ID-eva upisuje rastućim redom od `start_t[c]`.

Isti raspored kao sekvencijalno, jer su ID-evi svake niti uzastopni i manji od ID-eva sljedeće niti.

- [ ] **Korak 1: testovi**
  - `test_ivf_omp_add_identical`: `random_matrix(1003, 8, 31)`, centroidi iz sekvencijalnog treninga preko `set_centroids`, `threads ∈ {1,2,3,8}`; `offset`, `list_ids` i `list_data` (`memcmp`) jednaki `IvfFlatSeq::add`.
  - `test_ivf_omp_train_identical`: `IvfFlatOmp::train` i `IvfFlatSeq::train` daju bit-identične centroide.
  - `test_imbalance_factor`: 4 liste po 25 vektora daju 1,0; jedna puna lista od 4 daje 4,0; prazan indeks baca izuzetak.
- [ ] **Korak 2:** testovi padaju.
- [ ] **Korak 3:** implementacija (`search` za sada baca `std::logic_error`).
- [ ] **Korak 4:** testovi prolaze.
- [ ] **Korak 5:** commit "OpenMP: IvfFlatOmp (train, paralelno punjenje listi), imbalance faktor".

### Zadatak 4: `IvfFlatOmp::search`, float pretraga po upitima

**Fajlovi:** `implementacija/src/omp/ivf_omp.cpp`; testovi u `tests/test_omp.cpp`.

**Interfejs:** koristi `IvfFlatOmp`. `search` je paralelan po upitima sa `schedule(runtime)` i `_omp` konfiguracijom. Svaka nit ima svoj `TopK` i `probes`, a `scanned` se dobija preko `reduction(+)`.

- [ ] **Korak 1: testovi** `test_ivf_omp_search_identical`. Indeks iz `random_matrix(600, 32, 21)`, 40 upita, 10 listi. Za `DistFn ∈ {l2_scalar, l2_avx2_fma4 (samo uz AVX2)}` × `threads ∈ {1,2,3,8}` × sva tri `Schedule` × slučajevi `(k, nprobe) ∈ {(10,3), (100,1), (10,1000)}`: ID-evi, udaljenosti i `scanned` jednaki `IvfFlatSeq::search` sa istom `DistFn`.
  - Dodatno: 1 upit sa 8 niti (Review Focus 1).
  - Isti objekat, uzastopno 8, pa 2, pa 8 niti, daje svaki put isto (Review Focus 5).
- [ ] **Korak 2:** testovi padaju.
- [ ] **Korak 3:** implementacija.
- [ ] **Korak 4:** testovi prolaze.
- [ ] **Korak 5:** commit "OpenMP: paralelna float pretraga po upitima".

### Zadatak 5: OpenMP pretraga za `uint8` (sve varijante, dvije strategije)

**Fajlovi:**
- izmijeniti `implementacija/include/ivf_u8.hpp` (samo novi `enum` i deklaracija metode);
- napraviti `implementacija/src/omp/ivf_u8_omp.cpp`;
- testovi u `tests/test_omp.cpp`.

**Interfejs:**
```cpp
namespace ann {
    enum class U8GroupStrategy { QueryBlocks, Lists };
    // u IvfFlatU8:
    SearchResult search_omp(const FloatMatrix& queries, std::size_t k, std::size_t nprobe, const OmpConfig& omp,
                            U8GroupStrategy strategy = U8GroupStrategy::QueryBlocks,
                            std::size_t* scanned = nullptr) const;
}
```

**Ponašanje po vrsti indeksa:**
- **Poziv po vektoru ili blok-jezgro bez grupisanja** (`u8`, `u8avx2`, `u8avx2b`): paralelno po upitima, kao u zadatku 4.
- **Grupisano (`u8avx2bq`), `QueryBlocks`:** upiti se podijele u blokove (veličina je izbor izvršioca, npr. `ceil(nq / (4 · niti))`), a blokovi idu `schedule(runtime)`. Unutar bloka se radi isto grupisanje po listama kao sekvencijalno.
- **Grupisano, `Lists`:**
  1. paralelno po upitima: upit u int16 i izbor listi;
  2. sekvencijalno: CSR lista → upiti;
  3. paralelno po listama (`schedule(runtime)`): svaka nit puni svoje heapove po upitu (`T × nq` objekata `TopK`);
  4. paralelno po upitima: spajanje svih heapova niti u konačni `TopK`.

  Rezultat je isti, jer top-k ima strogi poredak.

- [ ] **Korak 1: testovi** `test_ivf_u8_omp_identical`. Isti podaci kao `test_ivf_u8_search` (`test_seq.cpp`), za svaku varijantu iz `u8_distance_variants()` (uz AVX2), oba `U8GroupStrategy`, `threads ∈ {1,2,3,8}`, sva tri `Schedule` i tri slučaja `(k, nprobe)` iz zadatka 4: isto kao `IvfFlatU8::search`.
  - Dodatno: indeks sa `nlist` 4 i jednom praznom listom, 8 niti, strategija `Lists` (Review Focus 2).
  - Dodatno: 1 upit sa 8 niti.
- [ ] **Korak 2:** testovi padaju.
- [ ] **Korak 3:** implementacija.
- [ ] **Korak 4:** testovi prolaze; `ann_tests` 86 OK.
- [ ] **Korak 5:** commit "OpenMP: uint8 pretraga (po upitima, po blokovima upita, po listama)".

### Zadatak 6: Komande `omp-bench`, `build-bench`, `mem-bench`

**Fajlovi:**
- napraviti `implementacija/include/omp_commands.hpp` i `implementacija/src/omp/commands.cpp`;
- izmijeniti `implementacija/src/main.cpp`, samo poziv novih komandi i `print_usage`. Učitavanje indeksa iz `run_ivf_bench` se prenosi u zajedničku funkciju `load_or_build_index` u `commands.cpp`, a `run_ivf_bench` je poziva, uz isto ponašanje.

**Interfejsi:**
```text
prs_ann omp-bench <folder> <nlist> <nprobe> <broj_upita> <ponavljanja> <varijanta> <niti> <raspored> [provjera=1]
  varijanta: imena iz ivf-bench + "u8avx2bq-liste"; niti: "1,2,4" ili "1-16"; raspored: static|dynamic|guided
  za svaki broj niti ispis i red:
  CSV-OMP: varijanta,skup,nlist,nprobe,nq,ponavljanja,niti,raspored,medijan,minimum,qps,skenirano,ns_po_udaljenosti,gbps,recall,identicno
prs_ann build-bench <folder> <nlist> <niti> <raspored> <raspored_suma> [ponavljanja=3] [udaljenost=scalar] [sacuvaj=0]
  raspored_suma: padded|unpadded|shared|shared-padded; mjeri kmeans_train_omp i add na learn/base skupu
  CSV-BUILD: skup,nlist,niti,raspored,raspored_suma,udaljenost,kmeans_s,add_s,imbalance,identicno_sacuvanom,max_razlika
  identicno_sacuvanom: centroidi i liste jednaki sačuvanom indeksu, ako postoji ("-" ako ne postoji)
  max_razlika: najveća apsolutna razlika centroida u odnosu na sačuvani indeks (za avx2x4 k-means; 0 za scalar)
  sacuvaj=1: sačuva indeks pod istim imenom kao ivf-bench, ako ne postoji (za nlist 1024 i 4096)
prs_ann mem-bench <MB> <niti> [ponavljanja=5]
  paralelno čitanje bafera od MB megabajta (AVX2 loadovi i zbir, da se ne izbaci), GB/s po broju niti
  CSV-MEM: mb,niti,medijan_s,gbps
```

- Referenca za `identicno` je `IvfFlatSeq` sa `l2_scalar`, izračunata jednom po pokretanju.
- GB/s pretrage koristi 1 bajt po vrijednosti za `uint8` varijante, a 4 za float (kao `ivf-bench`).

- [ ] **Korak 1:** build; `prs_ann omp-bench data/siftsmall 64 32 100 3 avx2x4 1,4 dynamic` ispisuje dva `CSV-OMP` reda sa `identicno = 100`.
- [ ] **Korak 2:** isto za `u8avx2bq` i `u8avx2bq-liste` sa `1-4`; `build-bench data/siftsmall 64 1,4 static padded` ispisuje `identicno_sacuvanom = da`.
- [ ] **Korak 3:** `mem-bench 512 1,4,8` ispisuje tri reda, a GB/s raste sa brojem niti.
- [ ] **Korak 4:** `ivf-bench data/siftsmall 64 32 100 3 u8avx2bq` daje isto kao prije izmjene; `ann_tests` i `ann_omp_tests` prolaze.
- [ ] **Korak 5:** commit "OpenMP: komande omp-bench, build-bench i mem-bench".

### Zadatak 7: VTune skripta za paralelne verzije

**Fajlovi:** izmijeniti `implementacija/scripts/vtune/collect.ps1`.

Novi parametri:
- `-Threads <int>` (0 = kao do sada: `ivf-bench`, jedno jezgro). Za `> 0` poziva se `omp-bench ... <Threads> <Schedule> 0`.
- `-Mask <hex>`: maska afiniteta; zamjenjuje `-Cpu`.
- `-Schedule` (podrazumijevano `dynamic`).
- analiza `threading` u `-Analyses`.

Imena rezultata: `<varijanta>-omp<Threads>-<analiza>`, a CSV-ovi idu u `docs/openmp/rezultati/vtune/<varijanta>-omp<Threads>/`.

- [ ] **Korak 1:** `-DryRun -Distances avx2x4 -Threads 8 -Mask FF -Analyses threading,uarch-exploration` ispisuje komande sa `omp-bench`, `8 dynamic 0`, `/affinity FF` i rezultatom `avx2x4-omp8-threading`.
- [ ] **Korak 2:** `-DryRun -Distances scalar` (bez `-Threads`) ispisuje iste komande kao prije izmjene.
- [ ] **Korak 3:** commit "VTune skripta: broj niti, maska afiniteta, threading analiza".

### Zadatak 8: Topologija procesora i serija mjerenja

**Fajlovi:** napraviti `implementacija/scripts/openmp/topologija.ps1` i `implementacija/scripts/openmp/mjeri.ps1`.

**`topologija.ps1`:** preko `GetLogicalProcessorInformationEx` (C# `Add-Type`) za svako logičko jezgro ispisuje `EfficiencyClass` i fizičko jezgro. Upisuje `docs/openmp/rezultati/topologija.txt` i maske za redoslijed punjenja "P-jezgra po jedno, E-jezgra, druge niti P-jezgara".

**`mjeri.ps1 -Serija <ime>`** (više imena odvojenih zarezom, ili `sve`). Provjerava režim napajanja i pozadinsko opterećenje kao skripte iz VTune faze, a izlaz piše u `docs/openmp/rezultati/<serija>.txt`. Serije (slova iz dizajna):

| Serija | Sadržaj |
|---|---|
| `skaliranje` (a) | glavne varijante, 1–16 niti, maska po redoslijedu punjenja (jedno pokretanje po n), `dynamic` |
| `skaliranje-os` (a) | iste varijante, puna maska `FFFF`, `omp-bench ... 1-16` |
| `varijante` (b) | sve varijante, 1, 4, 8 i 16 niti |
| `raspored` (c) | glavne varijante, 8 i 16 niti, `static`/`dynamic`/`guided` |
| `afinitet` (d) | glavne varijante; maske samo P (8), P po jedno (4), samo E (8), sve (16) |
| `slabo` (e) | glavne varijante, `broj_upita = 500 · n` |
| `memorija` (f) | `mem-bench 1024 1-16` po istim maskama |
| `nprobe` (h) | glavne varijante, `nprobe ∈ {1,8,32,128}`, 1 i 16 niti |
| `nlist` (i) | `build-bench ... sacuvaj=1` za 1024 i 4096, pa glavne varijante pri 1 i 16 niti |
| `kmeans` (j, k, l) | `build-bench` 1–16 niti, sva četiri rasporeda suma, `static`/`dynamic`, `scalar` i `avx2x4` |

- [ ] **Korak 1:** pokrenuti `topologija.ps1`; provjeriti da su P-jezgra 0–7 i parovi jezgara (zapisati ako nije tako i prilagoditi maske).
- [ ] **Korak 2:** `mjeri.ps1 -Serija skaliranje -DryRun` ispisuje komande sa očekivanim maskama.
- [ ] **Korak 3:** probno `mjeri.ps1 -Serija varijante -Skup siftsmall` na SIFT10K: svaki red ima `identicno` = broj upita.
- [ ] **Korak 4:** commit "OpenMP: topologija i skripta za seriju mjerenja".

### Zadatak 9: Tabele i grafikoni

**Fajlovi:** napraviti `implementacija/scripts/openmp/tabela_omp.py` i `implementacija/scripts/openmp/grafikoni_omp.py`. SVG pomoćne funkcije se uvoze iz `scripts/vtune/grafikoni.py` (`svg`, `tekst`, `naslov`, `legenda`, `traka_h`, `traka_v`, `BOJE`); dodaje se linijski grafikon (linije 2 px, markeri ≥ 8 px, legenda i direktni natpisi za najviše 4 serije).

**Izlaz:** `docs/openmp/rezultati/tabele.md` i `docs/openmp/slike/`:

| Grafikon | Sadržaj |
|---|---|
| `01-ubrzanje-niti.svg` | ubrzanje po nitima za glavne varijante, sa označenim dijelovima P / E / HT |
| `02-efikasnost.svg` | efikasnost po nitima |
| `03-propusnost.svg` | GB/s pretrage po nitima sa krivom `mem-bench` |
| `04-varijante.svg` | sve varijante pri 1, 4, 8 i 16 niti |
| `05-raspored.svg` | `static` / `dynamic` / `guided` |
| `06-afinitet.svg` | P, P po jedno, E, sve |
| `07-slabo-skaliranje.svg` | slabo skaliranje |
| `08-recall-qps.svg` | recall naspram QPS-a |
| `09-nlist.svg` | uticaj `nlist` |
| `10-kmeans.svg` | k-means i izgradnja po nitima |
| `11-lazno-dijeljenje.svg` | četiri rasporeda suma |

Amdahl i Karp–Flatt (`e = (1/S − 1/p) / (1 − 1/p)`) su u tabeli.

- [ ] **Korak 1:** na probnim podacima iz zadatka 8 (SIFT10K) skripte prave sve fajlove bez greške.
- [ ] **Korak 2:** vizuelna provjera u pregledniku (natpisi se ne preklapaju).
- [ ] **Korak 3:** commit "OpenMP: tabele i grafikoni".

### Zadatak 10: Mjerenja na SIFT1M i VTune

Nije kod, nego izvršenje.

- [ ] **Korak 1:** `mjeri.ps1 -Serija sve` na SIFT1M (Best performance, miran računar). Provjeriti da svaki `identicno` red ima 1000 i da je k-means identičan sačuvanom indeksu.
- [ ] **Korak 2:** VTune, koji pokreće korisnik kao administrator: `collect.ps1` za `avx2x4`, `u8avx2b`, `u8avx2bq` i `u8avx2bq-liste` sa `-Threads 8 -Mask FF` i `-Threads 16 -Mask FFFF`, analize `threading,hotspots,uarch-exploration,memory-access`, `-Repeats 12` za `uint8`. Zatim `zastavice.py` za ove rezultate i uklanjanje putanje sesije iz logova.
- [ ] **Korak 3:** tabele i grafikoni iz zadatka 9 na pravim podacima.
- [ ] **Korak 4:** commit "OpenMP: mjerenja SIFT1M i VTune".

### Zadatak 11: Izvještaj, vodič, README

**Fajlovi:** napraviti `docs/openmp/izvjestaj.md`; izmijeniti `docs/vtune/prezentacija.md` (nova sekcija za OpenMP ili link na novi vodič), `implementacija/README.md` (komande, `build-msys2.sh`, `src/omp/`) i `README.md` (stanje faze 3).

**Izvještaj:**
- postavka i topologija;
- po jedna sekcija za svako poređenje a–m: tabela, grafikon i tačan razlog uz brojke;
- ispravnost (identično, bit-identičan k-means);
- VTune prije i poslije (iskorištenost jezgara, zastavice);
- ograničenja i zaključak.

- [ ] **Korak 1:** napisati izvještaj iz stvarnih brojki (bez procjena bez oznake).
- [ ] **Korak 2:** provjeriti da su sve brojke u tekstu jednake onima u `tabele.md` i da u repou nema putanje sesije (`git grep -i claude-data`).
- [ ] **Korak 3:** commit "OpenMP: izvještaj i dokumentacija".
