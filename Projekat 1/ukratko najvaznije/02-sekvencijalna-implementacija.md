# 2. Sekvencijalna implementacija

Sekvencijalna verzija je **referenca** projekta. Svaka kasnija verzija (SIMD, `uint8`, OpenMP, FAISS) mora za iste ulaze dati isti rezultat kao ona. Zato je pisana prvo tačno, a tek onda brzo, i ostala je nepromijenjena do kraja projekta.

## 2.1 Moduli

| dio | fajlovi | šta radi |
|---|---|---|
| podaci | `include/dataset.hpp`, `src/common/dataset.cpp` | `read_fvecs` / `read_ivecs` čitaju SIFT fajlove u `FloatMatrix` / `IntMatrix`: jedan ravan niz `n × d`, red `i` počinje na `data + i·d`. Provjerava se da svi vektori imaju istu dimenziju |
| poravnata memorija | `include/simd_support.hpp` (iz Lab 1) | `AlignedFloats`: niz poravnat na 32 B (širina AVX2 registra). Na Windowsu `_aligned_malloc`, na ostalim sistemima `posix_memalign` |
| mjerni okvir | `include/bench.hpp`, `src/common/bench.cpp` (iz Lab 1) | `perf::measure`: zagrijavanje, ponavljanja, medijan; kontrolni zbir rezultata |
| udaljenost | `include/distance.hpp`, `src/distance/l2_scalar.cpp` | `l2_scalar`: kvadrat L2 udaljenosti, obična petlja, **namjerno bez vektorizacije**. Ostali kod je ne zove direktno, nego preko pokazivača `DistFn` |
| top-k | `include/topk.hpp` | `TopK`: max-heap od k najboljih kandidata; `better`: manja udaljenost je bolja, a pri jednakoj manji ID; `write_sorted` vraća rezultat rastuće, a nedostajuće popuni sa −1 / +∞ |
| brute-force | `include/bruteforce.hpp`, `src/seq/bruteforce_seq.cpp` | `bruteforce_knn`: tačna pretraga, upit prema svakom vektoru baze |
| ocjena | `include/eval.hpp`, `src/common/eval.cpp` | `recall_at_k`; `check_against_groundtruth` (udaljenosti po pozicijama); `check_ivf_lists` (ispravnost listi) |
| k-means | `include/kmeans.hpp`, `src/seq/kmeans_seq.cpp` | `kmeans_init_indices` (početne tačke), `nearest_centroid`, `kmeans_train_seq` |
| IVF indeks | `include/ivf_index.hpp`, `src/seq/ivf_seq.cpp` | `IvfLists` (CSR liste), `IvfFlatSeq` sa `train`, `set_centroids`, `add`, `search`; `select_probes` |
| program | `src/main.cpp` | komande `gt-check`, `kmeans-check`, `ivf-check`, `ivf-search` |
| testovi | `tests/test_seq.cpp` | granični slučajevi koje SIFT podaci ne pokrivaju |

## 2.2 K-means (`train`)

1. **Početni centroidi:** `nlist` različitih tačaka iz `learn` skupa, izabranih generatorom SplitMix64 sa fiksnim seedom (20261107) i djelimičnim Fisher-Yates miješanjem.
2. **25 iteracija**, svaka u dva koraka:
   - **dodjela:** svaka tačka ide najbližem centroidu (`nearest_centroid`; pri jednakoj udaljenosti manji indeks centroida);
   - **ažuriranje:** centroid postaje prosjek svojih tačaka. Sume se vode u `double`.
3. **Prazan klaster:** centroid se premješta na tačku koja je najdalja od svog centroida. Ako je praznih više, redom na sljedeće najdalje.
4. Uz rezultat se vraća ciljna funkcija po iteracijama (zbir kvadrata udaljenosti tačaka do centroida), broj premještenih klastera i veličine klastera.

## 2.3 Liste u CSR rasporedu (`add`)

```
centroids : nlist × d     gdje je koja lista u prostoru
offset    : nlist + 1     lista c zauzima pozicije [offset[c], offset[c+1])
list_data : N × d         svi vektori, poredani lista po lista, u JEDNOM nizu
list_ids  : N             originalni ID vektora na svakoj poziciji
```

Punjenje je **counting sort u tri prolaza**:
1. **dodjela:** za svaki vektor baze najbliži centroid. Ovo je skoro svo vrijeme `add`-a;
2. **brojanje i prefix suma:** koliko vektora ide u koju listu, pa iz toga `offset`;
3. **kopiranje:** svaki vektor i njegov ID na svoje mjesto.

Vektori se obilaze rastućim ID-em, pa su ID-evi u svakoj listi rastući.

## 2.4 Pretraga (`search`)

Za svaki upit:
1. **`select_probes`:** udaljenost upita do svih `nlist` centroida, pa `std::partial_sort` uzme `nprobe` najbližih. Pri jednakoj udaljenosti bira se manji indeks;
2. liste se skeniraju od najbliže: za svaki vektor liste `heap.push(udaljenost, id)`;
3. `write_sorted` upiše k rezultata u red tog upita.

Rubni slučajevi: `nprobe > nlist` se svodi na `nlist`. Ako je kandidata manje od k, ostatak je −1 / +∞.

## 2.5 Provjere ispravnosti

Rad je išao korak po korak, a na sljedeći korak se prelazilo tek kad je prethodna provjera prošla.

| korak | komanda | šta se provjerava | rezultat |
|---|---|---|---|
| 1. čitač i brute-force | `gt-check` | udaljenosti brute-force-a jednake groundtruthu po svih 100 pozicija | SIFT10K: svih 100 upita; SIFT1M: prvih 100 upita |
| 2. k-means | `kmeans-check` | ciljna funkcija nijednom ne raste; nema praznih klastera; isti rezultat u svakom pokretanju i u Debug/Release | prošlo (SIFT10K `nlist` 16/64/128/4096, SIFT1M 256) |
| 3. liste | `ivf-check` | `offset[nlist] == N`; svaki ID tačno jednom; ID-evi rastu u listi; `list_data[p] == base[list_ids[p]]`; svaki vektor u listi najbližeg centroida | prošlo (SIFT1M: najbliži centroid na uzorku od 10.000) |
| 4. pretraga | `ivf-search` | za `nprobe = nlist` udaljenosti jednake groundtruthu **i** rezultat identičan brute-force-u, ID po ID | prošlo (SIFT1M: 1000 / 1000 i 100 / 100 upita) |

Testovi (`ann_tests`) pokrivaju ono što SIFT ne proizvodi:
- **prazni klasteri:** podaci sa duplikatima, uz provjeru da su prazni klasteri zaista nastali;
- **jednake udaljenosti:** d = 4 i vrijednosti 0–255, gdje mnogo vektora ima istu udaljenost;
- **k veće od broja kandidata;**
- **namjerno pokvaren indeks** (pogrešan `offset`, duplikat ID-a, izmijenjen vektor, vektor u pogrešnoj listi). Provjera mora svaku od ovih grešaka otkriti, inače ništa ne dokazuje.

## 2.6 Rezultati referentne verzije

Računar A, na punjaču, 1 nit, `l2_scalar`, SIFT1M, `nlist` 256, 1000 upita, k = 10:

| `nprobe` | Recall@10 | tačan top-k | skenirano po upitu (% baze) | QPS |
|---:|---:|---:|---:|---:|
| 1 | 0,4722 | 84 / 1000 | 4.251 (0,43 %) | 2.286 |
| 8 | 0,9324 | 661 / 1000 | 33.808 (3,38 %) | 314 |
| 32 | 0,9975 | 981 / 1000 | 130.769 (13,08 %) | 83 |
| 128 | 0,9994 | 1000 / 1000 | 492.917 (49,29 %) | 22 |
| 256 = `nlist` | 0,9994 | 1000 / 1000 | 1.000.000 (100 %) | 11 |

Izgradnja: k-means 57 s, punjenje 22 s. Liste imaju 1.026–10.256 vektora (prosjek 3.906), imbalance je 1,095, a liste zauzimaju 516 MB.

**Šta brojke govore:**
- Sa 13 % pregledane baze (`nprobe` 32) pronađe se 99,75 % pravih susjeda, uz **7,6× manje** posla nego kod punog skeniranja.
- **Recall 0,9994 pri `nprobe = nlist` nije greška.** Udaljenosti su jednake groundtruthu u svih 1000 upita, a razlika u ID-evima postoji samo kod jednakih udaljenosti. Groundtruth je tada izabrao drugi ID nego naše pravilo „manji ID”. Isto daje i brute-force.
- **Jedna udaljenost košta ~0,09 µs, svuda isto:** i kad su podaci u kešu (k-means, centroidi) i kad dolaze iz RAM-a (cijela baza). Skalarni kod je dakle ograničen **računanjem**, a ne memorijom. To je bila polazna hipoteza za SIMD fazu, i VTune ju je potvrdio (poglavlje 3).

## 2.7 Odluke i obrazloženja

- **Ravni, poravnati nizovi umjesto `vector<vector<float>>`.** Jedna alokacija, podaci jedan do drugog: brže čitanje, hardversko predučitavanje i SIMD bez skokova.
- **CSR raspored listi.** Svaka lista je jedan kontinuirani komad memorije, pa je pretraga čisto skeniranje niza. To je raspored koji koristi i FAISS.
- **Udaljenost kao pokazivač na funkciju (`DistFn`).** Isti IVF kod radi sa svakom verzijom udaljenosti, pa je SIMD faza samo zamijenila funkciju.
- **Kvadrat L2 udaljenosti, bez korijena.** Korijen ne mijenja poredak susjeda, a košta.
- **Strogi poredak u top-k (manja udaljenost, pa manji ID).** Top-k je tada jedinstven skup, pa redoslijed obrade ne utiče na rezultat. Upravo to je omogućilo da OpenMP i grupisane verzije daju rezultat identičan referenci.
- **Max-heap veličine k.** Novi kandidat se poredi samo sa vrhom (najlošijim od k najboljih), pa se skoro svi kandidati odbace jednim poređenjem.
- **`partial_sort` za izbor listi.** Treba samo `nprobe` od `nlist` centroida, pa je puno sortiranje nepotrebno.
- **SplitMix64 i Fisher-Yates za početne centroide.** `std::uniform_int_distribution` daje različite brojeve u različitim standardnim bibliotekama (Windows / macOS), a jednostavan generator iz Lab 1 ima loše niže bitove. Fisher-Yates garantuje da su početne tačke različite.
- **Fiksnih 25 iteracija, bez kriterija zaustavljanja.** Sve verzije rade isti posao, pa se vremena mogu porediti. Ciljna funkcija se poslije 5. iteracije popravi još samo ~1 %.
- **Sume centroida u `double`.** Kod 100.000 tačaka float bi gubio preciznost. Za cijele brojeve je `double` tačan bez obzira na redoslijed sabiranja, što je kasnije omogućilo bit-identičan paralelni k-means.
- **Prazan klaster na najdalju tačku.** Nema dijeljenja nulom, a najdalja tačka je ona koju trenutni centroidi najlošije opisuju. FAISS umjesto toga dijeli najveći klaster. Obje varijante su uobičajene, a ova je jednostavnija.
- **`-ffp-contract=off` za cijeli projekat.** Kompajler ne smije sam spojiti množenje i sabiranje u FMA. Inače bi skalarni kod na različitim računarima (x86 / ARM) davao različite zadnje bitove.
- **Provjere po udaljenostima, a ne samo po ID-evima.** Kod jednakih udaljenosti redoslijed ID-eva može se legitimno razlikovati, a udaljenosti ne. Za SIFT su udaljenosti tačne, pa se porede na tačnu jednakost.
- **Statičko linkovanje na Windowsu.** Program je bez poruke padao jer je iz putanje (QEMU) učitavao stariju `libstdc++-6.dll`. Statički `.exe` ne zavisi od toga.
