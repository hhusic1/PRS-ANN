# 4. OpenMP: paralelizacija na više jezgara

Poslije SIMD faze jedno jezgro je bilo ili ograničeno memorijom (float verzije) ili brzo računalo (grupisane `uint8` verzije). Sljedeći korak je bio **više jezgara**: više jezgara znači i više računanja i više istovremenih zahtjeva prema memoriji. OpenMP je dodan na **sve** što je urađeno do tada: pretragu za svih 15 varijanti udaljenosti, k-means i punjenje listi.

Detaljni radni izvještaji: [`docs/openmp/izvjestaj.md`](../docs/openmp/izvjestaj.md) i [`docs/openmp/raspored.md`](../docs/openmp/raspored.md). Sirovi rezultati: [`docs/openmp/rezultati/`](../docs/openmp/rezultati/).

## 4.1 Postavka

- **Računar B** (Intel i5-12500H), režim Best performance, na punjaču.
- **SIFT1M, `nlist` 256, `nprobe` 32, 1000 upita, k = 10.** Isti sačuvani indeks kao u SIMD fazi. Indeksi za `nlist` 1024 i 4096 napravljeni su paralelnim k-meansom.
- **Zagrijavanje i 5 ponavljanja, medijan.** Za `nprobe`/`nlist` 3 ponavljanja, za k-means 2.
- **Redoslijed punjenja jezgara** (maska afiniteta, `start /affinity`). Svaka nova nit dodaje što više snage:
  1. niti 1–4: po jedna na svako P-jezgro;
  2. niti 5–12: E-jezgra;
  3. niti 13–16: druga nit na P-jezgrima (hyper-threading).

  Zato sve krive skaliranja imaju tri dijela: strm rast do 4 niti, sporiji do 12 i skoro ravno do 16.

## 4.2 Gdje je kod i kako se poziva

Sav paralelni kod je u `implementacija/src/omp/`. Sekvencijalni kod (`src/seq/`) je netaknut i služi kao referenca.

| fajl | sadržaj |
|---|---|
| `include/omp_config.hpp`, `src/omp/omp_config.cpp` | `OmpConfig` (broj niti, raspoređivanje, veličina komada, broj blokova po niti); `parse_omp_spec`; `apply_omp`; prepoznavanje E-jezgra |
| `include/ivf_omp.hpp`, `src/omp/ivf_omp.cpp` | `IvfFlatOmp`: paralelni `add` i paralelna float pretraga; isti interfejs kao `IvfFlatSeq` |
| `include/kmeans_omp.hpp`, `src/omp/kmeans_omp.cpp` | `kmeans_train_omp`: paralelni k-means, 4 rasporeda lokalnih suma |
| `src/omp/ivf_u8_omp.cpp` | `IvfFlatU8::search_omp`: paralelna `uint8` pretraga, tri strategije, praćenje niti |
| `src/omp/imbalance.cpp` | imbalance faktor listi |
| `src/omp/commands.cpp` | komande `omp-bench`, `build-bench`, `mem-bench` |
| `tests/test_omp.cpp` | 47 testova (`ann_omp_tests`) |

Tok poziva za pretragu:
```
prs_ann omp-bench <skup> <nlist> <nprobe> <upita> <ponavljanja> <varijanta> <niti> <raspored>
 └─ run_omp_bench                              (src/omp/commands.cpp)
     ├─ parse_omp_spec("dynamic:1/4")          → OmpConfig
     ├─ učitavanje sačuvanog indeksa (ivf_io); referenca IvfFlatSeq(l2_scalar)
     ├─ float varijanta  → IvfFlatOmp::search           (src/omp/ivf_omp.cpp)
     │      apply_omp → paralelno po upitima → select_probes(fn) + fn(upit, vektor) za svaki vektor
     ├─ uint8 varijanta  → make_ivf_u8 → IvfFlatU8::search_omp   (src/omp/ivf_u8_omp.cpp)
     │      apply_omp → priprema upita (paralelno) → po upitima | po blokovima | po listama
     └─ perf::measure + poređenje sa referencom + praćenje niti
```

Tok poziva za izgradnju:
```
prs_ann build-bench ... → run_build_bench
 └─ IvfFlatOmp(udaljenost, k-means, OmpConfig, raspored suma)
     ├─ train → kmeans_train_omp      (paralelna dodjela tačaka, spajanje suma)
     └─ add                            (paralelna dodjela, brojanje, prefix suma, kopiranje)
```

**Podešavanje niti i raspoređivanja.** `apply_omp` poziva `omp_set_num_threads` i `omp_set_schedule(vrsta, komad)`, a sve paralelne petlje imaju `schedule(runtime)`. Raspoređivanje, veličina komada i broj blokova biraju se iz komandne linije, npr. `dynamic`, `dynamic:16` ili `dynamic/8`, bez ponovnog kompajliranja.

## 4.3 Šta je paralelizovano i kako

### Float pretraga: paralelno po upitima (`IvfFlatOmp::search`)
```cpp
#pragma omp parallel reduction(+ : total_scanned)
{
    TopK heap(k);                   // privatno za nit
    std::vector<Neighbor> probes;   // privatno za nit
#pragma omp for schedule(runtime)
    for (q = 0; q < nq; ++q) { izbor listi; skeniranje; upis u red q rezultata }
}
```
Niti dijele **upite**. Svaka ima svoj heap i svoj niz izabranih listi i piše samo u svoj red rezultata. Indeks se samo čita, pa **nema zaključavanja**. `reduction` sabira broj skeniranih vektora. Isti pristup koristi FAISS.

### `uint8` pretraga (`IvfFlatU8::search_omp`)
**Priprema, paralelno po upitima:**
- svaki upit se pretvori u bajtove (i u 16-bitni oblik za blok-jezgro);
- izaberu mu se liste i zapamte.

Ako upit nije cijeli broj 0–255, nit postavi zastavicu (`#pragma omp atomic write`). Izuzetak ne smije izaći iz paralelnog dijela koda, pa se greška baci poslije njega.

Zatim jedna od tri strategije:

| strategija | varijante | jedinica posla | kako |
|---|---|---|---|
| **po upitima** | `u8`, `u8avx2`, `u8avx2b` | jedan upit (1000 iteracija) | kao float pretraga |
| **po blokovima upita** | `u8avx2bq` | blok upita (`blokova_po_niti × niti`, podrazumijevano 4 po niti) | nit uzme blok i obrađuje listu po listu za sve upite bloka koji je traže |
| **po listama** | `u8avx2bq-liste` | jedna lista (256 iteracija) | jedna nit napravi mapu „lista → upiti”; niti dijele liste; svaka nit ima heap za svaki upit; na kraju se heapovi istog upita iz svih niti spoje (paralelno po upitima) |

Kod strategije po listama svaka lista se pročita **jednom za sve upite**, bez obzira na broj niti. Dvije barijere osiguravaju da su svi heapovi popunjeni prije spajanja i da nijedna nit ne obriše svoje heapove dok ih druge čitaju.

### Paralelni k-means (`kmeans_train_omp`)
- U svakoj iteraciji svaka nit ima **svoje** sume (`double`) i brojače po klasteru.
- `omp for` po tačkama: za svaku tačku najbliži centroid i dodavanje u sume te niti.
- **Spajanje suma** ide paralelno po klasterima, ali **uvijek istim redoslijedom niti** (0, 1, 2...). Pošto su SIFT vrijednosti cijeli brojevi, centroidi su **bit-identični** sekvencijalnim.
- Prazni klasteri se obrađuju sekvencijalno, isto kao u originalu.
- Četiri rasporeda suma u memoriji služe za eksperiment lažnog dijeljenja (4.10).

### Paralelno punjenje listi (`IvfFlatOmp::add`)
1. `omp for`: svaki vektor baze dobije najbliži centroid;
2. svaka nit dobije **uzastopan opseg ID-eva** i prebroji svoje vektore po listama;
3. barijera, pa jedna nit (`omp single`) izračuna prefix sumu: gdje počinje svaka lista i, unutar nje, dio svake niti;
4. svaka nit upiše svoje vektore na svoja mjesta.

Nit 0 ima najmanje ID-eve, nit 1 sljedeće itd., pa su liste **identične** sekvencijalnim.

### Mjerne komande
- `omp-bench`: pretraga;
- `build-bench`: k-means i punjenje listi;
- `mem-bench`: čisto čitanje bafera od 1 GB (`parallel for reduction`, `dynamic` sa komadima od 256 KB), kao mjera propusnosti memorije računara.

### Gdje OpenMP-a nema
- sekvencijalni kod (referenca);
- izbor listi unutar jednog upita (`partial_sort`), jer radi unutar niti tog upita;
- male prefix sume i obrnuta mapa;
- učitavanje fajlova.

## 4.4 Ispravnost

- **Pretraga:** 270 mjerenja na SIFT1M (1000 upita, svih 10 ID-eva i udaljenosti) i dodatnih 72 u mjerenju raspoređivanja. **Sva su identična** sekvencijalnoj verziji, za svaki broj niti, raspoređivanje, veličinu komada i strategiju.
- **Zašto može biti identično:** upiti su nezavisni, a top-k ima strogi poredak. Ni redoslijed obilaska listi ni spajanje heapova ne mijenjaju rezultat.
- **k-means i liste** sa skalarnom udaljenošću su bit-identični sekvencijalnom indeksu u sva 32 mjerenja.
  - **Izuzetak** je k-means sa `avx2x4` udaljenošću, koji daje malo drugačije centroide. AVX2 sabira drugim redoslijedom, a tačka skoro jednako daleko od dva centroida tada promijeni dodjelu. Recall indeksa je ipak isti: 0,9976 naspram 0,9975.
- **Testovi:** 47 OpenMP testova (`ann_omp_tests`) i 86 sekvencijalnih (`ann_tests`), svi prolaze.

## 4.5 Jako skaliranje (isti posao, više niti)

![Ubrzanje po broju niti](../docs/openmp/slike/01-ubrzanje-niti.svg)

| varijanta | 1 nit | S(4), samo P | S(12), + E | S(16), + HT | Amdahl f (n = 2–4) |
|---|---:|---:|---:|---:|---:|
| `scalar` | 9,05 s | 3,88× | 6,25× | 6,46× | 0,007 |
| `avx2x4` | 3,46 s | 2,21× | 2,45× | **2,50×** | 0,228 |
| `u8avx2b` | 1,20 s | 2,91× | 3,87× | 4,01× | 0,126 |
| `u8avx2bq` | 0,57 s | 3,29× | 3,74× | 3,92× | 0,105 |
| `u8avx2bq-liste` | 0,57 s | 3,88× | 4,94× | **5,38×** | 0,017 |

- **`scalar` skalira skoro idealno na P-jezgrima** (3,88× na 4, efikasnost 0,97), jer je na jednom jezgru ograničen računanjem.
- **`avx2x4` skoro ne skalira (2,50×).** Već sa jednom niti čita 19,3 GB/s, koliko jedno jezgro uopšte može dobiti iz RAM-a.
  - Amdahlov f = 0,228 **nije serijski kod**: dio koji se ne ubrzava je dijeljena propusnost memorije.
  - Sa 16 niti `scalar` i `avx2x4` traju isto (1,40 s i 1,39 s), jer su obje udarile u isti zid.
- **`u8avx2bq-liste` je najbrža: 0,107 s sa 16 niti, 85× brže od sekvencijalnog `scalar`.**
- **Amdahl i Karp–Flatt se računaju samo iz n = 2–4.** Formula pretpostavlja jezgra iste snage, a od 5. niti dolaze sporija E-jezgra.

## 4.6 Zid memorije

| niti | `mem-bench` | `scalar` | `avx2x4` | `u8avx2b` | `u8avx2bq-liste` |
|---:|---:|---:|---:|---:|---:|
| 1 | 18,4 GB/s | 7,4 | 19,3 | 13,9 | 29,2 |
| 4 | 40,7 | 28,7 | 42,8 | 40,6 | 113,2 |
| 16 | 44,1 | 47,8 | 48,2 | 55,9 | 157,0 |

![Propusnost](../docs/openmp/slike/03-propusnost.svg)

- **Računar daje najviše ~45–48 GB/s.** Poslije 4 P-jezgra raste još samo ~10 %.
- **Float verzije staju na zidu.** Sa 16 niti svih 10 float varijanti daje ~690–727 upita u sekundi, bez obzira koliko su brze na jednoj niti. Kad je granica memorija, SIMD na više jezgara ne donosi ništa.
- **Grupisane `uint8` verzije „čitaju” i do 157 GB/s.** To je **logički** protok: lista se iz RAM-a pročita jednom, a iz keša se koristi za sve upite. VTune potvrđuje da kod `u8avx2bq-liste` iz RAM-a dolazi samo 7–9 % bajtova.

**Glavna pouka:** više jezgara pomaže samo dok ima memorije za sve njih. Da bi pomoglo i dalje, treba čitati manje bajtova (`uint8`) i svaki pročitani bajt iskoristiti više puta (grupisanje po listi).

## 4.7 Raspoređivanje: `static`, `dynamic` ili `guided`

Kako se iteracije dijele među nitima:
- **`static`:** prije petlje svaka nit dobije jednak uzastopni dio.
- **`static:1` (kružno):** unaprijed, ali na preskok (nit i dobije iteracije i, i + n, i + 2n...).
- **`dynamic:c`:** nit koja završi uzme sljedećih c iz zajedničkog brojača.
- **`guided:c`:** kao `dynamic`, ali je komad = preostalo / broj niti, tj. prvo veliki, pa sve manji (najmanje c).

**Rezultat** (16 niti, `u8avx2bq-liste`, medijan 3 naizmjenična pokretanja): `dynamic` 0,118 s · `dynamic:4` +2,7 % · `guided` +5,6 % · `dynamic:16` +10,2 % · `static` +10,5 % · `static:1` +14,1 %. `dynamic` sa komadom 1 je najbrži **u svih 6 mjerenih slučajeva** (3 varijante × 8 i 16 niti).

![Raspoređivanje i veličina komada](../docs/openmp/slike/14-komad.svg)

**Zašto: dva izvora neravnoteže.** Petlja traje koliko i nit koja zadnja završi.
1. **Iteracije nisu jednake.** Upit prođe kroz 32 liste, pa se razlike uprosječe (najteži upit ima 1,17× prosjeka). Lista nosi „veličina × broj upita koji je traže”, a velike liste su i češće tražene, pa se razlike množe: **najteža lista ima 2,5× prosjeka**.
2. **Niti nisu jednako brze.** Sa 16 niti 8 radi na E-jezgrima. Kod koda koji računa (`-liste`) P-nit je **~1,7× brža** od E-niti. Kod koda koji čeka memoriju (`u8avx2b`) razlike skoro nema (~1,1×).

![Šta radi svaka nit](../docs/openmp/slike/16-niti.svg)

**Šta radi svaki raspored** (praćenje niti: koliko vremena niti čekaju na kraju petlje, `-liste`, 16 niti):
- **`static`: 16–21 %.** Svaka nit dobije 16 listi, bez obzira koliko su teške i na kojem je jezgru.
- **`dynamic`: 3–4 %.** Brže niti same uzmu više (P-niti 19–23 liste, E-niti 8–16), a na kraju nit kasni najviše jednu iteraciju. Uzimanje iteracije košta ~0,1 µs, a iteracija traje ~5–7 ms, pa je trošak ispod 0,01 %.
- **`guided`: 9–10 %.** Prvi krug podijeli ~66 % posla u velikim komadima (16, 15, 15... listi), prije nego što se zna ko je brz i šta je teško. Kad veliki komad zapadne E-nit, ona završi zadnja. U sva 3 pokretanja zadnja je bila E-nit sa 13–15 listi.
- **Prevelik komad šteti:** `dynamic:64` kod `u8avx2bq` cijelu petlju da jednoj niti (0,73 s umjesto 0,15 s).

**Broj blokova kod `u8avx2bq`** je kompromis. Više blokova daje bolju podjelu, a manje blokova veću ponovnu upotrebu liste. Sa 1 blokom po niti jednu učitanu listu dijeli 8 upita (umjesto 2,5), iz listi se čita 2,0 GB umjesto 6,5 GB, i pretraga je **18 % brža** (16 niti), iako niti više čekaju na kraju.

![Broj blokova](../docs/openmp/slike/15-blokovi.svg)

**Preporuka:**
- sve petlje pretrage: `dynamic` sa komadom 1;
- komada mora biti bar nekoliko puta više nego niti;
- za `u8avx2bq` 1–2 bloka po niti. Podrazumijevano je ostalo 4, da glavni rezultati ostanu uporedivi.

## 4.8 Hibridni procesor i hyper-threading

- **Jedno E-jezgro vrijedi ~0,5 P-jezgra za skalarni kod** (8 E-jezgara ≈ 4 P-jezgra sa HT), a **~0,3 za AVX2 `uint8`** kod. E-jezgro 256-bitne instrukcije izvršava kao dvije 128-bitne polovine. Ovo su procjene iz omjera vremena.
- **Hyper-threading pomaže samo kodu koji čeka unutar jezgra:**
  - `scalar` +12 % (čeka zavisna sabiranja);
  - `u8avx2b` +18 % (čeka keš);
  - `avx2x4` −2 % (memorija je već puna);
  - `-liste` +2 % (jezgro je već potpuno zauzeto).
- **Bez maske afiniteta Windows lošije raspoređuje:** `scalar` sa 4 niti daje 2,41× umjesto 3,88×, jer ne zna da prvo treba popuniti P-jezgra.

## 4.9 Slabo skaliranje, `nprobe` i `nlist`

- **Slabo skaliranje** (500 upita po niti): efikasnost `scalar` sa 16 niti je 0,36, skoro ista kao kod jakog skaliranja (0,40). Granica dakle nije serijski kod, nego hardver: sporija E-jezgra, dijeljena memorija i HT. Da je granica serijski kod, slabo skaliranje bi ga sakrilo (Gustafson).
- **`nprobe`:** recall je isti za sve varijante i broj niti. Najbrže uz recall ≥ 0,99 je `u8avx2bq-liste` sa `nprobe` 32: **9.792 upita u sekundi** sa 16 niti.
- **`nlist`** 256 / 1024 / 4096 (`nprobe` 32):
  - recall 0,9975 / 0,9744 / 0,9136;
  - imbalance 1,095 / 1,161 / 1,397;
  - k-means sa 16 niti 6,4 / 21,9 / 100,2 s;
  - `avx2x4` ubrzava tačno koliko manje čita (729 → 2.762 → 9.105 upita u sekundi), što je još jedan dokaz da je vezan za memoriju.

![Recall i QPS po nprobe](../docs/openmp/slike/08-recall-qps.svg)

## 4.10 K-means, punjenje listi i lažno dijeljenje

| niti | k-means | ubrzanje | punjenje listi | ubrzanje |
|---:|---:|---:|---:|---:|
| 1 | 41,7 s | 1,00× | 16,0 s | 1,00× |
| 4 | 11,0 s | 3,80× | 4,1 s | 3,89× |
| 5 | 13,9 s | 3,01× | 5,0 s | 3,23× |
| 16 | 6,4 s | 6,55× | 2,5 s | 6,43× |

(Skalarna udaljenost, rezultat bit-identičan sekvencijalnom.)

- **Peta nit usporava.** Uz `static` svaka nit dobije isti broj tačaka, a iteracija čeka najsporiju nit, a to je nit na E-jezgru.
- **K-means sa `avx2x4` i 16 niti traje 1,02 s:** 41× brže od sekvencijalnog k-means-a.
- **Lažno dijeljenje** (niti pišu u istu keš liniju, pa je procesor stalno prebacuje između jezgara) **nema mjerljiv efekat**, ni u namjerno naivnoj verziji. Jedna tačka košta ~16,7 µs računanja, a prebacivanje keš linije ~100 ns, što je ispod 1 %.

## 4.11 VTune pri 8 i 16 niti

- **Niti stvarno rade:** od 16 niti u prosjeku radi 13,4–14,8.
- **`avx2x4` sa 16 niti:** P-jezgra rade koristan posao u samo 9 % vremena, a DRAM Bound je 72 %. Više niti samo duže čeka isti RAM.
- **`u8avx2bq-liste`:** koristan posao (Retiring) 76 %, a iz RAM-a dolazi 7–9 % bajtova. Ograničena je računanjem, a ne memorijom.
- **Grupisane varijante gube 1,5–2 niti na čekanje na kraju**, jer je jedinica posla krupna. Ovo je bio povod za posebno mjerenje raspoređivanja (4.7).

## 4.12 Odluke i obrazloženja

- **Paralelizacija po upitima.** Upiti su nezavisni, pa nema zaključavanja ni dijeljenog stanja koje se mijenja. Rezultat je identičan za svaki broj niti. Isti izbor koristi FAISS.
- **Privatni heap po niti.** Zajednički heap bi tražio zaključavanje za svakog kandidata.
- **Dvije strategije za grupisanje (po blokovima i po listama).** Po listama svaka lista se čita jednom bez obzira na broj niti, ali je posao po listi vrlo nejednak, a heapove treba spojiti. Po blokovima nema spajanja, ali je ponovna upotreba manja kad blokova ima mnogo. Mjerene su obje.
- **`schedule(runtime)` na svim petljama.** Raspoređivanje, veličina komada i broj blokova se mijenjaju pri pokretanju, pa se sve mjeri istim programom, bez ponovnog kompajliranja.
- **`dynamic` sa komadom 1 kao preporuka.** Najbrži u svim mjerenim slučajevima. Jedini rješava oba izvora neravnoteže (nejednake liste i nejednaka jezgra), a trošak je zanemariv prema iteraciji od nekoliko milisekundi.
- **Lokalne sume po niti u k-means-u, spojene fiksnim redom.** Rezultat ne zavisi od broja niti ni od raspoređivanja. Za cijele brojeve je i bit-identičan sekvencijalnom. Ugrađena `reduction` nad nizom ne bi garantovala redoslijed.
- **Uzastopni opsezi ID-eva u paralelnom `add`.** Tako je redoslijed u listama isti kao u sekvencijalnoj verziji (rastući ID), a liste su identične.
- **Prefix suma ostaje sekvencijalna.** Ima samo 256 brojeva, pa je paralelizacija ne bi ubrzala.
- **Maske afiniteta i redoslijed punjenja jezgara (P, pa E, pa HT).** Bez toga bi vrijeme zavisilo od toga gdje Windows stavi niti, a krive se ne bi mogle tumačiti.
- **Amdahl i Karp–Flatt samo iz n = 2–4.** Formule pretpostavljaju jednaka jezgra, a od 5. niti dolaze E-jezgra.
- **Tri naizmjenična pokretanja za raspoređivanje.** Isto mjerenje u različitim pokretanjima razlikuje se i do 11 %, jer Windows svaki put drugačije rasporedi niti. Naizmjeničnost osigurava da spore promjene stanja računara pogode sve kombinacije jednako.
- **Podrazumijevana 4 bloka po niti zadržana** iako je 1–2 brže. Glavni rezultati ostaju uporedivi, a promjena je jedna vrijednost (`blocks_per_thread`).
