# PRS-ANN: paralelni IVF-Flat indeks za približnu pretragu najbližih susjeda

Predmet: Paralelni računarski sistemi. Tim od tri osobe. Tema: Approximate Nearest Neighbor (ANN) indeks i njegova paralelizacija na CPU-u.

Ovaj folder je **finalni, sređeni opis projekta**. Opisuje šta je urađeno, gdje se to nalazi u kodu, kako radi, zašto su donesene baš takve odluke i šta su rezultati. Sirovi rezultati mjerenja (CSV izvještaji VTune-a, logovi, svi grafikoni) i detaljni radni izvještaji su u folderu [`docs/`](../docs/). Ovdje su navedeni samo kad treba dokaz ili detalj.

## Ukratko

Implementiran je **IVF-Flat** indeks (invertovane liste sa originalnim vektorima) u C++20 i ubrzan u tri koraka:

1. **sekvencijalna verzija:** tačna referenca, sa kojom se sve kasnije verzije porede;
2. **SIMD:** AVX2 + FMA funkcije udaljenosti, zatim vektori kao `uint8`, blok-jezgro i grupisanje upita po listi;
3. **OpenMP:** paralelna pretraga, k-means i punjenje listi.

Na kraju je urađeno poređenje sa bibliotekom **FAISS** (`IndexIVFFlat`, CPU) pri istim centroidima i listama.

**Glavni rezultat** (SIFT1M, 1.000.000 vektora, `nlist` 256, `nprobe` 32, 1000 upita, Recall@10 = 0,9975):

| verzija | vrijeme za 1000 upita | ubrzanje |
|---|---:|---:|
| sekvencijalna (`scalar`, 1 nit) | 9,05 s | 1× |
| SIMD float (`avx2x4`, 1 nit) | 3,46 s | 2,6× |
| SIMD `uint8` + grupisanje po listi (`u8avx2bq-liste`, 1 nit) | 0,57 s | 16× |
| isto, OpenMP sa 16 niti | **0,107 s** | **85×** |

Sve verzije daju **identičan rezultat** kao sekvencijalna verzija (svih 1000 upita, ID po ID i udaljenost po udaljenost). Pri istim uslovima naša najbrža verzija je **7,8× (1 nit) i 11,8× (16 niti) brža od FAISS-a** kakav se dobija na Windowsu.

## Sadržaj

| # | Dokument | Šta opisuje |
|---|---|---|
| 1 | [Postavka projekta](01-postavka.md) | tema, IVF-Flat, skupovi podataka, okruženje, računari, način mjerenja |
| 2 | [Sekvencijalna implementacija](02-sekvencijalna-implementacija.md) | svi moduli, provjere ispravnosti, rezultati referentne verzije |
| 3 | [SIMD](03-simd.md) | gdje je bilo vrijeme, varijante udaljenosti, `uint8`, blok-jezgro, grupisanje upita |
| 4 | [OpenMP](04-openmp.md) | šta je paralelizovano i kako, skaliranje, zid memorije, raspoređivanje, k-means |
| 5 | [Poređenje sa FAISS-om](05-faiss.md) | ispravnost i brzina u odnosu na FAISS `IndexIVFFlat` |
| 6 | [Odluke i obrazloženja](06-odluke.md) | sve važnije odluke projekta, na jednom mjestu, sa razlozima |
| 7 | [Zaključak i ograničenja](07-zakljucak.md) | šta je pokazano, šta nije mjereno, šta nije urađeno |
| 8 | [Pokretanje i ponavljanje](08-pokretanje.md) | build, testovi, komande, kako ponoviti mjerenja |
| 9 | [Vodič kroz kod](09-kod.md) | šta je u kojem fajlu, ko koga poziva, najvažniji dijelovi koda sa objašnjenjem |

Kod nije kopiran u ovaj folder, nego je na jednom mjestu, u [`implementacija/`](../implementacija/). Vodič (poglavlje 9) ga povezuje sa opisom. Za predaju se stanje koda i dokumentacije zaključava git tagom.

## Gdje je šta u repozitoriju

```
Projekat 1/
  projekat-1/          ovaj opis (finalna predaja)
  implementacija/      sav kod (CMake projekat)
    include/           zaglavlja
    src/common/        čitanje podataka, ocjena, čuvanje indeksa, mjerni okvir (Lab 1)
    src/distance/      sve verzije funkcije udaljenosti (skalarne i SIMD) i registar
    src/seq/           sekvencijalni IVF-Flat: brute-force, k-means, indeks, uint8 indeks
    src/omp/           OpenMP verzije: pretraga, k-means, punjenje listi, mjerne komande
    src/main.cpp       program prs_ann (sve komande)
    tests/             testovi: test_seq.cpp (ann_tests), test_omp.cpp (ann_omp_tests)
    scripts/           mjerenja, VTune, FAISS, tabele i grafikoni
  docs/                literatura, radni izvještaji po fazama, sirovi rezultati i grafikoni
    vtune/             SIMD faza (VTune analiza)
    openmp/            OpenMP faza i raspoređivanje
    faiss/             poređenje sa FAISS-om
  lab1/                Lab 1 (referenca: mjerni okvir, poravnata memorija, obrazac SIMD varijanti)
```

## Ko je šta radio

| dio | autor |
|---|---|
| sekvencijalna implementacija (čitanje podataka, brute-force, k-means, IVF indeks, pretraga, provjere i testovi) | hhusic |
| SIMD faza, VTune analiza, `uint8` indeks, blok-jezgro, grupisanje upita | khajdar1 |
| OpenMP faza, raspoređivanje, poređenje sa FAISS-om | khajdar1 |
| plan projekta i literatura (`docs/`), plan pretrage po fotografiji | hhusic |
