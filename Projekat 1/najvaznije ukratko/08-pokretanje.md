# 8. Pokretanje i ponavljanje rezultata

Detaljno uputstvo za instalaciju (Windows, macOS, Linux) i rješenja čestih problema su u [`implementacija/README.md`](../implementacija/README.md). Ovdje je kratak put od preuzetog koda do rezultata. Sve komande se pokreću iz foldera `implementacija/`, osim gdje piše drugačije.

## 8.1 Preduslovi

- **Windows:** MSYS2 UCRT64 sa GCC-om, CMake-om i Ninjom (`C:\msys64\ucrt64\bin` u putanji). Ne MSVC.
- **Podaci** sa [corpus-texmex](http://corpus-texmex.irisa.fr/): `siftsmall.tar.gz` i `sift.tar.gz`, raspakovani u `implementacija/data/siftsmall/` i `implementacija/data/sift/`.
- **Python** (samo za skripte): numpy, matplotlib, faiss-cpu.
- **Mjerenja:** laptop na punjaču, režim Best performance, zatvoreni ostali programi.

## 8.2 Build i testovi

```bash
cmake -S . -B build/Release -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/Release
./build/Release/ann_tests          # sekvencijalni dio, SIMD varijante, uint8, čuvanje indeksa
./build/Release/ann_omp_tests      # OpenMP: identičnost za razne niti, rasporede i strategije
```

Oba programa moraju završiti sa „SVI TESTOVI PROSLI”.

Alternativa bez CMake-a, koju je koristio drugi računar za mjerenja (iz foldera `Projekat 1/`):
```bash
bash implementacija/scripts/build-msys2.sh implementacija build/provjera
```

## 8.3 Provjera ispravnosti (koraci 1–4)

```bash
./build/Release/prs_ann gt-check data/siftsmall          # brute-force = groundtruth
./build/Release/prs_ann kmeans-check data/siftsmall 64   # ciljna funkcija ne raste, nema praznih klastera
./build/Release/prs_ann ivf-check data/siftsmall 64      # ispravne CSR liste
./build/Release/prs_ann ivf-search data/siftsmall 64     # recall po nprobe; nprobe = nlist identično brute-force-u
```

Očekivano za `ivf-search data/siftsmall 64`: Recall@10 0,5630 / 0,9770 / 1,0000 / 1,0000 i „PROSLO”.

## 8.4 Mjerenje pretrage

**Jedna nit, izbor varijante udaljenosti** (SIMD faza). Prvo pokretanje napravi i sačuva indeks:
```bash
./build/Release/prs_ann ivf-bench data/sift 256 32 1000 5 avx2x4
```
Varijante: `scalar`, `scalar4`, `scalar8`, `scalar16`, `auto`, `omp`, `avx2`, `avx2x4`, `avx2x8`, `avx2x16`, `u8`, `u8avx2`, `u8avx2b`, `u8avx2bq`.

**Više niti** (OpenMP faza):
```bash
./build/Release/prs_ann omp-bench data/sift 256 32 1000 5 u8avx2bq-liste 1,4,8,16 dynamic
```
- `niti`: lista (`1,4,8,16`) ili opseg (`1-16`);
- `raspored`: `static`, `dynamic` ili `guided`, opciono sa veličinom komada i brojem blokova po niti, npr. `dynamic:4` ili `dynamic/1`;
- svako mjerenje poredi rezultat sa sekvencijalnom referencom i prekida se ako nije identičan.

**Izgradnja indeksa i propusnost memorije:**
```bash
./build/Release/prs_ann build-bench data/sift 256 1,16 dynamic padded 2 scalar
./build/Release/prs_ann mem-bench 1024 1,4,16
```

Na hibridnom Intel procesoru mjerenja treba vezati za jezgra (`start /affinity <maska>`). Maske i redoslijed punjenja pravi skripta `scripts/openmp/topologija.ps1`.

## 8.5 Ponavljanje svih mjerenja iz izvještaja

| faza | komande (iz foldera `Projekat 1/`) | rezultati |
|---|---|---|
| SIMD i VTune | `powershell -ExecutionPolicy Bypass -File implementacija\scripts\vtune\collect.ps1 -Distances scalar,avx2x4` (kao administrator), pa `python implementacija/scripts/vtune/tabela.py` i `grafikoni.py` | `docs/vtune/rezultati/`, `docs/vtune/slike/` |
| OpenMP | `powershell -ExecutionPolicy Bypass -File implementacija\scripts\openmp\mjeri.ps1 -Serija sve`, pa `python implementacija/scripts/openmp/tabela_omp.py` i `grafikoni_omp.py` | `docs/openmp/rezultati/`, `docs/openmp/slike/` |
| raspoređivanje | `mjeri.ps1 -Serija komad,blokovi,ponovljeno` | `docs/openmp/rezultati/` |
| FAISS | `python implementacija/scripts/faiss/faiss_mjeri.py`, pa `grafikoni_faiss.py` | `docs/faiss/rezultati/`, `docs/faiss/slike/` |

Serija OpenMP mjerenja traje ~1,5 h, raspoređivanje ~25 min, a FAISS ~25 min.
