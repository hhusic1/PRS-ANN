# Faza 4: poređenje sa FAISS `IndexIVFFlat` (CPU)

Projekat PRS-ANN, faza 4, 13. 12. 2026. Mjereno na istom računaru i u istim uslovima kao OpenMP faza ([`../openmp/izvjestaj.md`](../openmp/izvjestaj.md)): Intel Core i5-12500H, Best performance, na punjaču. Sve brojke: [`rezultati/faiss.txt`](rezultati/faiss.txt) (sirovi redovi) i [`rezultati/tabele.md`](rezultati/tabele.md).

## Sažetak

- **Ispravnost.** Sa našim centroidima i listama FAISS daje isti recall@10 kao naš kod pri svakom `nprobe` (0,4722 / 0,9324 / 0,9975 / 0,9994) i skenira isti broj vektora. Razlika u vremenu je zato razlika samo u pretrazi (sekcija 3).
- **Glavni rezultat, isti uslovi** (FAISS i naš kod naizmjenično, `nprobe` 32, 1000 upita; sekcija 4):

  | | 1 nit | 16 niti |
  |---|---:|---:|
  | FAISS `IndexIVFFlat` (naše liste) | 4,465 s | 1,548 s |
  | naš `avx2x4` (float) | 3,830 s, **1,17×** brži | 1,533 s, **1,01×** (isto) |
  | naš `u8avx2b` (`uint8`) | 1,531 s, **2,92×** | 0,352 s, **4,40×** |
  | naš `u8avx2bq-liste` | 0,571 s, **7,82×** | 0,132 s, **11,76×** |

- **Zašto:**
  - FAISS sa PyPI za Windows je generički build bez AVX2: L2 udaljenost je SSE sa dva akumulatora i bez FMA, 3× više aritmetičkih instrukcija na isti broj bajtova od `avx2x4` (sekcija 2). Jedno jezgro zato iskoristi manji dio propusnosti memorije: FAISS 82–84 %, `avx2x4` 91–95 %.
  - Sa 16 niti obje float verzije čitaju ~43 GB/s, koliko memorija daje. Brža jezgra tada ne pomaže.
  - `uint8` čita 4× manje bajtova. `liste` uz to čita svaku listu jednom za sve upite koji je traže. FAISS `IndexIVFFlat` skenira upit po upit, u floatu.
- **FAISS `uint8` (`IndexIVFScalarQuantizer`, SQ8 direct)** je u ovom buildu skalarna petlja: 1,9 GB/s na jednoj niti, isto kao naša skalarna `u8`. Sporiji je od FAISS floata pri svakom broju niti, a naš `u8avx2b` je od njega 5,9–6,7× brži (sekcija 8).
- **Izgradnja.** FAISS k-means je na jednoj niti 2,0× brži od našeg najbržeg (3,03 s naspram 5,95 s), jer dodjelu tačaka centroidima radi kao množenje matrica u OpenBLAS-u (AVX2 + FMA). Sa 16 niti je naš brži (1,02 s naspram 1,41 s): FAISS-ova dodjela sa 16 niti ubrza samo 2,2× (sekcija 9).
- **Uslovi mjerenja.** Isti program u razmaku od par minuta varira do 40 % (`avx2x4` sa 1 niti 3,73–5,20 s), zajedno sa propusnošću memorije (`mem-bench` 14,1–18,8 GB/s). Zato su svi omjeri FAISS : naš u zaključcima iz naizmjeničnog mjerenja, a ne iz glavne serije (sekcije 4 i 10).

## 1. Postavka

| | |
|---|---|
| Računar | Intel Core i5-12500H (4 P-jezgra sa HT + 8 E-jezgara = 16 logičkih), 16 GB RAM, Windows 11; Best performance, Energy Saver isključen, napajanje sa punjača (zapisano u zaglavlju [`faiss.txt`](rezultati/faiss.txt), na početku i na kraju serije) |
| FAISS | `faiss-cpu` 1.16.1 sa PyPI (zvanični wheel za Windows, `win_amd64`), Python 3.13, numpy 2.5.5; FAISS se ne linkuje u C++, poziva se iz Pythona |
| Naš kod | `prs_ann.exe omp-bench` iz `build/provjera` (GCC, `-O3 -march=native`, OpenMP), isti binarni fajl kao u OpenMP fazi |
| Skup | SIFT1M: 1.000.000 vektora, d = 128; prvih 1000 upita; k = 10; recall@10 prema `sift_groundtruth.ivecs`, računat kao `recall_at_k` u `src/common/eval.cpp` |
| Indeks | IVF, `nlist` 256 |
| Pretraga | `nprobe` 1, 8, 32, 128; zagrijavanje + 5 ponavljanja, medijan |
| Niti | 1, 4, 8, 16; svaki broj niti u novom procesu sa maskom afiniteta po redoslijedu punjenja iz OpenMP faze ([`maske.txt`](../openmp/rezultati/maske.txt)): 1 = P-jezgro, 4 = sva 4 P-jezgra, 8 = 4 P + 4 E, 16 = sva jezgra (i HT). Za FAISS: `faiss.omp_set_num_threads(n)`, `OMP_NUM_THREADS` i `OPENBLAS_NUM_THREADS` = n |

**Šta je mjereno.**

| ime | šta je | vektori u listama | liste |
|---|---|---|---|
| `faiss` | `IndexIVFFlat`, FAISS sam uči k-means (100.000 vektora iz `sift_learn`, 25 iteracija, isti seed, sve tačke) i puni liste | float32 (512 B) | FAISS-ove |
| `faiss-nasi` | `IndexIVFFlat` sa **našim** centroidima i listama iz sačuvanog indeksa (`sift_ivf_nlist256_seed20261107.bin`, format u `src/common/ivf_io.cpp`), upisanim preko `invlists.add_entries` | float32 (512 B) | **iste kao naše** |
| `faiss-sq8` | `IndexIVFScalarQuantizer`, `QT_8bit_direct`, `by_residual = False`, sa našim listama: FAISS-ov način da čuva uint8 | uint8 (128 B) | iste kao naše |
| `avx2x4` | naša float varijanta: AVX2 + FMA, 4 akumulatora, paralelno po upitima, `dynamic` | float32 | naše |
| `u8avx2b` | naša uint8 varijanta, paralelno po upitima, bez grupisanja | uint8 | naše |
| `u8avx2bq-liste` | naša najbrža: uint8, liste dijele niti, svaka lista se čita jednom za sve upite koji je traže | uint8 | naše |

`faiss-nasi` je glavno poređenje: liste su iste, pa razlika u vremenu dolazi samo od pretrage. Naše varijante su izmjerene ponovo istog dana, sa istim maskama (kontrola, sekcija 10), da poređenje ne zavisi od dana. Za omjere FAISS : naš je uz to urađeno naizmjenično mjerenje (sekcija 4).

Dvije serije:

- **glavna serija** ([`faiss.txt`](rezultati/faiss.txt)): sva tri FAISS indeksa × 4 `nprobe` × 4 broja niti, pa kontrola (naše tri varijante, isto). Daje krive, skaliranje i propusnost (sekcije 5–8);
- **naizmjenično** ([`naizmjenicno.txt`](rezultati/naizmjenicno.txt)): `nprobe` 32, 1 i 16 niti, 3 kruga; u krugu se `mem-bench`, `faiss-nasi` i naše tri varijante smjenjuju svakih par sekundi. Daje omjere u istim uslovima (sekcija 4).

Skripte: [`faiss_mjeri.py`](../../implementacija/scripts/faiss/faiss_mjeri.py) (mjerenje) i [`grafikoni_faiss.py`](../../implementacija/scripts/faiss/grafikoni_faiss.py) (tabele i grafikoni).

## 2. Kakav je FAISS na ovom računaru

Prije mjerenja je provjereno šta tačno radi instalirani FAISS. Tri nalaza objašnjavaju skoro sve rezultate.

**1. Windows wheel je generički build, bez AVX2.**

- `faiss.SIMDConfig.get_level_name()` vraća `NONE`, `has_dynamic_dispatch()` je `False`, a `compiled_simd_levels()` je `0b1` (samo nivo NONE). `get_compile_options()` je prazan.
- Razlog je u konfiguraciji paketa: `pyproject.toml` u FAISS repozitoriju (tag v1.16.1) za Linux i macOS bira `FAISS_OPT_LEVEL = "dd"` (runtime izbor između generic, AVX2 i AVX-512), a za `win32` ga prepisuje na `"generic"` ("no SIMD, use OpenBLAS").
- U mašinskom kodu `faiss.dll` (disasembliran sa `objdump`): od ~1,5 miliona linija samo **114** koriste 256-bitne `ymm` registre, 0 koristi `zmm`, i nema nijedne FMA instrukcije (`vfmadd`). Sve ostalo su 128-bitne SSE instrukcije.
- Funkcija L2 udaljenosti (`fvec_L2sqr<SIMDLevel::NONE>`, izvezen simbol) je MSVC-ova automatska vektorizacija: SSE, 4 floata po instrukciji, **dva akumulatora**, odvojene `subps`, `mulps` i `addps`, pa horizontalni zbir na kraju. Naš `avx2x4` radi 8 floatova po instrukciji, sa 4 akumulatora i FMA (oduzimanje + jedna `vfmadd231ps`).

| | FAISS (Windows wheel) | naš `avx2x4` | naš `u8avx2b` |
|---|---|---|---|
| širina vektora | 128 bita (SSE), 4 floata | 256 bita (AVX2), 8 floatova | 256 bita, 16 vrijednosti kao int16 |
| aritmetičke instrukcije na 16 dimenzija | 12 (4 × `subps`, `mulps`, `addps`) | 4 (2 × `vsubps`, `vfmadd231ps`) | 3 (`vpsubw`, `vpmaddwd`, `vpaddd`) + 2 proširenja uint8 → int16 |
| akumulatora | 2 | 4 | cjelobrojni zbir (tačan) |
| bajtova po vektoru | 512 (float32) | 512 | 128 |

**2. BLAS je jedini dio FAISS-a sa AVX2.** Uz FAISS dolazi `libopenblas.dll` (OpenBLAS 0.3.30, prema skripti `install-openblas.ps1` u FAISS repou), koji sam bira kernel za procesor (AVX2 + FMA). FAISS ga koristi za udaljenosti „mnogo prema mnogo“ (`sgemm`): u k-meansu, u `add` i u grubom kvantizatoru kad je upita dovoljno (`distance_compute_blas_threshold = 128000`, tj. `nx · d ≥ 128000`, za d = 128 to je bar 1000 upita odjednom).

**3. Paralelizacija pretrage je statička podjela upita.** U `IndexIVF::search` (podrazumijevano `parallel_mode = 0`) FAISS uzme `nt = min(omp_get_max_threads(), n)` i u `#pragma omp parallel for` podijeli upite na `nt` **jednakih uzastopnih dijelova** (`i0 = n·slice/nt`). Svaka nit za svoj dio sama radi grubi kvantizator i skeniranje listi (`search_preassigned` sa `do_parallel = false`). To je isto što i naše `static` raspoređivanje po upitima, sa jednim komadom po niti: nema izravnavanja između brzih P-jezgara i sporijih E-jezgara. OpenMP runtime je MSVC-ov `vcomp140.dll` (dolazi uz wheel).

Posljedica za grubi kvantizator: sa 1 niti cijeli batch od 1000 upita ide kroz BLAS (1000 · 128 = 128000, tačno na pragu); sa 4 i više niti svaka nit ima 63–250 upita, ispod praga, pa kvantizator računa `fvec_L2sqr` (SSE) za 256 centroida po upitu. To je zanemarivo (sekcija 7): manje od 1 % vremena pri `nprobe` ≥ 8.

## 3. Ispravnost: iste liste, isti rezultati

| `nprobe` | recall@10 naš kod | recall@10 `faiss-nasi` | skenirano po upitu (naš = `faiss-nasi`) | recall@10 `faiss` (svoj k-means) | skenirano `faiss` |
|---:|---:|---:|---:|---:|---:|
| 1 | 0,4722 | 0,4722 | 4 251 | 0,4947 | 4 337 |
| 8 | 0,9324 | 0,9324 | 33 808 | 0,9379 | 33 510 |
| 32 | 0,9975 | 0,9975 | 130 769 | 0,9983 | 129 329 |
| 128 | 0,9994 | 0,9994 | 492 917 | 0,9994 | 494 811 |

- **`faiss-nasi` je isto što i naš kod**, do četvrte decimale recalla i do jednog vektora u broju skeniranih (FAISS-ov `indexIVF_stats.ndis` naspram našeg brojača). Isti broj skeniranih znači da FAISS-ov grubi kvantizator za svaki upit izabere iste liste kao naš; skeniranje liste je potpuno (Flat), pa nađe iste susjede. Isto važi i za sve naše varijante i za `faiss-sq8`: SIFT vrijednosti su cijeli brojevi 0–255, pa ih `uint8` čuva bez gubitka (OpenMP izvještaj, sekcija 4).
- **`faiss` sa svojim k-meansom ima malo drugačije brojke**, jer ima druge centroide: FAISS bira početne centroide svojim generatorom slučajnih brojeva, pa k-means završi u drugom lokalnom optimumu. Liste su skoro jednako ravnomjerne (imbalance 1,0953, naš 1,0945). Pri `nprobe` 1 FAISS-ovi centroidi daju 2,3 boda više recalla uz 2 % više skeniranih vektora; od `nprobe` 32 razlika je ispod 0,001. To je razlika u k-meansu, ne u pretrazi. Zato je za vrijeme glavno poređenje `faiss-nasi`, a `faiss` je pri istom broju niti u granicama ±4 % od njega (tabela u sekciji 5).

## 4. Glavni rezultat: FAISS i naš kod u istim uslovima

Kontrola je pokazala da se brzina istog programa mijenja u roku od par minuta (sekcija 10). Zato su `faiss-nasi` i naše varijante izmjereni naizmjenično: 3 kruga, u svakom krugu za 1 pa za 16 niti redom `mem-bench`, `faiss-nasi`, `avx2x4`, `u8avx2b`, `u8avx2bq-liste`, svaki u svom procesu sa istom maskom, svaki sa zagrijavanjem i 5 ponavljanja ([`naizmjenicno.txt`](rezultati/naizmjenicno.txt)). Jedan krug traje ~1,5 minute, pa svi u krugu rade u skoro istom stanju računara.

![Vrijeme po krugovima, 1 i 16 niti](slike/07-isti-uslovi.svg)

![Omjer T(FAISS) / T(naša), naizmjenično](slike/04-omjer.svg)

| `nprobe` 32 (medijan 3 kruga) | 1 nit (P-jezgro) | 16 niti |
|---|---:|---:|
| `faiss-nasi` | 4,465 s (224 QPS) | 1,548 s (646 QPS) |
| `avx2x4` | 3,830 s → **1,17×** | 1,533 s → **1,01×** |
| `u8avx2b` | 1,531 s → **2,92×** | 0,352 s → **4,40×** |
| `u8avx2bq-liste` | 0,571 s → **7,82×** | 0,132 s → **11,76×** |
| `mem-bench` | 18,3 GB/s | 41,9 GB/s |

(→ omjer T(`faiss-nasi`) / T(naša); > 1 znači da je naša brža. Rasponi po krugovima su u [`tabele.md`](rezultati/tabele.md), sekcija 7.)

Logički protok float verzija po krugovima (skenirani bajtovi / vrijeme) i udio u propusnosti izmjerenoj u istom krugu:

| krug | `mem-bench` 1 nit | `faiss-nasi` | `avx2x4` | `mem-bench` 16 niti | `faiss-nasi` | `avx2x4` |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 14,1 | 11,9 (84 %) | 12,9 (91 %) | 42,0 | 43,5 (104 %) | 42,4 (101 %) |
| 2 | 18,3 | 15,0 (82 %) | 17,5 (95 %) | 41,0 | 43,1 (105 %) | 43,7 (106 %) |
| 3 | 18,8 | 15,5 (82 %) | 18,0 (95 %) | 41,9 | 43,2 (103 %) | 43,9 (105 %) |

**1 nit: naš float je 1,17× brži.** Liste i bajtovi su isti, pa razlika dolazi iz jezgre udaljenosti:

- FAISS-ova petlja je SSE sa 4 floata po instrukciji, dva akumulatora i odvojenim `subps`, `mulps`, `addps`: 12 aritmetičkih instrukcija na 16 dimenzija. `avx2x4` radi 8 floatova po instrukciji sa FMA: 4 instrukcije (sekcija 2).
- Jedno jezgro ne dostiže propusnost memorije samo od sebe: dobije onoliko koliko zahtjeva za keš-linije uspije držati u letu, a petlja sa 3× više instrukcija po bajtu te zahtjeve šalje sporije. U svakom krugu FAISS dobije 82–84 % izmjerene propusnosti, a `avx2x4` 91–95 %. Omjer 95/82 = 1,16 je skoro tačno izmjereni omjer vremena (1,17).
- Isti obrazac imaju naše float varijante iz OpenMP faze: na jednom P-jezgru skalarni `scalar` iskoristi 40 % propusnosti, a `avx2x4` 105 % (OpenMP izvještaj, sekcija 6). FAISS sa SSE petljom je između njih.
- Oba su ipak vezana za memoriju: u krugu 1, kad je propusnost jednog jezgra pala na 14,1 GB/s (−24 %), FAISS je bio sporiji 27–31 %, a `avx2x4` 36–40 %. Računski ograničene `u8avx2b` (1,487 s) i `liste` (0,574 s) u istom krugu nisu bile sporije.

**16 niti: isto (1,01×).** Obje float verzije čitaju 42–44 GB/s, 101–106 % od `mem-bench`. To je zid memorije ovog računara: `mem-bench` ne dostiže maksimum platforme, koji je VTune izmjerio na 46–47 GB/s (OpenMP izvještaj, sekcija 14.2). Kad 16 niti čeka istu memoriju, broj instrukcija po bajtu više ne odlučuje, pa FAISS-ova sporija jezgra nema posljedica.

**`u8avx2b`: 2,9× (1 nit) i 4,4× (16 niti).**

- 1 nit: `u8avx2b` je računski ograničen (10,5–11,3 GB/s, a sporija memorija u krugu 1 ga nije usporila). Na 16 dimenzija radi 3 cjelobrojne instrukcije i 2 proširenja `uint8` → `int16`, a vektor je 128 umjesto 512 bajtova.
- 16 niti: float verzije stoje na zidu, a `uint8` za isti posao čita 4× manje bajtova. Omjer 4,4 je malo iznad 4 jer `u8avx2b` sa 16 niti dio bajtova čita iz keša (~13 % prema VTune-u, OpenMP sekcija 14.2).

**`u8avx2bq-liste`: 7,8× (1 nit) i 11,8× (16 niti).** Uz 4× manje bajtova, svaka lista se čita jednom za sve upite koji je traže (prosječno 1000 · 32 / 256 = 125 upita po listi pri `nprobe` 32). Iz RAM-a dolazi samo 7–9 % bajtova (OpenMP sekcija 14.2), pa logički protok ide do 112–141 GB/s, daleko iznad zida. FAISS `IndexIVFFlat` to ne radi: `search_preassigned` obrađuje upit po upit, pa se lista od ~2 MB (3 906 vektora × 512 B) iz RAM-a čita posebno za svaki upit koji je traži.

## 5. Skaliranje po broju niti (glavna serija)

![QPS po broju niti, nprobe 32](slike/01-qps-niti.svg)

![Vrijeme pretrage, 1 i 16 niti](slike/03-vrijeme.svg)

| `nprobe` 32, vrijeme s | 1 nit | 4 niti | 8 niti | 16 niti | S(16) |
|---|---:|---:|---:|---:|---:|
| `faiss` | 4,441 | 1,790 | 1,613 | 1,651 | 2,69× |
| `faiss-nasi` | 4,496 | 1,785 | 1,684 | 1,681 | 2,67× |
| `faiss-sq8` | 8,833 | 2,691 | 2,407 | 1,863 | 4,74× |
| `avx2x4` | 5,080 | 1,670 | 1,651 | 1,469 | 3,46× |
| `u8avx2b` | 1,506 | 0,456 | 0,357 | 0,314 | 4,79× |
| `u8avx2bq-liste` | 0,551 | 0,219 | 0,162 | 0,120 | 4,61× |

- **FAISS float staje na 4 niti** (4,50 → 1,79 → 1,68 → 1,68 s). Sa 4 P-jezgra već čita 37,5 GB/s, 92 % propusnosti platforme pri 4 niti (40,7 GB/s, sekcija 6), pa E-jezgra i HT nemaju šta dodati. Isto se dešava našim float varijantama (OpenMP izvještaj, sekcija 5).
- **FAISS skalira više od `avx2x4`** u istim uslovima (S(16) 2,88× naspram 2,50×, sekcija 4), jer kreće od sporijeg T(1), a završava na istom zidu. S(n) ovdje pokazuje koliko je jednoj niti falilo do zida, ne koliko je paralelizacija dobra.
- **Statička podjela upita u FAISS-u ne smeta float pretrazi.** Kad sve niti čekaju memoriju, brzina niti ne zavisi od tipa jezgra. Naše mjerenje raspoređivanja to već pokazuje: `avx2x4` sa 16 niti, `static` 1,3978 s, `dynamic` 1,3981 s (OpenMP izvještaj, sekcija 8).
- **`faiss` i `faiss-nasi`** se razlikuju najviše 4 % (8 niti: 1,613 naspram 1,684 s), u skladu sa 1,1 % manje skeniranih vektora i rasipanjem između mjerenja.
- **Omjeri iz glavne serije nisu omjeri u istim uslovima.** `avx2x4` / `faiss-nasi` je ovdje 0,89× pri 1 niti i 1,14× pri 16 niti, a naizmjenično 1,17× i 1,01×. Razlozi:
  - 1 nit: kontrola je dala `avx2x4` 5,08 s, što odgovara krugu 1 naizmjeničnog mjerenja (5,20 s, `mem-bench` 14,1 GB/s), a ne krugovima 2–3 (3,73–3,83 s). `mem-bench` u kontroli nije mjeren, pa je to zaključak iz poklapanja vremena.
  - 16 niti: isti program se između serija razlikuje više nego FAISS i naš kod u istom krugu: `faiss-nasi` 1,681 s u glavnoj seriji (15:22) i 1,540–1,552 s naizmjenično (15:37–15:40); `avx2x4` 1,469 s (15:25) i 1,527–1,580 s. U glavnoj seriji je `faiss-nasi` mjeren u istom procesu poslije ~1 minute neprekidne pretrage indeksom `faiss`, a naizmjenično kao jedini posao procesa; da li je to uzrok, nije mjereno.

## 6. Propusnost memorije

![Logički protok po broju niti](slike/05-propusnost.svg)

| niti | `mem-bench` (7. 12.) | `faiss` | `faiss-nasi` | `faiss-sq8` | `avx2x4` | `u8avx2b` | `u8avx2bq-liste` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 18,4 | 14,9 | 14,9 | 1,9 | 13,2 | 11,1 | 30,4 |
| 4 | 40,7 | 37,0 | 37,5 | 6,2 | 40,1 | 36,7 | 76,4 |
| 8 | 43,6 | 41,0 | 39,8 | 7,0 | 40,6 | 46,9 | 103,6 |
| 16 | 44,1 | 40,1 | 39,8 | 9,0 | 45,6 | 53,3 | 139,9 |

(GB/s; logički protok = vektori skenirani po upitu × 1000 upita × 512 B za float, odnosno 128 B za `uint8`, podijeljeno vremenom. Glavna serija.)

- **Float, od 4 niti naviše:** FAISS i `avx2x4` čitaju 37–46 GB/s, na zidu memorije. Vrijednost malo iznad `mem-bench` (`avx2x4` 45,6 pri 16 niti) nije keš: VTune je pokazao da `avx2x4` sve čita iz RAM-a, a da `mem-bench` ne dostiže maksimum platforme (OpenMP sekcija 14.2).
- **`avx2x4` sa 1 niti 13,2 GB/s** je mjereno u sporom stanju memorije (sekcija 5); u istim uslovima kao FAISS daje 17,5–18,0 GB/s (sekcija 4).
- **`faiss-sq8`: 1,9–9,0 GB/s**, daleko ispod zida, pa je računski ograničen (sekcija 8).
- **`u8avx2b` 53,3 i `liste` 30–140 GB/s:** iznad zida, jer dio bajtova (kod `liste` preko 90 %) dolazi iz keša (sekcija 4).

## 7. `nprobe`: recall naspram brzine

![recall@10 naspram QPS, 16 niti](slike/02-recall-qps.svg)

QPS sa 16 niti (glavna serija):

| `nprobe` | recall@10 | skenirano | `faiss`* | `faiss-nasi` | `faiss-sq8` | `avx2x4` | `u8avx2b` | `u8avx2bq-liste` | `liste` / `faiss-nasi` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0,4722 | 4 251 | 18 320 | 17 919 | 15 818 | 21 037 | 70 077 | 94 182 | 5,3× |
| 8 | 0,9324 | 33 808 | 2 421 | 2 319 | 2 104 | 2 572 | 12 345 | 27 704 | 11,9× |
| 32 | 0,9975 | 130 769 | 606 | 595 | 537 | 681 | 3 182 | 8 358 | 14,0× |
| 128 | 0,9994 | 492 917 | 163 | 155 | 150 | 178 | 778 | 2 424 | 15,6× |

\* `faiss` ima svoje centroide: recall 0,4947 / 0,9379 / 0,9983 / 0,9994 (sekcija 3).

- **Float pretraga košta srazmjerno skeniranim vektorima.** Od `nprobe` 1 do 128 broj skeniranih vektora raste 116×, a QPS `faiss-nasi` pada 116× (17 919 → 155), `avx2x4` 118×. Cijena po vektoru je stalna, jer je to čitanje memorije.
- **Prednost `liste` raste sa `nprobe`** (5,3× → 15,6×). Što više listi upit traži, to više upita dijeli jednu listu: prosječno 1000 · `nprobe` / 256 = 3,9 / 31 / 125 / 500 upita po listi. Bajt pročitan iz RAM-a se zato koristi više puta.
- **Pri `nprobe` 1 su mjerenja kratka i nemirna.** Sa 4 i više niti cijela pretraga traje 55–75 ms, pa `faiss` i `faiss-nasi`, skoro isti posao, sa 4 niti daju 13 283 i 16 694 QPS (26 % razlike), a `faiss-nasi` sa 8 niti daje manje nego sa 4. Za zaključke se koristi `nprobe` 32.
- **Grubi kvantizator je zanemariv** ([`tabele.md`](rezultati/tabele.md), sekcija 5): najviše 2,3 % vremena pri `nprobe` 1, najviše 0,6 % pri `nprobe` 8 i 0,1 % pri `nprobe` 32. Razlog je omjer posla: kvantizator računa 256 udaljenosti po upitu do centroida koji stoje u kešu (128 KB), a skeniranje 4 251 do 492 917 udaljenosti do vektora iz RAM-a.

## 8. `uint8`: FAISS SQ8 naspram naših varijanti

| `nprobe` 32 | 1 nit | 4 niti | 8 niti | 16 niti |
|---|---:|---:|---:|---:|
| `faiss-nasi` (float) s | 4,496 | 1,785 | 1,684 | 1,681 |
| `faiss-sq8` s | 8,833 | 2,691 | 2,407 | 1,863 |
| `u8avx2b` s | 1,506 | 0,456 | 0,357 | 0,314 |
| `faiss-sq8` GB/s | 1,9 | 6,2 | 7,0 | 9,0 |
| `u8avx2b` / `faiss-sq8` | 5,87× | 5,90× | 6,74× | 5,93× |

(Glavna serija; `faiss-sq8` nije u naizmjeničnom mjerenju.)

- **FAISS SQ8 je sporiji od FAISS floata pri svakom broju niti**, iako čita 4× manje bajtova. U generičkom buildu SQ8 udaljenost je skalarna petlja po komponentama (`DCTemplate<Quantizer8bitDirect<NONE>, SimilarityL2<NONE>>`): za svaku od 128 komponenti pretvori bajt u float, oduzme, kvadrira i sabere. Cjelobrojni AVX2 put (`DistanceComputerByte`) postoji samo za nivoe AVX2, AVX-512 i NEON, a oni u ovom buildu nisu kompajlirani (sekcija 2). Skeniranje ide po 4 vektora (`run_scan_codes4`), ali to ne vektorizuje dimenzije.
- **1,9 GB/s na jednoj niti je isto što i naša skalarna `u8`** (112 QPS, 1,87 GB/s; OpenMP izvještaj, sekcija 7): obje su skalarne petlje sa pretvaranjem bajta, ograničene brojem instrukcija.
- **`u8avx2b` je 5,9× brži na jednoj niti**: 16 komponenti po instrukciji, cjelobrojno (`vpmaddwd`) i tačno.
- **SQ8 skalira 4,74×, ali ga E-jezgra malo pomažu.** Računski ograničen kod bi trebao rasti sa svakim jezgrom. FAISS dijeli upite statički na jednake dijelove (sekcija 2): sa 8 niti E-jezgra dobiju isto upita kao P-jezgra i završe zadnja, pa 4 E-jezgra dodaju samo 12 % (2,691 → 2,407 s). Naš k-means sa `static` raspoređivanjem pokazuje isto (4 → 8 niti: 10,99 → 9,65 s, +14 %). Ovo je tumačenje iz podjele posla; niti nisu praćene.

## 9. Izgradnja indeksa: k-means i punjenje listi

![Izgradnja: k-means i punjenje listi](slike/06-izgradnja.svg)

| niti | FAISS k-means s | naš k-means `avx2x4` s | naš k-means `scalar` s | FAISS punjenje s | naše punjenje `avx2x4` s | naše punjenje `scalar` s |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3,029 | 5,946* | 41,741 | 1,692 | 2,493* | 16,008 |
| 4 | 1,547 | | 10,992 | 1,004 | | 4,120 |
| 8 | 1,817 | | 9,645 | 0,807 | | 3,340 |
| 16 | 1,408 | 1,017 | 6,378 | 0,723 | 0,438 | 2,489 |

(FAISS: jedno mjerenje, 13. 12.; naše: `build-bench`, medijan 2 mjerenja, 7. 12.; \* pod punom maskom, nit je mogla raditi i na E-jezgru. Naš `scalar` je bit-identičan sekvencijalnom i služi kao referenca, ne kao brza verzija.)

FAISS k-means razložen (`Clustering.iteration_stats`, zbir 25 iteracija):

| niti | ukupno s | dodjela tačaka (pretraga) s | ostalo s | udio dodjele |
|---:|---:|---:|---:|---:|
| 1 | 2,989 | 2,772 | 0,169 | 94 % |
| 4 | 1,889 | 1,710 | 0,135 | 93 % |
| 8 | 1,619 | 1,471 | 0,097 | 94 % |
| 16 | 1,409 | 1,243 | 0,097 | 93 % |

- **1 nit: FAISS je 2,0× brži od `avx2x4`.** 94 % k-meansa je dodjela tačaka najbližem centroidu. FAISS je računa kao množenje matrica: ‖x − c‖² = ‖x‖² + ‖c‖² − 2·x·c, a skalarne proizvode za 100.000 × 256 parova računa OpenBLAS `sgemm`, koji ima AVX2 + FMA i u generičkom buildu. 25 iteracija × 100.000 × 256 × 128 × 2 = 164 milijarde operacija za 2,77 s je **59 GFLOP/s**. Naš `avx2x4` računa par po par: za svaku FMA učita i tačku i centroid, pa na kraju horizontalno sabere, ~**27 GFLOP/s** (164 milijarde / 5,95 s). `sgemm` drži blok vrijednosti u registrima i svaku učitanu vrijednost koristi za više FMA, pa ga ograničavaju FMA jedinice, a ne učitavanje.
- **16 niti: naš je brži, 1,02 s naspram 1,41 s.** FAISS-ova dodjela ubrza samo 2,2× (2,77 → 1,24 s). Procjena iz FAISS izvornog koda (nije profilisano): udaljenosti se računaju u blokovima od 4096 tačaka. Za svaki blok ide jedan poziv `sgemm` (paralelan unutar OpenBLAS-a), blok udaljenosti 4096 × 256 (4 MB) se upiše u memoriju, pa se u njemu traži najmanji. To je ~25 poziva po iteraciji, 625 za cijeli k-means, svaki sa svojim pokretanjem i čekanjem niti, i ~100 MB udaljenosti upisanih i ponovo pročitanih po iteraciji. Naš k-means ima jednu paralelnu petlju po tačkama po iteraciji i spaja udaljenost i izbor najmanjeg, bez matrice u memoriji.
- **Redoslijed 4 i 8 niti za FAISS k-means nije pouzdan.** Dva mjerenja istog k-meansa (izgradnja indeksa i razloženi k-means) daju 1,55 i 1,89 s sa 4 niti, 1,82 i 1,62 s sa 8 niti: rasipanje do 18 % je veće od razlike.
- **Punjenje listi** je opet dodjela, sada 1.000.000 vektora (65,5 milijardi operacija u `sgemm`), plus kopiranje vektora u liste. Isti razlog: FAISS 1,69 s naspram našeg `avx2x4` 2,49 s na jednoj niti, a sa 16 niti naš 0,44 s naspram 0,72 s.

## 10. Kontrola: naše varijante danas i 7. 12.

| `nprobe` 32, s | 1 nit danas / 7. 12. | 4 niti | 8 niti | 16 niti |
|---|---:|---:|---:|---:|
| `avx2x4` | 5,080 / 3,463 | 1,670 / 1,565 | 1,651 / 1,429 | 1,469 / 1,388 |
| `u8avx2b` | 1,506 / 1,201 | 0,456 / 0,413 | 0,357 / 0,362 | 0,314 / 0,300 |
| `u8avx2bq-liste` | 0,551 / 0,574 | 0,219 / 0,148 | 0,162 / 0,131 | 0,120 / 0,107 |

Isti binarni fajl, iste maske i isto zapisano stanje računara (Best performance, punjač), a brojke se razlikuju:

- **`avx2x4` sa 1 niti, 5,08 s naspram 3,46 s**, prati propusnost memorije. Naizmjenično 10 minuta kasnije isti program daje 5,20 s kad `mem-bench` pokazuje 14,1 GB/s i 3,73–3,83 s kad pokazuje 18,3–18,8 GB/s (sekcija 4).
- **`u8avx2b` sa 1 niti je danas 1,49–1,59 s u svakom mjerenju**, a 7. 12. 1,20 s (+25 %). Ne zavisi od memorije (u krugu 1 nije bio sporiji). Uzrok nije utvrđen. Moguć je niži takt jezgra, ali takt nije mjeren, a `liste`, koja je takođe računski ograničena, danas nije sporija.
- **Posljedica:** brojke iz različitih dana, pa i iz različitih serija istog dana, ne porede se direktno. Omjeri FAISS : naš u zaključcima su iz sekcije 4, a glavna serija služi za oblik krivih i skaliranje.

## 11. Šta to znači za projekat

- **Float IVF-Flat pretraga:** naš kod je sa jednom niti brži od FAISS-a kakav se dobije na Windowsu, a sa 16 niti su isti, jer obje verzije čitaju koliko memorija daje. Bržu float pretragu na ovom računaru ne daje ni bolja jezgra ni više niti, nego manje bajtova po upitu.
- **Naša prednost je u formatu i redoslijedu, ne u jezgri:** `uint8` (4× manje bajtova, bez gubitka za SIFT) i obrada po listama (lista se čita jednom za sve upite koji je traže). FAISS `IndexIVFFlat` skenira upit po upit, a njegov `uint8` indeks je u ovom buildu skalaran.
- **FAISS je bolji u izgradnji na jednoj niti** zbog BLAS-a. Dodjela tačaka kroz `sgemm` u blokovima koji staju u keš je ideja za naš k-means; nije urađena.
- **Na Linuxu** (`pip install faiss-cpu` sa runtime izborom AVX2/AVX-512) FAISS bi bio brži na jednoj niti i u SQ8. Sa 16 niti float bi očekivano ostao na istom zidu memorije; to ovdje nije mjereno.

## 12. Ograničenja

- **FAISS je ovdje generički build.** Zvanični Windows wheel nema AVX2 (sekcija 2). Na Linuxu isti `pip install faiss-cpu` daje build sa runtime izborom AVX2/AVX-512, u kojem bi FAISS-ova jezgra bila brža, a `faiss-sq8` bi koristio cjelobrojni AVX2 put (`DistanceComputerByte`). To ovdje nije mjereno, pa poređenje važi za FAISS kakav korisnik dobije na Windowsu, ne za FAISS uopšte.
- **FAISS se poziva iz Pythona.** Jedan `index.search` za 1000 upita je jedan poziv u C++. Pretvaranje argumenata i izlazni nizovi (1000 × 10) su reda mikrosekundi, zanemarljivo prema 0,05–33 s pretrage.
- **Mjerenje sa 16 niti je ponovljeno.** U prvom pokretanju je u 15:08 na računaru počeo drugi posao (5 procesa, svaki ~100 % jezgra), pa su redovi sa 16 niti odbačeni i izmjereni ponovo kad je računar bio miran (zapis u [`faiss.txt`](rezultati/faiss.txt)).
- **U istim uslovima (naizmjenično) su samo `faiss-nasi` i naše tri varijante, pri `nprobe` 32 i 1 i 16 niti.** `faiss`, `faiss-sq8`, ostali `nprobe` i 4 i 8 niti su iz glavne serije, gdje se isti program između serija razlikuje do 8 % pri 16 niti i do 36 % pri 1 niti (sekcije 5 i 10).
- **Izgradnja FAISS indeksa** je izmjerena jednom po broju niti (naš `build-bench` je medijan dva mjerenja, 7. 12.).
- **Python okruženje** je napravljeno izvan repoa, jer je putanja radne kopije preduga za `pip` (Windows ograničenje od 260 znakova, a podrška za duge putanje u sistemu nije uključena i nije mijenjana). Na mjerenje to ne utiče.

## 13. Kako ponoviti

Iz korijena repoa, Python sa `faiss-cpu` i `numpy` ([`implementacija/README.md`](../../implementacija/README.md), sekcija 9); računar miran, na punjaču, Best performance:

```powershell
python implementacija/scripts/faiss/faiss_mjeri.py --brzo           # proba (16 niti, nprobe 32, ~20 s)
python implementacija/scripts/faiss/faiss_mjeri.py                  # sve, ~25 min -> docs/faiss/rezultati/faiss.txt
python implementacija/scripts/faiss/faiss_mjeri.py --samo-kmeans    # FAISS k-means razložen (dopisuje)
python implementacija/scripts/faiss/grafikoni_faiss.py              # tabele.md i slike/*.svg (običan Python)
```

Kontrola traži `implementacija/build/provjera/prs_ann.exe` (`bash implementacija/scripts/build-msys2.sh implementacija build/provjera`) i `docs/openmp/rezultati/maske.txt` (`topologija.ps1`).
