# 3. SIMD: ubrzanje jednog jezgra

SIMD (Single Instruction, Multiple Data) znači da jedna instrukcija obradi više brojeva odjednom. AVX2 registar ima 256 bita: 8 floatova ili 16 brojeva od 16 bita. Ova faza je urađena **na osnovu mjerenja**. Prvo je izmjereno gdje se gubi vrijeme, zatim su napravljene verzije koje razdvajaju moguće uzroke, a na kraju je izmjereno šta je usko grlo poslije optimizacije.

Detaljni radni izvještaj: [`docs/vtune/izvjestaj.md`](../docs/vtune/izvjestaj.md). Sirovi VTune izvještaji: [`docs/vtune/rezultati/`](../docs/vtune/rezultati/).

## 3.1 Postavka

- **Računar B** (Intel i5-12500H). Proces je vezan za jedno **P-jezgro**, jer ista pretraga na E-jezgru traje 2,3× duže.
- **SIFT1M, `nlist` 256, `nprobe` 32, 1000 upita, k = 10.** Po upitu se pregleda 130.769 vektora, tj. ~64 MB, više nego što staje u L3 keš (18 MB). Analiza tako vidi stvarno ponašanje memorije.
- **Isti sačuvani indeks** za sve verzije (komanda `ivf-bench`, čuvanje u `src/common/ivf_io.cpp`).
- **Mjerenje:** zagrijavanje, 5 ponavljanja, medijan. Uz svako mjerenje rezultat se poredi sa skalarnom referencom (ID-evi i udaljenosti).
- **Alat:** Intel VTune Profiler, tri analize po verziji:
  - *Hotspots:* u kojoj funkciji je vrijeme;
  - *Microarchitecture Exploration:* kako procesor troši taktove;
  - *Memory Access:* koliko se čeka na keš i RAM.

## 3.2 Početno stanje: gdje je vrijeme i zašto

- **84–94 % vremena pretrage** troši jedna funkcija: `l2_scalar`.
- **Ne čeka se memorija:** Memory Bound ~6 %, DRAM ~4 %. Program čita samo 5,7 GB/s.
- **Petlja traje tačno 2 takta po elementu**, koliko traje jedno sabiranje u floatu. Svako `sum += razlika²` čeka rezultat prethodnog (**lanac zavisnosti**).
- **Sav posao je skalaran:** udio vektorskih FP instrukcija je 0 %, a za svaki element izvrši se 7 instrukcija.

Asembler petlje pokazuje oba uzroka:
```asm
loop:  vmovss  xmm0, [rcx+rax*4]          ; a[i]
       vsubss  xmm0, xmm0, [rdx+rax*4]    ; a[i] - b[i]
       add     rax, 1
       cmp     r8, rax
       vmulss  xmm0, xmm0, xmm0           ; razlika²
       vaddss  xmm1, xmm1, xmm0           ; sum += ...   <- čeka prethodni sum
       jne     loop
```

Dvije hipoteze su dakle: **(1) zavisnost podataka** i **(2) skalarni kod**.

## 3.3 Varijante udaljenosti: svaka mijenja jednu stvar

Sve varijante su u `src/distance/`, **svaka u svom fajlu sa svojim zastavicama kompajlera** (obrazac iz Lab 1, `CMakeLists.txt`). Bira se imenom preko registra (`src/distance/registry.cpp`).

| varijanta | fajl, zastavice | kako nastaje SIMD | akumulatora | šta testira |
|---|---|---|---|---|
| `scalar` | `l2_scalar.cpp`, `-fno-tree-vectorize` | nikako (referenca) | 1 | početno stanje |
| `scalar4`, `scalar8`, `scalar16` | `l2_unrolled.cpp`, `-fno-tree-vectorize` | nikako | 4 / 8 / 16 | samo uklanjanje lanca zavisnosti |
| `auto` | `l2_auto.cpp` | kompajler sam (`-O3 -march=native`, bez `-ffast-math`) | 1 | koliko kompajler može bez pomoći |
| `omp` | `l2_omp.cpp`, `-fopenmp-simd` | `#pragma omp simd reduction(+:sum)` | 1 vektorski | vektorizacija uz dozvolu promjene redoslijeda sabiranja |
| `avx2`, `avx2x4`, `avx2x8`, `avx2x16` | `l2_avx2.cpp`, `-mavx2 -mfma` | ručno, AVX2 + FMA intrinzici | 1 / 4 / 8 / 16 vektorskih | SIMD sa jednim i sa više lanaca |

Jezgro AVX2 varijanti (8 floatova po koraku, FMA = množenje i sabiranje u jednoj instrukciji):
```cpp
diff = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
acc  = _mm256_fmadd_ps(diff, diff, acc);     // acc += diff * diff
```
`avx2x4` ima četiri nezavisna akumulatora (32 elementa po koraku), pa četiri lanca idu kroz procesor istovremeno. Na kraju se akumulatori saberu, a 8 traka registra se sabere u jedan broj (horizontalni zbir).

**Zašto `auto` skoro ne pomaže:** kompajler kaže da je petlju vektorizovao, ali bez `-ffast-math` ne smije promijeniti redoslijed sabiranja floatova. Zato vektorski računa samo razlike i kvadrate, a sabira ih i dalje jedno po jedno, pa lanac ostaje. `#pragma omp simd reduction` mu eksplicitno dozvoljava sabiranje po trakama, i tek tada nastaje pravi vektorski akumulator.

## 3.4 Rezultati: vrijeme

SIFT1M, 1000 upita, `nprobe` 32, jedno P-jezgro, režim Energy Saver:

| varijanta | vrijeme | ns po udaljenosti | GB/s | ubrzanje |
|---|---:|---:|---:|---:|
| `scalar` | 11,74 s | 89,6 | 5,7 | 1,00× |
| `scalar4` | 8,35 s | 63,7 | 8,0 | 1,41× |
| `auto` | 9,32 s | 71,2 | 7,2 | 1,26× |
| `omp` | 5,54 s | 42,3 | 12,1 | 2,12× |
| `avx2` | 5,11 s | 39,0 | 13,1 | 2,30× |
| `avx2x4` | 4,92 s | 37,5 | 13,6 | **2,39×** |

Isto, kad su podaci u kešu (SIFT10K, indeks od 5 MB): `avx2x4` je **6,06×** brži od `scalar` (14,4 naspram 87,1 ns po udaljenosti).

Kontrolno mjerenje u režimu Best performance: sve verzije su 1,3–1,4× brže, poredak je isti, a `avx2x4` je 2,52× brži od `scalar` na SIFT1M. Recall@10 je u svim varijantama isti (0,9975), a rezultati su identični, ID po ID.

![Ubrzanje po varijanti](../docs/vtune/slike/09-ubrzanje.svg)

**Šta se vidi:**
1. **Obje hipoteze su tačne.** Samo uklanjanje lanca (`scalar4`) daje 1,4×, a SIMD daje mnogo više.
2. **SIMD pomaže tek kad se razbije lanac sabiranja:** `auto` 1,26×, a `omp` 2,12×.
3. **`omp simd` je praktično jednak ručnom AVX2 sa jednim akumulatorom** (u kešu 17,3 naspram 17,2 ns). Direktiva je dovoljna za pravi SIMD.
4. **Četiri akumulatora dodatno pomažu u kešu (+19 %), a iz RAM-a skoro ništa (+4 %).** Iz RAM-a granica više nije računanje.

## 3.5 Novo usko grlo: memorija jednog jezgra

VTune poslije optimizacije (`scalar` → `avx2x4`):
- **instrukcija po elementu:** 7,12 → **0,89** (8× manje);
- **udio vektorskih FP instrukcija:** 0 → 38 %;
- **Memory Bound:** 6 → **42 %**, a DRAM Bound 4 → **44 %**. Unutar toga 91 % otpada na propusnost memorije.

![Top-down prije i poslije](../docs/vtune/slike/10-top-down.svg)

Jedno jezgro iz RAM-a ne dobije više od **~13,6 GB/s** (18,7 GB/s u režimu Best performance), a ista funkcija iz keša čita 35 GB/s. Jedno jezgro ima ograničen broj istovremenih zahtjeva prema memoriji, a procesor bi mogao računati ~10× brže nego što memorija dostavlja podatke.

![Propusnost: RAM naspram keša](../docs/vtune/slike/11-propusnost.svg)

**Zaključak:** dalje ubrzanje ne dolazi od bržeg računanja, nego od **manje bajtova po upitu** ili od **više jezgara**. Zato slijede tri poboljšanja i OpenMP faza.

## 3.6 Razmotavanje na 8 i 16 akumulatora

Pitanje: da li još više nezavisnih lanaca pomaže?

| varijanta | SIFT1M ubrzanje | SIFT10K (keš) ubrzanje |
|---|---:|---:|
| `scalar4` / `scalar8` / `scalar16` | 1,52× / **1,89×** / 1,73× | 1,74× / 1,63× / 1,23× |
| `avx2x4` / `avx2x8` / `avx2x16` | 3,65× / **3,79×** / 3,44× | 5,23× / **6,40×** / 4,14× |

(Jedno pokretanje u režimu Best performance, ubrzanje prema `scalar` iz istog pokretanja.)

![Razmotavanje](../docs/vtune/slike/13-razmotavanje.svg)

- **Najbolje je 8 akumulatora**, ali iz RAM-a dobitak je mali (+4 %), jer koči memorija.
- **16 akumulatora je sporije svuda.** x86 sa AVX2 ima 16 vektorskih registara, a sa 16 akumulatora nema mjesta za učitane vrijednosti. Kompajler zato jedan akumulator drži na steku i u svakom koraku ga čita i piše. VTune to pokazuje direktno: Store Bound 13,3 % (kod `avx2x8` 0 %).

## 3.7 Poboljšanje 1: vektori kao `uint8`

**Ideja:** SIFT vrijednosti su cijeli brojevi 0–255, pa stanu u jedan bajt **bez ikakvog gubitka**. Vektor ima 128 B umjesto 512 B, a jedan upit čita 16,7 MB umjesto 67 MB.

**Implementacija** (`include/ivf_u8.hpp`, `src/seq/ivf_u8.cpp`, jezgro u `src/distance/l2_avx2.cpp`):
- `IvfFlatU8` je kopija istih listi u bajtovima. Pri pravljenju (`make_ivf_u8`) provjerava se da je svaka vrijednost cijeli broj 0–255, inače se baca izuzetak;
- izbor listi ostaje isti kao u referenci (`l2_scalar` do float centroida), jer centroidi nisu cijeli brojevi;
- jezgro `l2_u8_avx2`:
  - 16 bajtova se proširi u 16-bitne brojeve (`_mm256_cvtepu8_epi16`);
  - oduzme se (`_mm256_sub_epi16`);
  - `_mm256_madd_epi16` kvadrira razlike i sabere ih u parovima u 32 bita;
  - 4 akumulatora, 64 elementa po koraku;
- udaljenost je cijeli broj ispod 2²⁴, pa je tačna, a rezultat je identičan referenci.

| SIFT1M (Best performance) | vrijeme | ubrzanje prema `scalar` | prema `avx2x4` |
|---|---:|---:|---:|
| `scalar` | 8,73 s | 1,00× | |
| `avx2x4` | 3,34 s | 2,61× | 1,00× |
| **`u8avx2`** | **1,36 s** | **6,42×** | **2,45×** |

Iz RAM-a je dobitak velik, jer je memorija bila granica. U kešu je samo 1,11×, jer tamo memorija nije kočila. Memorijske VTune zastavice su nestale, a koristan posao (Retiring) je porastao sa 28 na 60 %.

![uint8](../docs/vtune/slike/14-uint8.svg)

## 3.8 Poboljšanje 2: blok-jezgro (`u8avx2b`)

Poslije `uint8` VTune je pokazao dva izvora troška: samo jezgro (80 instrukcija po vektoru) i petlju pretrage oko njega (50 instrukcija po vektoru: poziv funkcije za svaki vektor, pretvaranje u float, heap).

Blok-jezgro `l2_u8_batch_avx2`:
- **jedan poziv za cijelu listu**, umjesto poziva za svaki vektor;
- **upit se u 16-bitni oblik pretvori jednom po upitu**, a ne u svakom koraku;
- **4 vektora odjednom**, sa zajedničkim horizontalnim zbirom;
- **filter prije heapa:** kandidati se jednim cjelobrojnim poređenjem sa najlošijim od k (`TopK::full`, `TopK::worst`) odbace prije ubacivanja u heap.

Instrukcija po vektoru je oko 2× manje (~130 → 64), ali vrijeme je palo samo 1,24× (1,25 → 1,00 s). Posla je upola manje, a isti bajtovi i dalje dolaze iz RAM-a, pa memorija ponovo postaje veći dio vremena. Memorijske zastavice su se vratile.

## 3.9 Poboljšanje 3: grupisanje upita po listi (`u8avx2bq`)

**Ideja:** umjesto da svaki upit sam čita svoje liste, **svaka lista se pročita jednom za sve upite koji je traže**:
1. za sve upite se izaberu liste;
2. napravi se obrnuta mapa „lista → upiti koji je traže”;
3. svaka lista se obradi jednom za sve svoje upite.

Prosječna lista (3.906 vektora × 128 B = 0,5 MB) staje u L2 keš jezgra, pa se iz RAM-a učita jednom, a ne ~125 puta. Za 1000 upita iz RAM-a ide ~128 MB umjesto ~16,7 GB.

Redoslijed obilaska je drugačiji, ali je **rezultat isti**, jer top-k ima strogi poredak. **Ograničenje:** svi upiti moraju biti poznati unaprijed (paketna obrada). To ubrzava propusnost (upiti u sekundi), ali ne skraćuje odgovor na jedan upit.

| SIFT1M, jedno pokretanje (Best performance) | vrijeme | od `scalar` | od `avx2x4` |
|---|---:|---:|---:|
| `scalar` | 9,57 s | 1,00× | |
| `avx2x4` | 3,15 s | 3,04× | 1,00× |
| `u8avx2` | 1,25 s | 7,68× | 2,52× |
| `u8avx2b` | 1,00 s | 9,54× | 3,14× |
| **`u8avx2bq`** | **0,49 s** | **19,40×** | **6,38×** |

![Ubrzanje po verziji](../docs/vtune/slike/17-u8blok.svg)

U funkciji udaljenosti Memory Bound pada na 2,9 %, a koristan posao raste na 73 %. Sistem iz RAM-a čita 3,5 GB/s od mogućih ~47. **Jedno jezgro je sada ograničeno računanjem:** instrukcija za množenje (`vpmaddwd`) radi samo na portovima 0 i 1, a oni su zauzeti 67–72 % vremena.

## 3.10 Gdje se SIMD koristi, a gdje ne

- **Koristi se:**
  - pri skeniranju listi (glavno mjesto);
  - pri izboru listi kod float varijanti (ista funkcija udaljenosti).
- **Ne koristi se:**
  - **izbor listi kod `uint8` varijanti** (`l2_scalar`), da liste budu iste kao u referenci;
  - **izgradnja indeksa** (k-means i punjenje), koja je podrazumijevano skalarna, da sve verzije pretražuju isti indeks;
  - heap i `partial_sort`.
- **Na ARM-u (Mac sa M-čipom)** AVX2 verzije ne postoje (isključene `#if`-om), pa rade samo `scalar`, `scalarN`, `auto`, `omp` i `u8`.
- **Provjera procesora pri pokretanju:** registar se kompajlira **bez** AVX2 zastavica i provjerava procesor (`cpu_has_avx2_fma`) prije nego što izabere AVX2 verziju. Na starom procesoru se dobije jasna greška umjesto pada programa.

## 3.11 Odluke i obrazloženja

- **Prvo mjerenje, pa optimizacija.** VTune je pokazao da je uzrok računanje, a ne memorija. Bez toga bi se lako optimizovalo pogrešno mjesto.
- **Varijante koje mijenjaju jednu stvar.** `scalar4` uklanja samo zavisnost, `auto` i `omp` testiraju kompajler, a `avx2` i `avx2x4` razdvajaju SIMD od broja lanaca. Tako se zna koliko koji uzrok košta.
- **Svaka varijanta u svom fajlu sa svojim zastavicama.** Referenca mora ostati skalarna (`-fno-tree-vectorize`) i u Release buildu, a AVX2 zastavice ne smiju „procuriti” u ostatak programa, koji mora raditi i na procesoru bez AVX2.
- **Sačuvan indeks umjesto pravljenja za svaku varijantu.** Brža udaljenost bi pri k-meansu dala centroide različite u zadnjim bitima, pa „prije” i „poslije” ne bi bili isti indeks.
- **Vezivanje za jedno P-jezgro.** Bez toga bi vrijeme zavisilo od toga gdje Windows stavi nit (E-jezgro je 2,3× sporije).
- **Neporavnato učitavanje (`loadu`).** Redovi baze jesu poravnati, ali funkcija to ne smije pretpostaviti, jer je zovu i testovi sa običnim nizovima. Na modernim procesorima razlika u brzini je zanemariva.
- **`uint8` bez gubitka, a ne kvantizacija.** SIFT vrijednosti su već cijeli brojevi 0–255, pa je pretvaranje tačno, a rezultat identičan. Za podatke koji nisu cijeli brojevi `make_ivf_u8` odbija ulaz umjesto da tiho zaokruži.
- **Izbor listi kod `uint8` ostaje skalaran.** Centroidi nisu cijeli brojevi, pa bi AVX2 mogao promijeniti zadnje bitove i rijetko izabrati drugu listu. Tako bi se izgubila identičnost sa referencom.
- **8 akumulatora kao najbolji izbor, a 16 ne.** Mjerenje i asembler pokazuju da 16 akumulatora ne stane u 16 AVX2 registara.
- **Grupisanje upita zadržano iako zahtijeva paketnu obradu.** Mjeri se propusnost (1000 upita), a tu je to najveći dobitak. Ograničenje je jasno navedeno.
