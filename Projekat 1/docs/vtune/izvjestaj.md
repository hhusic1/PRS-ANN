# VTune analiza i optimizacija pretrage IVF-Flat indeksa

Projekat PRS-ANN, 15.–16. 11. 2026. Mjereno Intel VTune Profilerom 2026.6 na Intel Core i5-12500H.

Vodič za izlaganje (redoslijed, šta pokazati, značenje brojki): [`prezentacija.md`](prezentacija.md).

## Sažetak

- **Gdje je vrijeme:** 84–94 % CPU vremena pretrage troši jedna funkcija, kvadrat L2 udaljenosti (`l2_scalar`).
- **Čekamo li na keš i memoriju? Ne.** U početnoj verziji Memory Bound je ~6 % (DRAM 4 %), a program čita 5,7 GB/s.
- **Šta je usko grlo:**
  - **zavisnost podataka:** petlja traje tačno 2 takta po elementu, koliko jedno FP sabiranje koje čeka prethodno;
  - **skalarni kod:** FP Vector 0 %, 7 instrukcija po elementu.
- **SIMD faza (sve varijante daju identične rezultate):**
  - auto-vektorizacija 1,26×;
  - `omp simd` 2,12×;
  - ručni AVX2 + FMA sa 4 akumulatora **2,39×** na SIFT1M, a **6,06×** kad su podaci u kešu.
- **Novo usko grlo je memorija.** Na neopterećenom računaru VTune pokazuje porast:
  - Memory Bound sa 6,1 % na 41,9 %;
  - DRAM Bound sa 4,3 % na 43,6 %.

  Jedno jezgro dobija ~13,6 GB/s iz RAM-a, a ista funkcija iz keša čita 35 GB/s. Sljedeći korak je više jezgara (OpenMP).
- **Režim napajanja.** Sve je mjereno uz Windows Energy Saver. U kontrolnom mjerenju u režimu Best performance sve varijante su 1,3–1,4× brže, ali poredak i zaključci ostaju isti:
  - AVX2 sa 4 akumulatora 2,52× na SIFT1M;
  - granica memorije jednog jezgra 18,7 GB/s, i dalje usko grlo (sekcija 8).
- **Označene vrijednosti u VTune-u** (sekcija 8a): svaka zastavica ima tačan uzrok.
  - Najveća grupa je memorija: svaki upit čita 67 MB, a red zahtjeva jezgra je pun (SQ Full).
  - Poboljšanje: vektori kao `uint8` (SIFT je 0–255, bez gubitka), 4× manje bajtova i **2,45× brže od `avx2x4`** na SIFT1M (6,42× od `scalar`), uz identične rezultate.
- **Zastavice kroz verzije** (sekcija 8b):
  - Poslije `uint8` ostali su petlja pretrage (50 instrukcija po vektoru) i ponovno čitanje listi iz RAM-a za svaki upit.
  - Blok-jezgro i upiti grupisani po listi (`u8avx2bq`) uklanjaju sve memorijske zastavice (sistem čita 3,5 GB/s umjesto 14,1).
  - Pretraga je **0,49 s**, tj. 19,4× od `scalar` i 2,53× od `u8avx2`.
  - Preostale zastavice su "zauzetost": portovi 0 i 1 su skoro stalno zaposleni, pa je granica računanje, a ne čekanje.
- **Razmotavanje na 8 i 16 akumulatora** (sekcija 7):
  - 8 je najbolje (u kešu 6,40× umjesto 5,23×), ali iz RAM-a donosi samo +4 %;
  - 16 je sporije, jer jedan akumulator ne stane u registre i ide na stek.

## 1. Postavka

| | |
|---|---|
| Računar | Intel Core i5-12500H (Alder Lake: 4 P-jezgra + 8 E-jezgara, 16 niti), L2 9 MB, L3 18 MB, 16 GB RAM, Windows 11, na punjaču |
| Kompajler | GCC 13.2 (MSYS2 UCRT64), `-O3 -DNDEBUG -march=native -ffp-contract=off -g` |
| Skup | SIFT1M: 1.000.000 vektora, d = 128, liste 516 MB |
| Indeks | IVF-Flat, `nlist` = 256, napravljen jednom skalarnom verzijom i sačuvan; sva mjerenja učitavaju **isti** indeks |
| Pretraga | 1000 upita, `nprobe` = 32 (13,08 % baze, 130.769 vektora, ~64 MB po upitu), k = 10 |
| Vezivanje | proces vezan za logičko jezgro 2 (P-jezgro) preko `start /affinity`; na E-jezgru ista pretraga traje 2,3× duže |
| Režim napajanja | sva mjerenja i VTune snimanja: Windows **Energy Saver** (prosječna frekvencija prema VTune-u 2,8–3,2 GHz, a P-jezgro može do 4,5 GHz); kontrolno mjerenje vremena u režimu Best performance je u sekciji 8 |

Zašto ovi parametri: po upitu se skenira ~64 MB, više nego što staje u L3 keš (18 MB), pa analiza vidi stvarno ponašanje memorije. Indeks je sačuvan zato što bi brža funkcija udaljenosti pri izgradnji dala centroide različite u zadnjim bitima, pa "prije" i "poslije" ne bi bili isti indeks.

## 2. Metode

**Mjerenje vremena:** komanda `ivf-bench` mjeri samo pretragu (1 zagrijavanje, 5 ponavljanja, medijan; mjerni okvir iz Lab 1). Provjerava i da je rezultat, ID po ID i udaljenost po udaljenost, identičan skalarnoj referenci.

**VTune:** skripta `implementacija/scripts/vtune/collect.ps1` za svaku varijantu snima tri analize:

| Analiza | Šta pokazuje |
|---|---|
| Hotspots (hardversko uzorkovanje) | u kojoj funkciji je vrijeme |
| Microarchitecture Exploration | top-down podjela taktova procesora (vidi ispod) |
| Memory Access | koliko se čeka na L1/L2/L3/RAM i propusnost memorije |

Top-down metoda svrstava svako mjesto u cjelovodu procesora (4–6 po taktu) u jednu od četiri grupe:

| Grupa | Značenje |
|---|---|
| **Retiring** | koristan posao: instrukcija se izvršila do kraja |
| **Front-End Bound** | procesor ne stiže dohvatiti i dekodirati instrukcije |
| **Bad Speculation** | rad bačen zbog pogrešno predviđenog grananja |
| **Back-End Bound** | instrukcije čekaju: na memoriju (**Memory Bound**) ili na izvršne jedinice i rezultate prethodnih instrukcija (**Core Bound**) |

## 3. Početno stanje: šta je VTune pokazao

Funkcija `l2_scalar` (77 % CPU vremena), prvo snimanje (`rezultati/scalar-pocetno/`):

| Metrika | Vrijednost | Tumačenje |
|---|---|---|
| IPC | 3,54 | procesor je zauzet |
| Retiring | 69,3 % | većinom koristan posao... |
| — FP Scalar / FP Vector | 35,6 % / **0,0 %** | ...ali sav skalaran: SIMD se ne koristi |
| Vector Capacity Usage | 6,2 % | koristi se mali dio širine vektorskih jedinica |
| Memory Bound | **5,1 %** (DRAM 3,5 %) | ne čeka se na memoriju |
| Core Bound | 2,5 % | |
| Bad Speculation | 5,8 % | izlaz iz petlje od 128 iteracija, jednom po udaljenosti |
| taktova / instrukcija po elementu | **2,01 / 7,12** | |

Ponovljeno snimanje na neopterećenom računaru daje isto: 1,98 takta i 7,12 instrukcija po elementu, Memory Bound 6,1 % (sekcija 6).

Asembler petlje (7 instrukcija po elementu, tačno kao izmjereno):

```asm
loop:  vmovss  xmm0, [rcx+rax*4]          ; a[i]
       vsubss  xmm0, xmm0, [rdx+rax*4]    ; a[i] - b[i]
       add     rax, 1
       cmp     r8, rax
       vmulss  xmm0, xmm0, xmm0           ; razlika^2
       vaddss  xmm1, xmm1, xmm0           ; sum += ...  <- čeka prethodni sum
       jne     loop
```

**Tumačenje.** Svako `vaddss` čeka rezultat prethodnog kroz isti registar `xmm1`, pa petlja ne može biti brža od kašnjenja jednog FP sabiranja: izmjereno je tačno 2 takta po elementu. Za ta 2 takta procesor izvrši ostalih 6 instrukcija, pa VTune ovo vidi kao Retiring, a ne kao Core Bound: čekanje je skriveno iza korisnog posla.

Dva su uzroka sporosti:
1. **zavisnost podataka:** lanac sabiranja određuje tempo;
2. **skalarni kod:** 7 instrukcija za svaki element, iako AVX2 registar prima 8 floatova.

Skalarna verzija je namjerno kompajlirana bez vektorizacije, jer je referenca. Mjerenje pokazuje koliko taj izbor košta i odvaja dva uzroka.

Detalji i predviđanja zapisana prije optimizacije: [`nalazi-pocetno-stanje.md`](nalazi-pocetno-stanje.md).

## 4. Optimizacija: SIMD faza i eksperiment sa varijantama

Napravljeno je šest verzija iste funkcije; svaka mijenja jednu stvar:

| Varijanta | Kako nastaje SIMD | Akumulatora | Šta testira |
|---|---|---|---|
| `scalar` | bez vektorizacije (`-fno-tree-vectorize`) | 1 | početno stanje, referenca |
| `scalar4` | bez vektorizacije | 4 | samo uklanjanje zavisnosti |
| `auto` | kompajler sam (`-O3`, bez `-ffast-math`) | 1 | šta kompajler uradi bez pomoći |
| `omp` | `#pragma omp simd reduction(+:sum)` | 1 vektorski | vektorizacija uz dozvolu promjene redoslijeda sabiranja |
| `avx2` | ručno, AVX2 + FMA intrinzici | 1 vektorski | SIMD, lanac FMA ostaje |
| `avx2x4` | ručno, AVX2 + FMA intrinzici | 4 vektorska | SIMD + uklanjanje zavisnosti |

Jezgro `avx2x4` (`implementacija/src/distance/l2_avx2.cpp`): 32 elementa po koraku, četiri nezavisna lanca, 16 instrukcija na 32 elementa:

```cpp
for (; i + 32 <= d; i += 32)
{
    acc0 = fma_step(a + i, b + i, acc0);            // diff = a - b; acc += diff * diff
    acc1 = fma_step(a + i + 8, b + i + 8, acc1);
    acc2 = fma_step(a + i + 16, b + i + 16, acc2);
    acc3 = fma_step(a + i + 24, b + i + 24, acc3);
}
```

**Auto-vektorizacija:** izvještaj kompajlera (`-fopt-info-vec`) kaže "loop vectorized using 32 byte vectors", ali bez `-ffast-math` GCC ne smije promijeniti redoslijed float sabiranja. Zato radi in-order redukciju: razlike i kvadrate računa vektorski, a sabira ih i dalje jedno po jedno (15 skalarnih `vaddss` u asembleru). Lanac zavisnosti, dakle, ostaje. `#pragma omp simd reduction` eksplicitno dozvoljava sabiranje po trakama, pa tu nastaje pravi vektorski akumulator.

**Tačnost:** SIFT vrijednosti su cijeli brojevi 0–255, pa su sve međusume tačne u floatu (zbir < 2²⁴). Zato su udaljenosti bit-identične bez obzira na redoslijed sabiranja i FMA. To provjeravaju testovi (`test_distance_variants`, d od 1 do 130) i `ivf-bench` na svih 1000 upita.

## 5. Rezultati: vrijeme

SIFT1M (podaci iz RAM-a), samostalno mjerenje bez VTune-a:

| Varijanta | Vrijeme (1000 upita) | QPS | ns po udaljenosti | GB/s | Ubrzanje | Identično |
|---|---|---|---|---|---|---|
| `scalar` | 11,74 s | 85,2 | 89,6 | 5,7 | 1,00× | referenca |
| `scalar4` | 8,35 s | 119,8 | 63,7 | 8,0 | 1,41× | 1000/1000 |
| `auto` | 9,32 s | 107,3 | 71,2 | 7,2 | 1,26× | 1000/1000 |
| `omp` | 5,54 s | 180,6 | 42,3 | 12,1 | 2,12× | 1000/1000 |
| `avx2` | 5,11 s | 195,8 | 39,0 | 13,1 | 2,30× | 1000/1000 |
| `avx2x4` | 4,92 s | 203,4 | 37,5 | 13,6 | **2,39×** | 1000/1000 |

Kontrolni eksperiment, SIFT10K (indeks od 5 MB staje u L3 keš):

| Varijanta | ns po udaljenosti | GB/s | Ubrzanje |
|---|---|---|---|
| `scalar` | 87,1 | 5,8 | 1,00× |
| `scalar4` | 51,0 | 9,9 | 1,71× |
| `auto` | 58,8 | 8,6 | 1,48× |
| `omp` | 17,3 | 29,3 | 5,04× |
| `avx2` | 17,2 | 29,4 | 5,07× |
| `avx2x4` | 14,4 | 35,2 | **6,06×** |

Recall@10 je u svim varijantama isti: 0,9975 na SIFT1M, 1,0 na SIFT10K.

![Ubrzanje po varijanti, SIFT1M i SIFT10K](slike/09-ubrzanje.svg)

Šta se vidi:
1. **Auto-vektorizacija pomaže malo** (1,26×), jer lanac sabiranja ostaje.
2. **`omp simd` je praktično jednak ručnom AVX2 sa jednim akumulatorom** (17,3 naspram 17,2 ns u kešu). Direktiva je dovoljna da se dobije pravi SIMD.
3. **Četiri akumulatora** dodatno pomažu u kešu (+19 %), a iz RAM-a skoro ništa (+4 %), jer tamo granica više nije računanje (sekcija 7).

## 6. Rezultati: VTune poslije optimizacije

Ponovljeno snimanje na neopterećenom računaru, `scalar` naspram `avx2x4` (funkcija udaljenosti, P-jezgro; generiše `tabela.py`, sve u [`rezultati/tabele.md`](rezultati/tabele.md)):

| Metrika | `scalar` | `avx2x4` |
|---|---|---|
| instrukcija po elementu | 7,12 | **0,89** |
| taktova po elementu | 1,98 | **0,75** |
| CPI | 0,278 | 0,849 |
| Retiring % | 68,9 | 24,6 |
| — FP Scalar % | 36,4 | 0,7 |
| — FP Vector % | 0,0 | 37,9 |
| Vector Capacity Usage % | 6,2 | 48,2 |
| Front-End Bound % | 15,3 | 4,9 |
| Bad Speculation % | 6,0 | 1,3 |
| Back-End Bound % | 9,8 | 69,2 |
| — Memory Bound % | 6,1 | **41,9** |
| —— DRAM Bound % | 4,3 | **43,6** |
| — Core Bound % | 3,7 | 27,2 |
| udio CPU vremena funkcije udaljenosti % | 93,6 | 86,4 |

![Top-down podjela taktova prije i poslije](slike/10-top-down.svg)

Šta se vidi:
1. **SIMD radi.** FP Vector raste sa 0 na 38 %, iskorištenost vektorskih jedinica sa 6 na 48 %, a broj instrukcija po elementu pada 8× (7,12 → 0,89).
2. **Usko grlo se pomjerilo na memoriju.** Memory Bound raste sa 6 % na 42 %, DRAM Bound na 44 %, a u VTune pregledu "Memory Bandwidth" čini 91 % DRAM Bound-a (snimak 07). Procesor sada veliki dio vremena čeka da podaci stignu iz RAM-a.
3. **Preostali Core Bound** (27 %) potiče od zauzetih portova za učitavanje i FMA, sabiranja traka na kraju i rada sa heapom.
4. **Zavisnost kod `avx2` (1 akumulator)** se vidi kao Core Bound 29 %, a `scalar4` smanjuje takte po elementu za ~30 %. Ove dvije varijante su snimljene u ranijem, opterećenom snimanju (`rezultati/scalar4/`, `rezultati/avx2/`), pa ih koristimo samo za smjer.

## 7. Novo usko grlo: propusnost memorije jednog jezgra

Zašto `avx2x4` nije 6× brža i na SIFT1M:
- **Na SIFT1M** obje AVX2 varijante i `omp` zapnu na 12–13,6 GB/s (u režimu Best performance na 16,8–18,7 GB/s, sekcija 8). Četiri akumulatora tamo donose samo 4 %, jer računanje više nije granica.
- **Na SIFT10K** (podaci u kešu) ista funkcija čita 35 GB/s, a četiri akumulatora donose ~19 %.
- **Računska procjena:** po elementu se rade oko 3 operacije na 4 bajta podataka (oduzimanje i FMA), tj. ~0,75 FLOP/B. Pri 13,6 GB/s to je ~10 GFLOP/s, a jedno jezgro sa dvije AVX2 FMA jedinice može ~100 GFLOP/s. Procesor bi, dakle, mogao računati ~10× brže nego što memorija dostavlja podatke.

Platforma ima ~45 GB/s, ali jedno jezgro može imati samo ograničen broj istovremenih zahtjeva prema memoriji. Propusnost je otprilike broj zahtjeva × 64 B / kašnjenje (Littleov zakon). Uz kašnjenje od ~100 ns, 13,6 GB/s odgovara ~20 istovremenih zahtjeva (procjena). Više jezgara znači više istovremenih zahtjeva, pa je **OpenMP faza** prirodan sljedeći korak za veće skupove.

![Propusnost skeniranja: RAM naspram keša](slike/11-propusnost.svg)

### Eksperiment: razmotavanje na 8 i 16 akumulatora

Pitanje: da li veće razmotavanje petlje (više nezavisnih akumulatora) ubrzava pretragu ili bolje koristi memoriju?

Nove varijante:
- `scalar8`, `scalar16`: skalarne, 8 i 16 elemenata po koraku;
- `avx2x8`, `avx2x16`: AVX2 + FMA, 64 i 128 elemenata po koraku, tj. cijeli SIFT vektor u jednom koraku.

Prolaze iste testove (bit-identično skalarnoj, d do 257). Sve varijante su mjerene u jednom pokretanju, u režimu Best performance; fajlovi su `rezultati/vremena-*-razmotavanje.txt`.

| Varijanta | Akumulatora | SIFT1M: ns po udaljenosti | GB/s | ubrzanje | SIFT10K (keš): ns | GB/s | ubrzanje |
|---|---|---|---|---|---|---|---|
| `scalar` | 1 | 87,3 | 5,9 | 1,00× | 60,1 | 8,4 | 1,00× |
| `scalar4` | 4 | 57,5 | 8,9 | 1,52× | 34,6 | 14,6 | 1,74× |
| `scalar8` | 8 | **46,2** | **11,1** | **1,89×** | 36,8 | 13,7 | 1,63× |
| `scalar16` | 16 | 50,5 | 10,1 | 1,73× | 49,0 | 10,3 | 1,23× |
| `avx2` | 1 | 24,0 | 21,3 | 3,63× | 11,6 | 43,5 | 5,17× |
| `avx2x4` | 4 | 23,9 | 21,4 | 3,65× | 11,5 | 44,0 | 5,23× |
| `avx2x8` | 8 | **23,0** | **22,2** | **3,79×** | **9,4** | **53,9** | **6,40×** |
| `avx2x16` | 16 | 25,4 | 20,1 | 3,44× | 14,5 | 34,8 | 4,14× |

Asembler glavne petlje (`objdump`):

| Varijanta | Instrukcija u petlji / elemenata po koraku | Po elementu | Akumulator na steku |
|---|---|---|---|
| `scalar4` | 20 / 4 | 5,0 | ne |
| `scalar8` | 37 / 8 | 4,6 | ne |
| `scalar16` | 70 / 16 | 4,4 | **da** (1) |
| `avx2x4` | 16 / 32 | 0,50 | ne |
| `avx2x8` | 30 / 64 | 0,47 | ne |
| `avx2x16` | 55 / 128 | 0,43 | **da** (1) |

![Razmotavanje: 1, 4, 8 i 16 akumulatora](slike/13-razmotavanje.svg)

Šta se vidi:
1. **Skalarna verzija:** 8 akumulatora pomaže iz RAM-a (1,52× → 1,89×), a u kešu ne (1,74× → 1,63×); razlika u kešu je unutar šuma kratkog mjerenja. Moguće objašnjenje za RAM je više nezavisnih učitavanja istovremeno u toku, ali to nije mjereno VTune-om.
2. **AVX2 iz RAM-a:** sa 1, 4 i 8 akumulatora sve zapne na 21,3–22,2 GB/s; `avx2x8` je samo 4 % brža od `avx2x4`. Razmotavanje ne ruši granicu memorije jednog jezgra.
3. **AVX2 iz keša:** tamo odlučuje računanje, pa 8 nezavisnih lanaca pomaže: `avx2x8` čita 53,9 GB/s i daje 6,40× (`avx2x4` 5,23×).
4. **16 akumulatora je sporije u svim slučajevima.** x86 sa AVX2 ima 16 vektorskih registara (xmm/ymm). Sa 16 akumulatora nema mjesta i za učitane vrijednosti, pa kompajler jedan akumulator drži na steku. U svakom koraku ga čita i piše (`vfmadd213ps (%rsp)` i `vmovups %ymm0,(%rsp)`), pa taj lanac čeka memoriju.
5. **Zaključak:** najbolje je 8 akumulatora, ali iz RAM-a dobitak je mali. Dalje ubrzanje na SIFT1M traži više jezgara (OpenMP) ili manje bajtova po vektoru.

Uslovi: mjereno 16.11. popodne. Apsolutna vremena se razlikuju od noćnog mjerenja u istom režimu (`scalar` 11,4 s naspram 9,06 s, `avx2x4` 21,4 naspram 18,7 GB/s), pa se porede samo varijante iz ovog pokretanja.

**VTune za razmotavanje.** `scalar8`, `scalar16`, `avx2x8` i `avx2x16` su snimljeni sa `collect.ps1` u režimu Best performance; VTune pokazuje prosječnu frekvenciju ~4 GHz, a kod ranijih snimanja 2,8–3,2 GHz. Rezultati su u VTune projektu i u `rezultati/<varijanta>/`. Funkcija udaljenosti, P-jezgro (sve varijante u [`rezultati/tabele.md`](rezultati/tabele.md)):

| Metrika | `avx2x4`¹ | `avx2x8` | `avx2x16` | `scalar8` | `scalar16` |
|---|---|---|---|---|---|
| taktova po elementu | 0,75 | 0,79 | 0,77 | 1,54 | 1,58 |
| instrukcija po elementu | 0,89 | 1,17 | 1,45 | 5,11 | 5,24 |
| Front-End Bound % | 4,9 | 1,4 | 0,8 | 1,7 | 1,1 |
| Memory Bound % | 41,9 | 39,4 | **47,6** | 20,5 | 21,3 |
| — DRAM Bound % | 43,6 | 33,5 | **22,3** | 15,6 | 13,4 |
| — **Store Bound %** | 0,0 | 0,0 | **13,3** | 0,0 | 0,0 |
| Core Bound % | 27,2 | 31,3 | 17,9 | 18,1 | 21,0 |
| FP Vector % | 37,9 | 34,2 | 31,3 | 0,0 | 0,0 |

¹ `avx2x4` je iz snimanja uz Energy Saver; procenti vezani za memoriju zavise od frekvencije, pa se direktno porede samo `avx2x8` i `avx2x16` (isto snimanje).

Šta VTune dodaje:
1. **Akumulator na steku vidi se direktno: `avx2x16` ima Store Bound 13,3 %**, a `avx2x4` i `avx2x8` 0 %. To su upisi akumulatora na stek u svakom koraku, isto što pokazuje asembler. Memory Bound zato raste (47,6 %), iako se RAM čeka manje (DRAM Bound 22,3 %): dio čekanja je na vlastiti stek, ne na podatke.
2. **Više instrukcija po elementu sa više akumulatora** (0,89 → 1,17 → 1,45). Petlja je kraća po elementu, ali SIFT vektor ima samo 128 brojeva, pa se po pozivu funkcije petlja izvrši samo 1–2 puta. Fiksni trošak poziva se ne raspodijeli: sabiranje svih akumulatora na kraju i čuvanje registara xmm6–xmm15, koje Windows x64 konvencija poziva traži kad funkcija koristi te registre.
3. **Front-End Bound pada sa razmotavanjem** (skalarno 15,3 → 1,1 %, AVX2 4,9 → 0,8 %). Manje skokova i brojača petlje po elementu znači manje posla za dohvat instrukcija.
4. **Skalarna verzija sa 8 akumulatora:** 1,54 takta po elementu (`scalar4` 1,73 u ranijem snimanju). Lanac sabiranja više ne koči, a Memory Bound raste na ~20 %.

## 8. Ograničenja mjerenja

- **Ponovljeno snimanje.** Prvo snimanje sve četiri varijante rađeno je dok su drugi programi opterećivali računar. `scalar` i `avx2x4` su zato ponovo snimljeni na neopterećenom računaru, i tabele u sekciji 6 su iz tog snimanja. Vremena programa tokom tog snimanja (11,9–13,6 s i 5,2–5,4 s) blizu su samostalnih (11,7 i 4,9 s); razlika je trošak samog VTune-a. VTune izvještaji za `scalar4` i `avx2` ostali su iz opterećenog snimanja.
- **Sistemska propusnost DRAM-a** u Memory Access analizi mjeri cijeli računar, uključujući i sam VTune: ~10 GB/s više nego što program čita. Zato se koriste metrike po funkciji i propusnost koju program sam izračuna (GB/s skeniranih vektora).
- **Inline funkcije:** sa `-g` VTune prikazuje AVX2 intrinzike (`_mm256_fmadd_ps`...) kao zasebne funkcije. Izvještaji po funkcijama zato se prave sa `-inline-mode off`, da se vrijeme pripiše funkciji udaljenosti.
- **Prvo Memory Access snimanje** je stalo na VTune-ovoj granici od 1000 MB. Kasnija snimanja su bez granice (`-data-limit 0`).
- **Granica od ~13,6 GB/s** (18,7 GB/s u režimu Best performance) je propusnost koju naš kod postiže na jednom jezgru; nije posebno potvrđena testom propusnosti memorije.
- **Jedno jezgro i jedna konfiguracija** (`nprobe` 32). Sa manjim `nprobe` više podataka staje u keš, pa bi ubrzanje bilo veće. Ponašanje sa više niti je tema OpenMP faze.
- **Režim napajanja.** Sva mjerenja i VTune snimanja rađena su uz Windows Energy Saver. Zato je urađeno kontrolno mjerenje vremena u režimu Best performance (ispod).

### Kontrolno mjerenje: Energy Saver naspram Best performance

Isti program, parametri i vezivanje za P-jezgro; računar na punjaču, bez drugih zahtjevnih programa. Fajlovi: `rezultati/vremena-sift1m-best-performance.txt` i `rezultati/vremena-sift10k-u-kesu-best-performance.txt`. VTune snimanja nisu ponovljena.

SIFT1M (podaci iz RAM-a):

| Varijanta | Energy Saver: vrijeme | ubrzanje | Best performance: vrijeme | ubrzanje | GB/s (ES → BP) |
|---|---|---|---|---|---|
| `scalar` | 11,74 s | 1,00× | 9,06 s | 1,00× | 5,7 → 7,4 |
| `scalar4` | 8,35 s | 1,41× | 6,42 s | 1,41× | 8,0 → 10,4 |
| `auto` | 9,32 s | 1,26× | 7,10 s | 1,28× | 7,2 → 9,4 |
| `omp` | 5,54 s | 2,12× | 3,98 s | 2,28× | 12,1 → 16,8 |
| `avx2` | 5,11 s | 2,30× | 3,67 s | 2,47× | 13,1 → 18,3 |
| `avx2x4` | 4,92 s | 2,39× | 3,59 s | **2,52×** | 13,6 → **18,7** |

SIFT10K (podaci u kešu): `scalar` 87,1 → 57,9 ns po udaljenosti, `avx2x4` 14,4 → 11,1 ns; ubrzanje 6,06× → 5,24×; `avx2x4` čita 35,2 → 45,7 GB/s.

Recall@10 i identičnost rezultata isti su kao ranije (0,9975; 1000/1000 upita).

![Energy Saver naspram Best performance: vrijeme i ubrzanje](slike/12-rezim-napajanja.svg)

Šta se vidi:
1. **Energy Saver je usporio sve varijante, 1,3–1,4×.** Skalarna verzija troši 1,98 takta po elementu bez obzira na frekvenciju. Iz njenog vremena slijedi da je jezgro radilo na približno 2,8 GHz uz Energy Saver (što se slaže sa VTune-om), a na 3,7 GHz u Best performance.
2. **Zaključci ostaju isti.** Poredak varijanti je isti, a ubrzanje AVX2 verzije iz RAM-a je čak malo veće (2,52× umjesto 2,39×).
3. **Granica memorije se pomjerila, ali i dalje ograničava.** Sa 13,6 GB/s porasla je na 18,7 GB/s. Najvjerovatnije Energy Saver usporava i put do memorije, a ne samo jezgra; to nije posebno mjereno. Brze varijante su i dalje blizu jedna drugoj (16,8–18,7 GB/s), četiri akumulatora donose samo 2 %, a iz keša ista funkcija čita 45,7 GB/s.
4. **U kešu je ubrzanje manje (5,24× umjesto 6,06×),** jer je skalarna verzija dobila više od veće frekvencije (1,50×) nego `avx2x4` (1,30×).
5. **VTune metrike u taktovima** (2 takta i 7 instrukcija po elementu u skalarnoj verziji) ne zavise od frekvencije. Postoci Memory Bound-a nakon optimizacije mogli bi se u Best performance malo razlikovati, jer su se promijenile i brzina jezgra i brzina memorije.

## 8a. Označene vrijednosti u VTune-u: uzroci i poboljšanje

VTune crvenom zastavicom označava metrike koje prelaze njegov prag za "mogući problem". Tačan spisak smo izvukli iz VTune-a (`vtune -report summary -report-knob show-issues=true`); za snimanja `scalar` i `avx2x4` je u [`rezultati/oznacene-metrike.txt`](rezultati/oznacene-metrike.txt), zajedno sa VTune-ovim opisom svake metrike.

| Snimanje | Označeno na P-jezgru | Označeno na E-jezgru | Iskorištenost jezgara (po analizi) |
|---|---|---|---|
| `scalar` | 1 (Front-End Bound) | — | 2 |
| `avx2x4` | 12 (memorija, Core Bound) | 9 | 2 |

Zastavica ne znači da je kod pogrešan. Znači da u tom dijelu procesora postoji prostor za poboljšanje. Ispod je za svaku grupu tačan uzrok kod nas, dokaz iz mjerenja i šta je urađeno.

### A. Memorija (`avx2x4`): Back-End Bound 65,2 %, Memory Bound 39,3 %, DRAM Bound 40,8 %, Memory Bandwidth 90,9 %, L3 Bound 6,3 %, SQ Full 4,8 %

**Uzrok:**
1. **Nema ponovne upotrebe podataka.** Svaki upit skenira 130.769 vektora × 512 B = **67 MB**, skoro 4× više od L3 keša (18 MB), a sljedeći upit čita druge liste. Svaki bajt se zato čita iz RAM-a i upotrijebi jednom.
2. **SIMD je ubrzao računanje, ne memoriju.** Po bajtu se rade ~0,75 FLOP-a. Jezgro bi moglo računati ~10× brže nego što memorija dostavlja podatke (sekcija 7).
3. **Jedno jezgro ima ograničen broj zahtjeva u toku.** SQ Full znači da je red jezgra za zahtjeve prema L3 i RAM-u (Super Queue) bio pun. Jezgro je imalo najviše zahtjeva koliko može, pa ne može tražiti brže. Zato jedno jezgro dobija 13,6–22 GB/s, iako platforma ima ~45 GB/s (Littleov zakon). Veći dio L3 Bound-a (6,3 %) je upravo SQ Full (4,8 %): čekanje na mjesto u redu, a ne promašaji L3 keša.

**Dokaz:**
- unutar DRAM Bound-a 90,9 % otpada na propusnost (*Memory Bandwidth*), a samo 5,2 % na kašnjenje (*Memory Latency*);
- ista funkcija iz keša čita 35–58 GB/s (SIFT10K);
- više akumulatora iz RAM-a ne pomaže (+4 %, sekcija 7);
- Memory Access analiza nezavisno pokazuje isto: Memory Bound 40,5 %, DRAM Bound 39,3 %.

**Poboljšanje: vektori kao `uint8`.** Detalji su ispod; ukratko, isti podaci u 4× manje bajtova.

### B. Core Bound 25,9 %, Port Utilization 23,9 %, Cycles of 2 Ports Utilized 11,4 % (`avx2x4`)

**Uzrok:**
1. **Ograničen broj izvršnih jedinica.** Kad podaci stignu, svaki korak od 8 floatova ima dva učitavanja, oduzimanje i FMA, a FP instrukcije idu samo na tri porta (0, 1 i 5). U tim ciklusima zato radi samo 1–2 porta.
2. **SIFT vektor je kratak (128 brojeva).** Po udaljenosti petlja ima samo 4 koraka, a fiksni dio (horizontalni zbir 8 traka i provjera u top-k heapu) traje uporedivo dugo. Horizontalni zbir je lanac zavisnih instrukcija koje koriste po jedan port, pa VTune broji cikluse sa 1–2 porta.

VTune-ov savjet uz ovu metriku je "vektorizuj". To je već urađeno: *Vector Capacity Usage* je 48 %, a to je maksimum za AVX2, jer VTune računa prema 512 bita (sekcija 10).

**Dokaz:** sa 8 i 16 akumulatora instrukcija po elementu ima više (0,89 → 1,17 → 1,45), upravo zbog fiksnog dijela po pozivu (sekcija 7), a Core Bound ostaje 18–31 %.

**Šta je urađeno:** `uint8` jezgro obrađuje 16 vrijednosti po instrukciji (`vpmaddwd`) umjesto 8, i čita 4× manje bajtova (rezultat ispod).

### C. Front-End Bound 15,5 % (`scalar`)

**Uzrok:** petlja ima samo 7 instrukcija, a svaka iteracija završava skokom nazad. 52 % mikrooperacija dolazi iz *Loop Stream Detectora*, dijela procesora koji ponavlja malu petlju bez ponovnog dekodiranja (*Front-End Bandwidth LSD* 7,9 %). Zbog skoka na kraju svake iteracije isporuka se prekida, pa dio slotova u taktu ostaje prazan.

**Poboljšanje: razmotavanje petlje** (`scalar8`, sekcija 7). Front-End Bound pada sa 15,5 % na **1,7 %**, a pretraga je 1,89× brža od `scalar`.

### D. Bad Speculation (`scalar` 5–6 %; VTune ga ne označava, ali asistent je pitao)

**Uzrok:** gotovo sve otpada na pogrešno predviđena grananja (*Branch Mispredict* 5,3 %). Petlja ima 128 iteracija, a prediktor ne zapamti tačan broj iteracija, pa izlaz iz petlje pogriješi jednom po udaljenosti.

**Računica:**
- jedan promašaj na 128 elemenata × 1,98 takta = ~254 takta po udaljenosti;
- kazna za promašaj je ~15–20 taktova, tj. **6–8 %**, što se slaže sa izmjerenih 5–6 %.

**Dokaz:** sa manje iteracija po udaljenosti promašaja skoro nema. `avx2x4` ima 4 iteracije i Branch Mispredict 0,2 %, a `scalar8` 16 iteracija i Bad Speculation 1,3 %.

U Summary-ju `avx2x4` Bad Speculation je 3,5 %, ali tu se uglavnom radi o *Machine Clears* (3,1 %). Ti promašaji nisu u funkciji udaljenosti (1,1 %). Nastaju u kopiranju podataka u jezgru Windowsa (`RtlCopyMemory`, `ProbeForWrite`) i u `memcmp` dok se učitava i provjerava indeks od 492 MB, dakle izvan same pretrage.

### E. Effective Physical / Logical Core Utilization ~6 % / 5 % (sva snimanja)

**Uzrok:** program namjerno radi u jednoj niti, vezan za jedno P-jezgro (`start /affinity 4`), da mjerenje bude stabilno. Koristi se 0,73–0,80 od 12 jezgara.

**Poboljšanje:** OpenMP faza (paralelizacija po upitima). Memorija platforme nikad nije bila blizu granice ("% vremena sa visokim opterećenjem DRAM-a" = 0 %), pa ima prostora za više jezgara.

### F. Devet zastavica u E-core dijelu (`avx2x4` uarch)

Primjeri: Front-End Bound 51,4 %, Back-End Bound 51,4 %, Memory Bound 17,1 %.

**Uzrok:** na E-jezgrima je izmjereno samo 0,016 % taktova (9,3 miliona od 58,7 milijardi). To je nekoliko uzoraka drugih procesa i samog VTune-a. Procenti iz tako malog uzorka su slučajni; vidi se i po tome da se iste vrijednosti (51,4 %, 17,1 %) ponavljaju u više metrika.

**Šta raditi:** zanemariti. Naš program radi na P-jezgru, pa se gleda samo P-core dio.

### G. Microarchitecture Usage 25,7 % (`avx2x4` hotspots)

Ovo je sažetak top-down metrike Retiring: koliki dio slotova radi koristan posao. Nizak je iz istog razloga kao A: jezgro čeka memoriju.

### Poboljšanje: vektori kao `uint8`

**Ideja:** SIFT vrijednosti su cijeli brojevi 0–255, pa stanu u jedan bajt bez gubitka. Ista lista se čuva kao `uint8`: 128 B po vektoru umjesto 512 B, tj. 16,7 MB po upitu umjesto 67 MB.

**Implementacija:**
- `IvfFlatU8` (`include/ivf_u8.hpp`, `src/seq/ivf_u8.cpp`): kopija istih listi u `uint8`. Pri pravljenju provjerava da je svaka vrijednost cijeli broj 0–255, inače baca izuzetak.
- **Izbor listi:** isti kao u skalarnoj verziji (`l2_scalar` do centroida), jer centroidi nisu cijeli brojevi.
- **AVX2 jezgro `l2_u8_avx2`:** 16 bajtova se proširi u 16 × int16 (`vpmovzxbw`), oduzme se (`vpsubw`), a `vpmaddwd` kvadrira i sabere parove u int32. Četiri akumulatora, 64 elementa po koraku.
- **Tačnost:** udaljenost je cijeli broj (najviše 128 · 255² < 2²⁴), pa je u floatu tačna. Rezultat je identičan: 1000/1000 upita, ID po ID i udaljenost po udaljenost.
- **Testovi (TDD):** pretvaranje i odbijanje vrijednosti koje nisu cijeli brojevi 0–255, udaljenosti za d od 1 do 257 i najveća razlika (0 naspram 255), identična pretraga. Ukupno 78 provjera.
- **Pokretanje:** `ivf-bench ... u8avx2` (i `u8`, skalarna cjelobrojna referenca).

**Vrijeme** (Best performance, jedno pokretanje, fajlovi `rezultati/vremena-*-u8.txt`):

| Varijanta | SIFT1M: vrijeme | ns po udaljenosti | ubrzanje | u odnosu na `avx2x4` | SIFT10K (keš): ns | ubrzanje |
|---|---|---|---|---|---|---|
| `scalar` | 8,73 s | 66,7 | 1,00× | — | 58,5 | 1,00× |
| `avx2x4` (float) | 3,34 s | 25,5 | 2,61× | 1,00× | 8,8 | 6,66× |
| `avx2x8` (float) | 3,50 s | 26,7 | 2,50× | 0,95× | 9,2 | 6,39× |
| `u8` (skalarno) | 7,40 s | 56,5 | 1,18× | — | 50,8 | 1,15× |
| **`u8avx2`** | **1,36 s** | **10,4** | **6,42×** | **2,45×** | **7,9** | **7,43×** |

![uint8 vektori: ubrzanje](slike/14-uint8.svg)

**Šta se vidi:**
1. **Iz RAM-a je `u8avx2` 2,45× brža od najbolje float verzije.** Tu je memorija bila granica, pa 4× manje bajtova daje najveći dobitak. Program čita 12,3 GB/s stvarnih bajtova, ispod granice od ~20 GB/s koju float verzije nisu mogle preći. Preračunato na float, to je ~49 GB/s.
2. **U kešu je dobitak manji (1,11× u odnosu na `avx2x4`),** jer tamo memorija nije bila granica.
3. **Skalarna `uint8` verzija je samo 1,18× brža od `scalar`.** I ona ima lanac sabiranja, pa joj manje bajtova malo pomaže. Dobitak dolazi tek uz SIMD.

**VTune poslije poboljšanja.** `u8avx2` je snimljen sa `collect.ps1 -Distances u8avx2` u režimu Best performance. Najpoštenije se poredi sa `avx2x8`, snimljenim u istom režimu (~4 GHz); `avx2x4` je snimljen uz Energy Saver.

Zastavice (Summary cijelog programa, P-jezgro; ⚑ = VTune označava):

| Metrika | `avx2x8` (float) | `u8avx2` |
|---|---|---|
| Back-End Bound | 68,9 % ⚑ | 34,9 % ⚑ |
| — Memory Bound | 39,6 % ⚑ | **19,6 %** |
| —— L3 Bound | 8,7 % ⚑ | 4,0 % |
| ——— SQ Full | 2,8 % ⚑ | **0,3 %** |
| —— DRAM Bound | 30,9 % ⚑ | 17,6 % |
| ——— Memory Bandwidth | 92,7 % ⚑ | 71,8 % |
| — Core Bound | 29,3 % ⚑ | 15,3 % ⚑ |
| —— Port Utilization | 19,6 % ⚑ | 20,5 % ⚑ |
| Broj zastavica na P-jezgru (uarch) | 11 | **4** |
| Memory Access: Memory Bound / DRAM Bound | 38,5 % ⚑ / 32,2 % ⚑ | 22,0 % ⚑ / 16,2 % ⚑ |

Funkcija udaljenosti (P-jezgro; sve u [`rezultati/tabele.md`](rezultati/tabele.md)):

| Metrika | `avx2x4`¹ | `avx2x8` | `u8avx2` |
|---|---|---|---|
| taktova po elementu | 0,75 | 0,79 | **0,22** |
| instrukcija po elementu | 0,89 | 1,17 | 0,62 |
| Retiring (koristan posao) % | 24,6 | 28,4 | **59,8** |
| Back-End Bound % | 69,2 | 70,7 | 36,2 |
| — Memory Bound % | 41,9 | 39,4 | 23,1 |
| — Core Bound % | 27,2 | 31,3 | 13,1 |
| 256-bitne vektorske operacije % | 37,9 (FP) | 34,2 (FP) | 15,9 (cjelobrojne) |

¹ snimljeno uz Energy Saver.

**Šta se vidi:**
1. **Memorijske zastavice u uarch analizi su nestale.**
   - Memory Bound pada sa 39,6 na 19,6 %.
   - SQ Full pada sa 2,8 na 0,3 %: red zahtjeva jezgra prema memoriji više nije pun.
   - Memory Bandwidth pada sa 92,7 na 71,8 %.

   U Memory Access analizi, koja ima niži prag, Memory Bound i DRAM Bound su prepolovljeni, ali i dalje označeni. Podaci i dalje dolaze iz RAM-a (16,7 MB po upitu), samo ih ima 4× manje.
2. **Koristan posao (Retiring) raste sa 28 na 60 %,** a taktova po elementu je 3,6× manje (0,79 → 0,22).
3. **Preostale zastavice su Back-End Bound (34,9 %), Core Bound i Port Utilization.** Novo označena je i "Cycles of 3+ Ports Utilized" (55,8 %): izvršne jedinice su sada većinom zauzete, pa je granica pomjerena sa memorije na računanje, što je očekivano za bržu verziju.
4. **Novo usko grlo se vidi u hotspots.** Funkcija udaljenosti sada nosi 57,9 % vremena (ranije 86 %), a petlja pretrage `IvfFlatU8::search` 20,3 % (top-k heap, pretvaranje u float, prolaz kroz liste). Sljedeće poboljšanje bi bilo tamo, ili sa više jezgara.
5. **Iskorištenost jezgara je i dalje ~7 % (jedna nit),** što je tema OpenMP faze.
6. **Vector Capacity Usage (FPU) je 0 %,** jer VTune ovom metrikom broji samo FP instrukcije. `uint8` jezgro koristi cjelobrojne 256-bitne operacije (15,9 % slotova).

Rezultati su u VTune projektu (`u8avx2-*`) i u `rezultati/u8avx2/`; zastavice prije i poslije su u [`rezultati/oznacene-metrike.txt`](rezultati/oznacene-metrike.txt).

## 8b. Zastavice kroz verzije: zašto ih je bilo toliko, koliko ih je sada i zašto

### Kako čitati zastavice

VTune crvenom zastavicom označava svaku metriku koja prijeđe njegov prag. Postoje dvije vrste zastavica:

| Vrsta | Metrike | Značenje |
|---|---|---|
| **Čekanje** | Back-End / Memory / DRAM / L3 Bound, Memory Bandwidth, SQ Full, Core Bound, Port Utilization, Front-End Bound | dio slotova propada, jer instrukcije čekaju podatke ili izvršnu jedinicu |
| **Zauzetost** | Retiring, Heavy Operations, Few Uops Instructions, Cycles of 3+ Ports Utilized, ALU Operation Utilization, Port 0/1/6 | jezgro radi punim kapacitetom; brže se može samo sa manje operacija |

Zato **broj zastavica nije mjera kvaliteta, važna je njihova vrsta**. Spisak svih zastavica sa VTune-ovim opisima je u [`rezultati/oznacene-metrike.txt`](rezultati/oznacene-metrike.txt), a jedna zastavica po redu, sa grupom, u [`rezultati/zastavice.csv`](rezultati/zastavice.csv). Oba fajla pravi skripta `implementacija/scripts/vtune/zastavice.py` preko `vtune -report summary -report-knob show-issues=true`.

**Zastavice na P-jezgru po verziji** (uarch-exploration + memory-access; vrijeme je iz jednog pokretanja svih verzija, Best performance, `rezultati/vremena-*-u8blok.txt`):

| Verzija | čeka memoriju | Back-End | čeka izvršne jedinice | zauzetost | Front-End | **ukupno** | SIFT1M |
|---|---|---|---|---|---|---|---|
| `scalar` | 0 | 0 | 0 | 0 | 1 | **1** | 9,57 s |
| `avx2x4` | 8 | 1 | 3 | 0 | 0 | **12** | 3,15 s |
| `u8avx2` | 2 | 1 | 2 | 1 | 0 | **6** | 1,25 s |
| `u8avx2b` | 8 | 1 | 2 | 0 | 0 | **11** | 1,00 s |
| `u8avx2bq` | **0** | 1 | 3 | **8** | 0 | **12** | **0,49 s** |

![Zastavice po verziji](slike/15-zastavice.svg)

![Top-down po verziji](slike/16-top-down-verzije.svg)

Uz to sve verzije imaju dvije zastavice iskorištenosti jezgara po analizi (jedna nit, za OpenMP fazu). `avx2x4` i `u8avx2` imaju i zastavice u E-core dijelu, gdje je premalo uzoraka da bi procenti išta značili (§8a, F). `scalar` i `avx2x4` su snimljeni uz Energy Saver, a ostale verzije u režimu Best performance.

### Zašto ih je kod `avx2x4` bilo toliko

Osam od 12 zastavica (i Back-End kao zbir) govori isto: jezgro čeka RAM. Svaki upit čita 67 MB, svaki bajt jednom, a red zahtjeva jezgra prema memoriji je pun (SQ Full). Detaljno u §8a, A i B.

### Šta je ostalo poslije `uint8` (`u8avx2`) i zašto

Zastavice: Back-End Bound 34,9 %, Core Bound 15,3 %, Port Utilization 20,5 %, Cycles of 3+ Ports Utilized 55,8 %, a u Memory Access analizi Memory Bound 22,0 % i DRAM Bound 16,2 %.

VTune po funkcijama (rezultat `u8avx2-uarch-exploration`; instrukcije i taktovi podijeljeni brojem skeniranih vektora) pokazuje dva tačna izvora:

| Funkcija | Udio taktova | Instrukcija po vektoru | Taktova po vektoru | Uzrok |
|---|---|---|---|---|
| `l2_u8_avx2` (udaljenost) | 58 % | 79,8 | 27,6 | Upit i vektor se proširuju u svakom koraku (dva `vpmovzxbw`, port 5). Svaki vektor ima svoj horizontalni zbir. Liste se za svaki upit ponovo čitaju iz RAM-a (DRAM Bound 22,9 %). |
| `IvfFlatU8::search` (petlja) | 21 % | **50,5** | 10,0 | Za svaki vektor: indirektni poziv funkcije, pretvaranje u float i provjera u heapu. |

### Poboljšanje 1: blok-jezgro (`u8avx2b`)

**Šta** (`l2_u8_batch_avx2`, `IvfFlatU8` sa `U8BatchFn`):
- jedan poziv po listi umjesto po vektoru;
- upit se u int16 proširi jednom po upitu, pa po 16 elemenata ostaje jedan `vpmovzxbw` umjesto dva;
- 4 vektora odjednom: dijele učitani dio upita, a horizontalni zbir je zajednički (tri `vphaddd` za sva četiri);
- kandidati se odbacuju jednim cjelobrojnim poređenjem sa najlošijim od k (`TopK::full`, `TopK::worst`) prije heapa.

**Efekat po funkcijama:**
- jezgro: 79,8 → **56,4** instrukcija po vektoru (−29 %);
- petlja pretrage: 50,5 → **7,1** instrukcija po vektoru (−86 %);
- ukupno: oko 130 → 64 instrukcije po vektoru.

**Vrijeme:** 1,25 → 1,00 s, samo **1,24×**. Memorijske zastavice su se vratile: Memory Bound 37,0 %, DRAM Bound 29,9 %, Memory Bandwidth 82,7 %.

**Zašto:** posla je upola manje, ali isti bajtovi i dalje dolaze iz RAM-a, pa čekanje na memoriju postaje veći dio vremena. Dokaz je Memory Bound u funkciji udaljenosti: 23,1 % kod `u8avx2` i **39,9 %** kod `u8avx2b`. Taktova po vektoru je skoro isto (27,6 → 36,1 u jezgru, uz 10,0 → 1,3 u petlji). Računanje više ne koči, koči memorija.

### Poboljšanje 2: upiti grupisani po listi (`u8avx2bq`)

**Šta:**
1. Prvo se za sve upite izaberu liste (iste kao u skalarnoj verziji).
2. Onda se pravi obrnuta mapa: za svaku listu, koji je upiti traže (CSR).
3. Svaka lista se obradi **jednom** za sve svoje upite.

Prosječna lista ima 3906 vektora × 128 B = 0,5 MB i staje u L2 keš P-jezgra (1,25 MB). Zato se iz RAM-a učita jednom, a ne oko 125 puta (1000 upita × 32 liste / 256 listi). Po seriji od 1000 upita iz RAM-a ide ~128 MB (cijela baza u `uint8`) umjesto 1000 × 16,7 MB = 16,7 GB.

**Tačnost:** redoslijed obilaska je drugačiji, ali top-k ima strogi poredak (udaljenost, pa manji ID), pa je rezultat isti bez obzira na redoslijed. To potvrđuju testovi (tri slučaja: obično, manje kandidata od k, nprobe > nlist) i SIFT1M, gdje je svih 1000 upita identično.

**Ograničenje:** sve upite treba imati unaprijed (paketna obrada). To odgovara mjerenju propusnosti (QPS) na 1000 upita, ali ne skraćuje čekanje na odgovor za jedan upit.

**Efekat** (funkcija udaljenosti, P-jezgro):

| Metrika | `u8avx2` | `u8avx2b` | **`u8avx2bq`** |
|---|---|---|---|
| Memory Bound | 23,1 % | 39,9 % | **2,9 %** |
| DRAM Bound | 22,9 % | 32,7 % | **2,4 %** |
| Retiring (koristan posao) | 59,8 % | 30,3 % | **73,0 %** |
| taktova po elementu | 0,22 | 0,28 | **0,11** |
| instrukcija po elementu | 0,62 | 0,44 | 0,44 |
| RAM cijelog sistema, prosjek (Memory Access) | 14,1 GB/s | 15,4 GB/s | **3,5 GB/s** |
| Memory Access: označeno | Memory, DRAM | Memory, L3, DRAM | **ništa** |
| SIFT1M (1000 upita) | 1,25 s | 1,00 s | **0,49 s** |

| SIFT1M, jedno pokretanje | vrijeme | od `scalar` | od `avx2x4` | od `u8avx2` |
|---|---|---|---|---|
| `scalar` | 9,57 s | 1,00× | | |
| `avx2x4` | 3,15 s | 3,04× | 1,00× | |
| `u8avx2` | 1,25 s | 7,68× | 2,52× | 1,00× |
| `u8avx2b` | 1,00 s | 9,54× | 3,14× | 1,24× |
| **`u8avx2bq`** | **0,49 s** | **19,40×** | **6,38×** | **2,53×** |

![Ubrzanje po verziji](slike/17-u8blok.svg)

U kešu (SIFT10K) blok-jezgro donosi 1,52× u odnosu na `u8avx2` (11,53× od `scalar`), a grupisanje tamo nema šta dodati (11,61×), jer su podaci već u kešu.

### Šta je označeno sada (`u8avx2bq`) i zašto

Nijedna zastavica više ne govori o čekanju na memoriju (Memory Access analiza: 0 zastavica). Ostalo je 12 zastavica u uarch analizi:

| Zastavica | Vrijednost | Vrsta | Tačan razlog |
|---|---|---|---|
| Retiring | 67,8 % | zauzetost | Dvije trećine slotova radi koristan posao. VTune ga označava jer je sada glavni faktor: brže se može samo sa manje operacija. |
| Heavy Operations / Few Uops Instructions | 10,1 % | zauzetost | Instrukcije koje se dekodiraju u 2–4 mikrooperacije: `vpmovzxbw` sa memorijskim operandom (učitavanje i proširenje) i `vphaddd` (3 µop-a) u zajedničkom zbiru. |
| Cycles of 3+ Ports Utilized, ALU Operation Utilization | 74,4 %, 55,2 % | zauzetost | U tri četvrtine taktova jezgro izvršava 3 ili više mikrooperacija istovremeno. |
| Port 0 / Port 1 | 72,3 % / 67,1 % | zauzetost | `vpmaddwd` (množenje) radi samo na portovima 0 i 1, a `vpsubw` i `vpaddd` dijele iste portove. Ova dva porta su skoro stalno zauzeta: granica je propusnost množenja. |
| Port 6 | 39,1 % | zauzetost | Grananja i skalarni brojači: petlje po vektorima, listama i upitima i filter prije heapa. |
| Core Bound, Port Utilization, Cycles of 2 Ports Utilized | 19,4 %, 25,4 %, 10,2 % | čekanje | Ciklusi u kojima rade samo 1–2 porta: lanac zavisnih instrukcija u zajedničkom zbiru (tri `vphaddd`, pa sabiranje polovina), prelazi između listi i upita, filter sa poređenjem i skokom. |
| Back-End Bound | 28,1 % | zbir | Memory Bound 8,7 % + Core Bound 19,4 %. Memory Bound cijelog programa je uglavnom izvan pretrage (učitavanje i provjera indeksa od 492 MB, `memcmp`); u funkciji udaljenosti je 2,9 %. |

Više nisu označeni Memory Bound, DRAM Bound, Memory Bandwidth (7,4 %), SQ Full (0,3 %) ni L3 Bound (0,3 %).

**Zaključak:** jedno jezgro je sada ograničeno računanjem, i to propusnošću množenja na portovima 0 i 1, a ne memorijom. Sistem iz RAM-a čita 3,5 GB/s od mogućih 47 GB/s.

**Moguće dalje:**
- **AVX-VNNI** (`vpdpwssd`, ima ga Alder Lake): spaja `vpmaddwd` i `vpaddd` u jednu instrukciju, pa ima manje mikrooperacija na portovima 0 i 1. Nije urađeno.
- **Više jezgara (OpenMP):** pošto memorija više nije granica, trebalo bi da skalira skoro linearno na P-jezgrima.

**Napomene o snimanju:**
- `u8avx2b` i `u8avx2bq` su snimljeni sa `collect.ps1 -Repeats 12`. Pretraga je toliko brza da bi sa 3 ponavljanja učitavanje i provjera indeksa činili veliki dio snimanja i iskrivili zastavice cijelog programa. `tabela.py` broj ponavljanja čita iz loga.
- Kod `u8avx2bq / uarch-exploration` sam `vtune.exe` je pao pri izlazu (0xC0000005), nakon što je snimanje i obrada završena ("100 % done"); program je normalno završio. Rezultat je ispravan: izvještaji (CSV) su napravljeni ručno sa `vtune -report`, a `memory-access` je snimljen posebno (`-Analyses memory-access`).

## 9. Zaključak

Početna verzija ne čeka na memoriju: ograničava je lanac zavisnih sabiranja (2 takta po elementu) i to što je sav posao skalaran.

SIMD faza je pokazala koliko koji pristup donosi:
- **kompajler sam (bez `-ffast-math`):** 1,26×, jer lanac ostaje;
- **`omp simd`:** 2,12×;
- **ručni AVX2 + FMA sa četiri akumulatora:** 2,39× na SIFT1M i 6× kad su podaci u kešu, uz 8× manje instrukcija po elementu i identične rezultate.

Nakon toga je usko grlo memorija: VTune na neopterećenom računaru pokazuje Memory Bound 42 % i DRAM Bound 44 %, a jedno jezgro ne povuče više od ~13,6 GB/s (18,7 GB/s u režimu Best performance), dok ista funkcija iz keša čita 35 GB/s (45,7 GB/s). Dalje ubrzanje zato ne dolazi od bržeg računanja, nego od manje bajtova po upitu ili od više jezgara.

**Mogući sljedeći koraci:**
- **OpenMP:** više jezgara znači više istovremenih zahtjeva prema memoriji.
- **Vektori kao `uint8`:** SIFT vrijednosti su 0–255, pa bi to bilo 4× manje bajtova uz tačne udaljenosti.
- **Grupisanje upita po listi:** jedna učitana lista služi više upita, pa se podaci više puta iskoriste.

## 10. Moguća pitanja

**Ako je zavisnost granica, zašto VTune kaže Retiring, a ne Core Bound?**
Lanac sabiranja traje 2 takta po elementu, a za to vrijeme procesor izvrši ostalih 6 instrukcija petlje. Portovi su zauzeti, pa top-down vidi koristan posao. Zavisnost se vidi u brojkama: tačno 2 takta po elementu, a uklanjanjem lanca (`scalar4`) takti padaju za ~30 %.

**Zašto auto-vektorizacija ne daje više?**
Bez `-ffast-math` kompajler mora sačuvati redoslijed sabiranja, pa vektorizuje samo oduzimanje i množenje, a sabira i dalje jedno po jedno. `omp simd reduction` mu eksplicitno dozvoljava drugačiji redoslijed i daje 2,12×.

**Zašto AVX2 nije 8× brže?**
Iz keša jeste blizu: 6,06×. Iz RAM-a ograničava propusnost memorije jednog jezgra (~13,6 GB/s); vidi sekciju 7.

**Zašto 4 akumulatora uz AVX2 donose samo 4 % na SIFT1M?**
Zato što računanje tamo više nije granica, nego memorija. U kešu ista promjena donosi ~19 %.

**Da li je Energy Saver uticao na rezultate?**
Na apsolutna vremena jeste: sve je 1,3–1,4× sporije. Na zaključke nije. Kontrolno mjerenje u režimu Best performance daje isti poredak varijanti i ubrzanje AVX2 verzije 2,52× (umjesto 2,39×), a memorija i dalje ograničava (sekcija 8).

**Kako znate da je rezultat isti?**
`ivf-bench` poredi svih 1000 upita sa skalarnom referencom, ID po ID i udaljenost po udaljenost. Testovi provjeravaju sve varijante za d od 1 do 130. Za SIFT su udaljenosti tačne u floatu, pa poređenje može biti na tačnu jednakost.

**Zašto vezivanje za jedno jezgro?**
Procesor ima P i E jezgra; ista pretraga na E-jezgru traje 2,3× duže. Bez vezivanja vrijeme zavisi od toga gdje operativni sistem stavi program.

**Zašto je indeks sačuvan, a ne pravljen svaki put?**
Izgradnja na SIFT1M traje ~1,5 min, a brža udaljenost bi dala malo drugačije centroide. Ovako sve varijante mjere na bit-identičnom indeksu.

## 11. Snimci ekrana (dokaz pokretanja)

Snimci stvarnih pokretanja na ovom računaru (folder [`slike/`](slike/)). VTune snimci prikazuju početni pogled (Summary) ponovljenog snimanja na neopterećenom računaru. Taj pogled sažima cijelo snimanje, sa svim nitima, pa se brojke u njemu malo razlikuju od tabela po funkciji iz sekcije 6.

**Pretraga, samostalno pokretanje (vezano za P-jezgro):**

![ivf-bench, skalarna verzija](slike/01-ivf-bench-scalar.png)
*Skalarna verzija: 12,03 s za 1000 upita, 83,2 QPS.*

![ivf-bench, AVX2 + FMA sa 4 akumulatora](slike/02-ivf-bench-avx2x4.png)
*`avx2x4`: 4,93 s, 202,9 QPS, rezultat identičan skalarnoj referenci (1000/1000 upita).*

**VTune, skalarna verzija:**

![VTune hotspots, scalar](slike/03-vtune-scalar-hotspots.png)
*Hotspots: `ann::l2_scalar` troši 93,4 % CPU vremena; vidi se i komandna linija sa vezivanjem za jezgro (`start /affinity 4`).*

![VTune microarchitecture exploration, scalar](slike/04-vtune-scalar-uarch-exploration.png)
*Microarchitecture Exploration, P-jezgro: Retiring 67,1 %, Back-End Bound 12,5 % (Memory Bound 8,0 %, Core Bound 4,5 %), Vector Capacity Usage 6,2 %.*

![VTune memory access, scalar](slike/05-vtune-scalar-memory-access.png)
*Memory Access, P-jezgro: Memory Bound 7,2 %, DRAM Bound 4,9 %.*

**VTune, `avx2x4`:**

![VTune hotspots, avx2x4](slike/06-vtune-avx2x4-hotspots.png)
*Hotspots za AVX2 verziju. Ovaj pogled prikazuje AVX2 intrinzike kao zasebne funkcije, pa `l2_avx2_fma4` nosi samo dio vremena (vidi sekciju 8).*

![VTune microarchitecture exploration, avx2x4](slike/07-vtune-avx2x4-uarch-exploration.png)
*Microarchitecture Exploration, P-jezgro: Back-End Bound 65,2 %, od toga Memory Bound 39,3 % (DRAM Bound 40,8 %, unutar njega Memory Bandwidth 90,9 %) i Core Bound 25,9 %; Vector Capacity Usage 48,3 %.*

![VTune memory access, avx2x4](slike/08-vtune-avx2x4-memory-access.png)
*Memory Access, P-jezgro: Memory Bound 40,5 %, DRAM Bound 39,3 %.*

## Kako ponoviti

```bash
# iz implementacija/
./build/Release/prs_ann ivf-bench data/sift 256 32 1000 5 avx2x4      # vrijeme + provjera
powershell -ExecutionPolicy Bypass -File scripts/vtune/collect.ps1 -Distances scalar,avx2x4   # kao administrator
python scripts/vtune/tabela.py scalar avx2x4                          # tabele iz CSV-ova
python scripts/vtune/grafikoni.py                                     # grafikoni 09–13 (SVG)
```

Detaljno uputstvo je u `implementacija/README.md`, sekcija 12.

Fajlovi:
- **sirovi CSV izvještaji:** `rezultati/<varijanta>/` i `rezultati/scalar-pocetno/` (prvo snimanje);
- **vremena:** `rezultati/vremena-sift1m.txt` i `rezultati/vremena-sift10k-u-kesu.txt`;
- **asembler optimizovanih funkcija:** `rezultati/asembler-optimizovane.txt`.
