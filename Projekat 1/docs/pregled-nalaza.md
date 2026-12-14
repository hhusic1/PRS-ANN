# Pregled nalaza: od označenih VTune vrijednosti do OpenMP-a

Ovaj dokument skuplja na jednom mjestu sve nalaze iz dva posljednja koraka projekta:

- **Dio I:** zašto je VTune označio toliko vrijednosti, šta je tačan razlog za svaku i kako smo ih riješili (razmotavanje petlje, `uint8` vektori, blok-jezgro, grupisanje upita po listi). Detalji: [`vtune/izvjestaj.md`](vtune/izvjestaj.md), sekcije 7, 8a i 8b.
- **Dio II:** OpenMP na sve što je urađeno do tada (pretraga za sve varijante, k-means, punjenje listi). Detalji: [`openmp/izvjestaj.md`](openmp/izvjestaj.md).

Za svaki nalaz: **šta smo pitali**, **šta smo uradili**, **rezultat**, **grafikon**, **tačan razlog** i **dokaz** (koja metrika ili mjerenje to pokazuje). Gdje je nešto tumačenje, a ne mjerenje, to je napisano.

## Kako se čita ime varijante

Ime se slaže od dijelova. Primjer: **`u8avx2bq-liste`** = `u8` + `avx2` + `b` + `q` + `-liste`.

| dio imena | značenje | gdje je objašnjeno |
|---|---|---|
| `scalar` | obična petlja, jedan broj po instrukciji; referenca za tačnost | polazna tačka |
| `auto` | kompajler sam vektorizuje petlju (`-O3`) | SIMD faza |
| `omp` | `#pragma omp simd reduction`: kompajleru dozvolimo da preuredi sabiranje. **To je SIMD, ne OpenMP niti** | SIMD faza |
| `avx2` | ručno pisane AVX2 + FMA instrukcije, 8 floatova odjednom | SIMD faza |
| broj na kraju (`4`, `8`, `16`) | broj akumulatora, tj. nezavisnih zbirova; bez broja = 1 | sekcija 4 |
| `u8` | vektori kao `uint8`, 1 bajt po broju umjesto 4; rezultat identičan jer SIFT ima cijele brojeve 0–255 | sekcija 5 |
| `b` | blok-jezgro: 4 vektora odjednom, jedan poziv po listi | sekcija 6 |
| `q` | upiti grupisani po listi: lista se pročita jednom za sve upite koji je traže | sekcija 7 |
| `-liste` | OpenMP strategija: niti dijele liste umjesto blokova upita | sekcija 8 |

Raniji dio (sekvencijalna verzija, prvo VTune snimanje i SIMD faza) je već prezentovan; ovdje je samo polazna tačka.

## Cijeli put u jednoj slici

![Cijeli put: ubrzanje u odnosu na sekvencijalni scalar](openmp/slike/13-pregled.svg)

```mermaid
flowchart LR
    A["<b>avx2x4</b> (float, SIMD)<br/>12 zastavica: jezgro čeka RAM"]
    B["<b>u8avx2</b><br/>4× manje bajtova<br/>Memory Bound 40 → 20 %"]
    C["<b>u8avx2b</b><br/>pola instrukcija, a samo 1,24×:<br/>opet čeka RAM"]
    D["<b>u8avx2bq</b><br/>lista se čita jednom za sve upite<br/>Memory Bound 2,9 %"]
    E["<b>OpenMP, 16 niti</b><br/>u8avx2bq-liste 0,107 s<br/><b>85×</b> od scalar"]
    A -->|"SIFT vrijednosti su 0–255"| B
    B -->|"manje rada po vektoru"| C
    C -->|"ponovna upotreba iz keša"| D
    D -->|"memorija više nije granica"| E
```

| Korak | SIFT1M, 1000 upita | Šta ga je ograničavalo | Šta smo uradili |
|---|---|---|---|
| `scalar` | 9,05 s | lanac zavisnih sabiranja | (SIMD faza, već prezentovano) |
| `avx2x4` | 3,46 s | propusnost memorije jednog jezgra | `uint8` vektori |
| `u8avx2b` | 1,20 s | i dalje RAM (isti bajtovi za svaki upit) | grupisanje upita po listi |
| `u8avx2bq` | 0,57 s | računanje: množenje na portovima 0 i 1 | više jezgara (OpenMP) |
| `u8avx2bq-liste`, 16 niti | **0,107 s** | dijeljeni resursi hibridnog procesora | — |

Vremena u tabeli su iz OpenMP serije (jedna nit na P-jezgru, režim Best performance). Vremena u Dijelu I su iz drugih pokretanja, pa se porede samo brojevi iz iste tabele.

> **Režim napajanja.** Prva VTune snimanja `scalar` i `avx2x4` rađena su uz Windows Energy Saver; sve ostalo (vremena za razmotavanje, `uint8`, blok, grupisanje i cijela OpenMP faza) u režimu Best performance. Energy Saver je sve usporio 1,3–1,4×, ali poredak i zaključci ostaju isti ([`vtune/izvjestaj.md`](vtune/izvjestaj.md), sekcija 8). Ako se pitanje pojavi: jedno jezgro iz RAM-a čita ~13,6 GB/s uz Energy Saver i ~18,7–19,3 GB/s u Best performance.

---

# Dio I: Označene vrijednosti u VTune-u

## 1. Kako čitati zastavicu

VTune crvenom zastavicom označava svaku metriku koja prijeđe njegov prag za "mogući problem". Spisak smo izvukli iz samog VTune-a (`vtune -report summary -report-knob show-issues=true`, skripta [`zastavice.py`](../implementacija/scripts/vtune/zastavice.py)).

Ključno je da postoje **dvije vrste zastavica**:

| Vrsta | Metrike | Šta znači |
|---|---|---|
| **Čekanje** | Back-End / Memory / DRAM / L3 Bound, Memory Bandwidth, SQ Full, Core Bound, Port Utilization, Front-End Bound | slotovi propadaju: instrukcije čekaju podatke ili izvršnu jedinicu |
| **Zauzetost** | Retiring, Heavy Operations, Cycles of 3+ Ports Utilized, Port 0/1/6 | jezgro radi punim kapacitetom; brže se može samo sa manje operacija |

Zato **broj zastavica nije mjera kvaliteta**: najbrža verzija na jednom jezgru (`u8avx2bq`) ima isto zastavica kao `avx2x4` (12), ali su sve iz grupe "zauzetost".

![Zastavice po verziji](vtune/slike/15-zastavice.svg)

| Verzija | čeka memoriju | čeka izvršne jedinice | zauzetost | ostalo | ukupno | SIFT1M |
|---|---:|---:|---:|---:|---:|---:|
| `scalar` | 0 | 0 | 0 | 1 (Front-End) | 1 | 9,57 s |
| `avx2x4` | **8** | 3 | 0 | 1 | 12 | 3,15 s |
| `u8avx2` | 2 | 2 | 1 | 1 | 6 | 1,25 s |
| `u8avx2b` | **8** | 2 | 0 | 1 | 11 | 1,00 s |
| `u8avx2bq` | **0** | 3 | **8** | 1 | 12 | **0,49 s** |

(P-jezgro, uarch-exploration + memory-access; "ostalo" je Back-End Bound kao zbir ili Front-End. Vremena iz jednog pokretanja svih verzija.)

![Top-down po verziji](vtune/slike/16-top-down-verzije.svg)

## 2. Zašto je `avx2x4` imao 12 zastavica

Osam od 12 zastavica (Back-End Bound 65,2 %, Memory Bound 39,3 %, DRAM Bound 40,8 %, Memory Bandwidth 90,9 %, L3 Bound 6,3 %, SQ Full 4,8 % ...) govori isto: **jezgro čeka RAM**.

**Tačan razlog**, tri dijela:

1. **Nema ponovne upotrebe podataka.** Svaki upit skenira 130.769 vektora × 512 B = **67 MB**, skoro 4× više od L3 keša (18 MB). Sljedeći upit čita druge liste. Svaki bajt dolazi iz RAM-a i koristi se jednom.
2. **SIMD je ubrzao računanje, a ne memoriju.** Po bajtu se rade ~0,75 FLOP-a (oduzimanje i FMA na 4 B). Pri 13,6 GB/s to je ~10 GFLOP/s, a jezgro sa dvije AVX2 FMA jedinice može ~100. Jezgro bi računalo ~10× brže nego što memorija dostavlja.
3. **Jedno jezgro ima ograničen broj zahtjeva u toku.** SQ Full znači da je red jezgra prema L3 i RAM-u (Super Queue) pun. Propusnost ≈ broj zahtjeva × 64 B / kašnjenje (Littleov zakon): ~20 zahtjeva × 64 B / ~100 ns ≈ 13,6 GB/s. Platforma ima ~45 GB/s, ali ih jedno jezgro ne može tražiti brže.

**Dokaz:**
- unutar DRAM Bound-a 90,9 % je propusnost (*Memory Bandwidth*), a samo 5,2 % kašnjenje;
- ista funkcija iz keša (SIFT10K) čita 35–58 GB/s, dakle računanje nije granica;
- više akumulatora iz RAM-a ne pomaže (+4 %, sekcija 4 ispod);
- Memory Access analiza nezavisno kaže isto: Memory Bound 40,5 %, DRAM Bound 39,3 %.

![Propusnost skeniranja: RAM naspram keša](vtune/slike/11-propusnost.svg)

## 3. Ostale zastavice: razlog i šta je urađeno

| Zastavica | Vrijednost | Tačan razlog | Šta je urađeno / zaključak |
|---|---|---|---|
| Core Bound, Port Utilization (`avx2x4`) | 25,9 %, 23,9 % | FP instrukcije idu samo na portove 0, 1 i 5; SIFT vektor ima 128 brojeva, pa petlja ima samo 4 koraka, a horizontalni zbir i heap su lanac instrukcija na jednom portu | `uint8` jezgro: 16 vrijednosti po instrukciji (`vpmaddwd`) umjesto 8 |
| Front-End Bound (`scalar`) | 15,5 % | petlja od 7 instrukcija sa skokom na kraju svake iteracije; isporuka iz *Loop Stream Detectora* se prekida | razmotavanje (`scalar8`): **15,5 → 1,7 %**, 1,89× brže |
| Bad Speculation (`scalar`, nije označeno, ali je pitano) | 5–6 % | izlaz iz petlje od 128 iteracija pogriješi jednom po udaljenosti: ~15–20 taktova kazne na ~254 takta = 6–8 % | potvrda: `avx2x4` (4 iteracije) ima 0,2 % |
| Effective Core Utilization | ~6 % / 5 % | program namjerno radi u jednoj niti, vezan za jedno P-jezgro, da mjerenje bude stabilno | **OpenMP faza** (Dio II) |
| 9 zastavica na E-jezgru (`avx2x4`) | npr. 51,4 % | na E-jezgrima je samo 0,016 % taktova (uzorci drugih procesa i samog VTune-a); iste vrijednosti se ponavljaju u više metrika | zanemariti: šum premalog uzorka |
| Microarchitecture Usage | 25,7 % | sažetak Retiring-a; nizak iz istog razloga kao memorija | rješava se zajedno sa memorijom |

## 4. Eksperiment: razmotavanje na 8 i 16 akumulatora

**Pitanje:** da li više nezavisnih akumulatora ubrzava pretragu ili bolje koristi memoriju?

![Razmotavanje: 1, 4, 8 i 16 akumulatora](vtune/slike/13-razmotavanje.svg)

| Varijanta | SIFT1M (RAM) ubrzanje | SIFT10K (keš) ubrzanje |
|---|---:|---:|
| `scalar4` / `scalar8` / `scalar16` | 1,52× / **1,89×** / 1,73× | 1,74× / 1,63× / 1,23× |
| `avx2x4` / `avx2x8` / `avx2x16` | 3,65× / **3,79×** / 3,44× | 5,23× / **6,40×** / 4,14× |

**Nalazi i razlozi:**
1. **AVX2 iz RAM-a ne dobija ništa** (21,3–22,2 GB/s za 1, 4 i 8 akumulatora; `avx2x8` +4 %). Razlog: granica je memorija jednog jezgra, a razmotavanje ubrzava samo računanje.
2. **U kešu 8 akumulatora pomaže** (6,40× naspram 5,23×), jer tamo odlučuje računanje, a 8 nezavisnih lanaca bolje puni FMA jedinice.
3. **16 akumulatora je sporije svuda.** Razlog: x86 sa AVX2 ima 16 vektorskih registara (ymm). Sa 16 akumulatora nema mjesta i za učitane vrijednosti, pa kompajler jedan akumulator drži na steku i u svakom koraku ga čita i piše (`vfmadd213ps (%rsp)`, `vmovups %ymm0,(%rsp)`).
   **Dokaz u VTune-u:** `avx2x16` ima **Store Bound 13,3 %**, a `avx2x4` i `avx2x8` 0 %.
4. **Više instrukcija po elementu sa više akumulatora** (0,89 → 1,17 → 1,45). Razlog: petlja se po pozivu izvrši samo 1–2 puta (128 brojeva), pa se fiksni trošak (sabiranje akumulatora, čuvanje registara xmm6–xmm15 koje traži Windows x64 konvencija) ne raspodijeli.

**Zaključak:** razmotavanje ne ruši granicu memorije. Treba čitati **manje bajtova** ili koristiti **više jezgara**.

## 5. Poboljšanje: vektori kao `uint8` (`u8avx2`)

**Ideja:** SIFT vrijednosti su cijeli brojevi 0–255, pa stanu u jedan bajt **bez gubitka**: 128 B po vektoru umjesto 512 B, 16,7 MB po upitu umjesto 67 MB. Udaljenost je cijeli broj (najviše 128 · 255² < 2²⁴), pa je i u floatu tačna: rezultat je identičan, 1000/1000 upita.

**Jezgro:** 16 bajtova se proširi u int16 (`vpmovzxbw`), oduzme (`vpsubw`), a `vpmaddwd` kvadrira i sabere parove u int32.

![uint8 vektori: ubrzanje](vtune/slike/14-uint8.svg)

| Metrika (P-jezgro) | `avx2x8` (float) | `u8avx2` |
|---|---:|---:|
| SIFT1M (isto pokretanje; najbrža float je `avx2x4`, 3,34 s) | 3,50 s | **1,36 s**: 2,45× brže od `avx2x4` |
| Memory Bound | 39,6 % ⚑ | **19,6 %** |
| SQ Full | 2,8 % ⚑ | **0,3 %** |
| Memory Bandwidth (u DRAM Bound) | 92,7 % ⚑ | 71,8 % |
| Retiring (koristan posao), funkcija udaljenosti | 28,4 % | **59,8 %** |
| taktova po elementu | 0,79 | **0,22** |
| zastavica na P-jezgru (uarch) | 11 | **4** |

**Zašto:** memorija je bila granica, pa 4× manje bajtova daje najveći dobitak. U kešu je dobitak samo 1,11×, jer tamo memorija nije bila granica: to potvrđuje da je razlog bio upravo broj bajtova.

## 6. Blok-jezgro (`u8avx2b`): pola instrukcija, a samo 1,24×

**Šta je ostalo poslije `uint8`** (VTune po funkcijama):
- funkcija udaljenosti: 79,8 instrukcija po vektoru (upit se proširuje za svaki vektor, svaki vektor ima svoj horizontalni zbir);
- petlja pretrage: 50,5 instrukcija po vektoru (indirektni poziv, pretvaranje u float, heap).

**Šta smo uradili:** jedan poziv po listi; upit se u int16 proširi jednom; 4 vektora dijele učitani upit i zajednički horizontalni zbir; kandidat se odbacuje jednim poređenjem prije heapa.

**Rezultat:** oko 130 → **64 instrukcije po vektoru**, a vrijeme samo 1,25 → 1,00 s (**1,24×**). Memorijske zastavice su se **vratile** (8): Memory Bound 37,0 %, DRAM Bound 29,9 %.

**Tačan razlog:** posla je upola manje, ali **isti bajtovi** i dalje dolaze iz RAM-a za svaki upit. Kad se računanje skrati, čekanje na memoriju postaje veći dio vremena.
**Dokaz:** Memory Bound u funkciji udaljenosti 23,1 % → **39,9 %**.

Ovo je važan nalaz za prezentaciju: **manje instrukcija ne pomaže ako se ne smanji promet sa memorijom.**

## 7. Grupisanje upita po listi (`u8avx2bq`)

**Ideja:** umjesto "za svaki upit, pročitaj njegove 32 liste", radi se "za svaku listu, obradi sve upite koji je traže".

1. Za sve upite se izaberu liste (iste kao sekvencijalno).
2. Napravi se obrnuta mapa: lista → upiti koji je traže (CSR).
3. Svaka lista se obradi **jednom** za sve svoje upite.

| | Po upitu (`u8avx2b`) | Po listi (`u8avx2bq`) |
|---|---|---|
| Koliko puta se lista čita iz RAM-a | ~125 (1000 upita × 32 / 256 listi) | **1** |
| Promet za 1000 upita | 1000 × 16,7 MB = **16,7 GB** | cijela baza u `uint8` ≈ **128 MB** |
| Gdje je lista dok se koristi | iz RAM-a | prosječna lista 0,5 MB staje u **L2** P-jezgra (1,25 MB) |

**Tačnost:** redoslijed obilaska je drugačiji, ali top-k ima strogi poredak (udaljenost, pa manji ID), pa je rezultat identičan (1000/1000).

![Ubrzanje po verziji](vtune/slike/17-u8blok.svg)

| Funkcija udaljenosti, P-jezgro | `u8avx2` | `u8avx2b` | **`u8avx2bq`** |
|---|---:|---:|---:|
| Memory Bound | 23,1 % | 39,9 % | **2,9 %** |
| DRAM Bound | 22,9 % | 32,7 % | **2,4 %** |
| Retiring | 59,8 % | 30,3 % | **73,0 %** |
| RAM cijelog sistema (Memory Access) | 14,1 GB/s | 15,4 GB/s | **3,5 GB/s** |
| Memory Access zastavice | Memory, DRAM | Memory, L3, DRAM | **nijedna** |
| SIFT1M | 1,25 s | 1,00 s | **0,49 s** (19,4× od `scalar`) |

**Šta je označeno sada i zašto:** 12 zastavica, sve "zauzetost" ili posljedica zauzetosti:
- **Port 0 / Port 1: 72,3 % / 67,1 %.** `vpmaddwd` (množenje) radi samo na portovima 0 i 1, a `vpsubw` i `vpaddd` dijele iste portove. **Granica je propusnost množenja, ne memorija.**
- Retiring 67,8 %, Cycles of 3+ Ports 74,4 %: jezgro radi punim kapacitetom.
- Core Bound 19,4 %: lanac `vphaddd` u zajedničkom zbiru i prelazi između listi.

**Zaključak Dijela I:** jedno jezgro je sada ograničeno računanjem, a ne memorijom; sistem čita 3,5 GB/s od ~45 mogućih. To je tačno uslov pod kojim **više jezgara treba da pomogne**, i to je bila polazna tačka OpenMP faze.

---

# Dio II: OpenMP

## Sve varijante i sva poređenja

![Sve varijante pri 1, 4, 8 i 16 niti](openmp/slike/04-varijante.svg)

**Svih 15 varijanti** (SIFT1M, 1000 upita, `nprobe` 32, upita u sekundi):

| | varijanta | 1 nit | 16 niti | GB/s pri 16 niti |
|---|---|---:|---:|---:|
| float | `scalar` | 89 | 722 | 48,3 |
| | `scalar4` / `scalar8` / `scalar16` | 137 / 133 / 128 | 723 / 727 / 690 | 46–49 |
| | `auto` | 124 | 720 | 48,2 |
| | `omp` | 241 | 712 | 47,7 |
| | `avx2` / `avx2x4` / `avx2x8` / `avx2x16` | 235 / 250 / 264 / 225 | 726 / 727 / 724 / 722 | 48–49 |
| `uint8` | `u8` | 112 | 1 192 | 20,0 |
| | `u8avx2` | 550 | 3 424 | 57,3 |
| | `u8avx2b` | 773 | 3 500 | 58,6 |
| | `u8avx2bq` | 1 395 | 8 159 | 136,6 |
| | `u8avx2bq-liste` | 1 454 | **9 207** | 154,1 |

- **Svih 10 float varijanti sa 16 niti daje ~720 QPS**, koliko god bile brze na jednoj niti. **Razlog:** sve čitaju ~48 GB/s, a to je zid memorije (sekcija 10). Brži kod na jednom jezgru samo ranije stigne do zida.
- **Zid prelaze samo `uint8` i grupisanje.** **Razlog:** `uint8` čita 4× manje bajtova, a grupisanje čita listu iz RAM-a jednom za više upita (GB/s iznad ~48 je logički protok, dio dolazi iz keša).
- Ovdje jedna nit nije vezana za P-jezgro, pa je `scalar` sa 1 niti sporiji nego u seriji skaliranja (11,25 s naspram 9,05 s). Izvor: [`openmp/rezultati/tabele.md`](openmp/rezultati/tabele.md), (b).

**Sva poređenja u OpenMP fazi.** Osnovno je SIFT1M, `nlist` 256, `nprobe` 32, 1000 upita, `dynamic`; svaka serija mijenja jednu stvar:

| situacija | šta se mijenja | grafikon | glavni rezultat | sekcija |
|---|---|---|---|---|
| Jako skaliranje | 1–16 niti, isti posao | 01, 02 | `scalar` 6,46×, `avx2x4` 2,50×, `liste` 5,38× | 10 |
| Sve varijante | 15 varijanti × 1, 4, 8, 16 niti | 04 | float sve ~720 QPS | ovdje |
| Propusnost | logički GB/s naspram `mem-bench` | 03 | float staje na ~48 GB/s | 10 |
| Hibridni procesor | 4 P; 4 P sa HT; 8 E; svih 16; Windows bez maske | 06 | E ≈ 0,5 P skalarno, ≈ 0,3 P za AVX2 | 11 |
| Raspoređivanje | `static`, `dynamic`, `guided`, komad 1–64, 3 pokretanja | 05, 14, 16 | `dynamic` (komad 1) najbrži svuda; `guided` 1–6 %, `static` do 14 % sporiji | 12 |
| Broj blokova (`u8avx2bq`) | 1–64 bloka upita po niti | 15 | 1 blok po niti 18 % brži od 4 | 12 |
| Slabo skaliranje | 500 upita po niti | 07 | efikasnost 0,36 ≈ jako 0,40 | 13 |
| `nprobe` | 1, 8, 32, 128 | 08 | recall 0,47 / 0,93 / 0,998 / 0,999; 9 792 QPS pri 32 | 14 |
| `nlist` | 256, 1024, 4096 | 09 | `avx2x4` ubrzava tačno koliko manje čita | 10 |
| k-means i punjenje listi | 1–16 niti; k-means i sa `avx2x4` | 10 | 6,55× i 6,43×; peta nit (E) usporava uz `static` | 15 |
| Lažno dijeljenje | 4 rasporeda suma × `static`/`dynamic` × 8/16 niti | 11 | nema efekta | 15 |
| VTune | 4 varijante × 8/16 niti × 4 analize | 12 | `avx2x4` čeka RAM, `liste` računa | 17 |
| Ispravnost | svako mjerenje naspram sekvencijalnog | – | 342/342 identično | 8 |

## 8. Šta je paralelizovano i kako znamo da je tačno

| Dio | Kako | Zašto baš tako |
|---|---|---|
| Pretraga (svih 15 varijanti) | `parallel for` po upitima, `schedule(runtime)` | upiti su nezavisni; svaki upit ima svoj heap, pa nema zaključavanja (kao u FAISS-u) |
| `u8avx2bq` | niti dijele **blokove upita**, unutar bloka lista po lista | zadržava grupisanje unutar bloka |
| `u8avx2bq-liste` | niti dijele **liste**; heap po niti po upitu, na kraju spajanje | svaka lista se čita jednom za svih 1000 upita, bez obzira na broj niti |
| k-means | paralelna dodjela tačaka, lokalne sume u `double` po niti, sabrane fiksnim redom | bez atomika; ponovljiv rezultat |
| Punjenje listi (`add`) | paralelno brojanje, sekvencijalan prefix sum, paralelno punjenje na ista mjesta | isti raspored kao sekvencijalno |

**Ispravnost:**
- **342 od 342** provjerena mjerenja na SIFT1M je identično sekvencijalnom: svih 1000 upita, svih 10 ID-eva i udaljenosti. **Razlog:** top-k ima strogi poredak, pa ni redoslijed obilaska ni spajanje heapova ne mijenjaju rezultat.
- **k-means je bit-identičan** sekvencijalnom za sva 32 mjerenja. **Razlog:** SIFT vrijednosti su cijeli brojevi 0–255, pa su sume u `double` tačne bez obzira na redoslijed sabiranja.
- 37 OpenMP testova + 86 sekvencijalnih, svi prolaze.

## 9. Procesor: zašto krive imaju tri dijela

i5-12500H: **4 P-jezgra** sa hyper-threadingom (logička 0–7) + **8 E-jezgara** (8–15). Niti se dodaju redom koji svakoj novoj niti daje najviše snage (maska afiniteta procesa):

| Niti | Gdje | Na grafikonima |
|---|---|---|
| 1–4 | jedna nit po P-jezgru | sivi pojas |
| 5–12 | E-jezgra | bijeli pojas |
| 13–16 | druga nit P-jezgara (hyper-threading) | sivi pojas |

## 10. Skaliranje i zid memorije

![Ubrzanje po broju niti](openmp/slike/01-ubrzanje-niti.svg)

| varijanta | S(4), P-jezgra | S(16), sva jezgra | Razlog |
|---|---:|---:|---|
| `scalar` | **3,88×** | 6,46× | na jednom jezgru ograničen računanjem (7,4 GB/s), pa ima prostora; staje tek kad dođe do zida (47,8 GB/s) |
| `avx2x4` | 2,21× | **2,50×** | već sa jednom niti čita 19,3 GB/s = 105 % onoga što jedno jezgro može čisto pročitati; platforma ima ~44 GB/s, pa više od ~2,3× ne može |
| `u8avx2b` | 2,91× | 4,01× | 4× manje bajtova, pa kasnije udari u zid |
| `u8avx2bq` | 3,29× | 3,92× | blok je nq / (4 · niti) upita: sa 16 niti samo ~16 upita, pa se lista manje puta iskoristi |
| `u8avx2bq-liste` | **3,88×** | **5,38×** | lista se čita jednom za svih 1000 upita bez obzira na broj niti |

![Propusnost skeniranja po broju niti](openmp/slike/03-propusnost.svg)

**Zid memorije, izmjeren** (`mem-bench`, čisto čitanje): 18,4 GB/s sa jednim P-jezgrom, 40,7 sa četiri, 43,6 sa osam, ~44–45 sa svim jezgrima.

- **Float varijante staju na ~48 GB/s** pri 16 niti, bez obzira na to koliko su brze na jednoj niti: `scalar` i `avx2x4` sa 16 niti traju isto (1,40 s naspram 1,39 s). Svih 10 float varijanti pri 16 niti daje ~720 upita u sekundi.
- **Zašto malo iznad `mem-bench`:** ne zbog keša. VTune pokazuje da `avx2x4` sve čita iz RAM-a (DRAM promet 109–115 % logičkog), a maksimum platforme mjeri na 46–47 GB/s. `mem-bench` (jedan tok čitanja po niti) jednostavno ne dostiže taj maksimum (sekcija 17).

![Sve varijante](openmp/slike/04-varijante.svg)

- **Grupisane `uint8` varijante "čitaju" 116–157 GB/s**, 2,6–3,6× više od platforme. **Razlog:** to je logički protok (bajtovi koje algoritam obradi); listu čitaju iz keša, a iz RAM-a samo jednom. **Dokaz (VTune, sekcija 17):** `u8avx2bq-liste` iz RAM-a čita samo 7–9 % bajtova koje obradi (5,5–8 GB/s).

**Zamka u tumačenju (Amdahl):** za `avx2x4` Amdahl daje serijski dio f = 0,228, ali to **nije serijski kod**. Dio koji se ne ubrzava je dijeljena propusnost memorije. Amdahlov model pretpostavlja da se paralelni dio ubrzava linearno, a ovdje to ne važi.

![Efikasnost po broju niti](openmp/slike/02-efikasnost.svg)

**Karp–Flatt na hibridnom procesoru:** od pete niti e raste i za `scalar` (0,010 → 0,035–0,098). Razlog nije veći serijski dio, nego to što je peta nit na **sporijem E-jezgru**. Zato se Amdahl računa samo iz n = 2–4 (jezgra iste snage).

**Dokaz da je `avx2x4` ograničen memorijom, iz drugog ugla (nlist):** sa 1024 i 4096 listi skenira se 3,8× i 12,9× manje vektora, a QPS `avx2x4` raste 3,8× i 12,5×: **brzina prati broj pročitanih bajtova**.

![nlist](openmp/slike/09-nlist.svg)

## 11. Hibridni procesor: E-jezgra i hyper-threading

![Afinitet](openmp/slike/06-afinitet.svg)

| varijanta | 4 P (55) | 8 P-logičkih (FF) | 8 E (FF00) | 16 (FFFF) | dobitak od HT |
|---|---:|---:|---:|---:|---:|
| `scalar` | 3,74× | 4,20× | 4,14× | 6,45× | **+12 %** |
| `avx2x4` | 2,21× | 2,17× | 2,15× | 2,49× | −2 % |
| `u8avx2b` | 2,87× | 3,39× | 2,89× | 3,99× | **+18 %** |
| `u8avx2bq` | 3,16× | 3,71× | 2,27× | 3,80× | **+17 %** |
| `u8avx2bq-liste` | 4,01× | 4,07× | 2,30× | 5,29× | +2 % |

**Nalazi i razlozi:**
- **8 E-jezgara = 4 P-jezgra za skalarni kod** (4,14× naspram 4,20×): jedno E-jezgro ≈ 0,5 P-jezgra (procjena iz omjera vremena).
- **Za AVX2 `uint8` E-jezgro vrijedi ~0,3 P-jezgra** (8 E daje samo 2,3×). **Razlog:** E-jezgra (Gracemont) izvršavaju 256-bitne AVX2 instrukcije kao dvije 128-bitne polovine, pa gube najviše upravo gdje je P-jezgro najjače. **Dokaz (VTune CPI, sekcija 17):** za `liste` P-jezgro izvrši 4,4 instrukcije po ciklusu, E-jezgro 1,5, tj. E ≈ 0,34 P i prije razlike u taktu.
- **`avx2x4` je svuda ~2,2×**: koja god jezgra, ograničava ga memorija.
- **Hyper-threading pomaže kodu koji čeka unutar jezgra:** `scalar` čeka lanac sabiranja (+12 %), `u8avx2b` keš i memoriju (+18 %; VTune: L3 Bound 24 %, DRAM Bound 30 %). Ne pomaže `avx2x4` (−2 %; DRAM Bound 66 %, memorija zasićena) ni `liste` (+2 %; Retiring 76 %, slotovi već puni). Za `u8avx2bq` (+17 %) VTune ne potvrđuje razlog (Memory Bound samo 7 %); provjera bi trebala snimanje sa 4 niti bez HT (sekcija 17).
- **Windows bez maske** je sa malo niti osjetno sporiji (`scalar` sa 4 niti 2,41× naspram 3,88×): raspoređivač ne zna da prvo treba popuniti P-jezgra po jedno.

## 12. Raspoređivanje: zašto `dynamic`

![Raspoređivanje](openmp/slike/05-raspored.svg)

| varijanta | niti | static | dynamic | guided | najgore / najbolje |
|---|---:|---:|---:|---:|---:|
| `scalar` | 16 | 1,424 | **1,398** | 1,437 | 2,8 % |
| `avx2x4` | 16 | **1,398** | 1,398 | 1,412 | 1,0 % |
| `u8avx2bq` | 16 | 0,152 | **0,132** | 0,151 | 15,1 % |
| `u8avx2bq-liste` | 16 | 0,149 | **0,106** | 0,127 | **40,7 %** |

**Razlozi:**
- **Po upitima** razlike su male (1–9 %): posao jednog upita je zbir 32 liste, pa se razlike među listama uprosječe. `dynamic` izravna razliku između P- i E-jezgara.
- **Po listama** jedinica posla je *veličina liste × broj upita koji je traže*. Popularne liste su i veće i češće tražene, pa je posao vrlo nejednak. `static` svakoj niti da isti broj listi, a nit sa popularnim listama kasni: **37–41 % sporije**.
- **`avx2x4`** ne zavisi od raspoređivanja (1 %): sve niti čekaju istu memoriju.
- Nejednakost listi raste sa brojem listi (imbalance 1,095 → 1,161 → 1,397 za 256 → 1024 → 4096 listi), pa je `dynamic` još važniji.

### Koji raspored i zašto (ponovljeno 3 puta, izvještaj sekcija 8.1–8.5)

Poseban izvještaj: [`openmp/raspored.md`](openmp/raspored.md).

![Šta radi svaka nit](openmp/slike/16-niti.svg)

- **`dynamic` sa komadom 1 je najbrži u svih 6 slučajeva** (3 varijante × 8/16 niti). Tabela gore je jedno pokretanje; između pokretanja `static` i `guided` variraju do 11 %, jer Windows svaki put drugačije rasporedi niti.
- **Dva izvora neravnoteže**, oba izmjerena:
  - **iteracije nisu jednake:** najteža lista ima 2,5× posla prosječne, a najteži upit samo 1,17× (upit zbraja 32 liste);
  - **niti nisu jednako brze:** sa 16 niti, kod `-liste` (računa) nit na P-jezgru je ~1,7× brža od niti na E-jezgru; kod `u8avx2b` (čeka memoriju) su iste.
- **`static`** svakoj niti da isti broj iteracija unaprijed: kod `-liste` sa 16 niti P-niti završe za 81–98 ms, a E-niti za 102–125 ms, pa niti u prosjeku čekaju 16–21 %.
- **`dynamic`**: nit uzme sljedeću iteraciju kad završi, pa brže niti same uzmu više (P-niti 19–23 liste, E-niti 8–16), a niti čekaju 3–4 %. Uzimanje komada košta ~0,1 µs, a iteracija traje ~5–7 ms.
- **Zašto je `guided` sporiji od `dynamic`:** `guided` u prvom krugu podijeli 65–67 % iteracija u velikim komadima (16, 15, 15 … listi). Kad takav komad uzme nit na E-jezgru, ona završi zadnja: u sva 3 pokretanja zadnja je E-nit sa 13–15 listi, a niti čekaju 9–10 %. Rezultat: 5,6 % sporije kod listi.
- **Prevelik komad:** komada mora biti nekoliko puta više nego niti. `dynamic:16` kod listi daje 1 komad po niti, pa je kao `static`; `dynamic:64` kod `u8avx2bq` sav posao da jednoj niti (0,73 s umjesto 0,15 s).

![Broj blokova upita po niti](openmp/slike/15-blokovi.svg)

- **`u8avx2bq` i broj blokova:** sa 1 blokom po niti jednu učitanu listu dijeli 8 upita (sa podrazumijevana 4 bloka 2,5), pa blokovi pročitaju 2,0 GB umjesto 6,5 GB. Rezultat: **18 % brže** (0,120 s naspram 0,147 s sa 16 niti), skoro koliko strategija po listama (0,118 s). Niti duže čekaju na kraju (16–19 %), ali ušteda na čitanju je veća.

## 13. Slabo skaliranje: granica je hardver, ne serijski kod

![Slabo skaliranje](openmp/slike/07-slabo-skaliranje.svg)

500 upita po niti. Efikasnost slabog skaliranja pri 16 niti (`scalar` 0,36) je skoro ista kao jakog (0,40).

**Zašto je to važno:** da je granica serijski dio, slabo skaliranje bi ga sakrilo (Gustafson) i efikasnost bi ostala visoka. Pošto nije, granica su **sporija E-jezgra, dijeljena memorija i hyper-threading na istom jezgru**.

## 14. Recall naspram brzine (`nprobe`)

![Recall i QPS po nprobe](openmp/slike/08-recall-qps.svg)

- Recall je isti za sve varijante i broj niti (rezultati su identični).
- Od `nprobe` 8 (0,932) do 32 (0,998) recall raste malo, a posao 3,9×.
- **Najbrže uz recall ≥ 0,99:** `u8avx2bq-liste`, `nprobe` 32, **9 792 upita u sekundi**.

## 15. k-means, punjenje listi i lažno dijeljenje

![k-means i add](openmp/slike/10-kmeans.svg)

| niti | k-means | S | `add` | S |
|---:|---:|---:|---:|---:|
| 1 | 41,74 s | 1,00× | 16,01 s | 1,00× |
| 4 | 10,99 s | 3,80× | 4,12 s | 3,89× |
| **5** | **13,86 s** | **3,01×** | 4,95 s | 3,23× |
| 16 | 6,38 s | **6,55×** | 2,49 s | **6,43×** |

- **Prvo E-jezgro usporava k-means** (10,99 s → 13,86 s). **Razlog:** uz `static` svaka nit dobija isti broj tačaka, a iteracija čeka najsporiju nit. Sa 5 niti to je nit na E-jezgru. Iz omjera je E-jezgro ovdje ~1,6× sporije od P-jezgra (procjena). Sa još niti posao po niti pada, pa vrijeme opet pada.
- **k-means sa `avx2x4` udaljenošću: 1,02 s** sa 16 niti (41× od sekvencijalnog). Centroidi nisu bit-isti (AVX2 sabira drugim redom, pa granične tačke odu drugom centroidu), ali je **recall isti: 0,9976 naspram 0,9975**.

![Lažno dijeljenje](openmp/slike/11-lazno-dijeljenje.svg)

- **Lažnog dijeljenja nema mjerljivo**, ni u namjerno naivnoj verziji (brojači svih niti u istoj keš liniji, upis za svaku tačku). Razlike su do 4 % i u pogrešnom smjeru (šum).
- **Razlog: omjer posla.** Jedna dodjela tačke je 256 udaljenosti × 128 dimenzija = **16,7 µs**. Prebacivanje keš linije između jezgara košta reda 100 ns (procjena): ispod 1 % posla. Lažno dijeljenje bi se vidjelo tek kad bi posao po upisu bio nekoliko desetina nanosekundi.

## 16. Lekcija iz mjerenja: i benchmark mora znati za E-jezgra

Prva verzija `mem-bench`-a (čisto čitanje memorije) pokazivala je **pad** pri dodavanju E-jezgara: 40,7 GB/s sa 4 niti, a 37,1 sa 8.

**Razlog:** `static` raspoređivanje je svakoj niti dalo isti dio bafera, pa je najsporija (E) nit određivala vrijeme. Sa `dynamic` i komadima od 256 KB brža jezgra uzmu više komada, i pad nestaje (43,6 GB/s sa 8 niti). To je isti mehanizam kao kod k-meansa sa 5 niti: **na hibridnom procesoru jednaka podjela posla znači čekanje na najsporije jezgro.**

Ovo je nađeno u pregledu koda, kao i greška u k-meansu kad OpenMP pokrene manje niti od traženih (sabirale su se i sume niti koje nisu radile). Obje su popravljene uz test koji je prvo pao, pa prošao.

## 17. VTune pri 8 i 16 niti

![VTune tokom pretrage](openmp/slike/12-vtune.svg)

**Šta je snimano:** `avx2x4`, `u8avx2b`, `u8avx2bq`, `u8avx2bq-liste`, pri 8 niti (4 P-jezgra sa HT) i 16 niti (sva jezgra), 4 analize: 32 snimanja. **Samo pretraga:** VTune-ov sažetak uključuje i učitavanje (jedna nit, nekoliko sekundi), pa skripta [`vtune_pretraga.py`](../implementacija/scripts/openmp/vtune_pretraga.py) izdvaja srednjih 90 % pretrage (`-time-filter`). DRAM promet je iz brojača memorijskog kontrolera (CAS × 64 B; provjera 30,6 naspram 30,5 GB/s u VTune sažetku). Sve brojke: [`pretraga.md`](openmp/rezultati/vtune/pretraga.md).

**Nalazi, svaki sa razlogom i dokazom:**

| # | Nalaz | Brojka (VTune) | Razlog |
|---|---|---|---|
| 1 | **Niti stvarno rade** | 7,3–7,7 od 8; 13,4–14,8 od 16 (threading) | paralelna regija bez sinhronizacije u pretrazi |
| 2 | **Grupisane varijante sa 16 niti gube ~1,5–2 niti na čekanje** | `u8avx2bq` 16,2 s čekanja u 8,2 s; `liste` 13,6 s u 8,9 s; `avx2x4` 0,6 s | krupna jedinica posla (blok, lista) + barijera na kraju: brze niti čekaju sporije E-jezgro i najveću listu |
| 3 | **`avx2x4` sve čita iz RAM-a** | DRAM čitanje 109–115 % logičkog | 67 MB po upitu ne staje u keš (sekcija 2) |
| 4 | **Ispravka:** float nije iznad `mem-bench` zbog L3 | VTune maksimum platforme 46–47 GB/s, uočeno 46,5 | `mem-bench` ne dostiže maksimum, a ne keš |
| 5 | **`avx2x4` sa 16 niti uglavnom čeka** | Retiring 16,5 → 9,4 %, DRAM Bound 66 → 72 %, CPI 2,3 → 4,2 | više niti, isti RAM: svaka duže čeka |
| 6 | **`u8avx2b` čeka i keš i RAM** | L3 Bound 24–26 %, DRAM Bound 30–33 %; iz RAM-a 102 % (8 niti), 87 % (16) | 4× manje bajtova, ali svaki upit i dalje čita svoje liste |
| 7 | **`u8avx2bq` sa 16 niti gubi dio ponovne upotrebe** | iz RAM-a 21 → 42 %, Memory Bound 6,8 → 14,8 % | blok je nq / (4 · niti): sa 16 niti ~16 upita dijeli listu |
| 8 | **`liste` je ograničena računanjem** | iz RAM-a 7–9 %, Retiring 76 %, Memory Bound 1–3 % | lista se čita jednom za svih 1000 upita |
| 9 | **E-jezgro ≈ 0,34 P po ciklusu za AVX2 `uint8`** | `liste`: P-jezgro 2 / 0,45 = 4,4 instr./ciklus, E 1 / 0,66 = 1,5 | E-jezgro 256-bitnu instrukciju izvršava kao dvije 128-bitne |

**Zastavice (180 u 8 snimanja), šta su:**

- **Iskorištenost jezgara (najčešće, 32):** lažni alarm. VTune računa cijelo snimanje (sa učitavanjem) i dijeli sa svih 16 logičkih CPU-a i kad je maska 8 niti. Npr. `u8avx2b-omp8`: "40,6 % (6,5 od 16)", a u pretrazi 7,65 od 8, tj. 96 %.
- **Memorijske (Memory Bound, DRAM Bound, SQ Full):** stvarne, samo kod `avx2x4` i `u8avx2b`. To je zid.
- **Grupisane varijante nemaju Memory/L3/DRAM Bound zastavicu.** Umjesto toga VTune označava visok Retiring (70–76 %) i savjetuje manje instrukcija. **Memorijski problem iz VTune faze je riješen; sljedeće usko grlo je računanje.**

**Ograničenje:** VTune usporava program (najviše memory-access, npr. `liste` 75 GB/s logički umjesto 157), pa se brojke porede samo unutar istog snimanja; vremena u ostalim sekcijama su bez VTune-a.

## Šta nismo probali

| šta | zašto bi bilo zanimljivo | šta znamo sada |
|---|---|---|
| Blok od 2 ili 8 vektora (sada fiksno 4) | 8 vektora dijeli učitani upit na više vektora | rizik: 8 akumulatora + upit traži više od 16 ymm registara, kao kod `avx2x16` (Store Bound 13,3 %, sekcija 4); tumačenje |
| Blok-jezgro i grupisanje za float | float varijante su najsporije na 16 niti | blok bez grupisanja ne pomaže dok podaci dolaze iz RAM-a (sekcija 6); float lista je u prosjeku 2 MB i ne staje u L2 (1,25 MB) |
| Druga veličina bloka upita u OpenMP-u (sada nq / (4 · niti)) | veći blok = lista se više puta iskoristi | VTune: sa 16 niti 42 % iz RAM-a umjesto 21 % (sekcija 17); `-liste` to rješava drugačije |
| Transponovani blokovi od 8 vektora | bez horizontalnog zbira (lanac `vphaddd`, Core Bound 19,4 %) | cilja tačno ono što je ostalo: računanje (sekcija 7) |
| Snimanje sa 4 niti bez HT (maska 55) | provjera zašto HT daje +17 % za `u8avx2bq` | VTune razlog nije potvrdio (sekcija 17) |
| Poređenje sa FAISS-om | da li smo blizu biblioteke koja se koristi u praksi | urađeno u fazi 4: [`faiss/izvjestaj.md`](faiss/izvjestaj.md) |

---

# Kako ovo prezentovati (~15 minuta)

Za raspoređivanje i FAISS (PR #9 i #10) postoji poseban vodič: [`prezentacija-raspored-faiss.md`](prezentacija-raspored-faiss.md).

| # | Korak | Šta pokazuješ | Ključna poruka |
|---|---|---|---|
| 1 | Polazna tačka | grafikon 15 (zastavice), tabela u sekciji 1 | `avx2x4` je imao 12 zastavica; broj nije važan, važna je vrsta |
| 2 | Zašto toliko | sekcija 2, grafikon 11 (RAM naspram keša) | 67 MB po upitu, 4× više od L3; red zahtjeva jezgra pun (SQ Full); iz keša ista funkcija čita ~2,5× više |
| 3 | Razmotavanje | grafikon 13 | iz RAM-a ne pomaže; 16 akumulatora sporije jer nema registara (Store Bound 13,3 %) |
| 4 | `uint8` | grafikon 14, tabela u sekciji 5 | 4× manje bajtova, 2,45×; memorijske zastavice nestale |
| 5 | Blok-jezgro | sekcija 6 | pola instrukcija, a samo 1,24×: isti bajtovi iz RAM-a |
| 6 | Grupisanje | grafikoni 16 i 17, tabela u sekciji 7 | lista jednom umjesto 125 puta: Memory Bound 2,9 %, sada čeka množenje (port 0/1) |
| 7 | OpenMP i ispravnost | sekcija 8 | po upitima, 270/270 identično, k-means bit-identičan |
| 8 | Zid memorije | grafikoni 01 i 03 | `avx2x4` 2,50×, `scalar` 6,46×, obje staju na ~48 GB/s; grupisano prelazi zid jer čita iz keša |
| 9 | Hibridni procesor | grafikon 06 | E ≈ 0,5 P (skalarno), 0,3 P (AVX2); HT pomaže samo kodu koji čeka unutar jezgra |
| 10 | Raspoređivanje | grafikoni 14, 16, 15 | `dynamic` (komad 1) najbrži; `guided` daje E-jezgru prevelik početni komad; 1 blok po niti 18 % brži |
| 11 | VTune pri 8 i 16 niti | grafikon 12, sekcija 17 | niti rade (13,4–14,8 od 16); `avx2x4` sve iz RAM-a, Retiring 9 %; `liste` 7–9 % iz RAM-a, Retiring 76 %: memorija riješena, ostalo računanje |
| 12 | Zaključak | grafikon 13 (cijeli put) | 9,05 s → 0,107 s, **85×** |

**Ako asistent upamti samo jedno:** *VTune je pokazao šta ograničava (memorija), smanjili smo bajtove (`uint8`) i promet (grupisanje) dok jezgro nije postalo ograničeno računanjem, i tek tada je više jezgara imalo smisla.*

## Gdje je šta

| Šta | Gdje |
|---|---|
| Svi detalji, Dio I | [`vtune/izvjestaj.md`](vtune/izvjestaj.md) (sekcije 7, 8a, 8b), tabele [`vtune/rezultati/tabele.md`](vtune/rezultati/tabele.md) |
| Svi detalji, Dio II | [`openmp/izvjestaj.md`](openmp/izvjestaj.md), tabele [`openmp/rezultati/tabele.md`](openmp/rezultati/tabele.md) |
| Raspoređivanje (detaljno) | [`openmp/raspored.md`](openmp/raspored.md) |
| Moguća pitanja i odgovori | [`vtune/prezentacija.md`](vtune/prezentacija.md), [`openmp/prezentacija.md`](openmp/prezentacija.md) |
| Spisak zastavica sa VTune-ovim opisima | [`vtune/rezultati/oznacene-metrike.txt`](vtune/rezultati/oznacene-metrike.txt), OpenMP: [`openmp/rezultati/vtune/oznacene-metrike.txt`](openmp/rezultati/vtune/oznacene-metrike.txt) |
| VTune OpenMP, samo pretraga (sve brojke) | [`openmp/rezultati/vtune/pretraga.md`](openmp/rezultati/vtune/pretraga.md), skripta [`vtune_pretraga.py`](../implementacija/scripts/openmp/vtune_pretraga.py) |
| Grafikoni | [`vtune/slike/`](vtune/slike/), [`openmp/slike/`](openmp/slike/) |
| VTune GUI | projekat "PRS-ANN IVF-Flat" (Documents\VTune\Projects), sirovi rezultati u `%LOCALAPPDATA%\prs-vtune` |
