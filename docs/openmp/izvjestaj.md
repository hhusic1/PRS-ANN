# OpenMP faza: paralelna pretraga i izgradnja IVF-Flat indeksa

Projekat PRS-ANN, faza 3, 7. 12. 2026. Mjereno na Intel Core i5-12500H u režimu Best performance. Nastavak VTune faze ([`../vtune/izvjestaj.md`](../vtune/izvjestaj.md)), koja je završila zaključkom da je jedno jezgro ograničeno memorijom i da je sljedeći korak više jezgara.

Dizajn: [`dizajn.md`](dizajn.md). Plan: [`plan-implementacije.md`](plan-implementacije.md). Sve tabele sa svim brojkama: [`rezultati/tabele.md`](rezultati/tabele.md).

## Sažetak

- **OpenMP je dodan na sve što je urađeno do sada:**
  - pretraga za svih 15 varijanti udaljenosti (10 float i 5 `uint8`), uključujući `u8avx2bq` u dvije strategije (po blokovima upita i po listama);
  - k-means (`train`) i izgradnja listi (`add`).
- **Rezultati su identični sekvencijalnim.** Pretraga daje iste ID-eve i udaljenosti, red po red, za svaki broj niti, raspoređivanje i strategiju. Paralelni k-means daje bit-identične centroide i liste. To pokazuje 342 provjerena mjerenja na SIFT1M (po 1000 upita) i 47 testova.
- **Najbrže:**
  - `u8avx2bq-liste` sa 16 niti pretražuje 1000 upita za **0,107 s**;
  - to je **85× brže** od sekvencijalnog `scalar` na jednom P-jezgru (9,05 s) i 5,4× brže od iste varijante na jednoj niti.
- **Glavna priča, memorija:**
  - `avx2x4` već sa jednom niti čita 19,3 GB/s, koliko i čisto čitanje memorije (`mem-bench` 18,4–19,8 GB/s u dva pokretanja). Zato sa 16 niti dobija samo **2,50×**.
  - `scalar` je na jednom jezgru ograničen računanjem (7,4 GB/s) i skalira **6,46×**. Pri 16 niti obje udare u isti zid od ~48 GB/s i traju jednako dugo (1,40 s naspram 1,39 s).
  - `uint8` čita 4× manje bajtova.
  - Upiti grupisani po listi (`u8avx2bq`) čitaju listu jednom za više upita. Prividni protok im je 116–157 GB/s, 2,6–3,6× više od propusnosti platforme, jer podatke uzimaju iz keša.
- **Hibridni procesor:**
  - Do 4 niti (jedna po P-jezgru) skaliranje je skoro idealno: `scalar` 3,88×, efikasnost 0,97.
  - E-jezgra dodaju manje (procjena: ~0,5 P-jezgra za skalarni kod, ~0,3 za AVX2 `uint8`).
  - Uz `static` raspoređivanje prvo E-jezgro čak **usporava** k-means (10,99 s sa 4 niti, 13,86 s sa 5).
- **Raspoređivanje (sekcija 8, ponovljeno 3 puta):**
  - `dynamic` sa komadom 1 je najbrži u svih 6 slučajeva (3 varijante × 8/16 niti).
  - `guided` je 1–6 % sporiji: prve komade dijeli velike (16, 15, 15 … listi), pa nit na E-jezgru sa velikim komadom završi zadnja.
  - `static` je 2–14 % sporiji (u jednom pokretanju glavne serije 41 %), jer je posao po listi vrlo nejednak (najteža lista 2,5× prosjeka).
  - Komad mora dati više komada nego niti: `dynamic:64` kod `u8avx2bq` ostavi 15 od 16 niti bez posla (0,73 s umjesto 0,15 s).
  - `u8avx2bq` je sa 1 blokom upita po niti **18 % brži** nego sa podrazumijevana 4: jednu učitanu listu dijeli 8 upita umjesto 2,5.
- **k-means:** 6,55× sa 16 niti (41,7 s → 6,38 s), punjenje listi 6,43×. Sa `avx2x4` udaljenošću k-means traje 1,02 s; centroidi nisu bit-isti, ali je recall@10 isti (0,9976 naspram 0,9975).
- **Lažno dijeljenje:**
  - Nema mjerljivog efekta, ni u namjerno naivnoj verziji.
  - Razlog: jedan upis brojača dolazi na ~16,7 µs računanja (256 udaljenosti po tački), pa je cijena dijeljene keš linije ispod 1 %.
- **VTune (8 i 16 niti, samo pretraga):**
  - niti rade: 7,3–7,7 od 8 i 13,4–14,8 od 16; grupisane varijante sa 16 niti gube ~1,5–2 niti na čekanje na kraju regije;
  - `avx2x4` sve čita iz RAM-a (DRAM promet 109–115 % logičkog), a P-jezgra sa 16 niti rade koristan posao u samo 9 % slotova;
  - `u8avx2bq-liste` iz RAM-a čita samo 7–9 % bajtova, Retiring 76 %: ograničena je računanjem, ne memorijom;
  - ispravka: float varijante nisu iznad `mem-bench` zbog L3, nego zato što `mem-bench` ne dostiže maksimum platforme (46–47 GB/s).

## 1. Postavka

| | |
|---|---|
| Računar | Intel Core i5-12500H: 4 P-jezgra sa hyper-threadingom (8 logičkih) + 8 E-jezgara = 16 logičkih; L3 18 MB; 16 GB RAM; Windows 11, na punjaču |
| Režim napajanja | Best performance, Energy Saver isključen; stanje i pozadinsko opterećenje zapisani u zaglavlju svakog fajla rezultata |
| Kompajler | GCC 13.2 (MSYS2 UCRT64), `-O3 -DNDEBUG -g -march=native -ffp-contract=off`, `-fopenmp` za `src/omp/`, statičko linkovanje (libgomp) |
| Skup | SIFT1M: 1.000.000 vektora, d = 128; k-means uči na 100.000 vektora (`sift_learn`), 25 iteracija |
| Indeks | IVF-Flat, `nlist` 256, isti sačuvani indeks kao u VTune fazi; za `nlist` 1024 i 4096 napravljeni paralelnim k-meansom i sačuvani |
| Pretraga | 1000 upita, `nprobe` 32 (130.769 vektora po upitu), k = 10; 5 ponavljanja + zagrijavanje, medijan |

**Topologija** ([`rezultati/topologija.txt`](rezultati/topologija.txt), Windows API `GetLogicalProcessorInformationEx`):

| Fizičko jezgro | Vrsta | Logička jezgra |
|---|---|---|
| 0–3 | P (EfficiencyClass 1, hyper-threading) | 0,1 · 2,3 · 4,5 · 6,7 |
| 4–11 | E (EfficiencyClass 0) | 8 … 15 |

**Gdje idu niti.** Za n niti proces dobija masku afiniteta od tačno n logičkih jezgara (`start /affinity`, [`rezultati/maske.txt`](rezultati/maske.txt)). Redoslijed punjenja je takav da svaka nova nit doda najviše snage:
1. n = 1–4: jedna nit po P-jezgru (maske 1, 5, 15, 55);
2. n = 5–12: E-jezgra (155 … FF55);
3. n = 13–16: druga nit P-jezgara, tj. hyper-threading (FF57 … FFFF).

Na svim krivama se vide ta tri dijela (sivo-bijelo-sivo). Za poređenje postoji i serija sa punom maskom, gdje Windows sam bira jezgra.

## 2. Šta je paralelizovano

Kod je u `implementacija/src/omp/`. Sekvencijalni kod je netaknut i služi kao referenca.

| Dio | Kako | Fajl |
|---|---|---|
| Pretraga, float varijante | `parallel for` po upitima, `schedule(runtime)`; svaki upit ima svoj heap | `ivf_omp.cpp` |
| Pretraga, `uint8` (`u8`, `u8avx2`, `u8avx2b`) | isto, po upitima | `ivf_u8_omp.cpp` |
| `u8avx2bq` (po blokovima upita) | svaka nit dobija blok od ⌈nq / (4 · niti)⌉ upita i unutar njega obrađuje listu po listu za sve upite bloka koji je traže | `ivf_u8_omp.cpp` |
| `u8avx2bq-liste` (po listama) | niti dijele liste; za svaki upit heap po niti, a na kraju se heapovi spoje (paralelno po upitima) | `ivf_u8_omp.cpp` |
| k-means | paralelna dodjela tačaka; lokalne sume u `double` po niti, sabrane u fiksnom redoslijedu niti; 4 rasporeda suma (lažno dijeljenje) | `kmeans_omp.cpp` |
| Punjenje listi (`add`) | paralelna dodjela i brojanje po niti, sekvencijalan prefix sum, paralelno punjenje na ista mjesta kao sekvencijalno | `ivf_omp.cpp` |
| Mjerenje | `omp-bench` (pretraga), `build-bench` (k-means, `add` i recall napravljenog indeksa), `mem-bench` (propusnost memorije) | `commands.cpp` |

## 3. Metode

- **Vrijeme:** isti mjerni okvir kao u VTune fazi: zagrijavanje, 5 ponavljanja (3 za `nprobe`/`nlist`, 2 za k-means), medijan.
- **Ubrzanje i efikasnost:** S(n) = T(1) / T(n), E(n) = S(n) / n. T(1) je jedna nit na P-jezgru (maska 1). Gdje je T(1) mjeren pod punom maskom, to je navedeno (vidi sekciju 6).
- **Karp–Flatt:** e(n) = (1/S − 1/n) / (1 − 1/n), eksperimentalno određen serijski dio.
- **Amdahl:** f se dobija metodom najmanjih kvadrata kroz tačke n = 2–4 (samo P-jezgra, jezgra iste snage). Granica ubrzanja je tada 1/f.
- **GB/s pretrage:** skenirani bajtovi (vektori po upitu × 128 × 4 B za float, × 1 B za `uint8`) podijeljeni vremenom. To je **logički** protok, ne stvarni promet sa RAM-om: ako se dio podataka čita iz keša, broj može biti veći od propusnosti memorije.
- **Propusnost platforme (`mem-bench`):** cjelobrojni zbir bafera od 1024 MB (vektorizovan), dakle čisto čitanje. Raspoređivanje je `dynamic` sa komadima od 256 KB: brža P-jezgra uzmu više komada. Sa `static` bi svaka nit dobila isti dio, pa bi najsporija (E) nit određivala vrijeme; prva verzija je zato pokazivala pad pri dodavanju E-jezgara (37,1 GB/s sa 8 niti, 40,7 sa 4).
- **Imbalance faktor:** nlist · Σ|Lᵢ|² / N², kao u FAISS-u (1 = sve liste jednake).
- **Serija mjerenja:** `implementacija/scripts/openmp/mjeri.ps1 -Serija sve`, 1 h 34 min, računar miran. Pozadina u zaglavljima fajlova je ispod 0,3 CPU sekunde u 2 s.

## 4. Ispravnost

- **Pretraga.** Svako mjerenje sa provjerom upoređuje rezultat sa sekvencijalnom referencom: svih 1000 upita, svih 10 ID-eva i udaljenosti. Na SIFT1M je provjereno **342 mjerenja i sva 342 su identična**:

  | serija | provjereno |
  |---|---|
  | skaliranje | n = 1 i 16 za svih 5 varijanti |
  | skaliranje-os | 80 |
  | varijante | 60 |
  | raspored | 30 |
  | afinitet | 20 |
  | nprobe | 40 |
  | nlist | 30 |
  | komad (veličina komada, sekcija 8.1) | 36 |
  | blokovi (broj blokova upita, sekcija 8.4) | 36 |

  Slabo skaliranje ima drugačiji broj upita, pa se ne provjerava.
- **Zašto može biti identično:** upiti su nezavisni, a top-k ima strogi poredak (udaljenost, pa manji ID). Zato redoslijed obilaska listi ne mijenja rezultat, a ni spajanje heapova po nitima u strategiji po listama.
- **k-means i liste:** sa `scalar` udaljenošću centroidi, ID-evi i vektori u listama su **bit-identični** sačuvanom (sekvencijalnom) indeksu. To vrijedi za sva 32 mjerenja: 16 brojeva niti (`static`, `padded`) i 16 kombinacija rasporeda suma (4), raspoređivanja (2) i broja niti (8 i 16). Moguće je zato što su SIFT vrijednosti cijeli brojevi 0–255, pa su sume u `double` tačne bez obzira na redoslijed sabiranja.
- **k-means sa `avx2x4`:** nije identičan, kako je dizajn i predvidio. AVX2 sabira drugim redoslijedom, pa se udaljenosti razlikuju u zadnjim bitima. Kad je tačka skoro jednako daleko od dva centroida, to promijeni njenu dodjelu, a Lloydove iteracije onda odu malo drugim putem. Zato razlika centroida nije u zadnjim bitima nego do 3,594 (na skali 0–255). Imbalance je skoro isti (1,0950 naspram 1,0945), a recall@10 pri `nprobe` 32 je 0,9976 naspram 0,9975: drugačiji centroidi ne kvare tačnost.
- **Testovi:**
  - `ann_omp_tests`: 47 testova, među njima veličina komada (1, 2, 64) i broj blokova po niti (1, 3, 64) za sve `uint8` varijante, praćenje niti (zbir jedinica posla po nitima = broj iteracija; komad veći od petlje = radi jedna nit), čitanje rasporeda `dynamic:64` / `static:2/16` i odbijanje neispravnih (`dynamic:0`, `dynamic/`, …), k-means i `add` za niti 1/2/3/8 × `static`/`dynamic` × 4 rasporeda suma, k-means kad tim niti bude manji od traženog (OMP_DYNAMIC i manja maska procesa), `OMP_NUM_THREADS` u novom procesu, prazni klasteri, sve `uint8` strategije sa praznom listom i 8 niti na 4 liste;
  - `ann_tests`: 86 sekvencijalnih testova, nepromijenjeni;
  - svi prolaze.

## 5. (a, g) Jako skaliranje pretrage

Fiksno 1000 upita, maska po redoslijedu punjenja, `dynamic`.

![Ubrzanje po broju niti](slike/01-ubrzanje-niti.svg)

| varijanta | T(1) s | S(4), P-jezgra | S(12), + E | S(16), + HT | najveće S | Amdahl f (n = 2–4) | 1/f |
|---|---:|---:|---:|---:|---:|---:|---:|
| `scalar` | 9,0532 | 3,88× | 6,25× | 6,46× | 6,48× (n = 13) | 0,007 | 146× |
| `avx2x4` | 3,4631 | 2,21× | 2,45× | 2,50× | 2,50× (n = 16) | 0,228 | 4,4× |
| `u8avx2b` | 1,2010 | 2,91× | 3,87× | 4,01× | 4,01× (n = 16) | 0,126 | 7,9× |
| `u8avx2bq` | 0,5651 | 3,29× | 3,74× | 3,92× | 4,14× (n = 13) | 0,105 | 9,6× |
| `u8avx2bq-liste` | 0,5738 | 3,88× | 4,94× | 5,38× | 5,69× (n = 15) | 0,017 | 58,5× |

![Efikasnost po broju niti](slike/02-efikasnost.svg)

**Razlozi, po varijanti:**

- **`scalar` skalira najbolje** jer je na jednom jezgru ograničen računanjem: zavisnost sabiranja, 7,4 GB/s (VTune faza, sekcija 3).
  - Na P-jezgrima efikasnost je 0,97–1,00, a Karp–Flatt e ≤ 0,010. Serijskog dijela praktično nema.
  - Sa 16 niti stiže do 47,8 GB/s, što je granica platforme (sekcija 6). Zato i on prestaje rasti oko n = 11–13.
- **`avx2x4` skoro ne skalira.**
  - Već sa jednom niti čita 19,3 GB/s, a jedno jezgro čisto čita 18,4–19,8 GB/s (`mem-bench`, dva pokretanja). Sa 4 niti je 42,8 GB/s, pa poslije n = 4 vrijeme pada još malo: 1,56 s sa 4 niti, 1,39 s sa 16.
  - Amdahl daje f = 0,228, ali to **nije serijski kod**: dio koji se ne ubrzava je dijeljena propusnost memorije. Amdahlov model pretpostavlja da se paralelni dio ubrzava linearno, a ovdje to ne važi.
- **`u8avx2b`** čita 4× manje bajtova, pa memorija kasnije postaje granica. Sa 16 niti je na 55,9 GB/s logičkog protoka, tj. i on je blizu zida. VTune pokazuje da sa 16 niti ~13 % bajtova dolazi iz keša, a ostalo iz RAM-a (sekcija 14.2).
- **`u8avx2bq` (po blokovima upita)** skalira slabije nego što bi grupisanje obećavalo.
  - Veličina bloka je nq / (4 · niti): 250 upita sa jednom niti, a samo ~16 sa 16 niti.
  - Sa više niti svaku listu u bloku dijeli manje upita, pa se lista manje puta iskoristi iz keša. To je ugrađena cijena ove strategije.
- **`u8avx2bq-liste` (po listama)** svaku listu obradi jednom za svih 1000 upita, nezavisno od broja niti. Zato ponovna upotreba ne opada sa n.
  - Na P-jezgrima je 3,88× pri 4 niti, kao `scalar`.
  - Cijena: spajanje heapova i nejednak posao po listi (sekcija 8).

**Karp–Flatt na hibridnom procesoru.** Formula pretpostavlja jezgra iste snage. Od n = 5 dodaju se E-jezgra, koja su sporija, pa e raste i za `scalar` (sa 0,010 na 0,035–0,098). To ne znači da je serijski dio veći. Znači da peta nit vrijedi manje od jedne P-niti. Zato se Amdahlov f računa samo iz n = 2–4.

**Hyper-threading (n = 13–16)** donosi malo: `scalar` 6,25× → 6,46×. Dvije niti na istom P-jezgru dijele iste izvršne jedinice i istu propusnost memorije. Pad kod n = 14–15 (npr. `scalar` 6,20× i 5,61×) nije sistematski: sa n = 16 je opet 6,46×, pa je vjerovatno šum pojedinačnog mjerenja.

## 6. (f) Propusnost memorije

![Propusnost skeniranja po broju niti](slike/03-propusnost.svg)

| niti | `mem-bench` GB/s | `scalar` | `avx2x4` | `u8avx2b` | `u8avx2bq` | `u8avx2bq-liste` |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 18,4 | 7,4 (40 %) | 19,3 (105 %) | 13,9 (76 %) | 29,6 (161 %) | 29,2 (159 %) |
| 4 | 40,7 | 28,7 (71 %) | 42,8 (105 %) | 40,6 (100 %) | 97,3 (239 %) | 113,2 (278 %) |
| 8 | 43,6 | 38,7 (89 %) | 46,9 (108 %) | 46,3 (106 %) | 106,5 (244 %) | 128,0 (294 %) |
| 16 | 44,1 | 47,8 (108 %) | 48,2 (110 %) | 55,9 (127 %) | 116,0 (263 %) | 157,0 (356 %) |

(U zagradi: udio propusnosti platforme pri istom broju niti.)

- **Platforma:** jedno P-jezgro 18,4 GB/s (u prvom pokretanju 19,8; razlika između pokretanja), četiri 40,7 GB/s, najviše 45,4 GB/s. Poslije 4 P-jezgra raste još samo ~10 %: memorija je skoro zasićena. Sa `dynamic` raspoređivanjem dodavanje E-jezgara ne smanjuje propusnost (prva verzija sa `static` je pokazivala 37,1 GB/s sa 8 niti, sekcija 3).
- **Float varijante** stižu do ~48 GB/s i tu staju. Malo su iznad `mem-bench`, ali ne zbog keša: VTune pokazuje da `avx2x4` sve čita iz RAM-a (DRAM promet 109–115 % logičkog). Razlog je da `mem-bench` ne dostiže maksimum platforme, koji VTune mjeri na 46–47 GB/s (sekcija 14.2).
- **Grupisane `uint8` varijante** pokazuju 1,6–3,6× više od platforme. Lista se iz RAM-a čita jednom, a koristi za sve upite koji je traže. To je bio cilj poboljšanja iz VTune faze (sekcija 8b), i zato one i sa 16 niti nisu ograničene memorijom.

## 7. (b) Sve varijante pri 1, 4, 8 i 16 niti

Puna maska, `dynamic`.

![Sve varijante](slike/04-varijante.svg)

- **Svih 10 float varijanti** pri 16 niti daje 690–727 upita u sekundi, bez obzira na to koliko su brze na jednoj niti (`scalar` 89, `avx2x8` 264 QPS). Kad je zid memorija, SIMD na više jezgara ne donosi ništa.
- **`u8`** (skalarni `uint8`) je jedina varijanta sa S(16) > 10 (10,66×). Na jednoj niti je računski najsporija (112 QPS), a čita 4× manje bajtova od float verzija, pa do zida ne stiže ni sa 16 niti (20,0 GB/s).
- **Poredak pri 16 niti:**
  - `u8avx2bq-liste` 9 207 QPS;
  - `u8avx2bq` 8 159;
  - `u8avx2b` 3 500;
  - `u8avx2` 3 424;
  - sve float ~720.
- **Napomena:** u ovoj seriji T(1) je mjeren pod punom maskom. Tada Windows jednu nit može staviti i na E-jezgro (npr. `scalar` 11,25 s umjesto 9,05 s na P-jezgru). Zato su S(16) u tabeli (b) veći nego u sekciji 5. Isto važi za serije `nprobe` i `nlist`.

## 8. (c) Raspoređivanje: static, dynamic, guided

![Raspoređivanje](slike/05-raspored.svg)

| varijanta | niti | static | dynamic | guided | najgore / najbolje |
|---|---:|---:|---:|---:|---:|
| `scalar` | 16 | 1,4238 | **1,3977** | 1,4370 | 2,8 % |
| `avx2x4` | 16 | **1,3978** | 1,3981 | 1,4118 | 1,0 % |
| `u8avx2b` | 16 | 0,3007 | **0,2854** | 0,3102 | 8,7 % |
| `u8avx2bq` | 16 | 0,1517 | **0,1318** | 0,1511 | 15,1 % |
| `u8avx2bq-liste` | 8 | 0,2277 | **0,1661** | 0,2096 | 37,1 % |
| `u8avx2bq-liste` | 16 | 0,1493 | **0,1062** | 0,1273 | 40,7 % |

- **Po upitima** (`scalar`, `avx2x4`, `u8avx2b`) razlike su male (1–9 %). Posao jednog upita je zbir 32 liste, pa se razlike među listama uprosječe. Ostaje razlika između P- i E-jezgara, koju `dynamic` izravna.
- **Po blokovima upita** (`u8avx2bq`) je razlika veća (4–15 %), jer je blok od ~16 upita (pri 16 niti) veća i nejednakija jedinica posla od jednog upita.
- **Po listama** jedinica posla je jedna lista sa svim upitima koji je traže: veličina liste × broj upita. Popularne liste su i veće i češće tražene, pa je posao vrlo nejednak. `static` svakoj niti da isti broj listi, a nit sa popularnim listama kasni: 37–41 % sporije.
- **`avx2x4`** ne zavisi od raspoređivanja (1 %), jer sve niti čekaju istu memoriju.
- **Izbor:** `dynamic` je podrazumijevano.
- **Napomena:** ova tabela je jedno pokretanje procesa po kombinaciji. Ponovljeno mjerenje (8.1) pokazuje da se `static` i `guided` između pokretanja razlikuju do 11 %, pa su razlike ovdje veće nego u prosjeku.

Detaljan izvještaj sa metodom, praćenjem niti i ograničenjima: [`raspored.md`](raspored.md).

### 8.1 Koji raspored nam najviše odgovara (ponovljeno mjerenje)

Ključne kombinacije su ponovljene **3 puta, naizmjenično** (serija `ponovljeno`, u svakom pokretanju 5 ponavljanja), jer ista kombinacija u različitim pokretanjima procesa daje do 11 % različito vrijeme: Windows svaki put drugačije rasporedi niti po jezgrima. U tabeli je medijan 3 pokretanja, u zagradi koliko je sporiji od najboljeg za istu varijantu i broj niti. Komad se zadaje kao `dynamic:4`; `guided` uzima komad *preostalo / niti*, ali ne manji od zadanog.

![Raspoređivanje i veličina komada](slike/14-komad.svg)

| raspored | `u8avx2b` 8 niti | `u8avx2b` 16 | `-liste` 8 | `-liste` 16 | `u8avx2bq` 8 | `u8avx2bq` 16 |
|---|---:|---:|---:|---:|---:|---:|
| `static` | 0,362 (+7,3 %) | 0,313 (+2,3 %) | 0,163 (+8,9 %) | 0,131 (+10,5 %) | 0,188 (+9,1 %) | 0,152 (+3,5 %) |
| `static:1` (kružno) | 0,350 (+3,6 %) | 0,308 (+0,6 %) | 0,164 (+9,6 %) | 0,135 (+14,1 %) | | |
| **`dynamic`** (komad 1) | **0,338** | **0,306** | **0,150** | **0,118** | **0,173** | **0,147** |
| `dynamic:4` | 0,344 (+2,0 %) | 0,309 (+1,2 %) | 0,154 (+2,5 %) | 0,121 (+2,7 %) | | |
| `dynamic:16` | 0,349 (+3,5 %) | 0,314 (+2,6 %) | 0,164 (+9,1 %) | 0,130 (+10,2 %) | | |
| `guided` (najmanje 1) | 0,354 (+4,8 %) | 0,317 (+3,5 %) | 0,156 (+3,8 %) | 0,125 (+5,6 %) | 0,174 (+0,9 %) | 0,150 (+1,8 %) |
| `guided:4` | 0,351 (+4,1 %) | 0,312 (+2,0 %) | 0,158 (+5,3 %) | 0,126 (+6,9 %) | | |

Vrijeme u sekundama, 1000 upita; `u8avx2bq` sa podrazumijevana 4 bloka po niti. Prevelik komad je izmjeren jednom (serija `komad`), jer je efekat višestruk:

| varijanta | niti | `dynamic` | `dynamic:16` | `dynamic:64` | `guided:16` | koliko niti radi sa komadom 64 |
|---|---:|---:|---:|---:|---:|---|
| `u8avx2b` | 8 | 0,378 | 0,364 | 0,503 | 0,345 | 8 (1000 / 64 = 16 komada, 2 po niti) |
| `u8avx2b` | 16 | 0,314 | 0,339 | 0,358 | 0,310 | 16 (1 komad po niti) |
| `u8avx2bq` | 8 | 0,172 | 0,349 | 0,635 | 0,347 | 1 (32 bloka = 1 komad) |
| `u8avx2bq` | 16 | 0,147 | 0,262 | **0,731** | 0,257 | 1 (63 bloka = 1 komad) |
| `u8avx2bq-liste` | 8 | 0,148 | 0,152 | 0,197 | 0,166 | 4 (256 / 64 = 4 komada) |
| `u8avx2bq-liste` | 16 | 0,112 | 0,122 | 0,192 | 0,126 | 4 |

- **`dynamic` sa komadom 1 je najbrži u svih 6 kolona.** Podrazumijevano raspoređivanje ostaje `dynamic` sa komadom 1.
- `guided` je 1–6 % sporiji, `static` 2–14 %, veći komad gore što je veći.
- Svih 72 mjerenja sa provjerom u serijama `komad` i `blokovi` je identično sekvencijalnom.

### 8.2 Zašto: dva izvora neravnoteže

Petlja traje koliko i najsporija nit. Niti mogu biti neravnomjerne iz dva razloga, i oba su izmjerena.

**1. Iteracije nisu jednake.** Skripta [`posao_po_jedinici.py`](../../implementacija/scripts/openmp/posao_po_jedinici.py) bira liste kao pretraga i broji vektore koje pregleda svaka iteracija ([rezultat](rezultati/posao-po-jedinici.txt)):

| petlja | iteracija | najteža / prosjek | CV | `static`: najopterećenija nit / prosjek (8 / 16 niti) |
|---|---:|---:|---:|---:|
| po upitu (`u8avx2b`) | 1000 | 1,17 | 0,08 | 1,012 / 1,025 |
| po listi (`-liste`) | 256 | **2,50** | **0,58** | **1,100 / 1,285** |

- **Upit** pregleda 32 liste, pa se razlike među listama uprosječe.
- **Lista** nosi posao *veličina liste × broj upita koji je traže*. Popularne liste su i veće i češće tražene, pa je najteža 2,5× prosječne (CV = standardna devijacija / prosjek).

**2. Niti nisu jednako brze.** Praćenje niti (svaka nit bilježi koliko iteracija je uzela, na kojem jezgru i kad je završila; jedno dodatno pokretanje izvan mjerenja) pokazuje:

- **Sa 8 niti** Windows niti stavi na P-jezgra (4 jezgra × 2 niti hyper-threadinga): u 49 od 60 pokretanja sve, u ostalim 1–3 niti završe na E-jezgru. Tada postoji skoro samo izvor 1. Za `-liste` se mjerenje slaže sa računom: najopterećenija nit ima 10 % više posla, a `static` je 8,9 % sporiji.
- **Sa 16 niti** 8 niti radi na E-jezgrima, a 8 na P-jezgrima, po dvije na jezgro:
  - `u8avx2b` (čeka memoriju): nit na P-jezgru i nit na E-jezgru su skoro iste brzine. Sa `static` svaka uzme 62–63 upita; P-niti završe za 277–303 ms, E-niti za 297–309 ms.
  - `-liste` (računa, Retiring 76 %, sekcija 14.3): nit na P-jezgru je ~1,7× brža. Sa `dynamic` P-niti uzmu prosječno 20 listi, a E-niti 12.

### 8.3 Šta radi svako raspoređivanje

![Šta radi svaka nit](slike/16-niti.svg)

Visina trake je trenutak kad je nit završila zadnju iteraciju, a broj ispod nje je koliko je iteracija nit uzela. Crtkana linija je kraj petlje: do nje sve niti čekaju najkasniju.

- **`static`** podijeli iteracije prije petlje, svakoj niti uzastopni dio od *n / niti*. Ne košta ništa, ali ne vidi ni izvor 1 ni 2.
  - Kod `-liste` sa 16 niti svaka nit dobije 16 listi. P-niti završe za 81–98 ms, a E-niti za 102–125 ms, pa niti u prosjeku **čekaju 16–21 %** vremena.
  - Koliko gubi zavisi od toga na koje jezgro Windows stavi nit sa najtežim listama. Zato `static` između pokretanja jako varira: +10,5 % u ponovljenom mjerenju, +41 % u jednom pokretanju glavne serije.
- **`static:1`** (kružno: nit *i* dobije iteracije *i*, *i* + niti, …) razbije uzastopne nizove listi, ali svaka nit i dalje dobije isti broj iteracija. Zato ne pomaže (`-liste` 16 niti +14 %).
- **`dynamic`** (komad 1): nit uzme sljedeću iteraciju tek kad završi prethodnu. Brže niti tako same uzmu više posla: kod `-liste` P-niti 19–23 liste, E-niti 8–16, a niti čekaju samo 3–4 %.
  - **Trošak:** jedno atomsko povećanje zajedničkog brojača po komadu, reda desetina do stotina nanosekundi.
  - Jedna iteracija traje milisekunde: upit ~4,9 ms (0,306 s × 16 niti / 1000), lista ~7,4 ms (0,118 s × 16 / 256). Komad 1 zato košta manje od 0,01 %.
- **`guided`** daje komad *preostalo / niti*, pa prvo velike, a onda sve manje komade.
  - U prvom krugu podijeli **65–67 % iteracija**: kod `-liste` sa 16 niti komadi su 16, 15, 15, 14 … listi, kod `u8avx2b` 63, 59, 55 … upita.
  - Uzet komad se ne može vratiti. Kad veliki početni komad uzme nit na E-jezgru, ona završi zadnja. U sva 3 pokretanja `guided` za `-liste` sa 16 niti zadnja završi **E-nit sa 13–15 listi**, a niti čekaju **9–10 %** (sa `dynamic` 3–4 %). Zato je `guided` tu 5,6 % sporiji.
  - Kod `u8avx2b` su P- i E-niti iste brzine, pa veliki početni komad ne smeta (čekanje 0–2 %). Razlika od 3,5 % je tu u granicama šuma (raspon `guided` između pokretanja je 8 %).
  - `guided` je napravljen za petlje u kojima je uzimanje komada skupo u odnosu na iteraciju: ovdje uzima 53 komada umjesto 256. Kod nas to ne štedi ništa mjerljivo, a na početku gubi mogućnost da posao prilagodi brzini jezgra.
- **Veći komad** znači manje komada. Komada treba biti nekoliko puta više nego niti, inače `dynamic` nema čime da izravna:
  - `dynamic:4` je 1–3 % sporiji: na kraju nit sa sporog jezgra može kasniti do 4 iteracije;
  - `dynamic:16` kod `-liste` sa 16 niti daje 256 / 16 = 16 komada, tačno 1 po niti, pa radi kao `static` (+10 %, čekanje 16–22 %);
  - `dynamic:64` kod `-liste` daje 4 komada, pa 12 od 16 niti nema posla (0,192 s);
  - kod `u8avx2bq` blokova ima samo 4 × niti, pa je komad od 64 cijela petlja, a sav posao radi **jedna nit** (0,731 s, sporije nego sekvencijalno);
  - `guided:16` se ponaša kao `dynamic:16`, jer *preostalo / niti* brzo padne ispod 16.

### 8.4 `u8avx2bq`: broj blokova upita

Strategija po blokovima dijeli 1000 upita na *blokova po niti × niti* blokova. U bloku se liste obilaze jedna po jedna za sve upite bloka koji je traže, pa se lista iz RAM-a učita jednom za sve njih. Podrazumijevano je 4 bloka po niti; sad se zadaje u rasporedu, npr. `dynamic/1`.

![Broj blokova upita po niti](slike/15-blokovi.svg)

| blokova po niti | upita u bloku | koliko upita dijeli jednu učitanu listu | GB koje blokovi pročitaju iz listi | `static` | `dynamic` | `guided` |
|---:|---:|---:|---:|---:|---:|---:|
| **1** | 63 | **8,05** | **2,01** | **0,116** | **0,119** | 0,132 |
| 2 | 32 | 4,37 | 3,72 | 0,122 | 0,123 | 0,125 |
| 4 (podrazumijevano) | 16 | 2,54 | 6,46 | 0,149 | 0,153 | 0,145 |
| 8 | 8 | 1,69 | 9,79 | 0,194 | 0,182 | 0,185 |
| 16 | 4 | 1,30 | 12,78 | 0,242 | 0,224 | 0,237 |
| 32 | 2 | 1,10 | 15,16 | 0,277 | 0,258 | 0,270 |
| 64 | 1 | 1,00 | 16,74 | 0,296 | 0,287 | 0,302 |

16 niti, vrijeme u sekundama (serija `blokovi`, jedno pokretanje). Treća i četvrta kolona su iz `posao_po_jedinici.py`; GB je gornja granica prometa iz RAM-a, jer dio listi ostane u L3 između blokova.

- **Što više blokova, to sporije, i to mnogo više nego što raspoređivanje mijenja.** Sa 1 blokom po niti jednu učitanu listu dijeli 8 upita, a sa 4 bloka samo 2,5. Blokovi tada pročitaju 2,0 GB umjesto 6,5 GB.
- **Ponovljeno mjerenje to potvrđuje:** `dynamic/1` 0,120 s naspram 0,147 s sa 4 bloka (16 niti, **18 % brže**), 0,157 s naspram 0,173 s sa 8 niti (9 % brže).
- **Sa 1 blokom po niti raspoređivanje nema šta da izravna.** Svaka nit dobije tačno jedan blok, pa niti sa `dynamic` čekaju 16–19 % (sa 4 bloka 5–9 %). Ipak se isplati: ušteda na čitanju je veća od gubitka na čekanju.
- **Sa 64 bloka** (1 upit u bloku) grupisanja više nema: 0,287 s, isto kao `u8avx2b` bez grupisanja (0,306 s).
- `u8avx2bq` sa 1 blokom po niti (0,120 s) je skoro jednako brz kao strategija po listama (0,118 s).

### 8.5 Preporuka

- **Sve petlje pretrage: `dynamic` sa komadom 1.** Najbrži je svuda, ne zavisi od toga gdje Windows stavi niti, a cijena uzimanja komada je zanemarljiva prema iteraciji od nekoliko milisekundi.
- **`guided` sa najmanjim komadom 1–4** je blizu (1–7 % sporiji). **`static` nije za petlju po listama**, gdje je posao po iteraciji vrlo nejednak.
- **Komad mora dati bar nekoliko komada po niti:** za 256 listi i 16 niti komad do 4, za blokove upita komad 1.
- **`u8avx2bq`: 1–2 bloka po niti umjesto 4.** Podrazumijevano je ostalo 4, da bi mjerenja u sekcijama 5, 7 i 14 ostala uporediva. Promjena je jedna vrijednost (`blocks_per_thread` u `OmpConfig`).

## 9. (d) Hibridni procesor i hyper-threading

Broj niti = broj logičkih jezgara u maski; u zagradi ubrzanje prema jednoj niti na P-jezgru.

![Afinitet](slike/06-afinitet.svg)

| varijanta | P, 8 logičkih (FF) | P po jedno, 4 (55) | samo E, 8 (FF00) | sva, 16 (FFFF) | dobitak od HT (55 → FF) |
|---|---:|---:|---:|---:|---:|
| `scalar` | 2,1556 (4,20×) | 2,4222 (3,74×) | 2,1854 (4,14×) | 1,4037 (6,45×) | +12 % |
| `avx2x4` | 1,5963 (2,17×) | 1,5650 (2,21×) | 1,6140 (2,15×) | 1,3898 (2,49×) | −2 % |
| `u8avx2b` | 0,3544 (3,39×) | 0,4183 (2,87×) | 0,4148 (2,89×) | 0,3007 (3,99×) | +18 % |
| `u8avx2bq` | 0,1523 (3,71×) | 0,1788 (3,16×) | 0,2484 (2,27×) | 0,1489 (3,80×) | +17 % |
| `u8avx2bq-liste` | 0,1408 (4,07×) | 0,1430 (4,01×) | 0,2490 (2,30×) | 0,1084 (5,29×) | +2 % |

- **E-jezgra:**
  - Za skalarni kod 8 E-jezgara vrijedi koliko 4 P-jezgra sa hyper-threadingom (4,14× naspram 4,20×). Procjena: jedno E-jezgro ≈ 0,5 P-jezgra.
  - Za AVX2 `uint8` (`u8avx2bq`, `liste`) 8 E-jezgara daje samo 2,3×, tj. jedno E-jezgro ≈ 0,3 P-jezgra (procjena). E-jezgra (Gracemont) izvršavaju 256-bitne AVX2 instrukcije kao dvije 128-bitne polovine, pa gube najviše tamo gdje je P-jezgro najjače.
  - `avx2x4` je svuda ~2,2×: ograničava ga memorija, ne jezgra.
- **Hyper-threading** pomaže kodu koji čeka unutar jezgra: `scalar` čeka zavisna sabiranja (+12 %), `u8avx2b` keš i memoriju (+18 %; VTune: L3 Bound 24 %, DRAM Bound 30 %). Ne pomaže memorijski ograničenom `avx2x4` (−2 %; DRAM Bound 66 %) ni `liste` (+2 %), koja već drži slotove jezgra punim (Retiring 76 %). Za `u8avx2bq` (+17 %) VTune ne potvrđuje razlog: Memory Bound je samo 7 % (sekcija 14.5).
- **Windows bez maske** (serija `skaliranje-os`, [`rezultati/tabele.md`](rezultati/tabele.md)):
  - Sa malo niti je osjetno sporiji od redoslijeda punjenja, npr. `scalar` sa 4 niti 2,41× naspram 3,88×. Raspoređivač ne zna da prvo treba popuniti P-jezgra po jedno.
  - Sa jednom niti pod punom maskom `scalar` je 0,80× brzine P-jezgra: nit je bar dio vremena bila na E-jezgru.
  - Pri 16 niti, kad se koriste sva jezgra, razlika je mala: 5,63× naspram 6,46×; `avx2x4` 2,48× naspram 2,50×.

## 10. (e) Slabo skaliranje

500 upita po niti, maska po redoslijedu punjenja. Idealno je vrijeme isto za svaki n.

![Slabo skaliranje](slike/07-slabo-skaliranje.svg)

| niti (upita) | `scalar` | `avx2x4` | `u8avx2b` | `u8avx2bq` | `u8avx2bq-liste` |
|---|---:|---:|---:|---:|---:|
| 1 (500) | 4,7132 s | 1,6867 s | 0,6054 s | 0,3171 s | 0,3044 s |
| 4 (2000) | 0,96 | 0,53 | 0,74 | 0,88 | 0,88 |
| 16 (8000) | 0,36 | 0,15 | 0,25 | 0,37 | 0,31 |

(Za 4 i 16 niti: efikasnost T(1)/T(n).)

- **Efikasnost slabog skaliranja** pri 16 niti (`scalar` 0,36) je skoro ista kao efikasnost jakog skaliranja (0,40).
  - Da je granica serijski dio, slabo skaliranje bi ga sakrilo (Gustafson) i efikasnost bi ostala visoka.
  - Ovdje granica nije serijski kod, nego hardver: sporija E-jezgra, dijeljena memorija i hyper-threading na istom jezgru.
- **`u8avx2bq-liste` sa 2 niti ima 1,07** (bolje od idealnog). Sa 1000 upita umjesto 500 svaku listu traži više upita, pa se lista više puta iskoristi iz keša.

## 11. (h) nprobe: recall@10 naspram brzine

Puna maska, 1 i 16 niti, 3 ponavljanja.

![Recall i QPS po nprobe](slike/08-recall-qps.svg)

| nprobe | recall@10 | skenirano po upitu | `scalar` 16 niti | `avx2x4` 16 | `u8avx2b` 16 | `u8avx2bq` 16 | `u8avx2bq-liste` 16 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0,4722 | 4 251 | 21 487 | 22 440 | 75 277 | 66 912 | 112 259 |
| 8 | 0,9324 | 33 808 | 2 827 | 2 809 | 13 166 | 16 134 | 29 209 |
| 32 | 0,9975 | 130 769 | 706 | 715 | 3 444 | 7 533 | 9 792 |
| 128 | 0,9994 | 492 917 | 190 | 190 | 890 | 2 731 | 2 845 |

(Vrijednosti za varijante su QPS.)

- **Recall** je isti za sve varijante i broj niti, jer su rezultati identični. Od `nprobe` 8 (0,932) do 32 (0,998) recall raste malo, a posao raste 3,9×.
- **`scalar` i `avx2x4`** pri 16 niti imaju isti QPS za svaki `nprobe`. Obje su ograničene memorijom, pa vrijeme prati broj skeniranih bajtova.
- **`u8avx2bq`** dobija najviše na velikom `nprobe`: pri 128 je skoro jednak `liste` (2 731 naspram 2 845 QPS). Svaki upit traži 128 od 256 listi, pa upiti u bloku skoro uvijek dijele liste.
- **Najbrže uz recall ≥ 0,99:** `u8avx2bq-liste`, `nprobe` 32, 9 792 QPS.

## 12. (i, l) Broj listi (nlist) i imbalance faktor

Indeksi za 1024 i 4096 listi napravljeni su paralelnim k-meansom (`scalar`, 16 niti) i sačuvani; sve varijante rade na istom indeksu. `nprobe` 32, QPS pri 16 niti.

![nlist](slike/09-nlist.svg)

| nlist | k-means s (16 niti) | `add` s | imbalance | recall@10 | skenirano | `scalar` | `avx2x4` | `u8avx2b` | `u8avx2bq` | `u8avx2bq-liste` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 6,38 | 2,489 | 1,095 | 0,9975 | 130 769 | 720 | 729 | 3 524 | 8 268 | 8 223 |
| 1024 | 21,85 | 8,680 | 1,161 | 0,9744 | 34 292 | 2 598 | 2 762 | 12 200 | 19 261 | 27 506 |
| 4096 | 100,24 | 41,186 | 1,397 | 0,9136 | 10 157 | 6 230 | 9 105 | 16 708 | 18 240 | 21 911 |

- **Više listi** znači kraće liste: uz isti `nprobe` skenira se 3,8× (1024) i 12,9× (4096) manje vektora, a recall pada na 0,974 i 0,914.
- **`avx2x4`** ubrzava skoro tačno koliko manje čita: QPS 729 → 2 762 → 9 105 (3,8× i 12,5×), a skenira 3,8× i 12,9× manje. To je još jedan dokaz da je ograničen memorijom.
- **Grupisane `uint8` varijante** pri 4096 listi dobijaju manje nego što bi se očekivalo, a `liste` čak pada (27 506 → 21 911). Moguća su dva razloga; ovo nije posebno profilisano:
  1. sa 4096 listi svaku listu traži manje upita, pa je manje ponovne upotrebe;
  2. izbor listi (udaljenost do 4096 centroida po upitu) postaje uporediv sa samim skeniranjem (10 157 vektora).
- **Imbalance** raste sa brojem listi (1,095 → 1,161 → 1,397): k-means sa više klastera pravi nejednakije liste. To je još jedan razlog zašto strategija po listama treba `dynamic`.
- **Izgradnja** sa 4096 listi traje 100 s (k-means) + 41 s (`add`), jer svaki vektor računa udaljenost do 4096 centroida.

## 13. (j, k) k-means, punjenje listi i lažno dijeljenje

`scalar` udaljenost (kao sekvencijalna verzija), sume po niti poravnate na 64 B, `static`, maska po redoslijedu punjenja.

![k-means i add](slike/10-kmeans.svg)

| niti | k-means s | S | `add` s | S | identično |
|---:|---:|---:|---:|---:|---|
| 1 | 41,741 | 1,00× | 16,008 | 1,00× | da |
| 4 | 10,992 | 3,80× | 4,120 | 3,89× | da |
| 5 | 13,855 | 3,01× | 4,951 | 3,23× | da |
| 8 | 9,645 | 4,33× | 3,340 | 4,79× | da |
| 12 | 7,123 | 5,86× | 2,708 | 5,91× | da |
| 16 | 6,378 | 6,55× | 2,489 | 6,43× | da |

- **Prvo E-jezgro usporava.**
  - Uz `static` svaka nit dobija isti broj tačaka, a iteracija čeka najsporiju nit. Sa 5 niti to je nit na E-jezgru, sa 1/5 tačaka.
  - Rezultat je 13,86 s, sporije nego 10,99 s sa 4 niti. Iz omjera izlazi da je E-jezgro ovdje ~1,6× sporije od P-jezgra (procjena: 13,855 / 10,992 × 5/4). Kod pretrage je procjena ~2× (sekcija 9: jedno E-jezgro ≈ 0,5 P-jezgra); to su različiti poslovi i različite metode procjene, pa se brojevi ne moraju poklapati.
  - Sa još E-jezgara posao se dijeli na više niti, pa vrijeme opet pada.
- **`dynamic`** to rješava samo djelimično. Na P-jezgrima (maska FF) je skoro isto kao `static` (11,38 s naspram 11,53 s), a sa svim jezgrima je 5 % brže (6,03 s naspram 6,33 s).
- **Hyper-threading ne pomaže k-meansu:** 8 niti na 4 P-jezgra (FF) 11,53 s, a 4 niti 10,99 s.
- **`add`** skalira slično k-meansu (6,43× naspram 6,55×), uz serijski prefix sum koji je zanemariv (256 brojeva).
- **k-means sa `avx2x4`:** 5,95 s sa jednom niti i 1,017 s sa 16 niti, tj. 41× brže od `scalar` k-meansa sa jednom niti na P-jezgru (41,7 s; isti rezultat kao sekvencijalni). Centroidi nisu identični (sekcija 4), ali je recall@10 indeksa isti: 0,9976 naspram 0,9975. Jedna nit je ovdje mjerena pod punom maskom.

![Lažno dijeljenje](slike/11-lazno-dijeljenje.svg)

| raspored suma | 8 niti, static (FF) | 16 niti, static | 8 niti, dynamic | 16 niti, dynamic |
|---|---:|---:|---:|---:|
| padded (64 B) | 11,527 | 6,329 | 11,376 | 6,032 |
| unpadded | 11,418 | 6,177 | 11,385 | 5,890 |
| shared (naivno) | 11,437 | 6,081 | 11,284 | 5,913 |
| shared-padded | 11,424 | 6,148 | 11,337 | 5,967 |

- **Lažnog dijeljenja nema mjerljivo**, ni u namjerno naivnoj verziji (`shared`: brojači i funkcija cilja svih niti u istoj keš liniji, upis za svaku tačku). Razlike su do 4 %, ali je najsporiji upravo poravnati `padded` (u 3 od 4 kolone), suprotno od očekivanog. To je šum (2 ponavljanja), ne lažno dijeljenje.
- **Razlog: omjer posla.** Jedna dodjela tačke je 256 udaljenosti × 128 dimenzija. Na jednoj niti to je 41,7 s / (100.000 tačaka × 25 iteracija) = **16,7 µs po tački**. Prebacivanje keš linije između jezgara košta reda 100 ns (procjena), pa je to ispod 1 % posla.
- **Prirodni raspored** (blok suma od 256 × 128 `double` = 256 KB po niti) dijeli najviše jednu liniju sa susjednom niti.
- Lažno dijeljenje bi se vidjelo tek kad bi posao po upisu bio reda nekoliko desetina nanosekundi.

## 14. (m) VTune

![VTune tokom pretrage: niti u radu, DRAM promet, Memory Bound](slike/12-vtune.svg)

**Kako je snimano.**

- 4 varijante (`avx2x4`, `u8avx2b`, `u8avx2bq`, `u8avx2bq-liste`) × 8 i 16 niti × 4 analize (threading, hotspots, uarch-exploration, memory-access) = 32 snimanja. Pokreće ih [`vtune.ps1`](../../implementacija/scripts/openmp/vtune.ps1) (PowerShell kao administrator). 8 niti = maska FF (4 P-jezgra sa hyper-threadingom), 16 niti = FFFF.
- **Samo pretraga.** VTune-ov sažetak pokriva cijelo snimanje, a prvih nekoliko sekundi jedna nit učitava podatke i indeks. Zato su njegove brojke iskorištenosti niže od stvarnih. [`vtune_pretraga.py`](../../implementacija/scripts/openmp/vtune_pretraga.py) izdvaja prozor pretrage:
  - trajanje pretrage T = (ponavljanja + 1) × medijan, iz loga istog snimanja;
  - prozor = srednjih 90 % pretrage, od E − 0,95·T do E − 0,05·T, gdje je E kraj snimanja;
  - za prozor čita `-report hotspots -group-by process` i `-report hw-events -group-by package`, oba sa `-time-filter`.
- **DRAM promet** = (UNC_M_CAS_COUNT_RD + UNC_M_CAS_COUNT_WR) × 64 B, brojači memorijskog kontrolera, tj. sav promet računara. Provjera na cijelom snimanju: 30,6 GB/s iz brojača, 30,5 GB/s u VTune sažetku.
- Sve brojke: [`rezultati/vtune/pretraga.md`](rezultati/vtune/pretraga.md). Sve zastavice sa VTune-ovim opisom: [`rezultati/vtune/oznacene-metrike.txt`](rezultati/vtune/oznacene-metrike.txt).

### 14.1 Niti rade, ali grupisane varijante čekaju

| varijanta | niti u radu, 8 niti | niti u radu, 16 niti | čekanje (s) u prozoru, 16 niti | prozor (s) |
|---|---:|---:|---:|---:|
| `avx2x4` | 7,56 | 14,44 | 0,63 | 9,47 |
| `u8avx2b` | 7,65 | 14,82 | 1,16 | 7,65 |
| `u8avx2bq` | 7,31 | 13,40 | 16,22 | 8,22 |
| `u8avx2bq-liste` | 7,39 | 13,68 | 13,60 | 8,91 |

(Niti u radu = CPU vrijeme programa / trajanje prozora, threading analiza.)

- **Sa 8 niti radi 7,3–7,7, sa 16 niti 13,4–14,8.** Paralelna regija je stvarno paralelna.
- **Grupisane varijante gube 1,5–2 niti na čekanje.** `u8avx2bq` sa 16 niti: 16,2 s čekanja u 8,2 s prozora, tj. u prosjeku ~2 niti stoje. `liste`: 13,6 s u 8,9 s, ~1,5 niti.
- **Razlog:** jedinica posla je krupna (blok od ~16 upita ili cijela lista), a na kraju paralelne regije je barijera. Kad posla nestane, brže niti (P-jezgra) čekaju sporije (E-jezgra) i najveću listu. Kod `avx2x4` i `u8avx2b` jedinica je jedan upit od 1000, pa je čekanje ispod 1,2 s.
- To je dio objašnjenja zašto grupisane varijante sa 16 niti dobiju malo više nego sa 8 (sekcija 5).

### 14.2 Odakle dolaze bajtovi: DRAM naspram logičkog

| varijanta | niti | DRAM čitanje GB/s | logički GB/s | iz DRAM-a |
|---|---:|---:|---:|---:|
| `avx2x4` | 8 | 36,5 | 31,9 | 115 % |
| `avx2x4` | 16 | 41,9 | 38,5 | 109 % |
| `u8avx2b` | 8 | 38,8 | 37,9 | 102 % |
| `u8avx2b` | 16 | 36,5 | 42,1 | 87 % |
| `u8avx2bq` | 8 | 16,9 | 81,6 | 21 % |
| `u8avx2bq` | 16 | 24,9 | 59,8 | 42 % |
| `u8avx2bq-liste` | 8 | 8,1 | 93,2 | 9 % |
| `u8avx2bq-liste` | 16 | 5,5 | 75,0 | 7 % |

(Logički GB/s = bajtovi koje pretraga obradi, u istom snimanju. Pod memory-access analizom programi rade sporije nego bez VTune-a, npr. `liste` sa 16 niti 75 GB/s umjesto 157 GB/s, pa se udio računa samo unutar istog snimanja.)

- **`avx2x4` čita sve iz RAM-a.** DRAM čitanje je 109–115 % logičkog. Višak od ~10 % je ostali promet (prefetch koji se ne iskoristi, sistem). **Ispravka sekcije 6:** float varijante nisu iznad `mem-bench` zbog L3. Razlog je da `mem-bench` ne dostiže maksimum platforme: VTune izmjeri maksimum na početku snimanja (46–47 GB/s), a u snimanju `avx2x4-omp16` uočeni maksimum je 46,5 GB/s.
- **`u8avx2b`:** sa 8 niti sve iz RAM-a (102 %), sa 16 niti ~13 % iz keša (87 %). Tumačenje iz sekcije 5 je djelimično tačno: mali dio dolazi iz keša, ali je i dalje skoro sve iz RAM-a.
- **`u8avx2bq`:** iz RAM-a 21 % sa 8 niti, 42 % sa 16. Sa više niti blok je manji (~16 upita), lista se manje puta iskoristi, pa se dvostruko veći udio čita iz RAM-a. Potvrđuje razlog iz sekcije 5.
- **`liste`:** iz RAM-a samo 7–9 %, 5,5–8 GB/s, daleko ispod zida od ~47 GB/s. Lista se čita jednom za sve upite, pa preko 90 % bajtova dolazi iz keša.

### 14.3 Gdje stoje P-jezgra (uarch-exploration)

| varijanta | niti | Retiring | Memory Bound | L3 Bound | DRAM Bound | CPI P | CPI E |
|---|---:|---:|---:|---:|---:|---:|---:|
| `avx2x4` | 8 | 16,5 | 60,9 | 8,2 | 65,9 | 2,32 | – |
| `avx2x4` | 16 | 9,4 | 74,0 | 8,7 | 72,0 | 4,18 | 3,20 |
| `u8avx2b` | 8 | 32,6 | 42,1 | 23,9 | 30,2 | 1,16 | – |
| `u8avx2b` | 16 | 29,4 | 47,8 | 25,8 | 33,0 | 1,35 | 1,41 |
| `u8avx2bq` | 8 | 70,5 | 6,8 | 4,7 | 5,8 | 0,51 | – |
| `u8avx2bq` | 16 | 62,0 | 14,8 | 11,4 | 11,2 | 0,60 | 0,73 |
| `u8avx2bq-liste` | 8 | 76,3 | 3,4 | 2,7 | 3,4 | 0,47 | – |
| `u8avx2bq-liste` | 16 | 76,7 | 1,4 | 1,0 | 2,4 | 0,45 | 0,66 |

(Retiring i Memory Bound su % slotova, L3 i DRAM Bound % ciklusa, zato DRAM Bound može biti veći od Memory Bound.)

- **`avx2x4`:** sa 16 niti P-jezgra rade koristan posao u samo 9,4 % slotova, DRAM Bound je 72 %, CPI raste sa 2,3 na 4,2. Više niti samo duže čeka isti RAM. To je zid iz sekcije 6, viđen iz jezgra.
- **`u8avx2b`:** čeka i keš (L3 Bound 24–26 %) i RAM (DRAM Bound 30–33 %).
- **`u8avx2bq`:** Retiring 70 % sa 8 niti, ali Memory Bound se sa 16 niti udvostruči (6,8 → 14,8 %). Isti razlog kao 21 → 42 % iz DRAM-a: manji blokovi.
- **`liste`:** Retiring 76–77 %, Memory Bound 1–3 %. Ograničena je računanjem, ne memorijom, i to se sa 16 niti ne mijenja.

### 14.4 E-jezgra

- Sa 16 niti E-jezgra daju 42–47 % ciklusa programa.
- **Koliko vrijedi E-jezgro za AVX2 `uint8`.** CPI je po niti. Na P-jezgru dvije niti (hyper-threading) dijele jezgro, a E-jezgro ima jednu nit. Za `liste` jedno P-jezgro zato izvrši 2 / 0,45 = 4,4 instrukcije po ciklusu, a E-jezgro 1 / 0,66 = 1,5. E ≈ 0,34 P po ciklusu, a P-jezgro ima i viši takt. To potvrđuje procjenu iz sekcije 7 (E ≈ 0,3 P za AVX2 `uint8`): E-jezgro 256-bitne instrukcije izvršava kao dvije 128-bitne. Za `u8avx2bq` isti račun daje 3,3 naspram 1,4, tj. ~0,4.
- Za `avx2x4` P i E jednako čekaju RAM (CPI 4,2 i 3,2), pa vrsta jezgra nije bitna.

### 14.5 Provjera tumačenja za hyper-threading (sekcija 7)

Snimanja sa 8 niti već imaju po dvije niti na svakom P-jezgru. Zato pokazuju koliko slotova ostaje prazno i kad HT radi:

- **`avx2x4` (HT −2 %):** DRAM Bound 66 %. Memorija je zasićena, druga nit nema šta da sakrije. Potvrđeno.
- **`u8avx2b` (HT +18 %):** L3 Bound 24 %, DRAM Bound 30 %, Retiring 33 %. Jezgro čeka keš i memoriju, a druga nit puni prazne slotove. Potvrđeno.
- **`liste` (HT +2 %):** Retiring 76 %. Slotovi su već puni, druga nit nema gdje da radi. Potvrđeno.
- **`u8avx2bq` (HT +17 %):** Retiring 70 %, Memory Bound samo 7 %, pa prazni slotovi ne objašnjavaju +17 %. **Nije potvrđeno.** Za provjeru bi trebalo snimanje sa 4 niti bez HT (maska 55); nije rađeno.

### 14.6 Zastavice

8 snimanja ima 180 označenih metrika. Najčešće: Effective Physical/Logical Core Utilization (po 16), Back-End Bound (12), Core Bound (11), Memory Bound (10).

- **Iskorištenost (lažni alarm za pretragu), dva razloga:**
  - ukupni sažetak uključuje učitavanje, koje radi jedna nit;
  - VTune dijeli sa svih 16 logičkih CPU-a (odnosno 12 fizičkih jezgara) i kad je maska 8 niti. Npr. `u8avx2b-omp8`: "40,6 % (6,5 od 16)", a u prozoru pretrage 7,65 od 8 dodijeljenih niti, tj. 96 %.
  - "Total Thread Count: 9" kod 8 niti je isti efekat: VTune poredi sa 16 logičkih CPU-a.
- **Memorijske zastavice su stvarne** za `avx2x4` i `u8avx2b`: Memory Bound, DRAM Bound, SQ Full (red zahtjeva prema memoriji pun), DRAM Bandwidth Bound. To je zid.
- **Grupisane varijante nemaju zastavicu Memory Bound, L3 Bound ni DRAM Bound.** Jedina memorijska je DRAM Bandwidth Bound kod `u8avx2bq` sa 16 niti (20,8 % vremena), u skladu sa 42 % iz DRAM-a (14.2). Umjesto toga VTune označava visok Retiring (70–76 %) i preporučuje manje instrukcija. Memorijski problem iz VTune faze je riješen, ostalo je računanje.
- **Core Bound na E-jezgrima** (26–36 % sa 16 niti): tumačenje je da E-jezgro 256-bitne AVX2 instrukcije dijeli na dvije polovine, pa mu izvršne jedinice postanu usko grlo. Zastavice za E-jezgra kod 8 niti (maska FF, bez E-jezgara) dolaze od `cmd.exe` koji pokreće program sa maskom: udio E-ciklusa u pretrazi je 0 %, pa ih treba zanemariti.

**Ograničenje.** VTune usporava program, najviše memory-access analiza. Zato se brojke iz ove sekcije porede samo međusobno, u istom snimanju. Vremena u ostatku izvještaja su iz mjerenja bez VTune-a.

## 15. Ograničenja

- **Jedan računar, hibridni procesor.** Brojke "po jezgru" (E ≈ 0,5 ili 0,3 P) su procjene iz omjera vremena, ne direktno mjerenje.
- **Logički GB/s** pretrage nije promet sa RAM-om. Stvarni DRAM promet je izmjeren VTune-om samo pri 8 i 16 niti i pod VTune-om, koji usporava program (sekcija 14).
- **T(1) pod punom maskom** (serije `varijante`, `nprobe`, `nlist`, k-means `avx2x4`) može biti na E-jezgru, pa su S(16) u tim tabelama veći nego prema P-jezgru.
- **Ponavljanja:** 5 za glavne serije, 3 za `nprobe`/`nlist`, 2 za k-means. Razlike od nekoliko posto su u granici šuma, npr. između rasporeda suma (do 4 % uz 2 ponavljanja) ili pojedinačne tačke na krivama.
- **Recall indeksa** napravljenog `avx2x4` k-meansom mjeren je samo pri `nprobe` 32 i `nlist` 256 (0,9976 naspram 0,9975 za `scalar`).
- **`mem-bench`** je jedan tok čitanja po niti (zbir). Stvarni maksimum platforme može biti nešto veći, što je drugi razlog za vrijednosti malo iznad 100 %.

## 16. Zaključak

1. **Paralelizacija po upitima je ispravna i jednostavna:** identičan rezultat za svaki broj niti, bez sinhronizacije u pretrazi.
2. **Granica za float pretragu je memorija, ne broj jezgara.**
   - `avx2x4` je brz na jednom jezgru upravo zato što već tada troši propusnost, pa mu više jezgara skoro ništa ne daje (2,50×).
   - `scalar` skalira 6,46×, ali stiže samo do istog zida (1,40 s).
3. **Da bi više jezgara pomoglo, treba čitati manje bajtova:**
   - `uint8`: 4× manje;
   - grupisanje upita po listi: lista se čita jednom za više upita.
   Zato `u8avx2bq-liste` ide do 0,107 s, 85× brže od sekvencijalne polazne tačke.
4. **Hibridni procesor mijenja pravila:**
   - Amdahl i Karp–Flatt važe samo za jezgra iste snage;
   - `static` raspoređivanje kažnjava E-jezgra i nejednake liste, a `guided` daje E-jezgru prevelik početni komad, pa je `dynamic` sa komadom 1 pravi izbor (sekcija 8);
   - hyper-threading pomaže samo kodu koji čeka unutar jezgra.
5. **Lažno dijeljenje nije problem** kad posao po upisu traje mikrosekunde, kao u k-meansu.
6. **VTune potvrđuje priču iznutra:** `avx2x4` čeka RAM (DRAM Bound 72 %), a `u8avx2bq-liste` računa (Retiring 76 %, iz RAM-a 7–9 % bajtova). Sljedeći korak za brzinu nije memorija, nego manje instrukcija po upitu.

## Kako ponoviti

Iz korijena repoa. Build i testovi (MSYS2 UCRT64 bash):

```bash
bash implementacija/scripts/build-msys2.sh implementacija build/provjera
cd implementacija && ./build/provjera/ann_omp_tests.exe && ./build/provjera/ann_tests.exe
```

Mjerenja (PowerShell, bez administratora, Best performance, miran računar):

```powershell
powershell -ExecutionPolicy Bypass -File implementacija\scripts\openmp\topologija.ps1
powershell -ExecutionPolicy Bypass -File implementacija\scripts\openmp\mjeri.ps1 -Serija sve
python implementacija/scripts/openmp/tabela_omp.py
python implementacija/scripts/openmp/grafikoni_omp.py
```

Raspoređivanje, veličina komada i broj blokova (sekcija 8, ~25 min; nisu dio serije `sve`):

```powershell
powershell -ExecutionPolicy Bypass -File implementacija\scripts\openmp\mjeri.ps1 -Serija komad,blokovi,ponovljeno
python implementacija/scripts/openmp/posao_po_jedinici.py > docs/openmp/rezultati/posao-po-jedinici.txt
python implementacija/scripts/openmp/grafikoni_omp.py
```

VTune (PowerShell kao administrator), pa zastavice:

```powershell
powershell -ExecutionPolicy Bypass -File implementacija\scripts\openmp\vtune.ps1
python implementacija/scripts/vtune/zastavice.py --izlaz docs/openmp/rezultati/vtune avx2x4-omp8 avx2x4-omp16 u8avx2b-omp8 u8avx2b-omp16 u8avx2bq-omp8 u8avx2bq-omp16 u8avx2bq-liste-omp8 u8avx2bq-liste-omp16
```

Brza provjera skripti na SIFT10K (~3 min, rezultati sa sufiksom `-siftsmall`, nisu u repou): `mjeri.ps1 -Serija sve -Skup siftsmall`, pa `tabela_omp.py siftsmall` i `grafikoni_omp.py siftsmall`.
