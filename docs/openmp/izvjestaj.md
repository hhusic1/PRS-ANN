# OpenMP faza: paralelna pretraga i izgradnja IVF-Flat indeksa

Projekat PRS-ANN, faza 3, 7. 12. 2026. Mjereno na Intel Core i5-12500H u režimu Best performance. Nastavak VTune faze ([`../vtune/izvjestaj.md`](../vtune/izvjestaj.md)), koja je završila zaključkom da je jedno jezgro ograničeno memorijom i da je sljedeći korak više jezgara.

Dizajn: [`dizajn.md`](dizajn.md). Plan: [`plan-implementacije.md`](plan-implementacije.md). Sve tabele sa svim brojkama: [`rezultati/tabele.md`](rezultati/tabele.md).

## Sažetak

- **OpenMP je dodan na sve što je urađeno do sada:**
  - pretraga za svih 15 varijanti udaljenosti (10 float i 5 `uint8`), uključujući `u8avx2bq` u dvije strategije (po blokovima upita i po listama);
  - k-means (`train`) i izgradnja listi (`add`).
- **Rezultati su identični sekvencijalnim.** Pretraga daje iste ID-eve i udaljenosti, red po red, za svaki broj niti, raspoređivanje i strategiju. Paralelni k-means daje bit-identične centroide i liste. To pokazuje 270 provjerenih mjerenja na SIFT1M (po 1000 upita) i 37 testova.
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
- **Raspoređivanje:**
  - `dynamic` je najbolje ili skoro najbolje svuda.
  - Kod strategije po listama `static` je 37–41 % sporiji, jer je posao po listi vrlo nejednak.
- **k-means:** 6,55× sa 16 niti (41,7 s → 6,38 s), punjenje listi 6,43×. Sa `avx2x4` udaljenošću k-means traje 1,02 s; centroidi nisu bit-isti, ali je recall@10 isti (0,9976 naspram 0,9975).
- **Lažno dijeljenje:**
  - Nema mjerljivog efekta, ni u namjerno naivnoj verziji.
  - Razlog: jedan upis brojača dolazi na ~16,7 µs računanja (256 udaljenosti po tački), pa je cijena dijeljene keš linije ispod 1 %.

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

- **Pretraga.** Svako mjerenje sa provjerom upoređuje rezultat sa sekvencijalnom referencom: svih 1000 upita, svih 10 ID-eva i udaljenosti. Na SIFT1M je provjereno **270 mjerenja i svih 270 je identično**:

  | serija | provjereno |
  |---|---|
  | skaliranje | n = 1 i 16 za svih 5 varijanti |
  | skaliranje-os | 80 |
  | varijante | 60 |
  | raspored | 30 |
  | afinitet | 20 |
  | nprobe | 40 |
  | nlist | 30 |

  Slabo skaliranje ima drugačiji broj upita, pa se ne provjerava.
- **Zašto može biti identično:** upiti su nezavisni, a top-k ima strogi poredak (udaljenost, pa manji ID). Zato redoslijed obilaska listi ne mijenja rezultat, a ni spajanje heapova po nitima u strategiji po listama.
- **k-means i liste:** sa `scalar` udaljenošću centroidi, ID-evi i vektori u listama su **bit-identični** sačuvanom (sekvencijalnom) indeksu. To vrijedi za sva 32 mjerenja: 16 brojeva niti (`static`, `padded`) i 16 kombinacija rasporeda suma (4), raspoređivanja (2) i broja niti (8 i 16). Moguće je zato što su SIFT vrijednosti cijeli brojevi 0–255, pa su sume u `double` tačne bez obzira na redoslijed sabiranja.
- **k-means sa `avx2x4`:** nije identičan, kako je dizajn i predvidio. AVX2 sabira drugim redoslijedom, pa se udaljenosti razlikuju u zadnjim bitima. Kad je tačka skoro jednako daleko od dva centroida, to promijeni njenu dodjelu, a Lloydove iteracije onda odu malo drugim putem. Zato razlika centroida nije u zadnjim bitima nego do 3,594 (na skali 0–255). Imbalance je skoro isti (1,0950 naspram 1,0945), a recall@10 pri `nprobe` 32 je 0,9976 naspram 0,9975: drugačiji centroidi ne kvare tačnost.
- **Testovi:**
  - `ann_omp_tests`: 37 testova, među njima k-means i `add` za niti 1/2/3/8 × `static`/`dynamic` × 4 rasporeda suma, k-means kad tim niti bude manji od traženog (OMP_DYNAMIC i manja maska procesa), `OMP_NUM_THREADS` u novom procesu, prazni klasteri, sve `uint8` strategije sa praznom listom i 8 niti na 4 liste;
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
- **`u8avx2b`** čita 4× manje bajtova, pa memorija kasnije postaje granica. Sa 16 niti je na 55,9 GB/s logičkog protoka, tj. i on je blizu zida. Da je dio iznad platforme iz L3, tumačenje je; provjera je VTune Memory Access (sekcija 14).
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
- **Float varijante** stižu do ~48 GB/s i tu staju. Malo iznad `mem-bench` su vjerovatno zato što istovremeni upiti često traže iste popularne liste, pa dio dođe iz L3 (tumačenje). Koliko tačno dolazi iz RAM-a pokazuje VTune Memory Access (sekcija 14).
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
- **Hyper-threading** pomaže kodu koji čeka unutar jezgra (tumačenje, provjera u VTune-u, sekcija 14): `scalar` čeka zavisna sabiranja (+12 %), a `u8avx2b` i `u8avx2bq` vjerovatno keš (+17–18 %). Ne pomaže memorijski ograničenom `avx2x4` (−2 %) ni `liste` (+2 %), koja već drži portove jezgra zauzetim (VTune faza, sekcija 8b: "zauzetost").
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

Snimanja pri 8 i 16 niti (threading, hotspots, uarch-exploration, memory-access) za `avx2x4`, `u8avx2b`, `u8avx2bq` i `u8avx2bq-liste` pokreće [`vtune.ps1`](../../implementacija/scripts/openmp/vtune.ps1). Rezultati se upisuju ovdje kad snimanje bude gotovo.

## 15. Ograničenja

- **Jedan računar, hibridni procesor.** Brojke "po jezgru" (E ≈ 0,5 ili 0,3 P) su procjene iz omjera vremena, ne direktno mjerenje.
- **Logički GB/s** pretrage nije promet sa RAM-om. Vrijednosti iznad `mem-bench` znače čitanje iz keša. Stvarni DRAM promet daje VTune (sekcija 14).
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
   - `static` raspoređivanje kažnjava E-jezgra, pa je `dynamic` pravi izbor;
   - hyper-threading pomaže samo kodu koji čeka unutar jezgra.
5. **Lažno dijeljenje nije problem** kad posao po upisu traje mikrosekunde, kao u k-meansu.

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

VTune (PowerShell kao administrator), pa zastavice:

```powershell
powershell -ExecutionPolicy Bypass -File implementacija\scripts\openmp\vtune.ps1
python implementacija/scripts/vtune/zastavice.py --izlaz docs/openmp/rezultati/vtune avx2x4-omp8 avx2x4-omp16 u8avx2b-omp8 u8avx2b-omp16 u8avx2bq-omp8 u8avx2bq-omp16 u8avx2bq-liste-omp8 u8avx2bq-liste-omp16
```

Brza provjera skripti na SIFT10K (~3 min, rezultati sa sufiksom `-siftsmall`, nisu u repou): `mjeri.ps1 -Serija sve -Skup siftsmall`, pa `tabela_omp.py siftsmall` i `grafikoni_omp.py siftsmall`.
