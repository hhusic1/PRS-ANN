# Raspoređivanje OpenMP petlji pretrage: koji raspored i zašto

Projekat PRS-ANN, faza 3 (OpenMP), 13. 12. 2026. Mjereno na Intel Core i5-12500H u režimu Best performance, na punjaču, sa zatvorenim programima u pozadini. Dopuna sekcije 8 glavnog izvještaja ([`izvjestaj.md`](izvjestaj.md)), koja je mjerila samo `static`, `dynamic` i `guided` sa podrazumijevanim komadom, jednom.

**Pitanja:**

1. Koji raspored (`static`, `dynamic`, `guided`) i koja veličina komada nam najviše odgovaraju?
2. Zašto je `dynamic` bolji od `guided`?
3. Šta se dešava kad povećamo broj blokova upita (`u8avx2bq`)?

## Sažetak

- **Najbolje je `dynamic` sa komadom 1** (podrazumijevani komad): najbrži je u svih 6 slučajeva (3 varijante × 8 i 16 niti, medijan 3 pokretanja).
- **`guided` je 1–6 % sporiji.**
  - U prvom krugu podijeli 65–67 % iteracija u velikim komadima (16, 15, 15 … listi).
  - Kad takav komad uzme nit na E-jezgru, ona završi zadnja: u sva 3 pokretanja to je bila E-nit sa 13–15 listi.
  - Niti zato čekaju 9–10 % vremena, a sa `dynamic` 3–4 %.
- **`static` je 2–14 % sporiji**, jer ne vidi da:
  - iteracije nisu jednake: najteža lista ima 2,5× posla prosječne;
  - niti nisu jednako brze: kod `-liste` je nit na P-jezgru ~1,7× brža od niti na E-jezgru.
- **Komada mora biti nekoliko puta više nego niti.** `dynamic:64` kod `u8avx2bq` cijelu petlju da jednoj niti: 0,73 s umjesto 0,15 s.
- **Manje blokova upita je brže.** `u8avx2bq` sa 1 blokom po niti je 18 % brži nego sa podrazumijevana 4: jednu učitanu listu dijeli 8 upita umjesto 2,5, pa se iz listi čita 2,0 GB umjesto 6,5 GB.
- **Rezultati su identični sekvencijalnim** u svih 72 provjerena mjerenja. Testova je 47 (10 novih), svi prolaze.

## 1. Šta se raspoređuje

Pretraga ima jednu glavnu paralelnu petlju sa `schedule(runtime)`, pa se raspored bira pri pokretanju (`omp-bench`), bez novog kompajliranja. Iteracija te petlje zavisi od strategije:

| varijanta | iteracija petlje (jedinica posla) | broj iteracija |
|---|---|---:|
| `u8avx2b` (bez grupisanja) | jedan upit: 32 liste, svaka cijela | 1000 |
| `u8avx2bq` (po blokovima upita) | blok upita: sve liste koje traže upiti bloka, svaka jednom za sve te upite | blokova po niti × niti (podrazumijevano 4 × niti) |
| `u8avx2bq-liste` (po listama) | jedna lista za sve upite koji je traže; heap po niti, spajanje na kraju | 256 |

SIFT1M, `nlist` 256, `nprobe` 32, 1000 upita, k = 10. Niti: 8 i 16, maska procesa FFFF (svih 16 logičkih procesora), Windows sam bira jezgro za svaku nit.

## 2. Kako rade rasporedi

GCC (libgomp), komad *c* zadan kao `dynamic:c`:

| raspored | kako dijeli iteracije | trošak | dobro kad |
|---|---|---|---|
| `static` (bez komada) | prije petlje: svaka nit dobije uzastopni dio od *n / niti* iteracija | nikakav | iteracije jednake i niti jednako brze |
| `static:1` (kružno) | prije petlje: nit *i* dobije *i*, *i* + niti, *i* + 2·niti, … | nikakav | iteracije nejednake po redoslijedu, niti jednako brze |
| `dynamic:c` | u toku petlje: nit koja završi uzme sljedećih *c* iz zajedničkog brojača | jedno atomsko sabiranje po komadu | nejednake iteracije ili nejednake niti |
| `guided:c` | kao `dynamic`, ali komad = max(*c*, ⌈preostalo / niti⌉): prvo veliki, pa sve manji | manje komada nego `dynamic` | iteracija je kratka, pa je uzimanje komada skupo |

Komadi koje `guided` daje u prvom krugu (izračunato u [`posao_po_jedinici.py`](../../implementacija/scripts/openmp/posao_po_jedinici.py)). Broj u komadu je broj iteracija: kod petlje po upitu to su upiti, kod petlje po listi liste. Na primjer, 125 znači da jedna nit odjednom uzme 125 upita (1000 / 8).

| petlja | niti | prvi komadi (broj iteracija u komadu: upita ili listi) | u prvom krugu | ukupno komada (`dynamic`: 1 po iteraciji) |
|---|---:|---|---:|---:|
| po upitu | 8 | 125, 110, 96, 84, 74, 64, 56, 49 | 66 % | 41 (1000) |
| po upitu | 16 | 63, 59, 55, 52, 49, 46, 43, 40, 38, 35, … | 65 % | 74 (1000) |
| po listi | 8 | 32, 28, 25, 22, 19, 17, 15, 13 | 67 % | 31 (256) |
| po listi | 16 | 16, 15, 15, 14, 13, 12, 11, 10, 10, 9, … | 66 % | 53 (256) |

## 3. Metoda

- **Novo u kodu:**
  - `omp-bench` prima raspored oblika `ime[:komad][/blokova_po_niti]`, npr. `dynamic:4`, `guided:16`, `dynamic/1` ([`omp_config.cpp`](../../implementacija/src/omp/omp_config.cpp), `parse_omp_spec`);
  - broj blokova upita je `OmpConfig::blocks_per_thread` (podrazumijevano 4, ponašanje nepromijenjeno).
- **Praćenje niti** ([`ivf_u8_omp.cpp`](../../implementacija/src/omp/ivf_u8_omp.cpp), `Tracer`):
  - Svaka nit poslije svake iteracije zabilježi koliko je iteracija uzela, da li je iteracija završena na E-jezgru (Windows `GetCurrentProcessorNumberEx` i klasa efikasnosti logičkog procesora) i kad je završila.
  - Radi u jednom dodatnom pokretanju poslije mjerenja, pa ne utiče na izmjereno vrijeme.
  - U rezultatima su to redovi `NIT`.
  - Nit se broji kao E-nit ako je bar pola iteracija završila na E-jezgru.
- **Koliko posla nosi iteracija** ([`posao_po_jedinici.py`](../../implementacija/scripts/openmp/posao_po_jedinici.py), [rezultat](rezultati/posao-po-jedinici.txt)):
  - bira liste kao pretraga (32 najbliža centroida) i broji vektore koje pregleda svaka iteracija;
  - računa i koliko upita dijeli jednu učitanu listu za svaki broj blokova.
- **Serije** ([`mjeri.ps1`](../../implementacija/scripts/openmp/mjeri.ps1)):

  | serija | šta | pokretanja | fajl |
  |---|---|---|---|
  | `ponovljeno` | 7 rasporeda za `u8avx2b` i `-liste`; `u8avx2bq` sa `static`, `dynamic`, `guided` uz 4 i uz 1 blok po niti | **3, naizmjenično** | [`ponovljeno.txt`](rezultati/ponovljeno.txt) |
  | `komad` | 9 rasporeda (komad 1, 4, 16, 64) × 3 varijante | 1 | [`komad.txt`](rezultati/komad.txt) |
  | `blokovi` | `u8avx2bq`, 1–64 bloka po niti × `static`/`dynamic`/`guided` | 1 | [`blokovi.txt`](rezultati/blokovi.txt) |

  Svako pokretanje mjeri 5 puta (plus jedno zagrijavanje) i daje medijan; u tabelama sekcije 4 je medijan tih medijana za 3 pokretanja.
- **Zašto 3 pokretanja:** ista kombinacija u različitim pokretanjima procesa daje do 11 % različito vrijeme, jer Windows svaki put drugačije rasporedi niti po jezgrima. Pokretanja su naizmjenična (sve kombinacije, pa opet sve), da spora promjena stanja računara pogodi sve jednako.
- **Ispravnost:**
  - serije `komad` i `blokovi` za svaki novi komad i broj blokova porede rezultat sa sekvencijalnom referencom (svih 1000 upita, ID-evi i udaljenosti): 72 mjerenja, sva identična;
  - testovi pokrivaju komad 1, 2 i 64, broj blokova 1, 3 i 64 za sve `uint8` varijante i praćenje niti (zbir iteracija svih niti = broj iteracija petlje; komad veći od petlje = radi jedna nit).

## 4. Rezultati

### 4.1 Raspored i veličina komada (3 pokretanja)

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

Sekunde za 1000 upita, medijan 3 pokretanja; u zagradi koliko je sporije od najboljeg u koloni. `u8avx2bq` sa podrazumijevana 4 bloka po niti.

Raspon između 3 pokretanja je 1,4–11,5 %. Najveći je kod `static` i `guided` (`-liste` 16 niti: 11,5 % i 9,5 %), a kod `dynamic` 0,5–6 %.

### 4.2 Prevelik komad (1 pokretanje)

| varijanta | niti | `dynamic` | `dynamic:16` | `dynamic:64` | `guided:16` | niti koje rade sa komadom 64 |
|---|---:|---:|---:|---:|---:|---|
| `u8avx2b` | 8 | 0,378 | 0,364 | 0,503 | 0,345 | 8 (1000 / 64 = 16 komada, 2 po niti) |
| `u8avx2b` | 16 | 0,314 | 0,339 | 0,358 | 0,310 | 16 (1 komad po niti) |
| `u8avx2bq` | 8 | 0,172 | 0,349 | 0,635 | 0,347 | 1 (32 bloka = 1 komad) |
| `u8avx2bq` | 16 | 0,147 | 0,262 | **0,731** | 0,257 | 1 (63 bloka = 1 komad) |
| `u8avx2bq-liste` | 8 | 0,148 | 0,152 | 0,197 | 0,166 | 4 (256 / 64 = 4 komada) |
| `u8avx2bq-liste` | 16 | 0,112 | 0,122 | 0,192 | 0,126 | 4 |

Efekat je višestruk, pa je jedno pokretanje dovoljno. Sekvencijalni `u8avx2bq` traje 0,57 s, dakle `dynamic:64` sa 16 niti je sporiji od sekvencijalnog.

## 5. Zašto: dva izvora neravnoteže

Petlja traje koliko i nit koja zadnja završi. Ostale niti do tada čekaju na barijeri. Niti mogu biti neravnomjerne iz dva razloga.

### 5.1 Iteracije nisu jednake

| petlja | iteracija | prosjek (vektora) | najmanja | najveća | najveća / prosjek | CV |
|---|---:|---:|---:|---:|---:|---:|
| po upitu (`u8avx2b`) | 1000 | 130 769 | 99 614 | 153 632 | 1,17 | 0,08 |
| po listi (`-liste`) | 256 | 510 815 | 21 140 | 1 278 343 | **2,50** | **0,58** |

CV je standardna devijacija / prosjek.

- **Upit** pregleda 32 liste, pa se razlike među listama uprosječe.
- **Lista** nosi *veličina liste × broj upita koji je traže*. Popularne liste su i veće i češće tražene, pa se razlike množe.

Ako bi sve niti bile jednako brze, `static` bi dao ovoliko neravnoteže (posao najopterećenije niti / prosjek):

| petlja | 8 niti | 16 niti |
|---|---:|---:|
| po upitu | 1,012 | 1,025 |
| po listi | **1,100** | **1,285** |

Sa 8 niti se to slaže sa mjerenjem: najopterećenija nit ima 10 % više posla, a `static` je za `-liste` 8,9 % sporiji od `dynamic`.

### 5.2 Niti nisu jednako brze

Iz praćenja niti:

- **8 niti:** Windows ih stavi na P-jezgra (4 jezgra × 2 niti hyper-threadinga). U 49 od 60 pokretanja sve su na P-jezgrima, a u ostalim 1–3 niti završe na E-jezgru. Tada postoji skoro samo izvor 5.1.
- **16 niti:** 8 niti radi na E-jezgrima i 8 na P-jezgrima, po dvije na jezgro. Brzina zavisi od toga šta kod radi:

| varijanta | šta je ograničava | sa `dynamic`, iteracija po niti (P / E) | odnos brzine P-niti i E-niti |
|---|---|---|---:|
| `u8avx2b` | memorija (sve niti čekaju isti RAM) | 60–71 / 55–60 upita | ~1,1 |
| `-liste` | računanje (Retiring 76 %, glavni izvještaj 14.3) | 19–23 / 8–16 listi, prosjek 20 / 12 | ~1,7 |

Kad svi čekaju memoriju, brže jezgro nema prednost. Kad se računa, P-jezgro (i sa drugom niti na istom jezgru) radi više nego E-jezgro.

## 6. Šta radi svaki raspored: praćenje niti

![Šta radi svaka nit](slike/16-niti.svg)

16 niti. Visina trake je trenutak kad je nit završila zadnju iteraciju, a broj ispod je koliko je iteracija uzela; prikazano je srednje od 3 pokretanja. Crtkana linija je kraj petlje.

Koliko niti u prosjeku čekaju na kraju petlje (1 − prosječan kraj / najkasniji kraj), za 3 pokretanja:

| raspored | `u8avx2b` | `u8avx2bq-liste` | `u8avx2bq` (4 bloka po niti) | `u8avx2bq` (1 blok po niti) |
|---|---|---|---|---|
| `static` | 5, 5, 4 % | 21, 20, 16 % | 9, 10, 13 % | 16, 18, 13 % |
| `static:1` | 5, 4, 5 % | 24, 17, 22 % | | |
| **`dynamic`** | **1, 0, 0 %** | **3, 3, 4 %** | 9, 8, 5 % | 16, 19, 19 % |
| `dynamic:4` | 2, 1, 1 % | 9, 10, 8 % | | |
| `dynamic:16` | 4, 5, 4 % | 22, 16, 16 % | | |
| `guided` | 2, 0, 0 % | **9, 10, 10 %** | 11, 8, 13 % | 18, 18, 15 % |
| `guided:4` | 2, 3, 2 % | 8, 11, 10 % | | |

### `static`

- Svaka nit dobije 16 listi (`-liste`, 16 niti), bez obzira na to koliko su teške i na kojem je jezgru.
- U prikazanom pokretanju P-niti završe za 81–98 ms, a E-niti za 102–125 ms. Niti čekaju 16–21 %.
- Koliko gubi zavisi od toga na koje jezgro Windows stavi nit sa najtežim listama. Zato `static` jako varira: +10,5 % u ovom mjerenju, +41 % u jednom pokretanju glavne serije (izvještaj, sekcija 8).
- Kod `u8avx2b` gubi samo 2–7 %: upiti su skoro jednaki, a P- i E-niti skoro iste brzine.

### `static:1` (kružno)

- Razbije uzastopne nizove listi, ali svaka nit i dalje dobije isti broj iteracija, pa ne izravna ni E-jezgra ni teške liste.
- Kod `-liste` je čak gori od `static` (+14 %).

### `dynamic` (komad 1)

- Nit uzme sljedeću iteraciju tek kad završi prethodnu. Brže niti tako same uzmu više: kod `-liste` P-niti 19–23 liste, E-niti 8–16.
- Na kraju nit može kasniti najviše jednu iteraciju. Niti čekaju 3–4 % (`-liste`), odnosno 0–1 % (`u8avx2b`).
- **Šta košta:**
  - uzimanje komada je jedno atomsko sabiranje na zajedničkom brojaču, reda desetina do stotina nanosekundi (procjena; nije posebno mjereno);
  - jedna iteracija traje milisekunde: upit ~4,9 ms (0,306 s × 16 niti / 1000), lista ~7,4 ms (0,118 s × 16 / 256);
  - komad 1 zato košta manje od 0,01 % vremena.

### `guided`: zašto je sporiji od `dynamic`

- Komad je *preostalo / niti*. Prvih 16 komada kod `-liste` su 16, 15, 15, 14, 13 … listi i nose 66 % svih iteracija. Podijele se prije nego što se zna koja su jezgra brza i koje su liste teške.
- Uzet komad se ne može vratiti. Kad veliki početni komad uzme nit na E-jezgru, ona radi ~1,7× sporije od P-niti i završi zadnja, dok su ostale već pokupile sve male komade sa kraja.
- **To se vidi u sva 3 pokretanja:** zadnja završi E-nit sa 13, 15 i 15 listi, a niti čekaju 9–10 % (sa `dynamic` 3–4 %). Razlika u čekanju (~6 %) se slaže sa razlikom u vremenu (+5,6 %).
- **Kod `u8avx2b`** su P- i E-niti skoro iste brzine, pa veliki početni komad ne smeta: čekanje je 0–2 %. Razlika od 3,5 % je tu u granicama šuma (raspon `guided` između pokretanja je 8 %).
- **Kod `u8avx2bq` sa 4 bloka** ima samo 63 bloka. `guided` i `dynamic` tada dijele skoro isto (prvi komadi 4, 4, 4 … bloka), pa je razlika 1–2 %.
- **Kad bi `guided` bio bolji:** kad je iteracija kratka (mikrosekunde), pa je uzimanje 1000 komada mjerljiv trošak. `guided` ovdje uzima 53 komada umjesto 256, ali to štedi ~20 µs na petlji od 118 ms, a gubi ~6 % na čekanju.

### Veći komad

- `dynamic:4` je 1–3 % sporiji: na kraju nit sa sporog jezgra može kasniti do 4 iteracije.
- `dynamic:16` kod `-liste` sa 16 niti daje 256 / 16 = 16 komada, tačno 1 po niti, pa radi kao `static`: +10 %, čekanje 16–22 %.
- `dynamic:64` kod `-liste` daje 4 komada, pa 12 od 16 niti nema posla (0,192 s).
- Kod `u8avx2bq` blokova ima samo 4 × niti. Komad 16 daje 4 komada (4 niti rade, 0,262 s), a komad 64 je cijela petlja: sav posao radi jedna nit (0,731 s).
- `guided:16` se ponaša kao `dynamic:16`, jer *preostalo / niti* brzo padne ispod 16.
- **Pravilo:** komada mora biti bar nekoliko puta više nego niti. Za 256 listi i 16 niti to je komad do 4, a za blokove upita komad 1.

## 7. Šta ako povećamo broj blokova upita (`u8avx2bq`)

Strategija po blokovima dijeli 1000 upita na *blokova po niti × niti* blokova. U bloku se liste obilaze jedna po jedna za sve upite bloka koji je traže, pa se lista iz RAM-a učita jednom za sve njih. Više blokova daje rasporedu više jedinica za podjelu, ali je svaki blok manji, pa jednu učitanu listu dijeli manje upita.

![Broj blokova upita po niti](slike/15-blokovi.svg)

16 niti, serija `blokovi` (1 pokretanje):

| blokova po niti | blokova | upita u bloku | upita dijeli jednu učitanu listu | GB iz listi | `static` | `dynamic` | `guided` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | 16 | 63 | **8,05** | **2,01** | **0,116** | **0,119** | 0,132 |
| 2 | 32 | 32 | 4,37 | 3,72 | 0,122 | 0,123 | 0,125 |
| 4 (podrazumijevano) | 63 | 16 | 2,54 | 6,46 | 0,149 | 0,153 | 0,145 |
| 8 | 125 | 8 | 1,69 | 9,79 | 0,194 | 0,182 | 0,185 |
| 16 | 250 | 4 | 1,30 | 12,78 | 0,242 | 0,224 | 0,237 |
| 32 | 500 | 2 | 1,10 | 15,16 | 0,277 | 0,258 | 0,270 |
| 64 | 1000 | 1 | 1,00 | 16,74 | 0,296 | 0,287 | 0,302 |

"GB iz listi" je zbir veličina listi koje blokovi učitaju (`uint8`, 128 B po vektoru). To je gornja granica prometa iz RAM-a, jer dio listi ostane u L3 (18 MB) između blokova iste niti.

- **Što više blokova, to sporije**, i to mnogo više nego što raspored mijenja. Sa 1 blokom po niti blokovi učitaju 2,0 GB, a sa 64 blokova 16,7 GB.
- **Ponovljeno mjerenje to potvrđuje** (3 pokretanja, `dynamic`):

  | niti | 1 blok po niti | 4 bloka po niti | razlika |
  |---:|---:|---:|---:|
  | 8 | 0,157 | 0,173 | **9 % brže** |
  | 16 | 0,120 | 0,147 | **18 % brže** |

- **Sa 1 blokom po niti raspored nema šta da izravna.** Svaka nit dobije tačno jedan blok, pa su `static`, `dynamic` i `guided` isti, a niti čekaju 13–19 % (sa 4 bloka 5–13 %). Ipak se isplati: ušteda na čitanju je veća od gubitka na čekanju.
- **Sa 64 bloka po niti** (1 upit u bloku) grupisanja više nema: 0,287 s, isto kao `u8avx2b` bez grupisanja (0,306 s).
- **Sa 8 niti** je ista slika: 1–2 bloka po niti 0,152–0,154 s (`static` i `dynamic`), 4 bloka 0,169–0,173 s, 64 bloka 0,315–0,328 s.
- `u8avx2bq` sa 1 blokom po niti (0,120 s) je skoro jednako brz kao strategija po listama (0,118 s): obje učitaju svaku listu malo puta.

## 8. Preporuka

| petlja | raspored | zašto |
|---|---|---|
| sve petlje pretrage | **`dynamic`, komad 1** | najbrži svuda; brže niti same uzmu više; trošak zanemarljiv prema iteraciji od ~5–7 ms |
| ako mora `guided` | najmanji komad 1–4 | 1–7 % sporiji; veliki početni komadi završe na E-jezgru |
| `static` | ne za petlju po listama | liste su vrlo nejednake (2,5× prosjeka), pa niti čekaju 16–21 % |
| veličina komada | da bude bar nekoliko komada po niti | prevelik komad ostavi niti bez posla (`dynamic:64`: jedna nit) |
| `u8avx2bq` | **1–2 bloka po niti** umjesto 4 | jedna učitana lista služi 4–8 upita umjesto 2,5; 18 % brže sa 16 niti |

Podrazumijevano je ostalo 4 bloka po niti, da mjerenja u glavnom izvještaju (sekcije 5, 7 i 14) ostanu uporediva. Promjena je jedna vrijednost: `blocks_per_thread` u `OmpConfig`.

## 9. Ograničenja

- **Jedan računar:** hibridni procesor sa 4 P-jezgra (sa hyper-threadingom) i 8 E-jezgara. Na procesoru sa jednakim jezgrima izvor 5.2 nestaje, pa bi `static` i `guided` bili bliže `dynamic`, osim kod nejednakih listi.
- **Šum između pokretanja** je do 11 %, zbog toga gdje Windows stavi niti. Zato su glavni zaključci iz 3 naizmjenična pokretanja. Serije `komad` i `blokovi` su jedno pokretanje i koriste se samo za efekte koji su višestruki (prevelik komad, broj blokova).
- **Praćenje niti** je jedno dodatno pokretanje po kombinaciji. Jezgro se bilježi na kraju iteracije, pa nit koju Windows u toku iteracije premjesti može biti pogrešno označena kao P ili E.
- **Trošak uzimanja komada** (~0,1 µs) je procjena, ne mjerenje. Zaključak ne zavisi od tačne vrijednosti, jer je iteracija 4–5 redova veličine duža.
- **"GB iz listi"** je izračunat (gornja granica), a ne izmjeren. Stvarni promet iz RAM-a bi izmjerio VTune (memory-access, kao u glavnom izvještaju, sekcija 14.2).
- **Liste u `posao_po_jedinici.py`** se biraju u `float64` (pretraga koristi `float`), pa je na granici moguća rijetka razlika u izboru liste. Na statistiku to ne utiče.

## Kako ponoviti

Iz korijena repoa. Build i testovi (MSYS2 UCRT64 bash):

```bash
bash implementacija/scripts/build-msys2.sh implementacija build/provjera
cd implementacija && ./build/provjera/ann_omp_tests.exe && ./build/provjera/ann_tests.exe
```

Mjerenja (PowerShell, Best performance, punjač, zatvoreni programi u pozadini; ~25 min):

```powershell
powershell -ExecutionPolicy Bypass -File implementacija\scripts\openmp\mjeri.ps1 -Serija komad,blokovi,ponovljeno
python implementacija/scripts/openmp/posao_po_jedinici.py > docs/openmp/rezultati/posao-po-jedinici.txt
python implementacija/scripts/openmp/grafikoni_omp.py
```

Jedno mjerenje ručno, npr. `u8avx2bq` sa 1 blokom po niti i `dynamic`, sa provjerom i praćenjem niti (iz `implementacija/`):

```powershell
.\build\provjera\prs_ann.exe omp-bench data/sift 256 32 1000 5 u8avx2bq 16 dynamic/1 1
```
