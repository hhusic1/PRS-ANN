# Vodič za prezentaciju: raspoređivanje i FAISS

Ovaj vodič prati zadnja dva PR-a:

- **#9, raspoređivanje:** [`openmp/raspored.md`](openmp/raspored.md);
- **#10, poređenje sa FAISS-om:** [`faiss/izvjestaj.md`](faiss/izvjestaj.md).

Ostatak projekta je već prezentovan ([`pregled-nalaza.md`](pregled-nalaza.md)). Ovdje su redoslijed izlaganja, šta se pokazuje, šta reći, moguća pitanja i kako pokrenuti kod ako asistent to traži.

Trajanje je oko 10 minuta (5 + 5), plus pitanja. Sve se pokazuje na GitHubu: grafikoni su ugrađeni u izvještaje.

## Prije prezentacije

- Na GitHubu otvoriti ovaj vodič, [`openmp/raspored.md`](openmp/raspored.md) i [`faiss/izvjestaj.md`](faiss/izvjestaj.md).
- Ako asistent može tražiti pokretanje koda, uraditi korake iz sekcije [Ako traži da pokrenemo kod](#ako-traži-da-pokrenemo-kod) dan ranije. Build i Python okruženje traju.
- Laptop: režim Best performance, na punjaču, zatvorene igre i drugi zahtjevni programi. Jedan program u pozadini je ranije usporio mjerenje za ~20 %.

---

# Dio 1: Raspoređivanje (PR #9), ~5 min

## Pazi na riječi: to su dva odvojena nalaza

| pojam | šta je | nalaz |
|---|---|---|
| **`dynamic`, komad 1** | raspored: nit uzima jednu po jednu iteraciju iz zajedničkog brojača | najbrži raspored u svih 6 slučajeva (3 varijante × 8 i 16 niti) |
| **1 blok upita po niti** | koliko blokova pravi `u8avx2bq`: blokova = 1 × broj niti (podrazumijevano 4 × niti) | 18 % brže od 4 bloka po niti sa 16 niti, 9 % sa 8 |

- **Zajedno** (`dynamic/1` u komandi) to je najbrža postavka za `u8avx2bq`: 0,120 s sa 16 niti. To je skoro koliko i najbrža varijanta, `u8avx2bq-liste` (0,118 s).
- **Sa 1 blokom po niti raspored skoro ne igra ulogu:** `static` 0,122 s, `dynamic` 0,120 s, `guided` 0,128 s. Svaka nit dobije tačno jedan blok, pa nema šta da se izravna.
- **Kad asistent pita "zašto `dynamic` sa jednim blokom"**, odgovor ima dva dijela:
  - `dynamic` je najbolji raspored, jer brže niti same uzmu više posla;
  - 1 blok je najbolji broj blokova, jer se liste čitaju 3× manje.

## Priča u tri rečenice

1. `dynamic` sa komadom 1 je najbrži. Nit uzme novu iteraciju tek kad završi prethodnu, pa brže niti same uzmu više posla. Uzimanje iteracije košta manje od 0,01 % vremena.
2. `static` ne vidi da liste nisu jednake (najteža ima 2,5× posla prosječne) ni da su E-jezgra sporija. `guided` u prvom krugu podijeli 66 % posla u velike komade, pa E-nit sa velikim komadom završi zadnja.
3. Kod blokova upita važnije je koliko se čita nego kako se posao dijeli. Sa 1 blokom po niti jednu učitanu listu koristi 8 upita, pa se iz listi čita 2,0 GB umjesto 6,5 GB.

## Redoslijed

| # | korak | šta pokazuješ | ključna poruka | vrijeme |
|---|---|---|---|---|
| 1 | Pitanje i postavka | [`raspored.md`](openmp/raspored.md), sekcije 1 i 2 (tabele) | jedna iteracija je upit, lista ili blok upita; kako rade `static`, `dynamic` i `guided` | 1 min |
| 2 | Rezultat | grafikon [14](openmp/slike/14-komad.svg), tabela u sekciji 4.1 | `dynamic` najbrži svuda; `guided` +1–6 %, `static` +2–14 %; medijan 3 pokretanja | 1 min |
| 3 | Zašto: dva izvora neravnoteže | sekcija 5 (dvije tabele) | liste se razlikuju do 2,5×; kod `-liste` je P-nit ~1,7× brža od E-niti | 1 min |
| 4 | Šta radi svaka nit | grafikon [16](openmp/slike/16-niti.svg), tabela čekanja u sekciji 6 | niti čekaju: `static` 16–21 %, `guided` 9–10 % (zadnja je E-nit sa 13–15 listi), `dynamic` 3–4 % | 1 min |
| 5 | Broj blokova | grafikon [15](openmp/slike/15-blokovi.svg), tabela u sekciji 7 | 1 blok po niti: 2,0 GB, 0,116–0,132 s; 64 bloka: 16,7 GB, ~0,29 s; razlika među blokovima je veća nego među rasporedima | 1 min |
| (po potrebi) | Prevelik komad | tabela u sekciji 4.2 | `dynamic:64` kod `u8avx2bq` = 1 komad, pa jedna nit radi sve: 0,73 s, sporije od sekvencijalnog (0,57 s) | 0,5 min |
| (po potrebi) | Preporuka | tabela u sekciji 8 | `dynamic` sa komadom 1 svuda; 1–2 bloka po niti za `u8avx2bq` | 0,5 min |

## Šta reći na svakom koraku

**1. Postavka.** "Pretraga ima jednu paralelnu petlju sa `schedule(runtime)`, pa raspored biramo pri pokretanju, bez novog kompajliranja. Iteracija je kod `u8avx2b` jedan upit (1000 iteracija), kod `-liste` jedna lista (256), a kod `u8avx2bq` blok upita. `static` podijeli unaprijed na jednake dijelove. `dynamic` daje iteraciju po iteraciju onome ko je slobodan. `guided` daje komad *preostalo / niti*, dakle prvo velike pa sve manje."

**2. Rezultat.** "Mjereno 3 puta naizmjenično, jer ista kombinacija varira do 11 % zbog toga gdje Windows stavi niti. `dynamic` je najbrži u svih 6 slučajeva. Najveća razlika je kod `-liste` sa 16 niti: `static` +10,5 %, `static:1` +14 %."

**3. Dva izvora neravnoteže.** "Petlja traje koliko i nit koja zadnja završi. Iteracije nisu jednake: upit pregleda 32 liste, pa se razlike uprosječe (najviše 1,17× prosjeka), dok lista nosi *veličina × broj upita koji je traže*, pa ide do 2,5×. Niti nisu jednako brze: kod `-liste`, koja računa, P-nit je ~1,7× brža od E-niti. Kod `u8avx2b` sve niti čekaju isti RAM, pa je razlika samo ~1,1×."

**4. Praćenje niti.** "Svaka nit bilježi koliko je iteracija uzela, na kojem jezgru i kad je završila. Grafikon pokazuje sljedeće:
- sa `static` svaka nit dobije 16 listi, a E-niti završe 20–30 ms kasnije;
- sa `dynamic` P-niti same uzmu 19–23 liste, a E-niti 8–16;
- sa `guided` su prvi komadi 16, 15, 15, 14 … listi; kad takav komad uzme E-nit, ona završi zadnja. Tako je bilo u sva 3 pokretanja."

**5. Blokovi.** "U bloku se lista učita jednom za sve upite bloka. Veći blok znači da jednu učitanu listu koristi više upita: sa 1 blokom po niti 8, sa 64 samo 1. Zato 1 blok čita 2,0 GB, a 64 blokova 16,7 GB, i to se vidi u vremenu. Sa 1 blokom niti čekaju 13–19 %, jer svaka ima tačno jedan blok, ali je ušteda na čitanju veća od tog gubitka."

---

# Dio 2: FAISS (PR #10), ~5 min

## Priča u tri rečenice

1. Sa našim listama FAISS daje isti recall (0,9975) i pregleda isti broj vektora, pa poredimo samo brzinu pretrage.
2. Za float smo sa 1 niti 1,17× brži, jer je FAISS za Windows build bez AVX2. Sa 16 niti smo isti, jer obje verzije čitaju onoliko koliko memorija daje (~43 GB/s).
3. Naša prednost do 11,8× dolazi od formata (`uint8`, 4× manje bajtova) i redoslijeda (lista se čita jednom za sve upite), a ne od bolje jezgre.

## Redoslijed

| # | korak | šta pokazuješ | ključna poruka | vrijeme |
|---|---|---|---|---|
| 1 | Zašto tek sada i šta poredimo | [`faiss/izvjestaj.md`](faiss/izvjestaj.md), sekcija 1 (tabela "Šta je mjereno") | faza 4 po planu; glavno poređenje je `faiss-nasi`, FAISS sa našim listama | 1 min |
| 2 | Ispravnost | sekcija 3 (tabela) | isti recall i isti broj pregledanih vektora za svaki `nprobe` | 0,5 min |
| 3 | Kakav je FAISS na Windowsu | sekcija 2 (tabela) | generički build: SSE, bez FMA, 12 instrukcija na 16 dimenzija (naš `avx2x4` 4) | 1 min |
| 4 | Glavni rezultat | grafikoni [07](faiss/slike/07-isti-uslovi.svg) i [04](faiss/slike/04-omjer.svg), tabela u sekciji 4 | 1 nit: 1,17×; 16 niti: isto; `u8avx2b` 4,4×; `u8avx2bq-liste` 11,8× | 1,5 min |
| 5 | Propusnost | grafikon [05](faiss/slike/05-propusnost.svg) | jedno jezgro: FAISS 82–84 % propusnosti, naš 91–95 %; 16 niti: oba na zidu | 0,5 min |
| 6 | Izgradnja indeksa | grafikon [06](faiss/slike/06-izgradnja.svg) | FAISS k-means 2× brži na 1 niti (BLAS); sa 16 niti naš brži (1,02 s naspram 1,41 s) | 0,5 min |
| (po potrebi) | FAISS `uint8` (SQ8) | sekcija 8 | skalarna petlja, sporija i od FAISS floata; naš `u8avx2b` 5,9–6,7× brži | 0,5 min |
| (po potrebi) | `nprobe` | grafikon [02](faiss/slike/02-recall-qps.svg) | prednost `-liste` raste sa `nprobe` (5,3× → 15,6×), jer više upita dijeli listu | 0,5 min |

## Šta reći na svakom koraku

**1. Šta poredimo.** "Poređenje sa FAISS-om je po planu bila faza 4. Mjerimo tri FAISS indeksa:
- `faiss-nasi`: FAISS `IndexIVFFlat` sa našim centroidima i listama. To je glavno poređenje, jer su liste iste, pa se razlikuje samo pretraga;
- `faiss`: FAISS sam uči k-means;
- `faiss-sq8`: FAISS-ov `uint8` indeks.
Uslovi su kao kod nas: `nprobe` 32, 1000 upita, iste maske jezgara."

**2. Ispravnost.** "Recall je isti do četvrte decimale, a broj pregledanih vektora isti do jednog vektora. Dakle FAISS bira iste liste i nalazi iste susjede."

**3. FAISS na Windowsu.** "Zvanični paket za Windows je generički build: u `faiss.dll` nema nijedne FMA instrukcije. L2 udaljenost je SSE sa dva akumulatora. Na Linuxu isti paket bira AVX2 ili AVX-512 pri pokretanju. Poređenje zato važi za FAISS kakav se dobije na Windowsu."

**4. Glavni rezultat.** "Isti program je u roku od nekoliko minuta varirao do 40 %. Zato smo FAISS i naš kod mjerili naizmjenično, u 3 kruga, i omjeri su iz tog mjerenja:
- 1 nit: FAISS-ova petlja ima 3× više instrukcija po bajtu, pa jedno jezgro iskoristi 82–84 % propusnosti memorije, a naš `avx2x4` 91–95 %. Omjer 95 / 82 = 1,16 je skoro tačno izmjerenih 1,17×;
- 16 niti: obje verzije čitaju 42–44 GB/s, koliko memorija daje, pa brža jezgra ne pomaže;
- `uint8` čita 4× manje bajtova;
- `-liste` čita svaku listu jednom za ~125 upita, a FAISS obrađuje upit po upit."

**5. Veza sa Dijelom 1.** "FAISS dijeli upite statički, na jednake dijelove po niti, kao naš `static`. Kod floata to ne smeta, jer svi čekaju memoriju. Kod FAISS SQ8, koji je računski ograničen, 4 E-jezgra dodaju samo 12 %, jer dobiju isto posla kao P-jezgra."

**6. Izgradnja.** "Za dodjelu tačaka centroidima FAISS koristi množenje matrica u OpenBLAS-u, koji ima AVX2 i u ovom buildu: 59 GFLOP/s naspram naših 27. Zato je na 1 niti 2× brži. Sa 16 niti FAISS pravi ~625 odvojenih BLAS poziva i upisuje matricu udaljenosti u memoriju, pa je naš k-means brži. To je procjena iz FAISS koda, nije profilisano."

---

# Pitanja koja asistent može postaviti

| pitanje | odgovor |
|---|---|
| Zašto ne `guided`, kad ima manje režije? | Režija `dynamic` je ispod 0,01 %: iteracija traje 5–7 ms, a uzimanje iteracije desetine do stotine nanosekundi (procjena). `guided` gubi ~6 % na čekanju, jer E-jezgro dobije velik početni komad. |
| Kad bi `guided` bio bolji? | Kad bi iteracija trajala mikrosekunde, pa bi uzimanje 1000 komada bio mjerljiv trošak. |
| Zašto `static` nekad radi dobro? | Kod `u8avx2b` su upiti skoro jednaki (najviše 1,17× prosjeka), a P- i E-niti skoro iste brzine, jer čekaju RAM. Zato gubi samo 2–7 %. |
| Zašto je podrazumijevano 4 bloka, ako je 1 brže? | Da ranija mjerenja (OpenMP izvještaj, sekcije 5, 7 i 14) ostanu uporediva. Promjena je jedna vrijednost: `blocks_per_thread` u `OmpConfig`. |
| Kako znate da je rezultat tačan sa novim rasporedima? | Svaki novi komad i broj blokova je poređen sa sekvencijalnom referencom: 72 mjerenja, sva identična. Uz to postoji 47 testova (10 novih). |
| Zašto 3 pokretanja? | Ista kombinacija varira do 11 % između pokretanja, jer Windows svaki put drugačije rasporedi niti po jezgrima. |
| Da li je poređenje sa FAISS-om pošteno? | Za FAISS kakav se dobije na Windowsu jeste: iste liste, isti recall, isti broj pregledanih vektora i naizmjenično mjerenje. Nije poređenje sa FAISS-om na Linuxu sa AVX2. |
| Zašto ste brži od biblioteke? | Za float sa 16 niti nismo, jer je granica memorija. Brži smo jer čitamo manje bajtova (`uint8`) i listu čitamo jednom za sve upite koji je traže. |
| Zašto FAISS nije linkovan u C++? | Namjerno: poziva se iz Pythona, a jedan `index.search` za 1000 upita je jedan poziv u C++. Režija poziva je reda mikrosekundi, prema 0,05–33 s pretrage. |
| Šta bi bilo na Linuxu? | FAISS bi bio brži na 1 niti i u SQ8. Sa 16 niti bi float očekivano ostao na istom zidu memorije. Nije mjereno. |

---

# Ako traži da pokrenemo kod

## Jednom, prije prezentacije (~20 min)

1. **Najnoviji kod.** U PowerShellu, iz korijena repoa:
   ```powershell
   git switch main
   ```
   ```powershell
   git pull
   ```
2. **Build.** Obavezno ponovo: stari program ne razumije `dynamic/1` i nema praćenje niti. U MSYS2 UCRT64 ili Git Bashu, iz korijena repoa:
   ```bash
   bash implementacija/scripts/build-msys2.sh implementacija build/provjera
   ```
3. **Testovi.** Iz `implementacija/`; na kraju treba pisati `SVI TESTOVI PROSLI`:
   ```powershell
   .\build\provjera\ann_omp_tests.exe
   ```
4. **Podaci.** SIFT1M mora biti u `implementacija/data/sift/` (nije na GitHubu). Arhiva je `sift.tar.gz` sa corpus-texmex.irisa.fr; uputstvo je u [`implementacija/README.md`](../implementacija/README.md), sekcija 4. Indeks `sift_ivf_nlist256_seed20261107.bin` program napravi sam pri prvom pokretanju (~1 min) ako ga nema.
5. **Python sa FAISS-om** (samo za FAISS demo). Okruženje mora biti van repoa, jer `pip` ne radi kad je putanja do repoa duža od 260 znakova:
   ```powershell
   py -3.12 -m venv C:\venv\prs-ann
   ```
   ```powershell
   C:\venv\prs-ann\Scripts\python.exe -m pip install numpy faiss-cpu
   ```

## Demo: raspoređivanje

Iz `implementacija/` u PowerShellu. Svaka komanda traje ~25 s: učitavanje SIFT1M, sekvencijalna referenca za provjeru i 5 mjerenja.

```powershell
.\build\provjera\prs_ann.exe omp-bench data/sift 256 32 1000 5 u8avx2bq-liste 16 dynamic 1
```
```powershell
.\build\provjera\prs_ann.exe omp-bench data/sift 256 32 1000 5 u8avx2bq-liste 16 guided 1
```
```powershell
.\build\provjera\prs_ann.exe omp-bench data/sift 256 32 1000 5 u8avx2bq 16 dynamic 1
```
```powershell
.\build\provjera\prs_ann.exe omp-bench data/sift 256 32 1000 5 u8avx2bq 16 dynamic/1 1
```

- **Format rasporeda:** `ime[:komad][/blokova_po_niti]`, npr. `guided:4` ili `static/1`. Zadnji argument `1` uključuje provjeru sa sekvencijalnom referencom.
- **Šta pokazati u ispisu:**
  - red `niti = 16 (…)`: medijan vremena, Recall@10 0,9975 i `identicno 1000 / 1000`;
  - red `pracenje niti`: najkasnija nit, prosjek, koliko niti čekaju i koliko ih je bez posla;
  - redovi `NIT:` su to isto po niti: broj iteracija, koliko ih je urađeno na E-jezgru i kad je nit završila.
- **Brojke uživo mogu biti i do 30 % sporije nego u izvještaju**, zavisno od napajanja, režima i programa u pozadini. Zato porediti dvije komande pokrenute jednu za drugom, a ne komandu sa izvještajem.

## Demo: FAISS

Iz korijena repoa, ~30 s. Pokreće 16 niti, `nprobe` 32 i jedno ponavljanje, za sva tri FAISS indeksa, i ne upisuje ništa u fajlove sa rezultatima:

```powershell
C:\venv\prs-ann\Scripts\python.exe implementacija\scripts\faiss\faiss_mjeri.py --brzo
```

Ispis ima red po indeksu, npr. `FAISS|FFFF|P+E+HT|faiss-nasi,sift,256,32,1000,1,16,1.531849,1.531849,652.8,130769,0.9975,…,43.708`. Iza `16` (broj niti) redom dolaze:

- medijan i minimum vremena u sekundama (1,53 s);
- QPS (653);
- pregledani vektori po upitu (130 769, isto kao kod nas);
- recall@10 (0,9975, isto kao kod nas);
- na kraju GB/s (43,7, zid memorije).

Za poređenje odmah poslije pokrenuti naš float i najbržu varijantu (iz `implementacija/`, bez provjere):

```powershell
.\build\provjera\prs_ann.exe omp-bench data/sift 256 32 1000 5 avx2x4 16 dynamic
```
```powershell
.\build\provjera\prs_ann.exe omp-bench data/sift 256 32 1000 5 u8avx2bq-liste 16 dynamic
```

## Ako nešto ne radi

| poruka | šta uraditi |
|---|---|
| `neispravan raspored 'dynamic/1'` ili `nepoznato rasporedjivanje` | stari build: ponoviti korak 2 |
| `indeks … ne odgovara nlist-u ili bazi` | obrisati `data/sift/sift_ivf_nlist256_seed20261107.bin`; program ga napravi ponovo |
| `pip`: `No such file or directory` uz "Long Path" | okruženje van repoa, kao u koraku 5 |
| vremena dosta sporija nego inače | nešto radi u pozadini, laptop nije na punjaču ili nije u Best performance |

---

# Gdje je šta

| šta | gdje |
|---|---|
| Raspoređivanje, cijeli izvještaj | [`openmp/raspored.md`](openmp/raspored.md) |
| Raspoređivanje, sirovi rezultati | [`openmp/rezultati/ponovljeno.txt`](openmp/rezultati/ponovljeno.txt), [`komad.txt`](openmp/rezultati/komad.txt), [`blokovi.txt`](openmp/rezultati/blokovi.txt), [`posao-po-jedinici.txt`](openmp/rezultati/posao-po-jedinici.txt) |
| Raspoređivanje, kod | [`omp_config.cpp`](../implementacija/src/omp/omp_config.cpp) (`parse_omp_spec`), [`ivf_u8_omp.cpp`](../implementacija/src/omp/ivf_u8_omp.cpp) (petlje i praćenje niti) |
| FAISS, cijeli izvještaj | [`faiss/izvjestaj.md`](faiss/izvjestaj.md) |
| FAISS, sve tabele | [`faiss/rezultati/tabele.md`](faiss/rezultati/tabele.md) |
| FAISS, skripte | [`faiss_mjeri.py`](../implementacija/scripts/faiss/faiss_mjeri.py), [`grafikoni_faiss.py`](../implementacija/scripts/faiss/grafikoni_faiss.py) |
