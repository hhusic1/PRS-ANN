# Vodič za prezentaciju: OpenMP faza

Pratilac uz [`izvjestaj.md`](izvjestaj.md), koji ima sve brojke i detalje, i uz [`rezultati/tabele.md`](rezultati/tabele.md) (sve tabele). Ovdje su redoslijed izlaganja, šta se pokazuje, šta koja brojka znači i odgovori na vjerovatna pitanja. Vodič za VTune i SIMD fazu: [`../vtune/prezentacija.md`](../vtune/prezentacija.md). Sve nalaze od označenih VTune vrijednosti do OpenMP-a na jednom mjestu ima [`../pregled-nalaza.md`](../pregled-nalaza.md).

Trajanje: 10–12 minuta, plus pitanja.

## Priča u tri rečenice

1. OpenMP je dodan na **sve**: pretragu za svih 15 varijanti, k-means i punjenje listi. Rezultat je **identičan** sekvencijalnom za svaki broj niti (270 provjerenih mjerenja na SIFT1M, k-means bit-identičan).
2. Float pretraga udari u **zid memorije** (~48 GB/s): `avx2x4` dobija samo 2,50× sa 16 niti, a `scalar` skalira 6,46×, ali stiže samo do istog vremena (1,40 s).
3. Više jezgara pomaže tek kad se čita **manje bajtova**: `uint8` i grupisanje upita po listi daju **0,107 s, 85× brže** od sekvencijalnog `scalar`.

Ako asistent upamti samo jedno, neka bude ovo: *ubrzanje od više jezgara ograničava ono što jezgra dijele (memorija), a ne broj jezgara; zato je prvo trebalo smanjiti bajtove, pa tek onda paralelizovati.*

## Redoslijed izlaganja

| # | Korak | Šta pokazuješ | Ključna poruka | Vrijeme |
|---|---|---|---|---|
| 1 | Šta je paralelizovano | izvještaj §2 (tabela) | po upitima, kao FAISS; svaki upit svoj heap, nema zaključavanja u pretrazi | 1 min |
| 2 | Ispravnost | izvještaj §4 | 270/270 identično; k-means bit-identičan jer su SIFT vrijednosti cijeli brojevi pa su `double` sume tačne | 1 min |
| 3 | Procesor | izvještaj §1 (topologija), maske | 4 P-jezgra sa HT + 8 E-jezgara; niti se dodaju P → E → HT, pa kriva ima tri dijela | 1 min |
| 4 | Skaliranje | grafikoni 01 i 02 | P-jezgra skoro idealno (`scalar` 3,88× sa 4); `avx2x4` staje na 2,5×; E-jezgra dodaju manje | 2 min |
| 5 | Zašto: memorija | grafikon 03 | `avx2x4` sa jednom niti već troši propusnost jednog jezgra (19,3 GB/s; čisto čitanje 18,4–19,8); svi float staju na ~48 GB/s; grupisani `uint8` "čitaju" 157 GB/s jer listu uzimaju iz keša | 2 min |
| 6 | Sve varijante | grafikon 04 | svih 10 float varijanti pri 16 niti ~720 QPS: SIMD na više jezgara ne pomaže kad je zid memorija | 1 min |
| 7 | Raspoređivanje | grafikon 05 | `dynamic` najbolje; po listama `static` 37–41 % sporiji (nejednak posao po listi) | 1 min |
| 8 | Hibridni procesor | grafikon 06 | 8 E = 4 P za skalarni kod, ali samo pola za AVX2; HT pomaže kodu koji čeka unutar jezgra | 1 min |
| 9 | Zaključak | izvještaj §16 | memorija, pa manje bajtova, pa paralelizacija; hibridni procesor mijenja Amdahla i raspoređivanje | 1 min |
| (po potrebi) | Slabo skaliranje | grafikon 07 | efikasnost slabog ≈ jakog (0,36 naspram 0,40): granica je hardver, ne serijski kod | 0,5 min |
| (po potrebi) | Recall i brzina | grafikon 08 | recall isti za sve varijante; `nprobe` 32 = 0,998 recall uz 9 792 QPS | 0,5 min |
| (po potrebi) | nlist | grafikon 09 | `avx2x4` ubrzava tačno koliko manje čita (dokaz ograničenja memorijom); imbalance raste | 1 min |
| (po potrebi) | k-means i lažno dijeljenje | grafikoni 10 i 11 | 6,55×; prvo E-jezgro usporava uz `static`; lažnog dijeljenja nema jer je posao po upisu 16,7 µs; `avx2x4` k-means 1,02 s, isti recall | 1,5 min |
| (po potrebi) | VTune | grafikon 12, izvještaj §14 | niti rade (13,4–14,8 od 16); `avx2x4` sve iz RAM-a, Retiring 9 %; `liste` 7–9 % iz RAM-a, Retiring 76 %: memorija riješena, ostalo računanje | 1,5 min |

Grafikoni su u [`slike/`](slike/) i ugrađeni u izvještaj. Najlakše je prezentovati direktno iz izvještaja na GitHubu (PR → *Files changed* → `docs/openmp/izvjestaj.md` → *View file*).

### Šta reći na svakom koraku

**1. Šta je paralelizovano.** "Upiti su nezavisni, pa svaka nit uzme upit i pretraži ga do kraja, kao u FAISS-u. Za `uint8` sa grupisanjem po listi postoje dvije strategije: niti dijele blokove upita, ili niti dijele liste pa se na kraju spoje heapovi. k-means ima lokalne sume po niti, a punjenje listi paralelno broji i puni na ista mjesta kao sekvencijalno."

**2. Ispravnost.** "Svako mjerenje sa provjerom upoređuje svih 1000 upita, ID po ID i udaljenost po udaljenost. Moguće je zato što top-k ima strogi poredak, udaljenost pa manji ID. Kod k-meansa sume su u `double`, a SIFT vrijednosti su cijeli brojevi 0–255, pa je zbir tačan bez obzira na redoslijed: centroidi su bit-identični."

**3. Procesor.** "i5-12500H ima 4 jaka jezgra sa po dvije niti i 8 slabijih E-jezgara. Da kriva bude ponovljiva, za n niti proces dobija tačno n logičkih jezgara: prvo po jedno na svakom P-jezgru, pa E-jezgra, pa druga nit P-jezgara. Bez toga Windows sam bira, pa sa 4 niti dobijemo 2,4× umjesto 3,9×."

**4. Skaliranje (grafikon 01).** "Na P-jezgrima `scalar` je skoro idealan, efikasnost 0,97. `avx2x4` je najbrži na jednoj niti, ali sa 16 niti dobija samo 2,5×. Od pete niti krive se lome, jer E-jezgro vrijedi otprilike pola P-jezgra."

**5. Memorija (grafikon 03).** "Ovo je ključni grafikon. Isprekidana linija je koliko platforma može čitati. `avx2x4` je na njoj već sa jednom niti, pa nema kud rasti. `scalar` raste dok ne stigne do iste linije. Grupisane `uint8` verzije su daleko iznad nje: listu pročitaju iz RAM-a jednom, a koriste je za više upita iz keša."

**7. Raspoređivanje (grafikon 05).** "Po upitima je svejedno, jer se 32 liste po upitu uprosječe. Kad niti dijele liste, posao po listi je veličina puta broj upita koji je traže, a popularne liste su i veće i češće tražene. `static` tu gubi 40 %."

**8. Hibridni procesor (grafikon 06).** "Za skalarni kod 8 E-jezgara vrijedi koliko 4 P-jezgra. Za AVX2 samo pola toga, jer E-jezgro radi 256-bitne instrukcije u dvije polovine. Hyper-threading daje +12–18 % kodu koji čeka unutar jezgra, a ništa memorijski ograničenom `avx2x4`."

## Šta znači koja brojka

| Brojka | Značenje | Zamka |
|---|---|---|
| **S(n) = T(1)/T(n)** | ubrzanje sa n niti; T(1) je jedna nit na P-jezgru | u serijama sa punom maskom (`varijante`, `nprobe`, `nlist`) T(1) može biti na E-jezgru, pa je S veći |
| **E(n) = S/n** | efikasnost, 1 = idealno | na hibridnom procesoru pada i bez serijskog dijela, jer su jezgra različite snage |
| **Karp–Flatt e** | eksperimentalni serijski dio iz izmjerenog S | važi za jezgra iste snage; od n = 5 raste zbog E-jezgara, ne zbog koda |
| **Amdahl f, 1/f** | serijski dio iz n = 2–4 (samo P-jezgra) i granica ubrzanja | kod `avx2x4` f = 0,23 nije serijski kod, nego dijeljena memorija |
| **GB/s pretrage** | skenirani bajtovi / vrijeme (logički protok) | iznad `mem-bench` znači da dio dolazi iz keša, ne da je RAM brži; stvarni RAM promet je izmjeren VTune-om (§14.2) |
| **`mem-bench`** | čisto čitanje bafera od 1 GB: 18,4–19,8 GB/s jedno jezgro, ~45 GB/s sva | jedan tok čitanja po niti; VTune mjeri maksimum platforme na 46–47 GB/s |
| **iz DRAM-a %** (VTune) | DRAM promet (brojači memorijskog kontrolera) / logički protok, isto snimanje | iznad 100 % = sve iz RAM-a plus ostali promet; pod VTune-om program radi sporije, pa se porede samo omjeri |
| **Retiring / Memory Bound** (VTune) | % slotova jezgra sa korisnim poslom / koji čekaju memoriju | visok Retiring je dobar znak (zastavica savjetuje manje instrukcija), visok Memory Bound znači zid |
| **maska (npr. 55, FF55)** | koja logička jezgra proces smije koristiti (heks, bit = jezgro) | 55 = jezgra 0, 2, 4, 6 = po jedno na svakom P-jezgru |
| **imbalance** | nlist · Σ\|Lᵢ\|² / N²; 1 = sve liste jednake | 1,095 za 256 listi, 1,397 za 4096 |
| **identično** | broj upita (od 1000) sa istim ID-evima i udaljenostima kao sekvencijalno | u slabom skaliranju se ne provjerava (drugi broj upita) |

### Zamke koje asistent može pitati

- **"Zašto je `scalar` skalirao bolje od `avx2x4`? Znači li to da je SIMD loš?"** Ne. `avx2x4` je brži na jednoj niti upravo zato što već tada troši svu propusnost jednog jezgra. `scalar` ima više prostora za rast, ali pri 16 niti oba traju jednako (1,40 s naspram 1,39 s). Ubrzanje je relativno, a vrijeme je ono što se računa.
- **"Zašto ubrzanje nije 16×?"** 16 logičkih jezgara nije 16 jezgara: 4 su druga nit istog P-jezgra, a 8 su E-jezgra (~0,5 P za skalarni kod). U "P-ekvivalentima" mašina ima otprilike 4 + 8 · 0,5 = 8, plus malo od HT (procjena). `scalar` stiže do 6,46×, jer pri 16 niti dođe i do zida memorije (47,8 GB/s); ostale varijante još ranije.
- **"Kako znaš da je rezultat isti?"** `omp-bench` sa provjerom poredi sa sekvencijalnom referencom svaki upit. 270 od 270 mjerenja identično.
- **"Zašto nema lažnog dijeljenja?"** Napravljena je i namjerno loša verzija. Jedan upis brojača dolazi na 16,7 µs računanja, a prebacivanje keš linije košta reda 100 ns, ispod 1 %.
- **"VTune kaže da je iskorištenost 40 %. Zašto?"** Sažetak računa cijelo snimanje, sa učitavanjem koje radi jedna nit, i dijeli sa svih 16 logičkih CPU-a i kad je maska 8 niti. U prozoru same pretrage radi 7,65 od 8 niti (96 %), sekcija 14.1.
- **"Da li su float varijante iznad `mem-bench` zbog L3?"** Ne. VTune pokazuje da `avx2x4` sve čita iz RAM-a (109–115 % logičkog). `mem-bench` jednostavno ne dostiže maksimum platforme (46–47 GB/s), sekcija 14.2.
- **"Zašto `static` uopšte postoji ako je `dynamic` bolji?"** Za jednak posao `static` nema troška dijeljenja. Ovdje posao nije jednak (liste, E-jezgra), pa `dynamic` pobjeđuje.

## Gdje su svi rezultati

| Šta | Gdje |
|---|---|
| Izvještaj | [`izvjestaj.md`](izvjestaj.md) |
| Sve tabele (a–l) | [`rezultati/tabele.md`](rezultati/tabele.md) |
| Sirovi rezultati serija (jedan red po mjerenju, sa zaglavljem: datum, napajanje, pozadina) | [`rezultati/`](rezultati/) `<serija>.txt` |
| Topologija i maske | [`rezultati/topologija.txt`](rezultati/topologija.txt), [`rezultati/maske.txt`](rezultati/maske.txt) |
| Grafikoni | [`slike/`](slike/) 01–11 |
| VTune CSV-ovi | [`rezultati/vtune/`](rezultati/vtune/) `<varijanta>-omp<niti>/` |
| VTune sirovi rezultati (GUI) | `%LOCALAPPDATA%\prs-vtune\<varijanta>-omp<niti>-<analiza>` |
| Skripte | `implementacija/scripts/openmp/` (`topologija.ps1`, `mjeri.ps1`, `vtune.ps1`, `vtune_pretraga.py`, `tabela_omp.py`, `grafikoni_omp.py`) |
| Kod | `implementacija/src/omp/`, testovi `implementacija/tests/test_omp.cpp` |

## Ako bude demonstracija uživo

Iz `implementacija/` u PowerShellu (program iz `build/provjera`), oko 10 s:

```powershell
cmd /c start /b /wait /affinity FFFF build\provjera\prs_ann.exe omp-bench data/sift 256 32 1000 3 u8avx2bq-liste 1,16 dynamic 1
```

Pokazati: vrijeme sa 1 i 16 niti, QPS, recall 0,9975 i `identicno 1000 / 1000` u oba reda. Brža varijanta na SIFT10K (100 upita): `... omp-bench data/siftsmall 64 32 100 3 u8avx2bq-liste 1,16 dynamic 1`.

## Prije prezentacije

- Režim napajanja Best performance, punjač, zatvoreni zahtjevni programi.
- Otvoriti izvještaj i grafikone 01, 03 i 05 u pregledniku.
- Ako asistent može tražiti VTune: otvoriti VTune projekat i provjeriti da se `*-omp16-threading` rezultati otvaraju.
