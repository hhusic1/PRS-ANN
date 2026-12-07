# Vodič za prezentaciju: VTune analiza i SIMD faza

Pratilac uz [`izvjestaj.md`](izvjestaj.md), koji ima sve brojke i detalje. Ovdje je redoslijed izlaganja, šta se na kojem koraku pokazuje, šta koja brojka znači i odgovori na vjerovatna pitanja.

Trajanje: 10–12 minuta, plus pitanja.

**Nastavak, OpenMP faza:** poseban vodič [`../openmp/prezentacija.md`](../openmp/prezentacija.md) (skaliranje na 16 niti, zid memorije, hibridni procesor). Prirodan redoslijed je ovaj vodič pa OpenMP: zaključak ove faze ("sljedeći korak: više jezgara, manje bajtova") je polazna tačka sljedeće.

## Priča u tri rečenice

1. Izmjerili smo gdje pretraga troši vrijeme. VTune je pokazao da **ne čekamo na memoriju**, nego na **lanac zavisnih sabiranja** i **skalarni kod**.
2. SIMD verzija (AVX2 + FMA, 4 akumulatora) je **2,39× brža** na SIFT1M i **6× brža** kad su podaci u kešu, uz identične rezultate.
3. Nakon toga usko grlo postaje **propusnost memorije jednog jezgra** (~13,6 GB/s), što je argument za sljedeću, OpenMP fazu.

Ako asistent upamti samo jedno, neka bude ovo: *mjerenje je pokazalo šta da optimizujemo, a mjerenje poslije pokazalo je da je problem riješen i šta je sljedeći problem.*

## Redoslijed izlaganja

| # | Korak | Šta pokazuješ | Ključna poruka | Vrijeme |
|---|---|---|---|---|
| 1 | Pitanje i postavka | izvještaj §1 (tabela postavke) | po upitu se skenira 64 MB, više od L3 keša (18 MB), pa vidimo stvarno ponašanje memorije | 1 min |
| 2 | Gdje je vrijeme | snimak 03 (Hotspots) | 93 % vremena je u jednoj funkciji, `l2_scalar`: nju optimizujemo | 1 min |
| 3 | Zašto je spora | snimak 04, grafikon 10 (gornja traka), asembler iz §3 | ne čekamo memoriju (Memory Bound 6 %); sav posao je skalaran (FP Vector 0 %); 2 takta po elementu = kašnjenje jednog sabiranja | 2 min |
| 4 | Potvrda | snimak 05 (Memory Access) | i druga analiza kaže isto: Memory Bound 7 %, DRAM 5 % | 0,5 min |
| 5 | Šta smo probali | izvještaj §4 (tabela varijanti) | šest varijanti, svaka mijenja jednu stvar, pa vidimo šta koliko donosi | 1,5 min |
| 6 | Rezultat | snimci 01 i 02, grafikon 09 | 2,39× iz RAM-a, 6,06× iz keša; rezultat identičan za svih 1000 upita | 1,5 min |
| 7 | VTune poslije | snimak 07 (06 i 08 po potrebi), grafikon 10 (donja traka) | SIMD radi (FP Vector 38 %); sada čekamo memoriju (Memory Bound 42 %, DRAM 44 %) | 1,5 min |
| 8 | Novo usko grlo | grafikon 11 | iz RAM-a jedno jezgro ne povuče više od ~13,6 GB/s, iz keša ista funkcija čita 35 GB/s | 1 min |
| 9 | Zaključak | izvještaj §9 | sljedeći korak: više jezgara (OpenMP), manje bajtova (`uint8`), grupisanje upita | 1 min |
| (po potrebi) | Režim napajanja | grafikon 12 | uz Energy Saver je sve ~1,3× sporije, ali ubrzanje i poredak ostaju isti | 0,5 min |
| (po potrebi) | Zastavice kroz verzije, blok-jezgro i grupisanje upita | izvještaj §8b, grafikoni 15–17 | broj zastavica nije mjera, važna je vrsta: memorijske su nestale, ostala je "zauzetost" (portovi 0/1); 0,49 s = 19,4× od `scalar` | 2 min |
| (po potrebi) | Označene vrijednosti i `uint8` | izvještaj §8a, grafikon 14 | svaka zastavica ima tačan uzrok; memoriju rješava `uint8` (2,45× brže od `avx2x4`) | 2 min |
| (po potrebi) | Razmotavanje 8 i 16 | grafikon 13, izvještaj §7 | 8 akumulatora najbolje (u kešu 6,40×), iz RAM-a samo +4 %; 16 sporije jer akumulator ne stane u registre | 1 min |

Snimci su u [`slike/`](slike/) i već su ugrađeni u izvještaj (§11), a grafikoni u §5–§8. Grafikon 12 pokazati ako asistent pita za uslove mjerenja, ili odmah poslije koraka 6. Najlakše je prezentovati direktno iz izvještaja na GitHubu: otvoriti PR, pa *Files changed*, pa `docs/vtune/izvjestaj.md`, pa *View file*.

### Šta reći na svakom koraku

**1. Postavka.** "Mjerimo samo pretragu: 1000 upita na milion SIFT vektora, `nprobe` 32. Po upitu se pregleda 13 % baze, oko 64 MB, a to je više nego što staje u keš. Proces je vezan za jedno P-jezgro, jer je E-jezgro 2,3× sporije. Indeks je napravljen jednom i sačuvan, pa sve varijante rade na istom indeksu. Mjereno je uz Windows Energy Saver; kontrolno mjerenje u režimu Best performance je u izvještaju i potvrđuje iste zaključke."

**2. Hotspots (snimak 03).** "Prvo pitanje je gdje je vrijeme. Odgovor je jasan: 93 % je u funkciji udaljenosti. Ostatak programa nije bitan za ubrzanje."

**3. Top-down (snimak 04 i gornja traka grafikona 10).** "VTune svaki takt procesora svrstava u kategorije. Kod nas je 69 % koristan posao (Retiring), a čekanje na memoriju samo 6 %. Dakle, ne čekamo na keš ni RAM. Ali FP Vector je 0 %: sve se računa jedan po jedan broj. U asembleru je 7 instrukcija po elementu, a izmjereno je tačno 2 takta po elementu. To je kašnjenje jednog FP sabiranja: svako sabiranje čeka prethodno, jer sve ide u istu promjenljivu `sum`. To je zavisnost podataka."

**4. Memory Access (snimak 05).** "Posebna memorijska analiza to potvrđuje: Memory Bound 7 %, DRAM 5 %."

**5. Varijante.** "Imali smo dvije hipoteze: zavisnost i skalarni kod. Zato smo napravili verzije koje ih odvajaju: `scalar4` uklanja samo zavisnost, `auto` i `omp` testiraju koliko može kompajler, a `avx2` i `avx2x4` su ručni SIMD sa jednim i sa četiri lanca."

**6. Rezultat (snimci 01 i 02, grafikon 09).** "Ručni AVX2 sa četiri akumulatora je 2,39× brži iz RAM-a i 6× brži iz keša. Program sam provjerava da je rezultat identičan skalarnom, ID po ID, za svih 1000 upita. Zanimljivo: kompajler sam daje samo 1,26×, jer bez `-ffast-math` ne smije promijeniti redoslijed sabiranja, pa lanac ostaje. `omp simd` mu to dozvoli i daje 2,12×."

**7. VTune poslije (snimak 07 i donja traka grafikona 10).** "Isti VTune pogled poslije optimizacije: FP Vector je sada 38 %, instrukcija po elementu je 8× manje. Ali Memory Bound je skočio sa 6 na 42 %, a unutar DRAM Bound-a 91 % otpada na propusnost (Memory Bandwidth). Procesor sada čeka podatke iz RAM-a."

**8. Zid memorije (grafikon 11).** "Plave trake su podaci iz RAM-a: sve brze varijante zapnu na 12–13,6 GB/s. Narandžaste su isti kod nad podacima u kešu: 35 GB/s. Računanje više nije problem: procesor bi mogao računati oko 10× brže nego što memorija dostavlja podatke."

**9. Zaključak.** "Početni problem bila je zavisnost i skalarni kod, a ne memorija. SIMD ga je riješio. Novi problem je memorija jednog jezgra, pa je sljedeći korak OpenMP: više jezgara znači više istovremenih zahtjeva prema memoriji."

## Šta znači koja brojka

### Brojke iz našeg programa (`ivf-bench`)

| Brojka | Značenje | Naše vrijednosti |
|---|---|---|
| medijan (s) | vrijeme 1000 upita; od 5 ponavljanja uzima se srednje po veličini, otporno na slučajne smetnje | 11,74 s → 4,92 s |
| QPS | upita u sekundi (1000 / vrijeme) | 85 → 203 |
| ubrzanje | vrijeme skalarne / vrijeme varijante | 2,39× (6,06× u kešu) |
| ns po udaljenosti | prosječno vrijeme jednog poređenja upit–vektor (128 brojeva) | 89,6 → 37,5 ns |
| GB/s | koliko bajtova vektora program pregleda u sekundi | 5,7 → 13,6 (u kešu 35,2) |
| Recall@10 | udio pravih 10 najbližih susjeda koje IVF nađe; mjera kvaliteta, ne brzine | 0,9975 u svim varijantama |
| identično x / 1000 | za koliko upita su ID-evi i udaljenosti tačno isti kao kod skalarne verzije | 1000 / 1000 |

### VTune: gdje je vrijeme

| Brojka | Značenje | Naše vrijednosti |
|---|---|---|
| Elapsed Time | ukupno trajanje snimanja (uključuje učitavanje indeksa od 516 MB) | na vrhu snimaka |
| CPU Time / udio funkcije | koliko je procesorskog vremena potrošeno u kojoj funkciji | `l2_scalar` 93 % |

### VTune: top-down (kako procesor troši taktove)

Procesor u svakom taktu ima nekoliko "mjesta" (pipeline slots) za instrukcije. Top-down kaže šta se desilo sa svakim mjestom:

| Kategorija | Značenje | scalar → avx2x4 | Kako čitati |
|---|---|---|---|
| Retiring | mjesto je iskorišteno za instrukciju koja je završena | 68,9 → 24,6 % | pad **nije loš**: isti posao se radi sa 8× manje instrukcija, ostatak vremena je čekanje |
| Front-End Bound | procesor ne stiže dohvatiti i dekodirati instrukcije | 15,3 → 4,9 % | manje instrukcija = manje posla za dekoder |
| Bad Speculation | posao bačen zbog pogrešno pogođenog grananja | 6,0 → 1,3 % | kraj petlje; kraća petlja = manje promašaja |
| Back-End Bound | instrukcija je spremna, ali čeka | 9,8 → 69,2 % | dijeli se na dvije podgrupe ispod |
| — Memory Bound | čeka podatke iz keša ili RAM-a | **6,1 → 41,9 %** | glavna brojka: prije ne čekamo memoriju, poslije čekamo |
| — Core Bound | čeka izvršne jedinice ili rezultat prethodne instrukcije | 3,7 → 27,2 % | zauzeti portovi za učitavanje i FMA |
| DRAM Bound | dio vremena kada se čeka baš RAM (ne keš) | **4,3 → 43,6 %** | podaci dolaze iz RAM-a, ne iz keša |
| Memory Bandwidth | dio DRAM čekanja zbog propusnosti (ne kašnjenja) | 90,9 % (snimak 07) | ograničava količina podataka u sekundi, a ne vrijeme jednog pristupa |

### VTune: vektorizacija i efikasnost

| Brojka | Značenje | scalar → avx2x4 |
|---|---|---|
| FP Scalar / FP Vector | udio skalarnih / vektorskih FP instrukcija | 36 / 0 % → 0,7 / 38 % |
| Vector Capacity Usage | koliko širine vektorskih jedinica se koristi | 6 → 48 % |
| CPI | taktova po instrukciji (IPC = 1 / CPI) | 0,28 → 0,85 |
| instrukcija po elementu | broj instrukcija za jedan od 128 brojeva vektora | 7,12 → 0,89 (8× manje) |
| taktova po elementu | broj taktova za jedan element | 1,98 → 0,75 (2,6× manje) |

Kako su izračunate brojke po elementu: Clockticks ili Instructions Retired iz VTune-a podijeljeno sa brojem obrađenih elemenata, 4 × 1000 × (130.769 + 256) × 128. Četiri prolaza su zagrijavanje + 3 ponavljanja; 130.769 skeniranih vektora i 256 centroida po upitu; 128 brojeva po vektoru.

### Zamke koje asistent može pitati

- **"Zašto je DRAM Bound (43,6 %) veći od Memory Bound (41,9 %), ako je dio njega?"** Različite jedinice. Memory Bound je postotak *pipeline slotova*, a DRAM Bound i njegove podkategorije postotak *taktova*. Na snimku 07 to piše desno od brojke ("of Pipeline Slots" i "of Clockticks"), pa se ne sabiraju direktno.
- **"CPI je porastao sa 0,28 na 0,85; zar to nije gore?"** CPI sam nije mjera brzine. Instrukcija ima 8× manje, a svaka u prosjeku traje 3× duže jer čeka memoriju. Ukupno je 2,6× manje taktova.
- **"Brojke na snimcima malo se razlikuju od tabele."** Snimci prikazuju Summary cijelog programa (sve niti i funkcije), a tabele su za samu funkciju udaljenosti. Npr. Retiring je 67,1 % na snimku 04, a 68,9 % u tabeli.
- **"Ako je zavisnost granica, zašto VTune ne kaže Core Bound?"** Dok sabiranje traje 2 takta, procesor izvrši ostalih 6 instrukcija petlje, pa VTune vidi koristan posao. Zavisnost se vidi u tačno 2 takta po elementu, a uklanjanjem lanca (`scalar4`) takti padaju za ~30 %.

## Zašto VTune označava vrijednosti (crvene zastavice)

Detaljno, sa dokazima: izvještaj §8a. Spisak svih zastavica sa VTune-ovim opisom: `docs/vtune/rezultati/oznacene-metrike.txt`.

Zastavica znači "ovdje ima prostora za poboljšanje", a ne "kod je pogrešan". Za svaku smo našli tačan uzrok:

| Zastavica | Kratak odgovor | Šta smo uradili |
|---|---|---|
| **Back-End / Memory / DRAM Bound, Memory Bandwidth, L3 Bound, SQ Full** (`avx2x4`) | Svaki upit čita 67 MB, svaki bajt jednom, iz RAM-a. SQ Full znači da je red zahtjeva jezgra prema memoriji pun, pa jedno jezgro ne može tražiti brže (~20 GB/s od mogućih ~45). | Vektori kao `uint8` (4× manje bajtova, isti rezultati): **2,45× brže** od `avx2x4` na SIFT1M. VTune poslije: memorijske zastavice u uarch nestale (Memory Bound 39,6 → 19,6 %, SQ Full 2,8 → 0,3 %), zastavica na P-jezgru 11 → 4 |
| **Core Bound, Port Utilization, 2 Ports** (`avx2x4`) | FP instrukcije idu samo na 3 porta; vektor ima samo 128 brojeva, pa fiksni dio po udaljenosti (horizontalni zbir, heap) koristi 1–2 porta. Vektorizacija je već na maksimumu za AVX2 (Vector Capacity Usage 48 % = 256 od 512 bita). | `uint8` jezgro obrađuje 16 vrijednosti po instrukciji umjesto 8 |
| **Front-End Bound 15,5 %** (`scalar`) | Petlja od 7 instrukcija sa skokom nazad u svakoj iteraciji ide iz Loop Stream Detectora, pa dio slotova ostaje prazan. | Razmotavanje (`scalar8`): Front-End Bound **1,7 %**, 1,89× brže |
| **Bad Speculation 5–6 %** (`scalar`, nije označeno) | Izlaz iz petlje od 128 iteracija se pogrešno predvidi jednom po udaljenosti: ~17 taktova kazne na ~254 takta ≈ 6–8 %. | Razmotavanje / SIMD: 1,3 % (`scalar8`), 0,2 % (`avx2x4`) |
| **Effective Core Utilization 6 %** | Program namjerno koristi jedno jezgro, radi stabilnog mjerenja. | OpenMP faza |
| **9 zastavica u E-core dijelu** | Na E-jezgrima je samo 0,016 % uzoraka (drugi procesi i VTune), pa su procenti slučajni. | Zanemariti; gleda se P-core |

**Poslije `uint8`, zastavice kroz verzije** (detaljno: izvještaj §8b, grafikoni 15–17):

| Pitanje | Odgovor |
|---|---|
| Zašto ih je kod `avx2x4` bilo toliko (12)? | Osam govori isto: jezgro čeka RAM (67 MB po upitu, pun red zahtjeva). |
| Šta je ostalo poslije `uint8`? | Petlja pretrage je trošila 50 instrukcija po vektoru (poziv, pretvaranje, heap), jezgro je proširivalo upit u svakom koraku, a liste su se za svaki upit čitale iz RAM-a. |
| Zašto je blok-jezgro (`u8avx2b`) samo 1,24× brže i opet ima memorijske zastavice? | Instrukcija je upola manje (130 → 64 po vektoru), ali isti bajtovi i dalje dolaze iz RAM-a, pa čekanje postaje veći dio vremena (Memory Bound 23 → 40 %). |
| Šta je riješilo memoriju? | Grupisanje upita po listi (`u8avx2bq`): lista (~0,5 MB) se učita jednom u L2 i posluži ~125 upita. Sistem čita 3,5 GB/s umjesto 14, a Memory Bound pada na 2,9 %. |
| Zašto sada opet 12 zastavica? | Druge su vrste: "zauzetost". Retiring je 68 %, a portovi 0 i 1 rade 72 % i 67 % vremena, jer množenje (`vpmaddwd`) ide samo na njih. Jezgro radi punim kapacitetom; brže može samo sa manje operacija ili više jezgara. |

Rečenica za asistenta: *"VTune označava memoriju jer svaki upit čita 67 MB iz RAM-a, a jedno jezgro ne može imati više zahtjeva u toku (SQ Full). Zato smo smanjili bajtove: SIFT vrijednosti su 0–255, pa ih čuvamo kao uint8, uz identične rezultate i 2,45× bržu pretragu."*

## Gdje su svi rezultati

| Šta | Gdje | Napomena |
|---|---|---|
| Vremena (`ivf-bench`, bez VTune-a) | `docs/vtune/rezultati/vremena-sift1m.txt`, `vremena-sift10k-u-kesu.txt` | osnovna mjerenja, Energy Saver |
| Kontrolno mjerenje | `docs/vtune/rezultati/vremena-*-best-performance.txt` | režim Best performance |
| VTune izvještaji kao CSV | `docs/vtune/rezultati/<varijanta>/`: `<analiza>-summary.csv`, `<analiza>-functions.csv`, `<analiza>-log.txt` | u repou; iz njih su tabele i grafikoni |
| Prvo VTune snimanje skalarne verzije | `docs/vtune/rezultati/scalar-pocetno/` | samo CSV; sirovi rezultat je zamijenjen ponovljenim snimanjem |
| Sirovi VTune rezultati (otvaraju se u VTune-u) | `%LOCALAPPDATA%\prs-vtune\<varijanta>-<analiza>\` | samo na laptopu na kojem je snimano, nisu u repou (0,1–4 GB po rezultatu) |
| Snimci ekrana i grafikoni | `docs/vtune/slike/`: 01–08 snimci, 09–12 grafikoni | |
| Program za VTune i demonstraciju | `implementacija/build/vtune/prs_ann.exe` | isti kod kao Release, plus simboli (`-g`); nije u repou |
| Podaci i sačuvani indeks | `implementacija/data/sift/` (SIFT1M, indeks 492 MB), `implementacija/data/siftsmall/` | nisu u repou |

Sirovi VTune rezultati, `%LOCALAPPDATA%\prs-vtune\`:

| Folderi | Snimljeno | Koristi se za |
|---|---|---|
| `scalar-hotspots`, `scalar-uarch-exploration`, `scalar-memory-access` | 15.11. 23:50–23:58, neopterećen računar | snimci 03–05, tabele u izvještaju §6 |
| `avx2x4-hotspots`, `avx2x4-uarch-exploration`, `avx2x4-memory-access` | 15.11. 23:59 – 16.11. 00:02, neopterećen računar | snimci 06–08, tabele u izvještaju §6 |
| `scalar4-*`, `avx2-*` | 15.11. 19:41–19:58, opterećen računar | samo za smjer (izvještaj §6, tačka 4) |
| `scalar8-*`, `scalar16-*`, `avx2x8-*`, `avx2x16-*` | 16.11. 17:09–17:21, režim Best performance | eksperiment razmotavanja (izvještaj §7); `avx2x16` uarch pokazuje Store Bound 13,3 % (akumulator na steku) |
| `u8avx2-*` | 16.11. 19:16–19:18, režim Best performance | poboljšanje za označene memorijske metrike (izvještaj §8a); porediti sa `avx2x8-*` (isti režim) |
| `u8avx2b-*`, `u8avx2bq-*` | 6.12. 22:32–22:37, režim Best performance, 12 ponavljanja | blok-jezgro i grupisanje upita (izvještaj §8b); `u8avx2bq` nema memorijskih zastavica |
| `dl-test-1`, `dl-test-1b` | probe skripte | ne koristiti |

Folderi `%LOCALAPPDATA%\prs-vtune-proba` i `prs-vtune-izvjestaji` su probe skripte i pomoćni CSV-ovi; ne koriste se.

## Kako radi skripta za VTune snimanje (`collect.ps1`)

Skripta `implementacija/scripts/vtune/collect.ps1` pokreće VTune iz komandne linije za svaku zadatu varijantu i svaku analizu, pa izvozi CSV izvještaje. Pokreće se u PowerShellu **kao administrator**:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\vtune\collect.ps1 -Distances scalar,avx2x4
```

Koraci:
1. **Provjere:** da li je PowerShell pokrenut kao administrator (hardversko uzorkovanje na Windowsu to traži), da li postoje program `build\vtune\prs_ann.exe` (build sa simbolima, `-g`) i `vtune.exe`.
2. **Za svaku varijantu × analizu** (podrazumijevano `hotspots`, `uarch-exploration`, `memory-access`):
   1. obriše stari rezultat istog imena u `%LOCALAPPDATA%\prs-vtune\<varijanta>-<analiza>`;
   2. pokrene VTune:
      ```
      vtune -collect <analiza> [-knob sampling-mode=hw] -data-limit 0 -result-dir <folder> --
            cmd.exe /c start /b /wait /affinity 4 prs_ann.exe ivf-bench data/sift 256 32 1000 3 <varijanta> 0
      ```
      - `start /affinity 4`: program se veže za logičko jezgro 2 (P-jezgro), da se ne seli na E-jezgra;
      - `ivf-bench ... 1000 3`: 1000 upita, zagrijavanje + 3 ponavljanja;
      - zadnji argument `0`: bez poređenja sa skalarnom referencom, da njeno računanje ne uđe u profil (poređenje se radi u mjerenjima bez VTune-a);
      - `-data-limit 0`: bez VTune-ove granice od 1000 MB, inače bi duže snimanje stalo;
   3. ispis VTune-a i programa upiše u `docs/vtune/rezultati/<varijanta>/<analiza>-log.txt`;
   4. napravi dva izvještaja: `-report summary` (sažetak) i `-report hotspots -group-by function -inline-mode off` (metrike po funkciji; `inline-mode off` pripisuje AVX2 intrinzike funkciji u kojoj su);
   5. kopira ih u `docs/vtune/rezultati/<varijanta>/` kao `<analiza>-summary.csv` i `<analiza>-functions.csv`.
3. **Nakon snimanja:** `tabela.py` pravi tabele iz tih CSV-ova, a `grafikoni.py` grafikone.

Zašto kratka putanja za rezultate (`%LOCALAPPDATA%\prs-vtune`): VTune-ov hardverski kolektor ne radi sa putanjama dužim od 260 znakova.

Korisni parametri:

| Parametar | Podrazumijevano | Značenje |
|---|---|---|
| `-Distances` | `scalar` | varijante, odvojene zarezom |
| `-Analyses` | sve tri | npr. `-Analyses uarch-exploration` za samo jednu |
| `-Queries`, `-Repeats` | 1000, 3 | broj upita i ponavljanja |
| `-Cpu` | 2 | logičko jezgro za vezivanje |
| `-ResultRoot` | `%LOCALAPPDATA%\prs-vtune` | gdje idu sirovi rezultati |
| `-HotspotsMode sw` | `hw` | softverski hotspots, radi bez administratora (za probu) |
| `-DryRun` | — | samo ispiše komande, ništa ne snima |

Trajanje: oko 3–5 minuta po varijanti za sve tri analize. Memory Access je najduža i pravi najveće rezultate (do 4 GB).

## Ako asistent traži da otvoriš VTune

### Najbrže: otvoriti postojeći rezultat

Za otvaranje ne treba administrator. Učitavanje traje 20–30 s, a Memory Access rezultati (do 4 GB) i duže. Zato ono što ćeš pokazati otvori **prije** prezentacije.

**VTune projekat `PRS-ANN IVF-Flat`** (na laptopu na kojem je snimano) sadrži svih 33 rezultata:
- Otvoriti VTune; projekat je lijevo u *Project Navigator*-u, a rezultat se otvara dvoklikom.
- Projekat je u `Documents\VTune\Projects\PRS-ANN IVF-Flat`. Rezultati u njemu su veze (junction) na foldere u `%LOCALAPPDATA%\prs-vtune`, ne kopije.
- **Ne brisati** rezultate iz projekta u VTune-u, jer bi to moglo obrisati i originale.

Pojedinačan rezultat može se otvoriti i bez projekta, iz PowerShella:

```powershell
& "C:\Program Files (x86)\Intel\oneAPI\vtune\latest\bin64\vtune-gui.exe" "$env:LOCALAPPDATA\prs-vtune\avx2x4-uarch-exploration"
```

Drugi način: u VTune-u *File → Open → Result...* i izabrati `.vtune` fajl u folderu rezultata (npr. `avx2x4-uarch-exploration.vtune`). Za "prije i poslije" otvoriti i `scalar-uarch-exploration`; svaki rezultat se otvara u svom tabu.

### Šta pokazati u kojoj analizi

| Analiza | Tab | Šta pokazati |
|---|---|---|
| Hotspots | Summary | *Top Hotspots*: `ann::l2_scalar` nosi 93 % CPU vremena |
| Hotspots | Bottom-up | funkcije poredane po CPU vremenu. Dvoklik na `ann::l2_scalar` otvara izvorni kod sa vremenom po liniji, a dugme *Assembly* asembler, tj. petlju sa `vaddss` iz izvještaja §3 |
| Microarchitecture Exploration | Summary | top-down stablo (snimci 04 i 07): Retiring, pa Back-End Bound → Memory Bound → DRAM Bound → Memory Bandwidth |
| Microarchitecture Exploration | Bottom-up | iste metrike po funkciji; gledati red `ann::l2_scalar` ili `ann::l2_avx2_fma4` |
| Memory Access | Summary | Memory Bound, DRAM Bound i propusnost DRAM-a |

Kod `avx2x4` Bottom-up prikazuje AVX2 intrinzike (`_mm256_fmadd_ps`...) kao zasebne funkcije, pa `l2_avx2_fma4` izgleda kao da nosi malo vremena. U traci sa filterima na dnu prozora prebaciti *Inline Mode* na *off*; tada se vrijeme pripiše `l2_avx2_fma4`, kao u našim CSV-ovima (`-inline-mode off`).

### Šta znače stvari na ekranu koje nisu u tabelama

| Na ekranu | Značenje |
|---|---|
| crvena vrijednost sa zastavicom | VTune označava da metrika prelazi njegov prag za mogući problem (npr. Memory Bound 39,3 % kod `avx2x4`) |
| "of Pipeline Slots" / "of Clockticks" | jedinica metrike; zato DRAM Bound može biti veći od Memory Bound |
| Performance-core (P-core) / Efficient-core (E-core) | metrike odvojene po tipu jezgra. Program je vezan za P-jezgro, pa se gleda P-core dio. E-core dio su drugi procesi i sam VTune, sa malo uzoraka |
| Effective Physical Core Utilization ~6 % (0,7 od 12), crveno | program namjerno koristi jedno jezgro; više jezgara je OpenMP faza |
| Elapsed Time (npr. 25,9 s) | cijelo snimanje: učitavanje indeksa, zagrijavanje, 3 ponavljanja i trošak VTune-a. Nije vrijeme pretrage, koje je mjereno bez VTune-a (4,9 s) |
| Clockticks, Instructions Retired | ukupan broj taktova i izvršenih instrukcija; iz njih su izračunati takti i instrukcije po elementu |
| MUX Reliability (~0,98) | procesor ima ograničen broj brojača, pa ih VTune smjenjuje (multipleksiranje). Vrijednost blizu 1 znači da su procjene pouzdane |
| Average CPU Frequency (~2,8 GHz) | prosječna frekvencija tokom snimanja; niža od maksimalne zbog Energy Savera (izvještaj §8) |
| ikona "?" pored metrike | VTune-ov opis metrike; korisno ako asistent pita za definiciju |

### Novo snimanje uživo (samo ako insistira)

Treba PowerShell pokrenut **kao administrator**. Snimanje sa pripremom rezultata traje oko 1,5 minute.

**Ne pokretati `collect.ps1`:** briše postojeće rezultate istog imena i prepisuje CSV-ove u `docs/`. Umjesto toga, iz `implementacija/`, kraće snimanje u poseban folder (200 upita, 1 ponavljanje):

```powershell
& "C:\Program Files (x86)\Intel\oneAPI\vtune\latest\bin64\vtune.exe" -collect hotspots -knob sampling-mode=hw -result-dir "$env:LOCALAPPDATA\prs-vtune-demo\avx2x4-hotspots" -- cmd.exe /c start /b /wait /affinity 4 "$PWD\build\vtune\prs_ann.exe" ivf-bench data/sift 256 32 200 1 avx2x4 0
```

```powershell
& "C:\Program Files (x86)\Intel\oneAPI\vtune\latest\bin64\vtune-gui.exe" "$env:LOCALAPPDATA\prs-vtune-demo\avx2x4-hotspots"
```

Za ponovno snimanje promijeniti ime foldera rezultata ili obrisati stari.

## Ako bude demonstracija programa uživo

Uslov: na računaru postoje `data/sift` i sačuvani indeks. Prvo pokretanje pravi indeks i traje 1,5–2 minute, pa ga pokrenuti prije prezentacije.

Iz `implementacija/`, u PowerShellu ili cmd-u (vezano za P-jezgro). Na laptopu na kojem je mjereno program je `build\vtune\prs_ann.exe`; nakon običnog CMake builda je `build\Release\prs_ann.exe`.

```powershell
cmd /c start /b /wait /affinity 4 build\vtune\prs_ann.exe ivf-bench data/sift 256 32 1000 5 scalar
```

```powershell
cmd /c start /b /wait /affinity 4 build\vtune\prs_ann.exe ivf-bench data/sift 256 32 1000 5 avx2x4
```

U ispisu pokazati medijan, QPS i red "identicno skalarnoj: 1000 / 1000 upita". Skalarna verzija traje oko 1 minute (zagrijavanje + 5 ponavljanja po ~12 s). `avx2x4` traje oko 45 s, jer jednom izračuna i skalarnu referencu za poređenje. Ako nema vremena, staviti 2 ponavljanja umjesto 5.

## Ostala vjerovatna pitanja

| Pitanje | Kratak odgovor |
|---|---|
| Zašto ne `-ffast-math`? | Važi za cijeli fajl i mijenja pravila za float (redoslijed, NaN). `omp simd reduction` daje dozvolu samo za tu petlju. |
| Zašto AVX2 nije 8× brži? | Iz keša je blizu, 6×. Iz RAM-a ograničava propusnost memorije jednog jezgra (grafikon 11). |
| Je li 13,6 GB/s maksimum RAM-a? | Ne. Platforma ima ~45 GB/s, ali jedno jezgro može imati ograničen broj istovremenih zahtjeva. To je naša izmjerena granica uz Energy Saver (u Best performance 18,7 GB/s), ne potvrđena posebnim testom. |
| Da li VTune usporava program? | Malo: tokom snimanja 11,9–13,6 s naspram 11,7 s bez VTune-a. Zato su vremena u tabelama mjerena bez VTune-a. |
| Kako znate da su rezultati isti? | `ivf-bench` poredi svih 1000 upita sa skalarnom verzijom; testovi provjeravaju sve varijante za d od 1 do 130. SIFT vrijednosti su cijeli brojevi, pa su udaljenosti tačne u floatu. |
| Zašto je skalarna verzija bez vektorizacije? | Ona je referenca. Tako je i izmjereno koliko košta skalarni kod. |
| Zašto ne više akumulatora (razmotavanje)? | Probali smo 8 i 16. Osam je najbolje: u kešu 6,40× (4 akumulatora 5,23×), iz RAM-a samo +4 %, jer tamo granicu daje memorija. Šesnaest je sporije: x86 ima 16 vektorskih registara, pa jedan akumulator ide na stek i svaki korak čeka memoriju (izvještaj §7, grafikon 13). |
| Da li je Energy Saver uticao? | Na apsolutna vremena jeste: u režimu Best performance sve je 1,3–1,4× brže (skalarna 9,06 s, `avx2x4` 3,59 s). Zaključci ostaju: isti poredak, ubrzanje 2,52×, granica memorije 18,7 GB/s i dalje ograničava (izvještaj §8, grafikon 12). |
| Šta dalje? | OpenMP (više jezgara), vektori kao `uint8` (4× manje bajtova), grupisanje upita po listi. |

Za detaljnije odgovore pogledati [izvještaj, §10](izvjestaj.md#10-moguća-pitanja).

## Prije prezentacije

- Laptop na punjaču, ostali programi zatvoreni (ako je demonstracija uživo).
- Otvoren izvještaj na GitHubu, ili lokalno u editoru sa Markdown pregledom.
- Ako je demonstracija uživo: indeks već napravljen, a komande isprobane jednom.
