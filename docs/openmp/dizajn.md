# Dizajn: OpenMP faza

Projekat PRS-ANN, faza 3 iz plana (README, "3. OpenMP" i "Tok implementacije", korak 7). Nastavak VTune faze (`docs/vtune/`).

## Namjena i zašto

Treća faza projekta je paralelizacija na CPU-u pomoću OpenMP-a. Dosad je sav kod radio na jednom jezgru: VTune pokazuje da program koristi 0,7 od 12 jezgara (`docs/vtune/izvjestaj.md`, §8a, E). Cilj je:

- staviti OpenMP na **sve** što je dosad urađeno: sve varijante udaljenosti u pretrazi (float i `uint8`), k-means i izgradnju listi;
- izmjeriti i uporediti **što više**: skaliranje, raspoređivanje, hibridni procesor (P i E jezgra), propusnost memorije, lažno dijeljenje, ponašanje verzija ograničenih memorijom naspram onih ograničenih računanjem;
- sve dokumentovati za prezentaciju asistentu, kao u VTune fazi: izvještaj, grafikoni, vodič, VTune snimanja.

Najvažnija priča koju mjerenja treba da pokažu: verzija koja je na jednom jezgru ograničena memorijom (`avx2x4`, 67 MB po upitu) brzo udari u propusnost platforme (~45 GB/s), a `uint8` verzije, koje su na jednom jezgru ograničene računanjem, skaliraju dalje.

## Ciljevi

1. **Paralelna pretraga za sve varijante**, paralelno po upitima, kao u FAISS-u i kako piše u planu:
   - float: `scalar`, `scalar4`, `scalar8`, `scalar16`, `auto`, `omp`, `avx2`, `avx2x4`, `avx2x8`, `avx2x16`;
   - `uint8`: `u8`, `u8avx2`, `u8avx2b`;
   - `u8avx2bq` (upiti grupisani po listi) u **dvije strategije**, kao dodatno poređenje:
     - po blokovima upita: svaka nit dobije blok upita i unutar njega grupiše po listama;
     - po listama: svaka nit obrađuje dio listi, za svaki upit postoji heap po niti, a na kraju se heapovi spoje.
2. **Rezultat pretrage identičan sekvencijalnom** (ID po ID, udaljenost po udaljenost) za svaki broj niti, svako raspoređivanje i svaku strategiju. To je moguće jer su upiti nezavisni, a top-k ima strogi poredak (udaljenost, pa manji ID), pa redoslijed obilaska ne mijenja rezultat.
3. **Paralelni k-means** (`train`):
   - paralelna dodjela tačaka najbližem centroidu;
   - lokalne sume i brojači po niti u `double`, sabrani na kraju iteracije u fiksnom redoslijedu niti;
   - dvije verzije lokalnih suma, **sa i bez poravnanja na 64 B** (keš linija), da se izmjeri lažno dijeljenje;
   - dodatno, **namjerno "naivna" verzija za lažno dijeljenje** (moja odluka). U prirodnom rasporedu svaka nit ima svoj veliki blok suma (nlist × d double-ova, 256 KB), pa se susjedne niti dodiruju u najviše jednoj keš liniji i efekat će vjerovatno biti nula. Zato postoji i verzija u kojoj se brojači i zbir funkcije cilja svih niti nalaze jedan do drugog (niz indeksiran brojem niti, u istoj keš liniji) i ažuriraju se za svaku tačku. To je klasičan slučaj lažnog dijeljenja, koji se onda poredi sa istim nizom poravnatim na 64 B po niti. Rezultat prirodnog rasporeda se navodi i objašnjava, ma kakav bio;
   - **bit-identičnost sa sekvencijalnim:** SIFT vrijednosti su cijeli brojevi 0–255, pa su sume u `double` tačne bez obzira na redoslijed sabiranja. Dodjela tački računa iste float udaljenosti kao sekvencijalna. Zato paralelni k-means sa `l2_scalar` mora dati **bit-identične** centroide i liste za svaki broj niti i svako raspoređivanje, i to je test. Prazni klasteri ("najdalja tačka") moraju se rješavati deterministički (pri jednakoj udaljenosti manji indeks), isto kao sekvencijalno. Samo k-means sa `avx2x4` udaljenošću može se razlikovati u zadnjim bitima; za njega se mjere razlika centroida i recall.
4. **Paralelna izgradnja listi** (`add`): paralelna dodjela vektora listama, paralelno brojanje po niti, sekvencijalan prefix sum i paralelno punjenje. Svaka nit dobije uzastopan dio ID-eva i za svaku listu zna gdje počinje njen dio, pa je raspored isti kao kod sekvencijalne verzije. Uz iste centroide liste su **bit-identične** sekvencijalnim.
5. **Mjerenja i poređenja** (sve na SIFT1M, a provjera ispravnosti prvo na SIFT10K):

   | # | Poređenje | Šta se mijenja | Šta pokazuje |
   |---|---|---|---|
   | a | jako skaliranje pretrage | 1–16 niti, fiksno 1000 upita | ubrzanje, efikasnost, gdje prestaje rasti |
   | b | sve varijante pri 1, 4, 8 i 16 niti | varijanta | koja verzija koliko skalira |
   | c | raspoređivanje | `static`, `dynamic`, `guided` | uticaj nejednakih listi i sporijih E-jezgara |
   | d | hibridni procesor i SMT | maska afiniteta: samo P-jezgra (8 logičkih), jedna nit po P-jezgru (4), samo E-jezgra (8), sva (16) | P naspram E, korist od hyper-threadinga |
   | e | slabo skaliranje | broj upita raste sa brojem niti (npr. 500 po niti) | ostaje li vrijeme isto |
   | f | propusnost memorije | GB/s pretrage po broju niti, naspram izmjerene propusnosti platforme (nova komanda `mem-bench`) | kada pretraga udari u memoriju |
   | g | Amdahl i Karp–Flatt | iz izmjerenih ubrzanja | procjena serijskog dijela |
   | h | `nprobe` ∈ {1, 8, 32, 128} | pri 1 i 16 niti | krive recall@10 naspram QPS-a |
   | i | `nlist` ∈ {256, 1024, 4096} | indeksi napravljeni paralelnim k-meansom | uticaj broja listi, imbalance faktor |
   | j | k-means | 1–16 niti, sa i bez poravnanja na 64 B, `static`/`dynamic` | ubrzanje izgradnje, lažno dijeljenje |
   | k | izgradnja listi (`add`) | 1–16 niti | ubrzanje, serijski prefix sum |
   | l | imbalance faktor listi | `nlist` | `nlist · Σ|Lᵢ|² / N²`, kao u FAISS-u |
   | m | VTune | paralelne verzije pri 8 i 16 niti: threading, hotspots, uarch, memory-access, plus zastavice (`zastavice.py`) | iskorištenost jezgara, vrijeme čekanja niti, DRAM blizu maksimuma |

6. **Dokumentacija** u `docs/openmp/`, po uzoru na VTune fazu: `izvjestaj.md` sa tabelama i grafikonima (ubrzanje i efikasnost po nitima, GB/s sa linijom propusnosti platforme, raspoređivanje, afinitet, recall–QPS, k-means sa i bez poravnanja, Amdahl), dopuna vodiča za prezentaciju i README.

## Ne-ciljevi

- Poređenje sa FAISS-om: to je faza 4.
- Paralelizacija jednog upita preko više niti; FAISS to ne radi, a plan bira paralelizaciju po upitima.
- GPU, MPI, distribuirano izvršavanje.
- Mijenjanje sekvencijalnog koda i njegovih rezultata: on ostaje referenca.
- AVX-VNNI i druge nove mikro-optimizacije jednog jezgra.

## Anti-ciljevi (šta bi bio neuspjeh i kad "radi")

- Paralelna pretraga daje rezultat različit od sekvencijalnog.
- Brojke iz različitih uslova (režim napajanja, opterećen računar) poređene bez napomene.
- Ubrzanja bez provjere da posao zaista ide na više jezgara (zato VTune i iskorištenost jezgara).
- Mjerenja koja se ne mogu ponoviti: svaka tabela mora imati komandu koja je pravi.

## Ograničenja

- **Okruženje:** Windows 11, MSYS2 UCRT64, GCC 13.2, statičko linkovanje (`-static`). Probano je da OpenMP (libgomp) radi uz statičko linkovanje i daje 16 niti. MSVC nije podržan (OpenMP 2.0). CMake treba `find_package(OpenMP REQUIRED)` i `-fopenmp` za `src/omp/`. CMake nije instaliran na ovom računaru; mjerenja koriste direktan build sa istim zastavicama, kao u VTune fazi.
- **Procesor:** i5-12500H, 4 P-jezgra sa hyper-threadingom (8 logičkih) i 8 E-jezgara, ukupno 16 logičkih. Prema `collect.ps1`, logička jezgra 0–7 su P-jezgra; to treba provjeriti prije mjerenja afiniteta. E-jezgro je oko 2,3× sporije za ovaj posao.
- **Napajanje:** sva mjerenja u režimu Best performance, na punjaču, bez zahtjevnih programa u pozadini; stanje se provjerava prije svakog mjerenja, kao u VTune fazi.
- **VTune:** hardversko uzorkovanje traži administratora, pa snimanje pokreće korisnik. `collect.ps1` sada veže proces za jedno logičko jezgro; treba mu dodati broj niti (`OMP_NUM_THREADS`) i masku afiniteta, kao i analizu `threading`.
- **Podaci:** SIFT1M (1M vektora, 10.000 upita u fajlu, groundtruth za 100 susjeda), SIFT10K za brze provjere. Sačuvan je indeks `nlist` 256; indeksi za 1024 i 4096 tek treba da se naprave i sačuvaju.
- **Mjerni okvir:** isti kao do sada (`perf::measure`: zagrijavanje, ponavljanja, medijan), i provjera identičnosti sa sekvencijalnom referencom.
- **Prenosivost:** AVX2 varijante samo na x86, kao i do sada. Na macOS-u OpenMP traži libomp (README); kod ne smije zavisiti od Windowsa, osim mjernih skripti.

## Pristupi (razmotreni, izabrani)

1. **Gdje stoji kod.**
   - **Izabrano:** novi fajlovi u `src/omp/` i zaglavlja sa istim interfejsom kao sekvencijalna verzija (`kmeans_train_omp`, `IvfFlatOmp` sa `train`/`add`/`search`, OpenMP pretraga za `uint8`). Sekvencijalni kod ostaje netaknut kao referenca; tako predviđaju i komentari u kodu (`ivf_index.hpp`, `select_probes`).
   - **Odbačeno:** parametar "broj niti" u postojećim klasama, jer bi se referenca miješala sa paralelnim kodom.
2. **Šta se paralelizuje u pretrazi.**
   - **Izabrano:** po upitima, kao u planu i u FAISS-u.
   - **Odbačeno:** jedan upit na više niti, jer je u FAISS-u i u planu van opsega.
3. **`u8avx2bq`** (lista po lista). Korisnik je tražio što više poređenja, pa se rade **obje** strategije kao zasebne varijante:
   - po blokovima upita: bez spajanja rezultata, uz manje ponovne upotrebe listi;
   - po listama: najbolja ponovna upotreba listi, uz spajanje heapova i rizik od nejednakog posla.
4. **k-means.** Lokalne sume po niti u `double`, sa i bez poravnanja na 64 B, kako piše u planu.
5. **Izgradnja listi.** Paralelno brojanje i punjenje sa istim rasporedom kao sekvencijalno, i sekvencijalan prefix sum, kako piše u planu.
6. **Mjerenje.**
   - Novi `omp-bench`: varijanta, raspoređivanje i lista brojeva niti u jednom pokretanju. Indeks se učita jednom; za svaki broj niti ispis i CSV red; provjera identičnosti sa sekvencijalnom referencom.
   - Novi `build-bench` za k-means i `add`, i `mem-bench` za propusnost memorije platforme.
   - Afinitet se postavlja za cijeli proces (`start /affinity <maska>`), a broj niti preko `omp_set_num_threads` ili `OMP_NUM_THREADS`.

## Šta je odlučeno o načinu (pozivi su moji, osim gdje piše drugačije)

- Imena varijanti u `omp-bench` su ista kao u `ivf-bench`, plus `u8avx2bq-liste` za strategiju po listama (`u8avx2bq` je po blokovima upita).
- Brojevi niti za glavne krive: 1 do 16, korak 1. Glavne varijante: `scalar`, `avx2x4`, `u8avx2b`, `u8avx2bq`, `u8avx2bq-liste`. Za ostale varijante: 1, 4, 8 i 16 niti.
- **Gdje idu niti** (moja odluka, po preporuci recenzenta). Za n niti proces dobija masku od tačno n logičkih jezgara, pa svaka nit ima svoje logičko jezgro, a kriva se može ponoviti. Ne treba Windows kod u programu, jer masku postavlja skripta (`start /affinity`). Redoslijed punjenja ide tako da svaka nova nit doda najviše snage:
  1. jedna nit po P-jezgru (4);
  2. E-jezgra (8);
  3. druga nit (hyper-threading) P-jezgara (4).

  Tako se na krivi vide tri dijela: 1–4 P-jezgra, 5–12 E-jezgra, 13–16 hyper-threading. Za poređenje se mjeri i kriva sa punom maskom (16 logičkih jezgara), gdje Windows sam raspoređuje niti. Tačni brojevi logičkih jezgara (koje je P, koje E, koja dva dijele jezgro) provjeravaju se prije mjerenja (`GetLogicalProcessorInformationEx`) i zapisuju u izvještaj. Ako se pokaže da libgomp na MinGW-u poštuje `OMP_PLACES`/`OMP_PROC_BIND`, to je dodatno poređenje, ne zamjena.
- Raspoređivanje pretrage: `static`, `dynamic` (komad od 1 upita) i `guided`; podrazumijevano je ono koje se pokaže najbolje, uz zapisano poređenje.
- k-means i izgradnja listi koriste istu funkciju udaljenosti kao sekvencijalna verzija (`l2_scalar`), da se mogu porediti sa referencom. Dodatno se mjeri k-means sa `avx2x4` udaljenošću (OpenMP + AVX2).
- Indeksi za `nlist` 1024 i 4096 prave se paralelnim k-meansom, čuvaju se kao i postojeći, i sve varijante pretrage rade na istom sačuvanom indeksu.
- Fajlovi sa rezultatima u `docs/openmp/rezultati/`, skripte za tabele i grafikone u `implementacija/scripts/openmp/` (SVG kao u VTune fazi, bez dodatnih paketa).
- Bez atribucije alata u commitovima i PR-ovima (pravilo korisnika).

- Osnovna konfiguracija, ako nije drugačije navedeno: SIFT1M, `nlist` 256, `nprobe` 32, 1000 upita, k = 10, kao u VTune fazi.

## Ostavljeno graditelju

- Veličina komada za `dynamic`, veličina bloka upita za `u8avx2bq` i način spajanja heapova u strategiji po listama.
- Tačan format CSV-a i izgled grafikona.
- Kako provjeriti raspored P- i E-jezgara (npr. Windows API `GetLogicalProcessorInformationEx`, polje `EfficiencyClass`).
- Broj ponavljanja po mjerenju (najmanje 5 za SIFT1M, kao do sada) i ukupan redoslijed mjerenja, tako da trajanje ostane razumno.
- Koje VTune analize pri kojem broju niti, pod uslovom da se izmjeri iskorištenost jezgara i propusnost memorije.
- Raspored rada po koracima (plan implementacije: `docs/openmp/plan-implementacije.md`).
