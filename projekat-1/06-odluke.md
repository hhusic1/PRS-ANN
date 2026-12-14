# 6. Odluke i obrazloženja

Ovdje su na jednom mjestu sve važnije odluke projekta: šta je odlučeno, zašto i šta je bila alternativa. Detaljnije su objašnjene na kraju svakog poglavlja.

## 6.1 Izbor algoritma i alata

| odluka | obrazloženje | alternativa i zašto nije |
|---|---|---|
| **IVF-Flat** | pretraga je skeniranje kontinuiranih nizova (dobro za SIMD i keš); upiti su nezavisni (dobro za OpenMP); jedan parametar (`nprobe`) kontroliše tačnost i brzinu | LSH (mnogo memorije), stabla/FLANN (nepravilan pristup memoriji), HNSW (pretraga je lanac zavisnih koraka sa nasumičnim pristupom memoriji), IMI (mnogo praznih ćelija) |
| **„Flat”: originalni vektori u listama** | pretraga je tačna unutar pregledanih listi, pa se svaka brža verzija može provjeriti na tačnu jednakost | IVF-PQ sažima vektore, ali su udaljenosti približne, a provjera postaje statistička |
| **SIFT10K i SIFT1M** | standardni skupovi sa gotovim groundtruthom; SIFT1M (512 MB) ne staje u keš, pa se vidi stvarno ponašanje memorije; vrijednosti su cijeli brojevi 0–255 | GIST (960 dimenzija, floatovi sa decimalama, nema tačne jednakosti), SIFT1B (128 GB, ne staje u RAM) |
| **C++20 i GCC iz MSYS2** | podrška za moderni OpenMP (uključujući `omp simd reduction`) i AVX2 intrinzike | MSVC podržava samo OpenMP 2.0 |
| **CMake + Ninja** | isti build na Windowsu, macOS-u i Linuxu; zastavice po fajlu | ručni Makefile (teže prenosiv) |
| **statičko linkovanje na MinGW-u** | program je bez poruke padao, jer je iz sistemske putanje učitavao tuđu, stariju `libstdc++-6.dll`; statički `.exe` ne zavisi od toga | podešavanje putanje na svakom računaru (krhko) |
| **FAISS samo iz Pythona** | FAISS služi za poređenje, a ne kao dio implementacije; nema zavisnosti u C++ projektu | linkovanje FAISS-a u C++ (velika zavisnost, nepotrebna za projekat) |

## 6.2 Tačnost i ponovljivost

| odluka | obrazloženje |
|---|---|
| **Strogi poredak u top-k: manja udaljenost, a pri jednakoj manji ID** | top-k je jedinstven skup, pa redoslijed obrade ne utiče na rezultat. To je omogućilo da paralelne i grupisane verzije daju rezultat **identičan** referenci |
| **Poređenje na tačnu jednakost** | SIFT udaljenost je cijeli broj ispod 2²⁴, pa je u floatu tačna bez obzira na redoslijed sabiranja i FMA |
| **Provjera po udaljenostima, ne samo po ID-evima** | kod jednakih udaljenosti redoslijed ID-eva se legitimno može razlikovati (i u zvaničnom groundtruthu) |
| **`-ffp-contract=off` za cijeli projekat** | kompajler ne smije sam spajati množenje i sabiranje u FMA, pa skalarni kod daje iste zadnje bitove na svim računarima |
| **Fiksan seed, SplitMix64, Fisher-Yates** | isti centroidi u svakom pokretanju i na svakom sistemu; `std::uniform_int_distribution` daje različite brojeve u različitim standardnim bibliotekama |
| **Fiksnih 25 iteracija k-means-a** | sve verzije rade isti posao, pa se vremena porede; ciljna funkcija poslije 5. iteracije opada još samo ~1 % |
| **Indeks se napravi jednom, sačuva i učita za svako mjerenje** | brža udaljenost pri k-meansu dala bi drugačije centroide, pa bi verzije pretraživale različite indekse |
| **Svako mjerenje poredi rezultat sa referencom** | brzina bez dokaza tačnosti ništa ne znači; neispravan rezultat odmah prekida mjerenje |
| **Testovi graničnih slučajeva** | SIFT ne proizvodi prazne klastere, puno jednakih udaljenosti ni k veći od broja kandidata, pa su ti slučajevi napravljeni vještački; provjere se testiraju i na namjerno pokvarenom indeksu |

## 6.3 Struktura podataka

| odluka | obrazloženje |
|---|---|
| **ravni nizovi poravnati na 32 B** | jedna alokacija, kontinuirani podaci, poravnanje za AVX2 |
| **CSR liste** | svaka lista je jedan kontinuirani blok, pa je pretraga skeniranje niza; isti raspored koristi FAISS |
| **udaljenost preko pokazivača (`DistFn`)** | isti IVF kod radi sa svakom verzijom udaljenosti |
| **max-heap veličine k + `partial_sort` za izbor listi** | većina kandidata se odbaci jednim poređenjem; ne sortira se više nego što treba |
| **sume centroida u `double`** | tačnost za 100.000 tačaka; za cijele brojeve tačno bez obzira na redoslijed |
| **prazan klaster na najdalju tačku** | nema dijeljenja nulom; ta tačka je najlošije opisana trenutnim centroidima |

## 6.4 SIMD

| odluka | obrazloženje |
|---|---|
| **prvo mjerenje (VTune), pa optimizacija** | pokazalo je da uzrok nije memorija, nego lanac sabiranja i skalarni kod |
| **varijante koje mijenjaju jednu stvar** | razdvajaju dva uzroka i pokazuju koliko koji košta |
| **svaka varijanta u svom fajlu sa svojim zastavicama** | referenca ostaje skalarna; AVX2 zastavice ne ulaze u ostatak programa |
| **provjera procesora pri pokretanju** | na procesoru bez AVX2 jasna greška umjesto pada |
| **vezivanje za jedno P-jezgro** | E-jezgro je 2,3× sporije, pa bi vrijeme zavisilo od Windowsa |
| **`uint8` bez gubitka** | SIFT je već 0–255: 4× manje bajtova uz identičan rezultat; za druge podatke ulaz se odbija |
| **izbor listi kod `uint8` ostaje skalaran** | centroidi nisu cijeli brojevi; AVX2 bi mogao promijeniti izbor liste i pokvariti identičnost |
| **8, a ne 16 akumulatora** | 16 akumulatora ne stane u 16 AVX2 registara, pa jedan ide na stek |
| **grupisanje upita po listi** | najveći dobitak za propusnost; ograničenje (paketna obrada) je navedeno |

## 6.5 OpenMP

| odluka | obrazloženje |
|---|---|
| **paralelizacija po upitima** | upiti su nezavisni: bez zaključavanja, identičan rezultat, kao FAISS |
| **privatni heap po niti** | zajednički heap bi tražio zaključavanje za svakog kandidata |
| **dvije strategije grupisanja (blokovi i liste)** | kompromis između ponovne upotrebe liste i ravnomjerne podjele posla; mjerene su obje |
| **`schedule(runtime)`** | raspoređivanje, komad i broj blokova se biraju pri pokretanju, pa se sve mjeri istim programom |
| **`dynamic` sa komadom 1** | najbrži u svim mjerenim slučajevima; rješava i nejednake liste i nejednaka jezgra; trošak je zanemariv |
| **lokalne sume u k-means-u, spojene fiksnim redom niti** | deterministički rezultat, bit-identičan sekvencijalnom |
| **uzastopni opsezi ID-eva u paralelnom `add`** | liste su identične sekvencijalnim |
| **sekvencijalna prefix suma** | samo 256 brojeva; paralelizacija ne bi pomogla |
| **maske afiniteta (P, pa E, pa HT)** | poznato je gdje rade niti, pa se krive mogu tumačiti |
| **Amdahl i Karp–Flatt samo iz n = 2–4** | formule važe za jednaka jezgra |
| **3 naizmjenična pokretanja kad se mjere procenti** | isto mjerenje varira do 11 % između pokretanja |

## 6.6 Mjerenje i poređenje

| odluka | obrazloženje |
|---|---|
| **zagrijavanje, 5 ponavljanja, medijan** | medijan je otporan na pojedinačne smetnje |
| **samo Release, na punjaču** | Debug ništa ne govori o brzini; na bateriji je isti kod bio ~2,4× sporiji |
| **brojke dva računara se ne miješaju** | različiti procesori; svaka faza poredi verzije sa istog računara |
| **FAISS dobija naše centroide i liste** | poredi se samo pretraga, ne k-means |
| **naizmjenično mjerenje FAISS-a i našeg koda** | brzina istog programa se mijenja u roku od minuta |
| **provjera FAISS builda prije tumačenja** | Windows paket nema AVX2; to je navedeno kao ograničenje poređenja |
| **sirovi rezultati se čuvaju u `docs/`** | tabele i grafikoni se iz njih ponovo prave skriptama, pa se svaki broj može provjeriti |
