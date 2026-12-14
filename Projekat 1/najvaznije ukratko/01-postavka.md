# 1. Postavka projekta

## 1.1 Problem

Za zadani upit (vektor) treba pronaći **k najbližih vektora** u velikoj bazi. Udaljenost je kvadrat euklidske (L2) udaljenosti. Tačna pretraga (brute-force) za svaki upit računa udaljenost do svakog vektora baze. Za milion vektora to je milion udaljenosti po upitu. **Približna pretraga** (ANN) pregleda samo dio baze i prihvata da ponekad promaši nekog od pravih susjeda, a zauzvrat je mnogo brža.

## 1.2 IVF-Flat u tri koraka

1. **Učenje (`train`):** k-means podijeli prostor na `nlist` područja, svako sa svojim centroidom (Voronoi ćelije).
2. **Punjenje (`add`):** svaki vektor baze ide u listu svog najbližeg centroida. Liste čuvaju **originalne** vektore („Flat”), bez sažimanja.
3. **Pretraga (`search`):** za upit se izabere `nprobe` najbližih centroida, a pregledaju se samo njihove liste.

Parametar `nprobe` određuje odnos tačnosti i brzine: veći `nprobe` znači više pregledanih vektora, veći recall i sporiju pretragu. Sa `nprobe = nlist` pretraga je tačna, isto kao brute-force.

Ideja potiče iz rada Sivic i Zisserman, *Video Google* (2003), a IVF kao ANN indeks iz rada Jégou, Douze i Schmid, *Product Quantization for Nearest Neighbor Search* (2011). Oba rada su u [`docs/zasto-ivf/`](../docs/zasto-ivf/).

## 1.3 Zašto IVF, a ne druge metode

| metoda | zašto nije izabrana |
|---|---|
| LSH (Datar i dr.) | za dobar recall treba mnogo tabela, pa mnogo memorije |
| stabla, FLANN (Muja, Lowe) | obilazak stabla je nepravilan, sa skokovima po memoriji: loše za SIMD i keš |
| HNSW (Malkov, Yashunin) | pretraga jednog upita je niz zavisnih koraka po grafu, sa nasumičnim pristupom memoriji. (Izgradnja HNSW-a se, prema autorima, lako paralelizuje, pa to nije argument protiv.) |
| IMI (inverted multi-index) | mnogo praznih ćelija i nasumičan pristup memoriji |

IVF je izabran jer odgovara cilju predmeta:
- pretraga je **skeniranje kontinuiranih nizova** vektora, idealno za SIMD i keš;
- **upiti su nezavisni**, idealno za paralelizaciju po upitima (OpenMP), kao u FAISS-u;
- jedan parametar (`nprobe`) jasno kontroliše odnos tačnosti i brzine.

Literatura uz poređenje je u [`docs/razliciti-pristupi-ann/`](../docs/razliciti-pristupi-ann/), a spisak radova u [`docs/literatura.md`](../docs/literatura.md).

## 1.4 Skupovi podataka

Izvor je [corpus-texmex](http://corpus-texmex.irisa.fr/) (INRIA). Podaci nisu u repozitoriju (`data/` je u `.gitignore`), nego se preuzimaju.

| skup | baza | upiti | learn (za k-means) | groundtruth | namjena |
|---|---:|---:|---:|---|---|
| SIFT10K (`siftsmall`) | 10.000 | 100 | 25.000 | 100 susjeda po upitu | razvoj, brze provjere; staje u keš |
| SIFT1M (`sift`) | 1.000.000 | 10.000 | 100.000 | 100 susjeda po upitu | sva konačna mjerenja |

- **Format:** `.fvecs` (za svaki vektor int32 `d`, pa `d` floatova) i `.ivecs` (isto, sa int32).
- **Dimenzija** je d = 128 = 16 × 8, pa AVX2 petlja od 8 floatova nema ostatak.
- **SIFT vrijednosti su cijeli brojevi 0–255** zapisani kao float. Kvadrat udaljenosti je zato cijeli broj, najviše 128 · 255² = 8.323.200, što je manje od 2²⁴. Do 2²⁴ float tačno predstavlja svaki cijeli broj, pa je **udaljenost tačna bez obzira na redoslijed sabiranja**. Na ovoj osobini počiva poređenje svih verzija na tačnu jednakost (vidi [odluke](06-odluke.md)).

## 1.5 Okruženje

| | |
|---|---|
| Operativni sistem | Windows 11 (bez WSL-a); kod je pisan prenosivo (macOS/Linux opisani u `implementacija/README.md`) |
| Kompajler | GCC iz MSYS2 UCRT64 (sekvencijalna faza GCC 16.2, SIMD/OpenMP/FAISS mjerenja GCC 13.2) |
| Build | CMake + Ninja; biblioteka `ann_core`, programi `prs_ann`, `ann_tests`, `ann_omp_tests` |
| Standard | C++20 |
| Zastavice | Release `-O3 -march=native`; cijeli projekat `-ffp-contract=off`; zastavice po fajlu za verzije udaljenosti; na MinGW-u statičko linkovanje |
| OpenMP | `libgomp` (GCC), statički linkovan; na macOS-u `libomp` |
| Python | samo za skripte (tabele, grafikoni, FAISS): numpy, matplotlib, faiss-cpu |

## 1.6 Računari

| računar | procesor | gdje je korišten |
|---|---|---|
| A (hhusic) | AMD Ryzen 5 5500U (Zen 2): 6 jezgara / 12 niti, L3 8 MB, 20 GB DDR4-3200 | razvoj i mjerenja sekvencijalne faze |
| B (khajdar1) | Intel Core i5-12500H (Alder Lake): **4 P-jezgra** sa hyper-threadingom (8 logičkih) + **8 E-jezgara** = 16 logičkih; L3 18 MB; 16 GB RAM | SIMD faza, VTune, OpenMP, raspoređivanje, FAISS |

Računar B je **hibridni procesor**: P-jezgra su jaka, a E-jezgra štedljiva i sporija (za skalarni kod jedno E-jezgro vrijedi oko pola P-jezgra, za AVX2 kod oko trećinu). To utiče na skaliranje i na izbor raspoređivanja (poglavlje 4). Brojke sa dva računara se **ne porede direktno**. Svaka faza poredi verzije izmjerene na istom računaru, u istoj seriji.

## 1.7 Kako je mjereno

- **Samo Release build.** Debug se nikad ne mjeri.
- **Mjerni okvir iz Lab 1** (`perf::measure`): jedno zagrijavanje, 5 ponavljanja, **medijan**. Rezultat se „troši” (kontrolni zbir), da ga kompajler ne izbaci.
- **Samo pretraga:** indeks se napravi jednom, sačuva na disk i za svako mjerenje učita. Tako sve verzije pretražuju **isti indeks**.
- **Napajanje:** laptop na punjaču. Na računaru B režim „Best performance” (SIMD faza je mjerena i u „Energy Saver”, uz kontrolno mjerenje, poglavlje 3). Na bateriji je ista pretraga na računaru A bila ~2,4× sporija.
- **Vezivanje niti:** na računaru B proces dobija **masku afiniteta** (`start /affinity`), da se zna na kojim jezgrima rade niti (redoslijed punjenja u poglavlju 4).
- **Ponavljanje pokretanja:** kad se razlike mjere u procentima, ista kombinacija se pokreće 3 puta, naizmjenično sa ostalim kombinacijama (raspoređivanje, FAISS). Isti program u razmaku od par minuta zna da varira 10–40 %.
- **Provjera ispravnosti uz svako mjerenje:** svaka brža verzija poredi rezultat sa sekvencijalnom referencom, za svih 1000 upita, ID po ID i udaljenost po udaljenost.

## 1.8 Mjere

| mjera | značenje |
|---|---|
| **Recall@10** | prosječan udio pravih 10 najbližih (iz groundtrutha) među vraćenih 10 |
| **tačan top-k** | broj upita kod kojih se svih k udaljenosti poklapa sa groundtruthom po pozicijama (otporno na jednake udaljenosti) |
| **QPS** | upita u sekundi |
| **ns po udaljenosti** | vrijeme / broj izračunatih udaljenosti (skenirani vektori + centroidi) |
| **GB/s (logički)** | skenirani bajtovi / vrijeme. Može biti veće od propusnosti RAM-a kad dio podataka dolazi iz keša |
| **ubrzanje S(n), efikasnost E(n)** | S(n) = T(1) / T(n), E(n) = S(n) / n |
| **Amdahl f, Karp–Flatt e** | procjena serijskog dijela; na hibridnom procesoru važe samo za jezgra iste snage |
| **imbalance faktor** | nlist · Σ\|Lᵢ\|² / N², kao u FAISS-u; 1 znači da su sve liste jednake |
