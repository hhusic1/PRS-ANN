# 7. Zaključak i ograničenja

## 7.1 Šta je pokazano

1. **Tačna, provjerena referenca.** Sekvencijalni IVF-Flat sa `nprobe = nlist` daje rezultat identičan brute-force-u. Sa `nprobe` 32 pronalazi 99,75 % pravih susjeda uz 13 % pregledane baze.
2. **Mjerenje je pokazalo šta optimizovati.** Početna verzija nije čekala memoriju, nego lanac zavisnih sabiranja i skalarni kod (2 takta i 7 instrukcija po elementu).
3. **SIMD je riješio računanje.** AVX2 + FMA sa više akumulatora je 2,4× brži iz RAM-a i 6× brži u kešu. Instrukcija po elementu je 8× manje.
4. **Poslije SIMD-a granica je memorija.** Jedno jezgro ne dobije više od ~14–19 GB/s, a računar ukupno ~45–48 GB/s.
5. **Manje bajtova i ponovna upotreba podataka probijaju zid.** `uint8` (bez gubitka za SIFT) čita 4× manje, a grupisanje upita po listi čita svaku listu jednom za sve upite. Na jednoj niti: 0,49–0,57 s umjesto 9,05 s.
6. **OpenMP dovodi do 85×.** Sa 16 niti najbrža verzija pretraži 1000 upita za 0,107 s, sa rezultatom identičnim referenci. Float verzije sa 16 niti stanu na zidu memorije (~720 upita u sekundi, bez obzira na SIMD).
7. **Na hibridnom procesoru najbolje je `dynamic` raspoređivanje sa komadom 1.** Liste su nejednake (najteža 2,5× prosjeka), a E-jezgra sporija (~1,7× kod računanja).
8. **U odnosu na FAISS** (Windows paket): isti rezultati sa istim listama. Float pretraga je jednaka ili brža (1,17× na jednoj niti, isto sa 16), a `uint8` sa grupisanjem 7,8–11,8× brža. FAISS je brži samo u izgradnji na jednoj niti (BLAS).

![Pregled](../docs/openmp/slike/13-pregled.svg)

## 7.2 Ograničenja

- **Dva računara.** Sekvencijalna faza je mjerena na AMD Ryzenu (računar A), a SIMD, OpenMP i FAISS na hibridnom Intelu (računar B). Brojke dva računara se ne porede direktno. Na procesoru sa jednakim jezgrima razlike između rasporeda bile bi manje.
- **Procjene, a ne mjerenja:**
  - „vrijednost” E-jezgra (0,3–0,5 P-jezgra);
  - trošak uzimanja komada pri `dynamic` (~0,1 µs);
  - „GB iz listi” u mjerenju broja blokova.

  Sve je navedeno kao procjena.
- **Šum mjerenja.** Isti program u razmaku od par minuta varira 10–40 % (propusnost memorije, raspored niti). Zato su ključni omjeri iz naizmjeničnih mjerenja.
- **Režim napajanja.** Prva SIMD mjerenja su u režimu Energy Saver. Kontrolno mjerenje u režimu Best performance potvrđuje iste zaključke.
- **Grupisanje upita traži paketnu obradu.** Ubrzava propusnost, ali ne i odgovor na jedan upit.
- **FAISS je generička Windows verzija bez AVX2.** Poređenje važi za FAISS kakav korisnik dobije na Windowsu, a ne za FAISS uopšte.
- **Rezultati su za SIFT podatke.** Tačna jednakost i `uint8` bez gubitka važe jer su vrijednosti cijeli brojevi 0–255. Za druge podatke (npr. vektore iz neuronskih mreža) radi samo float put, a poređenje bi trebalo uz toleranciju.

## 7.3 Šta nije urađeno (mogući nastavak)

- **Brži izbor listi.** Kod `uint8` verzija udaljenost do centroida se računa skalarno. Za velik `nlist` (4096) to postaje uporedivo sa skeniranjem. Moguće je vektorizovati „po centroidima” tako da rezultat ostane bit-identičan.
- **AVX-VNNI** (spaja množenje i sabiranje cjelobrojnih vrijednosti): rasteretio bi portove 0 i 1, koji su sada usko grlo jednog jezgra. Postoji samo na novijim Intel procesorima.
- **K-means kao množenje matrica** (BLAS, kao FAISS): brža izgradnja na jednoj niti.
- **Mjerenja na drugom procesoru** (npr. računar A, jednaka jezgra) i na Linuxu, uz FAISS sa AVX2.
- **Pretraga po fotografiji:** plan je u [`docs/pretraga-po-fotografiji.md`](../docs/pretraga-po-fotografiji.md). Fotografija sa mobitela daje SIFT vektore (OpenCV), naš indeks pronalazi najbliže, a glasanje vraća slike istog predmeta. Nije implementirano.
