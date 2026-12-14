# 5. Poređenje sa FAISS-om

FAISS (Meta) je najpoznatija biblioteka za pretragu najbližih susjeda, a `IndexIVFFlat` je njena verzija istog algoritma koji smo implementirali. Poređenje odgovara na dva pitanja:
1. **Da li naša implementacija daje isti rezultat** kao priznata biblioteka?
2. **Koliko smo brzi** u odnosu na nju pri istim uslovima?

Detaljni radni izvještaj: [`docs/faiss/izvjestaj.md`](../docs/faiss/izvjestaj.md). Skripte: `implementacija/scripts/faiss/`.

## 5.1 Postavka

- **Računar B, isti uslovi kao OpenMP faza:** Best performance, na punjaču, iste maske afiniteta (1 = P-jezgro, 4 = sva P-jezgra, 8 = 4 P + 4 E, 16 = sva).
- **FAISS:** `faiss-cpu` 1.16.1 sa PyPI (zvanični paket za Windows), poziva se iz Pythona. U C++ projekat se ne linkuje.
- **SIFT1M, `nlist` 256, prvih 1000 upita, k = 10,** `nprobe` 1, 8, 32 i 128.

Mjerena su tri FAISS indeksa:

| ime | šta je |
|---|---|
| `faiss` | `IndexIVFFlat` koji sam uči k-means i puni liste |
| **`faiss-nasi`** | `IndexIVFFlat` sa **našim centroidima i našim listama** iz sačuvanog indeksa (upisanim preko `invlists.add_entries`). **Glavno poređenje:** liste su iste, pa je razlika samo u pretrazi |
| `faiss-sq8` | `IndexIVFScalarQuantizer`, `QT_8bit_direct`, `by_residual = False`: FAISS-ov način da čuva `uint8`, sa našim listama |

**Naizmjenično mjerenje.** Isti program u razmaku od par minuta varira i do 40 %, jer se mijenja propusnost memorije računara. Zato su `faiss-nasi` i naše tri varijante mjereni **naizmjenično**: 3 kruga, u svakom krugu redom `mem-bench`, `faiss-nasi`, `avx2x4`, `u8avx2b`, `u8avx2bq-liste`, svaki u svom procesu. Svi omjeri u zaključcima su iz tog mjerenja.

## 5.2 Šta je FAISS na ovom računaru

Prije mjerenja je provjereno šta tačno radi instalirani FAISS:
- **Paket za Windows je generička verzija, bez AVX2.** Funkcija L2 udaljenosti koristi SSE: 4 floata po instrukciji, 2 akumulatora, bez FMA. Za 16 dimenzija treba 12 aritmetičkih instrukcija, a naš `avx2x4` treba 4.
- **Jedino BLAS (OpenBLAS) ima AVX2 + FMA.** FAISS ga koristi za proračune „mnogo prema mnogo”: k-means, punjenje listi i izbor listi kad je upita dovoljno.
- **Pretraga je podijeljena statički:** upiti se podijele na jednake uzastopne dijelove po nitima, kao naše `static` raspoređivanje.

## 5.3 Ispravnost: isti rezultati

| `nprobe` | Recall@10, naš kod | Recall@10, `faiss-nasi` | skenirano po upitu (isto za oba) |
|---:|---:|---:|---:|
| 1 | 0,4722 | 0,4722 | 4.251 |
| 8 | 0,9324 | 0,9324 | 33.808 |
| 32 | 0,9975 | 0,9975 | 130.769 |
| 128 | 0,9994 | 0,9994 | 492.917 |

**Sa istim listama FAISS daje isti recall i skenira isti broj vektora kao naš kod.** To je nezavisna potvrda da je naša implementacija tačna. FAISS sa svojim k-meansom (`faiss`) ima malo drugačije brojke (npr. 0,9983 pri `nprobe` 32), jer ima druge centroide. To je razlika u k-meansu, a ne u pretrazi.

## 5.4 Brzina u istim uslovima

`nprobe` 32, medijan 3 kruga naizmjeničnog mjerenja:

| | 1 nit (P-jezgro) | 16 niti |
|---|---:|---:|
| FAISS `faiss-nasi` | 4,465 s | 1,548 s |
| naš `avx2x4` (float) | 3,830 s → **1,17× brži** | 1,533 s → **1,01× (isto)** |
| naš `u8avx2b` (`uint8`) | 1,531 s → **2,92×** | 0,352 s → **4,40×** |
| naš `u8avx2bq-liste` | 0,571 s → **7,82×** | 0,132 s → **11,76×** |

![Omjer FAISS / naš](../docs/faiss/slike/04-omjer.svg)

**Zašto:**
- **1 nit, float:** liste i bajtovi su isti, pa razlika dolazi iz same funkcije udaljenosti. FAISS-ova SSE petlja ima 3× više instrukcija po bajtu, pa jedno jezgro šalje zahtjeve prema memoriji sporije: iskoristi 82–84 % propusnosti, a `avx2x4` 91–95 %. Omjer 95/82 = 1,16 je skoro tačno izmjereni omjer vremena (1,17).
- **16 niti, float:** obje verzije čitaju ~43 GB/s, koliko memorija računara daje. Na zidu memorije brža funkcija udaljenosti više ne pomaže, pa su jednake.
- **`uint8`:** naš kod čita 4× manje bajtova i računa cjelobrojnim AVX2 instrukcijama.
- **`u8avx2bq-liste`:** uz to svaka lista se čita jednom za sve upite koji je traže (pri `nprobe` 32 u prosjeku 125 upita po listi). FAISS `IndexIVFFlat` obrađuje upit po upit, pa se lista od ~2 MB iz RAM-a čita posebno za svaki upit koji je traži.

## 5.5 FAISS `uint8` (SQ8)

FAISS-ov `uint8` indeks je u ovoj (generičkoj) verziji **skalarna petlja**: za svaku komponentu pretvori bajt u float, oduzme i kvadrira. Na jednoj niti čita 1,9 GB/s, isto kao naša skalarna `u8`. **Sporiji je i od FAISS float verzije** pri svakom broju niti, a naš `u8avx2b` je od njega **5,9–6,7× brži**.

## 5.6 Izgradnja indeksa

| niti | FAISS k-means | naš k-means (`avx2x4`) | FAISS punjenje listi | naše punjenje (`avx2x4`) |
|---:|---:|---:|---:|---:|
| 1 | 3,03 s | 5,95 s | 1,69 s | 2,49 s |
| 16 | 1,41 s | 1,02 s | 0,72 s | 0,44 s |

![Izgradnja](../docs/faiss/slike/06-izgradnja.svg)

- **Na jednoj niti FAISS je 2× brži.** Dodjelu tačaka centroidima računa kao množenje matrica (‖x − c‖² = ‖x‖² + ‖c‖² − 2·x·c) kroz OpenBLAS, koji ima AVX2 + FMA i svaku učitanu vrijednost koristi više puta (~59 GFLOP/s). Naš k-means računa par po par (~27 GFLOP/s).
- **Sa 16 niti je naš brži:** FAISS-ova dodjela sa 16 niti ubrza samo 2,2×. Prema izvornom kodu (nije profilisano), FAISS radi u blokovima od 4.096 tačaka, sa posebnim pozivom BLAS-a i matricom udaljenosti u memoriji za svaki blok. Naš k-means ima jednu paralelnu petlju po iteraciji.

## 5.7 Šta poređenje znači

- **Ispravnost:** isti rezultati kao FAISS sa istim listama.
- **Float pretraga:** naš kod je sa jednom niti brži od FAISS-a kakav se dobija na Windowsu, a sa 16 niti su isti, jer obje verzije čitaju koliko memorija daje.
- **Naša prednost je u formatu podataka i redoslijedu obrade,** ne u funkciji udaljenosti: `uint8` (4× manje bajtova, bez gubitka za SIFT) i obrada po listama (lista se čita jednom za sve upite).
- **FAISS je bolji u izgradnji na jednoj niti** zbog BLAS-a. Dodjela tačaka preko množenja matrica je ideja za naš k-means (nije urađeno).
- **Pošteno ograničenje:** dio prednosti dolazi od toga što FAISS paket za Windows nema AVX2. Na Linuxu isti paket bira AVX2/AVX-512 pri pokretanju, pa bi FAISS bio brži na jednoj niti i u SQ8. Sa 16 niti float bi očekivano ostao na istom zidu memorije. To nije mjereno.

## 5.8 Odluke i obrazloženja

- **FAISS dobija naše centroide i naše liste** (`faiss-nasi`). Ako bi FAISS učio svoj k-means, liste bi bile drugačije, pa bi razlika u vremenu miješala k-means i pretragu. Ovako se poredi samo pretraga.
- **`QT_8bit_direct` sa `by_residual = False` za `uint8`.** Ovaj način čuva bajtove 0–255 bez gubitka, kao naš `uint8`. Podrazumijevano FAISS kodira razliku vektora od centroida, a ona nije cijeli broj 0–255.
- **Naizmjenično mjerenje za omjere.** Brzina istog programa se mijenja u roku od minuta, pa bi omjeri iz odvojenih serija bili netačni.
- **Iste maske afiniteta i isti broj niti** (`faiss.omp_set_num_threads`, `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`). Na hibridnom procesoru brzina zavisi od toga gdje niti rade.
- **Provjera FAISS builda prije mjerenja.** Bez toga se ne bi znalo da Windows paket nema AVX2, i rezultat bi se pogrešno protumačio kao „naš kod je bolji od FAISS-a uopšte”.
