# Faza 4: tabele (FAISS i kontrola)

Pravi `implementacija/scripts/faiss/grafikoni_faiss.py` iz [`faiss.txt`](faiss.txt). 1000 upita, k = 10, nlist 256; medijan 5 ponavljanja poslije zagrijavanja; maske afiniteta po redoslijedu punjenja (1 = P, 4 = P, 8 = 4 P + 4 E, 16 = sva jezgra).

Zaglavlje mjerenja:

    serija faiss, skup sift, 2026-12-13 14:51
    faiss 1.16.1, numpy 2.5.5, Python 3.13.1
    faiss SIMD nivo NONE, dinamicki odabir False, kompajlirani nivoi 0b1, opcije ''
    biblioteke uz faiss: libopenblas.dll, msvcp140.dll, vcomp140.dll
    racunar: Energy Saver Disabled, napajanje Adequate, rezim Best performance
    pozadina (CPU sekundi u 2 s): audiodg 0.27, opera 0.2, opera 0.14
    16 niti: prvo mjerenje (15:07-15:09) odbaceno, jer je u 15:08 na racunaru pokrenut drugi posao (5 procesa po ~100 % jezgra); ponovljeno ispod kad je racunar opet miran
    dopisano: FAISS 16 niti, 2026-12-13 15:22
    racunar: Energy Saver Disabled, napajanje Adequate, rezim Best performance
    pozadina (CPU sekundi u 2 s): opera 0.28, opera 0.27, powershell 0.22
    racunar na kraju: Energy Saver Disabled, napajanje Adequate, rezim Best performance
    pozadina na kraju (CPU sekundi u 2 s): opera 0.34, opera 0.3, stremio 0.19
    dopisano: kontrola prs_ann.exe, 2026-12-13 15:25
    racunar: Energy Saver Disabled, napajanje Adequate, rezim Best performance
    pozadina (CPU sekundi u 2 s): stremio 0.45, opera 0.28, opera 0.23
    racunar na kraju: Energy Saver Disabled, napajanje Adequate, rezim Best performance
    pozadina na kraju (CPU sekundi u 2 s): opera 0.19, opera 0.17, audiodg 0.16
    dopisano: FAISS k-means (Clustering.iteration_stats), 2026-12-13 15:33
    racunar: Energy Saver Disabled, napajanje Adequate, rezim Best performance
    pozadina (CPU sekundi u 2 s): powershell 0.73, opera 0.17, audiodg 0.17
    racunar na kraju: Energy Saver Disabled, napajanje Adequate, rezim Best performance
    pozadina na kraju (CPU sekundi u 2 s): opera 0.25, audiodg 0.2, opera 0.19

## 1. nprobe 32: vrijeme (s) po broju niti

| implementacija | vektori | 1 niti | 4 niti | 8 niti | 16 niti | S(16) | recall@10 | skenirano po upitu |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `faiss` | float32 | 4,441 | 1,790 | 1,613 | 1,651 | 2,69× | 0,9983 | 129 329 |
| `faiss-nasi` | float32 | 4,496 | 1,785 | 1,684 | 1,681 | 2,67× | 0,9975 | 130 769 |
| `faiss-sq8` | uint8 | 8,833 | 2,691 | 2,407 | 1,863 | 4,74× | 0,9975 | 130 769 |
| `avx2x4` | float32 | 5,080 | 1,670 | 1,651 | 1,469 | 3,46× | 0,9975 | 130 769 |
| `u8avx2b` | uint8 | 1,506 | 0,456 | 0,357 | 0,314 | 4,79× | 0,9975 | 130 769 |
| `u8avx2bq-liste` | uint8 | 0,551 | 0,219 | 0,162 | 0,120 | 4,61× | 0,9975 | 130 769 |

## 2. Koliko je naša varijanta brža od FAISS-a (isti broj niti, nprobe 32)

Omjer vremena T(FAISS) / T(naša); > 1 znači da je naša brža.

| niti | `avx2x4` / `faiss-nasi` | `u8avx2b` / `faiss-sq8` | `u8avx2b` / `faiss-nasi` | `u8avx2bq-liste` / `faiss-nasi` | `faiss` (svoj k-means) / `faiss-nasi` |
|---:|---:|---:|---:|---:|---:|
| 1 | 0,89× | 5,87× | 2,99× | 8,15× | 0,99× |
| 4 | 1,07× | 5,90× | 3,91× | 8,15× | 1,00× |
| 8 | 1,02× | 6,74× | 4,71× | 10,42× | 0,96× |
| 16 | 1,14× | 5,93× | 5,35× | 14,05× | 0,98× |

## 3. QPS po nprobe i broju niti

**`faiss`** (FAISS IVFFlat (svoj k-means))

| nprobe | recall@10 | skenirano | 1 niti | 4 niti | 8 niti | 16 niti |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0,4947 | 4 337 | 6 469 | 13 283 | 15 427 | 18 320 |
| 8 | 0,9379 | 33 510 | 868 | 1 514 | 2 285 | 2 421 |
| 32 | 0,9983 | 129 329 | 225 | 559 | 620 | 606 |
| 128 | 0,9994 | 494 811 | 58 | 150 | 157 | 163 |

**`faiss-nasi`** (FAISS IVFFlat (naše liste))

| nprobe | recall@10 | skenirano | 1 niti | 4 niti | 8 niti | 16 niti |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0,4722 | 4 251 | 5 936 | 16 694 | 15 591 | 17 919 |
| 8 | 0,9324 | 33 808 | 750 | 2 157 | 2 217 | 2 319 |
| 32 | 0,9975 | 130 769 | 222 | 560 | 594 | 595 |
| 128 | 0,9994 | 492 917 | 63 | 150 | 157 | 155 |

**`faiss-sq8`** (FAISS SQ8 direct (naše liste))

| nprobe | recall@10 | skenirano | 1 niti | 4 niti | 8 niti | 16 niti |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0,4722 | 4 251 | 3 462 | 10 718 | 10 157 | 15 818 |
| 8 | 0,9324 | 33 808 | 439 | 1 421 | 1 570 | 2 104 |
| 32 | 0,9975 | 130 769 | 113 | 372 | 415 | 537 |
| 128 | 0,9994 | 492 917 | 30 | 96 | 133 | 150 |

**`avx2x4`** (avx2x4 (float))

| nprobe | recall@10 | skenirano | 1 niti | 4 niti | 8 niti | 16 niti |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0,4722 | 4 251 | 5 912 | 18 083 | 19 598 | 21 037 |
| 8 | 0,9324 | 33 808 | 763 | 2 344 | 2 501 | 2 572 |
| 32 | 0,9975 | 130 769 | 197 | 599 | 606 | 681 |
| 128 | 0,9994 | 492 917 | 55 | 155 | 156 | 178 |

**`u8avx2b`** (u8avx2b (uint8))

| nprobe | recall@10 | skenirano | 1 niti | 4 niti | 8 niti | 16 niti |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0,4722 | 4 251 | 14 898 | 46 242 | 57 182 | 70 077 |
| 8 | 0,9324 | 33 808 | 2 485 | 8 500 | 10 846 | 12 345 |
| 32 | 0,9975 | 130 769 | 664 | 2 192 | 2 800 | 3 182 |
| 128 | 0,9994 | 492 917 | 170 | 567 | 591 | 778 |

**`u8avx2bq-liste`** (u8avx2bq-liste (uint8, po listama))

| nprobe | recall@10 | skenirano | 1 niti | 4 niti | 8 niti | 16 niti |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0,4722 | 4 251 | 17 838 | 70 392 | 87 972 | 94 182 |
| 8 | 0,9324 | 33 808 | 6 040 | 16 201 | 22 280 | 27 704 |
| 32 | 0,9975 | 130 769 | 1 813 | 4 567 | 6 190 | 8 358 |
| 128 | 0,9994 | 492 917 | 504 | 1 447 | 1 951 | 2 424 |

## 4. Logički protok (GB/s), nprobe 32

Skenirani bajtovi (vektori po upitu × 128 × 4 B za float, × 1 B za uint8) / vrijeme; `mem-bench` je čisto čitanje memorije (7. 12.).

| niti | `mem-bench` | `faiss` | `faiss-nasi` | `faiss-sq8` | `avx2x4` | `u8avx2b` | `u8avx2bq-liste` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 18,4 | 14,9 | 14,9 | 1,9 | 13,2 | 11,1 | 30,4 |
| 4 | 40,7 | 37,0 | 37,5 | 6,2 | 40,1 | 36,7 | 76,4 |
| 8 | 43,6 | 41,0 | 39,8 | 7,0 | 40,6 | 46,9 | 103,6 |
| 16 | 44,1 | 40,1 | 39,8 | 9,0 | 45,6 | 53,3 | 139,9 |

## 5. FAISS: udio grubog kvantizatora u vremenu pretrage

`indexIVF_stats.quantization_time / search_time` (zbir po nitima, iz zagrijavanja).

| indeks | nprobe | 1 niti | 4 niti | 8 niti | 16 niti |
|---|---:|---:|---:|---:|---:|
| `faiss` | 1 | 0,9 % | 1,2 % | 1,1 % | 2,1 % |
| `faiss` | 8 | 0,2 % | 0,4 % | 0,2 % | 0,2 % |
| `faiss` | 32 | 0,1 % | 0,1 % | 0,1 % | 0,1 % |
| `faiss` | 128 | 0,1 % | 0,1 % | 0,0 % | 0,1 % |
| `faiss-nasi` | 1 | 1,1 % | 1,2 % | 1,7 % | 2,3 % |
| `faiss-nasi` | 8 | 0,6 % | 0,3 % | 0,3 % | 0,2 % |
| `faiss-nasi` | 32 | 0,1 % | 0,1 % | 0,1 % | 0,1 % |
| `faiss-nasi` | 128 | 0,1 % | 0,1 % | 0,0 % | 0,0 % |
| `faiss-sq8` | 1 | 0,4 % | 0,8 % | 1,1 % | 0,9 % |
| `faiss-sq8` | 8 | 0,1 % | 0,2 % | 0,2 % | 0,2 % |
| `faiss-sq8` | 32 | 0,1 % | 0,1 % | 0,1 % | 0,1 % |
| `faiss-sq8` | 128 | 0,0 % | 0,0 % | 0,0 % | 0,1 % |

## 6. Izgradnja: k-means (train) i punjenje listi (add)

FAISS: `train` na 100.000 vektora (25 iteracija, sve tačke), `add` 1.000.000, jedno mjerenje po broju niti. Naše: `build-bench`, k-means sa `scalar` udaljenošću (bit-identičan sekvencijalnom), `static`, medijan 2 ponavljanja (7. 12.); `avx2x4` k-means samo za 1 i 16 niti, pod punom maskom.

| niti | FAISS train s | FAISS add s | naš k-means `scalar` s | naš add s | naš k-means `avx2x4` s | naš add (`avx2x4`) s | FAISS recall@10 (nprobe 32) | FAISS imbalance |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3,029 | 1,692 | 41,741 | 16,008 | 5,946 | 2,493 | 0,9983 | 1,0953 |
| 4 | 1,547 | 1,004 | 10,992 | 4,120 |  |  | 0,9983 | 1,0953 |
| 8 | 1,817 | 0,807 | 9,645 | 3,340 |  |  | 0,9983 | 1,0953 |
| 16 | 1,408 | 0,723 | 6,378 | 2,489 | 1,017 | 0,438 | 0,9983 | 1,0953 |

FAISS k-means razložen (`faiss.Clustering`, ista podešavanja; `iteration_stats`: `time` i `time_search` zbirno za 25 iteracija). Pretraga = dodjela tačaka najbližem centroidu (`IndexFlatL2.search`, BLAS `sgemm` + izbor najmanjeg); ostalo = računanje novih centroida i ostatak iteracije.

| niti | ukupno s | pretraga s | ostalo s | udio pretrage |
|---:|---:|---:|---:|---:|
| 1 | 2,989 | 2,772 | 0,169 | 94 % |
| 4 | 1,889 | 1,710 | 0,135 | 93 % |
| 8 | 1,619 | 1,471 | 0,097 | 94 % |
| 16 | 1,409 | 1,243 | 0,097 | 93 % |

## 7. Isti uslovi: FAISS i naše varijante naizmjenično (nprobe 32)

[`naizmjenicno.txt`](naizmjenicno.txt): 3 kruga; u svakom krugu, za 1 pa 16 niti, redom `mem-bench`, `faiss-nasi` i naše tri varijante, svaki u svom procesu sa istom maskom. Vrijeme je medijan 5 ponavljanja u krugu; u tabeli medijan krugova, u zagradi najmanje–najveće.

| | 1 nit (P-jezgro) | 16 niti | S(16) |
|---|---:|---:|---:|
| `faiss-nasi` s | 4,465 (4,308–5,649) | 1,548 (1,540–1,552) | 2,88× |
| `avx2x4` s | 3,830 (3,728–5,204) | 1,533 (1,527–1,580) | 2,50× |
| `u8avx2b` s | 1,531 (1,487–1,592) | 0,352 (0,341–0,368) | 4,36× |
| `u8avx2bq-liste` s | 0,571 (0,559–0,574) | 0,132 (0,119–0,150) | 4,34× |
| `mem-bench` GB/s | 18,3 (14,1–18,8) | 41,9 (41,0–42,0) | |

| omjer T(FAISS) / T(naša) | 1 nit | 16 niti |
|---|---:|---:|
| `faiss-nasi` / `avx2x4` | 1,17× | 1,01× |
| `faiss-nasi` / `u8avx2b` | 2,92× | 4,40× |
| `faiss-nasi` / `u8avx2bq-liste` | 7,82× | 11,76× |

## 8. Kontrola: naše varijante danas i 7. 12. (nprobe 32, iste maske)

| varijanta | 1 niti danas / 7. 12. | 4 niti danas / 7. 12. | 8 niti danas / 7. 12. | 16 niti danas / 7. 12. |
|---|---:|---:|---:|---:|
| `avx2x4` | 5,080 / 3,463 | 1,670 / 1,565 | 1,651 / 1,429 | 1,469 / 1,388 |
| `u8avx2b` | 1,506 / 1,201 | 0,456 / 0,413 | 0,357 / 0,362 | 0,314 / 0,300 |
| `u8avx2bq-liste` | 0,551 / 0,574 | 0,219 / 0,148 | 0,162 / 0,131 | 0,120 / 0,107 |
