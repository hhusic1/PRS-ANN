# VTune OpenMP faze, samo pretraga

Generisano skriptom `implementacija/scripts/openmp/vtune_pretraga.py` iz sirovih rezultata `vtune.ps1`.
Prozor: sredina pretrage (90 % trajanja zagrijavanja i ponavljanja), bez učitavanja podataka i indeksa.
8 niti = maska FF (4 P-jezgra × 2 hyper-threading niti), 16 niti = maska FFFF (sva logička jezgra).

## Iskorištenost jezgara (CPU vrijeme programa / trajanje prozora)

| varijanta | niti | threading | hotspots | uarch | spin+overhead % CPU | čekanje s | prozor s |
|---|---:|---:|---:|---:|---:|---:|---:|
| `avx2x4` | 8 | 7,56 | 7,10 | 7,27 | 0,05 | 0,13 | 9,78 |
| `avx2x4` | 16 | 14,44 | 10,28 | 12,44 | 0,28 | 0,63 | 9,47 |
| `u8avx2b` | 8 | 7,65 | 7,35 | 7,46 | 0,26 | 0,36 | 9,33 |
| `u8avx2b` | 16 | 14,82 | 14,15 | 13,26 | 1,17 | 1,16 | 7,65 |
| `u8avx2bq` | 8 | 7,31 | 6,84 | 6,93 | 3,22 | 3,40 | 7,97 |
| `u8avx2bq` | 16 | 13,40 | 12,91 | 13,19 | 5,15 | 16,22 | 8,22 |
| `u8avx2bq-liste` | 8 | 7,39 | 7,00 | 7,28 | 1,90 | 1,45 | 7,65 |
| `u8avx2bq-liste` | 16 | 13,68 | 13,03 | 12,05 | 6,14 | 13,60 | 8,91 |

## Mikroarhitektura (uarch-exploration, % slotova P-jezgara)

| varijanta | niti | Retiring | Front-End | Back-End | Memory Bound | L3 Bound | DRAM Bound | Core Bound | CPI P | CPI E | udio E ciklusa % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `avx2x4` | 8 | 16,5 | 7,6 | 73,5 | 60,9 | 8,2 | 65,9 | 12,6 | 2,32 | 0,00 | 0,0 |
| `avx2x4` | 16 | 9,4 | 5,5 | 82,8 | 74,0 | 8,7 | 72,0 | 8,8 | 4,18 | 3,20 | 42,1 |
| `u8avx2b` | 8 | 32,6 | 8,5 | 57,3 | 42,1 | 23,9 | 30,2 | 15,2 | 1,16 | 0,00 | 0,0 |
| `u8avx2b` | 16 | 29,4 | 8,5 | 61,4 | 47,8 | 25,8 | 33,0 | 13,6 | 1,35 | 1,41 | 46,9 |
| `u8avx2bq` | 8 | 70,5 | 12,4 | 13,3 | 6,8 | 4,7 | 5,8 | 6,5 | 0,51 | 0,00 | 0,0 |
| `u8avx2bq` | 16 | 62,0 | 11,0 | 24,8 | 14,8 | 11,4 | 11,2 | 10,0 | 0,60 | 0,73 | 43,8 |
| `u8avx2bq-liste` | 8 | 76,3 | 12,4 | 7,9 | 3,4 | 2,7 | 3,4 | 4,5 | 0,47 | 0,00 | 0,0 |
| `u8avx2bq-liste` | 16 | 76,7 | 12,6 | 4,8 | 1,4 | 1,0 | 2,4 | 3,3 | 0,45 | 0,66 | 44,9 |

## Memorija (memory-access)

DRAM = brojači memorijskog kontrolera (cijeli računar) u prozoru; logički = bajtovi koje pretraga obradi (isto snimanje, pod VTune-om).

| varijanta | niti | DRAM čitanje GB/s | DRAM ukupno GB/s | logički GB/s | iz DRAM-a % | P Memory Bound % | P L3 Bound % | P DRAM Bound % | E Memory Bound % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `avx2x4` | 8 | 36,5 | 38,1 | 31,9 | 115 | 55,8 | 8,1 | 60,5 | 0,0 |
| `avx2x4` | 16 | 41,9 | 43,1 | 38,5 | 109 | 59,4 | 8,1 | 64,2 | 4,5 |
| `u8avx2b` | 8 | 38,8 | 40,4 | 37,9 | 102 | 43,9 | 25,1 | 30,2 | 0,0 |
| `u8avx2b` | 16 | 36,5 | 37,2 | 42,1 | 87 | 37,6 | 23,6 | 26,8 | 5,2 |
| `u8avx2bq` | 8 | 16,9 | 17,4 | 81,6 | 21 | 8,8 | 6,3 | 7,8 | 0,0 |
| `u8avx2bq` | 16 | 24,9 | 25,5 | 59,8 | 42 | 17,3 | 14,0 | 13,2 | 4,2 |
| `u8avx2bq-liste` | 8 | 8,1 | 8,6 | 93,2 | 9 | 3,8 | 3,4 | 3,6 | 0,0 |
| `u8avx2bq-liste` | 16 | 5,5 | 6,2 | 75,0 | 7 | 2,4 | 2,5 | 2,6 | 1,2 |
