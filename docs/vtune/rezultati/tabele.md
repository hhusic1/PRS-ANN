# Tabele (generisano)

Generisano skriptom `python implementacija/scripts/vtune/tabela.py scalar avx2x4`. Vremena su iz samostalnih mjerenja (bez VTune-a), uz Windows Energy Saver; tabele iz fajlova `*-best-performance.txt` su kontrolno mjerenje u režimu Best performance, a `*-razmotavanje.txt` eksperiment sa 8 i 16 akumulatora (Best performance, jedno pokretanje). VTune tabele za `scalar` i `avx2x4` su iz ponovljenog snimanja na neopterećenom računaru; izvještaji po funkcijama su sa `-inline-mode off`.

### Vrijeme pretrage (vremena-sift1m.txt)

| Varijanta | medijan (s) | QPS | ns po udaljenosti | GB/s | Recall@10 | ubrzanje |
|---|---|---|---|---|---|---|
| scalar | 11,735 | 85,2 | 89,6 | 5,7 | 0,9975 | 1,00× |
| scalar4 | 8,347 | 119,8 | 63,7 | 8,0 | 0,9975 | 1,41× |
| auto | 9,323 | 107,3 | 71,2 | 7,2 | 0,9975 | 1,26× |
| omp | 5,537 | 180,6 | 42,3 | 12,1 | 0,9975 | 2,12× |
| avx2 | 5,106 | 195,8 | 39,0 | 13,1 | 0,9975 | 2,30× |
| avx2x4 | 4,916 | 203,4 | 37,5 | 13,6 | 0,9975 | 2,39× |

### Vrijeme pretrage (vremena-sift10k-u-kesu.txt)

| Varijanta | medijan (s) | QPS | ns po udaljenosti | GB/s | Recall@10 | ubrzanje |
|---|---|---|---|---|---|---|
| scalar | 0,045 | 2228,3 | 87,1 | 5,8 | 1,0000 | 1,00× |
| scalar4 | 0,026 | 3801,9 | 51,0 | 9,9 | 1,0000 | 1,71× |
| auto | 0,030 | 3300,1 | 58,8 | 8,6 | 1,0000 | 1,48× |
| omp | 0,009 | 11227,4 | 17,3 | 29,3 | 1,0000 | 5,04× |
| avx2 | 0,009 | 11298,9 | 17,2 | 29,4 | 1,0000 | 5,07× |
| avx2x4 | 0,007 | 13505,4 | 14,4 | 35,2 | 1,0000 | 6,06× |

### Vrijeme pretrage (vremena-sift1m-best-performance.txt)

| Varijanta | medijan (s) | QPS | ns po udaljenosti | GB/s | Recall@10 | ubrzanje |
|---|---|---|---|---|---|---|
| scalar | 9,063 | 110,3 | 69,2 | 7,4 | 0,9975 | 1,00× |
| scalar4 | 6,416 | 155,9 | 49,0 | 10,4 | 0,9975 | 1,41× |
| auto | 7,100 | 140,8 | 54,2 | 9,4 | 0,9975 | 1,28× |
| omp | 3,978 | 251,4 | 30,4 | 16,8 | 0,9975 | 2,28× |
| avx2 | 3,667 | 272,7 | 28,0 | 18,3 | 0,9975 | 2,47× |
| avx2x4 | 3,590 | 278,6 | 27,4 | 18,7 | 0,9975 | 2,52× |

### Vrijeme pretrage (vremena-sift10k-u-kesu-best-performance.txt)

| Varijanta | medijan (s) | QPS | ns po udaljenosti | GB/s | Recall@10 | ubrzanje |
|---|---|---|---|---|---|---|
| scalar | 0,030 | 3348,4 | 57,9 | 8,7 | 1,0000 | 1,00× |
| scalar4 | 0,019 | 5220,6 | 37,2 | 13,6 | 1,0000 | 1,56× |
| auto | 0,021 | 4755,4 | 40,8 | 12,4 | 1,0000 | 1,42× |
| omp | 0,007 | 13845,7 | 14,0 | 36,1 | 1,0000 | 4,14× |
| avx2 | 0,006 | 15612,1 | 12,4 | 40,7 | 1,0000 | 4,66× |
| avx2x4 | 0,006 | 17550,3 | 11,1 | 45,7 | 1,0000 | 5,24× |

### Vrijeme pretrage (vremena-sift1m-razmotavanje.txt)

| Varijanta | medijan (s) | QPS | ns po udaljenosti | GB/s | Recall@10 | ubrzanje |
|---|---|---|---|---|---|---|
| scalar | 11,437 | 87,4 | 87,3 | 5,9 | 0,9975 | 1,00× |
| scalar4 | 7,536 | 132,7 | 57,5 | 8,9 | 0,9975 | 1,52× |
| scalar8 | 6,054 | 165,2 | 46,2 | 11,1 | 0,9975 | 1,89× |
| scalar16 | 6,619 | 151,1 | 50,5 | 10,1 | 0,9975 | 1,73× |
| avx2 | 3,147 | 317,8 | 24,0 | 21,3 | 0,9975 | 3,63× |
| avx2x4 | 3,136 | 318,9 | 23,9 | 21,4 | 0,9975 | 3,65× |
| avx2x8 | 3,017 | 331,4 | 23,0 | 22,2 | 0,9975 | 3,79× |
| avx2x16 | 3,325 | 300,7 | 25,4 | 20,1 | 0,9975 | 3,44× |

### Vrijeme pretrage (vremena-sift10k-u-kesu-razmotavanje.txt)

| Varijanta | medijan (s) | QPS | ns po udaljenosti | GB/s | Recall@10 | ubrzanje |
|---|---|---|---|---|---|---|
| scalar | 0,031 | 3228,5 | 60,1 | 8,4 | 1,0000 | 1,00× |
| scalar4 | 0,018 | 5605,7 | 34,6 | 14,6 | 1,0000 | 1,74× |
| scalar8 | 0,019 | 5268,2 | 36,8 | 13,7 | 1,0000 | 1,63× |
| scalar16 | 0,025 | 3960,9 | 49,0 | 10,3 | 1,0000 | 1,23× |
| avx2 | 0,006 | 16698,1 | 11,6 | 43,5 | 1,0000 | 5,17× |
| avx2x4 | 0,006 | 16888,3 | 11,5 | 44,0 | 1,0000 | 5,23× |
| avx2x8 | 0,005 | 20664,1 | 9,4 | 53,9 | 1,0000 | 6,40× |
| avx2x16 | 0,007 | 13350,7 | 14,5 | 34,8 | 1,0000 | 4,14× |

### Udio CPU vremena (hotspots)

| Varijanta | funkcija udaljenosti % | IvfFlatSeq::search % |
|---|---|---|
| scalar | 93,6 | 2,4 |
| avx2x4 | 86,4 | 5,1 |

### Top-down metrike funkcije udaljenosti (uarch-exploration, P-jezgro)

| Metrika | scalar | avx2x4 |
|---|---|---|
| CPI | 0,278 | 0,849 |
| Retiring % | 68,9 | 24,6 |
| — FP Scalar % | 36,4 | 0,7 |
| — FP Vector % | 0,0 | 37,9 |
| Front-End Bound % | 15,3 | 4,9 |
| Bad Speculation % | 6,0 | 1,3 |
| Back-End Bound % | 9,8 | 69,2 |
| — Memory Bound % | 6,1 | 41,9 |
| —— L1 Bound % | 1,4 | 0,1 |
| —— L3 Bound % | 2,6 | 7,1 |
| —— DRAM Bound % | 4,3 | 43,6 |
| — Core Bound % | 3,7 | 27,2 |
| Vector Capacity Usage % | 6,2 | 48,2 |

### Takti i instrukcije po elementu

| Metrika | scalar | avx2x4 |
|---|---|---|
| taktova po elementu | 1,98 | 0,75 |
| instrukcija po elementu | 7,12 | 0,89 |

### Memorija (memory-access)

| Metrika | scalar | avx2x4 |
|---|---|---|
| Memory Bound funkcije % | 5,6 | 42,2 |
| DRAM Bound funkcije % | 4,1 | 43,0 |
| DRAM GB/s, prosjek (sistem) | 15,0 | 22,1 |
| DRAM GB/s, izmjereni max (sistem) | 28,1 | 29,8 |
| DRAM GB/s, max platforme | 44,0 | 45,0 |

