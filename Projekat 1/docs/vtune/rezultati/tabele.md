# Tabele (generisano)

Generisano skriptom `python implementacija/scripts/vtune/tabela.py scalar scalar4 scalar8 scalar16 avx2 avx2x4 avx2x8 avx2x16 u8avx2 u8avx2b u8avx2bq`. Vremena su iz samostalnih mjerenja (bez VTune-a), uz Windows Energy Saver; tabele iz fajlova `*-best-performance.txt` su kontrolno mjerenje u režimu Best performance, `*-razmotavanje.txt` eksperiment sa 8 i 16 akumulatora, `*-u8.txt` uint8 vektori, a `*-u8blok.txt` blok-jezgro i grupisanje upita (sve Best performance, svaki fajl jedno pokretanje).

VTune: `scalar` i `avx2x4` su iz ponovljenog snimanja na neopterećenom računaru (Energy Saver), `scalar4` i `avx2` iz ranijeg snimanja na opterećenom računaru (Energy Saver), a ostale varijante iz snimanja u režimu Best performance (prosječna frekvencija ~4 GHz umjesto ~2,8–3,2 GHz); `u8avx2b` i `u8avx2bq` sa 12 ponavljanja. Izvještaji po funkcijama su sa `-inline-mode off`. Za uint8 varijante kolona FP Vector je 0, jer jezgro koristi cjelobrojne vektorske operacije.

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

### Vrijeme pretrage (vremena-sift1m-u8.txt)

| Varijanta | medijan (s) | QPS | ns po udaljenosti | GB/s | Recall@10 | ubrzanje |
|---|---|---|---|---|---|---|
| scalar | 8,734 | 114,5 | 66,7 | 7,7 | 0,9975 | 1,00× |
| avx2x4 | 3,341 | 299,3 | 25,5 | 20,0 | 0,9975 | 2,61× |
| avx2x8 | 3,499 | 285,8 | 26,7 | 19,1 | 0,9975 | 2,50× |
| u8 | 7,397 | 135,2 | 56,5 | 2,3 | 0,9975 | 1,18× |
| u8avx2 | 1,361 | 734,7 | 10,4 | 12,3 | 0,9975 | 6,42× |

### Vrijeme pretrage (vremena-sift10k-u-kesu-u8.txt)

| Varijanta | medijan (s) | QPS | ns po udaljenosti | GB/s | Recall@10 | ubrzanje |
|---|---|---|---|---|---|---|
| scalar | 0,030 | 3318,0 | 58,5 | 8,6 | 1,0000 | 1,00× |
| avx2x4 | 0,005 | 22089,4 | 8,8 | 57,6 | 1,0000 | 6,66× |
| avx2x8 | 0,005 | 21187,3 | 9,2 | 55,2 | 1,0000 | 6,39× |
| u8 | 0,026 | 3818,2 | 50,8 | 2,5 | 1,0000 | 1,15× |
| u8avx2 | 0,004 | 24638,1 | 7,9 | 16,1 | 1,0000 | 7,43× |

### Vrijeme pretrage (vremena-sift1m-u8blok.txt)

| Varijanta | medijan (s) | QPS | ns po udaljenosti | GB/s | Recall@10 | ubrzanje |
|---|---|---|---|---|---|---|
| scalar | 9,570 | 104,5 | 73,0 | 7,0 | 0,9975 | 1,00× |
| avx2x4 | 3,145 | 317,9 | 24,0 | 21,3 | 0,9975 | 3,04× |
| u8avx2 | 1,246 | 802,4 | 9,5 | 13,4 | 0,9975 | 7,68× |
| u8avx2b | 1,003 | 997,3 | 7,7 | 16,7 | 0,9975 | 9,54× |
| u8avx2bq | 0,493 | 2027,5 | 3,8 | 33,9 | 0,9975 | 19,40× |

### Vrijeme pretrage (vremena-sift10k-u-kesu-u8blok.txt)

| Varijanta | medijan (s) | QPS | ns po udaljenosti | GB/s | Recall@10 | ubrzanje |
|---|---|---|---|---|---|---|
| scalar | 0,031 | 3212,0 | 60,4 | 8,4 | 1,0000 | 1,00× |
| avx2x4 | 0,004 | 23126,2 | 8,4 | 60,3 | 1,0000 | 7,20× |
| u8avx2 | 0,004 | 24337,7 | 8,0 | 15,9 | 1,0000 | 7,58× |
| u8avx2b | 0,003 | 37018,5 | 5,2 | 24,1 | 1,0000 | 11,53× |
| u8avx2bq | 0,003 | 37302,3 | 5,2 | 24,3 | 1,0000 | 11,61× |

### Udio CPU vremena (hotspots)

| Varijanta | funkcija udaljenosti % | IvfFlatSeq::search % |
|---|---|---|
| scalar | 93,6 | 2,4 |
| scalar4 | 90,9 | 3,2 |
| scalar8 | 90,0 | 2,5 |
| scalar16 | 89,4 | 2,1 |
| avx2 | 86,7 | 4,1 |
| avx2x4 | 86,4 | 5,1 |
| avx2x8 | 84,9 | 3,6 |
| avx2x16 | 88,3 | 3,9 |
| u8avx2 | 57,9 | - |
| u8avx2b | 86,7 | - |
| u8avx2bq | 75,6 | - |

### Top-down metrike funkcije udaljenosti (uarch-exploration, P-jezgro)

| Metrika | scalar | scalar4 | scalar8 | scalar16 | avx2 | avx2x4 | avx2x8 | avx2x16 | u8avx2 | u8avx2b | u8avx2bq |
|---|---|---|---|---|---|---|---|---|---|---|---|
| CPI | 0,278 | 0,330 | 0,301 | 0,302 | 0,686 | 0,849 | 0,676 | 0,529 | 0,346 | 0,639 | 0,257 |
| Retiring % | 68,9 | 64,9 | 58,5 | 58,0 | 29,4 | 24,6 | 28,4 | 32,5 | 59,8 | 30,3 | 73,0 |
| — FP Scalar % | 36,4 | 56,4 | 58,3 | 58,2 | 0,6 | 0,7 | 0,6 | 0,5 | 0,0 | 0,0 | 0,0 |
| — FP Vector % | 0,0 | 0,0 | 0,0 | 0,0 | 28,0 | 37,9 | 34,2 | 31,3 | 0,0 | 0,0 | 0,0 |
| Front-End Bound % | 15,3 | 6,2 | 1,7 | 1,1 | 5,1 | 4,9 | 1,4 | 0,8 | 1,2 | 0,5 | 1,2 |
| Bad Speculation % | 6,0 | 0,2 | 1,3 | 0,0 | 0,9 | 1,3 | 0,0 | 1,3 | 2,8 | 0,8 | 5,2 |
| Back-End Bound % | 9,8 | 28,8 | 38,5 | 42,3 | 64,5 | 69,2 | 70,7 | 65,4 | 36,2 | 68,4 | 20,6 |
| — Memory Bound % | 6,1 | 16,8 | 20,5 | 21,3 | 35,5 | 41,9 | 39,4 | 47,6 | 23,1 | 39,9 | 2,9 |
| —— L1 Bound % | 1,4 | 5,8 | 1,9 | 5,2 | 0,0 | 0,1 | 3,2 | 6,3 | 2,7 | 0,0 | 0,4 |
| —— L3 Bound % | 2,6 | 7,3 | 5,9 | 4,6 | 7,3 | 7,1 | 8,8 | 6,4 | 3,2 | 9,3 | 0,1 |
| —— DRAM Bound % | 4,3 | 10,3 | 15,6 | 13,4 | 37,7 | 43,6 | 33,5 | 22,3 | 22,9 | 32,7 | 2,4 |
| — Core Bound % | 3,7 | 12,0 | 18,1 | 21,0 | 29,1 | 27,2 | 31,3 | 17,9 | 13,1 | 28,6 | 17,7 |
| Vector Capacity Usage % | 6,2 | 6,2 | 6,2 | 6,2 | 48,1 | 48,2 | 48,3 | 48,4 | 0,0 | 0,0 | 0,0 |

### Takti i instrukcije po elementu

| Metrika | scalar | scalar4 | scalar8 | scalar16 | avx2 | avx2x4 | avx2x8 | avx2x16 | u8avx2 | u8avx2b | u8avx2bq |
|---|---|---|---|---|---|---|---|---|---|---|---|
| taktova po elementu | 1,98 | 1,73 | 1,54 | 1,58 | 0,81 | 0,75 | 0,79 | 0,77 | 0,22 | 0,28 | 0,11 |
| instrukcija po elementu | 7,12 | 5,25 | 5,11 | 5,24 | 1,17 | 0,89 | 1,17 | 1,45 | 0,62 | 0,44 | 0,44 |

### Memorija (memory-access)

| Metrika | scalar | scalar4 | scalar8 | scalar16 | avx2 | avx2x4 | avx2x8 | avx2x16 | u8avx2 | u8avx2b | u8avx2bq |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Memory Bound funkcije % | 5,6 | 13,2 | 16,7 | 15,4 | 35,3 | 42,2 | 39,1 | 52,3 | 24,6 | 33,4 | 2,2 |
| DRAM Bound funkcije % | 4,1 | 8,8 | 11,5 | 7,8 | 38,4 | 43,0 | 34,0 | 20,2 | 20,4 | 28,2 | 1,5 |
| DRAM GB/s, prosjek (sistem) | 15,0 | 21,5 | 11,0 | 12,4 | 21,8 | 22,1 | 20,7 | 18,0 | 14,1 | 15,4 | 3,5 |
| DRAM GB/s, izmjereni max (sistem) | 28,1 | 34,0 | 32,2 | 28,9 | 30,5 | 29,8 | 31,4 | 27,6 | 28,6 | 29,0 | 23,6 |
| DRAM GB/s, max platforme | 44,0 | 43,0 | 46,0 | 47,0 | 44,0 | 45,0 | 47,0 | 48,0 | 47,0 | 47,0 | 47,0 |

