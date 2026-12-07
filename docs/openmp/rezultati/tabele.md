# OpenMP faza: tabele (SIFT1M)

Napravljeno skriptom `implementacija/scripts/openmp/tabela_omp.py` iz rezultata `implementacija/scripts/openmp/mjeri.ps1`. Vremena su medijan ponavljanja; decimalni zarez.

## (a, g) Jako skaliranje pretrage

*Izvor: `docs/openmp/rezultati/skaliranje.txt`; serija skaliranje, skup sift, 2026-12-07 00:54; racunar: Energy Saver Disabled, napajanje Adequate, rezim Best performance; pozadina (CPU sekundi u 2 s): Spotify 0.16, QtWebEngineProcess 0.11, Spotify 0.08.*

Maska po redoslijedu punjenja: 1–4 jedna nit po P-jezgru, 5–12 dodaju E-jezgra, 13–16 drugu nit (hyper-threading) P-jezgara. Isti broj upita za svaki broj niti.

**Vrijeme (medijan, s)**

| niti | jezgra (maska) | scalar | avx2x4 | u8avx2b | u8avx2bq | u8avx2bq-liste |
|:---|---:|---:|---:|---:|---:|---:|
| 1 | P (1) | 9,0532 | 3,4631 | 1,2010 | 0,5651 | 0,5738 |
| 2 | P (5) | 4,5127 | 1,9914 | 0,6886 | 0,3303 | 0,3004 |
| 3 | P (15) | 3,0694 | 1,6645 | 0,4939 | 0,2295 | 0,1948 |
| 4 | P (55) | 2,3305 | 1,5649 | 0,4127 | 0,1720 | 0,1478 |
| 5 | P+E (155) | 2,0611 | 1,5264 | 0,3900 | 0,1903 | 0,1528 |
| 6 | P+E (355) | 1,9553 | 1,4748 | 0,3969 | 0,1626 | 0,1387 |
| 7 | P+E (755) | 1,8101 | 1,4650 | 0,3815 | 0,1565 | 0,1431 |
| 8 | P+E (F55) | 1,7311 | 1,4287 | 0,3618 | 0,1572 | 0,1307 |
| 9 | P+E (1F55) | 1,5659 | 1,4020 | 0,3353 | 0,1672 | 0,1245 |
| 10 | P+E (3F55) | 1,4900 | 1,3940 | 0,3240 | 0,1510 | 0,1231 |
| 11 | P+E (7F55) | 1,4430 | 1,4183 | 0,3156 | 0,1528 | 0,1116 |
| 12 | P+E (FF55) | 1,4486 | 1,4160 | 0,3106 | 0,1511 | 0,1163 |
| 13 | P+E+HT (FF57) | 1,3963 | 1,4093 | 0,3066 | 0,1364 | 0,1053 |
| 14 | P+E+HT (FF5F) | 1,4595 | 1,4150 | 0,3021 | 0,1574 | 0,1286 |
| 15 | P+E+HT (FF7F) | 1,6124 | 1,4027 | 0,3122 | 0,1467 | 0,1009 |
| 16 | P+E+HT (FFFF) | 1,4016 | 1,3876 | 0,2995 | 0,1443 | 0,1066 |

**Ubrzanje S(n) = T(1) / T(n)**

| niti | jezgra | scalar | avx2x4 | u8avx2b | u8avx2bq | u8avx2bq-liste |
|:---|---:|---:|---:|---:|---:|---:|
| 1 | P | 1,00× | 1,00× | 1,00× | 1,00× | 1,00× |
| 2 | P | 2,01× | 1,74× | 1,74× | 1,71× | 1,91× |
| 3 | P | 2,95× | 2,08× | 2,43× | 2,46× | 2,95× |
| 4 | P | 3,88× | 2,21× | 2,91× | 3,29× | 3,88× |
| 5 | P+E | 4,39× | 2,27× | 3,08× | 2,97× | 3,76× |
| 6 | P+E | 4,63× | 2,35× | 3,03× | 3,48× | 4,14× |
| 7 | P+E | 5,00× | 2,36× | 3,15× | 3,61× | 4,01× |
| 8 | P+E | 5,23× | 2,42× | 3,32× | 3,60× | 4,39× |
| 9 | P+E | 5,78× | 2,47× | 3,58× | 3,38× | 4,61× |
| 10 | P+E | 6,08× | 2,48× | 3,71× | 3,74× | 4,66× |
| 11 | P+E | 6,27× | 2,44× | 3,80× | 3,70× | 5,14× |
| 12 | P+E | 6,25× | 2,45× | 3,87× | 3,74× | 4,94× |
| 13 | P+E+HT | 6,48× | 2,46× | 3,92× | 4,14× | 5,45× |
| 14 | P+E+HT | 6,20× | 2,45× | 3,98× | 3,59× | 4,46× |
| 15 | P+E+HT | 5,61× | 2,47× | 3,85× | 3,85× | 5,69× |
| 16 | P+E+HT | 6,46× | 2,50× | 4,01× | 3,92× | 5,38× |

**Efikasnost E(n) = S(n) / n i Karp–Flatt e(n)**

| niti | scalar E | avx2x4 E | u8avx2b E | u8avx2bq E | u8avx2bq-liste E | scalar e | avx2x4 e | u8avx2b e | u8avx2bq e | u8avx2bq-liste e |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1,00 | 1,00 | 1,00 | 1,00 | 1,00 | – | – | – | – | – |
| 2 | 1,00 | 0,87 | 0,87 | 0,86 | 0,96 | -0,003 | 0,150 | 0,147 | 0,169 | 0,047 |
| 3 | 0,98 | 0,69 | 0,81 | 0,82 | 0,98 | 0,009 | 0,221 | 0,117 | 0,109 | 0,009 |
| 4 | 0,97 | 0,55 | 0,73 | 0,82 | 0,97 | 0,010 | 0,269 | 0,125 | 0,072 | 0,010 |
| 5 | 0,88 | 0,45 | 0,62 | 0,59 | 0,75 | 0,035 | 0,301 | 0,156 | 0,171 | 0,083 |
| 6 | 0,77 | 0,39 | 0,50 | 0,58 | 0,69 | 0,059 | 0,311 | 0,197 | 0,145 | 0,090 |
| 7 | 0,71 | 0,34 | 0,45 | 0,52 | 0,57 | 0,067 | 0,327 | 0,204 | 0,157 | 0,124 |
| 8 | 0,65 | 0,30 | 0,41 | 0,45 | 0,55 | 0,076 | 0,329 | 0,201 | 0,175 | 0,118 |
| 9 | 0,64 | 0,27 | 0,40 | 0,38 | 0,51 | 0,070 | 0,330 | 0,189 | 0,208 | 0,119 |
| 10 | 0,61 | 0,25 | 0,37 | 0,37 | 0,47 | 0,072 | 0,336 | 0,189 | 0,186 | 0,127 |
| 11 | 0,57 | 0,22 | 0,35 | 0,34 | 0,47 | 0,075 | 0,351 | 0,189 | 0,197 | 0,114 |
| 12 | 0,52 | 0,20 | 0,32 | 0,31 | 0,41 | 0,084 | 0,355 | 0,191 | 0,201 | 0,130 |
| 13 | 0,50 | 0,19 | 0,30 | 0,32 | 0,42 | 0,084 | 0,358 | 0,193 | 0,178 | 0,116 |
| 14 | 0,44 | 0,17 | 0,28 | 0,26 | 0,32 | 0,097 | 0,363 | 0,194 | 0,223 | 0,164 |
| 15 | 0,37 | 0,16 | 0,26 | 0,26 | 0,38 | 0,119 | 0,363 | 0,207 | 0,207 | 0,117 |
| 16 | 0,40 | 0,16 | 0,25 | 0,24 | 0,34 | 0,098 | 0,361 | 0,199 | 0,206 | 0,132 |

**Sažetak i Amdahl** (f iz n = 2–4, samo P-jezgra; 1/f je granica ubrzanja za jezgra iste snage)

| varijanta | T(1) s | T(16) s | najveće S | S(16) | Amdahl f | 1/f | identično sekvencijalnom |
|:---|---:|---:|---:|---:|---:|---:|---:|
| scalar | 9,0532 | 1,4016 | 6,48× (n=13) | 6,46× | 0,007 | 146,0× | n=1: da; n=16: da |
| avx2x4 | 3,4631 | 1,3876 | 2,50× (n=16) | 2,50× | 0,228 | 4,4× | n=1: da; n=16: da |
| u8avx2b | 1,2010 | 0,2995 | 4,01× (n=16) | 4,01× | 0,126 | 7,9× | n=1: da; n=16: da |
| u8avx2bq | 0,5651 | 0,1443 | 4,14× (n=13) | 3,92× | 0,105 | 9,6× | n=1: da; n=16: da |
| u8avx2bq-liste | 0,5738 | 0,1066 | 5,69× (n=15) | 5,38× | 0,017 | 58,5× | n=1: da; n=16: da |

**Puna maska (Windows raspoređuje niti) naspram maske po redoslijedu punjenja.** Oba ubrzanja su u odnosu na istu osnovu, T(1) na P-jezgru iz tabele iznad: puna maska / maska od n jezgara. Sa punom maskom Windows može i jednu nit staviti na E-jezgro.

*Izvor: `docs/openmp/rezultati/skaliranje-os.txt`; serija skaliranje-os, skup sift, 2026-12-07 01:05; racunar: Energy Saver Disabled, napajanje Adequate, rezim Best performance; pozadina (CPU sekundi u 2 s): QtWebEngineProcess 0.16, Spotify 0.12, Spotify 0.11.*

| niti | scalar | avx2x4 | u8avx2b | u8avx2bq | u8avx2bq-liste |
|:---|---:|---:|---:|---:|---:|
| 1 | 0,80× / 1,00× | 0,84× / 1,00× | 0,87× / 1,00× | 0,67× / 1,00× | 0,85× / 1,00× |
| 2 | 1,50× / 2,01× | 1,56× / 1,74× | 1,56× / 1,74× | 1,19× / 1,71× | 1,28× / 1,91× |
| 3 | 1,88× / 2,95× | 1,69× / 2,08× | 2,09× / 2,43× | 1,53× / 2,46× | 1,81× / 2,95× |
| 4 | 2,41× / 3,88× | 1,88× / 2,21× | 2,47× / 2,91× | 1,74× / 3,29× | 1,91× / 3,88× |
| 5 | 2,99× / 4,39× | 2,09× / 2,27× | 2,72× / 3,08× | 2,05× / 2,97× | 2,21× / 3,76× |
| 6 | 3,51× / 4,63× | 2,12× / 2,35× | 2,92× / 3,03× | 2,18× / 3,48× | 2,57× / 4,14× |
| 7 | 4,13× / 5,00× | 2,23× / 2,36× | 2,99× / 3,15× | 2,47× / 3,61× | 2,93× / 4,01× |
| 8 | 4,58× / 5,23× | 2,33× / 2,42× | 3,02× / 3,32× | 2,78× / 3,60× | 3,36× / 4,39× |
| 9 | 4,84× / 5,78× | 2,38× / 2,47× | 3,32× / 3,58× | 2,91× / 3,38× | 3,52× / 4,61× |
| 10 | 5,31× / 6,08× | 2,42× / 2,48× | 3,63× / 3,71× | 3,15× / 3,74× | 3,97× / 4,66× |
| 11 | 5,72× / 6,27× | 2,46× / 2,44× | 3,75× / 3,80× | 3,12× / 3,70× | 4,01× / 5,14× |
| 12 | 5,95× / 6,25× | 2,47× / 2,45× | 3,81× / 3,87× | 3,29× / 3,74× | 4,31× / 4,94× |
| 13 | 6,15× / 6,48× | 2,48× / 2,46× | 3,92× / 3,92× | 3,35× / 4,14× | 4,44× / 5,45× |
| 14 | 5,01× / 6,20× | 2,49× / 2,45× | 4,01× / 3,98× | 3,63× / 3,59× | 4,58× / 4,46× |
| 15 | 5,29× / 5,61× | 2,50× / 2,47× | 4,07× / 3,85× | 3,81× / 3,85× | 4,78× / 5,69× |
| 16 | 5,63× / 6,46× | 2,48× / 2,50× | 4,09× / 4,01× | 3,88× / 3,92× | 5,06× / 5,38× |

## (b) Sve varijante pri 1, 4, 8 i 16 niti

*Izvor: `docs/openmp/rezultati/varijante.txt`; serija varijante, skup sift, 2026-12-07 01:15; racunar: Energy Saver Disabled, napajanje Adequate, rezim Best performance; pozadina (CPU sekundi u 2 s): Spotify 0.05, Spotify 0.05, powershell 0.03.*

Puna maska (sva logička jezgra), raspoređivanje dynamic. S(n) je u odnosu na istu varijantu sa jednom niti; zadnja kolona ubrzanja je u odnosu na scalar sa jednom niti (sekvencijalna polazna tačka).

| varijanta | T(1) s | QPS 1 | QPS 4 | QPS 8 | QPS 16 | S(16) | × scalar(1) pri 16 | GB/s pri 16 | identično (sve niti) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| scalar | 11,2498 | 89 | 266 | 505 | 722 | 8,12× | 8,1× | 48,3 | da |
| scalar4 | 7,2764 | 137 | 395 | 645 | 723 | 5,26× | 8,1× | 48,4 | da |
| scalar8 | 7,5038 | 133 | 401 | 644 | 727 | 5,46× | 8,2× | 48,7 | da |
| scalar16 | 7,7997 | 128 | 384 | 621 | 690 | 5,38× | 7,8× | 46,2 | da |
| auto | 8,0884 | 124 | 340 | 598 | 720 | 5,83× | 8,1× | 48,2 | da |
| omp | 4,1529 | 241 | 548 | 670 | 712 | 2,96× | 8,0× | 47,7 | da |
| avx2 | 4,2594 | 235 | 542 | 680 | 726 | 3,09× | 8,2× | 48,6 | da |
| avx2x4 | 4,0038 | 250 | 547 | 670 | 727 | 2,91× | 8,2× | 48,7 | da |
| avx2x8 | 3,7933 | 264 | 533 | 666 | 724 | 2,74× | 8,1× | 48,4 | da |
| avx2x16 | 4,4429 | 225 | 468 | 632 | 722 | 3,21× | 8,1× | 48,3 | da |
| u8 | 8,9442 | 112 | 342 | 672 | 1 192 | 10,66× | 13,4× | 20,0 | da |
| u8avx2 | 1,8195 | 550 | 1 790 | 2 861 | 3 424 | 6,23× | 38,5× | 57,3 | da |
| u8avx2b | 1,2944 | 773 | 1 926 | 2 616 | 3 500 | 4,53× | 39,4× | 58,6 | da |
| u8avx2bq | 0,7167 | 1 395 | 2 558 | 4 820 | 8 159 | 5,85× | 91,8× | 136,6 | da |
| u8avx2bq-liste | 0,6876 | 1 454 | 3 238 | 5 741 | 9 207 | 6,33× | 103,6× | 154,1 | da |

## (c) Raspoređivanje: static, dynamic, guided

*Izvor: `docs/openmp/rezultati/raspored.txt`; serija raspored, skup sift, 2026-12-07 01:33; racunar: Energy Saver Disabled, napajanje Adequate, rezim Best performance; pozadina (CPU sekundi u 2 s): Spotify 0.14, Spotify 0.09, powershell 0.06.*

Vrijeme (medijan, s), puna maska; najbolje podebljano. Zadnja kolona: koliko je najgore sporije od najboljeg.

| varijanta | niti | static | dynamic | guided | najgore / najbolje |
|:---|---:|---:|---:|---:|---:|
| scalar | 8 | 2,1242 | **2,0366** | 2,0467 | 4,3 % |
| scalar | 16 | 1,4238 | **1,3977** | 1,4370 | 2,8 % |
| avx2x4 | 8 | 1,5216 | 1,5094 | **1,4996** | 1,5 % |
| avx2x4 | 16 | **1,3978** | 1,3981 | 1,4118 | 1,0 % |
| u8avx2b | 8 | 0,4080 | **0,3782** | 0,3952 | 7,9 % |
| u8avx2b | 16 | 0,3007 | **0,2854** | 0,3102 | 8,7 % |
| u8avx2bq | 8 | 0,2375 | 0,2290 | **0,2275** | 4,4 % |
| u8avx2bq | 16 | 0,1517 | **0,1318** | 0,1511 | 15,1 % |
| u8avx2bq-liste | 8 | 0,2277 | **0,1661** | 0,2096 | 37,1 % |
| u8avx2bq-liste | 16 | 0,1493 | **0,1062** | 0,1273 | 40,7 % |

## (d) Hibridni procesor i hyper-threading (maska afiniteta)

*Izvor: `docs/openmp/rezultati/afinitet.txt`; serija afinitet, skup sift, 2026-12-07 01:38; racunar: Energy Saver Disabled, napajanje Adequate, rezim Best performance; pozadina (CPU sekundi u 2 s): Spotify 0.17, QtWebEngineProcess 0.09, powershell 0.06.*

Vrijeme (medijan, s) i, u zagradi, ubrzanje u odnosu na jednu nit na P-jezgru (serija skaliranje, n = 1). Broj niti jednak broju logičkih jezgara u maski.

| varijanta | P (8 logickih) (FF) | P po jedno (4) (55) | samo E (8) (FF00) | sva (16) (FFFF) |
|:---|---:|---:|---:|---:|
| scalar | 2,1556 (4,20×) | 2,4222 (3,74×) | 2,1854 (4,14×) | 1,4037 (6,45×) |
| avx2x4 | 1,5963 (2,17×) | 1,5650 (2,21×) | 1,6140 (2,15×) | 1,3898 (2,49×) |
| u8avx2b | 0,3544 (3,39×) | 0,4183 (2,87×) | 0,4148 (2,89×) | 0,3007 (3,99×) |
| u8avx2bq | 0,1523 (3,71×) | 0,1788 (3,16×) | 0,2484 (2,27×) | 0,1489 (3,80×) |
| u8avx2bq-liste | 0,1408 (4,07×) | 0,1430 (4,01×) | 0,2490 (2,30×) | 0,1084 (5,29×) |

## (e) Slabo skaliranje

*Izvor: `docs/openmp/rezultati/slabo.txt`; serija slabo, skup sift, 2026-12-07 01:45; racunar: Energy Saver Disabled, napajanje Adequate, rezim Best performance; pozadina (CPU sekundi u 2 s): Spotify 0.28, QtWebEngineProcess 0.09, stremio 0.09.*

Broj upita raste sa brojem niti (isti broj upita po niti), maska po redoslijedu punjenja. Idealno je vrijeme isto za svaki n; efikasnost = T(1) / T(n).

| niti | upita | scalar | avx2x4 | u8avx2b | u8avx2bq | u8avx2bq-liste |
|:---|---:|---:|---:|---:|---:|---:|
| 1 | 500 | 4,7132 s (1,00) | 1,6867 s (1,00) | 0,6054 s (1,00) | 0,3171 s (1,00) | 0,3044 s (1,00) |
| 2 | 1000 | 4,6377 s (1,02) | 1,9977 s (0,84) | 0,6907 s (0,88) | 0,3172 s (1,00) | 0,2857 s (1,07) |
| 4 | 2000 | 4,8846 s (0,96) | 3,2120 s (0,53) | 0,8155 s (0,74) | 0,3614 s (0,88) | 0,3473 s (0,88) |
| 8 | 4000 | 6,9875 s (0,67) | 5,9289 s (0,28) | 1,3435 s (0,45) | 0,6220 s (0,51) | 0,5547 s (0,55) |
| 16 | 8000 | 12,9400 s (0,36) | 11,0673 s (0,15) | 2,3856 s (0,25) | 0,8680 s (0,37) | 0,9765 s (0,31) |

## (f) Propusnost memorije

*Izvor: `docs/openmp/rezultati/memorija.txt`; serija memorija, skup sift, 2026-12-07 03:12; racunar: Energy Saver Disabled, napajanje Adequate, rezim Best performance; pozadina (CPU sekundi u 2 s): Spotify 0.19, QtWebEngineProcess 0.09, claude 0.08.*

`mem-bench`: cjelobrojni zbir bafera od 1024 MB (vektorizovan; dynamic sa komadima od 256 KB, da brža jezgra uzmu više posla), čisto čitanje iz memorije. Pretraga: GB/s skeniranih vektora iz serije skaliranje i, u zagradi, udio propusnosti platforme pri istom broju niti.

| niti | jezgra | mem-bench GB/s | mem-bench puna maska | scalar GB/s | avx2x4 GB/s | u8avx2b GB/s | u8avx2bq GB/s | u8avx2bq-liste GB/s |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | P | 18,4 | 18,5 | 7,4 (40 %) | 19,3 (105 %) | 13,9 (76 %) | 29,6 (161 %) | 29,2 (159 %) |
| 2 | P | 32,6 | 33,4 | 14,8 (46 %) | 33,6 (103 %) | 24,3 (75 %) | 50,7 (156 %) | 55,7 (171 %) |
| 3 | P | 38,7 | 35,3 | 21,8 (56 %) | 40,2 (104 %) | 33,9 (88 %) | 72,9 (189 %) | 85,9 (222 %) |
| 4 | P | 40,7 | 38,8 | 28,7 (71 %) | 42,8 (105 %) | 40,6 (100 %) | 97,3 (239 %) | 113,2 (278 %) |
| 5 | P+E | 40,4 | 40,8 | 32,5 (80 %) | 43,9 (109 %) | 42,9 (106 %) | 88,0 (218 %) | 109,6 (271 %) |
| 6 | P+E | 42,7 | 41,9 | 34,2 (80 %) | 45,4 (106 %) | 42,2 (99 %) | 102,9 (241 %) | 120,7 (283 %) |
| 7 | P+E | 43,5 | 42,0 | 37,0 (85 %) | 45,7 (105 %) | 43,9 (101 %) | 106,9 (246 %) | 117,0 (269 %) |
| 8 | P+E | 43,6 | 41,3 | 38,7 (89 %) | 46,9 (108 %) | 46,3 (106 %) | 106,5 (244 %) | 128,0 (294 %) |
| 9 | P+E | 43,6 | 43,1 | 42,8 (98 %) | 47,8 (110 %) | 49,9 (115 %) | 100,1 (230 %) | 134,4 (308 %) |
| 10 | P+E | 44,0 | 44,9 | 44,9 (102 %) | 48,0 (109 %) | 51,7 (117 %) | 110,9 (252 %) | 136,0 (309 %) |
| 11 | P+E | 44,5 | 44,3 | 46,4 (104 %) | 47,2 (106 %) | 53,0 (119 %) | 109,6 (246 %) | 150,0 (337 %) |
| 12 | P+E | 45,2 | 42,8 | 46,2 (102 %) | 47,3 (105 %) | 53,9 (119 %) | 110,8 (245 %) | 144,0 (319 %) |
| 13 | P+E+HT | 45,3 | 44,7 | 48,0 (106 %) | 47,5 (105 %) | 54,6 (120 %) | 122,7 (271 %) | 158,9 (351 %) |
| 14 | P+E+HT | 44,2 | 45,3 | 45,9 (104 %) | 47,3 (107 %) | 55,4 (125 %) | 106,3 (241 %) | 130,2 (295 %) |
| 15 | P+E+HT | 45,4 | 45,2 | 41,5 (91 %) | 47,7 (105 %) | 53,6 (118 %) | 114,1 (251 %) | 165,9 (365 %) |
| 16 | P+E+HT | 44,1 | 45,3 | 47,8 (108 %) | 48,2 (110 %) | 55,9 (127 %) | 116,0 (263 %) | 157,0 (356 %) |

## (h) nprobe: recall@10 naspram QPS-a

*Izvor: `docs/openmp/rezultati/nprobe.txt`; serija nprobe, skup sift, 2026-12-07 01:52; racunar: Energy Saver Disabled, napajanje Adequate, rezim Best performance; pozadina (CPU sekundi u 2 s): Spotify 0.16, QtWebEngineProcess 0.09, Spotify 0.09.*

Puna maska; skenirano = prosječan broj vektora po upitu.

| varijanta | nprobe | recall@10 | skenirano | QPS 1 nit | QPS 16 niti | S(16) | identično |
|:---|---:|---:|---:|---:|---:|---:|---:|
| scalar | 1 | 0,4722 | 4 251 | 2 775 | 21 487 | 7,74× | da |
| scalar | 8 | 0,9324 | 33 808 | 363 | 2 827 | 7,78× | da |
| scalar | 32 | 0,9975 | 130 769 | 89 | 706 | 7,93× | da |
| scalar | 128 | 0,9994 | 492 917 | 24 | 190 | 7,87× | da |
| avx2x4 | 1 | 0,4722 | 4 251 | 8 009 | 22 440 | 2,80× | da |
| avx2x4 | 8 | 0,9324 | 33 808 | 1 026 | 2 809 | 2,74× | da |
| avx2x4 | 32 | 0,9975 | 130 769 | 258 | 715 | 2,77× | da |
| avx2x4 | 128 | 0,9994 | 492 917 | 69 | 190 | 2,74× | da |
| u8avx2b | 1 | 0,4722 | 4 251 | 15 932 | 75 277 | 4,73× | da |
| u8avx2b | 8 | 0,9324 | 33 808 | 2 516 | 13 166 | 5,23× | da |
| u8avx2b | 32 | 0,9975 | 130 769 | 745 | 3 444 | 4,62× | da |
| u8avx2b | 128 | 0,9994 | 492 917 | 188 | 890 | 4,72× | da |
| u8avx2bq | 1 | 0,4722 | 4 251 | 16 577 | 66 912 | 4,04× | da |
| u8avx2bq | 8 | 0,9324 | 33 808 | 4 783 | 16 134 | 3,37× | da |
| u8avx2bq | 32 | 0,9975 | 130 769 | 1 494 | 7 533 | 5,04× | da |
| u8avx2bq | 128 | 0,9994 | 492 917 | 396 | 2 731 | 6,89× | da |
| u8avx2bq-liste | 1 | 0,4722 | 4 251 | 16 677 | 112 259 | 6,73× | da |
| u8avx2bq-liste | 8 | 0,9324 | 33 808 | 4 494 | 29 209 | 6,50× | da |
| u8avx2bq-liste | 32 | 0,9975 | 130 769 | 1 558 | 9 792 | 6,29× | da |
| u8avx2bq-liste | 128 | 0,9994 | 492 917 | 426 | 2 845 | 6,68× | da |

## (i, l) Broj listi (nlist) i imbalance faktor

*Izvor: `docs/openmp/rezultati/nlist.txt`; serija nlist, skup sift, 2026-12-07 02:05; racunar: Energy Saver Disabled, napajanje Adequate, rezim Best performance; pozadina (CPU sekundi u 2 s): Spotify 0.16, QtWebEngineProcess 0.09, RiotClientServices 0.06.*

Indeksi za veći nlist napravljeni su paralelnim k-meansom (scalar udaljenost, sve niti) i sačuvani; sve varijante pretrage rade na istom sačuvanom indeksu. Imbalance = nlist · Σ|Lᵢ|² / N² (1 = savršeno ravnomjerno).

| nlist | niti | k-means s | add s | imbalance | isto kao sačuvani indeks |
|:---|---:|---:|---:|---:|---:|
| 256 | 16 | 6,38 | 2,489 | 1,095 | da |
| 1024 | 16 | 21,85 | 8,680 | 1,161 | - |
| 4096 | 16 | 100,24 | 41,186 | 1,397 | - |

Pretraga pri nprobe 32:

| nlist | varijanta | recall@10 | skenirano | QPS 1 nit | QPS 16 niti | S(16) | identično |
|:---|---:|---:|---:|---:|---:|---:|---:|
| 256 | scalar | 0,9975 | 130 769 | 89 | 720 | 8,10× | da |
| 256 | avx2x4 | 0,9975 | 130 769 | 252 | 729 | 2,89× | da |
| 256 | u8avx2b | 0,9975 | 130 769 | 727 | 3 524 | 4,85× | da |
| 256 | u8avx2bq | 0,9975 | 130 769 | 1 119 | 8 268 | 7,39× | da |
| 256 | u8avx2bq-liste | 0,9975 | 130 769 | 1 388 | 8 223 | 5,92× | da |
| 1024 | scalar | 0,9744 | 34 292 | 354 | 2 598 | 7,34× | da |
| 1024 | avx2x4 | 0,9744 | 34 292 | 900 | 2 762 | 3,07× | da |
| 1024 | u8avx2b | 0,9744 | 34 292 | 2 089 | 12 200 | 5,84× | da |
| 1024 | u8avx2bq | 0,9744 | 34 292 | 4 175 | 19 261 | 4,61× | da |
| 1024 | u8avx2bq-liste | 0,9744 | 34 292 | 4 005 | 27 506 | 6,87× | da |
| 4096 | scalar | 0,9136 | 10 157 | 824 | 6 230 | 7,56× | da |
| 4096 | avx2x4 | 0,9136 | 10 157 | 2 840 | 9 105 | 3,21× | da |
| 4096 | u8avx2b | 0,9136 | 10 157 | 2 402 | 16 708 | 6,96× | da |
| 4096 | u8avx2bq | 0,9136 | 10 157 | 2 463 | 18 240 | 7,41× | da |
| 4096 | u8avx2bq-liste | 0,9136 | 10 157 | 2 984 | 21 911 | 7,34× | da |

## (j, k) k-means i izgradnja listi (add)

*Izvor: `docs/openmp/rezultati/kmeans.txt`; serija kmeans, skup sift, 2026-12-07 03:18; racunar: Energy Saver Disabled, napajanje Adequate, rezim Best performance; pozadina (CPU sekundi u 2 s): Spotify 0.12, QtWebEngineProcess 0.08, claude 0.08.*

scalar udaljenost (kao sekvencijalna verzija), sume po niti poravnate na 64 B, static, maska po redoslijedu punjenja. Identičnost: centroidi i liste bit-identični sačuvanom (sekvencijalnom) indeksu.

| niti | jezgra | k-means s | S k-means | add s | S add | identično | recall@10 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| 1 | P | 41,741 | 1,00× | 16,0079 | 1,00× | da | 0,9975 |
| 2 | P | 21,134 | 1,98× | 8,0144 | 2,00× | da | 0,9975 |
| 3 | P | 14,205 | 2,94× | 5,6194 | 2,85× | da | 0,9975 |
| 4 | P | 10,992 | 3,80× | 4,1195 | 3,89× | da | 0,9975 |
| 5 | P+E | 13,855 | 3,01× | 4,9513 | 3,23× | da | 0,9975 |
| 6 | P+E | 11,670 | 3,58× | 4,3104 | 3,71× | da | 0,9975 |
| 7 | P+E | 10,618 | 3,93× | 3,6699 | 4,36× | da | 0,9975 |
| 8 | P+E | 9,645 | 4,33× | 3,3403 | 4,79× | da | 0,9975 |
| 9 | P+E | 8,953 | 4,66× | 3,2054 | 4,99× | da | 0,9975 |
| 10 | P+E | 8,297 | 5,03× | 3,0569 | 5,24× | da | 0,9975 |
| 11 | P+E | 7,629 | 5,47× | 2,8791 | 5,56× | da | 0,9975 |
| 12 | P+E | 7,123 | 5,86× | 2,7081 | 5,91× | da | 0,9975 |
| 13 | P+E+HT | 6,827 | 6,11× | 2,5991 | 6,16× | da | 0,9975 |
| 14 | P+E+HT | 6,605 | 6,32× | 2,6273 | 6,09× | da | 0,9975 |
| 15 | P+E+HT | 6,550 | 6,37× | 2,5500 | 6,28× | da | 0,9975 |
| 16 | P+E+HT | 6,378 | 6,55× | 2,4890 | 6,43× | da | 0,9975 |

**Lažno dijeljenje: raspored suma po niti** (k-means s, medijan)

padded = blok suma svake niti poravnat na 64 B; unpadded = blokovi namjerno pomjereni van poravnanja; shared = brojači i funkcija cilja svih niti jedan do drugog, ažurirani za svaku tačku; shared-padded = isti niz, svaka nit u svojoj keš liniji.

| raspored suma | 8 niti, static (FF) | 16 niti, static (FFFF) | 8 niti, dynamic (FF) | 16 niti, dynamic (FFFF) |
|:---|---:|---:|---:|---:|
| padded | 11,527 (da) | 6,329 (da) | 11,376 (da) | 6,032 (da) |
| unpadded | 11,418 (da) | 6,177 (da) | 11,385 (da) | 5,890 (da) |
| shared | 11,437 (da) | 6,081 (da) | 11,284 (da) | 5,913 (da) |
| shared-padded | 11,424 (da) | 6,148 (da) | 11,337 (da) | 5,967 (da) |

**k-means sa avx2x4 udaljenošću** (OpenMP + AVX2). Drugi redoslijed sabiranja u udaljenosti promijeni poneku dodjelu tačke klasteru, pa Lloydove iteracije odu malo drugim putem: centroidi nisu isti kao kod scalar. recall@10 (nprobe 32) pokazuje koliko to mijenja tačnost.

| niti | k-means s | add s | × scalar k-means | isto kao sačuvani | najveća razlika centroida | recall@10 | recall@10 scalar |
|:---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5,946 | 2,4932 | 7,02× | ne | 3,594 | 0,9976 | 0,9975 |
| 16 | 1,017 | 0,4380 | 6,27× | ne | 3,594 | 0,9976 | 0,9975 |
