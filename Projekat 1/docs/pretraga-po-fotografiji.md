# Pretraga po fotografiji: plan i koraci

**Cilj:** unijeti fotografiju sa mobitela, pretvoriti je u vektore pogodne za naš IVF-Flat indeks i pronaći slike istog predmeta u našoj bazi slika.

## Kako radi

```
foto.jpg ──► priprema: rotacija iz EXIF-a, sivo, najviše 1024×768
         ──► SIFT: ~1000 vektora × 128, cijeli brojevi 0–255
         ──► upit.fvecs
         ──► prs_ann ivf-query   (naš IVF; svi deskriptori fotografije su jedan paket upita)
         ──► glasanje: ID vektora → kojoj slici pripada → glas za tu sliku
         ──► top-5 slika iz baze + vrijeme pretrage
```

Svaki SIFT deskriptor opisuje mali dio slike (ivicu, ugao, šaru). Fotografije istog predmeta imaju mnogo sličnih deskriptora, pa ta slika skupi najviše glasova, i kad je uslikana iz drugog ugla ili pri drugom svjetlu. Pristup je iz rada Sivic i Zisserman, *Video Google* (2003), iz kojeg potiče i IVF (`docs/zasto-ivf/`).

## 1. Šta koristimo od gotovog koda

**Biblioteke** (Python, `implementacija/.venv`):

| Biblioteka | Za šta | Status |
|---|---|---|
| `opencv-python`: `cv2.SIFT_create`, `detectAndCompute` | SIFT vektori iz fotografije | **instalirati** |
| Pillow: `Image.open`, `ImageOps.exif_transpose`, `resize` | učitavanje, ispravka rotacije sa mobitela, umanjivanje | instalirano |
| numpy | upis `.fvecs` / `.ivecs`, groundtruth, glasanje | instalirano |
| matplotlib | prikaz rezultata | instalirano |
| `pillow-heif` | samo za iPhone fotografije u HEIC formatu | po potrebi |

Instalacija (iz korijena repozitorija):

```powershell
implementacija\.venv\Scripts\python.exe -m pip install opencv-python
```

**Iz našeg projekta (bez izmjena):**
- IVF indeks: `train`, `add`, `search`, k-means, čuvanje i učitavanje indeksa (`ivf_io`);
- sve varijante udaljenosti, uključujući `u8avx2bq`, koja odgovara paketu upita jedne fotografije;
- `read_fvecs` / `read_ivecs`;
- komande `gt-check`, `ivf-search`, `ivf-bench` i `perf::measure`.

**Ne koristimo:**
- INRIA Holidays `.siftgeo` deskriptore: napravljeni su drugim algoritmom (Hessian-Affine), pa se ne mogu porediti sa našim upitima;
- UKBench: stranica skupa više nije dostupna.

## 2. Izmjene u kodu

Rad na grani `feature/pretraga-slika`, spajanje kroz pull request.

**C++:**
- [ ] `write_ivecs` u `include/dataset.hpp` i `src/common/dataset.cpp`, uz test: upis pa čitanje mora dati iste vrijednosti.
- [ ] Učitavanje ili pravljenje indeksa iz `run_ivf_bench` (`src/main.cpp`) izdvojiti u zajedničku funkciju.
- [ ] Nova komanda `ivf-query <folder> <nlist> <nprobe> <k> <upit.fvecs> <izlaz.ivecs> [udaljenost]`: učita indeks, pretraži sve vektore iz `upit.fvecs` i upiše ID-eve susjeda. Dopuniti i ispis uputstva.

**Python** (`implementacija/scripts/slike/`):
- [ ] `sift_iz_slike.py`: fotografija → rotacija iz EXIF-a → sivo → najviše 1024×768 → SIFT (`nfeatures=1000`) → **vrijednosti zaokružene na cijele brojeve 0–255**. Isti kod koriste baza i upit.
- [ ] `pripremi_bazu.py`: folder slika → fajlovi baze (sekcija 3).
- [ ] `trazi_sliku.py`: SIFT → `ivf-query` → glasanje → prikaz top-5 slika i vremena.
  - k = 2 susjeda po deskriptoru; glas se broji samo ako je prvi susjed jasno bliži od drugog (Loweov test omjera);
  - broj glasova slike se dijeli korijenom broja njenih deskriptora, da slike sa puno detalja ne pobjeđuju same od sebe.

**Dokumentacija:**
- [ ] `implementacija/README.md`: sekcija „Pretraga po fotografiji” (instalacija, pravljenje baze, komande).
- [ ] Izvještaj: metoda i rezultati.

## 3. Pravljenje naše baze

### Fotografisanje
- 30–50 predmeta ili mjesta, po **5 fotografija**: različit ugao, udaljenost i svjetlo.
- 4 fotografije idu u bazu, 1 u upite (za ocjenu tačnosti).
- Birati predmete **sa šarom i tekstom**: korice knjiga, ambalaža, fasade, plakati. Na jednobojnim predmetima SIFT skoro ništa ne pronađe.
- Bez ljudi na fotografijama, bez mutnih slika i bez duplikata.
- iPhone: Postavke → Kamera → Formati → „Most Compatible” (JPEG).

### Raspored foldera
Ime foldera je oznaka predmeta, tj. tačan odgovor:

```
implementacija/data/slike_izvor/
  baza/   knjiga_prs/  1.jpg 2.jpg 3.jpg 4.jpg
          zgrada_etf/  ...
  upiti/  knjiga_prs/  5.jpg
          zgrada_etf/  ...
```

Sve ispod `data/` je u `.gitignore`: fotografije i fajlovi baze ne idu na GitHub.

### Pravljenje fajlova baze

```powershell
# iz implementacija/
.venv\Scripts\python.exe scripts\slike\pripremi_bazu.py data\slike_izvor data\mojabaza
```

| Fajl u `data/mojabaza/` | Sadržaj |
|---|---|
| `mojabaza_base.fvecs` | svi deskriptori fotografija iz `baza/` |
| `mojabaza_base_slike.ivecs` | za svaki vektor baze: kojoj slici pripada |
| `mojabaza_slike.txt` | broj slike → ime fajla i predmet |
| `mojabaza_learn.fvecs` | uzorak vektora baze za k-means |
| `mojabaza_query.fvecs` | deskriptori fotografija iz `upiti/` (za mjerenje ANN-a) |
| `mojabaza_groundtruth.ivecs` | tačnih 100 susjeda svakog upita; pri jednakoj udaljenosti manji ID |

Imena fajlova moraju počinjati imenom foldera (`mojabaza_...`), jer ih tako traže naše komande.

### Provjera postojećim komandama

```powershell
# iz implementacija/
build\Release\prs_ann.exe gt-check data/mojabaza            # mora proći (provjerava i groundtruth)
build\Release\prs_ann.exe ivf-search data/mojabaza 512
build\Release\prs_ann.exe ivf-bench data/mojabaza 512 32 1000 5 u8avx2bq
```

Veličina: 200 fotografija × ~1000 deskriptora ≈ 200.000 vektora ≈ 100 MB. Za `nlist` uzeti oko √N, tj. 256–512.

## 4. Pretraga po fotografiji

```powershell
# iz implementacija/
.venv\Scripts\python.exe scripts\slike\trazi_sliku.py nova_foto.jpg --baza data\mojabaza --nprobe 32
```

Očekivano: na vrhu su fotografije istog predmeta.

## 5. Šta izmjeriti za izvještaj

- [ ] **Tačnost na nivou slika:** koliko od top-4 rezultata prikazuje isti predmet, za `nprobe` 8, 32 i `nlist` (tačna pretraga).
- [ ] **Vrijeme po fotografiji:** `scalar` naspram `avx2x4` naspram `u8avx2bq`.
- [ ] **Recall@10 i QPS na nivou vektora** na novoj bazi, uz poređenje sa SIFT1M.

Vremena mjeriti samo kad je laptop na punjaču.

## 6. Pravila

1. **Isti postupak za bazu i upit:** ista skripta, isto umanjivanje, isti SIFT.
2. **Vrijednosti uvijek zaokružiti na cijele brojeve 0–255.** Inače ne rade tačne provjere udaljenosti ni `uint8` varijante.
3. **Ispraviti rotaciju iz EXIF-a,** inače je fotografija sa mobitela okrenuta.
4. **Dovoljno vektora za k-means:** bar ~40 po centroidu, tj. za `nlist` 512 bar ~20.000 vektora u `learn`.
5. **Ne commitovati fotografije ni podatke.**

## 7. Prijedlog podjele posla

| Osoba | Zadaci |
|---|---|
| 1 | fotografisanje, `sift_iz_slike.py`, `pripremi_bazu.py` |
| 2 | `write_ivecs`, `ivf-query` i testovi (C++) |
| 3 | `trazi_sliku.py` (glasanje, prikaz) i mjerenja za izvještaj |

## Moguće nadogradnje

- **Veća baza:** slike skupa [INRIA Holidays](https://lear.inrialpes.fr/~jegou/data.php.html) (`jpg1.tar.gz` i `jpg2.tar.gz`, ukupno 2,7 GB) kao „smetnje” uz naše fotografije. Baza tada ima ~1,7M vektora, pa brzina ANN-a postaje vidljiva. SIFT za te slike računati istim našim postupkom. Slike su vlasništvo INRIA-e; citirati Jégou, Douze, Schmid, ECCV 2008.
- **Slanje direktno sa mobitela:** mala lokalna web stranica (Flask) na laptopu, otvorena preko iste Wi-Fi mreže, sa poljem `<input type="file" accept="image/*" capture="environment">`. Pokretati samo u lokalnoj mreži, tokom demonstracije.
