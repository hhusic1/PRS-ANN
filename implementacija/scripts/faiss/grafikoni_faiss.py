"""Tabele (Markdown) i grafikoni (SVG) faze 4 iz docs/faiss/rezultati/faiss.txt (pravi ga faiss_mjeri.py).

Upotreba (iz korijena repoa; dovoljan je običan Python, bez numpy/faiss):
    python implementacija/scripts/faiss/grafikoni_faiss.py   -> docs/faiss/rezultati/tabele.md, docs/faiss/slike/*.svg
    python implementacija/scripts/faiss/grafikoni_faiss.py drugi.txt   isto, iz drugog fajla

Naši brojevi su iz kontrolnog mjerenja u istom fajlu (isti dan, iste maske). Za poređenje sa ranijim
mjerenjima čita i docs/openmp/rezultati/skaliranje.txt, kmeans.txt i memorija.txt (7. 12. 2026).
Stil i paleta su iz scripts/openmp/grafikoni_omp.py i scripts/vtune/grafikoni.py; FAISS je plav,
naše varijante imaju iste boje kao u OpenMP grafikonima.
"""

import math
import sys
from pathlib import Path

AKO = Path(__file__).resolve().parent
sys.path.insert(0, str(AKO.parent / "openmp"))
sys.path.insert(0, str(AKO.parent / "vtune"))
from grafikoni import BOJE  # noqa: E402
from grafikoni_omp import NITI_BOJE, PUNJENJE, cijeli, linijski, log_granice, trake, z  # noqa: E402

REPO = AKO.parents[2]
REZ = REPO / "docs" / "faiss" / "rezultati"
SLIKE = REPO / "docs" / "faiss" / "slike"
OMP_REZ = REPO / "docs" / "openmp" / "rezultati"

NITI = [1, 4, 8, 16]
NPROBE = [1, 8, 32, 128]
FAISS = ["faiss", "faiss-nasi", "faiss-sq8"]
NASE = ["avx2x4", "u8avx2b", "u8avx2bq-liste"]
SVE = FAISS + NASE
BOJA = {"faiss": "#2a78d6", "faiss-nasi": "#2a78d6", "faiss-sq8": "#0e3d7e",
        "avx2x4": BOJE[1], "u8avx2b": BOJE[2], "u8avx2bq-liste": BOJE[4], "mem-bench": "#52514e"}
OPIS = {"faiss": "FAISS IVFFlat (svoj k-means)", "faiss-nasi": "FAISS IVFFlat (naše liste)",
        "faiss-sq8": "FAISS SQ8 direct (naše liste)", "avx2x4": "avx2x4 (float)",
        "u8avx2b": "u8avx2b (uint8)", "u8avx2bq-liste": "u8avx2bq-liste (uint8, po listama)"}
KRATKO = {"faiss": "faiss", "faiss-nasi": "faiss-nasi", "faiss-sq8": "faiss-sq8",
          "avx2x4": "avx2x4", "u8avx2b": "u8avx2b", "u8avx2bq-liste": "-liste"}
BAJTOVA = {"faiss": "float32", "faiss-nasi": "float32", "faiss-sq8": "uint8", "avx2x4": "float32",
           "u8avx2b": "uint8", "u8avx2bq-liste": "uint8"}


def citaj():
    """Mjerenja {(ime, nprobe, niti): red}, izgradnja FAISS-a {niti: red} i zaglavlje fajla."""
    m, izg, zag = {}, {}, []
    ulaz = Path(sys.argv[1]) if len(sys.argv) > 1 else REZ / "faiss.txt"
    for red in ulaz.read_text(encoding="utf-8-sig").splitlines():
        if red.startswith("#"):
            zag.append(red)
            continue
        if not red.strip():
            continue
        tip, maska, _, polja = red.split("|", 3)
        p = polja.split(",")
        if tip == "FAISS":
            m[(p[0], int(p[3]), int(p[6]))] = dict(t=float(p[7]), tmin=float(p[8]), qps=float(p[9]),
                                                    sken=float(p[10]), recall=float(p[11]), kv=float(p[12]),
                                                    gbps=float(p[13]), maska=maska)
        elif tip == "IZGRADNJA":
            izg[int(p[1])] = dict(train=float(p[2]), add=float(p[3]), imb=float(p[4]), recall=float(p[5]))
        elif tip == "KMEANS":
            izg.setdefault("kmeans", {})[int(p[0])] = dict(ukupno=float(p[1]), stat=float(p[2]), pretraga=float(p[3]),
                                                           iteracija=int(p[4]))
        elif tip == "OMP":
            m[(p[0], int(p[3]), int(p[6]))] = dict(t=float(p[8]), tmin=float(p[9]), qps=float(p[10]),
                                                    sken=float(p[11]), recall=float(p[14]), kv=None,
                                                    gbps=float(p[13]), maska=maska)
    return m, izg, zag


def citaj_naizmjenicno():
    """{(ime, niti): [vrijeme po krugu]} i {niti: [mem-bench GB/s po krugu]} iz naizmjenicno.txt."""
    put = REZ / "naizmjenicno.txt"
    t, mem = {}, {}
    if not put.exists():
        return t, mem
    for red in put.read_text(encoding="utf-8-sig").splitlines():
        if red.startswith("#") or not red.strip():
            continue
        tip, _, _, polja = red.split("|", 3)
        p = polja.split(",")
        if tip == "FAISS":
            t.setdefault((p[0], int(p[6])), []).append(float(p[7]))
        elif tip == "OMP":
            t.setdefault((p[0], int(p[6])), []).append(float(p[8]))
        elif tip == "MEM":
            mem.setdefault(int(p[1]), []).append(float(p[3]))
    return t, mem


def openmp_redovi(fajl, tip):
    """Redovi <tip>|maska|opis|polja iz rezultata OpenMP faze."""
    put = OMP_REZ / fajl
    if not put.exists():
        return []
    out = []
    for red in put.read_text(encoding="utf-8-sig").splitlines():
        if red.startswith(tip + "|"):
            _, maska, opis, polja = red.split("|", 3)
            out.append((maska, opis, polja.split(",")))
    return out


PUNJENJE_OPIS = ("P", "P+E", "P+E+HT")      # opisi maski po redoslijedu punjenja (maske.txt)


def ranije():
    """7. 12.: skaliranje (fill maske, nprobe 32), k-means/add po nitima, mem-bench po nitima."""
    sk = {(p[0], int(p[6])): float(p[8]) for _, _, p in openmp_redovi("skaliranje.txt", "OMP")}
    km = {}
    for maska, opis, p in openmp_redovi("kmeans.txt", "BUILD"):
        if p[3] == "static" and p[4] == "padded" and p[5] == "scalar" and opis in PUNJENJE_OPIS:
            km[("scalar", int(p[2]))] = (float(p[6]), float(p[7]))
        if p[5] == "avx2x4":
            km[("avx2x4", int(p[2]))] = (float(p[6]), float(p[7]))
    mem = {int(p[1]): float(p[3]) for maska, opis, p in openmp_redovi("memorija.txt", "MEM") if opis in PUNJENJE_OPIS}
    return sk, km, mem


# ---------------------------------------------------------------- tabele

def tabele(m, izg, zag):
    sk, km, mem = ranije()
    T = lambda ime, np_, n: m.get((ime, np_, n))
    out = ["# Faza 4: tabele (FAISS i kontrola)", "",
           "Pravi `implementacija/scripts/faiss/grafikoni_faiss.py` iz [`faiss.txt`](faiss.txt). "
           "1000 upita, k = 10, nlist 256; medijan 5 ponavljanja poslije zagrijavanja; maske afiniteta po "
           "redoslijedu punjenja (1 = P, 4 = P, 8 = 4 P + 4 E, 16 = sva jezgra).", "", "Zaglavlje mjerenja:", ""]
    out += ["    " + r.lstrip("# ") for r in zag] + [""]

    out += ["## 1. nprobe 32: vrijeme (s) po broju niti", "",
            "| implementacija | vektori | " + " | ".join(f"{n} niti" for n in NITI) + " | S(16) | recall@10 | skenirano po upitu |",
            "|---|---|" + "---:|" * (len(NITI) + 3)]
    for ime in SVE:
        r = [T(ime, 32, n) for n in NITI]
        if not any(r):
            continue
        s16 = f"{r[0]['t'] / r[-1]['t']:.2f}×".replace(".", ",") if r[0] and r[-1] else ""
        ok = next(x for x in r if x)
        out.append(f"| `{ime}` | {BAJTOVA[ime]} | " + " | ".join(z(x["t"], 3) if x else "" for x in r)
                   + f" | {s16} | {z(ok['recall'], 4)} | {cijeli(ok['sken'])} |")
    out += ["", "## 2. Koliko je naša varijanta brža od FAISS-a (isti broj niti, nprobe 32)", "",
            "Omjer vremena T(FAISS) / T(naša); > 1 znači da je naša brža.", "",
            "| niti | `avx2x4` / `faiss-nasi` | `u8avx2b` / `faiss-sq8` | `u8avx2b` / `faiss-nasi` | "
            "`u8avx2bq-liste` / `faiss-nasi` | `faiss` (svoj k-means) / `faiss-nasi` |", "|---:|---:|---:|---:|---:|---:|"]
    for n in NITI:
        def om(a, b):
            ra, rb = T(a, 32, n), T(b, 32, n)
            return f"{ra['t'] / rb['t']:.2f}×".replace(".", ",") if ra and rb else ""
        out.append(f"| {n} | {om('faiss-nasi', 'avx2x4')} | {om('faiss-sq8', 'u8avx2b')} | "
                   f"{om('faiss-nasi', 'u8avx2b')} | {om('faiss-nasi', 'u8avx2bq-liste')} | {om('faiss', 'faiss-nasi')} |")

    out += ["", "## 3. QPS po nprobe i broju niti", ""]
    for ime in SVE:
        if not T(ime, 32, NITI[-1]):
            continue
        out += [f"**`{ime}`** ({OPIS[ime]})", "",
                "| nprobe | recall@10 | skenirano | " + " | ".join(f"{n} niti" for n in NITI) + " |",
                "|---:|---:|---:|" + "---:|" * len(NITI)]
        for np_ in NPROBE:
            r = [T(ime, np_, n) for n in NITI]
            ok = next((x for x in r if x), None)
            if ok:
                out.append(f"| {np_} | {z(ok['recall'], 4)} | {cijeli(ok['sken'])} | "
                           + " | ".join(cijeli(x["qps"]) if x else "" for x in r) + " |")
        out.append("")

    out += ["## 4. Logički protok (GB/s), nprobe 32", "",
            "Skenirani bajtovi (vektori po upitu × 128 × 4 B za float, × 1 B za uint8) / vrijeme; "
            "`mem-bench` je čisto čitanje memorije (7. 12.).", "",
            "| niti | `mem-bench` | " + " | ".join(f"`{i}`" for i in SVE if T(i, 32, 16)) + " |",
            "|---:|---:|" + "---:|" * len([i for i in SVE if T(i, 32, 16)])]
    for n in NITI:
        out.append(f"| {n} | {z(mem[n], 1) if n in mem else ''} | "
                   + " | ".join(z(T(i, 32, n)["gbps"], 1) if T(i, 32, n) else "" for i in SVE if T(i, 32, 16)) + " |")

    out += ["", "## 5. FAISS: udio grubog kvantizatora u vremenu pretrage", "",
            "`indexIVF_stats.quantization_time / search_time` (zbir po nitima, iz zagrijavanja).", "",
            "| indeks | nprobe | " + " | ".join(f"{n} niti" for n in NITI) + " |", "|---|---:|" + "---:|" * len(NITI)]
    for ime in FAISS:
        for np_ in NPROBE:
            r = [T(ime, np_, n) for n in NITI]
            if any(r):
                out.append(f"| `{ime}` | {np_} | " + " | ".join(f"{100 * x['kv']:.1f} %".replace(".", ",") if x else ""
                                                             for x in r) + " |")

    out += ["", "## 6. Izgradnja: k-means (train) i punjenje listi (add)", "",
            "FAISS: `train` na 100.000 vektora (25 iteracija, sve tačke), `add` 1.000.000, jedno mjerenje po broju niti. "
            "Naše: `build-bench`, k-means sa `scalar` udaljenošću (bit-identičan sekvencijalnom), "
            "`static`, medijan 2 ponavljanja (7. 12.); `avx2x4` k-means samo za 1 i 16 niti, pod punom maskom.", "",
            "| niti | FAISS train s | FAISS add s | naš k-means `scalar` s | naš add s | naš k-means `avx2x4` s | "
            "naš add (`avx2x4`) s | FAISS recall@10 (nprobe 32) | FAISS imbalance |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for n in NITI:
        f = izg.get(n)
        s = km.get(("scalar", n))
        a = km.get(("avx2x4", n))
        out.append(f"| {n} | {z(f['train'], 3) if f else ''} | {z(f['add'], 3) if f else ''} | "
                   f"{z(s[0], 3) if s else ''} | {z(s[1], 3) if s else ''} | {z(a[0], 3) if a else ''} | "
                   f"{z(a[1], 3) if a else ''} | {z(f['recall'], 4) if f else ''} | {z(f['imb'], 4) if f else ''} |")

    kmf = izg.get("kmeans", {})
    if kmf:
        out += ["", "FAISS k-means razložen (`faiss.Clustering`, ista podešavanja; `iteration_stats`: `time` i "
                "`time_search` zbirno za 25 iteracija). Pretraga = dodjela tačaka najbližem centroidu "
                "(`IndexFlatL2.search`, BLAS `sgemm` + izbor najmanjeg); ostalo = računanje novih centroida i "
                "ostatak iteracije.", "",
                "| niti | ukupno s | pretraga s | ostalo s | udio pretrage |", "|---:|---:|---:|---:|---:|"]
        for n in NITI:
            if n in kmf:
                r = kmf[n]
                out.append(f"| {n} | {z(r['ukupno'], 3)} | {z(r['pretraga'], 3)} | {z(r['stat'] - r['pretraga'], 3)} | "
                           f"{100 * r['pretraga'] / r['stat']:.0f} % |".replace(".", ","))
    ab, abm = citaj_naizmjenicno()
    if ab:
        kr = max(len(v) for v in ab.values())
        out += ["", "## 7. Isti uslovi: FAISS i naše varijante naizmjenično (nprobe 32)", "",
                f"[`naizmjenicno.txt`](naizmjenicno.txt): {kr} kruga; u svakom krugu, za 1 pa 16 niti, redom `mem-bench`, "
                "`faiss-nasi` i naše tri varijante, svaki u svom procesu sa istom maskom. Vrijeme je medijan "
                "5 ponavljanja u krugu; u tabeli medijan krugova, u zagradi najmanje–najveće.", "",
                "| | 1 nit (P-jezgro) | 16 niti | S(16) |", "|---|---:|---:|---:|"]
        def opseg(v, dec=3):
            v = sorted(v)
            return f"{z(v[len(v) // 2], dec)} ({z(v[0], dec)}–{z(v[-1], dec)})"
        import statistics as st
        for ime in ["faiss-nasi"] + NASE:
            a1, a16 = ab.get((ime, 1)), ab.get((ime, 16))
            if a1 and a16:
                out.append(f"| `{ime}` s | {opseg(a1)} | {opseg(a16)} | "
                           f"{z(st.median(a1) / st.median(a16), 2)}× |")
        if abm:
            out.append(f"| `mem-bench` GB/s | {opseg(abm[1], 1)} | {opseg(abm[16], 1)} | |")
        out += ["", "| omjer T(FAISS) / T(naša) | 1 nit | 16 niti |", "|---|---:|---:|"]
        for ime in NASE:
            r = [st.median(ab[("faiss-nasi", n)]) / st.median(ab[(ime, n)]) if (ime, n) in ab and ("faiss-nasi", n) in ab
                 else None for n in (1, 16)]
            out.append(f"| `faiss-nasi` / `{ime}` | " + " | ".join(z(x, 2) + "×" if x else "" for x in r) + " |")
    out += ["", "## 8. Kontrola: naše varijante danas i 7. 12. (nprobe 32, iste maske)", "",
            "| varijanta | " + " | ".join(f"{n} niti danas / 7. 12." for n in NITI) + " |", "|---|" + "---:|" * len(NITI)]
    for v in NASE:
        out.append(f"| `{v}` | " + " | ".join(
            (f"{z(T(v, 32, n)['t'], 3)} / {z(sk[(v, n)], 3)}" if T(v, 32, n) and (v, n) in sk else "")
            for n in NITI) + " |")
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------- grafikoni

def tacka(m, ime, np_, n, x):
    r = m.get((ime, np_, n))
    if not r:
        return None
    return (x, r["qps"], f"{OPIS[ime]}, {n} niti, nprobe {np_}: {z(r['t'], 3)} s, {cijeli(r['qps'])} QPS, "
                         f"recall {z(r['recall'], 4)}")


def g_qps_niti(m):
    serije = []
    for ime in ["faiss-nasi", "faiss-sq8"] + NASE:
        tt = [p for n in NITI if (p := tacka(m, ime, 32, n, n))]
        if tt:
            serije.append((OPIS[ime], BOJA[ime], tt, False))
    qps = [p[1] for _, _, tt, _ in serije for p in tt]
    lo, hi = log_granice(qps)
    return linijski("Upita u sekundi po broju niti: FAISS i naše varijante",
                    "SIFT1M, 1000 upita, nprobe 32, iste liste i iste maske afiniteta; log skala",
                    serije, NITI, hi, "upita u sekundi (QPS, log)", "broj niti", pojasevi=PUNJENJE, log_y=True,
                    y_min=lo, x_min=0.5, x_max=16.5,
                    kraj=lambda ime, p: f"{cijeli(p[1])}")


def g_recall_qps(m, n=16):
    serije = []
    for ime in ["faiss"] + ["faiss-nasi", "faiss-sq8"] + NASE:
        tt = [p for np_ in NPROBE if (p := tacka(m, ime, np_, n, math.log2(np_)))]
        if tt:
            serije.append((OPIS[ime], BOJA[ime], tt, ime == "faiss"))
    if not serije:
        return None
    rec = {np_: m[("faiss-nasi", np_, n)]["recall"] for np_ in NPROBE if ("faiss-nasi", np_, n) in m}
    # nprobe i recall u jednom redu oznake ispod x-ose
    oznaka = {math.log2(np_): f"{np_} (recall {z(rec[np_], 3)})" for np_ in rec}
    qps = [p[1] for _, _, tt, _ in serije for p in tt]
    lo, hi = log_granice(qps)
    return linijski(f"Recall@10 i brzina po nprobe, {n} niti",
                    "ispod nprobe: recall@10 naših listi (isti za faiss-nasi, faiss-sq8 i naše varijante); "
                    "crtkano: FAISS sa svojim k-meansom",
                    serije, [math.log2(x) for x in NPROBE], hi, "upita u sekundi (QPS, log)", "nprobe (recall@10)",
                    log_y=True, y_min=lo, x_tekst=lambda x: oznaka.get(x, str(x)),
                    kraj=lambda ime, p: f"{cijeli(p[1])}")


def g_vrijeme(m):
    redovi = [i for i in SVE if m.get((i, 32, 1)) or m.get((i, 32, 16))]
    v1 = max(m[(i, 32, 1)]["t"] for i in redovi if (i, 32, 1) in m)
    v16 = max(m[(i, 32, 16)]["t"] for i in redovi if (i, 32, 16) in m)
    def val(n):
        return lambda r, j: m[(r, 32, n)]["t"] if (r, 32, n) in m else None
    return trake("Vrijeme za 1000 upita (nprobe 32)",
                 "lijevo jedna nit na P-jezgru, desno 16 niti (sva jezgra); kraće je bolje",
                 redovi, [("vrijeme", NITI_BOJE[2])],
                 [("1 nit (P-jezgro)", val(1), v1 * 1.18, lambda x: z(x, 2) + " s"),
                  ("16 niti", val(16), v16 * 1.25, lambda x: z(x, 3) + " s")],
                 opis_reda=lambda r: OPIS[r])


def g_omjer(m):
    """Omjer iz naizmjeničnog mjerenja (isti uslovi): medijan krugova, 1 i 16 niti."""
    import statistics as st
    ab, _ = citaj_naizmjenicno()
    if not ab:
        return None
    par = [("avx2x4", "avx2x4 (oba float)"), ("u8avx2b", "u8avx2b (uint8, 4× manje bajtova)"),
           ("u8avx2bq-liste", "u8avx2bq-liste (uint8 + lista jednom za sve upite)")]
    def vrijednost(n, j):
        a, b = ("faiss-nasi", n), (par[j][0], n)
        return st.median(ab[a]) / st.median(ab[b]) if a in ab and b in ab else None
    redovi = [1, 16]
    vmax = max((vrijednost(n, j) or 0) for n in redovi for j in range(len(par)))
    return trake("Koliko puta je naša varijanta brža od FAISS IVFFlat",
                 "isti uslovi (naizmjenično, medijan 3 kruga), nprobe 32, iste liste; T(faiss-nasi) / T(naša), 1× = jednako",
                 redovi, [(o, BOJA[a]) for a, o in par],
                 [("", vrijednost, vmax * 1.15, lambda x: z(x, 2) + "×")],
                 opis_reda=lambda n: "1 nit (P-jezgro)" if n == 1 else f"{n} niti")


def g_propusnost(m):
    _, _, mem = ranije()
    serije = [("mem-bench (čisto čitanje, 7. 12.)", BOJA["mem-bench"], [(n, mem[n], f"mem-bench {n} niti: {z(mem[n], 1)} GB/s")
                                                                         for n in NITI if n in mem], True)]
    for ime in ["faiss-nasi", "avx2x4", "faiss-sq8", "u8avx2b"]:
        tt = [(n, m[(ime, 32, n)]["gbps"], f"{OPIS[ime]}, {n} niti: {z(m[(ime, 32, n)]['gbps'], 1)} GB/s")
              for n in NITI if (ime, 32, n) in m]
        if tt:
            serije.append((OPIS[ime], BOJA[ime], tt, False))
    vmax = max(p[1] for _, _, tt, _ in serije for p in tt)
    return linijski("Logički protok skeniranja po broju niti (nprobe 32)",
                    "float varijante udare u zid memorije; FAISS SQ8 čita 4× manje bajtova, ali ostaje daleko ispod zida",
                    serije, NITI, vmax * 1.1, "GB/s pročitanih vektora iz listi", "broj niti", pojasevi=PUNJENJE,
                    x_min=0.5, x_max=16.5, kraj=lambda ime, p: f"{z(p[1], 1)}")


def g_izgradnja(izg):
    _, km, _ = ranije()
    redovi = [n for n in NITI if n in izg and n != "kmeans"]
    if not redovi:
        return None
    ser = [("FAISS (BLAS sgemm)", BOJA["faiss-nasi"]), ("naš, scalar", "#9a9893"),
           ("naš, avx2x4", BOJA["avx2x4"])]
    def km_v(n, j):
        return [izg[n]["train"], (km.get(("scalar", n)) or (None,))[0], (km.get(("avx2x4", n)) or (None,))[0]][j]
    def add_v(n, j):
        return [izg[n]["add"], (km.get(("scalar", n)) or (None, None))[1], (km.get(("avx2x4", n)) or (None, None))[1]][j]
    kmax = max(v for n in redovi for j in range(3) if (v := km_v(n, j)) is not None)
    amax = max(v for n in redovi for j in range(3) if (v := add_v(n, j)) is not None)
    return trake("Izgradnja indeksa: k-means (100.000 vektora, 25 iteracija) i punjenje listi (1.000.000)",
                 "sekunde, kraće je bolje; naši brojevi iz OpenMP faze (7. 12.), avx2x4 samo za 1 i 16 niti",
                 redovi, ser,
                 [("k-means (train)", km_v, kmax * 1.2, lambda x: z(x, 2) + " s"),
                  ("punjenje listi (add)", add_v, amax * 1.25, lambda x: z(x, 2) + " s")],
                 opis_reda=lambda n: f"{n} niti")


def g_isti_uslovi():
    ab, _ = citaj_naizmjenicno()
    if not ab:
        return None
    redovi = [i for i in ["faiss-nasi"] + NASE if (i, 1) in ab and (i, 16) in ab]
    kr = max(len(v) for v in ab.values())
    ser = [(f"krug {k + 1}", NITI_BOJE[k % len(NITI_BOJE)]) for k in range(kr)]
    def val(n):
        return lambda r, j: ab[(r, n)][j] if j < len(ab[(r, n)]) else None
    v1 = max(max(ab[(r, 1)]) for r in redovi)
    v16 = max(max(ab[(r, 16)]) for r in redovi)
    return trake("Isti uslovi: FAISS i naše varijante naizmjenično",
                 f"nprobe 32, 1000 upita; u svakom krugu redom mem-bench, faiss-nasi i naše varijante ({kr} kruga)",
                 redovi, ser,
                 [("1 nit (P-jezgro)", val(1), v1 * 1.2, lambda x: z(x, 2) + " s"),
                  ("16 niti", val(16), v16 * 1.25, lambda x: z(x, 3) + " s")],
                 opis_reda=lambda r: OPIS[r])


def main():
    m, izg, zag = citaj()
    SLIKE.mkdir(parents=True, exist_ok=True)
    (REZ / "tabele.md").write_text(tabele(m, izg, zag), encoding="utf-8")
    print("napisano:", REZ / "tabele.md")
    for ime, fn in {"01-qps-niti.svg": lambda: g_qps_niti(m), "02-recall-qps.svg": lambda: g_recall_qps(m),
                    "03-vrijeme.svg": lambda: g_vrijeme(m), "04-omjer.svg": lambda: g_omjer(m),
                    "05-propusnost.svg": lambda: g_propusnost(m), "06-izgradnja.svg": lambda: g_izgradnja(izg),
                    "07-isti-uslovi.svg": g_isti_uslovi}.items():
        s = fn()
        if s is None:
            print("preskoceno (nema podataka):", ime)
            continue
        (SLIKE / ime).write_text(s, encoding="utf-8")
        print("napisano:", SLIKE / ime)


if __name__ == "__main__":
    main()
