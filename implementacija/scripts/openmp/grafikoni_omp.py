"""Grafikoni (SVG) OpenMP faze iz istih podataka kao tabela_omp.py.

Upotreba (iz korijena repoa):
    python implementacija/scripts/openmp/grafikoni_omp.py              SIFT1M  -> docs/openmp/slike/
    python implementacija/scripts/openmp/grafikoni_omp.py siftsmall    SIFT10K -> docs/openmp/slike/siftsmall/ (proba)

Pravi 01-ubrzanje-niti, 02-efikasnost, 03-propusnost, 04-varijante, 05-raspored, 06-afinitet,
07-slabo-skaliranje, 08-recall-qps, 09-nlist, 10-kmeans, 11-lazno-dijeljenje, 12-vtune (iz
rezultati/vtune/pretraga.csv koji pravi vtune_pretraga.py), 13-pregled, 14-komad i 16-niti (iz serije
ponovljeno: 3 pokretanja procesa) i 15-blokovi (.svg); grafikon
čija serija nije izmjerena se preskače. SVG pomoćne funkcije i paleta su iz scripts/vtune/grafikoni.py.
Svaka tačka i traka ima <title> (opis pri prelasku mišem kad se SVG otvori direktno).
"""

import csv
import math
import statistics
import sys
from pathlib import Path

AKO = Path(__file__).resolve().parent
sys.path.insert(0, str(AKO))
sys.path.insert(0, str(AKO.parent / "vtune"))
from grafikoni import BOJE, MREZA, POVRSINA, TEKST, TEKST2, naslov, svg, tekst, traka_h, traka_v  # noqa: E402
from tabela_omp import (GLAVNE, REPO, VARIJANTE, citaj, kmeans_po_nitima, mem_po_nitima,  # noqa: E402
                        os_ubrzanje, ubrzanje)

# Boja prati varijantu u svim grafikonima (fiksan redoslijed palete).
BOJA = dict(zip(GLAVNE, BOJE))
OPIS = {"scalar": "scalar", "avx2x4": "avx2x4", "u8avx2b": "u8avx2b",
        "u8avx2bq": "u8avx2bq (blokovi upita)", "u8avx2bq-liste": "u8avx2bq-liste (po listama)"}
# Redni (ordinal) plavi niz za broj niti 1 < 4 < 8 < 16 (validiran, svijetlo -> tamno).
NITI_BOJE = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
POJAS = "#f1f0ec"
REF = "#52514e"


def z(x, dec=1):
    return f"{x:.{dec}f}".replace(".", ",")


def k(x):
    """Kratko: 950, 12k, 1,2M."""
    if x >= 1e6:
        return z(x / 1e6, 1) + "M"
    if x >= 1e4:
        return f"{x / 1e3:.0f}k"
    if x >= 1e3:
        return z(x / 1e3, 1) + "k"
    return f"{x:.0f}"


def osa(vmax, koraka=5):
    """Lijep vrh ose i podjele (1, 2, 2,5, 5 × 10^k)."""
    sirovi = max(vmax, 1e-9) / koraka
    p = 10 ** math.floor(math.log10(sirovi))
    korak = next(m * p for m in (1, 2, 2.5, 5, 10) if m * p >= sirovi)
    vrh = math.ceil(vmax / korak - 1e-9) * korak
    return vrh, [i * korak for i in range(int(round(vrh / korak)) + 1)]


def log_granice(vrijednosti):
    """Najbliži koraci 1-2-5 ispod najmanje i iznad najveće vrijednosti (za log osu)."""
    koraci = [m * 10 ** e for e in range(-3, 10) for m in (1, 2, 5)]
    return max(q for q in koraci if q <= min(vrijednosti)), min(q for q in koraci if q >= max(vrijednosti))


def oznaka_ose(v):
    return f"{v:.2f}".rstrip("0").rstrip(".").replace(".", ",")


def cijeli(x):
    return f"{x:,.0f}".replace(",", " ")


def sa_naslovom(el, opis):
    """Dodaje <title> (opis pri prelasku mišem) elementu '<tag .../>'."""
    tag = el[1:el.index(" ")]
    return el[:-2] + f"><title>{opis}</title></{tag}>"


def legenda2(x, y, stavke, sirina=740):
    """Legenda u više redova; stavka (boja, ime, crtkano)."""
    out, x0 = [], x
    for boja, ime, crtkano in stavke:
        w = 30 + 6.9 * len(ime)
        if x + w > x0 + sirina:
            x, y = x0, y + 18
        if crtkano:
            out.append(f'<line x1="{x}" y1="{y - 4}" x2="{x + 16}" y2="{y - 4}" stroke="{boja}" stroke-width="2" '
                       f'stroke-dasharray="4 3"/>')
            out.append(tekst(x + 22, y, ime, 12.5, TEKST2))
            w += 6
        else:
            out.append(f'<rect x="{x}" y="{y - 10}" width="12" height="12" rx="3" fill="{boja}"/>')
            out.append(tekst(x + 18, y, ime, 12.5, TEKST2))
        x += w
    return out, y


def razmakni(natpisi, vrh, dno, razmak=15):
    """Natpisi na kraju linija: (y, ...) poredani i razmaknuti da se ne preklapaju."""
    natpisi = sorted(natpisi, key=lambda n: n[0])
    ys = [n[0] for n in natpisi]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + razmak)
    if ys and ys[-1] > dno:
        ys = [y - (ys[-1] - dno) for y in ys]
    if ys and ys[0] < vrh:
        ys = [y + (vrh - ys[0]) for y in ys]
    return [(y,) + tuple(n[1:]) for y, n in zip(ys, natpisi)]


def linijski(naslov_t, podnaslov, serije, x_oznake, y_max, y_naslov, x_naslov, pojasevi=(), log_y=False,
             y_min=0.0, x_min=None, x_max=None, x_tekst=None, y_tekst=oznaka_ose, kraj=None):
    """Linijski grafikon. serije: lista (ime, boja, [(x, y, opis tačke)], crtkano). Natpis na kraju linije:
    kraj(ime, posljednja tačka) -> tekst (bez njega nema natpisa)."""
    S, desno, vis = 780, 176, 280
    x_min = min(x_oznake) if x_min is None else x_min
    x_max = max(x_oznake) if x_max is None else x_max
    t = naslov(naslov_t, podnaslov)
    leg, y_leg = legenda2(24, 84, [(b, i, c) for i, b, _, c in serije])
    t += leg
    vrh = y_leg + 34
    dno = vrh + vis
    if log_y:
        y_oznake = [m * 10 ** e for e in range(math.floor(math.log10(y_min)), math.ceil(math.log10(y_max)) + 1)
                    for m in (1, 2, 5) if y_min <= m * 10 ** e <= y_max]
        sy = lambda y: dno - vis * (math.log10(y) - math.log10(y_min)) / (math.log10(y_max) - math.log10(y_min))
    else:
        y_max, y_oznake = osa(y_max)
        sy = lambda y: dno - vis * (y - y_min) / (y_max - y_min)
    lijevo = max(64, 40 + 7 * max(len(y_tekst(y)) for y in y_oznake))
    sx = lambda x: lijevo + (S - lijevo - desno) * (x - x_min) / (x_max - x_min)
    for i, (a, b, ime) in enumerate(pojasevi):
        xa, xb = sx(a), sx(b)
        if i % 2 == 0:
            t.append(f'<rect x="{xa:.1f}" y="{vrh}" width="{xb - xa:.1f}" height="{vis}" fill="{POJAS}"/>')
        t.append(tekst((xa + xb) / 2, vrh - 8, ime, 11.5, TEKST2, "middle"))
    for y in y_oznake:
        yy = sy(y)
        t.append(f'<line x1="{lijevo}" y1="{yy:.1f}" x2="{S - desno}" y2="{yy:.1f}" stroke="{MREZA}" stroke-width="1"/>')
        t.append(tekst(lijevo - 8, yy + 4, y_tekst(y), 12, TEKST2, "end"))
    dva_reda = False
    for x in x_oznake:
        oz = x_tekst(x) if x_tekst else oznaka_ose(x)
        if isinstance(oz, tuple):
            dva_reda = True
            t.append(tekst(sx(x), dno + 33, oz[1], 11.5, TEKST2, "middle"))
            oz = oz[0]
        t.append(tekst(sx(x), dno + 18, oz, 12, TEKST2, "middle"))
    t.append(f'<text transform="translate(18,{vrh + vis / 2:.1f}) rotate(-90)" font-size="12" fill="{TEKST2}" '
             f'text-anchor="middle">{y_naslov}</text>')
    # Drugi red oznaka pomjera samo natpis ose i visinu slike; dno ostaje dno mreže,
    # jer ga sy koristi i za tačke ispod.
    dodatak = 15 if dva_reda else 0
    t.append(tekst((lijevo + S - desno) / 2, dno + dodatak + 38, x_naslov, 12, TEKST2, "middle"))
    natpisi = []
    for ime, boja, tacke, crtkano in serije:
        tacke = [p for p in tacke if p[1] is not None and (not log_y or p[1] > 0)]
        if not tacke:
            continue
        put = " ".join(f"{sx(x):.1f},{sy(min(y, y_max)):.1f}" for x, y, _ in tacke)
        crt = ' stroke-dasharray="6 4"' if crtkano else ""
        t.append(f'<polyline points="{put}" fill="none" stroke="{boja}" stroke-width="2" '
                 f'stroke-linejoin="round"{crt}/>')
        if not crtkano:
            for x, y, opis in tacke:
                if y <= y_max:
                    t.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="4" fill="{boja}" stroke="{POVRSINA}" '
                             f'stroke-width="2"><title>{opis}</title></circle>')
        natpis = kraj(ime, tacke[-1]) if kraj else None
        if natpis:
            natpisi.append((sy(min(tacke[-1][1], y_max)) + 4, boja, natpis))
    xk = S - desno + 14
    for y, boja, s in razmakni(natpisi, vrh + 8, vrh + vis + 4):
        t.append(f'<circle cx="{xk:.1f}" cy="{y - 4:.1f}" r="4" fill="{boja}"/>')
        t.append(tekst(xk + 9, y, s, 12, TEKST))
    return svg(S, dno + dodatak + 52, t)


def trake(naslov_t, podnaslov, redovi, serije, paneli, opis_reda=lambda r: r):
    """Vodoravne grupisane trake. serije: lista (ime, boja); paneli: lista (naslov, vrijednost(red, i_serije),
    vmax, format). Vrijednost None = nema trake."""
    S, lijevo, desno = 780, 196, 24
    h, razmak = 12, 2
    grupa = len(serije) * (h + razmak) + 16
    t = naslov(naslov_t, podnaslov)
    leg, y_leg = legenda2(24, 84, [(b, i, False) for i, b in serije])
    t += leg
    vrh = y_leg + (44 if len(paneli) > 1 or paneli[0][0] else 26)
    dno = vrh + grupa * len(redovi) - 10
    sirina = (S - lijevo - desno - 24 * (len(paneli) - 1)) / len(paneli)
    for p, (ime_p, _, vmax, _) in enumerate(paneli):
        x0 = lijevo + p * (sirina + 24)
        if ime_p:
            t.append(tekst(x0, vrh - 16, ime_p, 12.5, TEKST, tezina="600"))
        for m in osa(vmax)[1]:
            x = x0 + (sirina - 56) * m / vmax
            t.append(f'<line x1="{x:.1f}" y1="{vrh - 6}" x2="{x:.1f}" y2="{dno}" stroke="{MREZA}" stroke-width="1"/>')
            t.append(tekst(x, dno + 18, oznaka_ose(m), 12, TEKST2, "middle"))
    for i, red in enumerate(redovi):
        y = vrh + i * grupa
        t.append(tekst(lijevo - 12, y + len(serije) * (h + razmak) / 2 + 4, opis_reda(red), 13, TEKST, "end"))
        for p, (_, vrijednost, vmax, fmt) in enumerate(paneli):
            x0 = lijevo + p * (sirina + 24)
            for j, (ime, boja) in enumerate(serije):
                v = vrijednost(red, j)
                if v is None:
                    continue
                yy = y + j * (h + razmak)
                x1 = x0 + (sirina - 56) * min(v, vmax) / vmax
                t.append(sa_naslovom(traka_h(x0, x1, yy, h, boja), f"{opis_reda(red)}, {ime}: {fmt(v)}"))
                t.append(tekst(x1 + 5, yy + h - 2, fmt(v), 11.5, TEKST))
    return svg(S, dno + 34, t)


PUNJENJE = [(0.5, 4.5, "P-jezgra"), (4.5, 12.5, "+ E-jezgra"), (12.5, 16.5, "+ hyper-threading")]


def pojasevi_za(nmax):
    return [(a, min(b, nmax + 0.5), ime) for a, b, ime in PUNJENJE if a < nmax]


def g_ubrzanje(skup):
    s = citaj("skaliranje", skup)
    if not s:
        return None
    po = s.po_nitima()
    var = [v for v in GLAVNE if v in po]
    nmax = max(max(po[v]) for v in var)
    smax = max(ubrzanje(po[v], n) or 0 for v in var for n in po[v])
    y_max = osa(smax * 1.1)[0]
    serije = [(OPIS[v], BOJA[v], [(n, ubrzanje(po[v], n), f"{v}, {n} niti: {z(ubrzanje(po[v], n), 2)}×")
                                  for n in sorted(po[v])], False) for v in var]
    serije.append(("idealno (S = n)", REF, [(1, 1, ""), (min(nmax, y_max), min(nmax, y_max), "")], True))
    return linijski("Ubrzanje pretrage po broju niti (veće je bolje)",
                    "S(n) = T(1) / T(n), maska po redoslijedu punjenja: P-jezgra, pa E-jezgra, pa druga nit P-jezgara",
                    serije, list(range(1, nmax + 1)), y_max, "ubrzanje (×)", "broj niti",
                    pojasevi=pojasevi_za(nmax), x_min=0.5, x_max=nmax + 0.5,
                    kraj=lambda ime, p: None if ime.startswith("idealno") else f"{ime.split(' ')[0]} {z(p[1], 2)}×")


def g_efikasnost(skup):
    s = citaj("skaliranje", skup)
    if not s:
        return None
    po = s.po_nitima()
    var = [v for v in GLAVNE if v in po]
    nmax = max(max(po[v]) for v in var)
    emax = max((ubrzanje(po[v], n) or 0) / n for v in var for n in po[v])
    serije = [(OPIS[v], BOJA[v], [(n, ubrzanje(po[v], n) / n, f"{v}, {n} niti: E = {z(ubrzanje(po[v], n) / n, 2)}")
                                  for n in sorted(po[v])], False) for v in var]
    serije.append(("idealno (E = 1)", REF, [(0.5, 1, ""), (nmax + 0.5, 1, "")], True))
    return linijski("Efikasnost po broju niti (veće je bolje)",
                    "E(n) = S(n) / n; pad na E-jezgrima je i manja snaga E-jezgra, ne samo serijski dio",
                    serije, list(range(1, nmax + 1)), osa(max(1.1, emax * 1.05))[0], "efikasnost", "broj niti",
                    pojasevi=pojasevi_za(nmax), x_min=0.5, x_max=nmax + 0.5,
                    kraj=lambda ime, p: None if ime.startswith("idealno") else f"{ime.split(' ')[0]} {z(p[1], 2)}")


def g_propusnost(skup):
    s = citaj("skaliranje", skup)
    pun, _ = mem_po_nitima(skup)
    if not s or not pun:
        return None
    po = s.po_nitima()
    var = [v for v in GLAVNE if v in po]
    nmax = max(max(po[v]) for v in var)
    gmax = max([po[v][n]["gbps"] for v in var for n in po[v]] + list(pun.values()))
    serije = [(OPIS[v], BOJA[v], [(n, po[v][n]["gbps"], f"{v}, {n} niti: {z(po[v][n]['gbps'])} GB/s")
                                  for n in sorted(po[v])], False) for v in var]
    serije.append(("mem-bench: propusnost platforme", REF,
                   [(n, pun[n], f"mem-bench, {n} niti: {z(pun[n])} GB/s") for n in sorted(pun)], True))
    return linijski("Propusnost skeniranja vektora po broju niti (GB/s)",
                    "float varijante čitaju 4 B po vrijednosti, uint8 1 B; isprekidano: čisto čitanje memorije (mem-bench)",
                    serije, list(range(1, nmax + 1)), osa(gmax * 1.08)[0], "GB/s", "broj niti",
                    pojasevi=pojasevi_za(nmax), x_min=0.5, x_max=nmax + 0.5,
                    kraj=lambda ime, p: f"{ime.split(':')[0].split(' ')[0]} {z(p[1])}")


def g_varijante(skup):
    """Tačkasti grafikon: QPS svake varijante pri 1, 4, 8 i 16 niti (log osa)."""
    s = citaj("varijante", skup)
    if not s:
        return None
    po = s.po_nitima()
    var = [v for v in VARIJANTE if v in po]
    ns = sorted({n for v in var for n in po[v]})[:4]
    sve = [po[v][n]["qps"] for v in var for n in ns if n in po[v]]
    lo, hi = log_granice(sve)
    S, lijevo, desno, red_h = 780, 130, 100, 24
    t = naslov("Sve varijante pri 1, 4, 8 i 16 niti (upita u sekundi, log skala, veće je bolje)",
               "puna maska; desno je ubrzanje varijante od 1 do 16 niti; svi rezultati identični sekvencijalnom")
    leg, y_leg = legenda2(24, 84, [(b, f"{n} {'nit' if n == 1 else 'niti'}", False) for n, b in zip(ns, NITI_BOJE)])
    t += leg
    vrh = y_leg + 30
    dno = vrh + red_h * len(var)
    sx = lambda q: lijevo + (S - lijevo - desno) * (math.log10(q) - math.log10(lo)) / (math.log10(hi) - math.log10(lo))
    e = math.floor(math.log10(lo))
    while 10 ** e <= hi:
        for m in (1, 2, 5):
            q = m * 10 ** e
            if lo <= q <= hi:
                x = sx(q)
                t.append(f'<line x1="{x:.1f}" y1="{vrh - 8}" x2="{x:.1f}" y2="{dno}" stroke="{MREZA}" stroke-width="1"/>')
                t.append(tekst(x, dno + 18, cijeli(q), 11.5, TEKST2, "middle"))
        e += 1
    t.append(tekst((lijevo + S - desno) / 2, dno + 38, "upita u sekundi (QPS)", 12, TEKST2, "middle"))
    for i, v in enumerate(var):
        y = vrh + i * red_h + red_h / 2
        t.append(tekst(lijevo - 12, y + 4.5, v, 12.5, TEKST, "end"))
        tacke = [(n, po[v][n]["qps"]) for n in ns if n in po[v]]
        xs = [sx(q) for _, q in tacke]
        t.append(f'<line x1="{min(xs):.1f}" y1="{y:.1f}" x2="{max(xs):.1f}" y2="{y:.1f}" stroke="#c9c8c3" stroke-width="2"/>')
        for (n, q), boja in zip(tacke, NITI_BOJE):
            t.append(f'<circle cx="{sx(q):.1f}" cy="{y:.1f}" r="5" fill="{boja}" stroke="{POVRSINA}" stroke-width="2">'
                     f'<title>{v}, {n} {"nit" if n == 1 else "niti"}: {cijeli(q)} QPS</title></circle>')
        if 1 in po[v] and ns[-1] in po[v]:
            t.append(tekst(S - desno + 14, y + 4.5, f"{z(ubrzanje(po[v], ns[-1]), 1)}×", 12, TEKST))
    t.append(tekst(S - desno + 14, vrh - 12, f"S({ns[-1]})", 12, TEKST2))
    return svg(S, dno + 52, t)


def g_raspored(skup):
    s = citaj("raspored", skup)
    if not s:
        return None
    rasporedi = ["static", "dynamic", "guided"]
    niti = sorted({r["niti"] for r in s.svi("OMP")})
    var = [v for v in GLAVNE if s.svi("OMP", varijanta=v)]

    def udio(n):
        def f(v, j):
            t = {r["raspored"]: r["medijan"] for r in s.svi("OMP", varijanta=v, niti=n)}
            return min(t.values()) / t[rasporedi[j]] * 100 if rasporedi[j] in t else None
        return f
    return trake("Raspoređivanje iteracija: static, dynamic, guided",
                 "brzina u odnosu na najbolje raspoređivanje za istu varijantu i broj niti (100 % = najbrže)",
                 var, [(r, BOJE[i]) for i, r in enumerate(rasporedi)],
                 [(f"{n} niti", udio(n), 100, lambda x: z(x, 0) + " %") for n in niti])


KOMADI = ["static", "static:1", "dynamic", "dynamic:4", "dynamic:16", "dynamic:64", "guided", "guided:4", "guided:16"]
OPIS_KOMADA = {"static": "static (n/niti)", "static:1": "static:1 (kružno)", "dynamic": "dynamic (komad 1)",
               "guided": "guided (najmanje 1)", "guided:4": "guided (najmanje 4)", "guided:16": "guided (najmanje 16)"}
KOMAD_VAR = ["u8avx2b", "u8avx2bq", "u8avx2bq-liste"]


def medijani(s, varijanta, niti):
    """{raspored: medijan medijana svih pokretanja procesa} za varijantu i broj niti."""
    po = {}
    for x in s.svi("OMP", varijanta=varijanta, niti=niti):
        po.setdefault(x["raspored"], []).append(x["medijan"])
    return {r: statistics.median(v) for r, v in po.items()}


def g_komad(skup):
    s = citaj("ponovljeno", skup)
    if not s:
        return None
    var = [v for v in KOMAD_VAR if s.svi("OMP", varijanta=v)]
    niti = sorted({r["niti"] for r in s.svi("OMP")})
    redovi = [r for r in KOMADI if s.svi("OMP", raspored=r)]

    def udio(n):
        def f(r, j):
            # samo podrazumijevani broj blokova (raspored bez "/"); blokovi su u grafikonu 15
            t = {k: x for k, x in medijani(s, var[j], n).items() if "/" not in k}
            return min(t.values()) / t[r] * 100 if r in t else None
        return f
    return trake("Raspoređivanje i veličina komada",
                 "brzina u odnosu na najbolje za istu varijantu i broj niti (100 % = najbrže); "
                 "medijan 3 pokretanja; u8avx2bq sa 4 bloka po niti",
                 redovi, [(OPIS[v], BOJA[v]) for v in var],
                 [(f"{n} niti", udio(n), 100, lambda x: z(x, 0) + " %") for n in niti],
                 opis_reda=lambda r: OPIS_KOMADA.get(r, r))


def g_blokovi(skup):
    s = citaj("blokovi", skup)
    if not s:
        return None
    nq = s.svi("OMP")[0]["nq"]
    serije, sve_b, ymax = [], set(), 0.0
    for n, crtkano in ((16, False), (8, True)):
        for i, r in enumerate(["static", "dynamic", "guided"]):
            tacke = []
            for x in s.svi("OMP", niti=n):
                ime, b = x["raspored"].split("/")
                if ime != r:
                    continue
                b = int(b)
                sve_b.add(b)
                ms = x["medijan"] * 1e3
                ymax = max(ymax, ms)
                blok = math.ceil(nq / (b * n))
                tacke.append((math.log2(b), ms, f"{r}, {n} niti, {b} blokova po niti ({blok} upita u bloku): "
                                                f"{z(ms, 0)} ms"))
            if tacke:
                serije.append((f"{r}, {n} niti", BOJE[i], sorted(tacke), crtkano))
    if not serije:
        return None
    x_oz = sorted(math.log2(b) for b in sve_b)
    return linijski("u8avx2bq: broj blokova upita po niti",
                    "vrijeme pretrage 1000 upita; više blokova = bolja podjela posla, ali manje upita dijeli "
                    "jednu učitanu listu", serije, x_oz, ymax * 1.05, "vrijeme (ms)",
                    "blokova po niti (ispod: upita u bloku pri 16 niti)",
                    x_tekst=lambda x: (str(round(2 ** x)), f"{math.ceil(nq / (round(2 ** x) * 16))} upita"),
                    y_tekst=lambda v: f"{v:.0f}", kraj=lambda ime, p: ime if "16" in ime else None)


JEDINICA = {"u8avx2b": "upita", "u8avx2bq": "blokova", "u8avx2bq-liste": "listi"}
NITI_REDOVI = ["static", "dynamic", "guided", "dynamic:16"]
P_BOJA, E_BOJA, PRAZNO = BOJE[0], BOJE[1], "#c9c8c4"


def g_niti(skup):
    """Kraj zadnje iteracije svake niti (praćenje niti iz serije komad), P- i E-jezgra različitom bojom."""
    s = citaj("ponovljeno", skup)
    if not s or not s.svi("NIT"):
        return None
    nit = s.svi("NIT")
    n = max(r["niti"] for r in nit)
    kolone = [v for v in ("u8avx2b", "u8avx2bq-liste") if s.svi("NIT", varijanta=v, niti=n)]
    redovi = [r for r in NITI_REDOVI if any(s.svi("NIT", varijanta=v, niti=n, raspored=r) for v in kolone)]

    def srednje_pokretanje(v, r):
        """Od 3 pokretanja ono sa srednjim krajem petlje (najkasnija nit)."""
        po = {}
        for x in s.svi("NIT", varijanta=v, niti=n, raspored=r):
            po.setdefault(x["opis"], []).append(x)
        if not po:
            return []
        p = sorted(po.values(), key=lambda rows: max(x["kraj_ms"] for x in rows))
        return p[len(p) // 2]
    S, lijevo, desno, razmak_k = 780, 150, 24, 28
    vis, razmak_r = 92, 50
    sirina = (S - lijevo - desno - razmak_k * (len(kolone) - 1)) / len(kolone)
    t = naslov("Šta radi svaka nit: kada završi svoj dio posla",
               f"{n} niti, 1000 upita; visina = kraj zadnje iteracije niti, broj ispod = koliko je iteracija "
               f"uzela; od 3 pokretanja ono srednje")
    leg, y_leg = legenda2(24, 84, [(P_BOJA, "nit na P-jezgru", False), (E_BOJA, "nit na E-jezgru", False),
                                   (REF, "kraj petlje (sve niti čekaju najkasniju)", True)])
    t += leg
    vrh = y_leg + 44
    for k_i, v in enumerate(kolone):
        x0 = lijevo + k_i * (sirina + razmak_k)
        t.append(tekst(x0, vrh - 22, OPIS[v], 13, TEKST, tezina="600"))
        vmax = max(x["kraj_ms"] for r in redovi for x in srednje_pokretanje(v, r))
        vmax, _ = osa(vmax, 4)
        for r_i, r in enumerate(redovi):
            yb = vrh + r_i * (vis + razmak_r) + vis
            niti_r = sorted(srednje_pokretanje(v, r), key=lambda x: x["nit"])
            if k_i == 0:
                t.append(tekst(lijevo - 14, yb - vis / 2 + 4, OPIS_KOMADA.get(r, r), 13, TEKST, "end"))
            if not niti_r:
                continue
            t.append(f'<line x1="{x0}" y1="{yb}" x2="{x0 + sirina:.1f}" y2="{yb}" stroke="{MREZA}" stroke-width="1"/>')
            korak = sirina / len(niti_r)
            w = max(korak - 4, 3)
            sy = lambda ms: yb - vis * ms / vmax
            for x in niti_r:
                xx = x0 + x["nit"] * korak + (korak - w) / 2
                if x["jedinica"] == 0:
                    t.append(sa_naslovom(f'<rect x="{xx:.1f}" y="{yb - 2}" width="{w:.1f}" height="2" fill="{PRAZNO}"/>',
                                         f"nit {x['nit']}: bez posla"))
                    continue
                e = 2 * x["jedinica_e"] >= x["jedinica"]
                opis = (f"nit {x['nit']} ({'E' if e else 'P'}-jezgro): {x['jedinica']} {JEDINICA[v]}, "
                        f"kraj {z(x['kraj_ms'], 1)} ms")
                t.append(sa_naslovom(traka_v(xx, round(w, 1), yb, sy(x["kraj_ms"]), E_BOJA if e else P_BOJA, r=2), opis))
                t.append(tekst(xx + w / 2, yb + 11, str(x["jedinica"]), 9.5, TEKST2, "middle"))
            kraj = max(x["kraj_ms"] for x in niti_r)
            prosjek = sum(x["kraj_ms"] for x in niti_r) / len(niti_r)
            bez = sum(1 for x in niti_r if x["jedinica"] == 0)
            yk = sy(kraj)
            t.append(f'<line x1="{x0}" y1="{yk:.1f}" x2="{x0 + sirina:.1f}" y2="{yk:.1f}" stroke="{REF}" '
                     f'stroke-width="1.5" stroke-dasharray="5 3"/>')
            natpis = f"kraj {z(kraj, 0)} ms, niti čekaju {z(100 * (1 - prosjek / kraj), 0)} %"
            if bez:
                natpis += f", {bez} bez posla"
            t.append(tekst(x0, yk - 6, natpis, 11.5, TEKST2, oreol=True))
    dno = vrh + len(redovi) * (vis + razmak_r) - razmak_r
    return svg(S, dno + 24, t)


def g_afinitet(skup):
    s, sk = citaj("afinitet", skup), citaj("skaliranje", skup)
    if not s or not sk:
        return None
    t1 = {v: p[1]["medijan"] for v, p in sk.po_nitima().items() if 1 in p}
    maske = []
    for r in s.svi("OMP"):
        if (r["maska"], r["opis"]) not in maske:
            maske.append((r["maska"], r["opis"]))
    var = [v for v in GLAVNE if v in t1 and s.svi("OMP", varijanta=v)]

    def S(v, j):
        rr = s.svi("OMP", varijanta=v, maska=maske[j][0])
        return t1[v] / rr[-1]["medijan"] if rr else None
    vmax = max(S(v, j) or 0 for v in var for j in range(len(maske)))
    return trake("Hibridni procesor: koja jezgra (ubrzanje u odnosu na 1 nit na P-jezgru)",
                 "broj niti = broj logičkih jezgara u maski; P po jedno = bez hyper-threadinga",
                 var, [(f"{o.replace('logickih', 'logičkih')}", BOJE[i]) for i, (_, o) in enumerate(maske)],
                 [("", S, osa(vmax * 1.12)[0], lambda x: z(x, 2) + "×")])


def g_slabo(skup):
    s = citaj("slabo", skup)
    if not s:
        return None
    po = s.po_nitima()
    var = [v for v in GLAVNE if v in po]
    ns = sorted({n for v in var for n in po[v]})
    serije = [(OPIS[v], BOJA[v], [(n, ubrzanje(po[v], n), f"{v}, {n} niti ({po[v][n]['nq']} upita): "
                                   f"{z(po[v][n]['medijan'], 4)} s, efikasnost {z(ubrzanje(po[v], n), 2)}")
                                  for n in ns if n in po[v]], False) for v in var]
    serije.append(("idealno (isto vrijeme)", REF, [(ns[0], 1, ""), (ns[-1], 1, "")], True))
    nq1 = next(po[v][1]["nq"] for v in var if 1 in po[v])
    return linijski("Slabo skaliranje: posao raste sa brojem niti (veće je bolje)",
                    f"{nq1} upita po niti, maska po redoslijedu punjenja; efikasnost = T(1) / T(n), idealno 1",
                    serije, ns, 1.2, "efikasnost", "broj niti (i upita = niti × " + str(nq1) + ")",
                    x_min=0, x_max=ns[-1] + 0.5,
                    kraj=lambda ime, p: None if ime.startswith("idealno") else f"{ime.split(' ')[0]} {z(p[1], 2)}")


def g_recall_qps(skup):
    """Brzina (log) po nprobe; ispod svakog nprobe je recall@10 (isti za sve varijante, rezultati su identični)."""
    s = citaj("nprobe", skup)
    if not s:
        return None
    nmax = max(r["niti"] for r in s.svi("OMP"))
    serije, sve = [], []
    for v in GLAVNE:
        rr = sorted(s.svi("OMP", varijanta=v, niti=nmax), key=lambda r: r["nprobe"])
        if rr:
            serije.append((f"{OPIS[v]}, {nmax} niti", BOJA[v],
                           [(math.log2(r["nprobe"]), r["qps"], f"{v}, {nmax} niti, nprobe {r['nprobe']}: recall "
                             f"{z(r['recall'], 4)}, {cijeli(r['qps'])} QPS") for r in rr], False))
            sve += [r["qps"] for r in rr]
    rr = sorted(s.svi("OMP", varijanta="scalar", niti=1), key=lambda r: r["nprobe"])
    if rr:
        serije.append(("scalar, 1 nit (sekvencijalno)", REF, [(math.log2(r["nprobe"]), r["qps"], "") for r in rr], True))
        sve += [r["qps"] for r in rr]
    recall = {r["nprobe"]: r["recall"] for r in s.svi("OMP")}
    nprobe = sorted(recall)
    oznaka = {math.log2(n): (f"nprobe {n}", f"recall {z(recall[n], 3)}") for n in nprobe}
    lo, hi = log_granice(sve)
    # Linije koje se poklapaju (razlika ispod 10 % za svaki nprobe) sakrivaju jedna drugu: reći to u podnaslovu.
    qps = {v: {r["nprobe"]: r["qps"] for r in s.svi("OMP", varijanta=v, niti=nmax)} for v in ("scalar", "avx2x4")}
    poklapanje = qps["scalar"] and qps["scalar"].keys() == qps["avx2x4"].keys() and all(
        abs(qps["scalar"][n] / qps["avx2x4"][n] - 1) < 0.1 for n in qps["scalar"])
    return linijski(f"Recall@10 i brzina po nprobe ({nmax} niti; log skala, veće je bolje)",
                    ("veći nprobe: veći recall, manje upita u sekundi; recall isti za sve varijante; scalar i avx2x4 "
                     "se poklapaju (memorija)" if poklapanje else "veći nprobe = više pregledanih listi: veći recall, "
                     "manje upita u sekundi; recall je isti za sve varijante"),
                    serije, list(oznaka), hi, "upita u sekundi", "nprobe (broj pregledanih listi)",
                    log_y=True, y_min=lo, x_min=math.log2(nprobe[0]) - 0.5, x_max=math.log2(nprobe[-1]) + 0.5,
                    x_tekst=lambda x: oznaka[x], y_tekst=cijeli,
                    kraj=lambda ime, p: f"{'scalar, 1 nit' if 'sekvenc' in ime else ime.split(' ')[0].rstrip(',')} {k(p[1])}")


def g_nlist(skup):
    s = citaj("nlist", skup)
    if not s:
        return None
    nmax = max(r["niti"] for r in s.svi("OMP"))
    liste = sorted({r["nlist"] for r in s.svi("OMP")})
    var = [v for v in GLAVNE if s.svi("OMP", varijanta=v)]
    imb = {r["nlist"]: r["imbalance"] for r in s.svi("BUILD")}
    km = citaj("kmeans", skup)
    if km:
        for r in km.svi("BUILD"):
            imb.setdefault(r["nlist"], r["imbalance"])
    vr = {(nl, v): next((r for r in s.svi("OMP", varijanta=v, nlist=nl, niti=nmax)), None) for nl in liste for v in var}
    qmax = max(r["qps"] for r in vr.values() if r)
    S, lijevo, desno, vis = 780, 64, 24, 250
    t = naslov(f"Broj listi (nlist): brzina pretrage pri {nmax} niti, nprobe 32 (veće je bolje)",
               "više listi = kraće liste i manje skeniranih vektora po upitu, ali niži recall pri istom nprobe")
    leg, y_leg = legenda2(24, 84, [(BOJA[v], OPIS[v], False) for v in var])
    t += leg
    vrh = y_leg + 30
    dno = vrh + vis
    y_max, oznake = osa(qmax * 1.1)
    sy = lambda q: dno - vis * q / y_max
    for q in oznake:
        t.append(f'<line x1="{lijevo}" y1="{sy(q):.1f}" x2="{S - desno}" y2="{sy(q):.1f}" stroke="{MREZA}" stroke-width="1"/>')
        t.append(tekst(lijevo - 8, sy(q) + 4, k(q), 12, TEKST2, "end"))
    t.append(tekst(lijevo - 8, vrh - 12, "upita u sekundi", 12, TEKST2))
    sirina_g = (S - lijevo - desno) / len(liste)
    w, razmak = min(30, (sirina_g - 40) / len(var) - 2), 2
    for g, nl in enumerate(liste):
        cx = lijevo + sirina_g * (g + 0.5)
        x = cx - (len(var) * (w + razmak) - razmak) / 2
        for v in var:
            r = vr[(nl, v)]
            if r:
                t.append(sa_naslovom(traka_v(x, w, dno, sy(r["qps"]), BOJA[v]), f"nlist {nl}, {v}: {cijeli(r['qps'])} QPS"))
                t.append(tekst(x + w / 2, sy(r["qps"]) - 5, k(r["qps"]), 11, TEKST, "middle", oreol=True))
            x += w + razmak
        rec = next((r["recall"] for r in s.svi("OMP", nlist=nl)), None)
        t.append(tekst(cx, dno + 18, f"nlist {nl}", 12.5, TEKST, "middle", tezina="600"))
        dodatak = f"recall {z(rec, 3)}" + (f" · imbalance {z(imb[nl], 2)}" if nl in imb else "")
        t.append(tekst(cx, dno + 35, dodatak, 11.5, TEKST2, "middle"))
    return svg(S, dno + 50, t)


def g_kmeans(skup):
    s = citaj("kmeans", skup)
    if not s:
        return None
    po = kmeans_po_nitima(s)
    if 1 not in po:
        return None
    ns = sorted(po)
    nmax = ns[-1]
    serije = [("k-means (train)", BOJE[0], [(n, po[1]["kmeans_s"] / po[n]["kmeans_s"],
                                             f"k-means, {n} niti: {z(po[n]['kmeans_s'], 3)} s") for n in ns], False),
              ("punjenje listi (add)", BOJE[1], [(n, po[1]["add_s"] / po[n]["add_s"],
                                                  f"add, {n} niti: {z(po[n]['add_s'], 4)} s") for n in ns], False)]
    smax = max(p[1] for _, _, tacke, _ in serije for p in tacke)
    y_max = osa(smax * 1.15)[0]
    serije.append(("idealno (S = n)", REF, [(1, 1, ""), (min(nmax, y_max), min(nmax, y_max), "")], True))
    av = {r["niti"]: r for r in s.svi("BUILD", udaljenost="avx2x4")}
    pod = "scalar udaljenost, static, sume poravnate na 64 B; centroidi i liste bit-identični sekvencijalnim"
    if 1 in av and nmax in av:
        pod += f"; avx2x4: {z(av[1]['kmeans_s'], 2)} s → {z(av[nmax]['kmeans_s'], 2)} s"
    return linijski(f"Izgradnja indeksa: ubrzanje k-meansa i punjenja listi (1 nit: k-means {z(po[1]['kmeans_s'], 2)} s)",
                    pod, serije, list(range(1, nmax + 1)), y_max, "ubrzanje (×)", "broj niti",
                    pojasevi=pojasevi_za(nmax), x_min=0.5, x_max=nmax + 0.5,
                    kraj=lambda ime, p: None if ime.startswith("idealno") else f"{ime.split(' ')[0]} {z(p[1], 2)}×")


def g_lazno(skup):
    s = citaj("kmeans", skup)
    if not s:
        return None
    rasporedi = ["padded", "unpadded", "shared", "shared-padded"]
    kolone = []
    for r in s.svi("BUILD", udaljenost="scalar"):
        if r["maska"] == "FF" or r["opis"] == "OS":
            kk = (r["maska"], r["niti"], r["raspored"])
            if kk not in kolone:
                kolone.append(kk)
    if not kolone:
        return None

    def T(l, j):
        m, n, rsp = kolone[j]
        rr = s.svi("BUILD", raspored_suma=l, maska=m, niti=n, raspored=rsp, udaljenost="scalar")
        return rr[-1]["kmeans_s"] if rr else None
    tmax = max(T(l, j) or 0 for l in rasporedi for j in range(len(kolone)))
    opisi = {"padded": "padded (64 B)", "unpadded": "unpadded", "shared": "shared (naivno)",
             "shared-padded": "shared-padded"}
    return trake("Lažno dijeljenje: raspored suma po niti u k-meansu (vrijeme, manje je bolje)",
                 "shared: brojači svih niti u istoj keš liniji, upis za svaku tačku; shared-padded: isti niz, nit po liniji",
                 rasporedi, [(f"{n} niti, {rsp}" + (" (P-jezgra)" if m == "FF" else " (sva)"), BOJE[i])
                             for i, (m, n, rsp) in enumerate(kolone)],
                 [("", T, osa(tmax * 1.12)[0], lambda x: z(x, 3) + " s")], opis_reda=lambda r: opisi[r])


def g_vtune(skup):
    """VTune samo za vrijeme pretrage (vtune_pretraga.py): jezgra u radu, DRAM propusnost, Memory Bound."""
    p = REPO / "docs" / "openmp" / "rezultati" / "vtune" / "pretraga.csv"
    if skup != "sift" or not p.exists():
        return None
    with open(p, encoding="utf-8", newline="") as f:
        po = {(r["varijanta"], int(r["niti"])): r for r in csv.DictReader(f) if r.get("niti")}
    niti = [8, 16]
    var = [v for v in VARIJANTE if any((v, n) in po for n in niti)]
    if not var:
        return None

    def polje(ime):
        def vrijednost(v, j):
            x = po.get((v, niti[j]), {}).get(ime)
            return float(x) if x not in (None, "") else None
        return vrijednost
    dmax = max([polje("dram_citanje_gbs")(v, j) or 0 for v in var for j in range(2)] + [1])
    return trake("VTune: šta niti rade tokom pretrage",
                 "samo pretraga, bez učitavanja; 8 niti = P-jezgra sa HT (maska FF), 16 niti = sva logička jezgra (FFFF)",
                 var, [("8 niti (P-jezgra)", NITI_BOJE[2]), ("16 niti (sva jezgra)", NITI_BOJE[3])],
                 [("niti u radu (threading)", polje("cpu_threading"), 16, lambda x: z(x, 1)),
                  ("čitanje iz DRAM-a, GB/s", polje("dram_citanje_gbs"), osa(dmax * 1.15)[0], lambda x: z(x, 1)),
                  ("Memory Bound P-jezgara", polje("p_memory_bound"), 100, lambda x: z(x, 0) + " %")],
                 opis_reda=lambda v: v)


def g_pregled(skup):
    """Cijeli put: ubrzanje svake verzije u odnosu na sekvencijalni scalar (1 nit na P-jezgru), sa 1 i sa svim nitima."""
    s = citaj("skaliranje", skup)
    if not s:
        return None
    po = s.po_nitima()
    if 1 not in po.get("scalar", {}):
        return None
    t0 = po["scalar"][1]["medijan"]
    var = [v for v in GLAVNE if v in po]
    nmax = max(max(po[v]) for v in var)
    niti = [1, nmax]

    def S(v, j):
        return t0 / po[v][niti[j]]["medijan"] if niti[j] in po[v] else None
    smax = max(S(v, j) or 0 for v in var for j in range(2))
    opisi = {"scalar": "scalar", "avx2x4": "avx2x4 (SIMD, float)", "u8avx2b": "u8avx2b (uint8, blok)",
             "u8avx2bq": "u8avx2bq (grupisano)", "u8avx2bq-liste": "u8avx2bq-liste"}
    return trake("Cijeli put: ubrzanje u odnosu na sekvencijalni scalar",
                 f"osnova: scalar, 1 nit na P-jezgru ({z(t0, 2)} s za 1000 upita); svaka verzija sa 1 i {nmax} niti",
                 var, [("1 nit (P-jezgro)", NITI_BOJE[0]), (f"{nmax} niti (sva jezgra)", NITI_BOJE[3])],
                 [("", S, osa(smax * 1.12)[0], lambda x: z(x, 1) + "×")], opis_reda=lambda v: opisi.get(v, v))


def main(skup="sift"):
    slike = REPO / "docs" / "openmp" / "slike"
    if skup != "sift":
        slike = slike / skup
    slike.mkdir(parents=True, exist_ok=True)
    grafikoni = {
        "01-ubrzanje-niti.svg": g_ubrzanje, "02-efikasnost.svg": g_efikasnost, "03-propusnost.svg": g_propusnost,
        "04-varijante.svg": g_varijante, "05-raspored.svg": g_raspored, "06-afinitet.svg": g_afinitet,
        "07-slabo-skaliranje.svg": g_slabo, "08-recall-qps.svg": g_recall_qps, "09-nlist.svg": g_nlist,
        "10-kmeans.svg": g_kmeans, "11-lazno-dijeljenje.svg": g_lazno, "12-vtune.svg": g_vtune,
        "13-pregled.svg": g_pregled, "14-komad.svg": g_komad, "15-blokovi.svg": g_blokovi, "16-niti.svg": g_niti,
    }
    for ime, fn in grafikoni.items():
        sadrzaj = fn(skup)
        if sadrzaj is None:
            print("preskoceno (nema podataka):", ime)
            continue
        (slike / ime).write_text(sadrzaj, encoding="utf-8")
        print("napisano:", slike / ime)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "sift")
