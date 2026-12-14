"""Tabele OpenMP faze iz rezultata skripte mjeri.ps1 (docs/openmp/dizajn.md, poređenja a-l).

Upotreba (iz korijena repoa):
    python implementacija/scripts/openmp/tabela_omp.py              SIFT1M  -> docs/openmp/rezultati/tabele.md
    python implementacija/scripts/openmp/tabela_omp.py siftsmall    SIFT10K -> docs/openmp/rezultati/tabele-siftsmall.md

Ulaz: docs/openmp/rezultati/<serija>[-siftsmall].txt sa redovima
    <tip>|<maska>|<opis>|<polja CSV-OMP / CSV-BUILD / CSV-MEM reda>
i linijama '# ...' (datum, stanje računara). Serija koje nema se preskače.

Formule:
    ubrzanje       S(n) = T(1) / T(n)            efikasnost E(n) = S(n) / n
    Karp-Flatt     e(n) = (1/S - 1/n) / (1 - 1/n)  eksperimentalno određen serijski dio
    Amdahl         1/S = f + (1 - f)/n; f najmanjim kvadratima na n = 2..4 (samo P-jezgra, sva iste
                   snage), granica ubrzanja 1/f
Na hibridnom procesoru e(n) za n > 4 nije samo serijski dio: E-jezgro i druga nit P-jezgra
imaju manje snage od P-jezgra, pa i to podiže e. Zato se Amdahl računa samo na P-jezgrima.
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
REZULTATI = REPO / "docs" / "openmp" / "rezultati"
GLAVNE = ["scalar", "avx2x4", "u8avx2b", "u8avx2bq", "u8avx2bq-liste"]
VARIJANTE = ["scalar", "scalar4", "scalar8", "scalar16", "auto", "omp", "avx2", "avx2x4", "avx2x8", "avx2x16",
             "u8", "u8avx2", "u8avx2b", "u8avx2bq", "u8avx2bq-liste"]
POLJA = {
    "OMP": "varijanta,skup,nlist,nprobe,nq,ponavljanja,niti,raspored,medijan,minimum,qps,skenirano,ns,gbps,"
           "recall,identicno,procesora".split(","),
    "BUILD": "skup,nlist,niti,raspored,raspored_suma,udaljenost,kmeans_s,add_s,imbalance,identicno_sacuvanom,"
             "max_razlika,procesora,recall".split(","),  # recall: novi redovi (stari ga nemaju, "–")
    "MEM": "mb,niti,medijan_s,gbps,procesora".split(","),
    # praćenje niti (jedno pokretanje): jedinice posla (upit, blok ili lista), od toga na E-jezgru, kraj zadnje
    "NIT": "varijanta,raspored,niti,nit,jedinica,jedinica_e,kraj_ms".split(","),
}
RASPOREDI_SUMA = ["padded", "unpadded", "shared", "shared-padded"]


def sufiks(skup):
    return "" if skup == "sift" else f"-{skup}"


def vrijednost(s):
    for tip in (int, float):
        try:
            return tip(s)
        except ValueError:
            pass
    return s


class Serija:
    """Redovi jedne serije: lista dict-ova sa poljima tip, maska, opis i poljima CSV reda."""

    def __init__(self, fajl):
        self.fajl, self.zaglavlje, self.redovi = fajl, [], []
        for linija in fajl.read_text(encoding="utf-8-sig").splitlines():
            linija = linija.lstrip("﻿").strip()
            if linija.startswith("#"):
                self.zaglavlje.append(linija.lstrip("# "))
            elif linija.count("|") >= 3:
                tip, maska, opis, csv = linija.split("|", 3)
                red = {"tip": tip, "maska": maska, "opis": opis}
                red.update(zip(POLJA[tip], (vrijednost(p) for p in csv.split(","))))
                self.redovi.append(red)

    def svi(self, tip, **uslovi):
        return [r for r in self.redovi if r["tip"] == tip and all(r.get(k) == v for k, v in uslovi.items())]

    def po_nitima(self, **uslovi):
        """{varijanta: {niti: red}} za OMP redove (zadnji red pobjeđuje)."""
        out = {}
        for r in self.svi("OMP", **uslovi):
            out.setdefault(r["varijanta"], {})[r["niti"]] = r
        return out


def citaj(serija, skup):
    fajl = REZULTATI / f"{serija}{sufiks(skup)}.txt"
    return Serija(fajl) if fajl.exists() else None


# ---------------------------------------------------------------------------
# Računanje (koriste ga i grafikoni_omp.py)
# ---------------------------------------------------------------------------

def ubrzanje(po_n, n, baza=1):
    if baza not in po_n or n not in po_n:
        return None
    return po_n[baza]["medijan"] / po_n[n]["medijan"]


def os_ubrzanje(po_os, po_pun, n):
    """Ubrzanje pod punom maskom u odnosu na T(1) na P-jezgru (maska po redoslijedu punjenja)."""
    if 1 not in po_pun or n not in po_os:
        return None
    return po_pun[1]["medijan"] / po_os[n]["medijan"]


def karp_flatt(s, n):
    if s is None or n <= 1:
        return None
    return (1 / s - 1 / n) / (1 - 1 / n)


def amdahl_f(po_n, nmax=4):
    """Serijski dio f iz 1/S - 1/n = f (1 - 1/n), najmanji kvadrati kroz nulu na n = 2..nmax."""
    br = naz = 0.0
    for n in range(2, nmax + 1):
        s = ubrzanje(po_n, n)
        if s is None:
            continue
        x = 1 - 1 / n
        br += (1 / s - 1 / n) * x
        naz += x * x
    return br / naz if naz else None


# ---------------------------------------------------------------------------
# Ispis
# ---------------------------------------------------------------------------

def z(x, dec=2, jed=""):
    if x is None:
        return "–"
    return f"{x:.{dec}f}".replace(".", ",") + jed


def cijeli(x):
    return f"{x:,.0f}".replace(",", " ")


def tabela(zaglavlje, redovi):
    out = ["| " + " | ".join(zaglavlje) + " |",
           "|" + "|".join(":---" if i == 0 else "---:" for i in range(len(zaglavlje))) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in redovi]
    return out + [""]


def stanje(s):
    return [f"*Izvor: `{s.fajl.relative_to(REPO).as_posix()}`; " + "; ".join(s.zaglavlje) + ".*", ""]


def identicno(red):
    return "da" if red["identicno"] == red["nq"] else f"**NE** ({red['identicno']}/{red['nq']})"


def sekcija_skaliranje(skup):
    s = citaj("skaliranje", skup)
    if not s:
        return []
    po = s.po_nitima()
    var = [v for v in GLAVNE if v in po]
    ns = sorted({n for v in var for n in po[v]})
    opis = {r["niti"]: f"{r['opis']} ({r['maska']})" for r in s.svi("OMP")}
    out = ["## (a, g) Jako skaliranje pretrage", "", *stanje(s),
           "Maska po redoslijedu punjenja: 1–4 jedna nit po P-jezgru, 5–12 dodaju E-jezgra, 13–16 drugu nit "
           "(hyper-threading) P-jezgara. Isti broj upita za svaki broj niti.", "",
           "**Vrijeme (medijan, s)**", ""]
    out += tabela(["niti", "jezgra (maska)"] + var,
                  [[n, opis[n]] + [z(po[v][n]["medijan"], 4) if n in po[v] else "–" for v in var] for n in ns])
    out += ["**Ubrzanje S(n) = T(1) / T(n)**", ""]
    out += tabela(["niti", "jezgra"] + var,
                  [[n, opis[n].split(" ")[0]] + [z(ubrzanje(po[v], n), 2, "×") for v in var] for n in ns])
    out += ["**Efikasnost E(n) = S(n) / n i Karp–Flatt e(n)**", ""]
    out += tabela(["niti"] + [f"{v} E" for v in var] + [f"{v} e" for v in var],
                  [[n] + [z(ubrzanje(po[v], n) / n if ubrzanje(po[v], n) else None, 2) for v in var]
                   + [z(karp_flatt(ubrzanje(po[v], n), n), 3) for v in var] for n in ns])
    red = []
    for v in var:
        p = po[v]
        naj = max(p, key=lambda n: ubrzanje(p, n) or 0)
        f = amdahl_f(p)
        provjera = "; ".join(f"n={n}: {identicno(p[n])}" for n in (1, max(p)) if n in p)
        red.append([v, z(p[1]["medijan"], 4) if 1 in p else "–", z(p[max(p)]["medijan"], 4),
                    f"{z(ubrzanje(p, naj), 2, '×')} (n={naj})", z(ubrzanje(p, max(p)), 2, "×"),
                    z(f, 3), z(1 / f if f and f > 0 else None, 1, "×"), provjera])
    out += ["**Sažetak i Amdahl** (f iz n = 2–4, samo P-jezgra; 1/f je granica ubrzanja za jezgra iste snage)", ""]
    out += tabela(["varijanta", "T(1) s", f"T({max(ns)}) s", "najveće S", f"S({max(ns)})", "Amdahl f", "1/f",
                   "identično sekvencijalnom"], red)
    os_ = citaj("skaliranje-os", skup)
    if os_:
        po_os = os_.po_nitima()
        var_os = [v for v in var if v in po_os]
        out += ["**Puna maska (Windows raspoređuje niti) naspram maske po redoslijedu punjenja.** Oba ubrzanja su u "
                "odnosu na istu osnovu, T(1) na P-jezgru iz tabele iznad: puna maska / maska od n jezgara. Sa punom "
                "maskom Windows može i jednu nit staviti na E-jezgro.", "", *stanje(os_)]
        out += tabela(["niti"] + var_os,
                      [[n] + [f"{z(os_ubrzanje(po_os[v], po[v], n), 2, '×')} / {z(ubrzanje(po[v], n), 2, '×')}"
                              for v in var_os] for n in ns])
    return out


def sekcija_varijante(skup):
    s = citaj("varijante", skup)
    if not s:
        return []
    po = s.po_nitima()
    var = [v for v in VARIJANTE if v in po]
    ns = sorted({n for v in var for n in po[v]})
    nmax = max(ns)
    t_scalar = po["scalar"][1]["medijan"] if "scalar" in po and 1 in po["scalar"] else None
    redovi = []
    for v in var:
        p = po[v]
        ok = all(r["identicno"] == r["nq"] for r in p.values())
        redovi.append([v, z(p[1]["medijan"], 4) if 1 in p else "–"] + [cijeli(p[n]["qps"]) if n in p else "–" for n in ns]
                      + [z(ubrzanje(p, nmax), 2, "×"),
                         z(t_scalar / p[nmax]["medijan"] if t_scalar and nmax in p else None, 1, "×"),
                         z(p[nmax]["gbps"], 1) if nmax in p else "–", "da" if ok else "**NE**"])
    out = ["## (b) Sve varijante pri 1, 4, 8 i 16 niti", "", *stanje(s),
           "Puna maska (sva logička jezgra), raspoređivanje dynamic. S(n) je u odnosu na istu varijantu sa jednom "
           "niti; zadnja kolona ubrzanja je u odnosu na scalar sa jednom niti (sekvencijalna polazna tačka).", ""]
    out += tabela(["varijanta", "T(1) s"] + [f"QPS {n}" for n in ns]
                  + [f"S({nmax})", f"× scalar(1) pri {nmax}", f"GB/s pri {nmax}", "identično (sve niti)"], redovi)
    return out


def sekcija_raspored(skup):
    s = citaj("raspored", skup)
    if not s:
        return []
    rasporedi = ["static", "dynamic", "guided"]
    redovi = []
    for v in GLAVNE:
        for n in sorted({r["niti"] for r in s.svi("OMP", varijanta=v)}):
            t = {r["raspored"]: r["medijan"] for r in s.svi("OMP", varijanta=v, niti=n)}
            if not t:
                continue
            naj, najg = min(t.values()), max(t.values())
            red = [v, n]
            for r in rasporedi:
                c = z(t.get(r), 4)
                red.append(f"**{c}**" if t.get(r) == naj else c)
            red.append(z((najg / naj - 1) * 100, 1, " %"))
            redovi.append(red)
    out = ["## (c) Raspoređivanje: static, dynamic, guided", "", *stanje(s),
           "Vrijeme (medijan, s), puna maska; najbolje podebljano. Zadnja kolona: koliko je najgore sporije od "
           "najboljeg.", ""]
    return out + tabela(["varijanta", "niti"] + rasporedi + ["najgore / najbolje"], redovi)


def sekcija_afinitet(skup):
    s = citaj("afinitet", skup)
    if not s:
        return []
    sk = citaj("skaliranje", skup)
    t1 = {v: p[1]["medijan"] for v, p in (sk.po_nitima().items() if sk else []) if 1 in p}
    maske = []
    for r in s.svi("OMP"):
        if (r["maska"], r["opis"]) not in maske:
            maske.append((r["maska"], r["opis"]))
    redovi = []
    for v in GLAVNE:
        red = [v]
        for m, o in maske:
            rr = [r for r in s.svi("OMP", varijanta=v, maska=m)]
            if not rr:
                red.append("–")
                continue
            t = rr[-1]["medijan"]
            red.append(z(t, 4) + (f" ({z(t1[v] / t, 2, '×')})" if v in t1 else ""))
        if len(red) > 1:
            redovi.append(red)
    out = ["## (d) Hibridni procesor i hyper-threading (maska afiniteta)", "", *stanje(s),
           "Vrijeme (medijan, s) i, u zagradi, ubrzanje u odnosu na jednu nit na P-jezgru (serija skaliranje, n = 1). "
           "Broj niti jednak broju logičkih jezgara u maski.", ""]
    return out + tabela(["varijanta"] + [f"{o} ({m})" for m, o in maske], redovi)


def sekcija_slabo(skup):
    s = citaj("slabo", skup)
    if not s:
        return []
    po = s.po_nitima()
    var = [v for v in GLAVNE if v in po]
    ns = sorted({n for v in var for n in po[v]})
    out = ["## (e) Slabo skaliranje", "", *stanje(s),
           "Broj upita raste sa brojem niti (isti broj upita po niti), maska po redoslijedu punjenja. Idealno je "
           "vrijeme isto za svaki n; efikasnost = T(1) / T(n).", ""]
    rows = []
    for n in ns:
        nq = next(po[v][n]["nq"] for v in var if n in po[v])
        rows.append([n, nq] + [f"{z(po[v][n]['medijan'], 4)} s ({z(ubrzanje(po[v], n), 2)})" if n in po[v] else "–"
                               for v in var])
    return out + tabela(["niti", "upita"] + var, rows)


def mem_po_nitima(skup):
    """({niti: GB/s} za masku po redoslijedu punjenja, {niti: GB/s} za punu masku)."""
    s = citaj("memorija", skup)
    if not s:
        return {}, {}
    pun, os_ = {}, {}
    for r in s.svi("MEM"):
        (os_ if r["opis"] == "OS" else pun)[r["niti"]] = r["gbps"]
    return pun, os_


def sekcija_memorija(skup):
    s = citaj("memorija", skup)
    if not s:
        return []
    pun, os_ = mem_po_nitima(skup)
    sk = citaj("skaliranje", skup)
    po = sk.po_nitima() if sk else {}
    var = [v for v in GLAVNE if v in po]
    opis = {r["niti"]: r["opis"] for r in s.svi("MEM") if r["opis"] != "OS"}
    rows = []
    for n in sorted(pun):
        red = [n, opis.get(n, ""), z(pun[n], 1), z(os_.get(n), 1)]
        for v in var:
            g = po[v][n]["gbps"] if n in po[v] else None
            red.append(f"{z(g, 1)} ({z(g / pun[n] * 100, 0, ' %')})" if g else "–")
        rows.append(red)
    out = ["## (f) Propusnost memorije", "", *stanje(s),
           "`mem-bench`: cjelobrojni zbir bafera od 1024 MB (vektorizovan; dynamic sa komadima od 256 KB, da brža jezgra uzmu više posla), čisto čitanje iz memorije. Pretraga: GB/s skeniranih vektora iz serije "
           "skaliranje i, u zagradi, udio propusnosti platforme pri istom broju niti.", ""]
    return out + tabela(["niti", "jezgra", "mem-bench GB/s", "mem-bench puna maska"] + [f"{v} GB/s" for v in var], rows)


def sekcija_nprobe(skup):
    s = citaj("nprobe", skup)
    if not s:
        return []
    rows = []
    for v in GLAVNE:
        for np_ in sorted({r["nprobe"] for r in s.svi("OMP", varijanta=v)}):
            p = {r["niti"]: r for r in s.svi("OMP", varijanta=v, nprobe=np_)}
            if not p:
                continue
            n1, nm = min(p), max(p)
            rows.append([v, np_, z(p[nm]["recall"], 4), cijeli(p[nm]["skenirano"]), cijeli(p[n1]["qps"]),
                         cijeli(p[nm]["qps"]), z(ubrzanje(p, nm, n1), 2, "×"),
                         "da" if all(r["identicno"] == r["nq"] for r in p.values()) else "**NE**"])
    out = ["## (h) nprobe: recall@10 naspram QPS-a", "", *stanje(s),
           "Puna maska; skenirano = prosječan broj vektora po upitu.", ""]
    return out + tabela(["varijanta", "nprobe", "recall@10", "skenirano", "QPS 1 nit", "QPS 16 niti", "S(16)",
                         "identično"], rows)


def sekcija_nlist(skup):
    s = citaj("nlist", skup)
    if not s:
        return []
    km = citaj("kmeans", skup)
    out = ["## (i, l) Broj listi (nlist) i imbalance faktor", "", *stanje(s),
           "Indeksi za veći nlist napravljeni su paralelnim k-meansom (scalar udaljenost, sve niti) i sačuvani; sve "
           "varijante pretrage rade na istom sačuvanom indeksu. Imbalance = nlist · Σ|Lᵢ|² / N² (1 = savršeno "
           "ravnomjerno).", ""]
    gradnja = s.svi("BUILD")
    if km:
        osnovni = kmeans_po_nitima(km)
        if osnovni:
            gradnja = [osnovni[max(osnovni)]] + gradnja
    out += tabela(["nlist", "niti", "k-means s", "add s", "imbalance", "isto kao sačuvani indeks"],
                  [[r["nlist"], r["niti"], z(r["kmeans_s"], 2), z(r["add_s"], 3), z(r["imbalance"], 3),
                    r["identicno_sacuvanom"]] for r in gradnja])
    rows = []
    for nl in sorted({r["nlist"] for r in s.svi("OMP")}):
        for v in GLAVNE:
            p = {r["niti"]: r for r in s.svi("OMP", varijanta=v, nlist=nl)}
            if not p:
                continue
            n1, nm = min(p), max(p)
            rows.append([nl, v, z(p[nm]["recall"], 4), cijeli(p[nm]["skenirano"]), cijeli(p[n1]["qps"]),
                         cijeli(p[nm]["qps"]), z(ubrzanje(p, nm, n1), 2, "×"),
                         "da" if all(r["identicno"] == r["nq"] for r in p.values()) else "**NE**"])
    out += ["Pretraga pri nprobe 32:", ""]
    return out + tabela(["nlist", "varijanta", "recall@10", "skenirano", "QPS 1 nit", "QPS 16 niti", "S(16)",
                         "identično"], rows)


def kmeans_po_nitima(s):
    """{niti: red} za k-means scalar, padded, static, maska po redoslijedu punjenja."""
    return {r["niti"]: r for r in s.svi("BUILD", raspored="static", raspored_suma="padded", udaljenost="scalar")
            if r["opis"] != "OS" and r["maska"] != "FF"}


def sekcija_kmeans(skup):
    s = citaj("kmeans", skup)
    if not s:
        return []
    po = kmeans_po_nitima(s)
    out = ["## (j, k) k-means i izgradnja listi (add)", "", *stanje(s),
           "scalar udaljenost (kao sekvencijalna verzija), sume po niti poravnate na 64 B, static, maska po "
           "redoslijedu punjenja. Identičnost: centroidi i liste bit-identični sačuvanom (sekvencijalnom) indeksu.", ""]
    rows = []
    for n in sorted(po):
        r = po[n]
        rows.append([n, r["opis"], z(r["kmeans_s"], 3), z(po[1]["kmeans_s"] / r["kmeans_s"] if 1 in po else None, 2, "×"),
                     z(r["add_s"], 4), z(po[1]["add_s"] / r["add_s"] if 1 in po else None, 2, "×"),
                     r["identicno_sacuvanom"], z(r.get("recall"), 4)])
    out += tabela(["niti", "jezgra", "k-means s", "S k-means", "add s", "S add", "identično", "recall@10"], rows)
    out += ["**Lažno dijeljenje: raspored suma po niti** (k-means s, medijan)", "",
            "padded = blok suma svake niti poravnat na 64 B; unpadded = blokovi namjerno pomjereni van poravnanja; "
            "shared = brojači i funkcija cilja svih niti jedan do drugog, ažurirani za svaku tačku; shared-padded = "
            "isti niz, svaka nit u svojoj keš liniji.", ""]
    kolone = []
    for r in s.svi("BUILD", udaljenost="scalar"):
        if r["raspored_suma"] in RASPOREDI_SUMA and (r["maska"] == "FF" or r["opis"] == "OS"):
            k = (r["maska"], r["niti"], r["raspored"])
            if k not in kolone:
                kolone.append(k)
    rows = []
    for l in RASPOREDI_SUMA:
        red = [l]
        for m, n, rsp in kolone:
            rr = [r for r in s.svi("BUILD", raspored_suma=l, maska=m, niti=n, raspored=rsp, udaljenost="scalar")]
            red.append(f"{z(rr[-1]['kmeans_s'], 3)} ({rr[-1]['identicno_sacuvanom']})" if rr else "–")
        rows.append(red)
    out += tabela(["raspored suma"] + [f"{n} niti, {rsp} ({m})" for m, n, rsp in kolone], rows)
    av = s.svi("BUILD", udaljenost="avx2x4")
    if av:
        out += ["**k-means sa avx2x4 udaljenošću** (OpenMP + AVX2). Drugi redoslijed sabiranja u udaljenosti "
                "promijeni poneku dodjelu tačke klasteru, pa Lloydove iteracije odu malo drugim putem: centroidi "
                "nisu isti kao kod scalar. recall@10 (nprobe 32) pokazuje koliko to mijenja tačnost.", ""]
        osnovni_recall = po[max(po)].get("recall") if po else None
        out += tabela(["niti", "k-means s", "add s", f"× scalar k-means", "isto kao sačuvani", "najveća razlika centroida",
                       "recall@10", "recall@10 scalar"],
                      [[r["niti"], z(r["kmeans_s"], 3), z(r["add_s"], 4),
                        z(po[r["niti"]]["kmeans_s"] / r["kmeans_s"] if r["niti"] in po else None, 2, "×"),
                        r["identicno_sacuvanom"], z(r["max_razlika"], 3), z(r.get("recall"), 4),
                        z(osnovni_recall, 4)] for r in av])
    return out


def main(skup="sift"):
    out = [f"# OpenMP faza: tabele ({'SIFT1M' if skup == 'sift' else 'SIFT10K, proba'})", "",
           "Napravljeno skriptom `implementacija/scripts/openmp/tabela_omp.py` iz rezultata "
           "`implementacija/scripts/openmp/mjeri.ps1`. Vremena su medijan ponavljanja; decimalni zarez.", ""]
    for sekcija in (sekcija_skaliranje, sekcija_varijante, sekcija_raspored, sekcija_afinitet, sekcija_slabo,
                    sekcija_memorija, sekcija_nprobe, sekcija_nlist, sekcija_kmeans):
        out += sekcija(skup)
    izlaz = REZULTATI / f"tabele{sufiks(skup)}.md"
    izlaz.write_text("\n".join(out), encoding="utf-8")
    print("napisano:", izlaz)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "sift")
