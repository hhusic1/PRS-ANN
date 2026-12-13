"""Koliko je posla u jednoj iteraciji paralelne petlje pretrage (objašnjenje raspoređivanja, izvještaj §8).

Upotreba (iz korijena repoa):
    python implementacija/scripts/openmp/posao_po_jedinici.py [nlist] [nprobe] [broj_upita]

Čita centroide i veličine listi iz sačuvanog indeksa (data/sift/sift_ivf_nlist<nlist>_seed20261107.bin)
i prvih <broj_upita> upita, bira liste kao pretraga (nprobe najbližih centroida; ovdje u float64, pa je
moguća rijetka razlika na granici) i ispisuje:
  1. po upitu (u8avx2b) i po listi (u8avx2bq-liste): koliko je posao jedne iteracije nejednak
     (posao = broj vektora koje iteracija pregleda; za listu: veličina liste x broj upita koji je traže);
  2. static bez komada (svaka nit dobije uzastopni dio): posao najopterećenije niti / prosjek;
  3. guided: veličine komada redom (libgomp: komad = max(min_komad, ceil(preostalo / niti)));
  4. u8avx2bq po blokovima upita: koliko listi blok učita i koliko upita prosječno dijeli jednu
     učitanu listu, za 1..64 bloka po niti (bajtovi = vektori x 128 B, uint8).
"""

import math
import struct
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
DATA = REPO / "implementacija" / "data" / "sift"


def citaj_indeks(nlist):
    with open(DATA / f"sift_ivf_nlist{nlist}_seed20261107.bin", "rb") as f:
        f.read(8)
        nl, d, n = struct.unpack("<3Q", f.read(24))
        cent = np.frombuffer(f.read(nl * d * 4), dtype="<f4").reshape(nl, d).astype(np.float64)
        offset = np.frombuffer(f.read((nl + 1) * 8), dtype="<u8").astype(np.int64)
    return cent, np.diff(offset), d


def citaj_upite(n, d):
    raw = np.fromfile(DATA / "sift_query.fvecs", dtype="<f4", count=n * (d + 1)).reshape(n, d + 1)
    return raw[:, 1:].astype(np.float64)


def guided_komadi(n, niti, najmanje=1):
    out, preostalo = [], n
    while preostalo > 0:
        q = max(najmanje, math.ceil(preostalo / niti))
        q = min(q, preostalo)
        out.append(q)
        preostalo -= q
    return out


def static_max(posao, niti):
    dijelovi = np.array_split(posao, niti)
    po_niti = np.array([d.sum() for d in dijelovi])
    return po_niti.max() / po_niti.mean()


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    nlist = int(sys.argv[1]) if len(sys.argv) > 1 else 256
    nprobe = int(sys.argv[2]) if len(sys.argv) > 2 else 32
    nq = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
    cent, velicine, d = citaj_indeks(nlist)
    upiti = citaj_upite(nq, d)
    dist = ((upiti[:, None, :] - cent[None, :, :]) ** 2).sum(axis=2)
    # nprobe najbližih; jednake udaljenosti: manji ID (stabilno sortiranje po ID-u)
    probe = np.argsort(dist, axis=1, kind="stable")[:, :nprobe]

    po_upitu = velicine[probe].sum(axis=1)
    trazena = np.bincount(probe.ravel(), minlength=nlist)
    po_listi = velicine * trazena

    def opis(ime, x):
        return (f"{ime}: {len(x)} iteracija, posao (vektora) prosjek {x.mean():,.0f}, min {x.min():,.0f}, "
                f"max {x.max():,.0f}, max/prosjek {x.max() / x.mean():.2f}, CV {x.std() / x.mean():.2f}")

    print(f"SIFT1M, nlist {nlist}, nprobe {nprobe}, {nq} upita")
    print("1. " + opis("po upitu (u8avx2b)", po_upitu))
    print("   " + opis("po listi (u8avx2bq-liste)", po_listi))
    top = np.sort(po_listi)[::-1]
    print(f"   najvecih 10 listi nosi {top[:10].sum() / top.sum() * 100:.1f} % posla; "
          f"liste bez upita: {(trazena == 0).sum()}")
    print("2. static bez komada, posao najopterećenije niti / prosjek:")
    for n in (8, 16):
        print(f"   {n} niti: po upitu {static_max(po_upitu, n):.3f}, po listi {static_max(po_listi, n):.3f}")
    print("3. guided komadi (min 1):")
    for ime, ukupno in (("po upitu", nq), ("po listi", nlist)):
        for n in (8, 16):
            k = guided_komadi(ukupno, n)
            print(f"   {ime}, {n} niti: {len(k)} komada; prvih {n}: {k[:n]} "
                  f"(= {sum(k[:n]) / ukupno * 100:.0f} % iteracija u prvom krugu)")
    print("4. u8avx2bq po blokovima upita: ucitano listi i upita po učitanoj listi")
    print("   niti  blokova/nit  blokova  upita/blok  ucitano listi  GB iz listi  upita po ucitanoj listi")
    parova = nq * nprobe
    for n in (8, 16):
        for b in (1, 2, 4, 8, 16, 32, 64):
            dijelova = b * n
            blok = max(1, math.ceil(nq / dijelova))
            blokova = math.ceil(nq / blok)
            ucitano, vektora = 0, 0
            for i in range(blokova):
                liste = np.unique(probe[i * blok:(i + 1) * blok])
                ucitano += len(liste)
                vektora += velicine[liste].sum()
            print(f"   {n:4d}  {b:11d}  {blokova:7d}  {blok:10d}  {ucitano:13d}  {vektora * d / 1e9:11.2f}  "
                  f"{parova / ucitano:23.2f}")


if __name__ == "__main__":
    main()
