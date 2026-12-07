"""Metrike koje VTune označava (crvene zastavice) za data snimanja.

Upotreba (iz korijena repoa; VTune instaliran, rezultati u %LOCALAPPDATA%\\prs-vtune):
    python implementacija/scripts/vtune/zastavice.py scalar avx2x4 u8avx2 u8avx2b u8avx2bq
OpenMP faza (imena <varijanta>-omp<niti>, izlaz u drugi folder):
    python implementacija/scripts/vtune/zastavice.py --izlaz docs/openmp/rezultati/vtune avx2x4-omp8 avx2x4-omp16

Za svaku varijantu i analizu (threading, hotspots, uarch-exploration, memory-access; koje postoje) pokreće
    vtune -report summary -r <rezultat> -report-knob show-issues=true -format text
i izdvaja označene metrike: to su redovi iza kojih VTune ispisuje opis problema
(redovi koji počinju sa '|'). Piše:
    docs/vtune/rezultati/oznacene-metrike.txt   spisak sa VTune-ovim opisima
    docs/vtune/rezultati/zastavice.csv          jedna zastavica po redu, sa grupom (za grafikon 15)
"""

import csv
import os
import re
import subprocess
import sys
from pathlib import Path

VTUNE = r"C:\Program Files (x86)\Intel\oneAPI\vtune\latest\bin64\vtune.exe"
SIROVI = Path(os.environ.get("LOCALAPPDATA", "")) / "prs-vtune"
REZULTATI = Path(__file__).resolve().parents[3] / "docs" / "vtune" / "rezultati"
ANALIZE = ["threading", "hotspots", "uarch-exploration", "memory-access"]   # threading samo u OpenMP fazi

# Grupa metrike po imenu (prvo poklapanje važi). "Back-End Bound" je zbir
# Memory Bound + Core Bound, pa je posebna grupa. "zauzetost" su zastavice koje
# VTune diže kad je jezgro VRLO zaposleno (visok Retiring, portovi skoro stalno
# rade): to nije čekanje, nego znak da je granica sam broj operacija.
GRUPE = [
    ("iskoristenost", ("Effective",)),
    ("back-end", ("Back-End Bound",)),
    ("zauzetost", ("Retiring", "Heavy Operations", "Few Uops", "Cycles of 3+", "ALU Operation",
                   "Port 0", "Port 1", "Port 5", "Port 6", "Load Operation", "Store Operation")),
    ("jezgro", ("Core Bound", "Port Utilization", "Cycles of", "Divider", "Serializing")),
    ("front-end", ("Front-End", "IFetch", "Decode", "ICache", "ITLB", "Branch Resteers")),
    ("spekulacija", ("Bad Speculation", "Mispredict", "Machine Clears")),
    ("memorija", ("Memory", "L1 ", "L2 ", "L3 ", "SQ Full", "DRAM", "Store", "Bandwidth", "Latency")),
    ("ostalo", ("",)),
]


def grupa(metrika):
    for ime, kljucevi in GRUPE:
        if any(metrika.startswith(k) or k in metrika for k in kljucevi):
            return ime
    return "ostalo"


def zastavice(tekst):
    """[(jezgro, metrika, vrijednost, opis)] iz tekstualnog sažetka sa opisima problema."""
    linije = tekst.splitlines()
    out, dio, prethodna, i = [], "ukupno", None, 0
    while i < len(linije):
        l = linije[i]
        if re.match(r"\s*Performance-core \(P-core\)\s*$", l):
            dio = "P-core"
        elif re.match(r"\s*Efficient-core \(E-core\)\s*$", l):
            dio = "E-core"
        if re.match(r"\s*\|", l):
            opis = []
            while i < len(linije) and re.match(r"\s*\|", linije[i]):
                opis.append(linije[i].strip(" |"))
                i += 1
            metrika, _, vrijednost = prethodna.strip().partition(":")
            jezgro = "ukupno" if metrika.startswith(("Effective", "Microarchitecture Usage")) else dio
            out.append((jezgro, metrika, vrijednost.strip(), " ".join(o for o in opis if o)))
            continue
        if l.strip():
            prethodna = l
        i += 1
    return out


def main(argumenti):
    folder, varijante = REZULTATI, list(argumenti)
    if "--izlaz" in varijante:
        i = varijante.index("--izlaz")
        folder = Path(varijante[i + 1])
        del varijante[i:i + 2]
    varijante = varijante or ["scalar", "avx2x4", "u8avx2", "u8avx2b", "u8avx2bq"]
    tekst = ["Metrike koje VTune oznacava (crvena zastavica), sa VTune-ovim opisom.",
             "Generisano: python implementacija/scripts/vtune/zastavice.py " + " ".join(argumenti or varijante),
             "Izvor: vtune -report summary -r %LOCALAPPDATA%\\prs-vtune\\<varijanta>-<analiza> "
             "-report-knob show-issues=true -format text", ""]
    redovi = []
    for v in varijante:
        for a in ANALIZE:
            rez = SIROVI / f"{v}-{a}"
            if not rez.exists():
                continue
            izlaz = subprocess.run([VTUNE, "-report", "summary", "-r", str(rez), "-report-knob", "show-issues=true",
                                    "-format", "text"], capture_output=True, text=True, encoding="utf-8",
                                   errors="replace").stdout
            nadjene = zastavice(izlaz)
            tekst.append(f"=== {v} / {a} ({len(nadjene)})")
            for jezgro, metrika, vrijednost, opis in nadjene:
                tekst.append(f"  [{jezgro}] {metrika}: {vrijednost}")
                tekst.append(f"      {opis[:400]}")
                redovi.append([v, a, jezgro, metrika, vrijednost, grupa(metrika)])
            if not nadjene:
                tekst.append("  (nema oznacenih metrika)")
            tekst.append("")
            print(f"{v} / {a}: {len(nadjene)}")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "oznacene-metrike.txt").write_text("\n".join(tekst) + "\n", encoding="utf-8")
    with open(folder / "zastavice.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["varijanta", "analiza", "jezgro", "metrika", "vrijednost", "grupa"])
        w.writerows(redovi)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1:])
