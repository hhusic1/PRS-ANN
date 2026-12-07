"""VTune metrike OpenMP faze samo za vrijeme pretrage (bez učitavanja podataka i indeksa).

Upotreba (iz korijena repoa, poslije vtune.ps1; VTune instaliran):
    python implementacija/scripts/openmp/vtune_pretraga.py [ime ...]
Podrazumijevano: avx2x4, u8avx2b, u8avx2bq i u8avx2bq-liste, svaka sa 8 i 16 niti.

Sažetak cijelog snimanja (vtune.ps1) uključuje i učitavanje baze i indeksa, koje radi jedna nit,
pa razvodnjava prosjeke (iskorištenost jezgara, DRAM GB/s). Pretraga je zadnji dio snimanja:
jedno zagrijavanje i R ponavljanja, ukupno T = (R + 1) x medijan (iz loga istog snimanja; ako loga
nema, najkraće T iz ostalih analiza istog imena). Izvještaji se prave samo za prozor
[E - 0,95 T, E - 0,05 T], gdje je E trajanje snimanja. `-report summary` vremenski filter ne
podržava, pa se koriste:
    vtune -report hotspots -group-by process -time-filter od:do    CPU vrijeme i top-down po procesu
    vtune -report hw-events -group-by package -time-filter od:do   brojači memorijskog kontrolera
DRAM promet = (UNC_M_CAS_COUNT_RD + UNC_M_CAS_COUNT_WR) x 64 B; na cijelom snimanju se slaže
sa prosjekom iz VTune sažetka (npr. avx2x4, 8 niti: 30,6 naspram 30,5 GB/s). To je promet cijelog
računara (i samog VTune-a), ne samo programa.

Piše:
    docs/openmp/rezultati/vtune/<ime>/<analiza>-pretraga.csv      izvještaj po procesu za prozor
    docs/openmp/rezultati/vtune/<ime>/memory-access-pretraga-dram.csv
    docs/openmp/rezultati/vtune/pretraga.csv                      jedan red po imenu
    docs/openmp/rezultati/vtune/pretraga.md                       tabele za izvještaj
"""

import csv
import os
import subprocess
import sys
import time
from pathlib import Path

VTUNE = r"C:\Program Files (x86)\Intel\oneAPI\vtune\latest\bin64\vtune.exe"
SIROVI = Path(os.environ.get("LOCALAPPDATA", "")) / "prs-vtune"
REZULTATI = Path(__file__).resolve().parents[3] / "docs" / "openmp" / "rezultati" / "vtune"
VARIJANTE = ["avx2x4", "u8avx2b", "u8avx2bq", "u8avx2bq-liste"]
ANALIZE = ["threading", "hotspots", "uarch-exploration", "memory-access"]
P, E = "Performance-core (P-core)", "Efficient-core (E-core)"


def dugo(putanja):
    """Putanja sa prefiksom \\\\?\\, da Windows dozvoli više od 260 znakova (repo može biti duboko)."""
    return Path("\\\\?\\" + str(Path(putanja).resolve()))


def iz_loga(log):
    """(ponavljanja, medijan_s, niti, logicki_gbps) iz reda CSV-OMP koji ispisuje omp-bench."""
    for red in dugo(log).read_text(encoding="utf-8-sig", errors="replace").splitlines():
        if red.startswith("CSV-OMP:"):
            p = red.split(":", 1)[1].strip().split(",")
            return int(p[5]), float(p[8]), int(p[6]), float(p[13])
    raise ValueError(f"nema reda CSV-OMP u {log}")


def trajanje_snimanja(sazetak):
    with open(dugo(sazetak), encoding="utf-8-sig", newline="") as f:
        for red in csv.reader(f):
            if len(red) >= 3 and red[1] == "Elapsed Time":
                return float(red[2])
    raise ValueError(f"nema Elapsed Time u {sazetak}")


def izvjestaj(argumenti, izlaz):
    """Pokrene vtune -report i vrati red procesa (ili paketa) kao rječnik.

    VTune ne podržava putanje duže od 260 znakova, pa se izvještaj piše pored sirovih rezultata
    (kratka putanja) i onda kopira u docs. VTune ponekad padne pri izlazu iako je izvještaj
    napisan, pa se gleda fajl, a ne izlazni kod; rezultat može biti i zaključan dok ga čita
    drugi vtune proces, pa se pokušava do tri puta.
    """
    kratko = SIROVI / f"_pretraga-{izlaz.parent.name}-{izlaz.name}"
    for pokusaj in range(3):
        if pokusaj:
            time.sleep(5)
        if kratko.exists():
            kratko.unlink()
        try:
            # VTune zna i zapeti pri izlazu nakon što je izvještaj napisan; zato granica od 2 minute.
            subprocess.run([VTUNE] + argumenti + ["-format", "csv", "-csv-delimiter", "comma", "-report-output",
                                                  str(kratko)], capture_output=True, timeout=120)
        except subprocess.TimeoutExpired:
            pass
        if kratko.exists() and kratko.stat().st_size > 0:
            podaci = kratko.read_bytes()
            dugo(izlaz).write_bytes(podaci)
            redovi = [r for r in csv.reader(podaci.decode("utf-8-sig").splitlines()) if r and not r[0].startswith("war:")]
            return dict(zip(redovi[0], next(r for r in redovi[1:] if r[0].startswith(("prs_ann", "package")))))
    raise RuntimeError(f"izvještaj nije napravljen: {izlaz}")


def kolona(red, prefiks, sufiks):
    for k, v in red.items():
        if k.startswith(prefiks) and k.endswith(sufiks) and v != "":
            return float(v)
    return None


def prozor(ime, analiza):
    folder = REZULTATI / ime
    log = folder / f"{analiza}-log.txt"
    if dugo(log).exists():
        rep, med, niti, gbps = iz_loga(log)
    else:
        drugi = [iz_loga(folder / f"{a}-log.txt") for a in ANALIZE if dugo(folder / f"{a}-log.txt").exists()]
        rep, med, niti, gbps = min(drugi, key=lambda x: (x[0] + 1) * x[1])
        print(f"  {ime}/{analiza}: nema loga, T iz drugog snimanja ({(rep + 1) * med:.2f} s)")
    t = (rep + 1) * med
    e = trajanje_snimanja(folder / f"{analiza}-summary.csv")
    return max(0.0, e - 0.95 * t), e - 0.05 * t, niti, med, gbps


def red_za(ime):
    folder = REZULTATI / ime
    red = {"ime": ime, "varijanta": ime.rsplit("-omp", 1)[0]}
    for analiza in ANALIZE:
        rezultat = SIROVI / f"{ime}-{analiza}"
        if not rezultat.exists():
            continue
        od, do, niti, med, gbps = prozor(ime, analiza)
        filt = ["-r", str(rezultat), "-time-filter", f"{od:.3f}:{do:.3f}"]
        p = izvjestaj(["-report", "hotspots", "-group-by", "process"] + filt, folder / f"{analiza}-pretraga.csv")
        cpu = float(p["CPU Time"]) / (do - od)
        if analiza == "threading":
            red.update(niti=niti, prozor_s=round(do - od, 3), medijan_threading_s=med)
            red["cpu_threading"] = round(cpu, 2)
            red["spin_udio"] = round(100 * float(p.get("CPU Time:Spin Time") or 0) / float(p["CPU Time"]), 2)
            red["cekanje_s"] = float(p.get("Wait Time") or 0)
        elif analiza == "hotspots":
            red["cpu_hotspots"] = round(cpu, 2)
        elif analiza == "uarch-exploration":
            red["cpu_uarch"] = round(cpu, 2)
            tp, te = kolona(p, "Clockticks:" + P, ""), kolona(p, "Clockticks:" + E, "")
            red["udio_e_ciklusa"] = round(100 * te / (tp + te), 1) if tp else None
            red["cpi_p"], red["cpi_e"] = kolona(p, "CPI Rate:" + P, ""), kolona(p, "CPI Rate:" + E, "")
            for oznaka, put in [("retiring", ":Retiring(%)"), ("frontend", ":Front-End Bound(%)"),
                                ("backend", ":Back-End Bound(%)"), ("memory_bound", ":Back-End Bound:Memory Bound(%)"),
                                ("l3_bound", ":Memory Bound:L3 Bound(%)"), ("dram_bound", ":Memory Bound:DRAM Bound(%)"),
                                ("core_bound", ":Back-End Bound:Core Bound(%)")]:
                red[f"p_{oznaka}"] = p.get(P + put.replace(":Memory Bound:", ":Back-End Bound:Memory Bound:"))
                red[f"p_{oznaka}"] = float(red[f"p_{oznaka}"]) if red[f"p_{oznaka}"] not in (None, "") else None
            red["e_retiring"] = kolona(p, E + ":Retiring(%)", "")
            red["e_backend"] = kolona(p, E + ":Back-End Bound(%)", "")
        elif analiza == "memory-access":
            red["ma_p_memory_bound"] = kolona(p, P + ":Memory Bound(%)", "")
            red["ma_p_l3_bound"] = kolona(p, P + ":Memory Bound:L3 Bound(%)", "")
            red["ma_p_dram_bound"] = kolona(p, P + ":Memory Bound:DRAM Bound(%)", "")
            red["ma_e_memory_bound"] = kolona(p, E + ":Memory Bound(%)", "")
            hw = izvjestaj(["-report", "hw-events", "-group-by", "package"] + filt,
                           folder / "memory-access-pretraga-dram.csv")
            rd = float(hw["Uncore Event Count:UNC_M_CAS_COUNT_RD"])
            wr = float(hw["Uncore Event Count:UNC_M_CAS_COUNT_WR"])
            red["dram_citanje_gbs"] = round(rd * 64 / (do - od) / 1e9, 2)
            red["dram_ukupno_gbs"] = round((rd + wr) * 64 / (do - od) / 1e9, 2)
            red["logicki_gbs_ma"] = gbps
            red["udio_iz_dram"] = round(100 * red["dram_citanje_gbs"] / gbps, 1)
    return red


def z(v, decimale=1):
    """Broj sa decimalnim zarezom za tabelu; '–' kad nema vrijednosti."""
    return "–" if v is None or v == "" else f"{float(v):.{decimale}f}".replace(".", ",")


def tabele(redovi):
    out = ["# VTune OpenMP faze, samo pretraga",
           "",
           "Generisano skriptom `implementacija/scripts/openmp/vtune_pretraga.py` iz sirovih rezultata `vtune.ps1`.",
           "Prozor: sredina pretrage (90 % trajanja zagrijavanja i ponavljanja), bez učitavanja podataka i indeksa.",
           "8 niti = maska FF (4 P-jezgra × 2 hyper-threading niti), 16 niti = maska FFFF (sva logička jezgra).",
           "",
           "## Iskorištenost jezgara (CPU vrijeme programa / trajanje prozora)",
           "",
           "| varijanta | niti | threading | hotspots | uarch | spin+overhead % CPU | čekanje s | prozor s |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in redovi:
        out.append(f"| `{r['varijanta']}` | {r.get('niti', '–')} | {z(r.get('cpu_threading'), 2)} | "
                   f"{z(r.get('cpu_hotspots'), 2)} | {z(r.get('cpu_uarch'), 2)} | {z(r.get('spin_udio'), 2)} | "
                   f"{z(r.get('cekanje_s'), 2)} | {z(r.get('prozor_s'), 2)} |")
    out += ["",
            "## Mikroarhitektura (uarch-exploration, % slotova P-jezgara)",
            "",
            "| varijanta | niti | Retiring | Front-End | Back-End | Memory Bound | L3 Bound | DRAM Bound | Core Bound | CPI P | CPI E | udio E ciklusa % |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in redovi:
        out.append(f"| `{r['varijanta']}` | {r.get('niti', '–')} | {z(r.get('p_retiring'))} | {z(r.get('p_frontend'))} | "
                   f"{z(r.get('p_backend'))} | {z(r.get('p_memory_bound'))} | {z(r.get('p_l3_bound'))} | "
                   f"{z(r.get('p_dram_bound'))} | {z(r.get('p_core_bound'))} | {z(r.get('cpi_p'), 2)} | "
                   f"{z(r.get('cpi_e'), 2)} | {z(r.get('udio_e_ciklusa'))} |")
    out += ["",
            "## Memorija (memory-access)",
            "",
            "DRAM = brojači memorijskog kontrolera (cijeli računar) u prozoru; logički = bajtovi koje pretraga obradi "
            "(isto snimanje, pod VTune-om).",
            "",
            "| varijanta | niti | DRAM čitanje GB/s | DRAM ukupno GB/s | logički GB/s | iz DRAM-a % | P Memory Bound % | P L3 Bound % | P DRAM Bound % | E Memory Bound % |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in redovi:
        out.append(f"| `{r['varijanta']}` | {r.get('niti', '–')} | {z(r.get('dram_citanje_gbs'))} | "
                   f"{z(r.get('dram_ukupno_gbs'))} | {z(r.get('logicki_gbs_ma'))} | {z(r.get('udio_iz_dram'), 0)} | "
                   f"{z(r.get('ma_p_memory_bound'))} | {z(r.get('ma_p_l3_bound'))} | {z(r.get('ma_p_dram_bound'))} | "
                   f"{z(r.get('ma_e_memory_bound'))} |")
    return "\n".join(out) + "\n"


def main(imena):
    if not imena:
        imena = [f"{v}-omp{n}" for v in VARIJANTE for n in (8, 16)]
    redovi = []
    for ime in imena:
        print(f"{ime} ...", flush=True)
        redovi.append(red_za(ime))
    polja = list(dict.fromkeys(k for r in redovi for k in r))
    with open(REZULTATI / "pretraga.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=polja)
        w.writeheader()
        w.writerows(redovi)
    (REZULTATI / "pretraga.md").write_text(tabele(redovi), encoding="utf-8")
    print(f"Upisano: {REZULTATI / 'pretraga.csv'}, {REZULTATI / 'pretraga.md'}")


if __name__ == "__main__":
    main(sys.argv[1:])
