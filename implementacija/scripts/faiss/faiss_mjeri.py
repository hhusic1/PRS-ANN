"""Faza 4: FAISS IndexIVFFlat (CPU) na SIFT1M, u istim uslovima kao naša OpenMP mjerenja.

Upotreba (iz korijena repoa; Python sa faiss-cpu i numpy, implementacija/README.md, sekcija 9):
    python implementacija/scripts/faiss/faiss_mjeri.py                 sve -> docs/faiss/rezultati/faiss.txt
    python implementacija/scripts/faiss/faiss_mjeri.py --brzo          proba: 16 niti, nprobe 32, 1 ponavljanje
    python implementacija/scripts/faiss/faiss_mjeri.py --bez-kontrole  bez kontrolnog mjerenja prs_ann.exe
    python implementacija/scripts/faiss/faiss_mjeri.py --samo-kontrola samo prs_ann.exe, dopisuje u isti fajl
    python implementacija/scripts/faiss/faiss_mjeri.py --samo-niti 16 --bez-kontrole   ponovi FAISS za 16 niti
    python implementacija/scripts/faiss/faiss_mjeri.py --samo-kmeans   FAISS k-means razložen (pretraga / ostalo)
    python implementacija/scripts/faiss/faiss_mjeri.py --naizmjenicno 3   1 i 16 niti, FAISS i mi naizmjenično

Šta mjeri (1000 upita, k = 10, nlist 256; zagrijavanje + 5 ponavljanja, medijan):
  faiss        IndexIVFFlat koji FAISS sam napravi: k-means na sift_learn (100.000 vektora, 25 iteracija,
               isti seed kao naš indeks), pa add svih 1.000.000; vrijeme train i add se zapisuje
  faiss-nasi   IndexIVFFlat sa NAŠIM centroidima i listama iz sačuvanog indeksa
               (data/sift/sift_ivf_nlist256_seed20261107.bin, format u src/common/ivf_io.cpp): liste su
               iste kao kod nas, pa se poredi samo pretraga
  faiss-sq8    IndexIVFScalarQuantizer QT_8bit_direct, by_residual = False, sa našim listama: FAISS sa
               uint8 vektorima (1 B po dimenziji, kao naše u8 varijante; SIFT vrijednosti su cijeli brojevi
               0-255, pa je kodiranje tačno)
  za nprobe 1, 8, 32, 128 i 1, 4, 8, 16 niti.

Niti: svaki broj niti radi u novom procesu, sa maskom afiniteta iz docs/openmp/rezultati/maske.txt
(redoslijed punjenja kao u OpenMP seriji "skaliranje": P-jezgra, pa E-jezgra, pa hyper-threading).
Proces sam sebi postavi masku (SetProcessAffinityMask) prije učitavanja faiss-a; OMP_NUM_THREADS i
OPENBLAS_NUM_THREADS = n, plus faiss.omp_set_num_threads(n).

Kontrola: isti dan i isti uslovi, naš prs_ann.exe omp-bench (build/provjera) za avx2x4, u8avx2b i
u8avx2bq-liste sa istim maskama (dynamic, bez provjere), da poređenje ne zavisi od dana mjerenja.

Redovi u fajlu:  <tip>|<maska>|<opis>|<polja>
  FAISS      indeks,skup,nlist,nprobe,upita,ponavljanja,niti,medijan_s,min_s,qps,skenirano_po_upitu,
             recall10,udio_kvantizatora,gbps
  IZGRADNJA  indeks,niti,train_s,add_s,imbalance,recall10_nprobe32
  KMEANS     niti,ukupno_s,vrijeme_iz_statistike_s,od_toga_pretraga_s,iteracija   (--samo-kmeans)
  OMP        polja CSV-OMP reda iz prs_ann.exe (kao docs/openmp/rezultati/*.txt)
"""

import argparse
import datetime
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
IMPL = REPO / "implementacija"
DATA = IMPL / "data" / "sift"
NASI = DATA / "sift_ivf_nlist256_seed20261107.bin"
MASKE = REPO / "docs" / "openmp" / "rezultati" / "maske.txt"
IZLAZ = REPO / "docs" / "faiss" / "rezultati" / "faiss.txt"
EXE = IMPL / "build" / "provjera" / "prs_ann.exe"

NLIST, K, NQ, SEED = 256, 10, 1000, 20261107
NITI = [1, 4, 8, 16]
NPROBE = [1, 8, 32, 128]
INDEKSI = ["faiss", "faiss-nasi", "faiss-sq8"]
KONTROLA = ["avx2x4", "u8avx2b", "u8avx2bq-liste"]


# ---------------------------------------------------------------- pomoćno

def maske():
    """{n: (maska, opis)} iz maske.txt (pravi ga scripts/openmp/topologija.ps1)."""
    out = {}
    for red in MASKE.read_text(encoding="utf-8-sig").splitlines()[1:]:
        n, m, opis = red.split(",")
        out[int(n)] = (m, opis)
    return out


def stanje_racunara():
    """Isto kao Provjeri-Racunar u scripts/openmp/mjeri.ps1: napajanje, režim i pozadinsko opterećenje."""
    ps = r"""
try {
  $null = [Windows.System.Power.PowerManager, Windows.System.Power, ContentType = WindowsRuntime]
  $es = [Windows.System.Power.PowerManager]::EnergySaverStatus
  $nap = [Windows.System.Power.PowerManager]::PowerSupplyStatus
  $overlay = (Get-ItemProperty "HKLM:\SYSTEM\CurrentControlSet\Control\Power\User\PowerSchemes").ActiveOverlayAcPowerScheme
  $rezim = if ($overlay -eq "ded574b5-45a0-4f42-8737-46345c09c238") { "Best performance" } else { "overlay $overlay" }
  "# racunar: Energy Saver $es, napajanje $nap, rezim $rezim"
} catch { "# racunar: stanje napajanja nije procitano" }
$a = Get-Process | Select-Object Id, CPU; Start-Sleep -Seconds 2; $b = Get-Process | Select-Object Id, ProcessName, CPU
$top = $b | ForEach-Object { $p = $_; $o = $a | Where-Object Id -eq $p.Id; if ($o -and $p.CPU) { [pscustomobject]@{ n = $p.ProcessName; s = [math]::Round($p.CPU - $o.CPU, 2) } } } |
  Sort-Object s -Descending | Select-Object -First 3
"# pozadina (CPU sekundi u 2 s): " + (($top | ForEach-Object { "$($_.n) $($_.s)" }) -join ", ")
"""
    r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True)
    return [x for x in r.stdout.splitlines() if x.startswith("#")]


def postavi_masku(maska_hex):
    """Maska afiniteta za cijeli proces (kao start /affinity); vraća masku koju proces zaista ima."""
    import ctypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    h = ctypes.c_void_p(k32.GetCurrentProcess())
    if not k32.SetProcessAffinityMask(h, ctypes.c_size_t(int(maska_hex, 16))):
        raise OSError(f"SetProcessAffinityMask {maska_hex}: greska {ctypes.get_last_error()}")
    proc, sis = ctypes.c_size_t(), ctypes.c_size_t()
    k32.GetProcessAffinityMask(h, ctypes.byref(proc), ctypes.byref(sis))
    return f"{proc.value:X}"


def fvecs(np, put, n=None):
    """.fvecs/.ivecs: za svaki vektor dimenzija (int32), pa vrijednosti; vraća prvih n redova kao int32
    (za .fvecs pozivalac radi .view(np.float32): bitovi su float, ne cijeli brojevi)."""
    d = int(np.fromfile(put, dtype=np.int32, count=1)[0])
    a = np.memmap(put, dtype=np.int32, mode="r").reshape(-1, d + 1)
    return np.array(a[:n, 1:] if n else a[:, 1:])


def nasi_indeks(np, put):
    """Sačuvani PRS-ANN indeks (ivf_io.cpp): magic, nlist/d/n, centroidi, offseti, vektori, ID-evi."""
    with open(put, "rb") as f:
        if f.read(8) != b"PRSIVF01":
            raise ValueError(f"nije PRS-ANN indeks: {put}")
        nlist, d, n = (int(x) for x in np.frombuffer(f.read(24), dtype=np.uint64))
    o = 32
    cent = np.fromfile(put, np.float32, nlist * d, offset=o).reshape(nlist, d); o += nlist * d * 4
    offs = np.fromfile(put, np.uint64, nlist + 1, offset=o).astype(np.int64); o += (nlist + 1) * 8
    data = np.fromfile(put, np.float32, n * d, offset=o).reshape(n, d); o += n * d * 4
    ids = np.fromfile(put, np.int32, n, offset=o)
    return cent, offs, data, ids


def recall10(np, I, gt):
    """Kao recall_at_k u src/common/eval.cpp: udio vraćenih ID-eva koji su među pravih 10."""
    return float((I[:, :K, None] == gt[:, None, :K]).any(axis=2).sum()) / (I.shape[0] * K)


# ---------------------------------------------------------------- radnik (jedan broj niti)

def radnik(a):
    stvarna = postavi_masku(a.maska)            # prije faiss/numpy, da i njihove niti dobiju masku
    import numpy as np
    import faiss
    faiss.omp_set_num_threads(a.niti)
    nprobe = [int(x) for x in a.nprobe.split(",")]
    indeksi = a.indeksi.split(",")
    pref = f"{a.maska}|{a.opis}"
    print(f"# radnik: niti {a.niti}, faiss.omp_get_max_threads {faiss.omp_get_max_threads()}, "
          f"maska trazena {a.maska}, stvarna {stvarna}", flush=True)

    if a.kmeans:                                # samo FAISS k-means, razložen na pretragu i ostatak
        learn = fvecs(np, DATA / "sift_learn.fvecs").view(np.float32)
        cp = faiss.ClusteringParameters()
        cp.niter, cp.seed, cp.max_points_per_centroid = 25, SEED, 1000
        clus = faiss.Clustering(learn.shape[1], NLIST, cp)
        q = faiss.IndexFlatL2(learn.shape[1])
        t0 = time.perf_counter()
        clus.train(learn, q)
        ukupno = time.perf_counter() - t0
        st = clus.iteration_stats
        zadnja = st.at(st.size() - 1)          # time i time_search su zbirni od početka treninga
        print(f"KMEANS|{pref}|{a.niti},{ukupno:.6f},{zadnja.time:.6f},{zadnja.time_search:.6f},{st.size()}",
              flush=True)
        return

    xq = fvecs(np, DATA / "sift_query.fvecs", NQ).view(np.float32)
    gt = fvecs(np, DATA / "sift_groundtruth.ivecs", NQ)
    d = xq.shape[1]
    drzi = []                                   # Python mora držati kvantizatore (indeks ih ne posjeduje)
    gotovi = {}

    if "faiss" in indeksi:
        learn = fvecs(np, DATA / "sift_learn.fvecs").view(np.float32)
        base = fvecs(np, DATA / "sift_base.fvecs").view(np.float32)
        q = faiss.IndexFlatL2(d); drzi.append(q)
        ix = faiss.IndexIVFFlat(q, d, NLIST, faiss.METRIC_L2)
        ix.cp.niter = 25
        ix.cp.seed = SEED
        ix.cp.max_points_per_centroid = 1000    # svih 100.000 tačaka (podrazumijevano bi uzorkovao 65.536)
        t0 = time.perf_counter(); ix.train(learn)
        t1 = time.perf_counter(); ix.add(base)
        t2 = time.perf_counter()
        vel = np.array([ix.invlists.list_size(i) for i in range(NLIST)], dtype=np.float64)
        imb = NLIST * float((vel ** 2).sum()) / float(vel.sum()) ** 2
        ix.nprobe = 32
        rec = recall10(np, ix.search(xq, K)[1], gt)
        print(f"IZGRADNJA|{pref}|faiss,{a.niti},{t1 - t0:.6f},{t2 - t1:.6f},{imb:.4f},{rec:.4f}", flush=True)
        del learn, base
        gotovi["faiss"] = (ix, 4)

    if "faiss-nasi" in indeksi or "faiss-sq8" in indeksi:
        cent, offs, data, ids = nasi_indeks(np, NASI)
        ids64 = ids.astype(np.int64)
        if "faiss-nasi" in indeksi:
            q = faiss.IndexFlatL2(d); q.add(cent); drzi.append(q)
            ix = faiss.IndexIVFFlat(q, d, NLIST, faiss.METRIC_L2)
            assert ix.is_trained and ix.code_size == d * 4
            for c in range(NLIST):
                p, r = int(offs[c]), int(offs[c + 1])
                if r > p:
                    kod = np.ascontiguousarray(data[p:r]).view(np.uint8)
                    ix.invlists.add_entries(c, r - p, faiss.swig_ptr(ids64[p:r]), faiss.swig_ptr(kod))
            ix.ntotal = data.shape[0]
            gotovi["faiss-nasi"] = (ix, 4)
        if "faiss-sq8" in indeksi:
            q = faiss.IndexFlatL2(d); q.add(cent); drzi.append(q)
            ix = faiss.IndexIVFScalarQuantizer(q, d, NLIST, faiss.ScalarQuantizer.QT_8bit_direct,
                                               faiss.METRIC_L2, False)
            ix.train(cent)                      # kvantizator je gotov; QT_8bit_direct nema šta da uči
            assert ix.is_trained and ix.code_size == d
            for c in range(NLIST):
                p, r = int(offs[c]), int(offs[c + 1])
                if r > p:
                    kod = np.ascontiguousarray(data[p:r].astype(np.uint8))
                    ix.invlists.add_entries(c, r - p, faiss.swig_ptr(ids64[p:r]), faiss.swig_ptr(kod))
            ix.ntotal = data.shape[0]
            gotovi["faiss-sq8"] = (ix, 1)
        del data

    stats = faiss.cvar.indexIVF_stats
    for ime in indeksi:
        ix, bajtova = gotovi[ime]
        for npr in nprobe:
            ix.nprobe = npr
            stats.reset()
            _, I = ix.search(xq, K)            # zagrijavanje; iz njega statistika i recall
            skenirano = stats.ndis / NQ
            udio_kv = stats.quantization_time / stats.search_time if stats.search_time > 0 else 0.0
            rec = recall10(np, I, gt)
            t = []
            for _ in range(a.ponavljanja):
                t0 = time.perf_counter()
                ix.search(xq, K)
                t.append(time.perf_counter() - t0)
            med, mn = statistics.median(t), min(t)
            gbps = skenirano * NQ * d * bajtova / med / 1e9
            print(f"FAISS|{pref}|{ime},sift,{NLIST},{npr},{NQ},{a.ponavljanja},{a.niti},{med:.6f},{mn:.6f},"
                  f"{NQ / med:.1f},{skenirano:.0f},{rec:.4f},{udio_kv:.4f},{gbps:.3f}", flush=True)


# ---------------------------------------------------------------- glavni proces

def zaglavlje():
    import faiss
    import numpy as np
    libs = Path(faiss.__file__).resolve().parents[1] / "faiss_cpu.libs"
    dll = ", ".join(sorted(p.name for p in libs.glob("*.dll"))) if libs.exists() else "?"
    simd = faiss.SIMDConfig
    return [f"# serija faiss, skup sift, {datetime.datetime.now():%Y-%m-%d %H:%M}",
            f"# faiss {faiss.__version__}, numpy {np.__version__}, Python {sys.version.split()[0]}",
            f"# faiss SIMD nivo {simd.get_level_name()}, dinamicki odabir {simd.has_dynamic_dispatch()}, "
            f"kompajlirani nivoi {bin(faiss.compiled_simd_levels())}, opcije '{faiss.get_compile_options()}'",
            f"# biblioteke uz faiss: {dll}"] + stanje_racunara()


def pokreni_radnika(n, maska, opis, args, ispis):
    env = dict(os.environ, OMP_NUM_THREADS=str(n), OPENBLAS_NUM_THREADS=str(n))
    cmd = [sys.executable, str(Path(__file__).resolve()), "--radnik", "--niti", str(n), "--maska", maska,
           "--opis", opis, "--ponavljanja", str(args.ponavljanja), "--nprobe", args.nprobe,
           "--indeksi", args.indeksi] + (["--kmeans"] if args.samo_kmeans else [])
    with subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, text=True) as p:
        for red in p.stdout:
            red = red.rstrip("\n")
            print(f"  {datetime.datetime.now():%H:%M:%S} {red}", flush=True)
            ispis(red)
    if p.returncode:
        raise SystemExit(f"radnik za {n} niti je pao (kod {p.returncode})")


def kontrola(n, maska, opis, varijanta, npr, ispis, mem=False):
    """Naš omp-bench (ili mem-bench) sa istom maskom (kao Pokreni u scripts/openmp/mjeri.ps1)."""
    # Komanda ide kao jedan string (ne lista): lista bi navodnike escapeovala sa \", što cmd ne razumije.
    exe = EXE.relative_to(IMPL)
    arg = f"mem-bench 1024 {n} 5" if mem else f"omp-bench data/sift {NLIST} {npr} {NQ} 5 {varijanta} {n} dynamic 0"
    kom = f'start "" /b /wait /affinity {maska} {exe} {arg}'
    r = subprocess.run(f"cmd /c {kom}", cwd=IMPL, capture_output=True, text=True)
    oznaka = "CSV-MEM: " if mem else "CSV-OMP: "
    redovi = [x for x in r.stdout.splitlines() if x.startswith(oznaka)]
    if not redovi:
        raise SystemExit(f"nema {oznaka.strip()} reda: {kom}\n{r.stdout[-500:]}{r.stderr[-500:]}")
    for x in redovi:
        red = f"{'MEM' if mem else 'OMP'}|{maska}|{opis}|" + x[len(oznaka):]
        print(f"  {datetime.datetime.now():%H:%M:%S} {red}", flush=True)
        ispis(red)


def naizmjenicno(a, m):
    """Isti uslovi za FAISS i nas: u svakom krugu, za 1 i 16 niti, redom mem-bench, faiss-nasi i naše
    varijante (nprobe 32). Tako promjena stanja računara (pozadina, temperatura) pogodi sve podjednako."""
    izlaz = Path(a.izlaz).with_name("naizmjenicno.txt")
    izlaz.write_text("", encoding="utf-8")

    def ispis(red):
        if not red.startswith("# radnik"):
            with izlaz.open("a", encoding="utf-8") as f:
                f.write(red + "\n")

    ispis(f"# serija naizmjenicno ({a.naizmjenicno} kruga), skup sift, {datetime.datetime.now():%Y-%m-%d %H:%M}")
    for red in zaglavlje()[1:4] + stanje_racunara():
        ispis(red)
    a.nprobe, a.indeksi, a.ponavljanja = "32", "faiss-nasi", 5
    t0 = time.time()
    for k in range(1, a.naizmjenicno + 1):
        for n in (1, 16):
            maska, opis = m[n]
            print(f"=== krug {k}, {n} niti, maska {maska} ===", flush=True)
            ispis(f"# krug {k}, {datetime.datetime.now():%H:%M:%S}")
            kontrola(n, maska, opis, None, None, ispis, mem=True)
            pokreni_radnika(n, maska, opis, a, ispis)
            for v in KONTROLA:
                kontrola(n, maska, opis, v, 32, ispis)
    for red in stanje_racunara():
        ispis(red.replace("# racunar:", "# racunar na kraju:").replace("# pozadina", "# pozadina na kraju"))
    print(f"gotovo za {(time.time() - t0) / 60:.1f} min, {izlaz}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--radnik", action="store_true")
    p.add_argument("--niti", type=int)
    p.add_argument("--maska")
    p.add_argument("--opis", default="")
    p.add_argument("--ponavljanja", type=int, default=5)
    p.add_argument("--nprobe", default=",".join(map(str, NPROBE)))
    p.add_argument("--indeksi", default=",".join(INDEKSI))
    p.add_argument("--brzo", action="store_true")
    p.add_argument("--bez-kontrole", action="store_true")
    p.add_argument("--samo-kontrola", action="store_true", help="samo prs_ann.exe; dopisuje u postojeći fajl")
    p.add_argument("--samo-niti", help="npr. 16: samo taj broj niti (ponavljanje dijela serije); dopisuje u fajl")
    p.add_argument("--samo-kmeans", action="store_true", help="FAISS k-means: ukupno i pretraga; dopisuje u fajl")
    p.add_argument("--kmeans", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--naizmjenicno", type=int, metavar="KRUGOVA",
                   help="1 i 16 niti, nprobe 32: mem-bench, FAISS i naše varijante jedno za drugim, KRUGOVA puta "
                        "-> docs/faiss/rezultati/naizmjenicno.txt")
    p.add_argument("--izlaz", default=str(IZLAZ))
    a = p.parse_args()
    if a.radnik:
        return radnik(a)

    m = maske()
    if a.naizmjenicno:
        return naizmjenicno(a, m)
    niti = NITI
    if a.samo_niti:
        niti = [int(x) for x in a.samo_niti.split(",")]
    if a.brzo:
        niti, a.nprobe, a.ponavljanja = [16], "32", 1
    dopisi = a.samo_kontrola or a.samo_niti or a.samo_kmeans
    izlaz = None if a.brzo else Path(a.izlaz)
    if izlaz and not dopisi:
        izlaz.parent.mkdir(parents=True, exist_ok=True)
        izlaz.write_text("", encoding="utf-8")

    def ispis(red):
        if izlaz and not red.startswith("# radnik"):
            with izlaz.open("a", encoding="utf-8") as f:
                f.write(red + "\n")

    if dopisi:
        if a.samo_kmeans:
            sta, a.bez_kontrole = "FAISS k-means (Clustering.iteration_stats)", True
        else:
            sta = "kontrola prs_ann.exe" if a.samo_kontrola else f"FAISS {a.samo_niti} niti"
            sta += "" if a.samo_kontrola or a.bez_kontrole else " i kontrola prs_ann.exe"
        zag = [f"# dopisano: {sta}, {datetime.datetime.now():%Y-%m-%d %H:%M}"] + stanje_racunara()
    else:
        zag = zaglavlje()
    for red in zag:
        print(red, flush=True)
        ispis(red)
    t0 = time.time()
    for n in ([] if a.samo_kontrola else niti):
        maska, opis = m[n]
        print(f"=== FAISS{' k-means' if a.samo_kmeans else ''}, {n} niti, maska {maska} ({opis}) ===", flush=True)
        pokreni_radnika(n, maska, opis, a, ispis)
    if not a.bez_kontrole and not a.brzo:
        if not EXE.exists():
            raise SystemExit(f"Ne postoji {EXE} (bash implementacija/scripts/build-msys2.sh implementacija build/provjera)")
        for n in niti:
            maska, opis = m[n]
            print(f"=== kontrola prs_ann.exe, {n} niti, maska {maska} ===", flush=True)
            for v in KONTROLA:
                for npr in a.nprobe.split(","):
                    kontrola(n, maska, opis, v, npr, ispis)
    for red in stanje_racunara():
        print(red, flush=True)
        ispis(red.replace("# racunar:", "# racunar na kraju:").replace("# pozadina", "# pozadina na kraju"))
    print(f"gotovo za {(time.time() - t0) / 60:.1f} min" + (f", {izlaz}" if izlaz else ""), flush=True)


if __name__ == "__main__":
    main()
