<#
Serija mjerenja OpenMP faze (docs/openmp/dizajn.md, poređenja a-m).

Upotreba (iz bilo kog foldera; ne treba administrator):
  powershell -ExecutionPolicy Bypass -File implementacija\scripts\openmp\mjeri.ps1 -Serija skaliranje
  ... -Serija sve                         sve serije redom (SIFT1M: oko 1,5-2 sata)
  ... -Serija varijante -Skup siftsmall   brza proba na SIFT10K (rezultati sa sufiksom -siftsmall)
  ... -Serija skaliranje -DryRun          samo ispiše komande

Prije toga: build (scripts\build-msys2.sh ... build/provjera) i topologija.ps1 (pravi maske.txt).

Svaka komanda se pokreće sa maskom afiniteta (start /affinity), pa proces vidi samo
izabrana logička jezgra. Redovi rezultata idu u docs/openmp/rezultati/<serija>[-<skup>].txt
u obliku   <tip>|<maska>|<opis>|<polja iz CSV-OMP / CSV-BUILD / CSV-MEM reda>
#>
param(
    [Parameter(Mandatory)][string]$Serija,
    [ValidateSet("sift", "siftsmall")][string]$Skup = "sift",
    [string]$Exe = "build\provjera\prs_ann.exe",
    [switch]$DryRun
)
$ErrorActionPreference = "Stop"
$impl = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$repo = (Resolve-Path (Join-Path $impl "..")).Path
$rez = Join-Path $repo "docs\openmp\rezultati"
Set-Location $impl
if (-not (Test-Path $Exe)) { throw "Ne postoji $Exe (bash implementacija/scripts/build-msys2.sh implementacija build/provjera)." }
$maskeFajl = Join-Path $rez "maske.txt"
if (-not (Test-Path $maskeFajl)) { throw "Nema ${maskeFajl}: prvo pokrenuti topologija.ps1." }
$maske = @{}; $opisi = @{}
Import-Csv $maskeFajl | ForEach-Object { $maske[[int]$_.n] = $_.maska; $opisi[[int]$_.n] = $_.opis }
$sve = $maske[$maske.Count]

# Parametri skupa: SIFT1M kao u VTune fazi; SIFT10K za brzu provjeru.
if ($Skup -eq "sift") { $data = "data/sift"; $nlist = 256; $nq = 1000; $rep = 5; $poNiti = 500 }
else { $data = "data/siftsmall"; $nlist = 64; $nq = 100; $rep = 3; $poNiti = 6 }
$glavne = @("scalar", "avx2x4", "u8avx2b", "u8avx2bq", "u8avx2bq-liste")
$varijante = @("scalar", "scalar4", "scalar8", "scalar16", "auto", "omp", "avx2", "avx2x4", "avx2x8", "avx2x16",
               "u8", "u8avx2", "u8avx2b", "u8avx2bq", "u8avx2bq-liste")
$sufiks = if ($Skup -eq "sift") { "" } else { "-$Skup" }

function Provjeri-Racunar {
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
}

# Pokreće program sa maskom i upisuje CSV redove u fajl serije.
function Pokreni([string]$izlaz, [string]$maska, [string]$opis, [string[]]$argumenti) {
    $komanda = "start `"`" /b /wait /affinity $maska $Exe " + ($argumenti -join " ")
    if ($DryRun) { "  [maska $maska, $opis] $Exe $($argumenti -join ' ')"; return }
    $o = & cmd /c $komanda 2>&1
    # CSV-OMP/BUILD/MEM: rezultat mjerenja; NIT: praćenje niti (posao i kraj svake niti, 1 pokretanje)
    $redovi = $o | Where-Object { "$_" -match "^(CSV-(OMP|BUILD|MEM)|NIT): " } | ForEach-Object {
        $tip = ("$_" -replace "^(CSV-)?(\w+): .*", '$2')
        "$tip|$maska|$opis|" + ("$_" -replace "^(CSV-)?\w+: ", "")
    }
    if (-not $redovi) { "  GRESKA: nema rezultata za: $($argumenti -join ' ')"; ($o | Select-Object -Last 3) | ForEach-Object { "    $_" }; return }
    $redovi | Out-File -Append -Encoding utf8 $izlaz
    foreach ($r in $redovi) {
        if ($r.StartsWith("NIT|")) { continue }
        $f = $r.Split("|")[3].Split(",")
        if ($r.StartsWith("OMP|")) {
            $ok = if ($f[15] -eq $f[4]) { "identicno" } else { "IDENTICNO $($f[15])/$($f[4])" }
            "  {0:HH:mm:ss} {1,-15} niti {2,2} maska {3,-5} {4,-8} {5,8} s  {6,7} QPS  {7}" -f (Get-Date), $f[0], $f[6], $maska, $f[7], $f[8], $f[10], $ok
        } elseif ($r.StartsWith("BUILD|")) {
            "  {0:HH:mm:ss} build niti {1,2} maska {2,-5} {3,-13} {4,-7} k-means {5} s, add {6} s, identicno sacuvanom {7}, recall {8}" -f (Get-Date), $f[2], $maska, $f[4], $f[5], $f[6], $f[7], $f[9], $f[12]
        } else {
            "  {0:HH:mm:ss} mem niti {1,2} maska {2,-5} {3} GB/s" -f (Get-Date), $f[1], $maska, $f[3]
        }
    }
}

function Omp([string]$izlaz, [int]$n, [string]$maska, [string]$opis, [string]$v, [string]$niti, [string]$raspored,
             [int]$upita = $nq, [int]$np = 32, [int]$nl = $nlist, [int]$ponavljanja = $rep, [int]$provjera = 1) {
    Pokreni $izlaz $maska $opis @("omp-bench", $data, $nl, $np, $upita, $ponavljanja, $v, $niti, $raspored, $provjera)
}

$serije = if ($Serija -eq "sve") { @("skaliranje", "skaliranje-os", "varijante", "raspored", "afinitet", "slabo", "memorija", "nprobe", "nlist", "kmeans") } else { $Serija -split "," }
foreach ($s in $serije) {
    $izlaz = Join-Path $rez "$s$sufiks.txt"
    if (-not $DryRun) { Remove-Item -ErrorAction SilentlyContinue $izlaz; "# serija $s, skup $Skup, $(Get-Date -Format 'yyyy-MM-dd HH:mm')" | Out-File -Encoding utf8 $izlaz; Provjeri-Racunar | Tee-Object -Variable stanje; $stanje | Out-File -Append -Encoding utf8 $izlaz }
    "=== serija $s ==="
    switch ($s) {
        "skaliranje" {      # (a) maska po redoslijedu punjenja: P, pa E, pa HT
            foreach ($v in $glavne) { for ($n = 1; $n -le $maske.Count; $n++) {
                $provjera = if ($n -eq 1 -or $n -eq $maske.Count) { 1 } else { 0 }
                Omp $izlaz $n $maske[$n] $opisi[$n] $v "$n" "dynamic" -provjera $provjera } }
        }
        "skaliranje-os" {   # (a) puna maska: Windows sam raspoređuje niti
            foreach ($v in $glavne) { Omp $izlaz 0 $sve "OS" $v "1-$($maske.Count)" "dynamic" }
        }
        "varijante" {       # (b) sve varijante pri 1, 4, 8, 16 niti
            foreach ($v in $varijante) { Omp $izlaz 0 $sve "OS" $v "1,4,8,$($maske.Count)" "dynamic" }
        }
        "raspored" {        # (c) static / dynamic / guided
            foreach ($v in $glavne) { foreach ($r in @("static", "dynamic", "guided")) { Omp $izlaz 0 $sve "OS" $v "8,$($maske.Count)" $r } }
        }
        "komad" {           # (c2) velicina komada: static, static:1, dynamic i guided sa komadom 1/4/16/64
            foreach ($v in @("u8avx2b", "u8avx2bq", "u8avx2bq-liste")) {
                foreach ($r in @("static", "static:1", "dynamic", "dynamic:4", "dynamic:16", "dynamic:64", "guided", "guided:4", "guided:16")) {
                    $provjera = if ($r.Contains(":")) { 1 } else { 0 }
                    Omp $izlaz 0 $sve "OS" $v "8,$($maske.Count)" $r -provjera $provjera } }
        }
        "blokovi" {         # (c3) u8avx2bq: broj blokova upita po niti (podrazumijevano 4) za static/dynamic/guided
            foreach ($b in @(1, 2, 4, 8, 16, 32, 64)) { foreach ($r in @("static", "dynamic", "guided")) {
                $provjera = if ($b -ne 4) { 1 } else { 0 }
                Omp $izlaz 0 $sve "OS" "u8avx2bq" "8,$($maske.Count)" "$r/$b" -provjera $provjera } }
        }
        "ponovljeno" {      # (c4) kljucne kombinacije 3 puta, naizmjenicno (razlike izmedju pokretanja procesa)
            $kombinacije = @()
            foreach ($v in @("u8avx2b", "u8avx2bq-liste")) { foreach ($r in @("static", "static:1", "dynamic", "dynamic:4", "dynamic:16", "guided", "guided:4")) { $kombinacije += ,@($v, $r) } }
            foreach ($r in @("static/1", "dynamic/1", "guided/1", "static", "dynamic", "guided")) { $kombinacije += ,@("u8avx2bq", $r) }
            for ($i = 1; $i -le 3; $i++) { foreach ($k in $kombinacije) { Omp $izlaz 0 $sve "OS-$i" $k[0] "8,$($maske.Count)" $k[1] -provjera 0 } }
        }
        "afinitet" {        # (d) samo P (8 logickih), P po jedno (4), samo E (8), sva jezgra
            $varijanteMaski = @(@("FF", "P (8 logickih)", 8), @("55", "P po jedno (4)", 4), @("FF00", "samo E (8)", 8), @($sve, "sva ($($maske.Count))", $maske.Count))
            foreach ($v in $glavne) { foreach ($m in $varijanteMaski) { Omp $izlaz 0 $m[0] $m[1] $v "$($m[2])" "dynamic" } }
        }
        "slabo" {           # (e) broj upita raste sa brojem niti
            foreach ($v in $glavne) { foreach ($n in @(1, 2, 4, 8, $maske.Count)) { Omp $izlaz $n $maske[$n] $opisi[$n] $v "$n" "dynamic" -upita ($poNiti * $n) -provjera 0 } }
        }
        "memorija" {        # (f) propusnost memorije platforme
            for ($n = 1; $n -le $maske.Count; $n++) { Pokreni $izlaz $maske[$n] $opisi[$n] @("mem-bench", "1024", "$n", "5") }
            Pokreni $izlaz $sve "OS" @("mem-bench", "1024", "1-$($maske.Count)", "5")
        }
        "nprobe" {          # (h) recall naspram QPS-a
            foreach ($v in $glavne) { foreach ($np in @(1, 8, 32, 128)) { Omp $izlaz 0 $sve "OS" $v "1,$($maske.Count)" "dynamic" -np $np -ponavljanja 3 } }
        }
        "nlist" {           # (i) indeksi 1024 i 4096 (paralelni k-means, scalar = isto kao sekvencijalni), pa pretraga
            $liste = if ($Skup -eq "sift") { @(1024, 4096) } else { @(16, 128) }
            foreach ($nl in $liste) { Pokreni $izlaz $sve "OS" @("build-bench", $data, $nl, "$($maske.Count)", "static", "padded", "1", "scalar", "1") }
            foreach ($nl in @($nlist) + $liste) { foreach ($v in $glavne) { Omp $izlaz 0 $sve "OS" $v "1,$($maske.Count)" "dynamic" -nl $nl -ponavljanja 3 } }
        }
        "kmeans" {          # (j, k, l) k-means i punjenje listi
            for ($n = 1; $n -le $maske.Count; $n++) { Pokreni $izlaz $maske[$n] $opisi[$n] @("build-bench", $data, $nlist, "$n", "static", "padded", "2", "scalar") }
            foreach ($l in @("padded", "unpadded", "shared", "shared-padded")) { foreach ($r in @("static", "dynamic")) {
                Pokreni $izlaz "FF" "P (8 logickih)" @("build-bench", $data, $nlist, "8", $r, $l, "2", "scalar")
                Pokreni $izlaz $sve "OS" @("build-bench", $data, $nlist, "$($maske.Count)", $r, $l, "2", "scalar") } }
            Pokreni $izlaz $sve "OS" @("build-bench", $data, $nlist, "1,$($maske.Count)", "static", "padded", "2", "avx2x4")
        }
        default { throw "Nepoznata serija '$s'." }
    }
}
"GOTOVO"
