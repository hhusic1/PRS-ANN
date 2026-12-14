<#
VTune snimanja OpenMP faze (docs/openmp/plan-implementacije.md, zadatak 10).

Pokretati kao ADMINISTRATOR (VTune hardversko uzorkovanje to traži), iz bilo kog foldera:
  powershell -ExecutionPolicy Bypass -File <repo>\implementacija\scripts\openmp\vtune.ps1
  ... -DryRun                      samo ispiše komande
  ... -Varijante u8avx2bq          samo jedna varijanta

Za svaku varijantu poziva scripts\vtune\collect.ps1 sa omp-bench dva puta:
  8 niti, maska FF     P-jezgra (4 fizička jezgra x 2 hyper-threading niti)
  16 niti, maska FFFF  sva logička jezgra (P + E + hyper-threading)
Analize: threading (iskorištenost niti, čekanje), hotspots, uarch-exploration, memory-access.

Broj ponavljanja (po 1000 upita) je izabran iz vremena serije mjerenja (docs/openmp/rezultati/afinitet.txt,
maske FF i FFFF) tako da pretraga traje oko 8 s. Sa manje ponavljanja bi u profilu dominiralo
učitavanje podataka, jer je paralelna pretraga 3-6 puta brža od sekvencijalne.

Program: build/provjera (ima omp-bench i simbole, -g). Rezultati:
  %LOCALAPPDATA%\prs-vtune\<varijanta>-omp<niti>-<analiza>          sirovi rezultat (VTune GUI)
  docs/openmp/rezultati/vtune/<varijanta>-omp<niti>/<analiza>-*.csv  sažetak i metrike po funkcijama
#>
param(
    [string[]]$Varijante = @("avx2x4", "u8avx2b", "u8avx2bq", "u8avx2bq-liste"),
    [string[]]$Analyses = @("threading", "hotspots", "uarch-exploration", "memory-access"),
    [switch]$DryRun
)
$ErrorActionPreference = "Stop"
$Varijante = @($Varijante | ForEach-Object { $_ -split "," } | Where-Object { $_ })
$Analyses = @($Analyses | ForEach-Object { $_ -split "," } | Where-Object { $_ })
$collect = Join-Path $PSScriptRoot "..\vtune\collect.ps1"

# Ponavljanja za (8 niti FF, 16 niti FFFF); vrijeme jednog ponavljanja iz afinitet.txt:
#   avx2x4 1,60 / 1,39 s; u8avx2b 0,354 / 0,301 s; u8avx2bq 0,152 / 0,149 s; u8avx2bq-liste 0,141 / 0,108 s
$ponavljanja = @{ "avx2x4" = @(5, 6); "u8avx2b" = @(24, 28); "u8avx2bq" = @(55, 55); "u8avx2bq-liste" = @(60, 75) }
$konfiguracije = @(@{ Niti = 8; Maska = "FF"; I = 0 }, @{ Niti = 16; Maska = "FFFF"; I = 1 })

$pocetak = Get-Date
foreach ($v in $Varijante) {
    if (-not $ponavljanja.ContainsKey($v)) { throw "Nema broja ponavljanja za '$v' (dodati u `$ponavljanja)." }
    foreach ($k in $konfiguracije) {
        $rep = $ponavljanja[$v][$k.I]
        Write-Host ("{0:HH:mm:ss} {1}, {2} niti, maska {3}, {4} ponavljanja" -f (Get-Date), $v, $k.Niti, $k.Maska, $rep)
        & $collect -Distances $v -Threads $k.Niti -Mask $k.Maska -Repeats $rep -Analyses $Analyses `
            -Exe "build\provjera\prs_ann.exe" -DryRun:$DryRun
    }
}
Write-Host ("Gotovo za {0:hh\:mm\:ss}. CSV-ovi: docs\openmp\rezultati\vtune\, sirovi rezultati: {1}" -f
    ((Get-Date) - $pocetak), (Join-Path $env:LOCALAPPDATA "prs-vtune"))
