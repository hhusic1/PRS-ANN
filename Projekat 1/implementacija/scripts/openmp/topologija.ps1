<#
Topologija procesora za OpenMP mjerenja (docs/openmp/dizajn.md): koja su logička
jezgra P, a koja E, i koja dva logička jezgra dijele fizičko jezgro (hyper-threading).

Čita Windows API GetLogicalProcessorInformationEx (RelationProcessorCore): za
svako fizičko jezgro EfficiencyClass (veći broj = jače jezgro, P) i masku
njegovih logičkih jezgara. Piše:
  docs/openmp/rezultati/topologija.txt   pregled (za izvještaj)
  docs/openmp/rezultati/maske.txt        n,maska,opis za n = 1..broj logičkih jezgara,
                                         redoslijed punjenja: po jedno logičko jezgro na
                                         svakom P-jezgru, pa E-jezgra, pa druga nit P-jezgara

Upotreba (iz bilo kog foldera, ne treba administrator):
  powershell -ExecutionPolicy Bypass -File implementacija\scripts\openmp\topologija.ps1
#>
$ErrorActionPreference = "Stop"
$repo = (Resolve-Path (Join-Path $PSScriptRoot "..\..\..")).Path
$out = Join-Path $repo "docs\openmp\rezultati"
New-Item -ItemType Directory -Force $out | Out-Null

Add-Type @"
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
public static class Topo {
    [DllImport("kernel32.dll", SetLastError = true)]
    static extern bool GetLogicalProcessorInformationEx(int relation, IntPtr buffer, ref int length);
    public class Core { public int Efficiency; public bool Smt; public ulong Mask; }
    public static List<Core> Cores() {
        int len = 0;
        GetLogicalProcessorInformationEx(0, IntPtr.Zero, ref len);   // 0 = RelationProcessorCore
        IntPtr buf = Marshal.AllocHGlobal(len);
        var list = new List<Core>();
        try {
            if (!GetLogicalProcessorInformationEx(0, buf, ref len)) throw new Exception("GetLogicalProcessorInformationEx");
            int off = 0;
            while (off < len) {
                IntPtr p = IntPtr.Add(buf, off);
                int size = Marshal.ReadInt32(p, 4);
                // PROCESSOR_RELATIONSHIP: Flags (8), EfficiencyClass (9), GroupCount (30), GroupMask[0].Mask (32)
                var c = new Core();
                c.Smt = (Marshal.ReadByte(p, 8) & 1) != 0;
                c.Efficiency = Marshal.ReadByte(p, 9);
                c.Mask = (ulong)Marshal.ReadInt64(p, 32);
                list.Add(c);
                off += size;
            }
        } finally { Marshal.FreeHGlobal(buf); }
        return list;
    }
}
"@

$cores = [Topo]::Cores()
$maxEff = ($cores | Measure-Object Efficiency -Maximum).Maximum
$lines = @("Topologija procesora (GetLogicalProcessorInformationEx, RelationProcessorCore)",
           ("Procesor: " + ((Get-CimInstance Win32_Processor).Name -replace '\s+', ' ').Trim()), "")
$lines += "jezgro  vrsta  EfficiencyClass  SMT  logicka jezgra"
$bits = { param([uint64]$m) (0..63 | Where-Object { ($m -shr $_) -band 1 }) }
$i = 0
foreach ($c in $cores) {
    $kind = if ($c.Efficiency -eq $maxEff) { "P" } else { "E" }
    $lines += "{0,6}  {1,5}  {2,15}  {3,3}  {4}" -f $i, $kind, $c.Efficiency, $(if ($c.Smt) { "da" } else { "ne" }), ((& $bits $c.Mask) -join ",")
    $i++
}

# Redoslijed punjenja: prvo logičko jezgro svakog P-jezgra, pa sva E-jezgra, pa druga logička jezgra P-jezgara.
$pCores = $cores | Where-Object { $_.Efficiency -eq $maxEff }
$eCores = $cores | Where-Object { $_.Efficiency -ne $maxEff }
$order = @()
foreach ($c in $pCores) { $order += (& $bits $c.Mask)[0] }
foreach ($c in $eCores) { $order += (& $bits $c.Mask) }
foreach ($c in $pCores) { $order += (& $bits $c.Mask) | Select-Object -Skip 1 }
$nP = @($pCores).Count
$nE = (@($eCores | ForEach-Object { & $bits $_.Mask })).Count

$lines += ""
$lines += "P-jezgra: $nP (logicka: " + ((@($pCores | ForEach-Object { & $bits $_.Mask })) -join ",") + ")"
$lines += "E-jezgra: $nE (logicka: " + ((@($eCores | ForEach-Object { & $bits $_.Mask })) -join ",") + ")"
$lines += "Redoslijed punjenja (glavna kriva): " + ($order -join ",")

$maske = @("n,maska,opis")
[uint64]$m = 0
for ($n = 1; $n -le $order.Count; $n++) {
    $m = $m -bor ([uint64]1 -shl $order[$n - 1])
    $opis = if ($n -le $nP) { "P" } elseif ($n -le $nP + $nE) { "P+E" } else { "P+E+HT" }
    $maske += "{0},{1:X},{2}" -f $n, $m, $opis
}
$lines | Out-File -Encoding utf8 (Join-Path $out "topologija.txt")
$maske | Out-File -Encoding utf8 (Join-Path $out "maske.txt")
$lines
""
$maske
