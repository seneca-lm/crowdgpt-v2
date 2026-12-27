<#
.SYNOPSIS
    CrowdGPT v2 - 1-Klick RTX / GPU Benchmark Suite (Windows, 100% offline)
.DESCRIPTION
    Testet CrowdGPT v2 (CUDA + optionales cg-bench + Vulkan-Vergleich) lokal auf der GPU,
    zeigt Live-Fortschritt, geschaetzte Restzeit (ETA) und die wichtigsten Messwerte direkt
    im Terminal an und speichert einen anonymisierten Report in `rtx_benchmark_report.txt`.
#>
[CmdletBinding()]
param(
    [switch]$Quick,
    [switch]$SkipDiag,
    [switch]$VulkanOnly,
    [string]$Preset = "v17"
)

$ErrorActionPreference = "Continue"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ReportPath = Join-Path $ScriptDir "rtx_benchmark_report.txt"
$ScriptStart = Get-Date

# Sanitize any user-identifying strings before writing to report
$UserNameEsc = [regex]::Escape($env:USERNAME)
$UserProfEsc = [regex]::Escape($env:USERPROFILE)
function Sanitize-Text([string]$Text) {
    if ([string]::IsNullOrEmpty($Text)) { return "" }
    $s = $Text -replace $UserProfEsc, "<USER_HOME>"
    if ($env:USERNAME.Length -ge 3) {
        $s = $s -replace "(?i)\\$UserNameEsc\\", "\<USER>\"
    }
    return $s
}

$script:ReportLines = New-Object System.Collections.Generic.List[string]
function Add-Report([string]$Line) {
    $script:ReportLines.Add((Sanitize-Text $Line))
}
function Write-Both([string]$Text, [string]$Color = "White") {
    Write-Host $Text -ForegroundColor $Color
    Add-Report $Text
}
function Format-Duration([double]$Seconds) {
    if ($Seconds -lt 0) { $Seconds = 0 }
    $ts = [TimeSpan]::FromSeconds([Math]::Round($Seconds))
    if ($ts.TotalMinutes -ge 1) {
        return "{0} Min {1:00} Sek" -f [int][Math]::Floor($ts.TotalMinutes), $ts.Seconds
    }
    return "{0} Sek" -f [int][Math]::Round($Seconds)
}

function Explain-Failure([int]$ExitCode, [string]$OutputText, [string]$Context) {
    $hints = New-Object System.Collections.Generic.List[string]
    if ($ExitCode -eq -1073741515 -or $OutputText -match "STATUS_DLL_NOT_FOUND|0xc0000135|nvrtc|libnvrtc|cannot find.*dll") {
        $hints.Add("Fehlende CUDA-Runtime-DLL (meist nvrtc64_120_0.dll).")
        $hints.Add("Loesung: NVIDIA CUDA Toolkit 12.x installieren ODER PyTorch/CrowdGPT v1.7 DLLs in einen Unterordner 'cuda_libs' neben diese Datei kopieren.")
    }
    if ($OutputText -match "out of memory|OOM|CUDA_ERROR_OUT_OF_MEMORY|alloc|budget") {
        $hints.Add("GPU-VRAM reichte fuer diese Batch-/Sequenzgroesse nicht aus (Out-of-Memory).")
        $hints.Add("Hinweis: Starte ggf. mit -Quick oder schliesse andere VRAM-intensive Programme (Browser/Spiele/LLMs).")
    }
    if ($OutputText -match "CUDA_ERROR_NO_DEVICE|no CUDA-capable device|nvcuda|driver version is insufficient") {
        $hints.Add("Keine aktive CUDA-GPU gefunden oder NVIDIA-Treiber ist veraltet.")
        $hints.Add("Loesung: Aktuellen NVIDIA Game Ready / Studio Treiber installieren.")
    }
    if ($OutputText -match "Device is lost|BufferAsyncError|VK_ERROR_DEVICE_LOST") {
        $hints.Add("GPU-Treiber-Timeout (Windows WDDM TDR) oder Vulkan-Treiberfehler aufgetreten.")
        $hints.Add("Hinweis: Auf AMD-Karten nutzt CrowdGPT v2 automatisch DirectX 12; bitte aktuelle GPU-Treiber pruefen.")
    }
    if ($ExitCode -eq -1073741819) {
        $hints.Add("Speicherzugriffsfehler (0xC0000005) - haeufig ein GPU-Treiber-Shader-Compiler-Bug.")
    }
    if ($hints.Count -eq 0) {
        $hints.Add("Unerwarteter Fehler in '$Context' (Exit-Code $ExitCode). Bitte den kompletten Report zur Analyse zurueckschicken.")
    }
    return $hints
}

function Find-Binary([string[]]$Candidates) {
    foreach ($name in $Candidates) {
        $p1 = Join-Path $ScriptDir $name
        if (Test-Path $p1) { return $p1 }
        $p2 = Join-Path (Join-Path $ScriptDir "bin") $name
        if (Test-Path $p2) { return $p2 }
    }
    return $null
}

# Locate bundled binaries
$ClientCuda   = Find-Binary @("crowdgpt-client-windows-x86_64-cuda.exe", "crowdgpt-client-cuda.exe")
$ClientVulkan = Find-Binary @("crowdgpt-client-windows-x86_64.exe", "crowdgpt-client-vulkan.exe", "crowdgpt-client.exe")
$BenchCuda    = Find-Binary @("cg-bench-windows-x86_64-cuda.exe", "cg-bench-cuda.exe")
$BenchVulkan  = Find-Binary @("cg-bench-windows-x86_64.exe", "cg-bench-vulkan.exe", "cg-bench.exe")

# Banner
Write-Both "======================================================================" "Cyan"
Write-Both "  CrowdGPT v2 - RTX / GPU Benchmark Suite (Windows, 100% Offline)" "Cyan"
Write-Both "======================================================================" "Cyan"
Write-Both "  * Verbindet sich mit KEINEM Server und laedt KEINE Daten hoch." "DarkGray"
Write-Both "  * Ergebnisse werden in 'rtx_benchmark_report.txt' gespeichert." "DarkGray"
Write-Both "  * Datum (UTC): $((Get-Date).ToUniversalTime().ToString('yyyy-MM-dd HH:mm:ss'))Z" "DarkGray"
Write-Both ""

# 1. System & GPU Hardware Detection
Write-Both "[Systeminfo]" "Yellow"
$osInfo = Get-CimInstance Win32_OperatingSystem -ErrorAction SilentlyContinue
$cpuInfo = Get-CimInstance Win32_Processor -ErrorAction SilentlyContinue | Select-Object -First 1
$ramGiB = if ($osInfo) { [Math]::Round($osInfo.TotalVisibleMemorySize / 1MB, 1) } else { 0 }
Write-Both ("  OS     : {0} (Build {1})" -f ($osInfo.Caption -replace 'Microsoft ', ''), $osInfo.BuildNumber)
Write-Both ("  CPU    : {0} ({1} Kerne / {2} Threads)" -f $cpuInfo.Name.Trim(), $cpuInfo.NumberOfCores, $cpuInfo.NumberOfLogicalProcessors)
Write-Both ("  RAM    : {0} GiB" -f $ramGiB)

$NvidiaSmi = Get-Command "nvidia-smi" -ErrorAction SilentlyContinue
$HasNvidia = $false
$NvidiaGpuName = ""
$NvidiaDriver = ""
$NvidiaVramMiB = 0
$NvidiaCudaVer = ""

if ($NvidiaSmi) {
    $smiRaw = & $NvidiaSmi.Source --query-gpu=name,driver_version,memory.total,memory.used,temperature.gpu,power.limit --format=csv,noheader,nounits 2>$null
    if ($LASTEXITCODE -eq 0 -and $smiRaw) {
        $firstGpu = ($smiRaw | Select-Object -First 1).ToString()
        $parts = $firstGpu.Split(",") | ForEach-Object { $_.Trim() }
        if ($parts.Count -ge 4) {
            $HasNvidia = $true
            $NvidiaGpuName = $parts[0]
            $NvidiaDriver = $parts[1]
            [int]::TryParse($parts[2], [ref]$NvidiaVramMiB) | Out-Null
            $vramUsed = $parts[3]
            $tempC = if ($parts.Count -ge 5) { $parts[4] } else { "?" }
            $pwrLim = if ($parts.Count -ge 6) { $parts[5] } else { "?" }
            $smiHeader = (& $NvidiaSmi.Source 2>$null | Select-String "CUDA Version:" | Select-Object -First 1).ToString()
            if ($smiHeader -match "CUDA Version:\s*([0-9.]+)") { $NvidiaCudaVer = $Matches[1] }
            Write-Both ("  GPU    : {0} ({1:N1} GiB VRAM, belegt: {2} MiB)" -f $NvidiaGpuName, ($NvidiaVramMiB / 1024.0), $vramUsed) "Green"
            Write-Both ("  Treiber: NVIDIA {0} | Max CUDA {1} | Temp {2} C | PowerLimit {3} W" -f $NvidiaDriver, $NvidiaCudaVer, $tempC, $pwrLim) "Green"
        }
    }
}
if (-not $HasNvidia) {
    $vid = Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue | Where-Object { $_.Name -notmatch "Parsec|Basic Display|Virtual" }
    foreach ($v in $vid) {
        Write-Both ("  GPU    : {0} (Treiber {1})" -f $v.Name, $v.DriverVersion) "Yellow"
    }
    Write-Both "  [INFO] Keine NVIDIA-GPU ueber nvidia-smi erkannt -> CUDA-Tests werden uebersprungen, Vulkan/DX12 laeuft automatisch." "Yellow"
}

# 2. Smart CUDA / cuBLAS / cuDNN 9 DLL Auto-Discovery
Write-Both ""
Write-Both "[Bibliotheken & Binaries]" "Yellow"
$SearchDirs = New-Object System.Collections.Generic.List[string]
foreach ($d in @(
    (Join-Path $ScriptDir "cuda_libs"),
    $ScriptDir
)) {
    if (Test-Path $d) { $SearchDirs.Add($d) }
}
if ($env:CUDA_PATH) {
    $b = Join-Path $env:CUDA_PATH "bin"
    if (Test-Path $b) { $SearchDirs.Add($b) }
}
$cudaRoot = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA"
if (Test-Path $cudaRoot) {
    Get-ChildItem $cudaRoot -Directory -ErrorAction SilentlyContinue | Sort-Object Name -Descending | ForEach-Object {
        $b = Join-Path $_.FullName "bin"
        if (Test-Path $b) { $SearchDirs.Add($b) }
        $bx = Join-Path $_.FullName "bin\x64"
        if (Test-Path $bx) { $SearchDirs.Add($bx) }
    }
}
# cuDNN standalone installer directory
$cudnnRoot = "C:\Program Files\NVIDIA\CUDNN"
if (Test-Path $cudnnRoot) {
    Get-ChildItem $cudnnRoot -Recurse -Directory -Filter "bin" -ErrorAction SilentlyContinue | ForEach-Object {
        $SearchDirs.Add($_.FullName)
        Get-ChildItem $_.FullName -Directory -ErrorAction SilentlyContinue | ForEach-Object { $SearchDirs.Add($_.FullName) }
    }
}
# Check common Python / PyTorch / CrowdGPT virtualenvs (fast shallow check)
$pyCheck = Get-Command "python" -ErrorAction SilentlyContinue
if ($pyCheck) {
    $torchLibs = & $pyCheck.Source -c "import pathlib, importlib.util; s = importlib.util.find_spec('torch'); print(pathlib.Path(s.origin).parent / 'lib' if s and s.origin else '')" 2>$null
    if ($torchLibs -and (Test-Path $torchLibs.Trim())) { $SearchDirs.Add($torchLibs.Trim()) }
    $nvDirs = & $pyCheck.Source -c "import pathlib, site; dirs = []; [dirs.extend(str(p) for p in pathlib.Path(r).glob('nvidia/*/bin')) for r in site.getsitepackages() if pathlib.Path(r).exists()]; print('\n'.join(dirs))" 2>$null
    foreach ($nd in $nvDirs) {
        if ($nd -and (Test-Path $nd.Trim())) { $SearchDirs.Add($nd.Trim()) }
    }
}
foreach ($pEntry in ($env:PATH -split ";")) {
    if ($pEntry -and (Test-Path $pEntry -ErrorAction SilentlyContinue)) { $SearchDirs.Add($pEntry) }
}
$UniqueSearchDirs = $SearchDirs | Select-Object -Unique

function Find-Dll([string[]]$Patterns) {
    foreach ($dir in $UniqueSearchDirs) {
        foreach ($pat in $Patterns) {
            $hit = Get-ChildItem -Path $dir -Filter $pat -File -ErrorAction SilentlyContinue | Select-Object -First 1
            if ($hit) { return $hit }
        }
    }
    return $null
}

$DllNvCuda = Find-Dll @("nvcuda.dll")
$DllNvrtc  = Find-Dll @("nvrtc64_120_0.dll", "nvrtc64_130_0.dll", "nvrtc64_12*.dll")
$DllCublas = Find-Dll @("cublas64_12.dll", "cublas64_13.dll")
$DllCudnn9 = Find-Dll @("cudnn64_9.dll")

$ExtraPathDirs = New-Object System.Collections.Generic.List[string]
foreach ($hit in @($DllNvrtc, $DllCublas, $DllCudnn9)) {
    if ($hit) {
        $dir = $hit.DirectoryName
        if (-not ($ExtraPathDirs -contains $dir)) { $ExtraPathDirs.Add($dir) }
    }
}
if ($ExtraPathDirs.Count -gt 0) {
    $env:PATH = ($ExtraPathDirs -join ";") + ";" + $env:PATH
}

Write-Both ("  crowdgpt-client CUDA   : {0}" -f ($(if ($ClientCuda) { "OK ($(Split-Path -Leaf $ClientCuda))" } else { "nicht im Paket" })))
Write-Both ("  crowdgpt-client Vulkan : {0}" -f ($(if ($ClientVulkan) { "OK ($(Split-Path -Leaf $ClientVulkan))" } else { "nicht im Paket" })))
Write-Both ("  cg-bench CUDA (opt.)   : {0}" -f ($(if ($BenchCuda) { "OK ($(Split-Path -Leaf $BenchCuda))" } else { "nicht im Paket (optional)" })))
Write-Both ("  cg-bench Vulkan (opt.) : {0}" -f ($(if ($BenchVulkan) { "OK ($(Split-Path -Leaf $BenchVulkan))" } else { "nicht im Paket (optional)" })))
Write-Both ("  nvcuda.dll (Treiber)   : {0}" -f ($(if ($DllNvCuda) { "OK" } else { "FEHLT" }))) $(if ($DllNvCuda) { "Green" } else { "DarkYellow" })
Write-Both ("  nvrtc64_12x (CUDA JIT) : {0}" -f ($(if ($DllNvrtc) { "OK ($($DllNvrtc.Name))" } else { "FEHLT -> CUDA-Kernel-JIT benoetigt CUDA 12 Runtime / PyTorch" }))) $(if ($DllNvrtc) { "Green" } else { "DarkYellow" })
Write-Both ("  cublas64_12 (cuBLASLt) : {0}" -f ($(if ($DllCublas) { "OK ($($DllCublas.Name))" } else { "FEHLT -> CubeCL-Matmul-Fallback aktiv" }))) $(if ($DllCublas) { "Green" } else { "DarkYellow" })
Write-Both ("  cudnn64_9 (FlashAttn)  : {0}" -f ($(if ($DllCudnn9) { "OK ($($DllCudnn9.Name))" } else { "FEHLT -> CubeCL-FlashAttn-Fallback aktiv" }))) $(if ($DllCudnn9) { "Green" } else { "DarkYellow" })

$CanRunCuda = (-not $VulkanOnly) -and $HasNvidia -and ($null -ne $ClientCuda) -and ($null -ne $DllNvrtc)
if ((-not $VulkanOnly) -and $HasNvidia -and ($null -eq $DllNvrtc)) {
    Write-Both ""
    Write-Both "  [ERKLAERUNG] Deine NVIDIA-GPU wurde erkannt, aber 'nvrtc64_120_0.dll' fehlt im PATH." "Yellow"
    Write-Both "  Fuer volle CUDA + cuBLASLt + cuDNN-9 Benchmarks brauchst du entweder:" "Yellow"
    Write-Both "    1) NVIDIA CUDA Toolkit 12.x (https://developer.nvidia.com/cuda-downloads), ODER" "Yellow"
    Write-Both "    2) Falls du PyTorch/CrowdGPT v1.7 in einem venv hast: kopiere nvrtc64_120_0.dll," "Yellow"
    Write-Both "       cublas64_12.dll, cublasLt64_12.dll & cudnn64_9.dll in einen Ordner 'cuda_libs' hier." "Yellow"
    Write-Both "  -> Fahre automatisch mit dem Vulkan-Benchmark fort (laeuft ohne CUDA Toolkit)!" "Cyan"
}

# Build adaptive phase plan with realistic ETA weights (seconds)
$VramGiB = [Math]::Round($NvidiaVramMiB / 1024.0, 1)
if ($Preset -eq "tiny") {
    $MainBatch = 2; $MainSeq = 128; $PeakBatch = 4; $PeakSeq = 128
} elseif ($VramGiB -ge 20) {
    $MainBatch = 4; $MainSeq = 1024; $PeakBatch = 8; $PeakSeq = 1024
} elseif ($VramGiB -ge 11) {
    $MainBatch = 2; $MainSeq = 1024; $PeakBatch = 4; $PeakSeq = 512
} else {
    $MainBatch = 1; $MainSeq = 512; $PeakBatch = 2; $PeakSeq = 512
}
$BenchSteps = if ($Quick) { 3 } else { 5 }
$BenchDur   = if ($Quick) { 6 } else { 10 }

$Plan = New-Object System.Collections.Generic.List[hashtable]
if ($CanRunCuda) {
    $Plan.Add(@{ Id="cuda_check"; Name="CUDA Hardware- & GEMM-Selfcheck"; EstSec=10 })
    if ((-not $SkipDiag) -and ($null -ne $BenchCuda)) {
        $Plan.Add(@{ Id="cuda_diag"; Name="cg-bench diag (GEMM TFLOPS, Kernel-Determinismus & cuDNN-9-GQA-Paritaet)"; EstSec=35 })
    }
    $Plan.Add(@{ Id="cuda_auto"; Name="Crowd-v1.7 (1.01B) CUDA Training (CROWDGPT_ATTN=auto, B=$MainBatch T=$MainSeq)"; EstSec=45 })
    if (($null -ne $DllCudnn9) -and (-not $Quick)) {
        $Plan.Add(@{ Id="cuda_cubecl"; Name="Crowd-v1.7 (1.01B) CUDA Vergleich (CROWDGPT_ATTN=cubecl, B=$MainBatch T=$MainSeq)"; EstSec=30 })
    }
    if (($null -ne $BenchCuda) -and (-not $Quick) -and ($VramGiB -ge 15 -or $Preset -eq "tiny")) {
        $Plan.Add(@{ Id="cuda_peak"; Name="Crowd-v1.7 High-Batch Peak + GPU-AdamW Optimizer (B=$PeakBatch T=$PeakSeq)"; EstSec=35 })
    }
}
if ($null -ne $ClientVulkan) {
    $vkLabel = if ($HasNvidia) { "Vulkan Vergleichs-Check & Training (CUDA vs. Vulkan)" } else { "Vulkan/DX12 Hardware-Check & Training" }
    $Plan.Add(@{ Id="vulkan_check"; Name="Vulkan/DX12 Hardware- & Auto-VRAM-Check"; EstSec=10 })
    if ((-not $HasNvidia) -and (-not $SkipDiag) -and ($null -ne $BenchVulkan)) {
        $Plan.Add(@{ Id="vulkan_diag"; Name="cg-bench diag (Vulkan/DX12 Kernel-Diagnose)"; EstSec=25 })
    }
    $Plan.Add(@{ Id="vulkan_bench"; Name=$vkLabel; EstSec=35 })
}

if ($Plan.Count -eq 0) {
    Write-Both "[FEHLER] Keine ausfuehrbaren Benchmark-Binaries im Ordner gefunden!" "Red"
    $script:ReportLines | Set-Content -Path $ReportPath -Encoding UTF8
    exit 1
}

$TotalEstSec = ($Plan | ForEach-Object { $_.EstSec } | Measure-Object -Sum).Sum
Write-Both ""
Write-Both ("Geplante Phasen: {0} | Geschaetzte Gesamtdauer: ca. {1}" -f $Plan.Count, (Format-Duration $TotalEstSec)) "Cyan"
Write-Both ("Preset: {0} | Basis-Batch: B={1}, SeqLen={2}" -f $Preset, $MainBatch, $MainSeq) "DarkGray"
Write-Both ""

# Summary collectors
$Summary = [ordered]@{
    GpuName          = if ($HasNvidia) { $NvidiaGpuName } else { "Non-NVIDIA" }
    ComputeCap       = "-"
    DetectedVram     = if ($HasNvidia) { ("{0:N1} GiB" -f $VramGiB) } else { "-" }
    ActivePrecision  = "-"
    DiagStatus       = "uebersprungen"
    DiagCudnnGqa     = "-"
    CudaAutoTokS     = $null
    CudaCubeclTokS   = $null
    CudaPeakTokS     = $null
    CudaPeakVramMiB  = $null
    VulkanTokS       = $null
    VulkanBackend    = "-"
    Warnings         = New-Object System.Collections.Generic.List[string]
}

function Invoke-TrackedProcess {
    param(
        [string]$ExePath,
        [string[]]$Arguments,
        [hashtable]$ExtraEnv = @{},
        [switch]$SampleNvidiaVram
    )
    $oldEnv = @{}
    foreach ($k in $ExtraEnv.Keys) {
        $oldEnv[$k] = [Environment]::GetEnvironmentVariable($k, "Process")
        [Environment]::SetEnvironmentVariable($k, $ExtraEnv[$k], "Process")
    }

    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $ExePath
    $psi.Arguments = ($Arguments -join " ")
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.CreateNoWindow = $true
    $psi.WorkingDirectory = $ScriptDir

    $proc = New-Object System.Diagnostics.Process
    $proc.StartInfo = $psi

    $stdoutBuf = New-Object System.Collections.Generic.List[string]
    $stderrBuf = New-Object System.Collections.Generic.List[string]
    $peakMem = 0
    $peakTemp = 0
    $peakPwr = 0.0

    $tRun = Get-Date
    [void]$proc.Start()

    # Async read tasks so stdout/stderr never deadlock and stderr streams live!
    $outTask = $proc.StandardOutput.ReadToEndAsync()
    $errReader = $proc.StandardError
    $errTask = $errReader.ReadLineAsync()

    while (-not $proc.HasExited) {
        if ($errTask.IsCompleted) {
            $line = $errTask.Result
            if ($null -ne $line) {
                $stderrBuf.Add($line)
                if ($line -match '^\[(bench|diag|gate0|vram|backend|check)') {
                    Write-Host ("    " + $line) -ForegroundColor DarkCyan
                }
                $errTask = $errReader.ReadLineAsync()
            }
        }
        if ($SampleNvidiaVram -and $NvidiaSmi) {
            $sample = & $NvidiaSmi.Source --query-gpu=memory.used,temperature.gpu,power.draw --format=csv,noheader,nounits 2>$null | Select-Object -First 1
            if ($sample) {
                $sp = $sample.ToString().Split(",")
                if ($sp.Count -ge 3) {
                    $m = 0; $t = 0; $pw = 0.0
                    if ([int]::TryParse($sp[0].Trim(), [ref]$m) -and $m -gt $peakMem) { $peakMem = $m }
                    if ([int]::TryParse($sp[1].Trim(), [ref]$t) -and $t -gt $peakTemp) { $peakTemp = $t }
                    if ([double]::TryParse($sp[2].Trim(), [System.Globalization.CultureInfo]::InvariantCulture, [ref]$pw) -and $pw -gt $peakPwr) { $peakPwr = $pw }
                }
            }
        }
        Start-Sleep -Milliseconds 150
    }
    # Drain remaining stderr lines
    if ($errTask.IsCompleted -and $null -ne $errTask.Result) {
        $stderrBuf.Add($errTask.Result)
        if ($errTask.Result -match '^\[(bench|diag|gate0|vram|backend|check)') {
            Write-Host ("    " + $errTask.Result) -ForegroundColor DarkCyan
        }
    }
    while (-not $errReader.EndOfStream) {
        $line = $errReader.ReadLine()
        if ($null -ne $line) {
            $stderrBuf.Add($line)
            if ($line -match '^\[(bench|diag|gate0|vram|backend|check)') {
                Write-Host ("    " + $line) -ForegroundColor DarkCyan
            }
        }
    }
    $outStr = $outTask.GetAwaiter().GetResult()
    if ($outStr) { $stdoutBuf.Add($outStr) }
    $elapsedSec = ((Get-Date) - $tRun).TotalSeconds

    foreach ($k in $ExtraEnv.Keys) {
        [Environment]::SetEnvironmentVariable($k, $oldEnv[$k], "Process")
    }

    return @{
        ExitCode   = $proc.ExitCode
        Stdout     = ($stdoutBuf -join "`n").Trim()
        Stderr     = ($stderrBuf -join "`n").Trim()
        ElapsedSec = $elapsedSec
        PeakMemMiB = $peakMem
        PeakTempC  = $peakTemp
        PeakPowerW = [Math]::Round($peakPwr, 1)
    }
}

$RemainingEst = $TotalEstSec
$PhaseIdx = 0

foreach ($step in $Plan) {
    $PhaseIdx++
    $elapsedAll = ((Get-Date) - $ScriptStart).TotalSeconds
    Write-Both ("----------------------------------------------------------------------") "DarkGray"
    Write-Both ("[Phase {0}/{1}] {2}" -f $PhaseIdx, $Plan.Count, $step.Name) "Cyan"
    Write-Both ("  Verstrichen: {0} | Geschaetzte Restzeit: ca. {1}" -f (Format-Duration $elapsedAll), (Format-Duration $RemainingEst)) "DarkGray"

    $phaseStart = Get-Date
    switch ($step.Id) {
        "cuda_check" {
            $r = Invoke-TrackedProcess -ExePath $ClientCuda -Arguments @("check", "--device", "cuda")
            Add-Report $r.Stdout
            if ($r.Stderr) { Add-Report $r.Stderr }
            if ($r.ExitCode -eq 0) {
                try {
                    $j = $r.Stdout | ConvertFrom-Json
                    $Summary.GpuName = $j.capabilities.device_name
                    if ($j.capabilities.device_name -match "(sm_\d+)") { $Summary.ComputeCap = $Matches[1] }
                    $Summary.DetectedVram = ("{0} GiB (Budget {1} GiB)" -f $j.detected_vram_gb, $j.resolved_vram_budget_gb)
                    $Summary.ActivePrecision = $j.capabilities.active_precision
                    Write-Both ("  [OK] {0} | Precision: {1} | VRAM: {2}" -f $Summary.GpuName, $Summary.ActivePrecision, $Summary.DetectedVram) "Green"
                } catch {
                    Write-Both "  [OK] CUDA Selfcheck bestanden." "Green"
                }
            } else {
                Write-Both ("  [FEHLER] CUDA Check fehlgeschlagen (ExitCode {0})" -f $r.ExitCode) "Red"
                foreach ($h in (Explain-Failure $r.ExitCode ($r.Stdout + "`n" + $r.Stderr) "CUDA Check")) {
                    Write-Both ("    -> " + $h) "Yellow"
                    $Summary.Warnings.Add($h)
                }
            }
        }
        "cuda_diag" {
            $r = Invoke-TrackedProcess -ExePath $BenchCuda -Arguments @("diag", "--device", "cuda:0", "--dtype", "auto") -ExtraEnv @{ "CROWDGPT_ATTN" = "auto" }
            Add-Report $r.Stderr
            if ($r.Stdout) { Add-Report $r.Stdout }
            if ($r.ExitCode -eq 0) {
                $Summary.DiagStatus = "PASS (0 Fehler)"
                $cdLine = ($r.Stderr -split "`n" | Where-Object { $_ -match "\[diag:cudnn9-gqa\]" } | Select-Object -First 1)
                if ($cdLine) { $Summary.DiagCudnnGqa = $cdLine.Trim() }
                Write-Both ("  [OK] cg-bench diag bestanden in {0}" -f (Format-Duration $r.ElapsedSec)) "Green"
                if ($cdLine) { Write-Both ("  " + $cdLine.Trim()) "Green" }
            } else {
                $Summary.DiagStatus = "FEHLER (Code $($r.ExitCode))"
                Write-Both ("  [FEHLER] cg-bench diag fehlgeschlagen (ExitCode {0})" -f $r.ExitCode) "Red"
                foreach ($h in (Explain-Failure $r.ExitCode ($r.Stdout + "`n" + $r.Stderr) "cg-bench diag")) {
                    Write-Both ("    -> " + $h) "Yellow"
                    $Summary.Warnings.Add($h)
                }
            }
        }
        "cuda_auto" {
            if ($null -ne $BenchCuda) {
                $r = Invoke-TrackedProcess -ExePath $BenchCuda -Arguments @("bench", "--preset", $Preset, "--device", "cuda:0", "--dtype", "auto", "--batch", "$MainBatch", "--seq-len", "$MainSeq", "--steps", "$BenchSteps", "--warmup", "2") -ExtraEnv @{ "CROWDGPT_ATTN" = "auto" } -SampleNvidiaVram
            } else {
                $r = Invoke-TrackedProcess -ExePath $ClientCuda -Arguments @("bench", "--preset", $Preset, "--device", "cuda", "--dtype", "auto", "--batch", "$MainBatch", "--seq-len", "$MainSeq", "--duration-secs", "$BenchDur") -ExtraEnv @{ "CROWDGPT_ATTN" = "auto" } -SampleNvidiaVram
            }
            Add-Report $r.Stderr
            Add-Report $r.Stdout
            if ($r.ExitCode -eq 0) {
                try {
                    $j = $r.Stdout | ConvertFrom-Json
                    $tps = if ($j.tok_s) { [double]$j.tok_s } else { [double]$j.calibrated_tok_s }
                    $Summary.CudaAutoTokS = $tps
                    if ($r.PeakMemMiB -gt 0) { $Summary.CudaPeakVramMiB = $r.PeakMemMiB }
                    Write-Both ("  [ERGEBNIS] CUDA Auto/cuDNN: {0:N1} tok/s | Peak VRAM: {1} MiB | Max Temp: {2} C | Max Power: {3} W" -f $tps, $r.PeakMemMiB, $r.PeakTempC, $r.PeakPowerW) "Green"
                } catch {
                    Write-Both "  [OK] CUDA Auto Benchmark abgeschlossen." "Green"
                }
            } else {
                Write-Both ("  [FEHLER] CUDA Auto Benchmark fehlgeschlagen (ExitCode {0})" -f $r.ExitCode) "Red"
                foreach ($h in (Explain-Failure $r.ExitCode ($r.Stdout + "`n" + $r.Stderr) "CUDA Auto Benchmark")) {
                    Write-Both ("    -> " + $h) "Yellow"
                    $Summary.Warnings.Add($h)
                }
            }
        }
        "cuda_cubecl" {
            if ($null -ne $BenchCuda) {
                $r = Invoke-TrackedProcess -ExePath $BenchCuda -Arguments @("bench", "--preset", $Preset, "--device", "cuda:0", "--dtype", "auto", "--batch", "$MainBatch", "--seq-len", "$MainSeq", "--steps", "$BenchSteps", "--warmup", "1") -ExtraEnv @{ "CROWDGPT_ATTN" = "cubecl" } -SampleNvidiaVram
            } else {
                $r = Invoke-TrackedProcess -ExePath $ClientCuda -Arguments @("bench", "--preset", $Preset, "--device", "cuda", "--dtype", "auto", "--batch", "$MainBatch", "--seq-len", "$MainSeq", "--duration-secs", "$BenchDur") -ExtraEnv @{ "CROWDGPT_ATTN" = "cubecl" } -SampleNvidiaVram
            }
            Add-Report $r.Stderr
            Add-Report $r.Stdout
            if ($r.ExitCode -eq 0) {
                try {
                    $j = $r.Stdout | ConvertFrom-Json
                    $tps = if ($j.tok_s) { [double]$j.tok_s } else { [double]$j.calibrated_tok_s }
                    $Summary.CudaCubeclTokS = $tps
                    $diffTxt = ""
                    if ($Summary.CudaAutoTokS -and $tps -gt 0) {
                        $pct = (($Summary.CudaAutoTokS - $tps) / $tps) * 100.0
                        $diffTxt = (" (cuDNN 9 Delta: {0:+0.0;-0.0}%)" -f $pct)
                    }
                    Write-Both ("  [ERGEBNIS] CUDA CubeCL-Attn: {0:N1} tok/s{1}" -f $tps, $diffTxt) "Green"
                } catch {
                    Write-Both "  [OK] CUDA CubeCL Vergleich abgeschlossen." "Green"
                }
            } else {
                Write-Both ("  [FEHLER] CUDA CubeCL Vergleich fehlgeschlagen (ExitCode {0})" -f $r.ExitCode) "Red"
                foreach ($h in (Explain-Failure $r.ExitCode ($r.Stdout + "`n" + $r.Stderr) "CUDA CubeCL")) {
                    Write-Both ("    -> " + $h) "Yellow"
                    $Summary.Warnings.Add($h)
                }
            }
        }
        "cuda_peak" {
            $r = Invoke-TrackedProcess -ExePath $BenchCuda -Arguments @("bench", "--preset", $Preset, "--device", "cuda:0", "--dtype", "auto", "--batch", "$PeakBatch", "--seq-len", "$PeakSeq", "--steps", "4", "--warmup", "1", "--include-optim") -ExtraEnv @{ "CROWDGPT_ATTN" = "auto" } -SampleNvidiaVram
            Add-Report $r.Stderr
            Add-Report $r.Stdout
            if ($r.ExitCode -eq 0) {
                try {
                    $j = $r.Stdout | ConvertFrom-Json
                    $tps = [double]$j.tok_s
                    $Summary.CudaPeakTokS = $tps
                    if ($r.PeakMemMiB -gt $Summary.CudaPeakVramMiB) { $Summary.CudaPeakVramMiB = $r.PeakMemMiB }
                    $optMs = if ($j.warm_optimizer_step) { [double]$j.warm_optimizer_step.step_ms } elseif ($j.optimizer_step) { [double]$j.optimizer_step.step_ms } else { 0 }
                    Write-Both ("  [ERGEBNIS] Peak (B={0} T={1}): {2:N1} tok/s | Warm AdamW: {3:N1} ms | Peak VRAM: {4} MiB" -f $PeakBatch, $PeakSeq, $tps, $optMs, $r.PeakMemMiB) "Green"
                } catch {
                    Write-Both "  [OK] Peak Benchmark abgeschlossen." "Green"
                }
            } else {
                Write-Both ("  [HINWEIS] Peak-Batch (B={0} T={1}) nicht moeglich (ExitCode {2}) - kein Problem." -f $PeakBatch, $PeakSeq, $r.ExitCode) "Yellow"
                foreach ($h in (Explain-Failure $r.ExitCode ($r.Stdout + "`n" + $r.Stderr) "CUDA Peak")) {
                    Write-Both ("    -> " + $h) "Yellow"
                }
            }
        }
        "vulkan_check" {
            $r = Invoke-TrackedProcess -ExePath $ClientVulkan -Arguments @("check", "--device", "auto")
            Add-Report $r.Stdout
            if ($r.Stderr) { Add-Report $r.Stderr }
            if ($r.ExitCode -eq 0) {
                try {
                    $j = $r.Stdout | ConvertFrom-Json
                    $Summary.VulkanBackend = ("{0} ({1})" -f $j.capabilities.backend, $j.capabilities.active_precision)
                    if (-not $HasNvidia) {
                        $Summary.GpuName = $j.capabilities.device_name
                        $Summary.DetectedVram = ("{0} GiB (Budget {1} GiB)" -f $j.detected_vram_gb, $j.resolved_vram_budget_gb)
                        $Summary.ActivePrecision = $j.capabilities.active_precision
                    }
                    Write-Both ("  [OK] {0} | Backend: {1} | VRAM: {2} GiB" -f $j.capabilities.device_name, $Summary.VulkanBackend, $j.detected_vram_gb) "Green"
                } catch {
                    Write-Both "  [OK] Vulkan/DX12 Check bestanden." "Green"
                }
            } else {
                Write-Both ("  [FEHLER] Vulkan/DX12 Check fehlgeschlagen (ExitCode {0})" -f $r.ExitCode) "Red"
                foreach ($h in (Explain-Failure $r.ExitCode ($r.Stdout + "`n" + $r.Stderr) "Vulkan Check")) {
                    Write-Both ("    -> " + $h) "Yellow"
                    $Summary.Warnings.Add($h)
                }
            }
        }
        "vulkan_diag" {
            $r = Invoke-TrackedProcess -ExePath $BenchVulkan -Arguments @("diag", "--device", "auto", "--dtype", "auto")
            Add-Report $r.Stderr
            if ($r.Stdout) { Add-Report $r.Stdout }
            if ($r.ExitCode -eq 0) {
                $Summary.DiagStatus = "PASS (Vulkan/DX12, 0 Fehler)"
                Write-Both ("  [OK] cg-bench diag bestanden in {0}" -f (Format-Duration $r.ElapsedSec)) "Green"
            } else {
                $Summary.DiagStatus = "FEHLER (Code $($r.ExitCode))"
                Write-Both ("  [FEHLER] cg-bench diag fehlgeschlagen (ExitCode {0})" -f $r.ExitCode) "Red"
                foreach ($h in (Explain-Failure $r.ExitCode ($r.Stdout + "`n" + $r.Stderr) "Vulkan Diag")) {
                    Write-Both ("    -> " + $h) "Yellow"
                    $Summary.Warnings.Add($h)
                }
            }
        }
        "vulkan_bench" {
            $vkPreset = if ($HasNvidia) { $Preset } elseif ($Preset -eq "v17") { "tiny" } else { $Preset }
            $vkB = if ($vkPreset -eq "tiny") { 2 } else { [Math]::Min($MainBatch, 2) }
            $vkT = if ($vkPreset -eq "tiny") { 128 } else { [Math]::Min($MainSeq, 512) }
            $r = Invoke-TrackedProcess -ExePath $ClientVulkan -Arguments @("bench", "--preset", $vkPreset, "--device", "auto", "--dtype", "auto", "--batch", "$vkB", "--seq-len", "$vkT", "--duration-secs", "$BenchDur") -SampleNvidiaVram
            Add-Report $r.Stderr
            Add-Report $r.Stdout
            if ($r.ExitCode -eq 0) {
                try {
                    $j = $r.Stdout | ConvertFrom-Json
                    $tps = [double]$j.calibrated_tok_s
                    $Summary.VulkanTokS = $tps
                    Write-Both ("  [ERGEBNIS] {0} ({1}, B={2} T={3}): {4:N1} tok/s" -f $j.capabilities.backend, $vkPreset, $vkB, $vkT, $tps) "Green"
                } catch {
                    Write-Both "  [OK] Vulkan/DX12 Benchmark abgeschlossen." "Green"
                }
            } else {
                Write-Both ("  [FEHLER] Vulkan/DX12 Benchmark fehlgeschlagen (ExitCode {0})" -f $r.ExitCode) "Red"
                foreach ($h in (Explain-Failure $r.ExitCode ($r.Stdout + "`n" + $r.Stderr) "Vulkan Bench")) {
                    Write-Both ("    -> " + $h) "Yellow"
                    $Summary.Warnings.Add($h)
                }
            }
        }
    }

    $phaseDur = ((Get-Date) - $phaseStart).TotalSeconds
    $RemainingEst = [Math]::Max(0, $RemainingEst - $step.EstSec)
    Write-Both ("  Phase abgeschlossen in {0}." -f (Format-Duration $phaseDur)) "DarkGray"
}

$TotalSec = ((Get-Date) - $ScriptStart).TotalSeconds

# Final Summary Box
Write-Both ""
Write-Both "======================================================================" "Cyan"
Write-Both "  ZUSAMMENFASSUNG - CrowdGPT v2 Benchmark Ergebnisse" "Cyan"
Write-Both "======================================================================" "Cyan"
Write-Both ("  GPU                 : {0}" -f $Summary.GpuName) "White"
if ($Summary.ComputeCap -ne "-") { Write-Both ("  Compute Capability  : {0}" -f $Summary.ComputeCap) "White" }
Write-Both ("  VRAM                : {0}" -f $Summary.DetectedVram) "White"
Write-Both ("  Aktive Praezision   : {0}" -f $Summary.ActivePrecision) "White"
Write-Both ("  Kernel-Diag (diag)  : {0}" -f $Summary.DiagStatus) $(if ($Summary.DiagStatus -match "PASS") { "Green" } else { "Yellow" })
if ($Summary.DiagCudnnGqa -ne "-") { Write-Both ("  cuDNN 9 GQA Check   : {0}" -f $Summary.DiagCudnnGqa) "Green" }
if ($null -ne $Summary.CudaAutoTokS)   { Write-Both ("  CUDA Auto/cuDNN     : {0:N1} tok/s (B={1}, T={2})" -f $Summary.CudaAutoTokS, $MainBatch, $MainSeq) "Green" }
if ($null -ne $Summary.CudaCubeclTokS) { Write-Both ("  CUDA CubeCL-Attn    : {0:N1} tok/s (B={1}, T={2})" -f $Summary.CudaCubeclTokS, $MainBatch, $MainSeq) "Green" }
if ($null -ne $Summary.CudaPeakTokS)   { Write-Both ("  CUDA Peak + AdamW   : {0:N1} tok/s (B={1}, T={2})" -f $Summary.CudaPeakTokS, $PeakBatch, $PeakSeq) "Green" }
if ($null -ne $Summary.CudaPeakVramMiB){ Write-Both ("  Gemessener PeakVRAM : {0} MiB ({1:N2} GiB)" -f $Summary.CudaPeakVramMiB, ($Summary.CudaPeakVramMiB / 1024.0)) "White" }
if ($null -ne $Summary.VulkanTokS)     { Write-Both ("  Vulkan/DX12         : {0:N1} tok/s ({1})" -f $Summary.VulkanTokS, $Summary.VulkanBackend) "Green" }
Write-Both ("  Gesamtdauer         : {0}" -f (Format-Duration $TotalSec)) "DarkGray"
if ($Summary.Warnings.Count -gt 0) {
    Write-Both "  Hinweise/Warnungen  :" "Yellow"
    foreach ($w in ($Summary.Warnings | Select-Object -Unique)) {
        Write-Both ("    - " + $w) "Yellow"
    }
}
Write-Both "======================================================================" "Cyan"

$script:ReportLines | Set-Content -Path $ReportPath -Encoding UTF8
Write-Host ""
Write-Host "FERTIG! Report gespeichert unter:" -ForegroundColor Green
Write-Host ("  " + $ReportPath) -ForegroundColor White
Write-Host "Bitte schicke einfach diese eine Textdatei 'rtx_benchmark_report.txt' zurueck." -ForegroundColor Cyan
exit 0
