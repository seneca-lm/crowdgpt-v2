<#
.SYNOPSIS
    CrowdGPT v2 - 1-Click RTX / GPU Benchmark Suite (Windows, 100% Offline)
.DESCRIPTION
    Benchmarks CrowdGPT v2 (CUDA + optional cg-bench diagnostics + Vulkan comparison)
    locally on your GPU, displays live progress, estimated time remaining (ETA), and
    key metrics in the terminal, and saves an anonymized report to `rtx_benchmark_report.txt`.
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

# Redact user-identifying strings before writing to the report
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
        return "{0}m {1:00}s" -f [int][Math]::Floor($ts.TotalMinutes), $ts.Seconds
    }
    return "{0}s" -f [int][Math]::Round($Seconds)
}

function Explain-Failure([int]$ExitCode, [string]$OutputText, [string]$Context) {
    $hints = New-Object System.Collections.Generic.List[string]
    if ($ExitCode -eq -1073741515 -or $OutputText -match "STATUS_DLL_NOT_FOUND|0xc0000135|nvrtc|libnvrtc|cannot find.*dll") {
        $hints.Add("Missing CUDA runtime DLL (usually nvrtc64_120_0.dll).")
        $hints.Add("Fix: Install NVIDIA CUDA Toolkit 12.x OR copy PyTorch/CrowdGPT v1.7 CUDA DLLs into a 'cuda_libs' folder next to this script.")
    }
    if ($OutputText -match "out of memory|OOM|CUDA_ERROR_OUT_OF_MEMORY|alloc|budget") {
        $hints.Add("Insufficient GPU VRAM for this batch/sequence size (Out-of-Memory).")
        $hints.Add("Tip: Close other VRAM-heavy apps (browsers/games/LLMs) or re-run with -Quick.")
    }
    if ($OutputText -match "CUDA_ERROR_NO_DEVICE|no CUDA-capable device|nvcuda|driver version is insufficient") {
        $hints.Add("No active CUDA GPU detected or the NVIDIA driver is outdated.")
        $hints.Add("Fix: Update to a recent NVIDIA Game Ready or Studio driver.")
    }
    if ($OutputText -match "Device is lost|BufferAsyncError|VK_ERROR_DEVICE_LOST") {
        $hints.Add("GPU driver timeout (Windows WDDM TDR) or Vulkan device-lost error occurred.")
        $hints.Add("Note: On AMD Windows GPUs CrowdGPT v2 automatically uses DirectX 12; please ensure GPU drivers are up to date.")
    }
    if ($ExitCode -eq -1073741819) {
        $hints.Add("Access violation (0xC0000005) - commonly caused by a GPU shader compiler driver bug.")
    }
    if ($hints.Count -eq 0) {
        $hints.Add("Unexpected error during '$Context' (exit code $ExitCode). Please share rtx_benchmark_report.txt for analysis.")
    }
    return $hints
}

function Find-Binary([string[]]$Candidates) {
    foreach ($name in $Candidates) {
        $p1 = Join-Path $ScriptDir $name
        if (Test-Path $p1 -ErrorAction SilentlyContinue) { return $p1 }
        $p2 = Join-Path (Join-Path $ScriptDir "bin") $name
        if (Test-Path $p2 -ErrorAction SilentlyContinue) { return $p2 }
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
Write-Both "  * Connects to NO servers and uploads NO data." "DarkGray"
Write-Both "  * Results are saved to 'rtx_benchmark_report.txt' in this folder." "DarkGray"
Write-Both "  * Timestamp (UTC): $((Get-Date).ToUniversalTime().ToString('yyyy-MM-dd HH:mm:ss'))Z" "DarkGray"
Write-Both ""

# 1. System & GPU Hardware Detection
Write-Both "[System Info]" "Yellow"
$osInfo = Get-CimInstance Win32_OperatingSystem -ErrorAction SilentlyContinue
$cpuInfo = Get-CimInstance Win32_Processor -ErrorAction SilentlyContinue | Select-Object -First 1
$ramGiB = if ($osInfo) { [Math]::Round($osInfo.TotalVisibleMemorySize / 1MB, 1) } else { 0 }
$osCaption = if ($osInfo -and $osInfo.Caption) { ($osInfo.Caption -replace 'Microsoft ', '').Trim() } else { "Windows" }
$osBuild = if ($osInfo -and $osInfo.BuildNumber) { "$($osInfo.BuildNumber)" } else { "?" }
$cpuName = if ($cpuInfo -and $cpuInfo.Name) { "$($cpuInfo.Name)".Trim() } else { "Unknown CPU" }
$cpuCores = if ($cpuInfo -and $cpuInfo.NumberOfCores) { $cpuInfo.NumberOfCores } else { "?" }
$cpuThreads = if ($cpuInfo -and $cpuInfo.NumberOfLogicalProcessors) { $cpuInfo.NumberOfLogicalProcessors } else { "?" }
Write-Both ("  OS     : {0} (Build {1})" -f $osCaption, $osBuild)
Write-Both ("  CPU    : {0} ({1} cores / {2} threads)" -f $cpuName, $cpuCores, $cpuThreads)
Write-Both ("  RAM    : {0} GiB" -f $ramGiB)

$NvidiaSmi = Get-Command "nvidia-smi" -ErrorAction SilentlyContinue
if (-not $NvidiaSmi) {
    foreach ($smiCand in @(
        "C:\Windows\System32\nvidia-smi.exe",
        "C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe"
    )) {
        if (Test-Path $smiCand -ErrorAction SilentlyContinue) {
            $NvidiaSmi = [pscustomobject]@{ Source = $smiCand }
            break
        }
    }
}
$HasNvidia = $false
$NvidiaGpuName = ""
$NvidiaDriver = ""
$NvidiaVramMiB = 0
$NvidiaCudaVer = ""

if ($NvidiaSmi) {
    try {
        $smiRaw = & $NvidiaSmi.Source --query-gpu=name,driver_version,memory.total,memory.used,temperature.gpu,power.limit --format=csv,noheader,nounits 2>$null
        $firstLine = @($smiRaw) | Where-Object { $null -ne $_ -and ("$_").Trim().Length -gt 0 } | Select-Object -First 1
        if ($LASTEXITCODE -eq 0 -and $null -ne $firstLine) {
            $firstGpu = "$firstLine"
            $parts = @($firstGpu.Split(",") | ForEach-Object { ("$_").Trim() })
            if ($parts.Count -ge 4) {
                $HasNvidia = $true
                $NvidiaGpuName = $parts[0]
                $NvidiaDriver = $parts[1]
                [int]::TryParse($parts[2], [ref]$NvidiaVramMiB) | Out-Null
                $vramUsed = $parts[3]
                $tempC = if ($parts.Count -ge 5 -and $parts[4]) { $parts[4] } else { "?" }
                $pwrLim = if ($parts.Count -ge 6 -and $parts[5]) { $parts[5] } else { "?" }
                try {
                    $smiHeaderHit = & $NvidiaSmi.Source 2>$null | Select-String "CUDA Version:" | Select-Object -First 1
                    $smiHeader = if ($null -ne $smiHeaderHit) { "$smiHeaderHit" } else { "" }
                    if ($smiHeader -match "CUDA Version:\s*([0-9.]+)") { $NvidiaCudaVer = $Matches[1] }
                } catch {}
                if (-not $NvidiaCudaVer) { $NvidiaCudaVer = "unknown" }
                Write-Both ("  GPU    : {0} ({1:N1} GiB VRAM, used: {2} MiB)" -f $NvidiaGpuName, ($NvidiaVramMiB / 1024.0), $vramUsed) "Green"
                Write-Both ("  Driver : NVIDIA {0} | Max CUDA {1} | Temp {2} C | PowerLimit {3} W" -f $NvidiaDriver, $NvidiaCudaVer, $tempC, $pwrLim) "Green"
            }
        }
    } catch {
        Write-Both ("  [WARN] nvidia-smi query failed: {0}" -f $_.Exception.Message) "Yellow"
    }
}
if (-not $HasNvidia) {
    $vid = Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue | Where-Object { $_.Name -notmatch "Parsec|Basic Display|Virtual" }
    foreach ($v in $vid) {
        Write-Both ("  GPU    : {0} (Driver {1})" -f $v.Name, $v.DriverVersion) "Yellow"
    }
    Write-Both "  [INFO] No NVIDIA GPU detected via nvidia-smi -> skipping CUDA tests, running Vulkan/DX12 automatically." "Yellow"
}

# 2. Smart CUDA / cuBLAS / cuDNN 9 DLL Auto-Discovery
Write-Both ""
Write-Both "[Libraries & Binaries]" "Yellow"
$SearchDirs = New-Object System.Collections.Generic.List[string]
foreach ($d in @(
    (Join-Path $ScriptDir "cuda_libs"),
    $ScriptDir
)) {
    if (Test-Path $d -ErrorAction SilentlyContinue) { $SearchDirs.Add($d) }
}
if ($env:CUDA_PATH) {
    $b = Join-Path $env:CUDA_PATH "bin"
    if (Test-Path $b -ErrorAction SilentlyContinue) { $SearchDirs.Add($b) }
}
$cudaRoot = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA"
if (Test-Path $cudaRoot -ErrorAction SilentlyContinue) {
    Get-ChildItem $cudaRoot -Directory -ErrorAction SilentlyContinue | Sort-Object Name -Descending | ForEach-Object {
        $b = Join-Path $_.FullName "bin"
        if (Test-Path $b -ErrorAction SilentlyContinue) { $SearchDirs.Add($b) }
        $bx = Join-Path $_.FullName "bin\x64"
        if (Test-Path $bx -ErrorAction SilentlyContinue) { $SearchDirs.Add($bx) }
    }
}
$cudnnRoot = "C:\Program Files\NVIDIA\CUDNN"
if (Test-Path $cudnnRoot -ErrorAction SilentlyContinue) {
    Get-ChildItem $cudnnRoot -Recurse -Directory -Filter "bin" -ErrorAction SilentlyContinue | ForEach-Object {
        $SearchDirs.Add($_.FullName)
        Get-ChildItem $_.FullName -Directory -ErrorAction SilentlyContinue | ForEach-Object { $SearchDirs.Add($_.FullName) }
    }
}
$pyCheck = Get-Command "python" -ErrorAction SilentlyContinue
if ($pyCheck) {
    try {
        $torchLibs = & $pyCheck.Source -c "import pathlib, importlib.util; s = importlib.util.find_spec('torch'); print(pathlib.Path(s.origin).parent / 'lib' if s and s.origin else '')" 2>$null
        foreach ($tl in @($torchLibs)) {
            $tlStr = ("$tl").Trim()
            if ($tlStr -and (Test-Path $tlStr -ErrorAction SilentlyContinue)) { $SearchDirs.Add($tlStr) }
        }
        $nvDirs = & $pyCheck.Source -c "import pathlib, site; dirs = []; [dirs.extend(str(p) for p in pathlib.Path(r).glob('nvidia/*/bin')) for r in site.getsitepackages() if pathlib.Path(r).exists()]; print('\n'.join(dirs))" 2>$null
        foreach ($nd in @($nvDirs)) {
            $ndStr = ("$nd").Trim()
            if ($ndStr -and (Test-Path $ndStr -ErrorAction SilentlyContinue)) { $SearchDirs.Add($ndStr) }
        }
    } catch {}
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

Write-Both ("  crowdgpt-client CUDA   : {0}" -f ($(if ($ClientCuda) { "OK ($(Split-Path -Leaf $ClientCuda))" } else { "not bundled" })))
Write-Both ("  crowdgpt-client Vulkan : {0}" -f ($(if ($ClientVulkan) { "OK ($(Split-Path -Leaf $ClientVulkan))" } else { "not bundled" })))
Write-Both ("  cg-bench CUDA (opt.)   : {0}" -f ($(if ($BenchCuda) { "OK ($(Split-Path -Leaf $BenchCuda))" } else { "not bundled (optional)" })))
Write-Both ("  cg-bench Vulkan (opt.) : {0}" -f ($(if ($BenchVulkan) { "OK ($(Split-Path -Leaf $BenchVulkan))" } else { "not bundled (optional)" })))
Write-Both ("  nvcuda.dll (driver)    : {0}" -f ($(if ($DllNvCuda) { "OK" } else { "MISSING" }))) $(if ($DllNvCuda) { "Green" } else { "DarkYellow" })
Write-Both ("  nvrtc64 (CUDA JIT)     : {0}" -f ($(if ($DllNvrtc) { "OK ($($DllNvrtc.Name))" } else { "MISSING -> CUDA JIT requires CUDA 12/13 runtime or PyTorch" }))) $(if ($DllNvrtc) { "Green" } else { "DarkYellow" })
Write-Both ("  cublas64 (cuBLAS+Lt)   : {0}" -f ($(if ($DllCublas) { "OK ($($DllCublas.Name))" } else { "MISSING -> CubeCL matmul fallback active" }))) $(if ($DllCublas) { "Green" } else { "DarkYellow" })
Write-Both ("  cudnn64_9 (FlashAttn)  : {0}" -f ($(if ($DllCudnn9) { "OK ($($DllCudnn9.Name))" } else { "MISSING -> CubeCL FlashAttention fallback active" }))) $(if ($DllCudnn9) { "Green" } else { "DarkYellow" })

$CanRunCuda = (-not $VulkanOnly) -and $HasNvidia -and ($null -ne $ClientCuda) -and ($null -ne $DllNvrtc)
if ((-not $VulkanOnly) -and $HasNvidia -and ($null -eq $DllNvrtc)) {
    Write-Both ""
    Write-Both "  [EXPLANATION] Your NVIDIA GPU was detected, but 'nvrtc64_120_0.dll' was not found in PATH." "Yellow"
    Write-Both "  To run the full CUDA + cuBLASLt + cuDNN 9 benchmark, you can either:" "Yellow"
    Write-Both "    1) Install NVIDIA CUDA Toolkit 12.x (https://developer.nvidia.com/cuda-downloads), OR" "Yellow"
    Write-Both "    2) Copy nvrtc64_120_0.dll, cublas64_12.dll, cublasLt64_12.dll & cudnn64_9.dll from" "Yellow"
    Write-Both "       an existing PyTorch/CrowdGPT v1.7 environment into a 'cuda_libs' folder here." "Yellow"
    Write-Both "  -> Automatically continuing with the Vulkan benchmark (requires no CUDA Toolkit)!" "Cyan"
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
$BenchSteps = if ($Quick) { 4 } else { 10 }
$BenchWarmup = if ($Quick) { 2 } else { 3 }
$BenchDur   = if ($Quick) { 6 } else { 10 }

$Plan = New-Object System.Collections.Generic.List[hashtable]
if ($CanRunCuda) {
    $Plan.Add(@{ Id="cuda_check"; Name="CUDA Hardware & GEMM Self-Check"; EstSec=10 })
    if ((-not $SkipDiag) -and ($null -ne $BenchCuda)) {
        $Plan.Add(@{ Id="cuda_diag"; Name="cg-bench diag (GEMM TFLOPS, kernel determinism & cuDNN 9 GQA parity)"; EstSec=35 })
    }
    $Plan.Add(@{ Id="cuda_auto"; Name="Crowd-v1.7 (1.01B) CUDA Training (CROWDGPT_ATTN=auto, B=$MainBatch T=$MainSeq)"; EstSec=45 })
    if (($null -ne $DllCudnn9) -and (-not $Quick)) {
        $Plan.Add(@{ Id="cuda_cubecl"; Name="Crowd-v1.7 (1.01B) CUDA Comparison (CROWDGPT_ATTN=cubecl, B=$MainBatch T=$MainSeq)"; EstSec=30 })
    }
    if (($null -ne $BenchCuda) -and (-not $Quick) -and ($VramGiB -ge 15 -or $Preset -eq "tiny")) {
        $Plan.Add(@{ Id="cuda_peak"; Name="Crowd-v1.7 High-Batch Peak + AdamW Optimizer (B=$PeakBatch T=$PeakSeq)"; EstSec=35 })
    }
    if (($null -ne $BenchCuda) -and (-not $Quick) -and ($VramGiB -ge 15) -and ($VramGiB -lt 20) -and ($Preset -eq "v17")) {
        $Plan.Add(@{ Id="cuda_peak_4k"; Name="Crowd-v1.7 4K-Token Saturation Peak (B=8 T=512, 16 GB Packed VRAM)"; EstSec=35 })
    }
}
if ($null -ne $ClientVulkan) {
    $vkLabel = if ($HasNvidia) { "Vulkan Comparison Training (CUDA vs. Vulkan)" } else { "Vulkan/DX12 Training Benchmark" }
    $Plan.Add(@{ Id="vulkan_check"; Name="Vulkan/DX12 Hardware & Auto-VRAM Check"; EstSec=10 })
    if ((-not $HasNvidia) -and (-not $SkipDiag) -and ($null -ne $BenchVulkan)) {
        $Plan.Add(@{ Id="vulkan_diag"; Name="cg-bench diag (Vulkan/DX12 kernel diagnostics)"; EstSec=25 })
    }
    $Plan.Add(@{ Id="vulkan_bench"; Name=$vkLabel; EstSec=35 })
}

if ($Plan.Count -eq 0) {
    Write-Both "[ERROR] No runnable benchmark binaries found in this directory!" "Red"
    $script:ReportLines | Set-Content -Path $ReportPath -Encoding UTF8
    exit 1
}

$TotalEstSec = ($Plan | ForEach-Object { $_.EstSec } | Measure-Object -Sum).Sum
Write-Both ""
Write-Both ("Planned phases: {0} | Estimated total time: ~{1}" -f $Plan.Count, (Format-Duration $TotalEstSec)) "Cyan"
Write-Both ("Preset: {0} | Base batch: B={1}, SeqLen={2}" -f $Preset, $MainBatch, $MainSeq) "DarkGray"
Write-Both ""

# Summary collectors
$Summary = [ordered]@{
    GpuName          = if ($HasNvidia) { $NvidiaGpuName } else { "Non-NVIDIA" }
    ComputeCap       = "-"
    DetectedVram     = if ($HasNvidia) { ("{0:N1} GiB" -f $VramGiB) } else { "-" }
    ActivePrecision  = "-"
    DiagStatus       = "skipped"
    DiagCudnnGqa     = "-"
    CudaAutoTokS     = $null
    CudaCubeclTokS   = $null
    CudaPeakTokS     = $null
    CudaPeak4kTokS   = $null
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

    $outTask = $proc.StandardOutput.ReadToEndAsync()
    $errReader = $proc.StandardError
    $errTask = $errReader.ReadLineAsync()
    $lastSample = [DateTime]::MinValue

    while (-not $proc.HasExited) {
        while ($null -ne $errTask -and $errTask.IsCompleted) {
            $line = $errTask.GetAwaiter().GetResult()
            if ($null -ne $line) {
                $stderrBuf.Add($line)
                if ($line -match '^\[(bench|diag|gate0|vram|backend|check)') {
                    Write-Host ("    " + $line) -ForegroundColor DarkCyan
                }
                $errTask = $errReader.ReadLineAsync()
            } else {
                $errTask = $null
            }
        }
        if ($SampleNvidiaVram -and $NvidiaSmi -and (((Get-Date) - $lastSample).TotalMilliseconds -ge 1000)) {
            $lastSample = Get-Date
            try {
                $sample = & $NvidiaSmi.Source --query-gpu=memory.used,temperature.gpu,power.draw --format=csv,noheader,nounits 2>$null | Select-Object -First 1
                if ($null -ne $sample) {
                    $sp = ("$sample").Split(",")
                    if ($sp.Count -ge 3) {
                        $m = 0.0; $t = 0.0; $pw = 0.0
                        $numStyle = [System.Globalization.NumberStyles]::Float
                        $invCult  = [System.Globalization.CultureInfo]::InvariantCulture
                        if ([double]::TryParse(("$($sp[0])").Trim(), $numStyle, $invCult, [ref]$m) -and [int][Math]::Round($m) -gt $peakMem) { $peakMem = [int][Math]::Round($m) }
                        if ([double]::TryParse(("$($sp[1])").Trim(), $numStyle, $invCult, [ref]$t) -and [int][Math]::Round($t) -gt $peakTemp) { $peakTemp = [int][Math]::Round($t) }
                        if ([double]::TryParse(("$($sp[2])").Trim(), $numStyle, $invCult, [ref]$pw) -and $pw -gt $peakPwr) { $peakPwr = $pw }
                    }
                }
            } catch {}
        }
        Start-Sleep -Milliseconds 100
    }
    # Always await any in-flight ReadLineAsync() before reading remaining lines synchronously
    if ($null -ne $errTask) {
        $pendingLine = $errTask.GetAwaiter().GetResult()
        $errTask = $null
        if ($null -ne $pendingLine) {
            $stderrBuf.Add($pendingLine)
            if ($pendingLine -match '^\[(bench|diag|gate0|vram|backend|check)') {
                Write-Host ("    " + $pendingLine) -ForegroundColor DarkCyan
            }
        }
    }
    while ($null -ne ($line = $errReader.ReadLine())) {
        $stderrBuf.Add($line)
        if ($line -match '^\[(bench|diag|gate0|vram|backend|check)') {
            Write-Host ("    " + $line) -ForegroundColor DarkCyan
        }
    }
    $outStr = $outTask.GetAwaiter().GetResult()
    $proc.WaitForExit()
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
    Write-Both ("  Elapsed: {0} | Est. remaining: ~{1}" -f (Format-Duration $elapsedAll), (Format-Duration $RemainingEst)) "DarkGray"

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
                    $Summary.DetectedVram = ("{0} GiB (budget {1} GiB)" -f $j.detected_vram_gb, $j.resolved_vram_budget_gb)
                    $Summary.ActivePrecision = $j.capabilities.active_precision
                    Write-Both ("  [OK] {0} | Precision: {1} | VRAM: {2}" -f $Summary.GpuName, $Summary.ActivePrecision, $Summary.DetectedVram) "Green"
                } catch {
                    Write-Both "  [OK] CUDA self-check passed." "Green"
                }
            } else {
                Write-Both ("  [ERROR] CUDA check failed (exit code {0})" -f $r.ExitCode) "Red"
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
                $Summary.DiagStatus = "PASS (0 errors)"
                $cdLine = ($r.Stderr -split "`n" | Where-Object { $_ -match "\[diag:cudnn9-gqa\]" } | Select-Object -First 1)
                if ($cdLine) { $Summary.DiagCudnnGqa = ("$cdLine").Trim() }
                Write-Both ("  [OK] cg-bench diag passed in {0}" -f (Format-Duration $r.ElapsedSec)) "Green"
                if ($cdLine) { Write-Both ("  " + ("$cdLine").Trim()) "Green" }
            } else {
                $Summary.DiagStatus = "FAIL (exit code $($r.ExitCode))"
                Write-Both ("  [ERROR] cg-bench diag failed (exit code {0})" -f $r.ExitCode) "Red"
                foreach ($h in (Explain-Failure $r.ExitCode ($r.Stdout + "`n" + $r.Stderr) "cg-bench diag")) {
                    Write-Both ("    -> " + $h) "Yellow"
                    $Summary.Warnings.Add($h)
                }
            }
        }
        "cuda_auto" {
            if ($null -ne $BenchCuda) {
                $r = Invoke-TrackedProcess -ExePath $BenchCuda -Arguments @("bench", "--preset", $Preset, "--device", "cuda:0", "--dtype", "auto", "--batch", "$MainBatch", "--seq-len", "$MainSeq", "--steps", "$BenchSteps", "--warmup", "$BenchWarmup") -ExtraEnv @{ "CROWDGPT_ATTN" = "auto" } -SampleNvidiaVram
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
                    $tempStr = if ($r.PeakTempC -gt 0) { "$($r.PeakTempC) C" } else { "N/A" }
                    Write-Both ("  [RESULT] CUDA Auto/cuDNN: {0:N1} tok/s | Peak VRAM: {1} MiB | Max Temp: {2} | Max Power: {3} W" -f $tps, $r.PeakMemMiB, $tempStr, $r.PeakPowerW) "Green"
                } catch {
                    Write-Both "  [OK] CUDA Auto benchmark complete." "Green"
                }
            } else {
                Write-Both ("  [ERROR] CUDA Auto benchmark failed (exit code {0})" -f $r.ExitCode) "Red"
                foreach ($h in (Explain-Failure $r.ExitCode ($r.Stdout + "`n" + $r.Stderr) "CUDA Auto Benchmark")) {
                    Write-Both ("    -> " + $h) "Yellow"
                    $Summary.Warnings.Add($h)
                }
            }
        }
        "cuda_cubecl" {
            if ($null -ne $BenchCuda) {
                $r = Invoke-TrackedProcess -ExePath $BenchCuda -Arguments @("bench", "--preset", $Preset, "--device", "cuda:0", "--dtype", "auto", "--batch", "$MainBatch", "--seq-len", "$MainSeq", "--steps", "$BenchSteps", "--warmup", "$BenchWarmup") -ExtraEnv @{ "CROWDGPT_ATTN" = "cubecl" } -SampleNvidiaVram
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
                        $diffTxt = (" (cuDNN 9 delta: {0:+0.0;-0.0}%)" -f $pct)
                    }
                    Write-Both ("  [RESULT] CUDA CubeCL-Attn: {0:N1} tok/s{1}" -f $tps, $diffTxt) "Green"
                } catch {
                    Write-Both "  [OK] CUDA CubeCL comparison complete." "Green"
                }
            } else {
                Write-Both ("  [ERROR] CUDA CubeCL comparison failed (exit code {0})" -f $r.ExitCode) "Red"
                foreach ($h in (Explain-Failure $r.ExitCode ($r.Stdout + "`n" + $r.Stderr) "CUDA CubeCL")) {
                    Write-Both ("    -> " + $h) "Yellow"
                    $Summary.Warnings.Add($h)
                }
            }
        }
        "cuda_peak" {
            $r = Invoke-TrackedProcess -ExePath $BenchCuda -Arguments @("bench", "--preset", $Preset, "--device", "cuda:0", "--dtype", "auto", "--batch", "$PeakBatch", "--seq-len", "$PeakSeq", "--steps", "$BenchSteps", "--warmup", "$BenchWarmup", "--include-optim") -ExtraEnv @{ "CROWDGPT_ATTN" = "auto" } -SampleNvidiaVram
            Add-Report $r.Stderr
            Add-Report $r.Stdout
            if ($r.ExitCode -eq 0) {
                try {
                    $j = $r.Stdout | ConvertFrom-Json
                    $tps = [double]$j.tok_s
                    $Summary.CudaPeakTokS = $tps
                    $prevPeak = if ($null -ne $Summary.CudaPeakVramMiB) { [int]$Summary.CudaPeakVramMiB } else { 0 }
                    if ($r.PeakMemMiB -gt $prevPeak) { $Summary.CudaPeakVramMiB = $r.PeakMemMiB }
                    $optObj = if ($j.warm_optimizer_step) { $j.warm_optimizer_step } else { $j.optimizer_step }
                    $optMs = 0.0
                    if ($optObj) {
                        if ($optObj.step_ms) { $optMs = [double]$optObj.step_ms }
                        else {
                            $hMs = if ($optObj.host_optim_ms) { [double]$optObj.host_optim_ms } else { 0.0 }
                            $wMs = if ($optObj.weight_sync_ms) { [double]$optObj.weight_sync_ms } else { 0.0 }
                            $optMs = $hMs + $wMs
                        }
                    }
                    Write-Both ("  [RESULT] Peak (B={0} T={1}): {2:N1} tok/s | Warm AdamW: {3:N1} ms | Peak VRAM: {4} MiB" -f $PeakBatch, $PeakSeq, $tps, $optMs, $r.PeakMemMiB) "Green"
                } catch {
                    Write-Both "  [OK] Peak benchmark complete." "Green"
                }
            } else {
                Write-Both ("  [NOTE] Peak batch (B={0} T={1}) did not fit (exit code {2}) - non-critical." -f $PeakBatch, $PeakSeq, $r.ExitCode) "Yellow"
                foreach ($h in (Explain-Failure $r.ExitCode ($r.Stdout + "`n" + $r.Stderr) "CUDA Peak")) {
                    Write-Both ("    -> " + $h) "Yellow"
                }
            }
        }
        "cuda_peak_4k" {
            $r = Invoke-TrackedProcess -ExePath $BenchCuda -Arguments @("bench", "--preset", $Preset, "--device", "cuda:0", "--dtype", "auto", "--batch", "8", "--seq-len", "512", "--steps", "$BenchSteps", "--warmup", "$BenchWarmup") -ExtraEnv @{ "CROWDGPT_ATTN" = "auto" } -SampleNvidiaVram
            Add-Report $r.Stderr
            Add-Report $r.Stdout
            if ($r.ExitCode -eq 0) {
                try {
                    $j = $r.Stdout | ConvertFrom-Json
                    $tps = [double]$j.tok_s
                    $Summary.CudaPeak4kTokS = $tps
                    $prevPeak = if ($null -ne $Summary.CudaPeakVramMiB) { [int]$Summary.CudaPeakVramMiB } else { 0 }
                    if ($r.PeakMemMiB -gt $prevPeak) { $Summary.CudaPeakVramMiB = $r.PeakMemMiB }
                    $tempStr = if ($r.PeakTempC -gt 0) { "$($r.PeakTempC) C" } else { "N/A" }
                    Write-Both ("  [RESULT] Peak 4K (B=8 T=512): {0:N1} tok/s | Peak VRAM: {1} MiB | Max Temp: {2} | Max Power: {3} W" -f $tps, $r.PeakMemMiB, $tempStr, $r.PeakPowerW) "Green"
                } catch {
                    Write-Both "  [OK] 4K Peak benchmark complete." "Green"
                }
            } else {
                Write-Both ("  [NOTE] 4K Peak batch (B=8 T=512) did not fit (exit code {0}) - non-critical." -f $r.ExitCode) "Yellow"
                foreach ($h in (Explain-Failure $r.ExitCode ($r.Stdout + "`n" + $r.Stderr) "CUDA Peak 4K")) {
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
                        $Summary.DetectedVram = ("{0} GiB (budget {1} GiB)" -f $j.detected_vram_gb, $j.resolved_vram_budget_gb)
                        $Summary.ActivePrecision = $j.capabilities.active_precision
                    }
                    Write-Both ("  [OK] {0} | Backend: {1} | VRAM: {2} GiB" -f $j.capabilities.device_name, $Summary.VulkanBackend, $j.detected_vram_gb) "Green"
                } catch {
                    Write-Both "  [OK] Vulkan/DX12 check passed." "Green"
                }
            } else {
                Write-Both ("  [ERROR] Vulkan/DX12 check failed (exit code {0})" -f $r.ExitCode) "Red"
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
                $Summary.DiagStatus = "PASS (Vulkan/DX12, 0 errors)"
                Write-Both ("  [OK] cg-bench diag passed in {0}" -f (Format-Duration $r.ElapsedSec)) "Green"
            } else {
                $Summary.DiagStatus = "FAIL (exit code $($r.ExitCode))"
                Write-Both ("  [ERROR] cg-bench diag failed (exit code {0})" -f $r.ExitCode) "Red"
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
                    Write-Both ("  [RESULT] {0} ({1}, B={2} T={3}): {4:N1} tok/s" -f $j.capabilities.backend, $vkPreset, $vkB, $vkT, $tps) "Green"
                } catch {
                    Write-Both "  [OK] Vulkan/DX12 benchmark complete." "Green"
                }
            } else {
                Write-Both ("  [ERROR] Vulkan/DX12 benchmark failed (exit code {0})" -f $r.ExitCode) "Red"
                foreach ($h in (Explain-Failure $r.ExitCode ($r.Stdout + "`n" + $r.Stderr) "Vulkan Bench")) {
                    Write-Both ("    -> " + $h) "Yellow"
                    $Summary.Warnings.Add($h)
                }
            }
        }
    }

    $phaseDur = ((Get-Date) - $phaseStart).TotalSeconds
    $RemainingEst = [Math]::Max(0, $RemainingEst - $step.EstSec)
    Write-Both ("  Phase completed in {0}." -f (Format-Duration $phaseDur)) "DarkGray"
}

$TotalSec = ((Get-Date) - $ScriptStart).TotalSeconds

# Final Summary Box
Write-Both ""
Write-Both "======================================================================" "Cyan"
Write-Both "  SUMMARY - CrowdGPT v2 Benchmark Results" "Cyan"
Write-Both "======================================================================" "Cyan"
Write-Both ("  GPU                 : {0}" -f $Summary.GpuName) "White"
if ($Summary.ComputeCap -ne "-") { Write-Both ("  Compute Capability  : {0}" -f $Summary.ComputeCap) "White" }
Write-Both ("  VRAM                : {0}" -f $Summary.DetectedVram) "White"
Write-Both ("  Active Precision    : {0}" -f $Summary.ActivePrecision) "White"
Write-Both ("  Kernel Diag (diag)  : {0}" -f $Summary.DiagStatus) $(if ($Summary.DiagStatus -match "PASS") { "Green" } else { "Yellow" })
if ($Summary.DiagCudnnGqa -ne "-") { Write-Both ("  cuDNN 9 GQA Check   : {0}" -f $Summary.DiagCudnnGqa) "Green" }
if ($null -ne $Summary.CudaAutoTokS)   { Write-Both ("  CUDA Auto/cuDNN     : {0:N1} tok/s (B={1}, T={2})" -f $Summary.CudaAutoTokS, $MainBatch, $MainSeq) "Green" }
if ($null -ne $Summary.CudaCubeclTokS) { Write-Both ("  CUDA CubeCL-Attn    : {0:N1} tok/s (B={1}, T={2})" -f $Summary.CudaCubeclTokS, $MainBatch, $MainSeq) "Green" }
if ($null -ne $Summary.CudaPeakTokS)   { Write-Both ("  CUDA Peak + AdamW   : {0:N1} tok/s (B={1}, T={2})" -f $Summary.CudaPeakTokS, $PeakBatch, $PeakSeq) "Green" }
if ($null -ne $Summary.CudaPeak4kTokS) { Write-Both ("  CUDA Peak 4K        : {0:N1} tok/s (B=8, T=512)" -f $Summary.CudaPeak4kTokS) "Green" }
if ($null -ne $Summary.CudaPeakVramMiB){ Write-Both ("  Measured Peak VRAM  : {0} MiB ({1:N2} GiB)" -f $Summary.CudaPeakVramMiB, ($Summary.CudaPeakVramMiB / 1024.0)) "White" }
if ($null -ne $Summary.VulkanTokS)     { Write-Both ("  Vulkan/DX12         : {0:N1} tok/s ({1})" -f $Summary.VulkanTokS, $Summary.VulkanBackend) "Green" }
Write-Both ("  Total Duration      : {0}" -f (Format-Duration $TotalSec)) "DarkGray"
if ($Summary.Warnings.Count -gt 0) {
    Write-Both "  Notes / Warnings    :" "Yellow"
    foreach ($w in ($Summary.Warnings | Select-Object -Unique)) {
        Write-Both ("    - " + $w) "Yellow"
    }
}
Write-Both "======================================================================" "Cyan"

$script:ReportLines | Set-Content -Path $ReportPath -Encoding UTF8
Write-Host ""
Write-Host "DONE! Report saved to:" -ForegroundColor Green
Write-Host ("  " + $ReportPath) -ForegroundColor White
Write-Host "Please send back just this single file: 'rtx_benchmark_report.txt'." -ForegroundColor Cyan
exit 0
