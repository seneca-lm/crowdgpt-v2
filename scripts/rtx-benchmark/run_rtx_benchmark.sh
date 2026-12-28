#!/usr/bin/env bash
# CrowdGPT v2 - 1-Click RTX / GPU Benchmark Suite (Linux, 100% Offline)
# Usage: ./run_rtx_benchmark.sh [--quick] [--skip-diag] [--vulkan-only] [--preset v17|tiny]

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPORT_PATH="${SCRIPT_DIR}/rtx_benchmark_report.txt"
START_TS="$(date +%s)"

QUICK=0
SKIP_DIAG=0
VULKAN_ONLY=0
PRESET="v17"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --quick) QUICK=1 ;;
    --skip-diag) SKIP_DIAG=1 ;;
    --vulkan-only) VULKAN_ONLY=1 ;;
    --preset) PRESET="${2:-v17}"; shift ;;
    -h|--help)
      echo "Usage: ./run_rtx_benchmark.sh [--quick] [--skip-diag] [--vulkan-only] [--preset v17|tiny]"
      exit 0
      ;;
    *) echo "Unknown option: $1"; exit 1 ;;
  esac
  shift
done

if [[ -t 1 ]]; then
  C_CYAN='\033[1;36m'; C_GREEN='\033[1;32m'; C_YELLOW='\033[1;33m'
  C_RED='\033[1;31m'; C_GRAY='\033[0;90m'; C_RESET='\033[0m'
else
  C_CYAN=''; C_GREEN=''; C_YELLOW=''; C_RED=''; C_GRAY=''; C_RESET=''
fi

: > "$REPORT_PATH"

sanitize() {
  sed -E "s|${HOME}|<USER_HOME>|g; s|/home/[^/ ]+|/home/<USER>|g"
}

log_report() {
  printf '%s\n' "$1" | sanitize >> "$REPORT_PATH"
}

say() {
  local color="$1"; shift
  local msg="$*"
  printf "%b%s%b\n" "$color" "$msg" "$C_RESET"
  log_report "$msg"
}

fmt_dur() {
  local s="${1:-0}"
  (( s < 0 )) && s=0
  if (( s >= 60 )); then
    printf "%dm %02ds" $((s / 60)) $((s % 60))
  else
    printf "%ds" "$s"
  fi
}

explain_failure() {
  local rc="$1"
  local out="$2"
  local ctx="$3"
  local matched=0
  if echo "$out" | grep -qiE "GLIBC_.*not found"; then
    say "$C_YELLOW" "    -> System glibc is older than the version used to build this binary."
    say "$C_YELLOW" "    -> Please report your Linux distro/version so we can provide a matching build."
    matched=1
  fi
  if echo "$out" | grep -qiE "libnvrtc|nvrtc|cannot open shared object"; then
    say "$C_YELLOW" "    -> Missing CUDA shared library (usually libnvrtc.so.12)."
    say "$C_YELLOW" "    -> Fix: Install CUDA 12 runtime OR activate a PyTorch venv / place libs in ./cuda_libs."
    matched=1
  fi
  if echo "$out" | grep -qiE "out of memory|OOM|CUDA_ERROR_OUT_OF_MEMORY"; then
    say "$C_YELLOW" "    -> Insufficient GPU VRAM for this batch/sequence size (Out-of-Memory)."
    say "$C_YELLOW" "    -> Tip: Close other VRAM-heavy apps or re-run with --quick."
    matched=1
  fi
  if echo "$out" | grep -qiE "no CUDA-capable device|CUDA_ERROR_NO_DEVICE|driver version is insufficient"; then
    say "$C_YELLOW" "    -> No active CUDA GPU detected or NVIDIA driver is outdated."
    matched=1
  fi
  if echo "$out" | grep -qiE "Device is lost|VK_ERROR_DEVICE_LOST"; then
    say "$C_YELLOW" "    -> GPU hang or Vulkan device-lost error occurred. Please check your GPU driver version."
    matched=1
  fi
  if (( matched == 0 )); then
    say "$C_YELLOW" "    -> Error during '${ctx}' (exit code ${rc}). Please share rtx_benchmark_report.txt for analysis."
  fi
}

find_bin() {
  for name in "$@"; do
    for base in "$SCRIPT_DIR" "$SCRIPT_DIR/bin"; do
      if [[ -f "${base}/${name}" ]]; then
        chmod +x "${base}/${name}" 2>/dev/null || true
        echo "${base}/${name}"
        return 0
      fi
    done
  done
  return 1
}

bin_status() {
  if [[ -n "$1" ]]; then
    echo "OK ($(basename "$1"))"
  else
    echo "$2"
  fi
}

CLIENT_CUDA="$(find_bin crowdgpt-client-linux-x86_64-cuda crowdgpt-client-cuda || true)"
CLIENT_VULKAN="$(find_bin crowdgpt-client-linux-x86_64 crowdgpt-client-vulkan crowdgpt-client || true)"
BENCH_CUDA="$(find_bin cg-bench-linux-x86_64-cuda cg-bench-cuda || true)"
BENCH_VULKAN="$(find_bin cg-bench-linux-x86_64 cg-bench-vulkan cg-bench || true)"

say "$C_CYAN" "======================================================================"
say "$C_CYAN" "  CrowdGPT v2 - RTX / GPU Benchmark Suite (Linux, 100% Offline)"
say "$C_CYAN" "======================================================================"
say "$C_GRAY" "  * Connects to NO servers and uploads NO data."
say "$C_GRAY" "  * Results are saved to 'rtx_benchmark_report.txt' in this folder."
say "$C_GRAY" "  * Timestamp (UTC): $(date -u '+%Y-%m-%d %H:%M:%SZ')"
say "$C_RESET" ""

# 1. System & GPU detection
say "$C_YELLOW" "[System Info]"
OS_NAME="$(grep -m1 '^PRETTY_NAME=' /etc/os-release 2>/dev/null | cut -d= -f2- | tr -d '"' || uname -s)"
CPU_MODEL="$(grep -m1 'model name' /proc/cpuinfo 2>/dev/null | cut -d: -f2- | xargs || uname -m)"
CPU_CORES="$(nproc 2>/dev/null || echo '?')"
RAM_GIB="$(awk '/MemTotal:/ {printf "%.1f", $2/1024/1024}' /proc/meminfo 2>/dev/null || echo '?')"
say "$C_RESET" "  OS     : ${OS_NAME} ($(uname -r))"
say "$C_RESET" "  CPU    : ${CPU_MODEL} (${CPU_CORES} threads)"
say "$C_RESET" "  RAM    : ${RAM_GIB} GiB"

HAS_NVIDIA=0
GPU_NAME=""
NV_DRIVER=""
VRAM_MIB=0
CUDA_VER=""
if command -v nvidia-smi >/dev/null 2>&1; then
  SMI_LINE="$(nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used,temperature.gpu,power.limit --format=csv,noheader,nounits 2>/dev/null | head -n1 || true)"
  if [[ -n "$SMI_LINE" ]]; then
    HAS_NVIDIA=1
    IFS=',' read -r GPU_NAME NV_DRIVER VRAM_MIB VRAM_USED TEMP_C PWR_LIM <<< "$SMI_LINE"
    GPU_NAME="$(echo "$GPU_NAME" | xargs)"
    NV_DRIVER="$(echo "$NV_DRIVER" | xargs)"
    VRAM_MIB="$(echo "$VRAM_MIB" | xargs | cut -d. -f1)"
    VRAM_USED="$(echo "$VRAM_USED" | xargs)"
    TEMP_C="$(echo "$TEMP_C" | xargs)"
    PWR_LIM="$(echo "$PWR_LIM" | xargs)"
    CUDA_VER="$(nvidia-smi 2>/dev/null | sed -n 's/.*CUDA Version: *\([0-9.]*\).*/\1/p' | head -n1 || true)"
    VRAM_GIB="$(awk "BEGIN {printf \"%.1f\", ${VRAM_MIB:-0}/1024.0}")"
    say "$C_GREEN" "  GPU    : ${GPU_NAME} (${VRAM_GIB} GiB VRAM, used: ${VRAM_USED} MiB)"
    say "$C_GREEN" "  Driver : NVIDIA ${NV_DRIVER} | Max CUDA ${CUDA_VER} | Temp ${TEMP_C} C | PowerLimit ${PWR_LIM} W"
  fi
fi
if (( HAS_NVIDIA == 0 )); then
  say "$C_YELLOW" "  [INFO] No NVIDIA GPU detected via nvidia-smi -> running Vulkan benchmark automatically."
fi

# 2. Smart CUDA / cuBLAS / cuDNN 9 library auto-discovery
say "$C_RESET" ""
say "$C_YELLOW" "[Libraries & Binaries]"

EXTRA_LD=""
add_ld_dir() {
  local d="$1"
  if [[ -d "$d" ]] && [[ ":${EXTRA_LD}:" != *":${d}:"* ]]; then
    EXTRA_LD="${EXTRA_LD:+${EXTRA_LD}:}${d}"
  fi
}

add_ld_dir "${SCRIPT_DIR}/cuda_libs"
add_ld_dir "${SCRIPT_DIR}"
for d in /usr/local/cuda/lib64 /usr/local/cuda-12*/lib64 /usr/local/cuda-13*/lib64 /usr/lib/x86_64-linux-gnu /usr/lib64; do
  add_ld_dir "$d"
done
if command -v python3 >/dev/null 2>&1; then
  while IFS= read -r pydir; do
    [[ -n "$pydir" ]] && add_ld_dir "$pydir"
  done < <(python3 -c "
import pathlib, site, importlib.util
s = importlib.util.find_spec('torch')
if s and s.origin:
    p = pathlib.Path(s.origin).parent / 'lib'
    if p.exists(): print(p)
for r in site.getsitepackages() + [site.getusersitepackages()]:
    rp = pathlib.Path(r)
    if rp.exists():
        for p in rp.glob('nvidia/*/lib'):
            print(p)
" 2>/dev/null || true)
fi

if [[ -n "$EXTRA_LD" ]]; then
  export LD_LIBRARY_PATH="${EXTRA_LD}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi

find_so() {
  local pat="$1"
  local IFS=':'
  for d in ${LD_LIBRARY_PATH:-} /usr/lib/x86_64-linux-gnu /lib/x86_64-linux-gnu /usr/lib64; do
    [[ -d "$d" ]] || continue
    local hit
    hit="$(find "$d" -maxdepth 1 \( -type f -o -type l \) -name "$pat" 2>/dev/null | head -n1 || true)"
    if [[ -n "$hit" ]]; then
      basename "$hit"
      return 0
    fi
  done
  return 1
}

SO_CUDA="$(find_so 'libcuda.so*' || true)"
SO_NVRTC="$(find_so 'libnvrtc.so.12*' || find_so 'libnvrtc.so.13*' || find_so 'libnvrtc.so' || true)"
SO_CUBLAS="$(find_so 'libcublas.so.12*' || find_so 'libcublas.so.13*' || find_so 'libcublas.so' || true)"
SO_CUDNN9="$(find_so 'libcudnn.so.9*' || true)"

say "$C_RESET" "  crowdgpt-client CUDA   : $(bin_status "$CLIENT_CUDA" "not bundled")"
say "$C_RESET" "  crowdgpt-client Vulkan : $(bin_status "$CLIENT_VULKAN" "not bundled")"
say "$C_RESET" "  cg-bench CUDA (opt.)   : $(bin_status "$BENCH_CUDA" "not bundled (optional)")"
say "$C_RESET" "  cg-bench Vulkan (opt.) : $(bin_status "$BENCH_VULKAN" "not bundled (optional)")"
say "$([[ -n "$SO_CUDA" ]] && echo "$C_GREEN" || echo "$C_YELLOW")"   "  libcuda.so (driver)    : ${SO_CUDA:-MISSING}"
say "$([[ -n "$SO_NVRTC" ]] && echo "$C_GREEN" || echo "$C_YELLOW")"  "  libnvrtc (CUDA JIT)    : ${SO_NVRTC:-MISSING -> requires CUDA 12 runtime or PyTorch}"
say "$([[ -n "$SO_CUBLAS" ]] && echo "$C_GREEN" || echo "$C_YELLOW")" "  libcublas (cuBLASLt)   : ${SO_CUBLAS:-MISSING -> CubeCL matmul fallback active}"
say "$([[ -n "$SO_CUDNN9" ]] && echo "$C_GREEN" || echo "$C_YELLOW")" "  libcudnn.so.9 (SDPA)   : ${SO_CUDNN9:-MISSING -> CubeCL FlashAttention fallback active}"

CAN_CUDA=0
if (( VULKAN_ONLY == 0 && HAS_NVIDIA == 1 )) && [[ -n "$CLIENT_CUDA" && -n "$SO_NVRTC" ]]; then
  CAN_CUDA=1
elif (( VULKAN_ONLY == 0 && HAS_NVIDIA == 1 )) && [[ -z "$SO_NVRTC" ]]; then
  say "$C_YELLOW" ""
  say "$C_YELLOW" "  [EXPLANATION] NVIDIA GPU detected, but 'libnvrtc.so.12' was not found in LD_LIBRARY_PATH."
  say "$C_YELLOW" "  Tip: Install CUDA 12 runtime OR activate a PyTorch venv (source venv/bin/activate)"
  say "$C_YELLOW" "  and re-run. Automatically continuing with the Vulkan benchmark!"
fi

# Adaptive batch plan
if [[ "$PRESET" == "tiny" ]]; then
  MAIN_B=2; MAIN_T=128; PEAK_B=4; PEAK_T=128
elif (( VRAM_MIB >= 20000 )); then
  MAIN_B=4; MAIN_T=1024; PEAK_B=8; PEAK_T=1024
elif (( VRAM_MIB >= 11000 )); then
  MAIN_B=2; MAIN_T=1024; PEAK_B=4; PEAK_T=512
else
  MAIN_B=1; MAIN_T=512; PEAK_B=2; PEAK_T=512
fi
STEPS=$( (( QUICK == 1 )) && echo 4 || echo 10 )
WARMUP=$( (( QUICK == 1 )) && echo 2 || echo 3 )
DUR=$( (( QUICK == 1 )) && echo 6 || echo 10 )

PHASES=()
PHASE_EST=()
PHASE_DESC=()
add_phase() { PHASES+=("$1"); PHASE_EST+=("$2"); PHASE_DESC+=("$3"); }

if (( CAN_CUDA == 1 )); then
  add_phase "cuda_check" 10 "CUDA Hardware & GEMM Self-Check"
  if (( SKIP_DIAG == 0 )) && [[ -n "$BENCH_CUDA" ]]; then
    add_phase "cuda_diag" 35 "cg-bench diag (GEMM TFLOPS, kernel determinism & cuDNN 9 GQA parity)"
  fi
  add_phase "cuda_auto" 45 "Crowd-v1.7 (1.01B) CUDA Training (CROWDGPT_ATTN=auto, B=${MAIN_B} T=${MAIN_T})"
  if [[ -n "$SO_CUDNN9" ]] && (( QUICK == 0 )); then
    add_phase "cuda_cubecl" 30 "Crowd-v1.7 (1.01B) CUDA Comparison (CROWDGPT_ATTN=cubecl, B=${MAIN_B} T=${MAIN_T})"
  fi
  if [[ -n "$BENCH_CUDA" ]] && (( QUICK == 0 )) && (( VRAM_MIB >= 15000 || "${PRESET}" == "tiny" )); then
    add_phase "cuda_peak" 35 "Crowd-v1.7 High-Batch Peak + AdamW Optimizer (B=${PEAK_B} T=${PEAK_T})"
  fi
  if [[ -n "$BENCH_CUDA" ]] && (( QUICK == 0 )) && (( VRAM_MIB >= 15000 && VRAM_MIB < 20000 )) && [[ "${PRESET}" == "v17" ]]; then
    add_phase "cuda_peak_4k" 35 "Crowd-v1.7 4K-Token Saturation Peak (B=8 T=512, 16 GB Packed VRAM)"
  fi
fi
if [[ -n "$CLIENT_VULKAN" ]]; then
  add_phase "vulkan_check" 10 "Vulkan Hardware & Auto-VRAM Check"
  if (( HAS_NVIDIA == 0 && SKIP_DIAG == 0 )) && [[ -n "$BENCH_VULKAN" ]]; then
    add_phase "vulkan_diag" 25 "cg-bench diag (Vulkan kernel diagnostics)"
  fi
  add_phase "vulkan_bench" 35 "Vulkan Training Benchmark (Comparison)"
fi

if (( ${#PHASES[@]} == 0 )); then
  say "$C_RED" "[ERROR] No runnable benchmark binaries found in this directory!"
  exit 1
fi

REM_EST=0
for e in "${PHASE_EST[@]}"; do (( REM_EST += e )); done
say "$C_RESET" ""
say "$C_CYAN" "Planned phases: ${#PHASES[@]} | Estimated total time: ~$(fmt_dur "$REM_EST")"
say "$C_GRAY" "Preset: ${PRESET} | Base batch: B=${MAIN_B}, SeqLen=${MAIN_T}"

# Summary variables
SUM_GPU="${GPU_NAME:-Vulkan-GPU}"
SUM_PREC="-"
SUM_VRAM="$( (( HAS_NVIDIA == 1 )) && awk "BEGIN {printf \"%.1f GiB\", ${VRAM_MIB}/1024.0}" || echo "-" )"
SUM_DIAG="skipped"
SUM_CUDNN_GQA="-"
SUM_CUDA_AUTO=""
SUM_CUDA_CUBECL=""
SUM_CUDA_PEAK=""
SUM_CUDA_PEAK_4K=""
SUM_PEAK_VRAM=0
SUM_VULKAN=""
SUM_VULKAN_BACKEND="-"

run_phase_cmd() {
  local sample_nv="$1"; shift
  local tmp_out tmp_err vram_file mon_pid=""
  tmp_out="$(mktemp)"
  tmp_err="$(mktemp)"
  vram_file="$(mktemp)"
  echo "0 0 0" > "$vram_file"

  if (( sample_nv == 1 && HAS_NVIDIA == 1 )); then
    (
      pm=0; pt=0; pp=0
      while true; do
        line="$(nvidia-smi --query-gpu=memory.used,temperature.gpu,power.draw --format=csv,noheader,nounits 2>/dev/null | head -n1 || true)"
        if [[ -n "$line" ]]; then
          IFS=',' read -r m t p <<< "$line"
          m="${m// /}"; m="${m%%.*}"
          t="${t// /}"; t="${t%%.*}"
          p="${p// /}"; p="${p%%.*}"
          [[ "$m" =~ ^[0-9]+$ ]] && (( m > pm )) && pm=$m
          [[ "$t" =~ ^[0-9]+$ ]] && (( t > pt )) && pt=$t
          [[ "$p" =~ ^[0-9]+$ ]] && (( p > pp )) && pp=$p
          echo "$pm $pt $pp" > "$vram_file"
        fi
        sleep 0.2
      done
    ) &
    mon_pid=$!
  fi

  local err_fifo
  err_fifo="$(mktemp -u)"
  mkfifo "$err_fifo"
  (
    while IFS= read -r l; do
      printf '%s\n' "$l" >> "$tmp_err"
      if [[ "$l" =~ ^\[(bench|diag|gate0|vram|backend|check) ]]; then
        printf "    %b%s%b\n" "$C_CYAN" "$l" "$C_RESET"
      fi
    done < "$err_fifo"
  ) &
  local err_pid=$!

  "$@" >"$tmp_out" 2>"$err_fifo"
  LAST_RC=$?
  wait "$err_pid" 2>/dev/null || true
  rm -f "$err_fifo"

  if [[ -n "$mon_pid" ]]; then
    kill "$mon_pid" 2>/dev/null || true
    wait "$mon_pid" 2>/dev/null || true
  fi

  LAST_OUT="$(cat "$tmp_out")"
  LAST_ERR="$(cat "$tmp_err")"
  read -r LAST_PEAK_MEM LAST_PEAK_TEMP LAST_PEAK_PWR < "$vram_file" || true
  rm -f "$tmp_out" "$tmp_err" "$vram_file"

  [[ -n "$LAST_ERR" ]] && log_report "$LAST_ERR"
  [[ -n "$LAST_OUT" ]] && log_report "$LAST_OUT"
  return 0
}

json_field() {
  local json="$1" expr="$2"
  if command -v python3 >/dev/null 2>&1; then
    python3 -c "import json, sys; d=json.loads(sys.stdin.read()); print(${expr})" <<< "$json" 2>/dev/null || true
  fi
}

for idx in "${!PHASES[@]}"; do
  pid="${PHASES[$idx]}"
  pest="${PHASE_EST[$idx]}"
  pdesc="${PHASE_DESC[$idx]}"
  pnum=$((idx + 1))
  elapsed=$(( $(date +%s) - START_TS ))

  say "$C_GRAY" "----------------------------------------------------------------------"
  say "$C_CYAN" "[Phase ${pnum}/${#PHASES[@]}] ${pdesc}"
  say "$C_GRAY" "  Elapsed: $(fmt_dur "$elapsed") | Est. remaining: ~$(fmt_dur "$REM_EST")"
  pstart="$(date +%s)"

  case "$pid" in
    cuda_check)
      run_phase_cmd 0 "$CLIENT_CUDA" check --device cuda
      if (( LAST_RC == 0 )); then
        SUM_GPU="$(json_field "$LAST_OUT" "d['capabilities']['device_name']" || echo "$SUM_GPU")"
        SUM_PREC="$(json_field "$LAST_OUT" "d['capabilities']['active_precision']" || echo "-")"
        det_v="$(json_field "$LAST_OUT" "f\"{d.get('detected_vram_gb')} GiB (budget {d.get('resolved_vram_budget_gb')} GiB)\"" || echo "$SUM_VRAM")"
        [[ -n "$det_v" ]] && SUM_VRAM="$det_v"
        say "$C_GREEN" "  [OK] ${SUM_GPU} | Precision: ${SUM_PREC} | VRAM: ${SUM_VRAM}"
      else
        say "$C_RED" "  [ERROR] CUDA check failed (exit code ${LAST_RC})"
        explain_failure "$LAST_RC" "${LAST_OUT} ${LAST_ERR}" "CUDA Check"
      fi
      ;;
    cuda_diag)
      run_phase_cmd 0 env CROWDGPT_ATTN=auto "$BENCH_CUDA" diag --device cuda:0 --dtype auto
      if (( LAST_RC == 0 )); then
        SUM_DIAG="PASS (0 errors)"
        cdline="$(printf '%s\n' "$LAST_ERR" | grep -m1 '\[diag:cudnn9-gqa\]' || true)"
        [[ -n "$cdline" ]] && SUM_CUDNN_GQA="$cdline"
        say "$C_GREEN" "  [OK] cg-bench diag passed."
        [[ -n "$cdline" ]] && say "$C_GREEN" "  ${cdline}"
      else
        SUM_DIAG="FAIL (exit code ${LAST_RC})"
        say "$C_RED" "  [ERROR] cg-bench diag failed (exit code ${LAST_RC})"
        explain_failure "$LAST_RC" "${LAST_OUT} ${LAST_ERR}" "cg-bench diag"
      fi
      ;;
    cuda_auto)
      if [[ -n "$BENCH_CUDA" ]]; then
        run_phase_cmd 1 env CROWDGPT_ATTN=auto "$BENCH_CUDA" bench --preset "$PRESET" --device cuda:0 --dtype auto --batch "$MAIN_B" --seq-len "$MAIN_T" --steps "$STEPS" --warmup "$WARMUP"
      else
        run_phase_cmd 1 env CROWDGPT_ATTN=auto "$CLIENT_CUDA" bench --preset "$PRESET" --device cuda --dtype auto --batch "$MAIN_B" --seq-len "$MAIN_T" --duration-secs "$DUR"
      fi
      if (( LAST_RC == 0 )); then
        tps="$(json_field "$LAST_OUT" "d.get('tok_s') or d.get('calibrated_tok_s')" || true)"
        SUM_CUDA_AUTO="$tps"
        (( LAST_PEAK_MEM > SUM_PEAK_VRAM )) && SUM_PEAK_VRAM=$LAST_PEAK_MEM
        say "$C_GREEN" "  [RESULT] CUDA Auto/cuDNN: ${tps} tok/s | Peak VRAM: ${LAST_PEAK_MEM} MiB | Max Temp: ${LAST_PEAK_TEMP} C | Max Power: ${LAST_PEAK_PWR} W"
      else
        say "$C_RED" "  [ERROR] CUDA Auto benchmark failed (exit code ${LAST_RC})"
        explain_failure "$LAST_RC" "${LAST_OUT} ${LAST_ERR}" "CUDA Auto Benchmark"
      fi
      ;;
    cuda_cubecl)
      if [[ -n "$BENCH_CUDA" ]]; then
        run_phase_cmd 1 env CROWDGPT_ATTN=cubecl "$BENCH_CUDA" bench --preset "$PRESET" --device cuda:0 --dtype auto --batch "$MAIN_B" --seq-len "$MAIN_T" --steps "$STEPS" --warmup "$WARMUP"
      else
        run_phase_cmd 1 env CROWDGPT_ATTN=cubecl "$CLIENT_CUDA" bench --preset "$PRESET" --device cuda --dtype auto --batch "$MAIN_B" --seq-len "$MAIN_T" --duration-secs "$DUR"
      fi
      if (( LAST_RC == 0 )); then
        tps="$(json_field "$LAST_OUT" "d.get('tok_s') or d.get('calibrated_tok_s')" || true)"
        SUM_CUDA_CUBECL="$tps"
        say "$C_GREEN" "  [RESULT] CUDA CubeCL-Attn: ${tps} tok/s"
      else
        say "$C_RED" "  [ERROR] CUDA CubeCL comparison failed (exit code ${LAST_RC})"
        explain_failure "$LAST_RC" "${LAST_OUT} ${LAST_ERR}" "CUDA CubeCL"
      fi
      ;;
    cuda_peak)
      run_phase_cmd 1 env CROWDGPT_ATTN=auto "$BENCH_CUDA" bench --preset "$PRESET" --device cuda:0 --dtype auto --batch "$PEAK_B" --seq-len "$PEAK_T" --steps "$STEPS" --warmup "$WARMUP" --include-optim
      if (( LAST_RC == 0 )); then
        tps="$(json_field "$LAST_OUT" "d.get('tok_s')" || true)"
        opt_ms="$(json_field "$LAST_OUT" "round(((d.get('warm_optimizer_step') or d.get('optimizer_step') or {}).get('host_optim_ms', 0) or 0) + ((d.get('warm_optimizer_step') or d.get('optimizer_step') or {}).get('weight_sync_ms', 0) or 0), 1)" || echo "0")"
        SUM_CUDA_PEAK="$tps"
        (( LAST_PEAK_MEM > SUM_PEAK_VRAM )) && SUM_PEAK_VRAM=$LAST_PEAK_MEM
        say "$C_GREEN" "  [RESULT] Peak (B=${PEAK_B} T=${PEAK_T}): ${tps} tok/s | Warm AdamW: ${opt_ms} ms | Peak VRAM: ${LAST_PEAK_MEM} MiB"
      else
        say "$C_YELLOW" "  [NOTE] Peak batch (B=${PEAK_B} T=${PEAK_T}) did not fit (exit code ${LAST_RC})."
        explain_failure "$LAST_RC" "${LAST_OUT} ${LAST_ERR}" "CUDA Peak"
      fi
      ;;
    cuda_peak_4k)
      run_phase_cmd 1 env CROWDGPT_ATTN=auto "$BENCH_CUDA" bench --preset "$PRESET" --device cuda:0 --dtype auto --batch 8 --seq-len 512 --steps "$STEPS" --warmup "$WARMUP"
      if (( LAST_RC == 0 )); then
        tps="$(json_field "$LAST_OUT" "d.get('tok_s')" || true)"
        SUM_CUDA_PEAK_4K="$tps"
        (( LAST_PEAK_MEM > SUM_PEAK_VRAM )) && SUM_PEAK_VRAM=$LAST_PEAK_MEM
        say "$C_GREEN" "  [RESULT] Peak 4K (B=8 T=512): ${tps} tok/s | Peak VRAM: ${LAST_PEAK_MEM} MiB | Max Temp: ${LAST_PEAK_TEMP} C | Max Power: ${LAST_PEAK_PWR} W"
      else
        say "$C_YELLOW" "  [NOTE] 4K Peak batch (B=8 T=512) did not fit (exit code ${LAST_RC})."
        explain_failure "$LAST_RC" "${LAST_OUT} ${LAST_ERR}" "CUDA Peak 4K"
      fi
      ;;
    vulkan_check)
      run_phase_cmd 0 "$CLIENT_VULKAN" check --device auto
      if (( LAST_RC == 0 )); then
        SUM_VULKAN_BACKEND="$(json_field "$LAST_OUT" "f\"{d['capabilities']['backend']} ({d['capabilities']['active_precision']})\"" || echo "vulkan")"
        if (( HAS_NVIDIA == 0 )); then
          SUM_GPU="$(json_field "$LAST_OUT" "d['capabilities']['device_name']" || echo "$SUM_GPU")"
          SUM_PREC="$(json_field "$LAST_OUT" "d['capabilities']['active_precision']" || echo "-")"
          SUM_VRAM="$(json_field "$LAST_OUT" "f\"{d.get('detected_vram_gb')} GiB (budget {d.get('resolved_vram_budget_gb')} GiB)\"" || echo "-")"
        fi
        say "$C_GREEN" "  [OK] Vulkan check passed: ${SUM_VULKAN_BACKEND}"
      else
        say "$C_RED" "  [ERROR] Vulkan check failed (exit code ${LAST_RC})"
        explain_failure "$LAST_RC" "${LAST_OUT} ${LAST_ERR}" "Vulkan Check"
      fi
      ;;
    vulkan_diag)
      run_phase_cmd 0 "$BENCH_VULKAN" diag --device auto --dtype auto
      if (( LAST_RC == 0 )); then
        SUM_DIAG="PASS (Vulkan, 0 errors)"
        say "$C_GREEN" "  [OK] cg-bench diag (Vulkan) passed."
      else
        SUM_DIAG="FAIL (exit code ${LAST_RC})"
        say "$C_RED" "  [ERROR] cg-bench diag (Vulkan) failed (exit code ${LAST_RC})"
        explain_failure "$LAST_RC" "${LAST_OUT} ${LAST_ERR}" "Vulkan Diag"
      fi
      ;;
    vulkan_bench)
      vk_preset="$PRESET"
      vk_b=$(( MAIN_B > 2 ? 2 : MAIN_B ))
      vk_t=$(( MAIN_T > 512 ? 512 : MAIN_T ))
      run_phase_cmd 1 "$CLIENT_VULKAN" bench --preset "$vk_preset" --device auto --dtype auto --batch "$vk_b" --seq-len "$vk_t" --duration-secs "$DUR"
      if (( LAST_RC == 0 )); then
        tps="$(json_field "$LAST_OUT" "d.get('calibrated_tok_s')" || true)"
        SUM_VULKAN="$tps"
        say "$C_GREEN" "  [RESULT] Vulkan (${vk_preset}, B=${vk_b} T=${vk_t}): ${tps} tok/s"
      else
        say "$C_RED" "  [ERROR] Vulkan benchmark failed (exit code ${LAST_RC})"
        explain_failure "$LAST_RC" "${LAST_OUT} ${LAST_ERR}" "Vulkan Bench"
      fi
      ;;
  esac

  pdur=$(( $(date +%s) - pstart ))
  (( REM_EST = REM_EST > pest ? REM_EST - pest : 0 ))
  say "$C_GRAY" "  Phase completed in $(fmt_dur "$pdur")."
done

TOTAL_SEC=$(( $(date +%s) - START_TS ))
say "$C_RESET" ""
say "$C_CYAN" "======================================================================"
say "$C_CYAN" "  SUMMARY - CrowdGPT v2 Benchmark Results"
say "$C_CYAN" "======================================================================"
say "$C_RESET" "  GPU                 : ${SUM_GPU}"
say "$C_RESET" "  VRAM                : ${SUM_VRAM}"
say "$C_RESET" "  Active Precision    : ${SUM_PREC}"
say "$C_RESET" "  Kernel Diag (diag)  : ${SUM_DIAG}"
[[ "$SUM_CUDNN_GQA" != "-" ]] && say "$C_GREEN" "  cuDNN 9 GQA Check   : ${SUM_CUDNN_GQA}"
[[ -n "$SUM_CUDA_AUTO" ]]     && say "$C_GREEN" "  CUDA Auto/cuDNN     : ${SUM_CUDA_AUTO} tok/s (B=${MAIN_B}, T=${MAIN_T})"
[[ -n "$SUM_CUDA_CUBECL" ]]   && say "$C_GREEN" "  CUDA CubeCL-Attn    : ${SUM_CUDA_CUBECL} tok/s (B=${MAIN_B}, T=${MAIN_T})"
[[ -n "$SUM_CUDA_PEAK" ]]     && say "$C_GREEN" "  CUDA Peak + AdamW   : ${SUM_CUDA_PEAK} tok/s (B=${PEAK_B}, T=${PEAK_T})"
[[ -n "$SUM_CUDA_PEAK_4K" ]]  && say "$C_GREEN" "  CUDA Peak 4K        : ${SUM_CUDA_PEAK_4K} tok/s (B=8, T=512)"
(( SUM_PEAK_VRAM > 0 ))       && say "$C_RESET" "  Measured Peak VRAM  : ${SUM_PEAK_VRAM} MiB"
[[ -n "$SUM_VULKAN" ]]        && say "$C_GREEN" "  Vulkan              : ${SUM_VULKAN} tok/s (${SUM_VULKAN_BACKEND})"
say "$C_GRAY"  "  Total Duration      : $(fmt_dur "$TOTAL_SEC")"
say "$C_CYAN" "======================================================================"
echo ""
printf "%bDONE! Report saved to:%b\n" "$C_GREEN" "$C_RESET"
echo "  ${REPORT_PATH}"
printf "%bPlease send back just this single file: 'rtx_benchmark_report.txt'.%b\n" "$C_CYAN" "$C_RESET"
