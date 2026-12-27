========================================================================
  CrowdGPT v2 - RTX / GPU Benchmark Paket (100% Offline)
========================================================================

Danke fuers Testen! Dieser Benchmark prueft die Trainings-Performance
und numerische Korrektheit der neuen Rust-Engine von CrowdGPT v2 auf
deiner Grafikkarte.

DATENSCHUTZ & SICHERHEIT:
- 100 % offline: verbindet sich mit KEINEM Server, laedt KEINE Daten hoch.
- Es werden keine Passwoerter, Hostnamen, IPs oder Benutzernamen geloggt.
- Du kannst die Textdatei `rtx_benchmark_report.txt` vor dem Zurueckschicken
  einfach im Editor oeffnen und komplett pruefen.

STARTEN (Windows):
1. ZIP komplett in einen normalen Ordner entpacken (nicht direkt in der ZIP starten).
2. Doppelklick auf `run_rtx_benchmark.bat`.
3. Warten (ca. 2-4 Minuten; Fortschritt & Restzeit stehen live im Terminal).
4. Die erzeugte Datei `rtx_benchmark_report.txt` zurueckschicken.

STARTEN (Linux):
1. ZIP entpacken und im Terminal in den Ordner wechseln.
2. `chmod +x run_rtx_benchmark.sh && ./run_rtx_benchmark.sh`
3. Warten (ca. 2-4 Minuten) und `rtx_benchmark_report.txt` zurueckschicken.

OPTIONALE PARAMETER:
- Schnelldurchlauf (~1 Min):
    Windows: run_rtx_benchmark.bat -Quick
    Linux:   ./run_rtx_benchmark.sh --quick
- Ohne optionalen cg-bench Kernel-Diagnosetest:
    Windows: run_rtx_benchmark.bat -SkipDiag
    Linux:   ./run_rtx_benchmark.sh --skip-diag
- Nur Vulkan testen (ohne CUDA):
    Windows: run_rtx_benchmark.bat -VulkanOnly
    Linux:   ./run_rtx_benchmark.sh --vulkan-only

HINWEIS FUER NVIDIA RTX-KARTEN (CUDA / cuBLAS / cuDNN 9):
- Das Skript sucht automatisch nach CUDA 12 / cuBLAS / cuDNN 9 auf deinem PC
  (CUDA Toolkit, PyTorch, CrowdGPT v1.7 venv oder ein lokaler Ordner `cuda_libs`).
- Falls CUDA 12 (`nvrtc64_120_0.dll` bzw. `libnvrtc.so.12`) nicht installiert ist,
  erklaert das Skript genau warum und fuehrt automatisch den Vulkan-Benchmark aus.
- Auf RTX 30/40/50-Karten mit installiertem cuDNN 9 testet `cg-bench diag`
  zusaetzlich automatisch die cuDNN-9-FlashAttention-Paritaet und vergleicht
  cuDNN 9 gegen unsere eigene CubeCL-FlashAttention.
