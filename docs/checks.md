# Checks

Every check is read-only. IDs are stable so you can use them with `--only`.

| ID | Area | Check |
|---|---|---|
| `PLAT001` | Platform | Board and JetPack |
| `PLAT002` | Platform | Ubuntu matches JetPack |
| `PLAT003` | Platform | CUDA toolkit matches JetPack |
| `PLAT004` | Platform | TensorRT matches JetPack |
| `PWR001` | Power & thermals | Power mode |
| `PWR002` | Power & thermals | GPU clock pinned (jetson_clocks) |
| `PWR003` | Power & thermals | Temperature |
| `PY001` | Python ML stack | PyTorch has CUDA |
| `PY002` | Python ML stack | cuBLAS works (GPU matmul) |
| `PY003` | Python ML stack | No pip CUDA wheels shadowing JetPack |
| `PY004` | Python ML stack | torchvision matches torch |
| `PY005` | Python ML stack | NumPy and compiled modules agree |
| `PY006` | Python ML stack | One OpenCV, with the backends you need |
| `PY007` | Python ML stack | ONNX Runtime uses the GPU |
| `RT001` | Runtime | OpenMP threads do not spin-wait |
| `RT002` | Runtime | Memory and swap |
| `RT003` | Runtime | Disk space |
| `RT004` | Runtime | Detectors run as TensorRT engines |
| `DEV001` | Robot I/O | Cameras |
| `DEV002` | Robot I/O | Serial devices and permissions |
| `SYS001` | System | Snap apps can start |
| `SYS002` | System | Wi-Fi power saving |
| `SYS003` | System | Docker can use the GPU |
| `ROS001` | ROS 2 | ROS 2 distribution matches Ubuntu |
| `LLM001` | Local LLM | llama.cpp is a CUDA build |

Statuses: ✔ OK · ℹ INFO (worth knowing) · ⚠ WARN (likely costing you performance or reliability) · ✖ FAIL (broken) · – SKIP (could not check).
