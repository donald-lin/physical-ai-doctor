# physical-ai-doctor

**One command that tells you why your robot's AI stack is slow or broken.**

`physical-ai-doctor` is a read-only health check for the computer inside a robot — an NVIDIA Jetson first,
any Linux box with an NVIDIA GPU second. It checks the things that `pip install` instructions written for
desktops quietly break on an edge device: JetPack ↔ CUDA ↔ TensorRT versions, CPU-only PyTorch wheels,
pip CUDA libraries shadowing JetPack, torch / torchvision / NumPy / OpenCV / ONNX Runtime conflicts,
power mode, clock pinning, temperature, OpenMP spin-waiting, cameras, serial devices, ROS 2 and llama.cpp.

Every finding comes with the measured reason it matters and the command that fixes it.
**It never changes your system.**

```text
$ physical-ai-doctor

Platform
  ✔ PLAT001  Board and JetPack: NVIDIA Jetson Orin Nano Developer Kit Super · JetPack 6.2.1 (L4T R36.4.4)
  ✔ PLAT003  CUDA toolkit matches JetPack: CUDA 12.6.68

Power & thermals
  ⚠ PWR001  Power mode: 25W: clocks follow the load, so frame rate can swing
        Measured on an Orin Nano with YOLO (TensorRT) + face recognition: 15 W 16-22 FPS, 25 W 18.6-45.2 FPS, MAXN_SUPER 44-48 FPS.
        fix: sudo nvpmodel -m 2 && sudo jetson_clocks   # MAXN_SUPER

Python ML stack
  ✖ PY001  PyTorch has CUDA: torch 2.11.0 is a CPU-only build
        `pip install torch` on aarch64 pulls the CPU wheel from PyPI; it never uses the Jetson GPU.
        fix: pip install torch torchvision --index-url https://pypi.jetson-ai-lab.io/jp6/cu126
  ⚠ PY003  No pip CUDA wheels shadowing JetPack: pip CUDA wheels present: nvidia-cublas-cu12 12.9.1.4
        fix: pip uninstall -y nvidia-cublas-cu12
  ✖ PY004  torchvision matches torch: torchvision 0.21.0 does not pair with torch 2.11.0 (needs 0.26.x)
  ✖ PY005  NumPy and compiled modules agree: NumPy 2.2.0 breaks modules compiled against NumPy 1.x
        fix: pip install 'numpy<2'
  ✖ PY007  ONNX Runtime uses the GPU: onnxruntime and onnxruntime-gpu are both installed

ROS 2
  ✖ ROS001  ROS 2 distribution matches Ubuntu: ROS 2 jazzy targets Ubuntu noble, this is jammy

5 passed · 3 info · 2 warnings · 7 failed
```

## Install

```bash
pipx install git+https://github.com/donald-lin/physical-ai-doctor
# or, with no install at all:
git clone https://github.com/donald-lin/physical-ai-doctor && cd physical-ai-doctor && PYTHONPATH=src python3 -m physical_ai_doctor
```

Pure Python standard library, no dependencies, Python 3.8+ — so it still runs when the environment it is
diagnosing is broken. Heavy imports (torch, cv2, onnxruntime) run in separate processes, so a segfaulting
wheel cannot take the doctor down with it.

## Usage

```bash
physical-ai-doctor                         # check the machine and the current Python
physical-ai-doctor --python ./venv/bin/python   # inspect another interpreter / virtualenv
physical-ai-doctor --project ~/robot       # also flag .pt models that have no TensorRT engine
physical-ai-doctor --pid $(pgrep -f robot.py)   # find spin-waiting threads in a running process
physical-ai-doctor --markdown | pbcopy     # paste-ready report for a GitHub issue or forum post
physical-ai-doctor --json                  # for scripts and CI
physical-ai-doctor --only python,power     # run some categories or check IDs
```

Exit code: `0` all good, `2` at least one failure, `1` warnings with `--strict`.

## What it checks

| Area | Checks |
|---|---|
| Platform | Jetson model, JetPack / L4T, Ubuntu, CUDA and TensorRT match the JetPack release; Python TensorRT binding matches the system |
| Power & thermals | `nvpmodel` mode (MAXN or not), GPU clock pinned by `jetson_clocks`, hottest thermal zone |
| Python ML stack | CPU-only torch on a GPU machine, `libcudss` import errors, cuBLAS working (real GPU matmul), pip CUDA wheels shadowing JetPack, torch ↔ torchvision pairing and CUDA ops, NumPy 2 ABI breaks, duplicate OpenCV wheels and missing GStreamer, ONNX Runtime CPU-only or double-installed |
| Runtime | OpenMP `OMP_WAIT_POLICY`, spin-waiting threads in a live process (`--pid`), memory and swap, disk space, `.pt` models without TensorRT engines (`--project`) |
| Robot I/O | cameras and their formats (MJPEG decode cost), serial devices, `dialout` membership, stable `/dev/serial/by-id` names |
| System | snap apps on kernels without AppArmor, Wi-Fi power saving, Docker NVIDIA runtime |
| ROS 2 | sourced distribution exists and matches Ubuntu, `ROS_LOCALHOST_ONLY`, RMW and domain |
| Local LLM | llama.cpp built with CUDA |

Full list with IDs: [docs/checks.md](docs/checks.md).

## Why these checks

Every check comes from a failure we hit while building a quadruped rescue robot on a Jetson Orin Nano 8 GB
(YOLO11 fall detection, InsightFace, a 60 GHz heart-rate radar, a 3D LiDAR and an on-device vision-language
model), and each fix was measured on that robot:

| Problem | What we saw | After the fix |
|---|---|---|
| OpenMP workers spin-waiting while inference ran on the GPU | 18 FPS, CPU 97 %, GPU 25 % | 34–40 FPS |
| Default 25 W power mode | 18.6–45.2 FPS, dipping below real time | 44–48 FPS with MAXN_SUPER |
| Detector run as a PyTorch `.pt` | single-digit FPS | 87 FPS as a TensorRT FP16 engine |
| Face models on a CPU-only ONNX Runtime | 216 ms detection per face | 27 ms on CUDA |
| `nvidia-cudss-cu12` pulling in a pip cuBLAS | `CUBLAS_STATUS_ALLOC_FAILED` on every matmul | works after removing the extra wheels |
| Snap Firefox / Chromium on a tegra kernel | `snap-confine is packaged without necessary permissions` | .deb builds |

## Use it from an AI coding agent

`skills/physical-ai-doctor/SKILL.md` is a Claude Code skill: the agent runs the doctor, reads the JSON, explains
the findings and proposes fixes — and asks before running anything that needs `sudo`.

## Contributing

A check is one decorated function that reads through `Context` (files, commands, Python probes), which is what
makes every check testable on any laptop with a fake filesystem. See `src/physical_ai_doctor/checks/` and
`tests/test_checks.py`. Most wanted:

- version tables for more boards (Raspberry Pi 5, Rockchip RK3588, Jetson Thor) and x86 + RTX robot PCs
- Isaac ROS, ZED / RealSense SDK, and CSI camera (`nvarguscamerasrc`) checks
- reports from real machines (`--markdown`) that the current checks get wrong

## License

MIT
