"""Checks against two simulated Jetson Orin Nano machines (JetPack 6.2.1).

`healthy` mirrors a working robot computer; `broken` carries the problems this tool exists to catch.
Nothing here touches the real machine: files live under tmp_path and command / probe output is canned.
"""
import os

import pytest

from physical_ai_doctor.core import Context, Proc, Status, run_all
from physical_ai_doctor.knowledge import jetpack_for, l4t_key, torchvision_for

NVPMODEL_CONF = """
< POWER_MODEL ID=0 NAME=15W >
< POWER_MODEL ID=1 NAME=25W >
< POWER_MODEL ID=2 NAME=MAXN_SUPER >
"""


def make_root(tmp_path, *, temp_mc=52000, gpu_min=306000000, gpu_max=1020000000):
    files = {
        "etc/nv_tegra_release": "# R36 (release), REVISION: 4.4, GCID: 41062509, BOARD: generic, EABI: aarch64, DATE: Mon Jun 16 16:07:13 UTC 2025\n",
        "etc/os-release": 'ID=ubuntu\nVERSION_ID="22.04"\nVERSION_CODENAME=jammy\n',
        "proc/device-tree/model": "NVIDIA Jetson Orin Nano Engineering Reference Developer Kit Super\x00",
        "usr/local/cuda/version.json": '{"cuda": {"name": "CUDA SDK", "version": "12.6.68"}}',
        "etc/nvpmodel.conf": NVPMODEL_CONF,
        "usr/sbin/nvpmodel": "", "usr/bin/dpkg-query": "",
        "sys/class/devfreq/17000000.gpu/min_freq": str(gpu_min), "sys/class/devfreq/17000000.gpu/max_freq": str(gpu_max),
        "sys/class/devfreq/17000000.gpu/cur_freq": str(gpu_min),
        "sys/class/thermal/thermal_zone0/temp": str(temp_mc), "sys/class/thermal/thermal_zone0/type": "gpu-thermal",
        "proc/meminfo": "MemTotal: 7802104 kB\nMemAvailable: 4100000 kB\nSwapTotal: 3900000 kB\n",
        "dev/video0": "", "opt/ros/humble/setup.bash": "",
    }
    for rel, content in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
    return str(tmp_path)


def runner_for(power_mode="MAXN_SUPER"):
    canned = {
        ("nvpmodel", "-q"): Proc(0, "NV Power Mode: %s\n2\n" % power_mode, ""),
        ("dpkg-query", "-W", "-f=${Version}\n", "libnvinfer10"): Proc(0, "10.3.0.30-1+cuda12.5\n", ""),
    }
    return lambda args, timeout: canned.get(tuple(args), Proc(1, "", "not canned"))


def pkgs(**versions):
    return {"packages": {k.replace("_", "-"): [{"version": v, "location": "/usr/local/lib/python3.10/dist-packages"}]
                         for k, v in versions.items()}}


HEALTHY = {
    "packages": pkgs(torch="2.11.0", torchvision="0.26.0", numpy="1.26.4", onnxruntime_gpu="1.23.0",
                     opencv_python="4.13.0.92", ultralytics="8.4.78", nvidia_cudss_cu12="0.8.0.10"),
    "torch": {"version": "2.11.0", "cuda_build": "12.6", "cuda_available": True, "device": "Orin", "matmul_ok": True},
    "torchvision": {"version": "0.26.0", "torch": "2.11.0", "cuda_ops_ok": True},
    "numpy_cv2": {"numpy": "1.26.4", "cv2": "4.13.0", "cv2_file": "/home/u/.local/lib/python3.10/site-packages/cv2/__init__.py",
                  "cv2_cuda": "NO", "cv2_gstreamer": "YES (1.20.3)"},
    "onnxruntime": {"version": "1.23.0", "providers": ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]},
    "tensorrt": {"version": "10.3.0"},
}

BROKEN = {
    "packages": pkgs(torch="2.11.0", torchvision="0.21.0", numpy="2.2.0", onnxruntime="1.23.0", onnxruntime_gpu="1.23.0",
                     opencv_python="4.13.0.92", opencv_contrib_python="4.13.0.92", nvidia_cublas_cu12="12.9.1.4"),
    "torch": {"version": "2.11.0", "cuda_build": None, "cuda_available": False},
    "torchvision": {"version": "0.21.0", "torch": "2.11.0"},
    "numpy_cv2": {"numpy": "2.2.0", "cv2_error": "ImportError: A module that was compiled using NumPy 1.x cannot be run in NumPy 2.2.0"},
    "onnxruntime": {"version": "1.23.0", "providers": ["CPUExecutionProvider"]},
    "tensorrt": {"version": "10.3.0"},
}


def statuses(ctx):
    return {r.id: r.status for r in run_all(ctx)}


@pytest.fixture
def healthy(tmp_path):
    env = {"PATH": "/usr/bin", "OMP_WAIT_POLICY": "PASSIVE", "OMP_NUM_THREADS": "2", "ROS_DISTRO": "humble"}
    return Context(root=make_root(tmp_path, gpu_min=1020000000), env=env, runner=runner_for(), probe_results=HEALTHY)


@pytest.fixture
def broken(tmp_path):
    env = {"PATH": "/usr/bin", "ROS_DISTRO": "jazzy"}
    root = make_root(tmp_path, temp_mc=96500)
    (tmp_path / "opt/ros/jazzy").mkdir(parents=True)
    return Context(root=root, env=env, runner=runner_for("25W"), probe_results=BROKEN)


def test_healthy_jetson_passes(healthy):
    s = statuses(healthy)
    for cid in ("PLAT001", "PLAT002", "PLAT003", "PLAT004", "PWR001", "PWR002", "PWR003", "PY001", "PY002", "PY003",
                "PY004", "PY005", "PY006", "PY007", "RT001", "ROS001"):
        assert s[cid] == Status.OK, (cid, s[cid])
    assert healthy.facts["platform"]["jetpack"] == "6.2.1"


def test_broken_jetson_is_caught(broken):
    s = statuses(broken)
    assert s["PWR001"] == Status.WARN        # 25 W mode
    assert s["PWR003"] == Status.FAIL        # 96.5 °C
    assert s["PY001"] == Status.FAIL         # CPU-only torch on a Jetson
    assert s["PY003"] == Status.WARN         # pip cuBLAS shadows JetPack
    assert s["PY004"] == Status.FAIL         # torchvision 0.21 with torch 2.11
    assert s["PY005"] == Status.FAIL         # NumPy 2 ABI error
    assert s["PY006"] == Status.FAIL         # two OpenCV wheels
    assert s["PY007"] == Status.FAIL         # onnxruntime + onnxruntime-gpu
    assert s["ROS001"] == Status.FAIL        # jazzy on jammy


def test_fix_hints_point_to_jetson_wheels(broken):
    r = {x.id: x for x in run_all(broken)}
    assert any("jetson-ai-lab" in f for f in r["PY001"].fix)
    assert any("nvpmodel -m 2" in f for f in r["PWR001"].fix)
    assert any("nvidia-cublas-cu12" in f for f in r["PY003"].fix)


def test_cublas_alloc_failure(tmp_path):
    probes = dict(HEALTHY)
    probes["torch"] = {"version": "2.11.0", "cuda_build": "12.6", "cuda_available": True, "matmul_ok": False,
                       "matmul_error": "RuntimeError: CUDA error: CUBLAS_STATUS_ALLOC_FAILED when calling `cublasCreate(handle)`"}
    ctx = Context(root=make_root(tmp_path), env={"PATH": "/usr/bin"}, runner=runner_for(), probe_results=probes)
    r = {x.id: x for x in run_all(ctx)}["PY002"]
    assert r.status == Status.FAIL and "nvidia-cublas-cu12" in r.fix[0]


def test_non_jetson_skips_jetson_checks(tmp_path):
    (tmp_path / "etc").mkdir()
    (tmp_path / "etc/os-release").write_text('ID=ubuntu\nVERSION_ID="24.04"\n')
    ctx = Context(root=str(tmp_path), env={"PATH": "/usr/bin"}, runner=runner_for(), probe_results={"packages": {"packages": {}}})
    s = statuses(ctx)
    assert s["PLAT001"] == Status.INFO
    assert "PWR001" not in s and "PY003" not in s


def test_spinning_thread_detection(tmp_path):
    root = make_root(tmp_path)
    (tmp_path / "proc/uptime").write_text("1000.0 0.0\n")
    def task(tid, comm, utime, stime, start):
        d = tmp_path / ("proc/4242/task/%d" % tid)
        d.mkdir(parents=True)
        fields = ["S"] + ["0"] * 10 + [str(utime), str(stime)] + ["0"] * 6 + [str(start)]
        (d / "stat").write_text("%d (%s) %s\n" % (tid, comm, " ".join(fields)))
        (d / "comm").write_text(comm)
    task(4242, "python3", 30000, 2000, 50000)   # main thread: 320 s CPU over 500 s
    task(4250, "python3", 45000, 500, 50000)    # OpenMP worker: 455 s CPU over 500 s -> spinning
    ctx = Context(root=root, env={"PATH": "/usr/bin"}, runner=runner_for(), probe_results=HEALTHY, pid=4242)
    r = {x.id: x for x in run_all(ctx)}["RT001"]
    assert r.status == Status.WARN and "4250" in r.details[0]


def test_version_helpers():
    assert l4t_key("R36", "4.4") == "36.4.4"
    assert l4t_key("R36", "4") == "36.4.0"
    assert jetpack_for("36.4.4")[0] == "6.2.1"
    assert jetpack_for("36.4.9")[0].startswith("unknown")
    assert torchvision_for("2.11.0") == "0.26"
    assert torchvision_for("2.5.1+cu124") == "0.20"
