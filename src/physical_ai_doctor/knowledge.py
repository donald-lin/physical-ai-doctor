"""Version facts the checks compare against.

JetPack table source: https://developer.nvidia.com/embedded/jetpack-archive and the per-release pages
(read 2026-12-11). Only values the pages state are filled in; None means "not stated / unknown".
If you find a mistake, please open an issue with a link to NVIDIA's page.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

# L4T release -> (JetPack, Ubuntu, CUDA, TensorRT, cuDNN)
JETPACK: Dict[str, Tuple[str, Optional[str], Optional[str], Optional[str], Optional[str]]] = {
    "35.2.1": ("5.1", None, None, None, None),
    "35.3.1": ("5.1.1", None, None, None, None),
    "35.4.1": ("5.1.2", "20.04", "11.4", "8.5.2", "8.6.0"),
    "35.5.0": ("5.1.3", "20.04", "11.4", "8.5.2", "8.6.0"),
    "35.6.0": ("5.1.4", "20.04", "11.4", "8.5.2", "8.6.0"),
    "35.6.1": ("5.1.5", None, None, None, None),
    "35.6.2": ("5.1.5", None, None, None, None),
    "35.6.4": ("5.1.6", None, None, None, None),
    "35.6.5": ("5.1.7", None, None, None, None),
    "35.7.0": ("5.1.8", None, None, None, None),
    "36.3.0": ("6.0", "22.04", "12.2", "8.6.2", "8.9.4"),
    "36.4.0": ("6.1", "22.04", "12.6", "10.3.0", "9.3.0"),
    "36.4.3": ("6.2", "22.04", "12.6", "10.3.0", "9.3.0"),
    "36.4.4": ("6.2.1", "22.04", "12.6", "10.3.0", "9.3.0"),
    "36.5.0": ("6.2.2", None, None, None, None),
    "36.5.2": ("6.2.3", "22.04", "12.6", "10.3.0", "9.3.0"),
    "38.2.0": ("7.0", "24.04", "13.0", "10.13.2", "9.12.0"),
    "38.2.1": ("7.0", "24.04", "13.0", "10.13.2", "9.12.0"),
    "38.4.0": ("7.1", None, None, None, None),
    "39.2.0": ("7.2", None, None, None, None),
    "39.2.1": ("7.2.1", None, None, None, None),
    "39.2.2": ("7.2.2", "24.04", "13.2", "11.4.1", "9.20.0"),
}

# Where NVIDIA-maintained PyTorch wheels for each JetPack line live (jetson-ai-lab pip index).
TORCH_INDEX = {"6": "https://pypi.jetson-ai-lab.io/jp6/cu126", "5": "https://developer.download.nvidia.com/compute/redist/jp/v512/pytorch/"}

UBUNTU_CODENAME = {"20.04": "focal", "22.04": "jammy", "24.04": "noble"}
ROS_UBUNTU = {"foxy": "focal", "galactic": "focal", "humble": "jammy", "iron": "jammy", "jazzy": "noble", "kilted": "noble", "rolling": None}

# pip wheels that ship their own copy of CUDA libraries. On a Jetson they can shadow the JetPack
# libraries in /usr/local/cuda and break cuBLAS (CUBLAS_STATUS_ALLOC_FAILED) or cuDNN.
SHADOWING_WHEELS = ("nvidia-cublas-cu12", "nvidia-cuda-runtime-cu12", "nvidia-cudnn-cu12", "nvidia-cuda-nvrtc-cu12",
                    "nvidia-cufft-cu12", "nvidia-curand-cu12", "nvidia-cusolver-cu12", "nvidia-cusparse-cu12",
                    "nvidia-nccl-cu12", "nvidia-cublas-cu11", "nvidia-cudnn-cu11", "cuda-toolkit")
OPENCV_WHEELS = ("opencv-python", "opencv-python-headless", "opencv-contrib-python", "opencv-contrib-python-headless")


def l4t_key(release: str, revision: str) -> str:
    """'R36', '4.4' -> '36.4.4'; 'R36', '4' -> '36.4.0'."""
    major = release.lstrip("Rr")
    parts = revision.split(".")
    while len(parts) < 2:
        parts.append("0")
    return "%s.%s.%s" % (major, parts[0], parts[1])


def jetpack_for(l4t: str) -> Optional[Tuple[str, Optional[str], Optional[str], Optional[str], Optional[str]]]:
    if l4t in JETPACK:
        return JETPACK[l4t]
    # same major.minor with an unknown patch: report the family, not exact versions
    mm = ".".join(l4t.split(".")[:2])
    if any(k.startswith(mm + ".") for k in JETPACK):
        return ("unknown (L4T %s family)" % mm, None, None, None, None)
    return None


def torchvision_for(torch_version: str) -> Optional[str]:
    """torch 2.N pairs with torchvision 0.(N+15)."""
    try:
        major, minor = [int(x) for x in torch_version.split("+")[0].split(".")[:2]]
    except ValueError:
        return None
    if major == 2:
        return "0.%d" % (minor + 15)
    if major == 1 and minor >= 10:
        return "0.%d" % (minor + 1)
    return None


def vtuple(v: str) -> Tuple[int, ...]:
    out = []
    for p in v.split("+")[0].split("."):
        num = "".join(ch for ch in p if ch.isdigit())
        if not num:
            break
        out.append(int(num))
    return tuple(out)
