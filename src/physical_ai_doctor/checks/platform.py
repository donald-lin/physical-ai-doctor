"""Board, JetPack / L4T, Ubuntu, CUDA and TensorRT versions."""
from __future__ import annotations

import json
import re
from typing import Optional

from ..core import Context, Status, check, result
from ..knowledge import JETPACK, UBUNTU_CODENAME, jetpack_for, l4t_key, vtuple


def platform_facts(ctx: Context) -> dict:
    """Detect the board once and cache it in ctx.facts['platform']."""
    if "platform" in ctx.facts:
        return ctx.facts["platform"]  # type: ignore[return-value]
    f: dict = {"is_jetson": False}
    model = ctx.read("/proc/device-tree/model")
    if model:
        f["model"] = model.replace("\x00", "").strip()
    rel = ctx.read("/etc/nv_tegra_release")
    if rel:
        m = re.search(r"#\s*R(\d+)\s*\(release\),\s*REVISION:\s*([\d.]+)", rel)
        if m:
            f["is_jetson"] = True
            f["l4t"] = l4t_key("R" + m.group(1), m.group(2))
            jp = jetpack_for(f["l4t"])
            if jp:
                f["jetpack"], f["expect_ubuntu"], f["expect_cuda"], f["expect_trt"], f["expect_cudnn"] = jp
    if not f["is_jetson"] and f.get("model", "").lower().find("jetson") >= 0:
        f["is_jetson"] = True
    osr = ctx.read("/etc/os-release") or ""
    for line in osr.splitlines():
        if line.startswith("VERSION_ID="):
            f["ubuntu"] = line.split("=", 1)[1].strip('"')
        if line.startswith("VERSION_CODENAME="):
            f["codename"] = line.split("=", 1)[1].strip('"')
        if line.startswith("ID="):
            f["os_id"] = line.split("=", 1)[1].strip('"')
    f["has_nvidia_smi"] = bool(ctx.which("nvidia-smi"))
    ctx.facts["platform"] = f
    return f


def system_cuda(ctx: Context) -> Optional[str]:
    raw = ctx.read("/usr/local/cuda/version.json")
    if raw:
        try:
            return json.loads(raw)["cuda"]["version"]
        except (ValueError, KeyError):
            pass
    txt = ctx.read("/usr/local/cuda/version.txt")
    if txt:
        m = re.search(r"([\d.]+)", txt)
        if m:
            return m.group(1)
    p = ctx.cmd(["dpkg-query", "-W", "-f=${Version}\n", "cuda-cudart-*"]) if ctx.which("dpkg-query") else None
    if p and p.rc == 0 and p.out.strip():
        return p.out.split()[0].split("-")[0]
    return None


def system_tensorrt(ctx: Context) -> Optional[str]:
    if not ctx.which("dpkg-query"):
        return None
    for pkg in ("libnvinfer10", "libnvinfer8", "tensorrt"):
        p = ctx.cmd(["dpkg-query", "-W", "-f=${Version}\n", pkg])
        if p.rc == 0 and p.out.strip():
            return p.out.split()[0].split("-")[0]
    return None


def same_minor(a: str, b: str) -> bool:
    return vtuple(a)[:2] == vtuple(b)[:2]


@check("PLAT001", "Board and JetPack", "platform")
def board(ctx: Context):
    f = platform_facts(ctx)
    if not f["is_jetson"]:
        where = f.get("model") or ("NVIDIA GPU host" if f["has_nvidia_smi"] else "not an NVIDIA Jetson")
        return result("PLAT001", Status.INFO, "%s: Jetson-specific checks are skipped" % where)
    jp = f.get("jetpack")
    if not jp:
        return result("PLAT001", Status.WARN, "%s, L4T %s: unknown JetPack release" % (f.get("model", "Jetson"), f.get("l4t")),
                      fix=["Please report this L4T release so it can be added to the version table."])
    return result("PLAT001", Status.OK, "%s · JetPack %s (L4T R%s)" % (f.get("model", "Jetson"), jp, f["l4t"]))


@check("PLAT002", "Ubuntu matches JetPack", "platform")
def ubuntu(ctx: Context):
    f = platform_facts(ctx)
    if not f["is_jetson"] or not f.get("expect_ubuntu"):
        return None
    have = f.get("ubuntu")
    if have == f["expect_ubuntu"]:
        return result("PLAT002", Status.OK, "Ubuntu %s (%s)" % (have, UBUNTU_CODENAME.get(have, "")))
    return result("PLAT002", Status.FAIL, "Ubuntu %s, but JetPack %s ships Ubuntu %s" % (have, f["jetpack"], f["expect_ubuntu"]),
                  details=["A distribution upgrade on a Jetson replaces packages that the NVIDIA BSP depends on."],
                  fix=["Re-flash the matching JetPack with SDK Manager instead of do-release-upgrade."])


@check("PLAT003", "CUDA toolkit matches JetPack", "platform")
def cuda(ctx: Context):
    f = platform_facts(ctx)
    if not f["is_jetson"]:
        return None
    have = system_cuda(ctx)
    want = f.get("expect_cuda")
    if not have:
        return result("PLAT003", Status.WARN, "CUDA toolkit not found in /usr/local/cuda",
                      fix=["sudo apt install nvidia-jetpack   # installs CUDA, cuDNN and TensorRT for this JetPack"])
    if want and not same_minor(have, want):
        return result("PLAT003", Status.FAIL, "CUDA %s, but JetPack %s expects CUDA %s" % (have, f["jetpack"], want),
                      details=["A CUDA toolkit from another JetPack or from x86 instructions does not match this BSP's driver."],
                      fix=["sudo apt install --reinstall nvidia-jetpack"])
    f["cuda"] = have
    return result("PLAT003", Status.OK, "CUDA %s" % have)


@check("PLAT004", "TensorRT matches JetPack", "platform")
def tensorrt(ctx: Context):
    f = platform_facts(ctx)
    if not f["is_jetson"]:
        return None
    have = system_tensorrt(ctx)
    want = f.get("expect_trt")
    py = ctx.probe("tensorrt") or {}
    pyv = py.get("version")
    details = []
    if pyv:
        details.append("Python binding: tensorrt %s" % pyv)
    if not have and not pyv:
        return result("PLAT004", Status.WARN, "TensorRT not found",
                      fix=["sudo apt install nvidia-jetpack"])
    status, summary = Status.OK, "TensorRT %s" % (have or pyv)
    if want and have and not same_minor(have, want):
        status, summary = Status.FAIL, "TensorRT %s, but JetPack %s ships %s" % (have, f["jetpack"], want)
    if have and pyv and not same_minor(have, pyv):
        status = Status.FAIL
        summary = "Python tensorrt %s does not match the system TensorRT %s" % (pyv, have)
        return result("PLAT004", status, summary, details,
                      fix=["pip uninstall tensorrt tensorrt_lean tensorrt_dispatch   # use the JetPack python3-libnvinfer instead",
                           "sudo apt install python3-libnvinfer"])
    details.append("Engines (.engine / .plan) are tied to this TensorRT version and this GPU; rebuild them after any upgrade.")
    return result("PLAT004", status, summary, details)
