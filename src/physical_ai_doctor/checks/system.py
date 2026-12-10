"""OS-level pitfalls: snap apps without AppArmor, Wi-Fi power saving, Docker NVIDIA runtime, ROS 2, llama.cpp."""
from __future__ import annotations

import os
import re

from ..core import Context, Status, check, result
from ..knowledge import ROS_UBUNTU
from .platform import platform_facts


@check("SYS001", "Snap apps can start", "system")
def snaps(ctx: Context):
    if not platform_facts(ctx)["is_jetson"] or not ctx.which("snap"):
        return None
    if ctx.exists("/sys/module/apparmor/parameters/enabled"):
        return result("SYS001", Status.OK, "AppArmor present; snap confinement works")
    p = ctx.cmd(["snap", "list"])
    apps = [ln.split()[0] for ln in p.out.splitlines()[1:] if ln.split() and ln.split()[0] in ("firefox", "chromium", "code", "thunderbird")]
    if not apps:
        return result("SYS001", Status.INFO, "kernel has no AppArmor; snap apps will not start")
    return result("SYS001", Status.FAIL, "snap apps installed but this kernel has no AppArmor: " + ", ".join(apps),
                  details=["Jetson tegra kernels are built without AppArmor, so snap-confine refuses to run any snap "
                           "('snap-confine is packaged without necessary permissions')."],
                  fix=["sudo snap remove " + " ".join(apps),
                       "Firefox: install the .deb from Mozilla's APT repository (packages.mozilla.org)."])


@check("SYS002", "Wi-Fi power saving", "system")
def wifi_power(ctx: Context):
    if not platform_facts(ctx)["is_jetson"] or not ctx.which("iw"):
        return None
    ifaces = [os.path.basename(p) for p in ctx.glob("/sys/class/net/*") if ctx.exists(p + "/wireless")]
    on = []
    for i in ifaces:
        p = ctx.cmd(["iw", "dev", i, "get", "power_save"])
        if "on" in p.out.lower().split(":")[-1]:
            on.append(i)
    if not ifaces:
        return None
    if on:
        return result("SYS002", Status.WARN, "power saving is on for " + ", ".join(on),
                      details=["Wi-Fi power saving adds latency spikes to teleoperation and video streams."],
                      fix=["sudo iw dev %s set power_save off   # make it permanent in NetworkManager: wifi.powersave = 2" % on[0]])
    return result("SYS002", Status.OK, "power saving off on " + ", ".join(ifaces))


@check("SYS003", "Docker can use the GPU", "system")
def docker(ctx: Context):
    if not ctx.which("docker") or not platform_facts(ctx)["is_jetson"]:
        return None
    p = ctx.cmd(["docker", "info", "--format", "{{json .Runtimes}}"])
    if p.rc != 0:
        return result("SYS003", Status.INFO, "docker installed but `docker info` failed (permission?)", details=[p.err.strip()[:200]],
                      fix=["sudo usermod -aG docker $USER   # then log out and back in"])
    if "nvidia" in p.out:
        return result("SYS003", Status.OK, "NVIDIA container runtime available")
    return result("SYS003", Status.WARN, "NVIDIA container runtime missing",
                  details=["Containers will not see the GPU, so torch.cuda.is_available() is False inside them."],
                  fix=["sudo apt install nvidia-container-toolkit && sudo systemctl restart docker"])


@check("ROS001", "ROS 2 distribution matches Ubuntu", "ros")
def ros(ctx: Context):
    installed = [os.path.basename(p) for p in ctx.glob("/opt/ros/*")]
    distro = ctx.env.get("ROS_DISTRO", "")
    if not installed and not distro:
        return None
    f = platform_facts(ctx)
    details = ["installed: " + (", ".join(installed) or "none")]
    if distro and distro not in installed:
        return result("ROS001", Status.FAIL, "ROS_DISTRO=%s but /opt/ros/%s is missing" % (distro, distro), details,
                      fix=["source /opt/ros/<installed distro>/setup.bash   # check ~/.bashrc for a stale line"])
    d = distro or (installed[0] if len(installed) == 1 else "")
    want = ROS_UBUNTU.get(d)
    if want and f.get("codename") and want != f["codename"]:
        return result("ROS001", Status.FAIL, "ROS 2 %s targets Ubuntu %s, this is %s" % (d, want, f["codename"]), details,
                      fix=["Use the ROS 2 distribution built for this Ubuntu, or run ROS in a container."])
    if len(installed) > 1:
        details.append("Several distributions installed: source exactly one per shell.")
    rmw = ctx.env.get("RMW_IMPLEMENTATION")
    if rmw:
        details.append("RMW_IMPLEMENTATION=%s" % rmw)
    if ctx.env.get("ROS_LOCALHOST_ONLY") == "1":
        return result("ROS001", Status.WARN, "ROS 2 %s with ROS_LOCALHOST_ONLY=1" % d, details + [
            "Topics will not reach other machines (robot base, LiDAR computer, operator laptop)."], fix=["unset ROS_LOCALHOST_ONLY"])
    if not distro:
        return result("ROS001", Status.INFO, "ROS 2 %s installed but not sourced in this shell" % d, details,
                      fix=["source /opt/ros/%s/setup.bash" % d])
    return result("ROS001", Status.OK, "ROS 2 %s%s" % (d, (" · domain %s" % ctx.env["ROS_DOMAIN_ID"]) if ctx.env.get("ROS_DOMAIN_ID") else ""), details)


def _find_llama(ctx: Context):
    for name in ("llama-server", "llama-cli"):
        w = ctx.which(name)
        if w:
            return w
    home = ctx.env.get("HOME", "")
    for cand in ("llama.cpp/build/bin/llama-server", "edge_llm/llama.cpp/build/bin/llama-server"):
        p = os.path.join(home, cand)
        if home and os.path.exists(p):
            return p
    return None


@check("LLM001", "llama.cpp is a CUDA build", "llm")
def llama(ctx: Context):
    if ctx.root not in ("", "/"):
        return None
    exe = _find_llama(ctx)
    if not exe:
        return None
    libs = ""
    if ctx.which("ldd"):
        libs = ctx.cmd(["ldd", exe]).out
        libdir = os.path.dirname(exe)
        for so in ("libggml-cuda.so", "libggml.so"):
            if os.path.exists(os.path.join(libdir, so)):
                libs += ctx.cmd(["ldd", os.path.join(libdir, so)]).out + so
    if re.search(r"libcudart|libcublas|libggml-cuda", libs):
        return result("LLM001", Status.OK, "%s links CUDA" % exe)
    if not platform_facts(ctx)["is_jetson"] and not platform_facts(ctx)["has_nvidia_smi"]:
        return result("LLM001", Status.INFO, "%s (no NVIDIA GPU here)" % exe)
    return result("LLM001", Status.WARN, "%s looks like a CPU-only build" % exe,
                  fix=["cmake -B build -DGGML_CUDA=ON && cmake --build build -j --config Release"])
