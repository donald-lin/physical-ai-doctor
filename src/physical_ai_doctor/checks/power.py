"""Power mode, clock pinning and temperature."""
from __future__ import annotations

import re

from ..core import Context, Status, check, result
from .platform import platform_facts


def maxn_id(ctx: Context):
    conf = ctx.read("/etc/nvpmodel.conf") or ""
    modes = re.findall(r"<\s*POWER_MODEL\s+ID\s*=\s*(\d+)\s+NAME\s*=\s*([\w\-]+)\s*>", conf)
    for mid, name in modes:
        if name.upper().startswith("MAXN"):
            return mid, name
    return None, None


@check("PWR001", "Power mode", "power")
def power_mode(ctx: Context):
    if not platform_facts(ctx)["is_jetson"]:
        return None
    if not ctx.which("nvpmodel"):
        return result("PWR001", Status.WARN, "nvpmodel not found; cannot read the power mode")
    p = ctx.cmd(["nvpmodel", "-q"])
    m = re.search(r"NV Power Mode:\s*(\S+)", p.out)
    if not m:
        return result("PWR001", Status.WARN, "could not read the power mode", details=[(p.err or p.out).strip()[:200]])
    mode = m.group(1)
    if mode.upper().startswith("MAXN"):
        return result("PWR001", Status.OK, "%s" % mode)
    mid, name = maxn_id(ctx)
    fix = ["sudo nvpmodel -m %s && sudo jetson_clocks   # %s" % (mid, name)] if mid else ["sudo nvpmodel -q --verbose   # list modes, then: sudo nvpmodel -m <MAXN id>"]
    fix.append("To apply at every boot, run the same two commands from a systemd oneshot service.")
    return result("PWR001", Status.WARN, "%s: clocks follow the load, so frame rate can swing" % mode,
                  details=["Measured on an Orin Nano with YOLO (TensorRT) + face recognition: 15 W 16-22 FPS, 25 W 18.6-45.2 FPS, MAXN_SUPER 44-48 FPS."],
                  fix=fix)


@check("PWR002", "GPU clock pinned (jetson_clocks)", "power")
def clocks(ctx: Context):
    if not platform_facts(ctx)["is_jetson"]:
        return None
    devs = [d for d in ctx.glob("/sys/class/devfreq/*") if "gpu" in d.lower() or d.endswith(".gpu") or "17000000" in d or "57000000" in d]
    for d in devs:
        mn, mx, cur = (ctx.read(d + "/min_freq"), ctx.read(d + "/max_freq"), ctx.read(d + "/cur_freq"))
        if mn and mx:
            mn_i, mx_i = int(mn.strip()), int(mx.strip())
            cur_s = " (now %d MHz)" % (int(cur.strip()) // 1_000_000) if cur and cur.strip().isdigit() else ""
            if mn_i == mx_i:
                return result("PWR002", Status.OK, "GPU clock pinned at %d MHz" % (mx_i // 1_000_000))
            return result("PWR002", Status.INFO, "GPU clock scales %d-%d MHz%s" % (mn_i // 1_000_000, mx_i // 1_000_000, cur_s),
                          details=["Dynamic clocks save power but add latency jitter to real-time inference."],
                          fix=["sudo jetson_clocks   # pin CPU, GPU and EMC clocks at the current mode's maximum"])
    return result("PWR002", Status.SKIP, "GPU devfreq node not found")


@check("PWR003", "Temperature", "power")
def thermal(ctx: Context):
    zones = ctx.glob("/sys/class/thermal/thermal_zone*")
    if not zones:
        return None
    hot = []
    peak = (None, -1.0)
    for z in zones:
        t, ty = ctx.read(z + "/temp"), ctx.read(z + "/type")
        if not t or not t.strip().lstrip("-").isdigit():
            continue
        c = int(t.strip()) / 1000.0
        name = (ty or z).strip()
        if c > peak[1]:
            peak = (name, c)
        if c >= 85:
            hot.append("%s %.1f °C" % (name, c))
    if peak[0] is None:
        return None
    if hot:
        return result("PWR003", Status.FAIL if any(float(h.split()[-2]) >= 95 for h in hot) else Status.WARN,
                      "hot: " + ", ".join(hot), details=["Jetson modules throttle near their thermal limit, which looks like a sudden FPS drop."],
                      fix=["Check that the fan spins, the heatsink is seated, and the enclosure lets air through."])
    return result("PWR003", Status.OK, "hottest zone %s %.1f °C" % peak)
