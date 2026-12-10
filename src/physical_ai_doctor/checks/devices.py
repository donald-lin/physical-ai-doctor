"""Robot I/O: cameras, serial devices (motor controllers, radars, LiDARs) and permissions."""
from __future__ import annotations

import grp
import os
import pwd
import re

from ..core import Context, Status, check, result
from .platform import platform_facts


@check("DEV001", "Cameras", "devices")
def cameras(ctx: Context):
    vids = [v for v in ctx.glob("/dev/video*") if re.search(r"/video\d+$", v)]
    if not vids:
        if not platform_facts(ctx)["is_jetson"]:
            return None
        return result("DEV001", Status.WARN, "no /dev/video* devices",
                      details=["A USB camera that vanished from lsusb usually comes back after a reboot (the port is power-cycled); "
                               "if it does not, reseat the cable or use a powered hub."])
    details = []
    if ctx.which("v4l2-ctl"):
        for v in vids[:6]:
            p = ctx.cmd(["v4l2-ctl", "-d", v, "--list-formats-ext"])
            if p.rc != 0:
                continue
            fmts = set(re.findall(r"'(\w+)'", p.out))
            sizes = re.findall(r"Size: Discrete (\d+)x(\d+)", p.out)
            big = max((int(w) * int(h), "%sx%s" % (w, h)) for w, h in sizes)[1] if sizes else "?"
            details.append("%s: %s, up to %s" % (v, "/".join(sorted(fmts)) or "?", big))
        if any("MJPG" in d and ("1920x1080" in d or "3840x2160" in d) for d in details):
            details.append("MJPEG frames are decoded on the CPU: about 40 ms per 1080p frame on an Orin Nano. Capture at 720p "
                           "if the detector resizes to 640 anyway.")
    else:
        details.append("Install v4l-utils for format details: sudo apt install v4l-utils")
    return result("DEV001", Status.OK, "%d video device(s): %s" % (len(vids), ", ".join(os.path.basename(v) for v in vids)), details)


@check("DEV002", "Serial devices and permissions", "devices")
def serial(ctx: Context):
    devs = [d for pat in ("/dev/ttyUSB*", "/dev/ttyACM*") for d in ctx.glob(pat)]
    if not devs:
        return None
    try:
        user = pwd.getpwuid(os.getuid()).pw_name
        groups = {g.gr_name for g in grp.getgrall() if user in g.gr_mem}
        groups.add(grp.getgrgid(os.getgid()).gr_name)
    except (KeyError, OSError):
        user, groups = "?", set()
    by_id = ctx.glob("/dev/serial/by-id/*")
    details = ["%s" % os.path.basename(d) for d in devs]
    if by_id:
        details.append("Stable names: " + ", ".join(os.path.basename(b) for b in by_id[:6]))
    details.append("ttyUSB numbers change with plug order; open devices by /dev/serial/by-id/... in robot code.")
    if ctx.root in ("", "/") and "dialout" not in groups and os.getuid() != 0:
        return result("DEV002", Status.WARN, "%d serial device(s), but %s is not in the dialout group" % (len(devs), user), details,
                      fix=["sudo usermod -aG dialout %s   # then log out and back in" % user])
    return result("DEV002", Status.OK, "%d serial device(s)" % len(devs), details)
