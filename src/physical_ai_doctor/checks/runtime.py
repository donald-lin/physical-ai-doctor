"""Runtime settings that quietly cost frame rate: OpenMP spin-waiting, memory, swap, disk, models."""
from __future__ import annotations

import os

from ..core import Context, Status, check, result
from .platform import platform_facts
from .python_stack import packages

CLK_TCK = 100  # Linux USER_HZ on Jetson / x86 kernels


def _uptime(ctx: Context):
    u = ctx.read("/proc/uptime")
    return float(u.split()[0]) if u else None


def spinning_threads(ctx: Context, pid: int):
    """Threads whose CPU time is >= 80% of their lifetime: they are busy-looping, not working."""
    up = _uptime(ctx)
    hits = []
    for task in ctx.glob("/proc/%d/task/*" % pid):
        stat = ctx.read(task + "/stat")
        if not stat or up is None:
            continue
        rest = stat.rsplit(")", 1)[-1].split()
        try:
            utime, stime, start = int(rest[11]), int(rest[12]), int(rest[19])
        except (IndexError, ValueError):
            continue
        alive = up - start / CLK_TCK
        if alive < 10:
            continue
        busy = (utime + stime) / CLK_TCK / alive
        if busy >= 0.8:
            comm = (ctx.read(task + "/comm") or "?").strip()
            hits.append("tid %s (%s): %.0f%% of its lifetime on a CPU" % (os.path.basename(task), comm, busy * 100))
    return hits


@check("RT001", "OpenMP threads do not spin-wait", "runtime")
def openmp(ctx: Context):
    pk = packages(ctx)
    uses_omp = any(n in pk for n in ("torch", "onnxruntime", "onnxruntime-gpu", "ultralytics", "insightface"))
    policy = ctx.env.get("OMP_WAIT_POLICY", "")
    threads = ctx.env.get("OMP_NUM_THREADS", "")
    details = ["PyTorch and ONNX Runtime start OpenMP workers that busy-wait between jobs by default. When inference runs on "
               "the GPU they burn CPU for nothing and starve the main loop: on an Orin Nano this held a robot at 18 FPS; "
               "OMP_WAIT_POLICY=PASSIVE with 2 threads brought it to 34-40 FPS."]
    fix = ["export OMP_WAIT_POLICY=PASSIVE", "export OMP_NUM_THREADS=2   # set both before starting the robot program"]
    if ctx.pid:
        hits = spinning_threads(ctx, ctx.pid)
        if hits:
            return result("RT001", Status.WARN, "%d thread(s) in PID %d look like spin-waiting" % (len(hits), ctx.pid), hits + details, fix)
        return result("RT001", Status.OK, "no spinning threads in PID %d" % ctx.pid)
    if not uses_omp:
        return None
    if policy.upper() == "PASSIVE":
        return result("RT001", Status.OK, "OMP_WAIT_POLICY=PASSIVE%s" % (", OMP_NUM_THREADS=%s" % threads if threads else ""))
    return result("RT001", Status.INFO, "OMP_WAIT_POLICY is %s in this shell" % (policy or "unset (ACTIVE spin by default)"),
                  details + ["Run with --pid <your robot process> to see whether its threads are actually spinning."], fix)


@check("RT002", "Memory and swap", "runtime")
def memory(ctx: Context):
    mi = ctx.read("/proc/meminfo")
    if not mi:
        return None
    vals = {}
    for line in mi.splitlines():
        k, _, rest = line.partition(":")
        if rest.strip():
            vals[k] = int(rest.split()[0]) // 1024  # MiB
    total, avail, swap = vals.get("MemTotal", 0), vals.get("MemAvailable", 0), vals.get("SwapTotal", 0)
    summary = "RAM %.1f GB (%.1f GB free), swap %.1f GB" % (total / 1024, avail / 1024, swap / 1024)
    if platform_facts(ctx)["is_jetson"] and total < 9000 and swap < 4000:
        return result("RT002", Status.INFO, summary,
                      details=["On 8 GB boards CPU and GPU share this memory; building TensorRT engines or loading a "
                               "vision-language model next to YOLO can run out without swap."],
                      fix=["sudo fallocate -l 8G /swapfile && sudo chmod 600 /swapfile && sudo mkswap /swapfile && sudo swapon /swapfile"])
    if avail and avail < 512:
        return result("RT002", Status.WARN, summary + " — almost no memory free")
    return result("RT002", Status.OK, summary)


@check("RT003", "Disk space", "runtime")
def disk(ctx: Context):
    if ctx.root not in ("", "/"):
        return None
    try:
        st = os.statvfs("/")
    except (AttributeError, OSError):
        return None
    free = st.f_bavail * st.f_frsize / 1e9
    if free < 1:
        return result("RT003", Status.FAIL, "%.1f GB free on /" % free, fix=["Model downloads, pip and TensorRT builds fail on a full disk."])
    if free < 5:
        return result("RT003", Status.WARN, "%.1f GB free on /" % free, details=["A vision-language model and its TensorRT engines easily need 5-10 GB."])
    return result("RT003", Status.OK, "%.0f GB free on /" % free)


@check("RT004", "Detectors run as TensorRT engines", "runtime")
def engines(ctx: Context):
    if not ctx.project:
        return None
    pts, engs = [], set()
    for dirpath, _, files in os.walk(ctx.project):
        if any(part.startswith(".") or part in ("node_modules", "venv", ".venv") for part in dirpath.split(os.sep)):
            continue
        for f in files:
            stem, ext = os.path.splitext(f)
            if ext == ".pt":
                pts.append(os.path.join(dirpath, f))
            elif ext in (".engine", ".plan"):
                engs.add(os.path.join(dirpath, stem))
    missing = [p for p in pts if os.path.splitext(p)[0] not in engs]
    if not pts:
        return result("RT004", Status.SKIP, "no .pt models under %s" % ctx.project)
    if missing and platform_facts(ctx)["is_jetson"]:
        return result("RT004", Status.INFO, "%d PyTorch model(s) without a TensorRT engine" % len(missing),
                      details=[os.path.relpath(m, ctx.project) for m in missing[:8]] +
                              ["The same YOLO model ran at single-digit FPS as .pt and 87 FPS as a TensorRT FP16 engine on an Orin Nano."],
                      fix=["yolo export model=<model.pt> format=engine device=0 half=True imgsz=640   # Ultralytics models"])
    return result("RT004", Status.OK, "%d model(s), all with engines" % len(pts))
