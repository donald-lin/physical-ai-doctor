"""The Python ML stack: torch, torchvision, numpy, OpenCV, ONNX Runtime and pip-installed CUDA wheels.

These are the conflicts that break physical-AI robots most often, because the usual
`pip install` instructions are written for x86 desktops, not for a Jetson's JetPack libraries.
"""
from __future__ import annotations

from typing import Dict, List

from ..core import Context, Status, check, result
from ..knowledge import OPENCV_WHEELS, SHADOWING_WHEELS, TORCH_INDEX, torchvision_for, vtuple
from .platform import platform_facts


def packages(ctx: Context) -> Dict[str, List[dict]]:
    p = ctx.probe("packages") or {}
    return p.get("packages") or {}


def torch_index(ctx: Context) -> str:
    jp = str(platform_facts(ctx).get("jetpack") or "")
    return TORCH_INDEX.get(jp[:1], "https://pypi.jetson-ai-lab.io")


def gpu_expected(ctx: Context) -> bool:
    f = platform_facts(ctx)
    return bool(f["is_jetson"] or f["has_nvidia_smi"])


@check("PY001", "PyTorch has CUDA", "python")
def torch_cuda(ctx: Context):
    pk = packages(ctx)
    if "torch" not in pk:
        return result("PY001", Status.SKIP, "torch not installed in %s" % ctx.python)
    t = ctx.probe("torch") or {}
    err = t.get("import_error") or t.get("_error")
    if err:
        if "libcudss" in err:
            return result("PY001", Status.FAIL, "torch fails to import: libcudss.so.0 missing", details=[err[:300]],
                          fix=["pip install nvidia-cudss-cu12",
                               "pip uninstall -y nvidia-cublas-cu12 nvidia-cuda-nvrtc-cu12 cuda-toolkit   # keep only cudss; see PY003",
                               "export LD_LIBRARY_PATH=$(python3 -c 'import site;print(site.getusersitepackages())')/nvidia/cu12/lib:$LD_LIBRARY_PATH"])
        if "numpy" in err.lower() and ("1.x" in err or "2.x" in err or "_ARRAY_API" in err):
            return result("PY001", Status.FAIL, "torch fails to import: NumPy ABI mismatch", details=[err[:300]],
                          fix=["pip install 'numpy<2'   # wheels built against NumPy 1.x cannot load under NumPy 2"])
        return result("PY001", Status.FAIL, "torch fails to import", details=[err[:400]])
    v, cu = t.get("version"), t.get("cuda_build")
    if not cu:
        if not gpu_expected(ctx):
            return result("PY001", Status.INFO, "torch %s (CPU build; no NVIDIA GPU detected)" % v)
        return result("PY001", Status.FAIL, "torch %s is a CPU-only build" % v,
                      details=["`pip install torch` on aarch64 pulls the CPU wheel from PyPI; it never uses the Jetson GPU."],
                      fix=["pip uninstall -y torch torchvision",
                           "pip install torch torchvision --index-url %s" % torch_index(ctx)])
    if not t.get("cuda_available"):
        return result("PY001", Status.FAIL, "torch %s (CUDA %s) cannot see the GPU" % (v, cu),
                      details=["Usually a CUDA build made for another JetPack / driver, or running inside a container without the NVIDIA runtime."],
                      fix=["pip install torch torchvision --index-url %s   # wheel built for this JetPack" % torch_index(ctx),
                           "docker run --runtime nvidia ...   # if inside a container"])
    f = platform_facts(ctx)
    if f.get("cuda") and vtuple(cu)[:1] != vtuple(str(f["cuda"]))[:1]:
        return result("PY001", Status.WARN, "torch built for CUDA %s, system CUDA is %s" % (cu, f["cuda"]),
                      fix=["pip install torch torchvision --index-url %s" % torch_index(ctx)])
    return result("PY001", Status.OK, "torch %s · CUDA %s · %s" % (v, cu, t.get("device", "GPU")))


@check("PY002", "cuBLAS works (GPU matmul)", "python")
def cublas(ctx: Context):
    t = ctx.probe("torch") or {}
    if not t.get("cuda_available"):
        return None
    if t.get("matmul_ok"):
        return result("PY002", Status.OK, "64×64 matmul on the GPU returned the right answer")
    err = t.get("matmul_error", "")
    if "CUBLAS_STATUS_ALLOC_FAILED" in err or "CUBLAS" in err:
        return result("PY002", Status.FAIL, "cuBLAS fails: %s" % err.split(":", 1)[-1].strip()[:120],
                      details=["Typical cause on Jetson: a pip-installed CUDA library (often pulled in by nvidia-cudss-cu12) "
                               "shadows the JetPack cuBLAS."],
                      fix=["pip uninstall -y nvidia-cublas-cu12 nvidia-cuda-nvrtc-cu12 cuda-toolkit"])
    return result("PY002", Status.FAIL, "GPU matmul failed", details=[err[:300]])


@check("PY003", "No pip CUDA wheels shadowing JetPack", "python")
def shadowing(ctx: Context):
    if not platform_facts(ctx)["is_jetson"]:
        return None
    pk = packages(ctx)
    bad = ["%s %s" % (n, pk[n][0]["version"]) for n in SHADOWING_WHEELS if n in pk]
    if not bad:
        return result("PY003", Status.OK, "no pip CUDA runtime wheels installed")
    return result("PY003", Status.WARN, "pip CUDA wheels present: " + ", ".join(bad),
                  details=["These wheels bundle desktop CUDA libraries. On a Jetson they can load instead of the JetPack ones "
                           "and fail with errors such as CUBLAS_STATUS_ALLOC_FAILED."],
                  fix=["pip uninstall -y " + " ".join(b.split()[0] for b in bad)])


@check("PY004", "torchvision matches torch", "python")
def torchvision(ctx: Context):
    pk = packages(ctx)
    if "torchvision" not in pk or "torch" not in pk:
        return None
    tv = ctx.probe("torchvision") or {}
    err = tv.get("import_error") or tv.get("_error")
    tver, vver = pk["torch"][0]["version"], pk["torchvision"][0]["version"]
    want = torchvision_for(tver)
    if err:
        return result("PY004", Status.FAIL, "torchvision %s fails to import with torch %s" % (vver, tver), details=[err[:300]],
                      fix=["pip install torchvision==%s.* --index-url %s" % (want, torch_index(ctx))] if want else [])
    if want and vtuple(vver)[:2] != vtuple(want)[:2]:
        return result("PY004", Status.FAIL, "torchvision %s does not pair with torch %s (needs %s.x)" % (vver, tver, want),
                      fix=["pip install torchvision==%s.* --index-url %s" % (want, torch_index(ctx))])
    if tv.get("cuda_ops_ok") is False:
        return result("PY004", Status.FAIL, "torchvision %s CUDA ops fail (NMS on GPU)" % vver,
                      details=[tv.get("cuda_ops_error", "")[:300], "A PyPI torchvision on top of a Jetson torch has no CUDA kernels."],
                      fix=["pip install torchvision==%s.* --index-url %s" % (want or vver, torch_index(ctx))])
    return result("PY004", Status.OK, "torch %s + torchvision %s" % (tver, vver))


@check("PY005", "NumPy and compiled modules agree", "python")
def numpy_abi(ctx: Context):
    pk = packages(ctx)
    if "numpy" not in pk:
        return None
    n = ctx.probe("numpy_cv2") or {}
    nv = n.get("numpy") or pk["numpy"][0]["version"]
    msg = (n.get("cv2_error") or "") + (n.get("cv2_stderr") or "")
    if "NumPy 1.x" in msg or "_ARRAY_API" in msg or "numpy.core.multiarray failed" in msg:
        return result("PY005", Status.FAIL, "NumPy %s breaks modules compiled against NumPy 1.x" % nv, details=[msg[:300]],
                      fix=["pip install 'numpy<2'"])
    if vtuple(nv)[:1] >= (2,) and platform_facts(ctx)["is_jetson"]:
        return result("PY005", Status.WARN, "NumPy %s on a Jetson" % nv,
                      details=["JetPack's OpenCV and TensorRT Python bindings are built against NumPy 1.x; several robotics "
                               "packages still pin numpy<2."],
                      fix=["pip install 'numpy<2'   # if any import shows a NumPy ABI error"])
    return result("PY005", Status.OK, "NumPy %s" % nv)


@check("PY006", "One OpenCV, with the backends you need", "python")
def opencv(ctx: Context):
    pk = packages(ctx)
    wheels = ["%s %s" % (w, pk[w][0]["version"]) for w in OPENCV_WHEELS if w in pk]
    n = ctx.probe("numpy_cv2") or {}
    if "cv2" not in n and not wheels:
        return None
    details = []
    if n.get("cv2"):
        details.append("cv2 %s from %s" % (n["cv2"], n.get("cv2_file", "?")))
        details.append("CUDA: %s · GStreamer: %s" % (n.get("cv2_cuda") or "NO", n.get("cv2_gstreamer") or "NO"))
    if len(wheels) > 1:
        return result("PY006", Status.FAIL, "several OpenCV wheels installed: " + ", ".join(wheels), details,
                      fix=["pip uninstall -y " + " ".join(w.split()[0] for w in wheels),
                           "pip install <exactly one of them>   # opencv-contrib-python only if you use contrib modules"])
    cv2_file = n.get("cv2_file", "")
    if wheels and cv2_file and "dist-packages/cv2" in cv2_file and "local" not in cv2_file and platform_facts(ctx)["is_jetson"]:
        details.append("A pip OpenCV and the JetPack OpenCV (python3-opencv) are both present; which one loads depends on sys.path.")
        return result("PY006", Status.WARN, "pip OpenCV and system OpenCV both installed", details)
    if n.get("cv2_error"):
        return result("PY006", Status.FAIL, "cv2 fails to import", details=[n["cv2_error"][:300]])
    gst = (n.get("cv2_gstreamer") or "NO").upper().startswith("YES")
    if platform_facts(ctx)["is_jetson"] and not gst:
        details.append("Without GStreamer, CSI cameras (nvarguscamerasrc) and hardware JPEG/H.264 decode are not available to cv2.")
        return result("PY006", Status.INFO, "cv2 %s without GStreamer" % n.get("cv2", "?"), details)
    return result("PY006", Status.OK, "cv2 %s" % n.get("cv2", "?"), details)


@check("PY007", "ONNX Runtime uses the GPU", "python")
def onnxruntime(ctx: Context):
    pk = packages(ctx)
    flavours = [n for n in ("onnxruntime", "onnxruntime-gpu") if n in pk]
    if not flavours:
        return None
    if len(flavours) == 2:
        return result("PY007", Status.FAIL, "onnxruntime and onnxruntime-gpu are both installed",
                      details=["They share the same module name; the CPU one often wins and the GPU providers disappear."],
                      fix=["pip uninstall -y onnxruntime onnxruntime-gpu", "pip install onnxruntime-gpu   # Jetson: use the JetPack wheel from jetson-ai-lab"])
    o = ctx.probe("onnxruntime") or {}
    if o.get("import_error") or o.get("_error"):
        return result("PY007", Status.FAIL, "onnxruntime fails to import", details=[(o.get("import_error") or o.get("_error"))[:300]])
    prov = o.get("providers") or []
    gpu = [p for p in prov if p in ("CUDAExecutionProvider", "TensorrtExecutionProvider")]
    if gpu:
        return result("PY007", Status.OK, "onnxruntime %s · %s" % (o.get("version"), ", ".join(gpu)))
    if not gpu_expected(ctx):
        return result("PY007", Status.INFO, "onnxruntime %s · CPU only (no NVIDIA GPU detected)" % o.get("version"))
    return result("PY007", Status.WARN, "onnxruntime %s runs on the CPU only" % o.get("version"),
                  details=["Models such as InsightFace then run on the CPU: in our robot this cut the frame rate when a person "
                           "was in view. On an Orin Nano, moving face models to CUDA took detection from 216 to 27 ms."],
                  fix=["pip uninstall -y onnxruntime", "pip install onnxruntime-gpu --index-url %s" % torch_index(ctx)])
