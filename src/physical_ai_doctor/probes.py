"""Small programs run inside the *target* Python interpreter. Each prints exactly one JSON line.

They run in separate processes on purpose: importing torch or cv2 on a broken install can hang,
segfault, or abort, and that must not take the doctor down with it.
"""

_HEAD = "import json, sys\nout = {}\n"
_TAIL = "\nprint(json.dumps(out))\n"

PACKAGES = _HEAD + r'''
try:
    from importlib import metadata as md
except ImportError:  # Python < 3.8
    import importlib_metadata as md
pk = {}
for d in md.distributions():
    name = (d.metadata.get("Name") or "").lower().replace("_", "-")
    if not name:
        continue
    loc = ""
    try:
        loc = str(d.locate_file(""))
    except Exception:
        pass
    pk.setdefault(name, []).append({"version": d.version, "location": loc})
out["packages"] = pk
out["python"] = sys.version.split()[0]
out["executable"] = sys.executable
import site
out["user_site"] = site.getusersitepackages() if hasattr(site, "getusersitepackages") else ""
''' + _TAIL

TORCH = _HEAD + r'''
try:
    import torch
    out["version"] = torch.__version__
    out["cuda_build"] = torch.version.cuda
    out["cuda_available"] = bool(torch.cuda.is_available())
    try:
        out["cudnn"] = torch.backends.cudnn.version()
    except Exception:
        out["cudnn"] = None
    if out["cuda_available"]:
        out["device"] = torch.cuda.get_device_name(0)
        try:
            a = torch.ones(64, 64, device="cuda")
            b = (a @ a).sum().item()
            out["matmul_ok"] = abs(b - 64 * 64 * 64) < 1
        except Exception as e:
            out["matmul_ok"] = False
            out["matmul_error"] = "%s: %s" % (type(e).__name__, str(e)[:400])
except Exception as e:
    out["import_error"] = "%s: %s" % (type(e).__name__, str(e)[:600])
''' + _TAIL

TORCHVISION = _HEAD + r'''
try:
    import torch, torchvision
    out["version"] = torchvision.__version__
    out["torch"] = torch.__version__
    if torch.cuda.is_available():
        try:
            from torchvision.ops import nms
            boxes = torch.tensor([[0, 0, 10, 10], [1, 1, 11, 11]], dtype=torch.float32, device="cuda")
            scores = torch.tensor([0.9, 0.8], device="cuda")
            nms(boxes, scores, 0.5)
            out["cuda_ops_ok"] = True
        except Exception as e:
            out["cuda_ops_ok"] = False
            out["cuda_ops_error"] = "%s: %s" % (type(e).__name__, str(e)[:400])
except Exception as e:
    out["import_error"] = "%s: %s" % (type(e).__name__, str(e)[:600])
''' + _TAIL

NUMPY_CV2 = _HEAD + r'''
try:
    import numpy
    out["numpy"] = numpy.__version__
except Exception as e:
    out["numpy_error"] = "%s: %s" % (type(e).__name__, str(e)[:400])
import io, contextlib
buf = io.StringIO()
try:
    with contextlib.redirect_stderr(buf):
        import cv2
    out["cv2"] = cv2.__version__
    out["cv2_file"] = getattr(cv2, "__file__", "")
    info = cv2.getBuildInformation()
    def flag(key):
        for line in info.splitlines():
            if line.strip().startswith(key):
                return line.split(":", 1)[1].strip()
        return None
    out["cv2_cuda"] = flag("NVIDIA CUDA")
    out["cv2_gstreamer"] = flag("GStreamer")
except Exception as e:
    out["cv2_error"] = "%s: %s" % (type(e).__name__, str(e)[:400])
warn = buf.getvalue()
if warn:
    out["cv2_stderr"] = warn[-600:]
''' + _TAIL

ONNXRUNTIME = _HEAD + r'''
try:
    import onnxruntime as ort
    out["version"] = ort.__version__
    out["providers"] = ort.get_available_providers()
except Exception as e:
    out["import_error"] = "%s: %s" % (type(e).__name__, str(e)[:400])
''' + _TAIL

TENSORRT = _HEAD + r'''
try:
    import tensorrt as trt
    out["version"] = trt.__version__
except Exception as e:
    out["import_error"] = "%s: %s" % (type(e).__name__, str(e)[:400])
''' + _TAIL

PROBES = {"packages": PACKAGES, "torch": TORCH, "torchvision": TORCHVISION, "numpy_cv2": NUMPY_CV2,
          "onnxruntime": ONNXRUNTIME, "tensorrt": TENSORRT}
