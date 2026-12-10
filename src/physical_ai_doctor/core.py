"""Core types: results, the check registry, and the Context every check reads the machine through.

Everything that touches the machine goes through Context, so tests can point it at a fake
filesystem root and canned command output. The tool is read-only: no check changes the system.
"""
from __future__ import annotations

import enum
import glob as _glob
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple


class Status(enum.IntEnum):
    SKIP = 0
    OK = 1
    INFO = 2
    WARN = 3
    FAIL = 4


@dataclass
class Result:
    id: str
    title: str
    status: Status
    summary: str
    details: List[str] = field(default_factory=list)
    fix: List[str] = field(default_factory=list)
    category: str = ""

    def to_dict(self) -> dict:
        return {"id": self.id, "title": self.title, "status": self.status.name, "category": self.category,
                "summary": self.summary, "details": self.details, "fix": self.fix}


@dataclass
class Proc:
    rc: int
    out: str
    err: str


Runner = Callable[[Sequence[str], float], Proc]


def default_runner(args: Sequence[str], timeout: float) -> Proc:
    try:
        p = subprocess.run(list(args), capture_output=True, text=True, timeout=timeout)
        return Proc(p.returncode, p.stdout, p.stderr)
    except FileNotFoundError:
        return Proc(127, "", "not found: %s" % args[0])
    except subprocess.TimeoutExpired:
        return Proc(124, "", "timed out after %.0f s" % timeout)
    except OSError as e:  # permission denied and similar
        return Proc(126, "", str(e))


class Context:
    """Read-only view of the machine being checked."""

    def __init__(self, root: str = "/", env: Optional[Dict[str, str]] = None, runner: Runner = default_runner,
                 python: Optional[str] = None, project: Optional[str] = None, pid: Optional[int] = None,
                 probe_results: Optional[Dict[str, Optional[dict]]] = None):
        self.root = root
        self.env = dict(os.environ if env is None else env)
        self.runner = runner
        self.python = python or sys.executable
        self.project = project
        self.pid = pid
        self._probe_cache: Dict[str, Optional[dict]] = dict(probe_results or {})
        self._cmd_cache: Dict[Tuple[str, ...], Proc] = {}
        self.facts: Dict[str, object] = {}

    # ── files
    def path(self, p: str) -> str:
        return os.path.join(self.root, p.lstrip("/")) if self.root not in ("", "/") else p

    def read(self, p: str) -> Optional[str]:
        try:
            with open(self.path(p), "r", encoding="utf-8", errors="replace") as f:
                return f.read()
        except OSError:
            return None

    def exists(self, p: str) -> bool:
        return os.path.exists(self.path(p))

    def glob(self, pattern: str) -> List[str]:
        hits = sorted(_glob.glob(self.path(pattern)))
        if self.root in ("", "/"):
            return hits
        base = os.path.abspath(self.root)
        return ["/" + os.path.relpath(h, base) for h in hits]

    # ── commands
    def which(self, name: str) -> Optional[str]:
        if self.root not in ("", "/"):
            for d in ("/usr/bin", "/usr/sbin", "/usr/local/bin", "/bin", "/sbin"):
                if self.exists(os.path.join(d, name)):
                    return os.path.join(d, name)
            return None
        return shutil.which(name, path=self.env.get("PATH"))

    def cmd(self, args: Sequence[str], timeout: float = 20) -> Proc:
        key = tuple(args)
        if key not in self._cmd_cache:
            self._cmd_cache[key] = self.runner(args, timeout)
        return self._cmd_cache[key]

    # ── python probes (run in the *target* interpreter, each in its own process so a crash stays contained)
    def probe(self, name: str) -> Optional[dict]:
        if name in self._probe_cache:
            return self._probe_cache[name]
        from .probes import PROBES
        code = PROBES[name]
        p = self.cmd([self.python, "-c", code], timeout=120)
        result: Optional[dict]
        try:
            line = [ln for ln in p.out.splitlines() if ln.startswith("{")][-1]
            result = json.loads(line)
        except (IndexError, ValueError):
            result = {"_error": (p.err or p.out or "no output").strip()[-2000:], "_rc": p.rc}
        self._probe_cache[name] = result
        return result


# ── registry
@dataclass
class CheckSpec:
    id: str
    title: str
    category: str
    func: Callable[[Context], Optional[Result]]


REGISTRY: List[CheckSpec] = []


def check(id: str, title: str, category: str):
    def deco(func):
        REGISTRY.append(CheckSpec(id, title, category, func))
        return func
    return deco


def result(spec_id: str, status: Status, summary: str, details=None, fix=None) -> Result:
    spec = next(s for s in REGISTRY if s.id == spec_id)
    return Result(spec.id, spec.title, status, summary, list(details or []), list(fix or []), spec.category)


def run_all(ctx: Context, only: Optional[Sequence[str]] = None) -> List[Result]:
    from . import checks  # noqa: F401  (registers every check)
    out: List[Result] = []
    for spec in REGISTRY:
        if only and spec.category not in only and spec.id not in only:
            continue
        try:
            r = spec.func(ctx)
        except Exception as e:  # a buggy check must never hide the others
            r = Result(spec.id, spec.title, Status.WARN, "check crashed: %s: %s" % (type(e).__name__, e), category=spec.category)
        if r is not None:
            out.append(r)
    return out
