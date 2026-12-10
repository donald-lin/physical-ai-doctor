"""Command-line entry point."""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import List

from . import __version__
from .core import Context, Result, Status, run_all

ICON = {Status.OK: "✔", Status.INFO: "ℹ", Status.WARN: "⚠", Status.FAIL: "✖", Status.SKIP: "–"}
COLOR = {Status.OK: "32", Status.INFO: "36", Status.WARN: "33", Status.FAIL: "31", Status.SKIP: "90"}
CATEGORY = {"platform": "Platform", "power": "Power & thermals", "python": "Python ML stack", "runtime": "Runtime",
            "devices": "Robot I/O", "system": "System", "ros": "ROS 2", "llm": "Local LLM"}


def paint(s: str, code: str, on: bool) -> str:
    return "\033[%sm%s\033[0m" % (code, s) if on else s


def render_text(results: List[Result], color: bool, verbose: bool) -> str:
    lines = []
    last = None
    for r in results:
        if r.category != last:
            lines.append("")
            lines.append(paint(CATEGORY.get(r.category, r.category), "1", color))
            last = r.category
        lines.append("  %s %s  %s" % (paint(ICON[r.status], COLOR[r.status], color), paint(r.id, "90", color), r.title + ": " + r.summary))
        show_more = verbose or r.status >= Status.WARN
        if show_more:
            for d in r.details:
                lines.append("        %s" % d)
        if r.fix and r.status >= Status.INFO and (verbose or r.status >= Status.WARN):
            for fx in r.fix:
                lines.append("        %s %s" % (paint("fix:", "1", color), fx))
    n = {s: sum(1 for r in results if r.status == s) for s in Status}
    lines.append("")
    lines.append("%d passed · %d info · %d warnings · %d failed" % (n[Status.OK], n[Status.INFO], n[Status.WARN], n[Status.FAIL]))
    return "\n".join(lines)


def render_markdown(results: List[Result], facts: dict) -> str:
    out = ["## physical-ai-doctor report", "", "| | Check | Result |", "|---|---|---|"]
    for r in results:
        out.append("| %s | `%s` %s | %s |" % (ICON[r.status], r.id, r.title, r.summary.replace("|", "\\|")))
    problems = [r for r in results if r.status >= Status.WARN]
    if problems:
        out += ["", "### Details"]
        for r in problems:
            out.append("- **%s %s**: %s" % (r.id, r.title, r.summary))
            for d in r.details:
                out.append("  - %s" % d)
            for fx in r.fix:
                out.append("  - fix: `%s`" % fx)
    out += ["", "<sub>physical-ai-doctor %s</sub>" % __version__]
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="physical-ai-doctor",
                                 description="Read-only health check for robot / edge-AI computers: JetPack, CUDA, TensorRT, "
                                             "PyTorch, OpenCV, ONNX Runtime, power mode, cameras, serial devices, ROS 2.")
    ap.add_argument("--python", help="interpreter to inspect (default: the one running this tool), e.g. ./venv/bin/python")
    ap.add_argument("--project", help="robot code folder: also check that .pt models have TensorRT engines")
    ap.add_argument("--pid", type=int, help="running robot process: look for spin-waiting threads")
    ap.add_argument("--only", help="comma-separated categories or check IDs, e.g. python,power or PY002")
    fmt = ap.add_mutually_exclusive_group()
    fmt.add_argument("--json", action="store_true", help="machine-readable output")
    fmt.add_argument("--markdown", action="store_true", help="paste-ready report for a GitHub issue or forum post")
    ap.add_argument("-v", "--verbose", action="store_true", help="show details and hints for passing checks too")
    ap.add_argument("--strict", action="store_true", help="exit 1 on warnings (for CI)")
    ap.add_argument("--no-color", action="store_true")
    ap.add_argument("--version", action="version", version="%(prog)s " + __version__)
    a = ap.parse_args(argv)

    ctx = Context(python=a.python, project=os.path.abspath(a.project) if a.project else None, pid=a.pid)
    only = [x.strip() for x in a.only.split(",")] if a.only else None
    results = run_all(ctx, only)

    if a.json:
        print(json.dumps({"version": __version__, "facts": ctx.facts, "results": [r.to_dict() for r in results]}, indent=2, default=str))
    elif a.markdown:
        print(render_markdown(results, ctx.facts))
    else:
        color = sys.stdout.isatty() and not a.no_color and os.environ.get("NO_COLOR") is None
        print(render_text(results, color, a.verbose))

    worst = max((r.status for r in results), default=Status.OK)
    if worst == Status.FAIL:
        return 2
    if worst == Status.WARN and a.strict:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
