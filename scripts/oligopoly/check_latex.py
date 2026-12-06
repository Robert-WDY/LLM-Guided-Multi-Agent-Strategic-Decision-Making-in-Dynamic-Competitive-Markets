"""Validate LaTeX report integrity: undefined \\V{} macros, missing figures, broken refs."""

from __future__ import annotations

import re
import sys
from pathlib import Path


def check_report(report_dir: Path) -> int:
    values_file = report_dir / "generated" / "values.tex"
    defined_v = set(re.findall(r"\\csname v@([^}]+)\\endcsname", values_file.read_text())) if values_file.exists() else set()
    tex_files = [report_dir / "main.tex"] + sorted((report_dir / "sections").glob("*.tex"))

    used_v: list[tuple[str, str]] = []
    labels: set[str] = set()
    refs: list[tuple[str, str]] = []
    figs: list[tuple[str, str]] = []
    errors: list[str] = []

    for f in tex_files:
        if not f.exists():
            continue
        txt = f.read_text()
        # Strip comments
        lines = [re.sub(r"(?<!\\)%.*", "", l) for l in txt.splitlines()]
        clean = "\n".join(lines)
        for m in re.findall(r"\\V\{([^}]+)\}", clean):
            used_v.append((f.name, m))
        for m in re.findall(r"\\label\{([^}]+)\}", clean):
            labels.add(m)
        for m in re.findall(r"\\(?:ref|eqref)\{([^}]+)\}", clean):
            refs.append((f.name, m))
        for m in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", clean):
            figs.append((f.name, m))

    for fname, m in used_v:
        if m not in defined_v:
            errors.append(f"Undefined \\V{{{m}}} in {fname}")
    for fname, r in refs:
        if r not in labels:
            errors.append(f"Unresolved \\ref{{{r}}} in {fname}")
    for fname, fig in figs:
        candidates = [report_dir / fig, report_dir / f"{fig}.pdf", report_dir / f"{fig}.png"]
        if not any(c.exists() for c in candidates):
            errors.append(f"Missing figure {fig} referenced in {fname}")

    if errors:
        for e in errors:
            print("ERROR:", e)
        return 1
    print(f"OK {report_dir}: {len(used_v)} \\V macros, {len(refs)} refs, {len(figs)} figures verified.")
    return 0


if __name__ == "__main__":
    rc = 0
    for arg in sys.argv[1:]:
        rc |= check_report(Path(arg))
    sys.exit(rc)
