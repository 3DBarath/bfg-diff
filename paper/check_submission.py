#!/usr/bin/env python3
"""Static linter & cross-checker for paper/main.tex, fig_arch_bfork.tex, and references.bib."""

from __future__ import annotations

import re
import sys
from pathlib import Path


def check_balanced_braces(text: str, name: str) -> list[str]:
    errs = []
    depth = 0
    for i, ch in enumerate(text):
        if ch == "{" and (i == 0 or text[i - 1] != "\\"):
            depth += 1
        elif ch == "}" and (i == 0 or text[i - 1] != "\\"):
            depth -= 1
            if depth < 0:
                errs.append(f"{name}: unmatched closing brace at index {i}")
                break
    if depth != 0:
        errs.append(f"{name}: unclosed braces (depth={depth})")
    return errs


def main() -> None:
    paper_dir = Path(__file__).resolve().parent
    main_tex = (paper_dir / "main.tex").read_text()
    arch_tex = (paper_dir / "figures" / "fig_arch_bfork.tex").read_text()
    bib_text = (paper_dir / "references.bib").read_text()

    errors: list[str] = []
    errors.extend(check_balanced_braces(main_tex, "main.tex"))
    errors.extend(check_balanced_braces(arch_tex, "fig_arch_bfork.tex"))

    # Check \begin{...} / \end{...}
    begins = re.findall(r"\\begin\{([^}]+)\}", main_tex)
    ends = re.findall(r"\\end\{([^}]+)\}", main_tex)
    if len(begins) != len(ends):
        errors.append(f"main.tex: mismatched \\begin ({len(begins)}) vs \\end ({len(ends)})")

    # Check \cite{...} keys in references.bib
    bib_keys = set(re.findall(r"@\w+\{([^,]+),", bib_text))
    for cite_grp in re.findall(r"\\cite\{([^}]+)\}", main_tex):
        for k in cite_grp.split(","):
            k = k.strip()
            if k and k not in bib_keys:
                errors.append(f"main.tex: missing bib key '{k}'")

    # Check \ref{...} / \cref{...} against \label{...}
    labels = set(re.findall(r"\\label\{([^}]+)\}", main_tex))
    for ref_grp in re.findall(r"\\(?:c|C)?ref\{([^}]+)\}", main_tex):
        for r in ref_grp.split(","):
            r = r.strip()
            if r and r not in labels:
                errors.append(f"main.tex: missing label '{r}'")

    # Abstract length < 1920
    m_abs = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", main_tex, re.S)
    if not m_abs:
        errors.append("main.tex: missing abstract")
    else:
        abs_len = len(m_abs.group(1).strip())
        print(f"[check_submission] abstract_chars={abs_len} (limit < 1920)")
        if abs_len >= 1920:
            errors.append(f"main.tex: abstract too long ({abs_len} >= 1920)")

    # Check zero TBD/TODO in active text when \withscalingfalse
    if "\\withscalingfalse" in main_tex:
        active = re.sub(r"\\ifwithscaling.*?\\fi", "", main_tex, flags=re.S)
        active = re.sub(r"\\newcommand\{\\tbd\}.*?\n", "", active)
        for tok in ("TODO", "TBD", "\\tbd"):
            if tok in active:
                errors.append(f"main.tex: found '{tok}' in active text with \\withscalingfalse")

    # Check anonymous mode safety: no identifying strings outside \ifanonymous ... \else ... \fi
    stripped = re.sub(r"\\ifanonymous.*?\\fi", "", main_tex, flags=re.S)
    for ident in ("Barath", "Benjamin", "Dhinesh", "Sathish", "3DBarath", "gces.net.in", "0009-0008-8195-539X"):
        if ident in stripped:
            errors.append(f"main.tex: identifying string '{ident}' found outside \\ifanonymous block")

    if errors:
        for e in errors:
            print(f"[ERROR] {e}", file=sys.stderr)
        sys.exit(1)

    print("[check_submission] PASS: all checks passed (0 errors).")


if __name__ == "__main__":
    main()
