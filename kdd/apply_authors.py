#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Fill the single-blind author block of ke03_kdd.tex from a small JSON file.

Usage:
    python apply_authors.py authors.json
    python apply_authors.py authors.json --tex ke03_kdd.tex

`authors.json` is a list of objects (or {"authors": [...]}) with keys:

    name         required, English name as it should appear
    institution  required, full English institution name
    department   optional
    city         required
    country      required
    email        optional
    orcid        optional, 0000-0000-0000-0000
    corresponding optional, true/false

The script rewrites only the block between the SINGLE-BLIND marker and
\\renewcommand{\\shortauthors}, keeps a one-time backup ke03_kdd.tex.bak,
and prints the next commands (compile + check_submission).
"""

import argparse
import json
import os
import re
import sys

MARKER = "% ---- SINGLE-BLIND: real names required. Fill before abstract deadline. ----"
PLACEHOLDERS = {"first author", "second author", "institution", "city", "country",
                "author@example.org"}


def fail(msg):
    print(f"[authors] ERROR: {msg}", file=sys.stderr)
    sys.exit(1)


def latex_escape(s):
    # minimal escaping for the characters that matter in author fields
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"),
                 ("$", r"\$"), ("#", r"\#"), ("_", r"\_"), ("{", r"\{"),
                 ("}", r"\}")]:
        s = s.replace(a, b)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("authors_json")
    ap.add_argument("--tex", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                  "ke03_kdd.tex"))
    args = ap.parse_args()

    with open(args.authors_json, encoding="utf-8-sig") as f:
        data = json.load(f)
    authors = data.get("authors", data) if isinstance(data, dict) else data
    if not isinstance(authors, list) or not authors:
        fail("JSON must contain a non-empty list of authors")

    blocks = []
    last_names = []
    for i, a in enumerate(authors, 1):
        for key in ("name", "institution", "city", "country"):
            v = str(a.get(key, "")).strip()
            if not v or v.lower() in PLACEHOLDERS:
                fail(f"author #{i}: field '{key}' is missing or still a placeholder")
        name = a["name"].strip()
        last_names.append(name.split()[-1])
        block = [f"\\author{{{latex_escape(name)}}}",
                 "\\affiliation{%",
                 f"  \\institution{{{latex_escape(a['institution'].strip())}}}"]
        if a.get("department"):
            block.append(f"  \\department{{{latex_escape(a['department'].strip())}}}")
        block.append(f"  \\city{{{latex_escape(a['city'].strip())}}}")
        block.append(f"  \\country{{{latex_escape(a['country'].strip())}}}}}")
        if a.get("email"):
            block.append(f"\\email{{{a['email'].strip()}}}")
        if a.get("orcid"):
            block.append(f"\\orcid{{{a['orcid'].strip()}}}")
        if a.get("corresponding"):
            block.append("\\authornote{Corresponding author.}")
        blocks.append("\n".join(block))

    if len(last_names) == 1:
        short = last_names[0]
    elif len(last_names) == 2:
        short = f"{last_names[0]} and {last_names[1]}"
    else:
        short = f"{last_names[0]} et al."

    new_block = (MARKER + "\n" + "\n\n".join(blocks)
                 + "\n\n\\renewcommand{\\shortauthors}{" + latex_escape(short) + "}\n")

    tex = open(args.tex, encoding="utf-8").read()
    start = tex.find(MARKER)
    if start < 0:
        fail("SINGLE-BLIND marker not found in tex")
    m = re.search(r"\\renewcommand\{\\shortauthors\}\{[^}]*\}", tex[start:])
    if not m:
        fail("\\renewcommand{\\shortauthors} not found after the marker")
    end = start + m.end()
    if not os.path.exists(args.tex + ".bak"):
        with open(args.tex + ".bak", "w", encoding="utf-8") as f:
            f.write(tex)
    tex = tex[:start] + new_block.rstrip("\n") + tex[end:]
    with open(args.tex, "w", encoding="utf-8") as f:
        f.write(tex)

    print(f"[authors] wrote {len(authors)} author(s), shortauthors='{short}' -> {args.tex}")
    if not re.search(r"(University|Institute|College|Laborator|Ltd|Inc|GmbH)",
                     " ".join(str(a["institution"]) for a in authors), re.I):
        print("[authors] WARNING: no institution matches the compliance regex "
              "(University|Institute|College|Laborator|Ltd|Inc|GmbH); "
              "check_submission.py will still fail.")
    print("[authors] next: recompile ke03_kdd.tex, copy to KE03_DNB_2027_draft.pdf, "
          "then run check_submission.py")


if __name__ == "__main__":
    main()
