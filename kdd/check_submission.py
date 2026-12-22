#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Pre-submission compliance check for the KDD 2027 D&B submission.

Checks the compiled PDF against the requirements that cause desk rejection,
so that nobody has to remember them on the last night. Exit code 0 = all pass.

Usage:
    python check_submission.py
"""

import argparse
import re
import sys

REQUIRED_SECTIONS = ["Limitations and Ethical Considerations", "Generative AI Usage"]
MAX_CONTENT_PAGES = 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", default="KE03_DNB_2027_draft.pdf")
    args = ap.parse_args()

    import pymupdf
    doc = pymupdf.open(args.pdf)
    pages = [doc[i].get_text() for i in range(doc.page_count)]
    full = "\n".join(pages)

    results = []

    def check(name, ok, detail=""):
        results.append((name, bool(ok), detail))

    # --- page budget ------------------------------------------------------
    ref_page = None
    body_on_ref_page = False
    for i, t in enumerate(pages):
        m = re.search(r"^\s*REFERENCES\s*$", t, re.M)
        if m:
            ref_page = i + 1
            pre = t[:m.start()]
            body_lines = []
            for line in pre.splitlines():
                s = line.strip()
                if not s or s.isdigit():
                    continue
                if "KDD '27" in s or "Observability-Limited Labels for Binding Kinetics" in s:
                    continue
                body_lines.append(s)
            body_on_ref_page = len(" ".join(body_lines).split()) >= 20
            break
    if not ref_page:
        content = doc.page_count
    else:
        content = ref_page if body_on_ref_page else ref_page - 1
    check(f"content pages <= {MAX_CONTENT_PAGES}", content <= MAX_CONTENT_PAGES,
          f"content ends on page {content}, references start page {ref_page}")
    print(f"[check] total pages {doc.page_count}, content pages {content}")

    # --- required sections ------------------------------------------------
    # headings wrap in two-column ACM layout, so normalise: join the text,
    # drop hyphenation at line ends, and collapse whitespace before matching.
    flat = re.sub(r"-\s*\n\s*", "", full)
    flat = re.sub(r"\s+", " ", flat).upper()
    for s in REQUIRED_SECTIONS:
        check(f"section present: {s}", re.sub(r"\s+", " ", s).upper() in flat)

    # --- single-blind: author block --------------------------------------
    p1 = pages[0]
    check("author names present (not Anonymous)",
          "Anonymous" not in p1,
          "single-blind track requires real names/affiliations")
    placeholder = re.search(r"First Author|Second Author|Anonymous Institution", p1)
    check("author block filled (no placeholder name/institution)",
          placeholder is None and bool(
              re.search(r"(University|Institute|College|Laborator|Ltd|Inc|GmbH)", p1, re.I)),
          "replace First/Second Author and Institution with real names and units before submission")

    # --- abstract quality -------------------------------------------------
    m = re.search(r"ABSTRACT\s*(.+?)\s*(CCS CONCEPTS|KEYWORDS|1\s+INTRODUCTION)",
                  p1, re.S | re.I)
    abstract = m.group(1) if m else ""
    check("abstract present and >=120 words", len(abstract.split()) >= 120,
          f"{len(abstract.split())} words")
    markers = sorted(set(re.findall(r"TBD|TODO|XXX|VERIFY", full)))
    check("no placeholder markers", not markers,
          f"found: {', '.join(markers[:5])}" if markers else "none found")

    # --- figures / fonts --------------------------------------------------
    unembedded = []
    for pno in range(doc.page_count):
        for f in doc.get_page_fonts(pno):
            if f[3] == "" or f[3] == "n/a":
                unembedded.append(f[1])
    check("fonts embedded", not unembedded, str(sorted(set(unembedded))[:3]))

    # --- metadata ---------------------------------------------------------
    md = doc.metadata or {}
    check("PDF title metadata sane",
          "Conference" not in (md.get("title") or ""),
          f"title={md.get('title')!r}")

    # --- D&B: code and data must be publicly accessible at submission -----
    repo = "github.com/junweiml/ke03-observability-limited-labels"
    compact = re.sub(r"\s+", "", full).lower()
    check("public code/data URL present", repo in compact,
          "D&B requires code and data at submission")

    # --- report -----------------------------------------------------------
    print()
    width = max(len(n) for n, _, _ in results)
    bad = 0
    for name, ok, detail in results:
        mark = "PASS" if ok else "FAIL"
        line = f"[{mark}] {name:<{width}}"
        if detail:
            line += f"  ({detail})"
        print(line)
        bad += (not ok)
    print()
    print(f"[check] {len(results) - bad}/{len(results)} passed")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
