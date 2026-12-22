#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""One-command reproduction check.

Runs the two checks that do not need the raw archive or a GPU:

  1. verify_numbers.py  - recomputes every headline number from data/ and
     experiments/ and prints PASS/FAIL per claim.  Must be 100% PASS.
  2. check_submission.py - checks the compiled PDF against the desk-reject
     rules (page budget, required sections, author block, fonts, metadata).
     Every check except the author block must pass before submission.

Usage:
    python reproduce_all.py
Exit code 0 only if (1) passes completely and (2) has no FAIL other than the
author-block placeholder.
"""

import re
import subprocess
import sys


def run(script):
    p = subprocess.run([sys.executable, script], capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


def main():
    rc1, out1 = run("verify_numbers.py")
    print(out1)
    m = re.search(r"(\d+)/(\d+) passed", out1)
    ok1 = (rc1 == 0) and m is not None and m.group(1) == m.group(2)
    print(f"[reproduce] verify_numbers: {m.group(0) if m else 'no summary'} -> "
          f"{'OK' if ok1 else 'FAILED'}")

    rc2, out2 = run("check_submission.py")
    print(out2)
    fails = [ln for ln in out2.splitlines() if ln.startswith("[FAIL]")]
    non_author = [ln for ln in fails if "author block" not in ln]
    ok2 = (len(non_author) == 0)
    print(f"[reproduce] check_submission: {len(fails)} FAIL, "
          f"{len(non_author)} not attributable to the author block -> "
          f"{'OK' if ok2 else 'FAILED'}")

    if ok1 and ok2:
        print("[reproduce] all reproducible checks passed")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
