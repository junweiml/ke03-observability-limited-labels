#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Census of kinetic labels in ChEMBL (support for the Introduction's numbers).

Why this exists
---------------
The Introduction makes three numeric claims about ChEMBL.  Every number in the
paper is supposed to be regenerable by a script; this is the script for those
three.  It talks to the public ChEMBL REST API and is therefore the only
analysis in the project that needs the network.

It answers:
  1. how many Ki / Kd / IC50 / koff / kon activity records exist;
  2. how many fields the activity endpoint exposes;
  3. whether ANY of those fields is a structured field for the observation
     window / duration.

Claim (3) is the one the argument rests on, so it is tested mechanically
against the field names rather than asserted.

Usage
-----
    python chembl_census.py --out chembl_census.json
"""

import argparse
import json
import re
import sys
import urllib.request
from datetime import datetime, timezone

BASE = "https://www.ebi.ac.uk/chembl/api/data/activity.json"
TYPES = ["Ki", "Kd", "IC50", "koff", "kon"]

# any field name matching this would be a structured place to record how long
# the dissociation was observed
WINDOW_PAT = re.compile(
    r"(time|dura|window|second|minute|hour|obs|period|interval)", re.I)


def get_json(url, timeout=60):
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as fh:
        return json.loads(fh.read().decode("utf-8"))


def count(standard_type):
    d = get_json(f"{BASE}?standard_type__exact={standard_type}&limit=1")
    return int(d["page_meta"]["total_count"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="chembl_census.json")
    args = ap.parse_args()

    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out = {"queried_utc": stamp, "endpoint": BASE, "counts": {}}

    print(f"[chembl] queried {stamp}")
    for t in TYPES:
        try:
            n = count(t)
            out["counts"][t] = n
            print(f"  standard_type={t:<6s} {n:>10d}")
        except Exception as e:                     # noqa: BLE001
            out["counts"][t] = None
            print(f"  standard_type={t:<6s} FAILED ({e})", file=sys.stderr)

    # field inventory from one record
    one = get_json(f"{BASE}?limit=1")
    fields = sorted(one["activities"][0].keys())
    out["n_fields"] = len(fields)
    out["fields"] = fields
    hits = [f for f in fields if WINDOW_PAT.search(f)]
    out["window_like_fields"] = hits
    print(f"\n[chembl] activity endpoint exposes {len(fields)} fields")
    print(f"[chembl] fields matching a window/duration pattern: {hits or 'NONE'}")

    # the claim in the paper, evaluated rather than asserted
    claim = (len(hits) == 0)
    out["claim_no_structured_window_field"] = claim
    print(f"[chembl] claim 'no structured field records the observation window': "
          f"{'HOLDS' if claim else 'FAILS'}")

    if out["counts"].get("Ki") and out["counts"].get("koff"):
        out["ratio_Ki_over_koff"] = out["counts"]["Ki"] / out["counts"]["koff"]
        print(f"[chembl] Ki / koff = {out['ratio_Ki_over_koff']:.0f}x")

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"\n[chembl] wrote {args.out}")


if __name__ == "__main__":
    main()
