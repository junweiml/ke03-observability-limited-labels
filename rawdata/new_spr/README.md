# Drop new SPR/BLI curves here

One file per curve (`.csv`, `.tsv` or `.txt`): first column time, remaining
columns response. A sub-directory name is used as the system label.

    rawdata/new_spr/<system>/<curve>.csv

Then run, from `kdd/experiments/`:

    python e21_expand_spr.py --dir ../../rawdata/new_spr --out e21_new_spr.json

With the directory still empty the script writes `{"status": "blocked", ...}` to
the `--out` file (use a separate `--out` so the shipped smoke-test result
`e21_expand_spr.json` is not overwritten).  The script fits the 5-fraction ladder
with the same single-source modules as the benchmark (`ke03_newdata` for parsing,
`ke03_multisys` for the fit) and writes per-system `eps < 1` share,
`amp_uncensored` and censored counts.  Nothing in the paper depends on this file;
see `kdd/DATA_EXTENSION_JKL.md`.
