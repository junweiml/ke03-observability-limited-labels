# Splits

`armS_curve_5fold.csv`: 117 Arm S curves assigned to five folds.
All five truncation levels and all five noise replicates of a curve are in the
same fold; no curve is shared across folds.

`armS_system_loso.csv`: the six Arm S systems; each row is one leave-one-system-
out fold. Use this for cross-system transfer rather than random record splits.

The Arm R arm is a held-out transfer set, not part of the supervised folds.
