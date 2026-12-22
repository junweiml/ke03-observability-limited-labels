# Provenance of the bundled T200 recording

- **File**: `Example T200 Chip 1 Channel 2.txt` (1,024,899 bytes)
- **MD5**: `88037043fb66996470cee0bbfe0bd542`
- **SHA-256**: `0361356ba6cb7be1a7f38ab9c5c5976407af0b78791bb9fad0a780dbc4751aa0`
- **Instrument**: Biacore T200 (SPR), 8 concentration cycles (1.562–200 nM),
  8,206 points per cycle, 65,648 points total.
- **Source**: Zenodo record **7998652** ("TitrationAnalysis tool", Li & Dennison,
  Duke University, CC-BY-4.0), file `DukeCHSI/TitrationAnalysis-v1.0.0.zip`,
  path `Example Files - T200/Example T200 Chip 1 Channel 2.txt`. The same file
  is in the upstream GitHub repository `DukeCHSI/TitrationAnalysis` at tag
  `v1.0.0`.
- **Used by**: `kdd/experiments/e2_controls.py` (point-count control and misfit
  diagnostics in §5.1 of the paper).

The full raw instrument archive (~193 MB, Zenodo 7998652 and 20221722) is not
redistributed; the two controls need only this single file.

# Provenance of the bundled Germinal BLI archive

- **File**: `germinal_bli.zip` (10,783,236 bytes)
- **SHA-256**: `85279a92280fdecb3e707f91f07ea21e86d7f970e601801d6d5fa94152190bee`
- **Contents**: 251 entries -- the six system folders of the upstream
  `Germinal_BLI/` tree (sensorgram `.txt` files) plus 125 macOS packaging entries
  (`__MACOSX/` resource forks and `.DS_Store` files).
- **Source**: Zenodo record **20221722** ("Raw BLI and SPR data", Stanford
  University et al., CC-BY-4.0), the `Germinal_BLI` folder of that package.
- **Used by**: `kdd/experiments/e20_trace_real.py` (trace gate on real truncated
  curves), `04_lib/build_koff_window_benchmark.py` (rebuild from raw data, via
  `ke03_newdata.load_germinal`), and the vendor evidence of the paper reported in
  `05_results_original/E4_bli_multisystem.json`.
- **Note**: the archive is shipped unmodified, packaging artefacts included;
  `ke03_newdata.load_germinal` skips every `__MACOSX` entry and every non-`.txt`
  file, so those artefacts are never read.
