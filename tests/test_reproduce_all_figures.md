# Test: Reproduce All Figures

## Purpose
This test verifies that the public repo can regenerate the manuscript-target figures from a clean local checkout once the required TBIMS files have been placed in the documented raw-data folder.

## Command
```bash
python run_all_figures.py
```

## Expected behavior
- The command should stop immediately if required TBIMS files are missing.
- If the files are present, the command should run the legacy-support branch, the repositioned participation branch, the reframing-extension branch, and the final manuscript-asset packaging step.
- A successful run should produce:
  - `outputs/run_all_figures_summary.md`
  - `outputs/run_all_figures_step_log.csv`
  - `outputs/manuscript_target_copy_log.csv`
  - copied manuscript-target figures under `figures/manuscript_targets/`

## What counts as success
- No failed steps in `outputs/run_all_figures_step_log.csv`
- No missing-source rows in `outputs/manuscript_target_copy_log.csv`
- All expected manuscript-target figure files present under `figures/manuscript_targets/`

## What counts as partial success
- Some upstream analyses ran, but one or more figure targets were not copied
- The final summary clearly documents which step or figure failed

## What to inspect if the test fails
- raw data placement under `data/raw/TBIMS_Raw_Database/`
- missing codebook files
- any script that still assumes a path outside the public repo
- missing upstream intermediates needed by `24_make_manuscript_assets.py`
