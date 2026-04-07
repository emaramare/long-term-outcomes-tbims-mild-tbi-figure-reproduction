# TBIMS Mild-TBI Figure Reproduction

This repository is a public reproducibility package for the figure set used in the manuscript and figure appendix built from the TBIMS mild-traumatic-brain-injury project.

## What this repo does
- reproduces the manuscript body figures
- reproduces the appendix figure archive
- rebuilds the main figure-generating intermediate outputs from restricted TBIMS source files
- documents the full script order, data-placement requirements, and figure dependencies

## What this repo does not include
- raw TBIMS data
- processed TBIMS-derived datasets
- derived result tables generated from restricted data

Those files are not redistributed here. You must obtain the TBIMS files separately and place them in the paths documented in [docs/DATA_ACCESS.md](docs/DATA_ACCESS.md).

## Figure scope
- Total manuscript-target figures: 24
- Includes direct analysis figures plus manuscript package assets such as the packaged flow diagram and appendix heatmap

See [FIGURE_MANIFEST.md](FIGURE_MANIFEST.md) and [docs/FIGURE_MAP.md](docs/FIGURE_MAP.md).

## Quick start
1. Create a Python environment from `requirements.txt` or `environment.yml`.
   - Optional repo-local install path:
     - `python3 -m pip install --target .vendor -r requirements.txt`
     - `run_all_figures.py` will automatically use `.vendor/` if it exists.
2. Obtain the required TBIMS files.
3. Place them under:
   - `data/raw/TBIMS_Raw_Database/TBIMS_Raw_Data/`
   - `data/raw/TBIMS_Raw_Database/TBIMS_Raw_Code/`
4. Run:
   - `python run_all_figures.py`
5. Review the generated figures under:
   - `figures/generated/`
   - `figures/manuscript_targets/`

## Main workflow
- Legacy-support branch:
  - `01_build_cohort.py`
  - `02_define_outcomes.py`
  - `03b_recode_model_variables.py`
  - `04b_refit_primary_models_collapsed.py`
  - `05_secondary_models_fixed.py`
  - `09_additional_figures_fixed.py`
  - `10_flow_diagram_fixed.py`
- Repositioned participation branch:
  - `13_build_osu_history.py`
  - `14_make_participation_dataset.py`
  - `16_recode_participation_variables.py`
  - `15_describe_trajectories.py`
  - `17_primary_longitudinal_models.py`
  - `18_persistent_low_models.py`
  - `19_prior_tbi_modifier_models.py`
  - `20_year1_mh_secondary_models.py`
- Reframing-extension branch:
  - `15_build_reframing_extension_datasets.py`
  - `30_phase1a_pairwise_association.py`
  - `31_phase1b_mismatch_prevalence.py`
  - `32_phase1c_multidomain_profile_plot.py`
  - `33_phase1d_preinjury_adjusted_non_equivalence.py`
  - `34_phase2b_persistent_mismatch_models.py`
  - `35_phase4_year1_distress_multidomain_models.py`
  - `36_phase5_nested_burden_vs_context_models.py`
  - `37_phase8_targeted_robustness.py`
- Manuscript-target asset packaging:
  - `24_make_manuscript_assets.py`

## Public-data constraint
This repo is intended to be honest and usable. It is code-complete, but not data-complete. A third party with approved TBIMS access should be able to rerun the full figure pipeline locally.

## Current status
- The script set has been copied from the validated project and patched for public-repo path portability where needed.
- `run_all_figures.py` is the intended single entrypoint.
- The runner automatically prepends `.vendor/` to `PYTHONPATH` when dependencies are installed there.
- The clean-room reproduction report will document which figures matched cleanly and which required legacy-support handling.
