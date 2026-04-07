# Reproduction Workflow

## Purpose
This document explains the order in which the public repo rebuilds the figure set.

## Environment note
If you install Python packages into a repo-local `.vendor/` directory with `python3 -m pip install --target .vendor -r requirements.txt`, `run_all_figures.py` will automatically add that directory to `PYTHONPATH` for every step.

## Branch 1: legacy-support figures
Used for:
- the packaged flow diagram
- the legacy GOSE-participation appendix heatmap

Order:
1. `01_build_cohort.py`
2. `02_define_outcomes.py`
3. `03b_recode_model_variables.py`
4. `04b_refit_primary_models_collapsed.py`
5. `05_secondary_models_fixed.py`
6. `09_additional_figures_fixed.py`
7. `10_flow_diagram_fixed.py`

## Branch 2: repositioned participation figures
Used for:
- participation trajectory figures
- primary participation/productivity model outputs
- persistent-low subgroup outputs
- prior-TBI secondary-layer support
- year-1 mental-health support

Order:
1. `13_build_osu_history.py`
2. `14_make_participation_dataset.py`
3. `16_recode_participation_variables.py`
4. `15_describe_trajectories.py`
5. `17_primary_longitudinal_models.py`
6. `18_persistent_low_models.py`
7. `19_prior_tbi_modifier_models.py`
8. `20_year1_mh_secondary_models.py`

## Branch 3: reframing-extension figures
Used for:
- Phase 1A-1D figures
- Phase 2B figures
- Phase 4, 5, and 8 figures

Order:
1. `15_build_reframing_extension_datasets.py`
2. `30_phase1a_pairwise_association.py`
3. `31_phase1b_mismatch_prevalence.py`
4. `32_phase1c_multidomain_profile_plot.py`
5. `33_phase1d_preinjury_adjusted_non_equivalence.py`
6. `34_phase2b_persistent_mismatch_models.py`
7. `35_phase4_year1_distress_multidomain_models.py`
8. `36_phase5_nested_burden_vs_context_models.py`
9. `37_phase8_targeted_robustness.py`

## Final packaging step
`24_make_manuscript_assets.py` creates the packaged manuscript-target asset figures after the required upstream figures and count files exist.

## Output locations
- intermediate outputs: `outputs/`
- raw regenerated figures: `figures/generated/` and `outputs/...`
- exact manuscript-target copies: `figures/manuscript_targets/`
