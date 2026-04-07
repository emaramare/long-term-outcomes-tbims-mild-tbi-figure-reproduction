# Figure Map

| Figure ID | Analysis block | Main producing script or chain | Final manuscript-target filename |
| --- | --- | --- | --- |
| FIG001 | Core participation / trajectory | `10_flow_diagram_fixed.py -> 24_make_manuscript_assets.py` | `figure_01_flow_diagram.png` |
| FIG002 | Core participation / trajectory | `15_describe_trajectories.py -> 24_make_manuscript_assets.py` | `figure_02_partsummary_trajectory.png` |
| FIG003 | Core participation / trajectory | `15_describe_trajectories.py` | `figure_partdomains_by_wave.png` |
| FIG004 | Core participation / trajectory | `24_make_manuscript_assets.py` | `figure_03_productivity_trajectory.png` |
| FIG005-FIG007 | Phase 1A | `30_phase1a_pairwise_association.py` | phase-specific heatmaps |
| FIG008-FIG010 | Phase 1B | `31_phase1b_mismatch_prevalence.py` | phase-specific mismatch figures |
| FIG011 | Phase 1C | `32_phase1c_multidomain_profile_plot.py` | `figure_phase1c_multidomain_profile_by_wave.png` |
| FIG012-FIG016 | Phase 1D | `33_phase1d_preinjury_adjusted_non_equivalence.py` | phase-specific adjusted figures |
| FIG017-FIG018 | Phase 2B | `34_phase2b_persistent_mismatch_models.py` | phase-specific mismatch figures |
| FIG019 | Phase 4 | `35_phase4_year1_distress_multidomain_models.py` | `figure_phase4_cross_domain_effects.png` |
| FIG020 | Phase 5 | `36_phase5_nested_burden_vs_context_models.py` | `figure_phase5_incremental_value.png` |
| FIG021-FIG022 | Phase 8 | `37_phase8_targeted_robustness.py` | phase-specific robustness figures |
| FIG023 | Prior-TBI secondary layer | `24_make_manuscript_assets.py` | `figure_04_prior_tbi_modifier_plot.png` |
| FIG024 | Legacy supporting appendix | `02_define_outcomes.py -> 03b_recode_model_variables.py -> 09_additional_figures_fixed.py -> 24_make_manuscript_assets.py` | `figure_A1_gose_participation_heatmap.png` |

## Interpretation
- Some manuscript-target figures are direct analysis outputs.
- Others are package-level assets created only after the upstream analysis and summary files exist.
- The public runner will handle both cases.
