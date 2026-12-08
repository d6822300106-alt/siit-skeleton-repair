# Quality-aware skeleton repair for free-walking gait recognition

This repository collects the experiment notebooks, reproduction code, and aggregate results for *Quality-Aware Skeleton Repair for Free-Walking Gait Recognition from Short Sequences*.

## Start here

Open [the results notebook](notebooks/00_review_reported_results.ipynb) to read the manuscript tables without a GPU, checkpoint, or dataset. The [table index](results/manuscript_table_index.csv) maps manuscript table numbers to CSV files.

| Experiment | Notebook or script | Recorded results |
| --- | --- | --- |
| Hyper-GCN Q0 versus QA, ten subject-disjoint folds, Seed 1, 5% window gate | [TRAIN-only Hyper-GCN](notebooks/01_train_only_hypergcn.ipynb) | [Table 5](results/train_only/ten_fold_single_model.csv), [mask overlap](results/notebook_exports/mask_overlap.csv), [repair coverage](results/train_only/training_repair_coverage_rounded.csv) |
| Fold 9 random-location controls with three seeds | [TRAIN-only Hyper-GCN](notebooks/01_train_only_hypergcn.ipynb), random-control cells | [Table 7](results/train_only/fold9_random_control.csv), [per-seed scores](results/train_only/fold9_random_control_per_seed_rounded.csv), [mask audit](results/notebook_exports/random_masks_displacement.csv) |
| Fold 9 gate comparison and 3% runs on Folds 0–3 | [TRAIN-only Hyper-GCN](notebooks/01_train_only_hypergcn.ipynb) and [3% driver](notebooks/02_train_only_3percent_gate.ipynb) | [Table 8](results/train_only/fold9_gate_sensitivity.csv), [Folds 0–3](results/train_only/gate03_folds0_to3.csv) |
| Synthetic corruption, cue voting, and reconstruction | [CPU notebook](notebooks/03_synthetic_detection_and_reconstruction.ipynb) | [Table 6](results/train_only/synthetic/cue_rule_comparison.csv), [injected perturbations](results/train_only/synthetic/synthetic_results.csv), [ordinary training windows](results/train_only/synthetic/synthetic_typical_windows.csv) |
| Fold-level diagnostic analysis | [Aggregate results](results/train_only/) | [Fold differences](results/train_only/fold_diagnostic_deltas_rounded.csv), [correlations](results/train_only/fold_diagnostic_correlations_rounded.csv), [identity reassignment](results/train_only/fold_diagnostic_permutation_rounded.csv) |
| Fold 9 ensemble controls and ten-fold snapshots | [TRAIN-only Hyper-GCN](notebooks/01_train_only_hypergcn.ipynb), ensemble cells | [Table 9](results/train_only/fold9_ensemble_control.csv), [Table 17](results/train_only/ten_fold_snapshot_ensemble.csv), [saved Fold 9 test pairs](results/notebook_exports/fold9_ensemble_test_pairs.csv) |
| Azure external evaluation | [TRAIN-only Hyper-GCN](notebooks/01_train_only_hypergcn.ipynb), Azure cells and [v2 Azure scripts](reproduction/azure/) | [Table 10](results/train_only/azure_walk_model_summary.csv), [per-seed walk and stream scores](results/train_only/azure_external_per_seed.csv) |
| Test-time joint probing | [TRAIN-only Hyper-GCN](notebooks/01_train_only_hypergcn.ipynb), joint-probe cell | [Table 11](results/train_only/test_time_joint_probing.csv), [aggregate output](results/notebook_exports/joint_probe_aggregate_output.txt) |
| Structural audit | [CPU supplemental notebook](notebooks/04_supplementary_skeleton_analyses.ipynb), SIIT-CN-B check in B7 | [Manuscript Table 2](results/train_only/structural_audit.csv) and [supplementary outputs](results/supplementary/) |
| November 27 supplemental inference and skeleton analyses | [TRAIN-only Hyper-GCN](notebooks/01_train_only_hypergcn.ipynb), final revision-inference cells, and [CPU supplemental notebook](notebooks/04_supplementary_skeleton_analyses.ipynb) | [A1–A5 aggregates](results/supplementary/), [B analyses](results/supplementary/B1-B8_results.json) |
| Legacy experiments using global quality statistics | [Legacy Colab notebooks](notebooks/legacy/) | [Appendix A results](results/legacy/) |

## Reproducing the workflows

For GPU runs, place this repository at **/content/siit-skeleton-repair-github** in Colab or set **PACKAGE** in the setup cell. Supply the study's SIIT-CN-B NPZ and ten fold-index files under **MyDrive/siit-skeleton-repair-inputs/**, or set the input paths in the setup cells. The TRAIN-only and 3% notebooks verify the dataset and split hashes and the digest of the 18 frozen source files. The files were extracted from the archived readable notebook and match the digest in the original TRAIN-only notebook.

The TRAIN-only run reuses the legacy model settings and baseline checkpoints under **HyperGCN_SIIT_10fold_seed1_global_legacy/**. The 3% run uses the 5% TRAIN-only configurations and mask statistics as its reference. Its training cell runs the four additional folds reported in the manuscript. The random-location, ensemble, and joint-probe cells use the checkpoint directories defined inside the TRAIN-only notebook. The Azure cells reuse the v2 loader and input manifest. Stage the matching files from **reproduction/azure/** in the configured Azure archive along with the original KGBD code archive and SIIT-CN-B checkpoints.

The CPU notebooks use Python, NumPy, and pandas. Set **SIIT_DATA** and **SIIT_FOLD9_SPLIT** to the local dataset and original Fold 9 split. The notebooks launch the scripts from their own directories so that each script can load its intermediate files. The package contains aggregate results, notebooks, and code.

The archived ST-GCN and 2s-AGCN notebooks use the original Fold 9 configurations. Their Q2 runs require the archived global-calibration repair mask. The ST-GCN Q2 notebooks read it from the study inputs. The 2s-AGCN Q2 setup cell specifies the corresponding mask path.

## Result provenance

- **results/train_only/** preserves the printed precision and definitions of the manuscript table exports. TRAIN-only calibration applies to the QA arm. Q0 uses original coordinates and archived reference checkpoints. The individual fold and seed values transcribed from the revision records are marked as rounded where applicable.
- **results/notebook_exports/** contains CSVs transcribed from saved Colab tables and aggregate text or JSON taken from notebook outputs. The 5% single-model comparison, ensemble reevaluation, and November 27 deterministic pass use their respective recorded results.
- **results/legacy/** preserves the earlier global-calibration results. The Appendix A cross-dataset CSV reports the archived scores and paired changes.
- **results/supplementary/** contains the November 27 window-level and strict retrieval, test corruption, and skeleton analyses. B2 reports joint-angle changes, angular-velocity RMS, and an ankle-separation period proxy in frames.
- The supplementary structural audit distinguishes the rate over leg–frame pairs from the rate over frames in which either leg qualifies. Use the stated denominator when comparing these rates.

## Upstream implementation

The study code adapts the implementation accompanying [Adaptive Hyper-Graph Convolution Network for Skeleton-based Human Action Recognition with Virtual Connections](https://arxiv.org/abs/2411.14796). The Azure source data are described in [A dataset of human body tracking of walking actions captured using two Azure Kinect sensors](https://doi.org/10.1016/j.dib.2023.109334). Dataset access is provided by the respective sources.

The original ST-GCN license is included with the archived ST-GCN notebooks in [notebooks/legacy/](notebooks/legacy/).
