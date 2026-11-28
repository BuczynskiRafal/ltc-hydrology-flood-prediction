# Reproduction And Results Manifest

**Associated Publication:**
Rafał Buczyński, *"Liquid Time-Constant Networks for Water Level Forecasting in Urban Drainage: Adaptive Time-Scale Modeling of Hydrological Dynamics"*, **Water** 2026, *18*(17), 2169.
- **DOI:** [`10.3390/w18172169`](https://doi.org/10.3390/w18172169)
- **Article URL:** <https://www.mdpi.com/2073-4441/18/17/2169>
- **Repository:** <https://github.com/BuczynskiRafal/ltc-hydrology-flood-prediction>

## Included Git-Tracked Assets

- canonical source code in `src/`
- experiment orchestration in `experiments/`
- model configs in `configs/` (including `configs/baseline_depth_only/`)
- automated checks in `tests/`
- Colab notebooks and helper script in `notebooks/`
- final manuscript tables and result summaries in `notebooks/article_materials_20260419/`
- depth-only baseline control configs, `run_manifest.json`, model metrics/manifests, and comparison tables in `notebooks/article_materials_20260428/baseline_depth_only/`
- full rerun benchmark tables (including `per_sensor_metrics.csv` and `comparison_summary.json`), baseline release manifests/metrics, validation thresholds, and Section 3.1–3.10 evaluation tables (`section_tables/table_3_*.csv`, `tau_dynamics_manifest.json`) in `notebooks/article_materials_20260429/`
- machine-readable citation metadata in `CITATION.cff`

## Included Result Packages

The repository already contains locally versioned result material for:

- baseline models `GRU`, `LSTM`, `TCN`, `MLP` (`notebooks/article_materials_20260419/baselines/` and `notebooks/article_materials_20260429/artifacts_results_release/`)
- depth-only baseline control study (`notebooks/article_materials_20260428/baseline_depth_only/comparison/`, `models/`, and `run_manifest.json`)
- benchmark summary, per-sensor, ablation, seed-stability, $\tau$-dynamics, statistical validation, rain-regime, and computational-cost tables (`notebooks/article_materials_20260419/benchmark/`, `notebooks/article_materials_20260429/final_article_rerun/`, and `notebooks/article_materials_20260429/section_tables/`)
- config snapshots for the key LNN variants:
  `stable_seed42`, `pump_aware_global`, `dual_branch` (`notebooks/article_materials_20260419/lnn_variants/`)

## Large Artifacts & Release Archive

Runtime-sized binary assets remain intentionally outside Git history. The legacy Google Drive experiment folders previously referenced here are no longer available. Instead, verified binary artifacts and the consolidated evaluation bundle are distributed via GitHub Releases, and all remaining datasets/weights can be regenerated deterministically from the public source data:

- **GitHub Release Archive (`bellinge_reproduction_artifacts_v1.0.0.tar.gz`):** hosted on [Release `v1.0.0`](https://github.com/BuczynskiRafal/ltc-hydrology-flood-prediction/releases/tag/v1.0.0) — includes:
  - raw test `.npz` predictions ($n = 9{,}375$, 5 sensors) for all three LNN variants (`single_branch_lnn_predictions.npz`, `dual_branch_lnn_predictions.npz`, `pump_aware_global_lnn_predictions.npz`),
  - raw adaptive $\tau$-dynamics arrays (`tau_dynamics_raw_arrays.npz`) and `tau_dynamics_manifest.json`,
  - trained multitask baseline `.pt` checkpoints (`GRU`, `LSTM`, `TCN`, `MLP`) and depth-only test `.npz` predictions,
  - consolidated benchmark & Section 3.1–3.10 CSV/JSON tables, manifests, thresholds, and exact LNN YAML configs.
- **Prepared Regression Tensors (`data/final_regression/`, `data/final_regression_pump_aware/`):** not redistributed as precomputed `.npy` binaries; regenerate them from the public Bellinge dataset (Pedersen et al., 2021, *Earth Syst. Sci. Data*, 13, 4779–4798, DOI: [`10.5194/essd-13-4779-2021`](https://doi.org/10.5194/essd-13-4779-2021)) using [`notebooks/bellinge_reproduction_colab.ipynb`](notebooks/bellinge_reproduction_colab.ipynb) (or the canonical `src/` preprocessing pipeline) followed by `python -m experiments.build_pump_aware_dataset`.
- **Trained LNN Variant Weights (`SB-LNN` / `stable_seed42`, `DB-LNN` / `dual_branch`, `pump_aware_global`):** while their raw test `.npz` predictions and $\tau$ arrays are included in the `v1.0.0` Release archive above, their legacy Google Drive `.pt` checkpoints are no longer available; reproduce them deterministically (`seed=42`) using `python -m experiments.cli train lnn --config ...` and `python -m experiments.cli evaluate lnn --config ...` with the exact committed configs under `notebooks/article_materials_20260419/lnn_variants/`.

## Key Manuscript Conclusion

The primary **Single-Branch LNN (`SB-LNN` / `stable_seed42`)** accurately models the continuous hydraulic response of the gravity-driven network (`non_pump_NSE = 0.9442`), with adaptive time constants ($\tau$) separating system-wide hydraulic processes from local control actions. To address the switching discontinuity of the threshold-controlled pumping station (`G80F13P_LevelPS`), the **Dual-Branch LNN (`DB-LNN` / `dual_branch`)** extension isolates the pump pathway, raising `pump_NSE` from `0.0135` (`SB-LNN`) to `0.4594` and overall mean `NSE` to `0.8489` while preserving `non_pump_NSE = 0.9463` (*Water* 2026, 18(17), 2169).
