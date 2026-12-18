# Notebooks

Run in this order. Each notebook consumes the previous notebook's output as a
Kaggle input dataset, and each asserts that a GPU is attached before training.

| # | Notebook | Produces |
|---|---|---|
| 01 | `01_data_audit.ipynb` | Near-duplicate groups, leakage-free split indices, cached 224×224 arrays |
| 02a | `02a_baseline_reproduction.ipynb` | The base paper under its own split and under the leakage-free split |
| 02b | `02b_backbone_comparison.ipynb` | Five lightweight backbones, one recipe, three seeds |
| 03 | `03_open_set_and_calibration.ipynb` | `not_rice` class, energy stage, temperature `T`, both thresholds |
| 04 | `04_generalisation_and_cam.ipynb` | External-set evaluation, CAM boxes, deletion test |
| 05 | `05_ablation_and_final_model.ipynb` | Augmentation ablation, final model, exported weights, report figures |

The notebooks are committed **with their outputs**, so the numbers in the report
can be checked without re-running anything.
