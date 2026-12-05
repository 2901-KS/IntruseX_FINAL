# Dataset audit summary

Source file: `data/raw/dataset_all.csv` (copied from the newly supplied `dataset_all(1).csv`).

- 92,631 rows × 36 columns.
- Nine runs, three nodes (G/H/I), episodes 0–6.
- 77,352 normal labels; 15,279 attack labels.
- Stage labels: S0=46,789; S1=8,420; S2=12,603; S3=9,978; S4=6,695; T=8,146.
- 450 numeric IDTI values are missing. `IDTI_defined` and `SEL_defined` are retained as audit metadata, not model inputs.
- The active model uses only the ten canonical behavioral signature fields.
- `r_mal`, node role, run ID, episode, time, stage, attack label, and all other metadata are excluded from attack/stage model input.
- Whole-run split: 1–6 train, 7 validation, 8–9 test.

See `../reports/FINAL_EXPERIMENT_REPORT.md` and `../artifacts/1ce/metrics.json` for evaluation details.


**Authority rule:** this file is the only active dataset. Earlier datasets and their metrics are obsolete and excluded from the active pipeline. The ten feature columns above are the complete model input contract.
