# Pooled test cluster-bootstrap interpretation

- Held-out observations: 6,116
- Run/episode clusters: 10
- Bootstrap replicates: 2000
- Sampling unit: run/episode cluster, not individual overlapping windows.

| Metric | Point estimate | Exploratory 95% CI |
|---|---:|---:|
| Accuracy | 0.8481 | 0.8153–0.8824 |
| Macro-F1 | 0.8176 | 0.8000–0.8350 |
| Balanced accuracy | 0.8185 | 0.8049–0.8329 |
| S1 recall | 0.1914 | 0.1276–0.2680 |

**Important limitation:** there are only two held-out runs. Resampling episodes nested
within those runs captures within-dataset episode variability but cannot estimate
between-run or between-network variability reliably. Treat these intervals as
exploratory uncertainty bounds, not definitive generalization intervals.
