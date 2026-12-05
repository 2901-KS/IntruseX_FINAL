# Build verification notes

- Source basis: user-provided `INTRUSEX PROJECT.zip`.
- Added one-shot batch pipeline and PostgreSQL/Grafana historical read path.
- Dataset integrity guard: expected SHA-256 is embedded in `ingestion/batch_ingest.py`.
- Dataset expected rows: 92,631.
- Canonical inference features imported from `data.schema.FEATURES` (10 only).
- Causal history length: 16; history isolated by run/node/episode.
- The first 15 rows per sequence are stored as observations; predictions begin at row 16 per sequence.
- Expected sequence groups in supplied dataset: 174; expected predictions: 90,171.
- Dashboard has 12 SQL-backed panels.
- Python compilation, dashboard JSON parsing and Docker Compose YAML parsing passed in build environment.
- Docker image build, full model inference, database insertion and Grafana runtime have NOT been run here and must be verified on target machine.
