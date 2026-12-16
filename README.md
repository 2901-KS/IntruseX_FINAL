# IntruSex-BH
### SDN-Based Behavioural Blackhole Attack Detection and Risk Monitoring

IntruSex-BH is a machine-learning-based network security framework designed to detect blackhole attacks through behavioural analysis of Software-Defined Networking (SDN) traffic. Instead of relying solely on binary attack classification, the framework analyses network behavioural patterns, classifies suspicious activity into multiple stages, estimates temporal stage progression and provides risk-oriented monitoring through an interactive Grafana dashboard.

---

## Key Features

- **Behavioural Feature Extraction:** Uses a canonical 10-dimensional feature signature to represent network behaviour.
- **Binary Attack Detection:** Employs tree-based ensemble models to distinguish normal and malicious network observations.
- **Multi-Stage Classification:** Classifies network behaviour into five stages (S0–S4).
- **Temporal Modelling:** Uses a Markov transition model to estimate behavioural stage transitions and next-stage probabilities.
- **Risk Assessment:** Combines model and behavioural outputs to support session-level risk monitoring.
- **Explainable AI:** Integrates explainability capabilities to help interpret model predictions.
- **Monitoring Dashboard:** Visualizes behavioural features, predicted stages, confidence, risk indicators, alerts and prediction throughput.
- **Containerized Deployment:** Uses Docker to organize the API, database, ingestion and monitoring components.

## System Architecture

The framework follows a modular pipeline:

```text
             Network Observations
                      |
                      v
            Behavioural Feature Extraction
                      |
                      v
           10-Dimensional Feature Signature
                      |
                      v
             Machine Learning Models
                /             \
               v               v
       Binary Detection    Stage Classification
               |               |
               |               v
               |         S0, S1, S2, S3, S4
               |               |
               |               v
               |        Temporal Modelling
               |          (Markov Model)
               |               |
               v               v
               Risk Assessment
                      |
                      v
              Alert Monitoring
                      |
                      v
          FastAPI / Prometheus / Grafana
```

## Behavioural Feature Set

The detection pipeline uses ten canonical behavioural features:

| Feature | Description |
|---|---|
| NFD | Network Flow Density |
| DSPI | Behavioural signature feature |
| FTER | Behavioural signature feature |
| SRLD | Behavioural signature feature |
| IDTI | Behavioural signature feature |
| MSB | Behavioural signature feature |
| MLTD | Behavioural signature feature |
| FSMI | Behavioural signature feature |
| CFDI | Behavioural signature feature |
| CDDI | Behavioural signature feature |

These features collectively represent network traffic and behavioural characteristics used by the detection models.

## Machine Learning Models

### 1. Binary Attack Detection

Tree-based ensemble models are used to identify whether a network observation is normal or malicious.

Models evaluated include:
- Logistic Regression
- Random Forest
- Extra Trees
- Hist Gradient Boosting

### 2. Behavioural Stage Classification

A calibrated ExtraTrees classifier predicts one of five behavioural stages:

| Stage | Behavioural interpretation |
|---|---|
| S0 | Normal behaviour |
| S1 | Stealth / isolated dropping |
| S2 | Intermittent / bursty dropping |
| S3 | Selective / structured dropping |
| S4 | Persistent structured degradation |

The classifier also produces class probabilities, from which the predicted-stage confidence is derived.

### 3. Markov-Based Temporal Modelling

A Markov transition model captures the progression and persistence of behavioural stages.

A learned 5 × 5 transition matrix represents the probabilities of moving between the five stages.

The next-stage probability distribution is calculated as:

\[
P(S_{t+1}) = P(S_t) \times T
\]

Where:
- \(P(S_t)\) is the current stage probability distribution.
- \(T\) is the learned transition matrix.
- \(P(S_{t+1})\) is the estimated next-stage probability distribution.

A separate ExtraTrees-based next-stage classifier is also available for comparison.

## Model Evaluation

The following are saved evaluation results from the project's experiments.

### Binary Attack Detection

| Metric | Random Forest |
|---|---:|
| Accuracy | 95.53% |
| Precision | 98.25% |
| Recall | 70.92% |
| F1-score | 82.38% |

### Five-Stage Classification

| Metric | ExtraTrees (Balanced) |
|---|---:|
| Accuracy | 66.57% |
| Macro F1-score | 49.32% |
| Balanced Accuracy | 42.94% |

### Markov Temporal Modelling

| Metric | Result |
|---|---:|
| Overall Accuracy | 97.97% |
| Macro F1-score | 97.06% |
| Log Loss | 0.124 |
| Test Observations | 18,773 |

**Evaluation note:** The high overall Markov metrics are largely influenced by stage persistence. Transition-only accuracy was 0% in the saved evaluation. Therefore, the overall accuracy should not be interpreted as reliable next-stage transition prediction performance.

## Monitoring Dashboard

The Grafana dashboard provides visual monitoring of the detection pipeline.

Key dashboard panels include:

- **Current Stage:** Displays predicted behavioural stages.
- **Confidence:** Shows model confidence in stage predictions.
- **Risk Score:** Displays estimated session-level risk.
- **Active Sessions:** Tracks monitored sessions.
- **Risk and Alert State:** Visualizes risk and alert-related metrics over time.
- **Behavioural Features:** Displays changes in the ten-dimensional feature signature.
- **Stage Over Time:** Tracks behavioural stage evolution.
- **Prediction Throughput:** Monitors prediction and alert processing rates.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Machine Learning | Scikit-learn |
| Models | Random Forest, ExtraTrees, Logistic Regression, Hist Gradient Boosting |
| Temporal Modelling | Markov Models |
| Explainable AI | SHAP, LIME |
| Backend | FastAPI |
| Database | PostgreSQL |
| Monitoring | Prometheus, Grafana |
| Containerization | Docker, Docker Compose |

## Dataset

The project uses a structured SDN behavioural dataset.

- **Dataset file:** `data/raw/dataset_all.csv`
- **Observations:** 92,631
- **Columns:** 36
- **Runs:** 9
- **Canonical model features:** 10

### Evaluation Split

A run-aware split is used to reduce data leakage between training and evaluation:

| Dataset | Runs |
|---|---|
| Training | 1–6 |
| Validation | 7 |
| Testing | 8–9 |

The canonical model feature contract excludes metadata and label columns from model inputs.

## Project Structure

```text
IntruSex-BH/
│
├── README.md
├── Dockerfile
├── docker-compose.yml
│
├── api/
│   └── app.py
│
├── data/
│   ├── raw/
│   │   └── dataset_all.csv
│   └── schema.py
│
├── intelligence/
│   └── risk.py
│
├── ingestion/
│   └── batch_ingest.py
│
├── artifacts/
│   └── 1ce/
│
├── reports/
│   └── evaluation results
│
├── grafana/
│   └── dashboards and provisioning
│
├── config/
│
└── tests/
```

*The tree above illustrates the main components; exact filenames and additional modules may vary in the repository.*

## Installation and Execution

### Prerequisites

- Python 3.10 or later
- Docker Desktop
- Docker Compose
- Git

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/IntruSex-BH.git
cd IntruSex-BH
```

### 2. Start the Monitoring Services

```bash
docker compose up -d database grafana
```

### 3. Run Batch Ingestion

```bash
docker compose --profile ingestion run --rm batch
```

The batch ingestion pipeline processes the available dataset and stores observations and associated outputs for monitoring, subject to the configured pipeline.

### 4. Access Grafana

Open:

```text
http://localhost:3000
```

Default credentials in the supplied project configuration:

```text
Username: admin
Password: intrusex-admin
```

Change default credentials before exposing the deployment beyond a local development environment.

## Research and Implementation Notes

- Model evaluation follows a run-aware training, validation and held-out test split.
- The pooled stage-classification experiment is a separate offline research experiment and should not be confused with the production API classifier.
- The five-stage classifier has comparatively weak S1 recall, which remains an area for improvement.
- Markov overall accuracy is dominated by stage persistence; transition-only performance requires further improvement.
- Risk monitoring and model confidence are different quantities and should not be interpreted as direct measures of model accuracy.

## Future Improvements

- Improve minority-stage detection, particularly S1.
- Improve next-stage transition prediction.
- Validate risk and adaptive alert thresholds against held-out outcomes.
- Strengthen real-time SDN controller integration.
- Improve alert explanations and feature-level attribution.
- Evaluate robustness across additional network scenarios.

## Author

**IntruSex-BH — SDN Behavioural Blackhole Attack Detection**

Developed as a research-oriented network security framework integrating machine learning, temporal modelling, explainable AI and monitoring infrastructure.
