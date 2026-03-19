# 📈 Insurance Risk ML Infrastructure

_A scalable, production-ready system for predictive risk scoring in insurance underwriting_

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Made by Madurito](https://img.shields.io/badge/made%20by-Madurito-9cf)](https://github.com)

---

## 🎯 Overview

This infrastructure provides an end-to-end machine learning pipeline for **risk assessment and underwriting** across any insurance product (auto, health, life, property, etc.). It's designed with:

- **Modular architecture** – Add new products quickly
- **Production-ready** – MLOps, monitoring, CI/CD
- **Regulatory-compliant** – Fairness, explainability, audit trails
- **Best-in-class ML** – State-of-the-art models and validation

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                   Consumption Layer                         │
│   • REST API (FastAPI)                                      │
│   • Batch Scoring (Airflow)                                │
│   • BI Dashboards (Power BI/Tableau)                       │
├─────────────────────────────────────────────────────────────┤
│                   Serving Layer                             │
│   • Model Registry (MLflow)                                │
│   • Feature Store (Feast/Hopsworks)                        │
│   • API Gateway (rate limiting, auth)                      │
├─────────────────────────────────────────────────────────────┤
│                   Model Layer                               │
│   • Training Pipelines (Python)                            │
│   • Hyperparameter Tuning (Optuna)                         │
│   • Explainability (SHAP/LIME)                             │
├─────────────────────────────────────────────────────────────┤
│                   Feature Layer                             │
│   • Feature Store (online/offline)                         │
│   • Data Lineage (OpenLineage)                             │
│   • Quality Checks (Great Expectations)                    │
├─────────────────────────────────────────────────────────────┤
│                   Data Layer                                │
│   • Data Warehouse (BigQuery/Snowflake)                    │
│   • Data Lake (S3/GCS)                                     │
│   • Change Data Capture (CDC)                              │
├─────────────────────────────────────────────────────────────┤
│                   Ingestion Layer                           │
│   • Policy Admin Systems                                   │
│   • Claims Databases                                       │
│   • Payment Systems                                        │
│   • External APIs (bureau, weather, telematics)           │
└─────────────────────────────────────────────────────────────┘
```

---

## 📦 What's Included

This repo contains a production-grade ML system:

| Component | Description |
|-----------|-------------|
| `src/features/` | Feature engineering modules (imputation, encoding, transforms) |
| `src/models/` | Training pipeline with validation, metrics, experiment tracking |
| `src/serving/` | FastAPI service for real-time scoring with Prometheus metrics |
| `config/` | YAML configurations for models and feature sets |
| `pipelines/` | Apache Airflow DAGs for orchestration |
| `notebooks/` | EDA, prototipado, análisis de resultados |
| `docker-compose.yml` | Local dev environment (MLflow, Postgres, MinIO, Airflow, Evidently) |
| `Makefile` | Common commands |

---

## 🚀 Quick Start

### 1. Prerequisites

- Python 3.10+
- Docker & Docker Compose
- Poetry (or pip)

### 2. Clone & Setup

```bash
# Clone the repo (or copy the folder)
cd insurance-risk-ml

# Copy env file and edit
cp .env.example .env
# Edit .env with your DB and API keys

# Install dependencies (with Poetry)
poetry install --all-extras --no-interaction

# Or with pip
pip install -r requirements.txt
```

### 3. Start Local Infrastructure

```bash
# Bring up PostgreSQL, MinIO, MLflow, Airflow, Jupyter
docker-compose up -d postgres minio mlflow jupyter airflow

# Access services:
# MLflow UI:   http://localhost:5000
# Airflow:     http://localhost:8080 (admin/admin)
# Jupyter:     http://localhost:8888 (token: jupyter)
```

### 4. Load Sample Data

```bash
# Generate synthetic dataset (placeholder)
python scripts/generate_sample_data.py --product auto --n 10000
# Data saved to data/raw/auto_risk_sample.csv
```

### 5. Run EDA

```bash
# Open Jupyter
make notebook
# Navigate to notebooks/01_eda_auto_risk.ipynb
```

### 6. Train a Model

```bash
 CUÁNTO tiempo: ~5-15 min dependiendo datos
make train-auto
# Model saved to models/artifacts/, logged to MLflow
```

### 7. Serve the Model

```bash
# Start API
make serve-api
# Test scoring
curl -X POST "http://localhost:8000/score" \
  -H "Content-Type: application/json" \
  -d '{
    "customer_id": "test123",
    "product_type": "auto",
    "features": {
      "driver_age": 35,
      "vehicle_value": 20000,
      "historical_claim_frequency_24m": 0.1,
      "payment_delay_avg_6m": 2.0,
      "credit_bureau_score": 720
    }
  }'
```

---

## 📋 Project Structure

```
insurance-risk-ml/
├── ARCHITECTURE.md          # Detailed technical documentation
├── Makefile                 # Convenience commands
├── README.md                # This file
├── requirements.txt
├── .env.example
├── docker-compose.yml
│
├── config/
│   ├── models/              # Model YAML configs (auto_risk.yaml, vida_risk.yaml)
│   └── features/            # Feature definitions (auto_risk_features.yaml)
│
├── src/
│   ├── features/            # Feature pipelines, transforms, feature store ops
│   ├── models/              # Training, evaluation, validation
│   ├── serving/             # FastAPI, batch scoring scripts
│   ├── monitoring/          # Drift detection, metrics
│   ├── ingestion/           # ETL/ELT from source systems
│   └── utils/               # Helpers, logging, metrics
│
├── notebooks/               # Jupyter notebooks for exploration
├── tests/                   # Unit, integration, data quality tests
├── data/
│   ├── raw/                 # Raw input (not versioned)
│   ├── processed/           # Cleaned data
│   ├── features/            # Feature outputs
│   └── external/            # Third-party data (weather, geo, etc.)
│
├── pipelines/               # Airflow DAGs
├── scripts/                 # CLI utilities
├── monitoring/              # Grafana dashboards, Evidently reports
├── docs/                    # Sphinx documentation
│
├── models/
│   ├── artifacts/           # Serialized .pkl models
│   └── registry/            # Model metadata
│
└── logs/                    # Application logs (gitignore)
```

---

## 🧠 Key Concepts

### Feature Store

The feature store decouples feature engineering from model training and serving. It guarantees:

- **Point-in-time correctness** – No data leakage
- **Consistency** – Same features for training and inference
- **Reusability** – Multiple models share features

We support [Feast](https://feast.dev/) (cloud-native) or Hopsworks (full platform).

### Model Validation

Every model must pass strict validation before deployment:

| Check | Threshold |
|-------|-----------|
| Test AUC | > 0.75 (standard), > 0.85 (premium) |
| Gini | > 40 |
| KS Statistic | > 30 |
| PSI (train vs test) | < 0.1 |
| Disparate Impact Ratio | 0.8 – 1.25 |
| Calibration (Brier) | < 0.15 |

### Drift Monitoring

We use Evidently AI to monitor:

- **Data drift** (PSI per feature)
- **Prediction distribution shift**
- **Performance decay** (AUC drop >2%)
- **Concept drift** (target distribution change)

Alerts go to Slack/email when thresholds breached.

---

## 📊 Metrics We Care About

| Metric | Why Important | Target |
|--------|---------------|--------|
| **AUC-ROC** | Discrimination power | > 0.75 |
| **Gini** | Industry standard (2×AUC – 1) | > 0.4 |
| **KS Statistic** | Separation between good/bad | > 30 |
| **Brier Score** | Calibration quality | < 0.15 |
| **Lift @ Top 10%** | Business impact | > 3.0 |
| **Fairness** | Regulatory/ethical compliance | |


---

## 🔧 Configuration

Models are configured via YAML files in `config/models/`. Example:

```yaml
# config/models/auto_risk.yaml
name: auto_risk_scorer
problem_type: binary_classification
algorithm: xgboost
hyperparameters:
  xgboost:
    n_estimators: 500
    max_depth: 6
    learning_rate: 0.05
features:
  - driver_age
  - vehicle_value
  - historical_claim_frequency_24m
  # ...
validation:
  strategy: temporal
  metrics: [roc_auc, gini, ks_statistic, brier_score]
```

To add a new product (e.g., `vida_risk`):

1. Create `config/models/vida_risk.yaml`
2. Create `config/features/vida_risk_features.yaml` (or reuse common features)
3. Run: `python -m src.models.train --config config/models/vida_risk.yaml`

---

## 🛠️ Development Workflow

### For New Features:

1. **Prototype in notebook** (`notebooks/`).
2. **Move to src/**: Create feature transform in `src/features/`.
3. **Add config**: Update `config/features/*.yaml`.
4. **Write tests**: Add unit tests in `tests/features/`.
5. **Validate**: Run `make test`.

### For Model Iterations:

1. Update hyperparameters in `config/models/*.yaml`.
2. Train: `make train-auto`.
3. Compare metrics vs previous model (MLflow UI).
4. If better, promote to staging: `mlflow models promote --model auto_risk_score --version <run_id> --stage Staging`.
5. After canary validation, promote to Production.

### For Data Pipeline Changes:

1. Modify ingestion script in `src/ingestion/`.
2. Update Great Expectations suite in `config/data_quality/`.
3. Test on sample: `python -m src.ingestion.run --date 2024-01-01`.
4. Deploy to airflow (commit to `pipelines/`).

---

## 🧪 Testing

```bash
# Unit tests
pytest tests/unit -v

# Integration tests (includes DB connection)
pytest tests/integration -v

# Data quality tests (Great Expectations)
great_expectations checkpoint run auto_risk_data_check

# Model validation (backtest)
python scripts/validate_model.py --model auto_risk_score_v1 --period 2024-Q1
```

---

## 📈 Monitoring & Alerting

### Dashboard

- Evidently AI: `http://localhost:8081` (after `make serve-monitor`)
- Grafana: `http://localhost:3000` (admin/admin)
- MLflow: `http://localhost:5000`

### Alerts

We monitor:

- **Data drift**: PSI > 0.1 for any feature
- **Performance decay**: AUC drop > 0.02 in last 7 days
- **Service errors**: HTTP 5xx rate > 5%

Alert channels (configure in `.env`):

- Slack webhook
- Email distribution list

---

## 🏛️ Compliance & Governance

### Model Risk Management

All models must have:

1. **Model Development Report** (architecture, assumptions, limitations)
2. **Validation Report** (backtest results, sensitivity analysis)
3. **Ongoing Monitoring Plan** (drift thresholds, retraining schedule)
4. **Model Card** (FAIR/ML documentation)

### Explainability

- **SHAP global** for feature importance
- **SHAP local** for individual decisions (rejections must include reason codes)
- **LIME** fallback if SHAP too slow

### Fairness Audits

Protected attributes monitored:
- Age (age group bins)
- Geographic region (postal code)
- Gender (if applicable and legal to collect)

Metrics: Disparate Impact, Equal Opportunity Difference.

---

## ☁️ Cloud Deployment Options

| Provider | Recommended Stack | Cost estimate (monthly) |
|----------|-------------------|------------------------|
| **AWS**  | SageMaker + S3 + RDS + Hopsworks | $1,500-$5,000 |
| **GCP**  | Vertex AI + BigQuery + Cloud SQL | $1,200-$4,000 |
| **Azure**| Azure ML + Synapse + PostgreSQL | $1,300-$4,500 |

All support:

- Managed feature store
- Auto-scaling endpoints
- Built-in monitoring
- IAM + encryption at rest

Export `terraform/` modules available upon request.

---

## 📚 Documentation

- **Architecture deep dive**: See `ARCHITECTURE.md`
- **API reference**: `http://localhost:8000/docs` (when API running)
- **Model cards**: In `docs/model_cards/`
- **Runbooks**: `docs/runbooks/` (incident response)

---

## 🤝 Contributing

This is a core project for the risk team. Please follow:

1. Create feature branch: `git checkout -b feature/<name>`
2. Write tests first (TDD)
3. Implement with type hints
4. Run `make lint test`
5. Submit PR with clear description and link to ticket

---

## 📄 License

MIT © 2024 – Madurito Insurance Risk Team

---

## 💬 Credits

Built by **Madurito** 🧸 for **Mauro** (Ggiziiii).

Architecture inspired by:

- [Google's Rules of ML](https://developers.google.com/machine-learning/rules-of-ml)
- [Practical ML Ops](https://www.oreilly.com/library/view/practical-mlops/9781492054606/)
- [Feast Feature Store](https://feast.dev/)
- [Evidently AI](https://evidentlyai.com/)

---

_Questions? Reach out to the Risk Data Science team or open an issue._
