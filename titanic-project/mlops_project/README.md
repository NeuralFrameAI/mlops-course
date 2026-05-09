<!-- Enterprise-grade MLOps documentation -->
# Titanic Enterprise MLOps Platform

This repository is a production-style, educational MLOps system built around the Titanic dataset. It demonstrates how real organizations structure ML platforms with observability, monitoring, drift detection, CI/CD, and artifact management.

## Architecture Overview
The project is intentionally modular and config-driven. Each layer exists to mirror real enterprise ML platforms.

```mermaid
flowchart LR
    A[Raw Data] --> B[Data Pipeline]
    B --> C[Feature Engineering]
    C --> D[Training Pipeline]
    D --> E[Model Registry]
    E --> F[FastAPI Inference]
    F --> G[Monitoring Pipeline]
    G --> H[Drift Reports + Metrics]
    H --> I[S3 Artifact Store]
    D --> J[MLflow Tracking]
```

## Folder Structure
- api/: FastAPI service, middleware, and schemas.
- config/: Centralized config for paths, thresholds, logging, and cloud settings.
- data/: Raw, processed, monitoring snapshots, and drift reference data.
- logs/: Structured logs for training, inference, drift, metrics, and API requests.
- models/: Versioned models, registry metadata, and local model artifacts.
- monitoring/: Data drift, model drift, metrics tracking, and alerts.
- pipelines/: Training, prediction, and monitoring orchestration.
- utils/: Shared utilities for logging, metrics, drift, and S3.
- .github/workflows/: CI/CD pipelines for ML automation.

## Logging System
Logs are structured JSON with service-level separation and rotating file handlers. This enables ingestion into ELK/OpenSearch and makes debugging production incidents faster.

Example log (prediction service):
```json
{
  "timestamp": "2026-05-09T10:32:11",
  "service": "prediction_service",
  "level": "INFO",
  "model_version": "v3",
  "latency_ms": 21,
  "message": "Prediction generated successfully"
}
```

Why this matters:
- JSON logs are machine-readable, essential for SIEM and observability tooling.
- Rotating files protect disk usage while preserving audit trails.
- Separate log streams match real-world service boundaries.

## Drift Detection
The monitoring layer compares reference training distributions to new production snapshots using:
- KS test (distribution change)
- PSI (population shift)
- Mean/Std deviation deltas

Artifacts produced:
- PNG histograms per feature
- Plotly drift heatmap HTML
- Evidently report (HTML)
- JSON drift summary

## Monitoring
Monitoring covers operational, ML, and business metrics:
- System: CPU, memory
- ML: prediction count, drift score, confidence trend
- Business: failure rate, suspicious inputs

## Metrics Tracking
Metrics are persisted as JSON and CSV to support both dashboards and quick local inspection. This mirrors how teams push metrics to time-series databases.

## CI/CD Pipeline
The GitHub Actions pipeline runs linting, data pipeline, training, evaluation, and artifact collection. ML pipelines are heavier than standard CI because model training is part of the verification process.

## S3 Storage
Artifacts are uploaded to a versioned S3 path:
```
s3://mlops-titanic/titanic/models/v1/model.joblib
s3://mlops-titanic/titanic/metrics/metrics_snapshot.json
s3://mlops-titanic/titanic/drift_reports/data_drift_summary.json
```

This is how real teams ensure reproducibility and enable rollback.

## Model Registry
The local registry tracks version, accuracy, data version, and timestamps. It is a lightweight analogue to MLflow Model Registry.

## Running Locally
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Add raw data:
   ```
   data/raw/Titanic-Dataset.csv
   ```
3. Run training:
   ```bash
   python -m src.data_pipeline
   python -m pipelines.training_pipeline
   ```

## Running Monitoring
```bash
python -m pipelines.monitoring_pipeline
```

## Running Drift Analysis
```bash
python -m monitoring.data_drift
python -m monitoring.model_drift
```

## Running API
```bash
uvicorn api.app:app --host 0.0.0.0 --port 5000
```

## Docker Setup
```bash
docker compose up --build
```
- API: http://localhost:5000
- MLflow: http://localhost:8000

## Example Logs
```json
{
  "timestamp": "2026-05-09T10:32:11",
  "service": "drift_service",
  "level": "INFO",
  "drift_score": 0.72,
  "message": "Data drift analysis completed"
}
```

## Example Outputs
- monitoring/drift_reports/data_drift_summary.json
- monitoring/drift_reports/psi_heatmap.html
- logs/metrics_snapshot.json

## Future Improvements
- Add feature store integration
- Add alert routing to Slack, PagerDuty, email
- Expand model registry metadata (lineage, approvals)
- Add automated retraining triggers
