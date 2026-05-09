<!-- Project documentation and usage guide -->
# Titanic MLOps Project

## Project Overview
This project converts a notebook-based Titanic survival model into a production-ready MLOps pipeline. The system includes modular data processing, feature engineering, reproducible training, model and data versioning, experiment tracking, and a FastAPI inference service.

## Architecture
Data (raw -> processed) -> Feature Engineering -> Train + Evaluate -> Model Registry (versioned) -> API -> Monitoring/Logging

## Setup Instructions
1. Create and activate a virtual environment.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Place the raw dataset at:
   ```
   data/raw/Titanic-Dataset.csv
   ```

## MLflow Tracking
This project logs every training run to MLflow for experiment tracking.
Start the MLflow UI from the project root:
```bash
mlflow server --backend-store-uri sqlite:////app/mlflow/mlflow.db --default-artifact-root /app/mlruns --host 0.0.0.0 --port 8000
```
Open http://localhost:8000 to explore runs, parameters, metrics, and artifacts.
If you see a 403 error about an invalid Host header, ensure you open the UI at http://localhost:8000
and that MLflow is started with allowed hosts for `mlflow,mlflow:8000,localhost,localhost:8000,127.0.0.1,127.0.0.1:8000`.

## DVC Integration
This project includes a DVC pipeline definition in dvc.yaml. Initialize DVC once:
```bash
dvc init
```
Then run the pipeline:
```bash
dvc repro
```
This will execute the data pipeline and training stages with tracked dependencies.

## Running the Pipeline
1. Run the data pipeline:
   ```bash
   python -m src.data_pipeline
   ```
2. Train and evaluate the model:
   ```bash
   python -m src.train
   ```
3. (Optional) Evaluate a specific model:
   ```bash
   python -m src.evaluate
   ```

## Pipeline Execution Commands
- Data pipeline:
   ```bash
   python -m src.data_pipeline
   ```
- Training pipeline:
   ```bash
   python -m src.train
   ```
- Evaluation pipeline (latest model + matching data version):
   ```bash
   python -c "from src.evaluate import evaluate_latest; print(evaluate_latest())"
   ```

## Running Tests
Execute unit tests with:
```bash
pytest -q
```

## Makefile Shortcuts
If you have Make installed, use:
```bash
make setup
make data
make train
make test
make api
make mlflow-ui
```

## Running the API
Start the FastAPI server:
```bash
uvicorn api.app:app --host 0.0.0.0 --port 5000
```

### API Endpoints
- `POST /predict` for inference
- `POST /train` to trigger a training run
- `POST /evaluate` to evaluate the latest model

## Docker Usage
1. Build the image:
   ```bash
   docker build -t titanic-mlops:latest .
   ```
2. Run the container:
   ```bash
   docker run -p 5000:5000 titanic-mlops:latest
   ```

## Docker Compose
Run the API and MLflow UI together:
```bash
docker compose up --build
```
Access:
- API: http://localhost:5000
- MLflow UI: http://localhost:8000

## Example Request
### POST /predict
```json
{
  "passengers": [
    {
      "PassengerId": 1,
      "Pclass": 3,
      "Name": "Braund, Mr. Owen Harris",
      "Sex": "male",
      "Age": 22,
      "SibSp": 1,
      "Parch": 0,
      "Ticket": "A/5 21171",
      "Fare": 7.25,
      "Cabin": null,
      "Embarked": "S"
    }
  ]
}
```

### Example Response
```json
{
  "model_version": "model_20260503_142300.joblib",
  "predictions": [0]
}
```
