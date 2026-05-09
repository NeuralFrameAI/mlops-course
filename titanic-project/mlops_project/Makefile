# Convenience commands for local development

.PHONY: setup data train test api mlflow-ui

setup:
	pip install -r requirements.txt

data:
	python -m src.data_pipeline

train:
	python -m src.train

test:
	pytest -q

api:
	uvicorn api.app:app --host 0.0.0.0 --port 8000

mlflow-ui:
	mlflow ui --backend-store-uri mlruns --host 0.0.0.0 --port 5000
