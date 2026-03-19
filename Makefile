.PHONY: help install test lint train score-api serve-monitor clean

help:
	@echo "Insurance Risk ML - Available targets:"
	@echo "  install        - Install Python dependencies via Poetry"
	@echo "  install-dev    - Install with dev dependencies"
	@echo "  test           - Run pytest suite"
	@echo "  lint           - Run black, flake8, isort, mypy"
	@echo "  train-auto     - Train auto risk model"
	@echo "  train-vida     - Train vida risk model"
	@echo "  score-batch    - Run batch scoring on all active policies"
	@echo "  serve-api      - Start FastAPI scoring service"
	@echo "  serve-monitor  - Start Evidently monitoring dashboard"
	@echo "  docker-up      - Start local infrastructure (docker-compose up -d)"
	@echo "  docker-down    - Stop infrastructure"
	@echo "  shell          - Open IPython shell with project context"
	@echo "  notebook       - Start Jupyter Lab"
	@echo "  clean          - Clean artifacts (dist, build, __pycache__)"
	@echo "  docs           - Generate documentation (Sphinx)"

install:
	poetry install --no-interaction

install-dev:
	poetry install --with dev --no-interaction

test:
	pytest tests/ -v --cov=src --cov-report=html

lint:
	black src/ tests/ notebooks/
	flake8 src/ tests/
	isort src/ tests/
	mypy src/

format:
	black src/ tests/ notebooks/
	isort src/ tests/

train-auto:
	python -m src.models.train --config config/models/auto_risk.yaml

train-vida:
	python -m src.models.train --config config/models/vida_risk.yaml

score-batch:
	python scripts/batch_score.py --model auto_risk_score_v1 --date {{ ds }}

serve-api:
	uvicorn src.serving.api:app --host 0.0.0.0 --port 8000 --reload

serve-monitor:
	evidently workspace start --host 0.0.0.0 --port 8081

docker-up:
	docker-compose up -d postgres minio mlflow jupyter airflow

docker-down:
	docker-compose down

docker-logs:
	docker-compose logs -f

shell:
	poetry shell

notebook:
	jupyter lab --notebook-dir=notebooks --ip=0.0.0.0 --port=8888 --no-browser

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	find . -type d -name ".pytest_cache" -exec rm -rf {} +
	rm -rf dist/ build/ .coverage htmlcov/

docs:
	cd docs && make html

# Utility targets
data-fetch:
	python scripts/fetch_external_data.py --config config/external_data.yaml

feature-test:
	python -m src.features.test

model-card:
	python scripts/generate_model_card.py --model auto_risk_score_v1 --output docs/model_card_auto_v1.md

monitor-check:
	python scripts/monitor_drift.py --model auto_risk_score_v1 --reference data/processed/reference.parquet --current data/processed/today.parquet
