.PHONY: install train-v1 retrain-v2 export-sagemaker-specs check-drift serve-backend serve-frontend server-up server-down test lint typecheck

install:
	uv sync --extra dev
	cd frontend && npm install

train-v1:
	PYTHONPATH=ml/src uv run python -m fraud_ml.train --dataset-version v1

retrain-v2:
	PYTHONPATH=ml/src uv run python -m fraud_ml.train --dataset-version v2

export-sagemaker-specs:
	PYTHONPATH=ml/src uv run python -m fraud_ml.sagemaker_pipeline --output-dir sagemaker

check-drift:
	PYTHONPATH=ml/src uv run python -m fraud_ml.drift --registry-dir artifacts/registry --db-path artifacts/predictions.db

serve-backend:
	PYTHONPATH=backend/src:ml/src uv run uvicorn fraud_api.main:app --reload --port 8000

serve-frontend:
	cd frontend && npm run dev

server-up:
	docker compose up --build -d

server-down:
	docker compose down

test:
	uv run pytest -v
	cd frontend && npm test -- --run

lint:
	uv run ruff check ml backend

typecheck:
	uv run mypy ml/src backend/src
	cd frontend && npm run typecheck
