# Amazon SageMaker Fraud Detection MLOps PoC

PoC end-to-end de **MLOps desacoplado** para **detección de fraude en transacciones**, diseñado para demostrar cómo entrenar, validar, registrar, desplegar y monitorear modelos con **Amazon SageMaker (SageMaker Pipelines, Model Registry y Real-Time Endpoints con ProductionVariants Blue/Green / Canary)** mientras una aplicación (**FastAPI + React/TypeScript**) desplegada en un servidor consume el modelo **sin necesidad de redesplegar la aplicación cuando el modelo cambia de `v1` a `v2`**.

## Arquitectura

- **`ml/` (Sistema MLOps desacoplado):**
  - Generador de datasets de fraude (`v1` baseline y `v2` con drift simulado).
  - Validación de contrato de datos + `sklearn.pipeline.Pipeline` (evita *training-serving skew*).
  - Selección de candidatos (`LogisticRegression` vs `HistGradientBoostingClassifier`) con **Quality Gate por PR-AUC**, reporte `evaluation.json` para **SageMaker Pipelines**, soporte nativo para `SM_MODEL_DIR` y logging opcional a **SageMaker Managed MLflow**.
  - Registro versionado local con puntero atómico `champion.json` (espejo de **Amazon SageMaker Model Registry**).
  - Handler de inferencia estándar `fraud_ml.inference` (`model_fn` / `input_fn` / `predict_fn` / `output_fn`) para **Amazon SageMaker Inference Toolkit**.
  - Generador de especificaciones **Amazon SageMaker** (`fraud_ml.sagemaker_pipeline` → `sagemaker/`).
  - Monitor de **Data Drift (PSI)** (`fraud_ml.drift`) sobre `prediction_logs` (espejo de **SageMaker Model Monitor**).
- **`sagemaker/` (Manifiestos listos para AWS CLI y SageMaker Studio):**
  - `pipeline-definition.json` (SageMaker Pipelines JSON v2020-12-01), `endpoint-config-blue.json` (`variant-v1` 100% + Data Capture), `endpoint-config-canary.json` (`variant-v1` 80% / `variant-v2` 20%) y `requirements.txt`.
- **`backend/` (FastAPI):**
  - Adaptador de inferencia único (`PredictorAdapter`): `LocalArtifactPredictor` (local/servidor con recarga en caliente `v1 → v2`) o `SageMakerPredictor` (invocación vía `sagemaker-runtime` `InvokeEndpoint` con soporte de `TargetVariant` y seguimiento de `InvokedProductionVariant`).
  - Endpoints: `/api/v1/health`, `/api/v1/model-info`, `/api/v1/fraud/predict`, `/api/v1/metrics`, `/api/v1/admin/reload-model`.
- **`frontend/` (React + TypeScript + Vite):**
  - Dashboard interactivo de evaluación de fraude con presets (*Normal* / *Sospechosa*), panel de estado del modelo, métricas desglosadas por versión y botón **Recargar Modelo**.

## Guías de Prueba Paso a Paso

- **Runbook ejecutable hoy mismo (2 ciclos completos `v1 → v2` en local/servidor y en AWS SageMaker real):** ver [docs/RUNBOOK_CICLOS_MLOPS.md](docs/RUNBOOK_CICLOS_MLOPS.md)
- **Consola, despliegue en servidor (Docker Compose) y AWS CLI (`aws sagemaker`):** ver [docs/GUIA_CONSOLA_Y_SERVIDOR.md](docs/GUIA_CONSOLA_Y_SERVIDOR.md)
- **Plataforma web AWS Console y Amazon SageMaker Studio:** ver [docs/GUIA_SAGEMAKER_STUDIO_WEB.md](docs/GUIA_SAGEMAKER_STUDIO_WEB.md)

## Quickstart Rápido (sin facturación AWS)

```bash
# 1. Instalar dependencias (Python + Frontend)
make install

# 2. Entrenar y promover el modelo champion v1
make train-v1

# 3. Levantar backend FastAPI (http://localhost:8000/docs)
make serve-backend

# 4. En otra terminal, levantar frontend ReactTS (http://localhost:5173)
make serve-frontend
```

### Desplegar en un servidor con Docker Compose

```bash
cp .env.example .env
make train-v1
make server-up
# Frontend: http://<IP-DEL-SERVIDOR>:5173
# Backend:  http://<IP-DEL-SERVIDOR>:8000/docs
```

### Ejecutar un ciclo MLOps (`v1 → v2`) sin redesplegar la app

1. Evalúa varias transacciones en la UI (`http://localhost:5173`) y verifica `Versión Activa: v1`.
2. Revisa drift sobre los logs registrados:
   ```bash
   make check-drift
   ```
3. Sin detener ni redesplegar backend ni frontend, entrena y promueve `v2`:
   ```bash
   make retrain-v2
   ```
4. Haz clic en **Recargar Modelo** en la UI (o llama `POST /api/v1/admin/reload-model`) y evalúa otra transacción: verás `v2` y métricas separadas para `v1` y `v2`.

### Conectar a un Amazon SageMaker Real-Time Endpoint en AWS

```bash
uv sync --extra aws
export PREDICTOR_BACKEND=sagemaker
export AWS_REGION=us-east-1
export SAGEMAKER_ENDPOINT_NAME=fraud-detection-endpoint
make serve-backend
```

## Tests, Linter y Typecheck

```bash
make test
make lint
make typecheck
```
