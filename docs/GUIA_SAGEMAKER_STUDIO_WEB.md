# Guía en Plataforma Web: AWS Console y Amazon SageMaker Studio

Esta guía explica cómo inspeccionar, aprobar, desplegar y monitorear el ciclo MLOps de detección de fraude desde la interfaz web de **Amazon SageMaker AI** y **SageMaker Studio**.

---

## 1. Abrir Amazon SageMaker Studio

1. Inicia sesión en la **AWS Management Console** y selecciona tu región (ej. `us-east-1`).
2. Busca el servicio **Amazon SageMaker AI**.
3. En el menú izquierdo selecciona **Domains** → abre tu dominio → haz clic en **Launch → Studio**.

---

## 2. Ejecutar e inspeccionar SageMaker Pipelines

1. En SageMaker Studio, abre **Pipelines** en la barra lateral izquierda.
2. Selecciona `fraud-detection-mlops-pipeline`.
3. Haz clic en **Start an execution**:
   - `DatasetVersion`: `v1` (o `v2` para el ciclo de reentrenamiento).
   - `NSamples`: `3000`.
   - `MinPrAuc`: `0.65`.
4. En el grafo visual del pipeline verás los pasos:
   - **`TrainFraudModel`**: ejecuta `fraud_ml.train`, selecciona entre `LogisticRegression` y `HistGradientBoostingClassifier`, valida el Quality Gate de PR-AUC y genera `model.joblib`, `metadata.json` y `evaluation.json`.
   - **`RegisterFraudModel`**: registra el artefacto resultante como una nueva versión dentro de `fraud-detection-models` en **SageMaker Model Registry**.

---

## 3. Aprobar versiones en SageMaker Model Registry

1. En la barra lateral de Studio abre **Models → Model registry**.
2. Selecciona el grupo **`fraud-detection-models`**.
3. Abre la versión recién creada (`Version 1` o `Version 2`) y revisa:
   - Artefactos S3 (`model.tar.gz`).
   - Métricas de evaluación (`PR-AUC`, `ROC-AUC`, `F1`).
4. Haz clic en **Update status → Approved** para habilitar la promoción del modelo a producción.

---

## 4. Desplegar y hacer Blue/Green o Canary en Real-Time Endpoints

1. Desde la versión aprobada en **Model Registry**, haz clic en **Deploy** (o ve a **Deployments → Endpoints**).
2. Configura:
   - **Endpoint name**: `fraud-detection-endpoint`.
   - **Variant name**: `variant-v1` (peso inicial `1.0`).
   - **Instance type**: `ml.m5.large` (1 instancia).
   - **Data capture**: habilitado al `100%` hacia S3 para alimentar **SageMaker Model Monitor**.
3. Cuando `v2` sea aprobada:
   - En **Endpoints → `fraud-detection-endpoint` → Update endpoint**, agrega `variant-v2` con peso `0.2` (Canary 80/20) o `1.0` (Blue/Green completo).
   - La aplicación **FastAPI + React** sigue apuntando al mismo `SAGEMAKER_ENDPOINT_NAME` sin redespliegue y refleja automáticamente `model_version: v2` y `variant-v2` en las métricas.

---

## 5. Monitoreo de Drift con SageMaker Model Monitor

1. En **Endpoints → `fraud-detection-endpoint` → Monitoring schedules**, revisa las capturas de entrada/salida guardadas en S3 (`DataCaptureConfig`).
2. En local o en el servidor, el comando equivalente es:
   ```bash
   make check-drift
   ```
   El cual calcula el **PSI (Population Stability Index)** sobre las variables numéricas registradas en `artifacts/predictions.db` contra la distribución de referencia del modelo champion.
3. Si el PSI supera `0.20`, dispara una nueva ejecución del pipeline con `DatasetVersion=v2` para cerrar el ciclo MLOps.
