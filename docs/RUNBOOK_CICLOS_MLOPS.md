# Runbook Paso a Paso: Ejecutar 2 Ciclos Completos de MLOps Hoy Mismo (Amazon SageMaker)

Este documento te guía **comando por comando** para poner en marcha el flujo completo de MLOps (**entrenamiento → validación / Quality Gate → registro → despliegue → monitoreo de drift → reentrenamiento `v2` → promoción sin redesplegar la app**).

Puedes elegir cualquiera de las dos rutas (o hacer primero la **Ruta A** en 10 minutos para validar todo localmente y luego la **Ruta B** en tu cuenta de AWS):

- **Ruta A — Local / Servidor (0 USD, ~10 min):** Ejecuta 2 ciclos completos (`v1 → v2`) con FastAPI + React + Docker/local y recarga en caliente.
- **Ruta B — Amazon SageMaker real en AWS (~25 min):** Entrena en SageMaker Training Jobs, registra en SageMaker Model Registry, despliega un Real-Time Endpoint (`variant-v1`), conecta la app, ejecuta el Ciclo 2 (`v2`) y promueve con Blue/Green / Canary sin redesplegar la app.

---

## Ruta A: 2 Ciclos Completos en Local o Servidor (Sin Facturación AWS)

### Paso 0: Preparación inicial

```bash
cd amazon-sagemaker-mlops
make install
```

### Ciclo 1 — Entrenamiento, despliegue y consumo de `v1`

1. **Entrenar, validar (Quality Gate PR-AUC ≥ 0.65) y promover `v1`:**
   ```bash
   make train-v1
   ```
   Verás en consola algo como:
   `Promoted v1 (logistic_regression, dataset=v1) PR-AUC=0.788 ROC-AUC=0.9116`

2. **Levantar la aplicación (Backend FastAPI + Frontend React):**
   - **Opción 1 (Consola local, 2 terminales):**
     ```bash
     # Terminal 1
     make serve-backend

     # Terminal 2
     make serve-frontend
     ```
   - **Opción 2 (Servidor con Docker Compose):**
     ```bash
     cp .env.example .env
     make server-up
     ```

3. **Verificar que la app está sirviendo `v1`:**
   - Abre `http://localhost:5173` en tu navegador (o `http://<IP-SERVIDOR>:5173`).
   - En el panel superior confirma: **Versión Activa: `v1`**.
   - Evalúa una transacción con el preset **Normal** y otra con el preset **Sospechosa** (o por `curl`):
     ```bash
     curl -s -X POST http://localhost:8000/api/v1/fraud/predict \
       -H "Content-Type: application/json" \
       -d '{
         "amount": 4800.0,
         "hour_of_day": 3,
         "distance_from_home_km": 320.0,
         "tx_count_last_1h": 6,
         "avg_amount_30d": 120.0,
         "account_age_days": 25,
         "is_international": 1,
         "card_present": 0,
         "merchant_category": "crypto_exchange",
         "channel": "online"
       }' | jq
     ```
   - Verifica en `GET /api/v1/metrics` que todas las predicciones se registran bajo `v1`:
     ```bash
     curl -s http://localhost:8000/api/v1/metrics | jq
     ```

### Monitoreo de Drift (Disparador del Ciclo 2)

4. **Ejecutar el monitor de Data Drift (PSI) sobre las predicciones acumuladas:**
   ```bash
   make check-drift
   ```
   *(El monitor compara las features registradas en `artifacts/predictions.db` contra las estadísticas de referencia de `v1` y reporta el PSI por variable y si se recomienda reentrenar).*

### Ciclo 2 — Reentrenamiento (`v2`) y promoción sin redesplegar la app

5. **Sin detener ni reiniciar backend ni frontend**, entrena y promueve `v2` (dataset con drift simulado):
   ```bash
   make retrain-v2
   ```
   Verás en consola: `Promoted v2 (...) PR-AUC=...`

6. **Activar `v2` en caliente (zero-downtime):**
   - Haz clic en el botón **Recargar Modelo** en la UI (`http://localhost:5173`), **o** ejecuta:
     ```bash
     curl -s -X POST http://localhost:8000/api/v1/admin/reload-model | jq
     ```

7. **Validar que el Ciclo 2 quedó activo:**
   - Confirma en la UI que **Versión Activa** cambió a **`v2`**.
   - Evalúa 1 o 2 transacciones nuevas.
   - Consulta métricas y confirma el desglose histórico por versión (`v1` y `v2` conviviendo sin haber redesplegado la app):
     ```bash
     curl -s http://localhost:8000/api/v1/metrics | jq
     ```

---

## Ruta B: 2 Ciclos Completos en Amazon SageMaker Real (AWS)

### Prerrequisitos

1. Cuenta de AWS con **AWS CLI v2** autenticado (`aws sts get-caller-identity`).
2. Instalar el extra de AWS en el entorno local:
   ```bash
   uv sync --extra dev --extra aws
   ```
3. Definir tus variables de entorno para toda la sesión:
   ```bash
   export AWS_REGION="us-east-1"
   export AWS_ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
   export S3_BUCKET="sagemaker-fraud-mlops-${AWS_ACCOUNT_ID}-${AWS_REGION}"
   export ROLE_NAME="SageMakerFraudMLOpsRole"
   export ENDPOINT_NAME="fraud-detection-endpoint"
   export MODEL_GROUP_NAME="fraud-detection-models"
   ```

### Paso 1: Crear Bucket S3, Rol IAM y Model Package Group (una sola vez)

```bash
# 1. Crear bucket S3 para código, modelos y Data Capture
aws s3 mb "s3://${S3_BUCKET}" --region "${AWS_REGION}"

# 2. Crear rol de ejecución para Amazon SageMaker
aws iam create-role \
  --role-name "${ROLE_NAME}" \
  --assume-role-policy-document '{
    "Version": "2012-10-17",
    "Statement": [{
      "Effect": "Allow",
      "Principal": {"Service": "sagemaker.amazonaws.com"},
      "Action": "sts:AssumeRole"
    }]
  }'

aws iam attach-role-policy \
  --role-name "${ROLE_NAME}" \
  --policy-arn arn:aws:iam::aws:policy/AmazonSageMakerFullAccess

aws iam attach-role-policy \
  --role-name "${ROLE_NAME}" \
  --policy-arn arn:aws:iam::aws:policy/AmazonS3FullAccess

export SAGEMAKER_ROLE_ARN="arn:aws:iam::${AWS_ACCOUNT_ID}:role/${ROLE_NAME}"

# 3. Crear grupo de modelos en SageMaker Model Registry
aws sagemaker create-model-package-group \
  --region "${AWS_REGION}" \
  --model-package-group-name "${MODEL_GROUP_NAME}" \
  --model-package-group-description "Modelos versionados de deteccion de fraude (v1, v2, ...)"
```

*(Si ya tienes un `SageMakerExecutionRole` creado desde SageMaker Studio, simplemente asigna su ARN a `SAGEMAKER_ROLE_ARN` y omite `create-role`).*

---

### Ciclo 1 en AWS — Entrenar `v1` y desplegar Real-Time Endpoint (`variant-v1`)

#### 1.1 Empaquetar el código ML y lanzar Training Job `v1` en SageMaker

Usamos el SDK de SageMaker en Python para lanzar el Training Job con `ml/src` (Script Mode) y guardar el artefacto `model.tar.gz` en S3:

```bash
uv run python - <<'EOF'
import os
import sagemaker
from sagemaker.sklearn.estimator import SKLearn

session = sagemaker.Session()
role = os.environ["SAGEMAKER_ROLE_ARN"]
bucket = os.environ["S3_BUCKET"]

estimator_v1 = SKLearn(
    entry_point="fraud_ml/train.py",
    source_dir="ml/src",
    role=role,
    instance_type="ml.m5.large",
    instance_count=1,
    framework_version="1.2-1",
    py_version="py3",
    output_path=f"s3://{bucket}/fraud-detection/models/v1",
    hyperparameters={
        "dataset-version": "v1",
        "n-samples": 3000,
        "min-pr-auc": 0.65,
    },
    sagemaker_session=session,
)

estimator_v1.fit(job_name="fraud-train-v1", wait=True)
print("MODEL_DATA_V1=", estimator_v1.model_data)
EOF
```

Guarda la URI impresa (`MODEL_DATA_V1`):

```bash
export MODEL_DATA_V1="s3://${S3_BUCKET}/fraud-detection/models/v1/fraud-train-v1/output/model.tar.gz"
```

#### 1.2 Desplegar `v1` en el Real-Time Endpoint (`fraud-detection-endpoint`) con Data Capture

```bash
uv run python - <<'EOF'
import os
import sagemaker
from sagemaker.model_monitor import DataCaptureConfig
from sagemaker.sklearn.model import SKLearnModel

session = sagemaker.Session()
role = os.environ["SAGEMAKER_ROLE_ARN"]
bucket = os.environ["S3_BUCKET"]
endpoint_name = os.environ["ENDPOINT_NAME"]

model_v1 = SKLearnModel(
    name="fraud-detector-v1",
    model_data=os.environ["MODEL_DATA_V1"],
    role=role,
    entry_point="fraud_ml/inference.py",
    source_dir="ml/src",
    framework_version="1.2-1",
    py_version="py3",
    env={"SAGEMAKER_MODEL_VERSION": "v1"},
    sagemaker_session=session,
)

data_capture = DataCaptureConfig(
    enable_capture=True,
    sampling_percentage=100,
    destination_s3_uri=f"s3://{bucket}/fraud-detection/data-capture",
)

model_v1.deploy(
    initial_instance_count=1,
    instance_type="ml.m5.large",
    endpoint_name=endpoint_name,
    variant_name="variant-v1",
    data_capture_config=data_capture,
)
print(f"Endpoint '{endpoint_name}' desplegado con variant-v1.")
EOF
```

#### 1.3 Conectar el Backend FastAPI + Frontend React al Endpoint real de SageMaker

```bash
# Terminal 1 (Backend apuntando a Amazon SageMaker)
export PREDICTOR_BACKEND=sagemaker
export AWS_REGION=us-east-1
export SAGEMAKER_ENDPOINT_NAME=fraud-detection-endpoint
export SAGEMAKER_TARGET_VARIANT=""
make serve-backend

# Terminal 2 (Frontend React)
make serve-frontend
```

Abre `http://localhost:5173`, evalúa 2 o 3 transacciones y verifica:
- **Backend de Inferencia:** `sagemaker`
- **Versión Activa / Predicción:** `v1` (`variant-v1`)

---

### Ciclo 2 en AWS — Entrenar `v2` y desplegar Canary/Blue-Green SIN redesplegar la app

#### 2.1 Revisar drift y lanzar Training Job `v2`

```bash
make check-drift
```

Entrena `v2` en Amazon SageMaker:

```bash
uv run python - <<'EOF'
import os
import sagemaker
from sagemaker.sklearn.estimator import SKLearn

session = sagemaker.Session()
role = os.environ["SAGEMAKER_ROLE_ARN"]
bucket = os.environ["S3_BUCKET"]

estimator_v2 = SKLearn(
    entry_point="fraud_ml/train.py",
    source_dir="ml/src",
    role=role,
    instance_type="ml.m5.large",
    instance_count=1,
    framework_version="1.2-1",
    py_version="py3",
    output_path=f"s3://{bucket}/fraud-detection/models/v2",
    hyperparameters={
        "dataset-version": "v2",
        "n-samples": 3000,
        "min-pr-auc": 0.65,
    },
    sagemaker_session=session,
)

estimator_v2.fit(job_name="fraud-train-v2", wait=True)
print("MODEL_DATA_V2=", estimator_v2.model_data)
EOF
```

```bash
export MODEL_DATA_V2="s3://${S3_BUCKET}/fraud-detection/models/v2/fraud-train-v2/output/model.tar.gz"
```

#### 2.2 Crear el modelo `fraud-detector-v2` y actualizar el Endpoint (Canary 80/20 → Blue/Green 100%)

```bash
# 1. Registrar el modelo v2 en SageMaker
uv run python - <<'EOF'
import os
import sagemaker
from sagemaker.sklearn.model import SKLearnModel

session = sagemaker.Session()
model_v2 = SKLearnModel(
    name="fraud-detector-v2",
    model_data=os.environ["MODEL_DATA_V2"],
    role=os.environ["SAGEMAKER_ROLE_ARN"],
    entry_point="fraud_ml/inference.py",
    source_dir="ml/src",
    framework_version="1.2-1",
    py_version="py3",
    env={"SAGEMAKER_MODEL_VERSION": "v2"},
    sagemaker_session=session,
)
model_v2.create(instance_type="ml.m5.large")
print("Modelo fraud-detector-v2 creado.")
EOF

# 2. Crear EndpointConfig con 100% tráfico a variant-v2 (o usar sagemaker/endpoint-config-canary.json para 80/20)
aws sagemaker create-endpoint-config \
  --region "${AWS_REGION}" \
  --endpoint-config-name fraud-detection-config-v2 \
  --production-variants '[
    {
      "VariantName": "variant-v2",
      "ModelName": "fraud-detector-v2",
      "InitialInstanceCount": 1,
      "InstanceType": "ml.m5.large",
      "InitialVariantWeight": 1.0
    }
  ]'

# 3. Actualizar el endpoint en caliente (sin tocar ni reiniciar FastAPI/React)
aws sagemaker update-endpoint \
  --region "${AWS_REGION}" \
  --endpoint-name "${ENDPOINT_NAME}" \
  --endpoint-config-name fraud-detection-config-v2

# Esperar a que el endpoint termine la actualización (~3-5 min)
aws sagemaker wait endpoint-in-service \
  --region "${AWS_REGION}" \
  --endpoint-name "${ENDPOINT_NAME}"
```

#### 2.3 Verificar el cambio `v1 → v2` en la UI sin redespliegue

Vuelve a `http://localhost:5173` (sin haber reiniciado backend ni frontend) y evalúa una nueva transacción:
- La respuesta devolverá **`model_version: v2`** y el panel de métricas mostrará el historial separado (`v1: N, v2: M`).

---

## Paso Final Obligatorio (AWS): Limpieza para evitar costos

Los Real-Time Endpoints de SageMaker facturan por hora mientras están activos. Al terminar tus pruebas, elimínalos:

```bash
aws sagemaker delete-endpoint --region "${AWS_REGION}" --endpoint-name "${ENDPOINT_NAME}"
aws sagemaker delete-endpoint-config --region "${AWS_REGION}" --endpoint-config-name fraud-detection-config-v2
aws sagemaker delete-model --region "${AWS_REGION}" --model-name fraud-detector-v1
aws sagemaker delete-model --region "${AWS_REGION}" --model-name fraud-detector-v2
```
