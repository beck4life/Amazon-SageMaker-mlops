# Guía de Consola, Servidor (Docker Compose) y AWS CLI (`aws sagemaker`)

Esta guía cubre tres modos de operación del proyecto **Amazon SageMaker Fraud Detection MLOps**:

1. **Modo local en consola** (sin costos en AWS).
2. **Despliegue en servidor con Docker Compose** (simulando producción con recarga en caliente `v1 → v2`).
3. **Despliegue real en Amazon SageMaker vía AWS CLI** (Pipelines, Model Registry y Real-Time Endpoints con `ProductionVariants` Blue/Green / Canary).

---

## 1. Prueba local en consola (sin facturación AWS)

```bash
make install
make train-v1
make export-sagemaker-specs
```

Levanta el backend y el frontend en dos terminales separadas:

```bash
# Terminal 1 (Backend FastAPI)
make serve-backend

# Terminal 2 (Frontend React + Vite)
make serve-frontend
```

### Probar inferencia desde consola (`curl`)

```bash
curl -s http://localhost:8000/api/v1/health | jq
curl -s http://localhost:8000/api/v1/model-info | jq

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

### Probar el ciclo MLOps (`v1 → v2`) sin reiniciar la app

```bash
# 1. Revisar drift (PSI) sobre las predicciones registradas
make check-drift

# 2. Entrenar y promover v2 en el registro local
make retrain-v2

# 3. Recargar el modelo en caliente en el backend
curl -s -X POST http://localhost:8000/api/v1/admin/reload-model | jq
```

---

## 2. Despliegue en servidor con Docker Compose

```bash
cp .env.example .env
# Ajusta CORS_ORIGINS y VITE_API_BASE_URL con la IP o dominio de tu servidor si aplica
make train-v1
make server-up
```

Verifica los servicios:

```bash
docker compose ps
curl -s http://localhost:8000/api/v1/health
```

Para promover `v2` en el servidor sin reconstruir ni reiniciar contenedores:

```bash
make retrain-v2
curl -s -X POST http://localhost:8000/api/v1/admin/reload-model
```

---

## 3. Despliegue en Amazon SageMaker vía AWS CLI

### Prerrequisitos

- AWS CLI v2 configurado (`aws configure`) con permisos para `sagemaker`, `s3`, `iam` y `ecr`.
- Un bucket S3 (ej. `s3://tu-bucket-sagemaker-mlops`) y un rol IAM de ejecución (`SageMakerExecutionRole`).

### Paso 3.1: Generar manifiestos de SageMaker

```bash
make export-sagemaker-specs
ls -la sagemaker/
```

Actualiza `RoleArn` y `ArtifactBucket` en `sagemaker/pipeline-definition.json`, y `DestinationS3Uri` en `sagemaker/endpoint-config-blue.json` y `sagemaker/endpoint-config-canary.json`.

### Paso 3.2: Crear el Model Package Group y el Pipeline

```bash
export AWS_REGION=us-east-1
export ROLE_ARN="arn:aws:iam::<ACCOUNT_ID>:role/SageMakerExecutionRole"

aws sagemaker create-model-package-group \
  --region "$AWS_REGION" \
  --model-package-group-name fraud-detection-models \
  --model-package-group-description "Modelos versionados de deteccion de fraude"

aws sagemaker create-pipeline \
  --region "$AWS_REGION" \
  --pipeline-name fraud-detection-mlops-pipeline \
  --role-arn "$ROLE_ARN" \
  --pipeline-definition file://sagemaker/pipeline-definition.json
```

### Paso 3.3: Ejecutar el Pipeline (`v1`)

```bash
aws sagemaker start-pipeline-execution \
  --region "$AWS_REGION" \
  --pipeline-name fraud-detection-mlops-pipeline \
  --pipeline-parameters \
    Name=DatasetVersion,Value=v1 \
    Name=MinPrAuc,Value=0.65
```

### Paso 3.4: Crear Endpoint Real-Time (`variant-v1`) y actualización Blue/Green (`variant-v2`)

Una vez aprobada la versión del modelo en **SageMaker Model Registry**, crea el modelo y el endpoint:

```bash
aws sagemaker create-endpoint-config \
  --region "$AWS_REGION" \
  --cli-input-json file://sagemaker/endpoint-config-blue.json

aws sagemaker create-endpoint \
  --region "$AWS_REGION" \
  --endpoint-name fraud-detection-endpoint \
  --endpoint-config-name fraud-detection-config-v1
```

Cuando promuevas `v2`, crea el nuevo `EndpointConfig` canary y actualiza el endpoint **sin detener ni redesplegar FastAPI/React**:

```bash
aws sagemaker create-endpoint-config \
  --region "$AWS_REGION" \
  --cli-input-json file://sagemaker/endpoint-config-canary.json

aws sagemaker update-endpoint \
  --region "$AWS_REGION" \
  --endpoint-name fraud-detection-endpoint \
  --endpoint-config-name fraud-detection-config-v2-canary
```

### Paso 3.5: Conectar el Backend FastAPI al Endpoint de SageMaker

```bash
uv sync --extra aws
export PREDICTOR_BACKEND=sagemaker
export AWS_REGION=us-east-1
export SAGEMAKER_ENDPOINT_NAME=fraud-detection-endpoint
# Opcional: dejar vacío para usar los pesos de ProductionVariants
export SAGEMAKER_TARGET_VARIANT=""

make serve-backend
```

> **Limpieza de recursos en AWS (importante para evitar costos):**
> ```bash
> aws sagemaker delete-endpoint --region "$AWS_REGION" --endpoint-name fraud-detection-endpoint
> aws sagemaker delete-endpoint-config --region "$AWS_REGION" --endpoint-config-name fraud-detection-config-v1
> ```
