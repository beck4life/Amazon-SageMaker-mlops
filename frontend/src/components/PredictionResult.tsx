import type { FraudPredictionResponse } from "../api/fraudClient";

interface Props {
  prediction: FraudPredictionResponse | null;
}

export function PredictionResult({ prediction }: Props) {
  if (!prediction) {
    return (
      <section className="card">
        <h2>Resultado de Scoring</h2>
        <p className="muted">
          Envía una transacción para ver la probabilidad de fraude y la versión activa del modelo.
        </p>
      </section>
    );
  }

  const percent = (prediction.fraud_probability * 100).toFixed(1);

  return (
    <section className="card">
      <div className="card-header">
        <h2>Resultado de Scoring</h2>
        <span className="badge" data-testid="prediction-model-version">
          Modelo: {prediction.model_version}
        </span>
      </div>

      <div className="result-grid">
        <div className="stat">
          <span className="stat-label">Probabilidad de Fraude</span>
          <strong className="stat-value" data-testid="prediction-probability">
            {percent}%
          </strong>
        </div>

        <div className="stat">
          <span className="stat-label">Nivel de Riesgo</span>
          <strong
            className={`risk-badge risk-${prediction.risk_level.toLowerCase()}`}
            data-testid="prediction-risk-level"
          >
            {prediction.risk_level}
          </strong>
        </div>

        <div className="stat">
          <span className="stat-label">Acción Recomendada</span>
          <strong className="stat-value" data-testid="prediction-action">
            {prediction.recommended_action}
          </strong>
        </div>

        <div className="stat">
          <span className="stat-label">Latencia / Backend</span>
          <strong className="stat-value">
            {prediction.latency_ms} ms ({prediction.predictor_backend})
          </strong>
        </div>
      </div>
    </section>
  );
}
