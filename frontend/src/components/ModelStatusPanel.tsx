import type { MetricsResponse, ModelInfoResponse } from "../api/fraudClient";

interface Props {
  modelInfo: ModelInfoResponse | null;
  metrics: MetricsResponse | null;
  reloading: boolean;
  onReload: () => Promise<void>;
}

export function ModelStatusPanel({ modelInfo, metrics, reloading, onReload }: Props) {
  return (
    <section className="card">
      <div className="card-header">
        <h2>Estado MLOps &amp; Modelo Champion</h2>
        <button
          type="button"
          className="btn-secondary"
          onClick={onReload}
          disabled={reloading}
        >
          {reloading ? "Recargando..." : "Recargar Modelo"}
        </button>
      </div>

      {modelInfo ? (
        <div className="result-grid">
          <div className="stat">
            <span className="stat-label">Versión Activa</span>
            <strong className="stat-value" data-testid="active-model-version">
              {modelInfo.model_version}
            </strong>
          </div>
          <div className="stat">
            <span className="stat-label">Algoritmo / Dataset</span>
            <strong className="stat-value">
              {modelInfo.model_name} ({modelInfo.dataset_version})
            </strong>
          </div>
          <div className="stat">
            <span className="stat-label">PR-AUC / ROC-AUC</span>
            <strong className="stat-value">
              {modelInfo.metrics.pr_auc ?? "—"} / {modelInfo.metrics.roc_auc ?? "—"}
            </strong>
          </div>
          <div className="stat">
            <span className="stat-label">Backend de Inferencia</span>
            <strong className="stat-value">{modelInfo.predictor_backend}</strong>
          </div>
        </div>
      ) : (
        <p className="muted">Cargando estado del modelo...</p>
      )}

      {metrics && (
        <div className="metrics-strip">
          <span>Total predicciones: {metrics.total_predictions}</span>
          <span>Alertas HIGH: {metrics.high_risk_count}</span>
          <span>Latencia promedio: {metrics.avg_latency_ms} ms</span>
          <span>
            Por versión:{" "}
            {Object.entries(metrics.predictions_by_version)
              .map(([v, count]) => `${v}: ${count}`)
              .join(", ") || "—"}
          </span>
        </div>
      )}
    </section>
  );
}
