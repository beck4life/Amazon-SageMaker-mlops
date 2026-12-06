import { useCallback, useEffect, useState } from "react";
import {
  fraudClient,
  type FraudPredictionResponse,
  type MetricsResponse,
  type ModelInfoResponse,
  type TransactionRequest,
} from "./api/fraudClient";
import { ModelStatusPanel } from "./components/ModelStatusPanel";
import { PredictionResult } from "./components/PredictionResult";
import { TransactionForm } from "./components/TransactionForm";

export function App() {
  const [modelInfo, setModelInfo] = useState<ModelInfoResponse | null>(null);
  const [metrics, setMetrics] = useState<MetricsResponse | null>(null);
  const [prediction, setPrediction] = useState<FraudPredictionResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [reloading, setReloading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const refreshStatus = useCallback(async () => {
    try {
      const [info, currentMetrics] = await Promise.all([
        fraudClient.getModelInfo(),
        fraudClient.getMetrics(),
      ]);
      setModelInfo(info);
      setMetrics(currentMetrics);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Error conectando al backend");
    }
  }, []);

  useEffect(() => {
    void refreshStatus();
  }, [refreshStatus]);

  const handlePredict = async (payload: TransactionRequest) => {
    setLoading(true);
    setError(null);
    try {
      const result = await fraudClient.predict(payload);
      setPrediction(result);
      const updatedMetrics = await fraudClient.getMetrics();
      setMetrics(updatedMetrics);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Error ejecutando predicción");
    } finally {
      setLoading(false);
    }
  };

  const handleReload = async () => {
    setReloading(true);
    setError(null);
    try {
      const updatedInfo = await fraudClient.reloadModel();
      setModelInfo(updatedInfo);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Error recargando modelo");
    } finally {
      setReloading(false);
    }
  };

  return (
    <main className="container">
      <header className="hero">
        <h1>Amazon SageMaker Fraud Detection MLOps</h1>
        <p>
          Aplicación desacoplada en React + FastAPI consumiendo versiones promovidas desde el
          registro local o un Real-Time Endpoint de Amazon SageMaker sin redespliegue.
        </p>
      </header>

      {error && (
        <div className="error-banner" role="alert">
          {error}
        </div>
      )}

      <ModelStatusPanel
        modelInfo={modelInfo}
        metrics={metrics}
        reloading={reloading}
        onReload={handleReload}
      />

      <div className="layout-two-col">
        <TransactionForm onSubmit={handlePredict} loading={loading} />
        <PredictionResult prediction={prediction} />
      </div>
    </main>
  );
}
