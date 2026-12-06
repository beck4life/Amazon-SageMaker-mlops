export type MerchantCategory =
  | "groceries"
  | "electronics"
  | "travel"
  | "entertainment"
  | "crypto_exchange"
  | "luxury_goods";

export type Channel = "pos" | "online" | "mobile_app" | "atm";
export type RiskLevel = "LOW" | "MEDIUM" | "HIGH";
export type RecommendedAction = "APPROVE" | "CHALLENGE_2FA" | "BLOCK";

export interface TransactionRequest {
  amount: number;
  hour_of_day: number;
  distance_from_home_km: number;
  tx_count_last_1h: number;
  avg_amount_30d: number;
  account_age_days: number;
  is_international: number;
  card_present: number;
  merchant_category: MerchantCategory;
  channel: Channel;
}

export interface FraudPredictionResponse {
  fraud_probability: number;
  risk_level: RiskLevel;
  recommended_action: RecommendedAction;
  model_version: string;
  predictor_backend: string;
  latency_ms: number;
}

export interface ModelInfoResponse {
  model_version: string;
  model_name: string;
  dataset_version: string;
  predictor_backend: string;
  metrics: Record<string, number>;
  promoted_at: string;
}

export interface MetricsResponse {
  total_predictions: number;
  high_risk_count: number;
  fraud_alert_rate: number;
  avg_latency_ms: number;
  predictions_by_version: Record<string, number>;
}

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000";

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });
  if (!response.ok) {
    const text = await response.text();
    throw new Error(`API ${response.status}: ${text}`);
  }
  return (await response.json()) as T;
}

export const fraudClient = {
  getModelInfo: () => requestJson<ModelInfoResponse>("/api/v1/model-info"),
  getMetrics: () => requestJson<MetricsResponse>("/api/v1/metrics"),
  predict: (payload: TransactionRequest) =>
    requestJson<FraudPredictionResponse>("/api/v1/fraud/predict", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  reloadModel: () =>
    requestJson<ModelInfoResponse>("/api/v1/admin/reload-model", {
      method: "POST",
    }),
};
