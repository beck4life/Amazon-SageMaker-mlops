import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { App } from "./App";

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

describe("Fraud Detection UI Seam", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("submits a transaction, displays fraud decision with v1, and updates to v2 after reload without app redeploy", async () => {
    let activeVersion = "v1";
    let totalPredictions = 0;

    const fetchMock = vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input.toString();
      const method = init?.method ?? "GET";

      if (url.endsWith("/api/v1/model-info")) {
        return jsonResponse({
          model_version: activeVersion,
          model_name: "hist_gradient_boosting",
          dataset_version: activeVersion,
          predictor_backend: "local",
          metrics: { pr_auc: 0.88, roc_auc: 0.96 },
          promoted_at: "2026-12-06T17:00:00Z",
        });
      }

      if (url.endsWith("/api/v1/metrics")) {
        return jsonResponse({
          total_predictions: totalPredictions,
          high_risk_count: totalPredictions,
          fraud_alert_rate: totalPredictions > 0 ? 1.0 : 0.0,
          avg_latency_ms: 4.2,
          predictions_by_version: totalPredictions > 0 ? { [activeVersion]: totalPredictions } : {},
        });
      }

      if (url.endsWith("/api/v1/fraud/predict") && method === "POST") {
        totalPredictions += 1;
        return jsonResponse({
          fraud_probability: 0.87,
          risk_level: "HIGH",
          recommended_action: "BLOCK",
          model_version: activeVersion,
          predictor_backend: "local",
          latency_ms: 4.2,
        });
      }

      if (url.endsWith("/api/v1/admin/reload-model") && method === "POST") {
        activeVersion = "v2";
        return jsonResponse({
          model_version: "v2",
          model_name: "hist_gradient_boosting",
          dataset_version: "v2",
          predictor_backend: "local",
          metrics: { pr_auc: 0.91, roc_auc: 0.97 },
          promoted_at: "2026-12-06T17:05:00Z",
        });
      }

      return jsonResponse({ detail: "Not found" }, 404);
    });

    const user = userEvent.setup();
    render(<App />);

    // Initial active model version v1 shown in status panel
    expect(await screen.findByTestId("active-model-version")).toHaveTextContent("v1");

    // User submits transaction for fraud scoring
    await user.click(screen.getByRole("button", { name: /Evaluar Transacción/i }));

    expect(await screen.findByTestId("prediction-risk-level")).toHaveTextContent("HIGH");
    expect(screen.getByTestId("prediction-action")).toHaveTextContent("BLOCK");
    expect(screen.getByTestId("prediction-model-version")).toHaveTextContent("v1");

    // Hot-reload promoted v2 model without redeploying the frontend
    await user.click(screen.getByRole("button", { name: /Recargar Modelo/i }));

    await waitFor(() => {
      expect(screen.getByTestId("active-model-version")).toHaveTextContent("v2");
    });

    // Next prediction uses v2
    await user.click(screen.getByRole("button", { name: /Evaluar Transacción/i }));
    await waitFor(() => {
      expect(screen.getByTestId("prediction-model-version")).toHaveTextContent("v2");
    });

    expect(fetchMock).toHaveBeenCalled();
  });
});
