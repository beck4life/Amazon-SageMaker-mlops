"""SQLite prediction logging store for observability and drift monitoring."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


class PredictionStore:
    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self._db_path)

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS prediction_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    fraud_probability REAL NOT NULL,
                    risk_level TEXT NOT NULL,
                    recommended_action TEXT NOT NULL,
                    latency_ms REAL NOT NULL,
                    features_json TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def log_prediction(
        self,
        model_version: str,
        fraud_probability: float,
        risk_level: str,
        recommended_action: str,
        latency_ms: float,
        features: dict[str, Any],
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO prediction_logs (
                    created_at, model_version, fraud_probability,
                    risk_level, recommended_action, latency_ms, features_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    datetime.now(UTC).isoformat(),
                    model_version,
                    fraud_probability,
                    risk_level,
                    recommended_action,
                    latency_ms,
                    json.dumps(features),
                ),
            )
            conn.commit()

    def get_metrics(self) -> dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*),
                    SUM(CASE WHEN risk_level = 'HIGH' THEN 1 ELSE 0 END),
                    AVG(latency_ms)
                FROM prediction_logs
                """
            ).fetchone()
            version_rows = conn.execute(
                """
                SELECT model_version, COUNT(*)
                FROM prediction_logs
                GROUP BY model_version
                ORDER BY model_version
                """
            ).fetchall()

        total = int(row[0] or 0)
        high_risk = int(row[1] or 0)
        avg_latency = round(float(row[2] or 0.0), 2)
        fraud_alert_rate = round(high_risk / total, 4) if total > 0 else 0.0
        by_version = {str(v): int(c) for v, c in version_rows}

        return {
            "total_predictions": total,
            "high_risk_count": high_risk,
            "fraud_alert_rate": fraud_alert_rate,
            "avg_latency_ms": avg_latency,
            "predictions_by_version": by_version,
        }
