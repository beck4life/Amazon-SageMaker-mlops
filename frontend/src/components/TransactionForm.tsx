import { useState, type FormEvent } from "react";
import type { Channel, MerchantCategory, TransactionRequest } from "../api/fraudClient";

interface Props {
  onSubmit: (payload: TransactionRequest) => Promise<void>;
  loading: boolean;
}

const NORMAL_PRESET: TransactionRequest = {
  amount: 52.4,
  hour_of_day: 14,
  distance_from_home_km: 3.2,
  tx_count_last_1h: 1,
  avg_amount_30d: 65.0,
  account_age_days: 1250,
  is_international: 0,
  card_present: 1,
  merchant_category: "groceries",
  channel: "pos",
};

const SUSPICIOUS_PRESET: TransactionRequest = {
  amount: 4850.0,
  hour_of_day: 3,
  distance_from_home_km: 340.0,
  tx_count_last_1h: 6,
  avg_amount_30d: 110.0,
  account_age_days: 20,
  is_international: 1,
  card_present: 0,
  merchant_category: "crypto_exchange",
  channel: "online",
};

export function TransactionForm({ onSubmit, loading }: Props) {
  const [form, setForm] = useState<TransactionRequest>(NORMAL_PRESET);

  const handleSubmit = async (event: FormEvent) => {
    event.preventDefault();
    await onSubmit(form);
  };

  return (
    <form className="card" onSubmit={handleSubmit}>
      <div className="card-header">
        <h2>Evaluar Transacción</h2>
        <div className="preset-group">
          <button
            type="button"
            className="btn-secondary"
            onClick={() => setForm(NORMAL_PRESET)}
          >
            Preset Normal
          </button>
          <button
            type="button"
            className="btn-warning"
            onClick={() => setForm(SUSPICIOUS_PRESET)}
          >
            Preset Sospechosa
          </button>
        </div>
      </div>

      <div className="form-grid">
        <label>
          Monto (USD)
          <input
            type="number"
            step="0.01"
            min="1"
            value={form.amount}
            onChange={(e) => setForm({ ...form, amount: Number(e.target.value) })}
          />
        </label>

        <label>
          Promedio 30d (USD)
          <input
            type="number"
            step="0.01"
            min="1"
            value={form.avg_amount_30d}
            onChange={(e) => setForm({ ...form, avg_amount_30d: Number(e.target.value) })}
          />
        </label>

        <label>
          Hora del día (0-23)
          <input
            type="number"
            min="0"
            max="23"
            value={form.hour_of_day}
            onChange={(e) => setForm({ ...form, hour_of_day: Number(e.target.value) })}
          />
        </label>

        <label>
          Distancia de casa (km)
          <input
            type="number"
            step="0.1"
            min="0"
            value={form.distance_from_home_km}
            onChange={(e) =>
              setForm({ ...form, distance_from_home_km: Number(e.target.value) })
            }
          />
        </label>

        <label>
          Tx última hora
          <input
            type="number"
            min="0"
            value={form.tx_count_last_1h}
            onChange={(e) => setForm({ ...form, tx_count_last_1h: Number(e.target.value) })}
          />
        </label>

        <label>
          Antigüedad cuenta (días)
          <input
            type="number"
            min="0"
            value={form.account_age_days}
            onChange={(e) => setForm({ ...form, account_age_days: Number(e.target.value) })}
          />
        </label>

        <label>
          Categoría comercio
          <select
            value={form.merchant_category}
            onChange={(e) =>
              setForm({ ...form, merchant_category: e.target.value as MerchantCategory })
            }
          >
            <option value="groceries">Groceries</option>
            <option value="electronics">Electronics</option>
            <option value="travel">Travel</option>
            <option value="entertainment">Entertainment</option>
            <option value="crypto_exchange">Crypto Exchange</option>
            <option value="luxury_goods">Luxury Goods</option>
          </select>
        </label>

        <label>
          Canal
          <select
            value={form.channel}
            onChange={(e) => setForm({ ...form, channel: e.target.value as Channel })}
          >
            <option value="pos">POS</option>
            <option value="online">Online</option>
            <option value="mobile_app">Mobile App</option>
            <option value="atm">ATM</option>
          </select>
        </label>

        <label className="checkbox-label">
          <input
            type="checkbox"
            checked={form.is_international === 1}
            onChange={(e) => setForm({ ...form, is_international: e.target.checked ? 1 : 0 })}
          />
          Transacción internacional
        </label>

        <label className="checkbox-label">
          <input
            type="checkbox"
            checked={form.card_present === 1}
            onChange={(e) => setForm({ ...form, card_present: e.target.checked ? 1 : 0 })}
          />
          Tarjeta presente
        </label>
      </div>

      <button type="submit" className="btn-primary" disabled={loading}>
        {loading ? "Evaluando..." : "Evaluar Transacción"}
      </button>
    </form>
  );
}
