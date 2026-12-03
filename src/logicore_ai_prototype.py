"""
Інтелектуальна система управління складською та транспортною логістикою «LogiCore AI»
Фінальна інтегрована версія прототипу компонента ШІ (К5) та контролера рішень (К6) — реліз v2.0 (ПР-8).

Враховані покращення за результатами стрес-тестування ПР-7:
1. Вхідний доменний контроль (К2): межі відстані 10–85 км, ваги ≤ 2500 кг, перевірка словника cargo_type.
2. Незалежний облік трафіку на альтернативному маршруті R2 (detour_traffic_index з API ЗС-2).
3. Трирівневий регламент прийняття рішень (К6):
   - Автоматично: Confidence >= 0.85 ТА верхній квантиль Q90 <= SLA ТА штатні умови;
   - Людина (HITL): 0.60 <= Confidence < 0.85 АБО Q90 > SLA АБО експрес/рефрижератор у сніг;
   - Відмова (Reject / Fallback): Confidence < 0.60 АБО пропуски АБО вихід за межі домену.
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

FEATURES = [
    "distance_km", "cargo_weight_kg", "cargo_type", "priority_level",
    "traffic_index", "weather_cond", "is_rush_hour", "unloading_complexity"
]
CAT_COLS = ["cargo_type", "priority_level", "weather_cond"]
NUM_COLS = ["distance_km", "cargo_weight_kg", "traffic_index", "is_rush_hour", "unloading_complexity"]

VALID_CARGO_TYPES = {"звичайний", "крихкий", "рефрижератор"}
VALID_PRIORITIES = {"звичайний", "терміновий", "експрес"}
VALID_WEATHER = {"ясно", "дощ", "сніг"}


def load_or_generate_dataset(csv_path: str | None = None, n: int = 1200) -> pd.DataFrame:
    if csv_path is None:
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        csv_path = os.path.join(base_dir, "data", "logicore_deliveries_dataset.csv")
    if os.path.exists(csv_path):
        return pd.read_csv(csv_path)

    rng = np.random.default_rng(42)
    cargo_types = rng.choice(["звичайний", "крихкий", "рефрижератор"], size=n, p=[0.58, 0.24, 0.18])
    priority_levels = rng.choice(["звичайний", "терміновий", "експрес"], size=n, p=[0.55, 0.30, 0.15])
    weather_conds = rng.choice(["ясно", "дощ", "сніг"], size=n, p=[0.60, 0.27, 0.13])
    is_rush_hour = rng.choice([0, 1], size=n, p=[0.62, 0.38])
    unloading_complexity = rng.choice([1, 2, 3], size=n, p=[0.50, 0.35, 0.15])

    distance_km = np.round(rng.uniform(10.0, 85.0, size=n), 1)
    cargo_weight_kg = np.round(rng.lognormal(mean=5.8, sigma=0.75, size=n).clip(30.0, 2400.0), 1)

    base_traffic = rng.uniform(1.0, 6.8, size=n) + is_rush_hour * rng.uniform(1.8, 3.2, size=n)
    weather_bump = np.where(weather_conds == "сніг", 1.4, np.where(weather_conds == "дощ", 0.7, 0.0))
    traffic_index = np.round(np.clip(base_traffic + weather_bump, 0.5, 10.0), 1)

    speed_kmh = np.clip(
        54.0 - 3.15 * traffic_index
        - np.where(weather_conds == "дощ", 4.5, 0.0)
        - np.where(weather_conds == "сніг", 10.5, 0.0)
        - np.where((weather_conds == "сніг") & (traffic_index > 6.5), 4.5, 0.0)
        - np.where(cargo_types == "крихкий", 3.0, 0.0)
        - 0.0022 * cargo_weight_kg,
        13.5, 55.0,
    )
    drive_time_min = (distance_km / speed_kmh) * 60.0
    unloading_min = (
        10.0 + 0.0085 * cargo_weight_kg + 5.5 * (unloading_complexity - 1)
        + np.where(cargo_types == "рефрижератор", 6.5, 0.0)
        + np.where(cargo_types == "крихкий", 4.0, 0.0)
        - np.where(priority_levels == "експрес", 3.5, 0.0)
    )
    noise_std = 3.2 + 0.45 * traffic_index + np.where(weather_conds == "сніг", 5.5, np.where(weather_conds == "дощ", 2.0, 0.0))
    delivery_time_min = np.round(np.clip(drive_time_min + unloading_min + rng.normal(0, noise_std, size=n), 22.0, 360.0), 1)

    return pd.DataFrame({
        "order_id": [f"ORD-{10001 + i}" for i in range(n)],
        "distance_km": distance_km,
        "cargo_weight_kg": cargo_weight_kg,
        "cargo_type": cargo_types,
        "priority_level": priority_levels,
        "traffic_index": traffic_index,
        "weather_cond": weather_conds,
        "is_rush_hour": is_rush_hour,
        "unloading_complexity": unloading_complexity,
        "delivery_time_min": delivery_time_min,
    })


def make_pipeline(loss: str = "squared_error", quantile: float | None = None) -> Pipeline:
    pre = ColumnTransformer([
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CAT_COLS),
        ("num", "passthrough", NUM_COLS),
    ])
    kwargs = dict(
        loss=loss, max_iter=220, learning_rate=0.06, max_depth=6,
        min_samples_leaf=15, categorical_features=[0, 1, 2], random_state=42,
    )
    if quantile is not None:
        kwargs["quantile"] = quantile
    return Pipeline([("pre", pre), ("gbm", HistGradientBoostingRegressor(**kwargs))])


class LogiCoreAIEngineV2:
    """Фінальний інтегрований клас компонента К5 + трирівневих правил К6 (ПР-8)."""

    def __init__(self, mean_est, q10_est, q90_est, auto_conf: float = 0.85, reject_conf: float = 0.60):
        self.mean_est = mean_est
        self.q10_est = q10_est
        self.q90_est = q90_est
        self.auto_conf = auto_conf
        self.reject_conf = reject_conf

    @staticmethod
    def _normative_fallback_eta(distance_km: float, traffic_index: float | None = None) -> float:
        eff_speed = 38.0 if (traffic_index is None or traffic_index <= 5.0) else 26.0
        return round((float(distance_km) / eff_speed) * 60.0 + 18.0, 1)

    def evaluate_order(self, payload: dict) -> dict:
        required = FEATURES + ["order_id", "sla_limit_min"]
        missing = [k for k in required if k not in payload or payload[k] is None or (isinstance(payload[k], float) and np.isnan(payload[k]))]

        # 1. Перевірка пропусків (К2 -> Fallback у К3)
        if missing:
            fb_eta = self._normative_fallback_eta(payload.get("distance_km") or 30.0)
            return {
                "order_id": payload.get("order_id", "UNKNOWN"),
                "status": "REJECT_MISSING_DATA",
                "predicted_eta_min": fb_eta,
                "eta_interval": None,
                "recommended_route": "R1 (Нормативний маршрут)",
                "sla_risk_flag": "Невизначено (пропуски даних)",
                "confidence_score": 0.0,
                "decision_k6": "ВІДХИЛЕНО -> РЕЗЕРВНЕ ПРАВИЛО (Fallback у К3)",
                "note": f"Відсутні поля: {', '.join(missing)}"
            }

        # 2. Доменна перевірка ваги та категорій (усуває помилку №12 із ПР-7!)
        if (
            not (0 < float(payload["cargo_weight_kg"]) <= 2500.0)
            or payload["cargo_type"] not in VALID_CARGO_TYPES
            or payload["priority_level"] not in VALID_PRIORITIES
            or payload["weather_cond"] not in VALID_WEATHER
            or not (0.0 <= float(payload["traffic_index"]) <= 10.0)
        ):
            return {
                "order_id": payload["order_id"],
                "status": "REJECT_INVALID_DOMAIN",
                "predicted_eta_min": None,
                "eta_interval": None,
                "recommended_route": "Блоковано до виправлення заявки",
                "sla_risk_flag": "Невалідні параметри вантажу",
                "confidence_score": 0.0,
                "decision_k6": "ВІДХИЛЕНО -> ПОВЕРНЕННЯ ЗАЯВКИ В К1 (виправлення даних)",
                "note": "Вихід за допустимі межі ваги (≤2500 кг) або невідома категорія довідника"
            }

        # 3. Перевірка діапазону відстані 10–85 км (усуває помилку екстраполяції №10 із ПР-7!)
        dist = float(payload["distance_km"])
        if dist < 10.0 or dist > 85.0:
            fb_eta = self._normative_fallback_eta(dist, float(payload["traffic_index"]))
            sla_breach = fb_eta > float(payload["sla_limit_min"])
            return {
                "order_id": payload["order_id"],
                "status": "REJECT_OUT_OF_RANGE_DISTANCE",
                "predicted_eta_min": fb_eta,
                "eta_interval": None,
                "recommended_route": "R1 (Міжміський нормативний розрахунок)",
                "sla_risk_flag": "Ризик зриву SLA (резерв)" if sla_breach else "Потребує перевірки",
                "confidence_score": 0.0,
                "decision_k6": "ВІДХИЛЕНО ШІ -> FALLBACK У К3 + КОНТРОЛЬ ДИСПЕТЧЕРА (HITL)",
                "note": f"Відстань {dist} км поза навчальним доменом моделі (10–85 км)"
            }

        # 4. Інференс ML-моделей для маршруту R1 та альтернативного об'їзду R2 (з реальним трафіком R2 з API ЗС-2!)
        row_r1 = pd.DataFrame([{k: payload[k] for k in FEATURES}])
        eta_r1 = float(self.mean_est.predict(row_r1)[0])
        q10_r1 = float(self.q10_est.predict(row_r1)[0])
        q90_r1 = float(self.q90_est.predict(row_r1)[0])

        detour_traffic = payload.get("detour_traffic_index")
        if detour_traffic is None:
            detour_traffic = round(max(1.2, float(payload["traffic_index"]) - 3.2), 1)

        detour = dict(payload, distance_km=min(round(dist * 1.14, 1), 85.0), traffic_index=float(detour_traffic))
        row_r2 = pd.DataFrame([{k: detour[k] for k in FEATURES}])
        eta_r2 = float(self.mean_est.predict(row_r2)[0])
        q10_r2 = float(self.q10_est.predict(row_r2)[0])
        q90_r2 = float(self.q90_est.predict(row_r2)[0])

        if float(payload["traffic_index"]) >= 6.0 and eta_r2 < eta_r1 - 3.0:
            best_eta = round(eta_r2, 1)
            lo = round(min(q10_r2, best_eta - 5.0), 1)
            hi = round(max(q90_r2, best_eta + 5.0), 1)
            route_str = f"R2 (Об’їзд заторів, економія {round(eta_r1 - eta_r2, 1)} хв)"
        else:
            best_eta = round(eta_r1, 1)
            lo = round(min(q10_r1, best_eta - 5.0), 1)
            hi = round(max(q90_r1, best_eta + 5.0), 1)
            route_str = "R1 (Прямий основний маршрут)"

        rel_spread = (hi - lo) / max(best_eta, 25.0)
        ood = (
            (0.10 if payload["weather_cond"] == "сніг" else 0.0)
            + (0.06 if float(payload["traffic_index"]) >= 8.5 else 0.0)
            + (0.05 if float(payload["cargo_weight_kg"]) >= 1800 else 0.0)
            + (0.05 if payload["cargo_type"] == "рефрижератор" and payload["priority_level"] == "експрес" else 0.0)
        )
        conf = round(float(np.clip(1.02 - 0.52 * rel_spread - ood, 0.45, 0.96)), 2)

        sla_limit = float(payload["sla_limit_min"])
        diff_sla = round(best_eta - sla_limit, 1)
        if diff_sla > 0:
            sla_flag = f"Ризик зриву SLA (+{diff_sla} хв)"
        elif hi > sla_limit:
            sla_flag = f"Пограничний ризик SLA (Q90={hi} > {sla_limit})"
        else:
            sla_flag = "Норма"

        # 5. Трирівневий регламент прийняття рішень К6 (ПР-7)
        if conf < self.reject_conf:
            decision = "ВІДХИЛЕНО -> РЕЗЕРВНЕ ПРАВИЛО (Conf < 0,60)"
        elif (
            conf >= self.auto_conf
            and hi <= sla_limit
            and not (payload["weather_cond"] == "сніг" and payload["priority_level"] in {"експрес", "терміновий"})
        ):
            decision = "АВТОМАТИЧНО (К6 -> К3: затвердження рейсу)"
        else:
            decision = "ЛЮДИНА (HITL: перевірка диспетчером у К1)"

        return {
            "order_id": payload["order_id"],
            "status": "OK",
            "predicted_eta_min": best_eta,
            "eta_interval": [lo, hi],
            "recommended_route": route_str,
            "sla_risk_flag": sla_flag,
            "confidence_score": conf,
            "decision_k6": decision,
            "note": "У межах навчального домену"
        }


if __name__ == "__main__":
    df = load_or_generate_dataset()
    X_train, X_test, y_train, y_test = train_test_split(df[FEATURES], df["delivery_time_min"], test_size=0.20, random_state=42)

    m_mean = make_pipeline("squared_error").fit(X_train, y_train)
    m_q10 = make_pipeline("quantile", 0.10).fit(X_train, y_train)
    m_q90 = make_pipeline("quantile", 0.90).fit(X_train, y_train)

    y_pred = m_mean.predict(X_test)
    print(f"[LogiCore AI v2.0] Тестова вибірка (n={len(X_test)}): MAE={mean_absolute_error(y_test, y_pred):.2f} хв | RMSE={root_mean_squared_error(y_test, y_pred):.2f} хв | R2={r2_score(y_test, y_pred):.4f}\n")

    engine = LogiCoreAIEngineV2(m_mean, m_q10, m_q90)
    scenarios = [
        {"order_id": "ORD-10421", "distance_km": 38.0, "cargo_weight_kg": 420.5, "cargo_type": "звичайний", "priority_level": "звичайний", "traffic_index": 3.2, "weather_cond": "ясно", "is_rush_hour": 0, "unloading_complexity": 1, "sla_limit_min": 95},
        {"order_id": "ORD-10422", "distance_km": 48.0, "cargo_weight_kg": 85.0, "cargo_type": "крихкий", "priority_level": "терміновий", "traffic_index": 7.8, "weather_cond": "дощ", "is_rush_hour": 1, "unloading_complexity": 2, "sla_limit_min": 135},
        {"order_id": "ORD-10423", "distance_km": 58.0, "cargo_weight_kg": 1150.0, "cargo_type": "рефрижератор", "priority_level": "експрес", "traffic_index": 5.5, "weather_cond": "сніг", "is_rush_hour": 1, "unloading_complexity": 2, "sla_limit_min": 130},
        {"order_id": "ORD-10424", "distance_km": 28.0, "cargo_weight_kg": 260.0, "cargo_type": "звичайний", "priority_level": "звичайний", "traffic_index": 2.1, "weather_cond": "ясно", "is_rush_hour": 0, "unloading_complexity": 1, "sla_limit_min": 75},
        {"order_id": "ORD-10601", "distance_km": 52.0, "cargo_weight_kg": 640.0, "cargo_type": "звичайний", "priority_level": "звичайний", "traffic_index": 4.6, "weather_cond": "дощ", "is_rush_hour": 0, "unloading_complexity": 2, "sla_limit_min": 125},
        {"order_id": "ORD-10602", "distance_km": 64.0, "cargo_weight_kg": 780.0, "cargo_type": "звичайний", "priority_level": "терміновий", "traffic_index": 9.4, "weather_cond": "дощ", "is_rush_hour": 1, "unloading_complexity": 2, "sla_limit_min": 115},
        {"order_id": "ORD-10603", "distance_km": 74.0, "cargo_weight_kg": 2150.0, "cargo_type": "крихкий", "priority_level": "звичайний", "traffic_index": 8.9, "weather_cond": "сніг", "is_rush_hour": 1, "unloading_complexity": 3, "sla_limit_min": 240},
        {"order_id": "ORD-10604", "distance_km": 44.0, "cargo_weight_kg": None, "cargo_type": "звичайний", "priority_level": "звичайний", "traffic_index": None, "weather_cond": "ясно", "is_rush_hour": 0, "unloading_complexity": 1, "sla_limit_min": 100},
        {"order_id": "ORD-10605", "distance_km": 42.0, "cargo_weight_kg": 120.0, "cargo_type": "звичайний", "priority_level": "експрес", "traffic_index": 6.8, "weather_cond": "ясно", "is_rush_hour": 1, "unloading_complexity": 1, "sla_limit_min": 95},
        # 3 колишні проблемні кейси із ПР-7 — тепер безпечно перехоплюються правилами v2.0!
        {"order_id": "ORD-10606", "distance_km": 135.0, "cargo_weight_kg": 900.0, "cargo_type": "звичайний", "priority_level": "терміновий", "traffic_index": 4.5, "weather_cond": "ясно", "is_rush_hour": 0, "unloading_complexity": 2, "sla_limit_min": 175},
        {"order_id": "ORD-10607", "distance_km": 54.0, "cargo_weight_kg": 520.0, "cargo_type": "звичайний", "priority_level": "терміновий", "traffic_index": 7.6, "detour_traffic_index": 7.5, "weather_cond": "дощ", "is_rush_hour": 1, "unloading_complexity": 2, "sla_limit_min": 140},
        {"order_id": "ORD-10608", "distance_km": 40.0, "cargo_weight_kg": 8500.0, "cargo_type": "небезпечний ADR", "priority_level": "звичайний", "traffic_index": 3.5, "weather_cond": "ясно", "is_rush_hour": 0, "unloading_complexity": 2, "sla_limit_min": 110},
    ]

    res_df = pd.DataFrame([engine.evaluate_order(s) for s in scenarios])
    print("=== ПЕРЕВІРКА ІНТЕГРОВАНОГО РЕЛІЗУ v2.0 НА 12 КОНТРОЛЬНИХ СЦЕНАРІЯХ ===")
    print(res_df[["order_id", "status", "predicted_eta_min", "recommended_route", "sla_risk_flag", "confidence_score", "decision_k6"]].to_string(index=False))
