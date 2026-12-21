"""Inference: validates input, applies the SAME saved pipelines used in training, returns predictions."""
import json
import joblib, numpy as np, pandas as pd
import config
from services import data_service
from services.schema import CATEGORICAL, NUMERIC_RANGES, INPUT_FEATURES, REQUIRED

MODEL_FILES = {"energy": "energy_model.joblib", "water": "water_model.joblib",
               "efficiency": "efficiency_model.joblib", "corrosion_risk": "corrosion_risk_model.joblib",
               "corrosion_rate": "corrosion_rate_model.joblib"}


class ValidationError(ValueError):
    def __init__(self, errors):
        super().__init__("; ".join(errors)); self.errors = errors


class ModelNotAvailable(RuntimeError):
    pass


class PredictionService:
    def __init__(self, material_engine):
        self.models, self.metrics = {}, {}
        self.material_engine = material_engine
        self.defaults = data_service.defaults()
        self.train_ranges = data_service.training_ranges()
        self.load()

    def load(self):
        self.models.clear()
        for k, f in MODEL_FILES.items():
            p = config.MODELS_DIR / f
            if p.exists():
                self.models[k] = joblib.load(p)
        mp = config.MODELS_DIR / "metrics.json"
        self.metrics = json.loads(mp.read_text()) if mp.exists() else {}

    @property
    def missing(self):
        return [k for k in MODEL_FILES if k not in self.models]

    def _need(self, *names):
        miss = [n for n in names if n not in self.models]
        if miss:
            raise ModelNotAvailable(f"Model file(s) missing for: {', '.join(miss)}. Run train.bat (python train_models.py) first.")

    # ---------------- validation / frame building
    def prepare(self, payload):
        if not isinstance(payload, dict):
            raise ValidationError(["Request body must be a JSON object."])
        errors, warnings, assumed, row = [], [], {}, {}
        for f in REQUIRED:
            if payload.get(f) in (None, ""):
                errors.append(f"Missing required field '{f}'.")
        for f in INPUT_FEATURES:
            v = payload.get(f)
            if v in (None, ""):
                if f in REQUIRED:
                    continue
                v = self.defaults[f]; assumed[f] = v
            if f in CATEGORICAL:
                if v not in CATEGORICAL[f]:
                    errors.append(f"'{f}' must be one of {CATEGORICAL[f]} (got {v!r}).")
            else:
                try:
                    v = float(v)
                except (TypeError, ValueError):
                    errors.append(f"'{f}' must be a number (got {v!r})."); continue
                lo, hi = NUMERIC_RANGES[f]
                if not np.isfinite(v) or not lo <= v <= hi:
                    errors.append(f"'{f}' must be between {lo} and {hi} (got {v}).")
                else:
                    tlo, thi = self.train_ranges[f]
                    if not tlo <= v <= thi:
                        warnings.append(f"'{f}'={v} is outside the training range [{tlo:.1f}, {thi:.1f}]; prediction is an extrapolation.")
            row[f] = v
        if errors:
            raise ValidationError(errors)
        s, wt = row["salinity_g_per_kg"], row["water_type"]
        if (wt == "Seawater") != (s >= 20):
            warnings.append(f"salinity {s} g/kg is unusual for water_type '{wt}' (dataset: desalinated <=1, fresh <=2, seawater 30-42).")
        return pd.DataFrame([row])[INPUT_FEATURES], row, assumed, warnings

    def _envelope(self, row, assumed, warnings):
        return {"inputs": row, "assumed_defaults": assumed, "warnings": warnings}

    # ---------------- predictions
    def energy(self, payload):
        self._need("energy"); X, row, a, w = self.prepare(payload)
        cool = float(self.models["energy"].predict(X)[0]); it = row["it_power_kW"]
        return {**self._envelope(row, a, w), "cooling_power_kW": round(cool, 2),
                "total_power_kW": round(it + cool, 2), "pue_estimate": round((it + cool) / it, 4),
                "cop_estimate": round(it / cool, 3),
                "note": "total = IT + predicted cooling; PUE and COP are arithmetic derivations, not separate model outputs."}

    def water(self, payload):
        self._need("water"); X, row, a, w = self.prepare(payload)
        wl = float(self.models["water"].predict(X)[0]); it = row["it_power_kW"]
        return {**self._envelope(row, a, w), "water_consumption_L_hr": round(wl, 3),
                "wue_L_per_kWh": round(wl / it, 5), "wue_dataset_units_L_per_MWh": round(1000 * wl / it, 3),
                "annual_water_m3": round(wl * config.HOURS_PER_YEAR / 1000, 1)}

    def efficiency(self, payload):
        self._need("efficiency"); X, row, a, w = self.prepare(payload)
        e = float(self.models["efficiency"].predict(X)[0])
        r2 = self.metrics.get("models", {}).get("efficiency", {}).get("test", {}).get("r2")
        return {**self._envelope(row, a, w), "cooling_efficiency_percent": round(e, 2),
                "model_test_r2_simulated": None if r2 is None else round(r2, 3),
                "note": "Low R2 means site inputs explain little of this simulated column; treat as indicative."}

    def corrosion(self, payload):
        self._need("corrosion_risk", "corrosion_rate"); X, row, a, w = self.prepare(payload)
        clf = self.models["corrosion_risk"]
        proba = clf.predict_proba(X)[0]
        probs = {c: round(float(p), 4) for c, p in zip(clf.classes_, proba)}
        mats = self.material_engine.recommend(row)
        return {**self._envelope(row, a, w), "corrosion_risk": max(probs, key=probs.get), "risk_probabilities": probs,
                "corrosion_rate_mm_year": round(float(self.models["corrosion_rate"].predict(X)[0]), 4),
                "compatible_materials": [m["material"] for m in mats["ranking"]],
                "rejected_materials": mats["rejected"], "selected_material_compatible": row["material"] in
                [m["material"] for m in mats["ranking"]]}

    def predict_all(self, payload):
        return {"energy": self.energy(payload), "water": self.water(payload),
                "efficiency": self.efficiency(payload), "corrosion": self.corrosion(payload)}
