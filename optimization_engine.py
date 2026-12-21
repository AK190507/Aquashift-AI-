"""Cooling-system comparison on NORMALISED, matched operating scenarios + weighted multi-criteria ranking.
Rows are filtered to the user's operating window (location / ambient / load) and every metric is expressed per
kW of IT load, so different system sizes are comparable. Window widens until each option has >= MIN_ROWS."""
import numpy as np
import pandas as pd
from services import data_service
from services.recommendation_engine import salinity_band

MIN_ROWS = 40
# The dataset has 5 cooling_type values; options map onto cooling_type x water_type (documented in README).
OPTIONS = {
    "Seawater cooling":          {"cooling_type": "Seawater Heat Exchanger", "water_types": ["Seawater"]},
    "Desalinated-water cooling": {"cooling_type": "Closed Loop", "water_types": ["Desalinated"]},
    "Closed-loop cooling":       {"cooling_type": "Closed Loop", "water_types": ["Freshwater"]},
    "Hybrid cooling":            {"cooling_type": "Hybrid Cooling", "water_types": ["Freshwater", "Desalinated"]},
    "Direct liquid cooling":     {"cooling_type": "Direct Liquid Cooling", "water_types": ["Freshwater", "Desalinated"]},
    "Chilled-water cooling":     {"cooling_type": "Chilled Water", "water_types": ["Freshwater", "Desalinated"]},
}
# metric -> (label, lower_is_better); used for scoring
CRITERIA = {"energy": ("cooling_kW_per_IT_kW", True), "water": ("water_L_per_MWh_IT", True),
            "corrosion": ("corrosion_rate_mm_year", True), "cost": ("operating_cost_per_IT_kW", True),
            "carbon": ("carbon_t_per_IT_kW", True), "sustainability": ("sustainability_score", False)}
DEFAULT_WEIGHTS = {"energy": .2, "water": .15, "corrosion": .15, "cost": .2, "carbon": .15, "sustainability": .15}


class OptimizationEngine:
    def __init__(self, material_engine, df=None):
        df = data_service.load_dataset() if df is None else df
        d = df.copy(); it = d.it_power_kW
        d["cooling_kW_per_IT_kW"] = d.cooling_power_kW / it
        d["water_L_per_MWh_IT"] = d.wue_L_kWh            # column is already L/MWh
        d["operating_cost_per_IT_kW"] = d.annual_operating_cost / it
        d["maintenance_cost_per_IT_kW"] = d.maintenance_cost / it
        d["carbon_t_per_IT_kW"] = d.annual_carbon_emissions_tonnes / it
        self.df, self.mat = d, material_engine

    def _window(self, g, ambient, load, widen):
        return g[(g.ambient_temp_C.sub(ambient).abs() <= 4 * widen) & (g.server_load_percent.sub(load).abs() <= 12 * widen)]

    def compare(self, scenario):
        """scenario: it_power_kW (required), ambient_temp_C, server_load_percent, location (optional)"""
        try:
            it = float(scenario["it_power_kW"])
        except (KeyError, TypeError, ValueError):
            raise ValueError("'it_power_kW' (number) is required.")
        if not 1 <= it <= 100000:
            raise ValueError("'it_power_kW' must be between 1 and 100000.")
        amb = float(scenario.get("ambient_temp_C", self.df.ambient_temp_C.median()))
        load = float(scenario.get("server_load_percent", self.df.server_load_percent.median()))
        loc = scenario.get("location") or None
        if loc and loc not in set(self.df.location):
            raise ValueError(f"Unknown location {loc!r}.")
        base = self.df[self.df.location == loc] if loc else self.df
        results, windows = {}, {}
        for name, o in OPTIONS.items():
            g = base[(base.cooling_type == o["cooling_type"]) & base.water_type.isin(o["water_types"])]
            for widen in (1, 2, 3, 5, 100):
                w = self._window(g, amb, load, widen)
                if len(w) >= MIN_ROWS: break
            windows[name] = widen
            # material: engine's best allowed material for this option's typical water, then use matching rows
            sal = float(w.salinity_g_per_kg.median())
            rec = self.mat.recommend({"salinity_g_per_kg": sal, "ph": float(w.ph.median()), "inlet_temp_C": float(w.inlet_temp_C.median())})
            best = rec["ranking"][0]["material"] if rec["ranking"] else None
            wm = w[w.material == best] if best else w
            if len(wm) < 10: wm = w
            m = wm.median(numeric_only=True)
            cool = m.cooling_kW_per_IT_kW * it
            results[name] = {
                "rows_used": int(len(w)), "rows_used_for_material_metrics": int(len(wm)),
                "recommended_material": best, "compatible_materials": [x["material"] for x in rec["ranking"]],
                "cooling_kW_per_IT_kW": m.cooling_kW_per_IT_kW, "cooling_power_kW": cool, "total_power_kW": it + cool,
                "water_L_per_MWh_IT": m.water_L_per_MWh_IT, "water_L_hr": m.water_L_per_MWh_IT * it / 1000,
                "pue": w.pue.median(), "wue_L_per_kWh": w.water_L_per_MWh_IT.median() / 1000, "cop": w.cop.median(),
                "corrosion_rate_mm_year": m.corrosion_rate_mm_year, "material_compatibility_score": m.material_compatibility_score,
                "maintenance_cost_per_IT_kW": w.maintenance_cost_per_IT_kW.median(),
                "maintenance_cost_year": w.maintenance_cost_per_IT_kW.median() * it,
                "operating_cost_per_IT_kW": w.operating_cost_per_IT_kW.median(),
                "operating_cost_year": w.operating_cost_per_IT_kW.median() * it,
                "carbon_t_per_IT_kW": w.carbon_t_per_IT_kW.median(), "carbon_t_year": w.carbon_t_per_IT_kW.median() * it,
                "sustainability_score": w.sustainability_score.median()}
        return {"scenario": {"it_power_kW": it, "ambient_temp_C": amb, "server_load_percent": load, "location": loc},
                "window_multiplier_used": windows, "options": data_service.clean(results),
                "method": "Medians of matched dataset rows (ambient +/-4C, load +/-12pts, widened until >=40 rows), expressed per IT kW and scaled to the given IT power. Corrosion/compatibility use rows with the engine-recommended material."}

    def rank(self, comparison, weights=None):
        w = {**DEFAULT_WEIGHTS, **(weights or {})}
        bad = [k for k in w if k not in CRITERIA]
        if bad: raise ValueError(f"Unknown weight(s) {bad}; allowed: {list(CRITERIA)}")
        tot = sum(max(0, float(v)) for v in w.values())
        if tot <= 0: raise ValueError("At least one weight must be > 0.")
        w = {k: max(0, float(v)) / tot for k, v in w.items()}
        opts = comparison["options"]; names = list(opts)
        score = dict.fromkeys(names, 0.0)
        for crit, (col, low_better) in CRITERIA.items():
            vals = np.array([opts[n][col] for n in names], float)
            span = vals.max() - vals.min()
            norm = np.zeros_like(vals) if span == 0 else (vals - vals.min()) / span
            if low_better: norm = 1 - norm
            for n, v in zip(names, norm): score[n] += w[crit] * v
        ranking = sorted(({"option": n, "score": round(float(100 * s), 2)} for n, s in score.items()), key=lambda x: -x["score"])
        return {"weights": w, "ranking": ranking, "best": ranking[0]["option"]}

    def recommend(self, scenario, weights=None):
        cmp_ = self.compare(scenario); rk = self.rank(cmp_, weights)
        best = cmp_["options"][rk["best"]]
        return {"comparison": cmp_, "ranking": rk, "recommended_configuration": {
            "cooling_system": rk["best"], "material": best["recommended_material"],
            "expected_cooling_power_kW": best["cooling_power_kW"], "expected_pue": best["pue"],
            "expected_operating_cost_year": best["operating_cost_year"], "expected_carbon_t_year": best["carbon_t_year"]}}
