"""Rule-based material decision engine + system rule derived from the dataset.
Hard constraints (salinity / pH / temperature / component role) are engineering assumptions kept in
MATERIAL_RULES so they are explicit and editable. Ranking uses empirical corrosion rates from the CSV."""
import numpy as np
import pandas as pd
from services import data_service

# cost_index: relative material cost (engineering assumption, not from the dataset).
MATERIAL_RULES = {
    "Carbon Steel":           {"cost_index": 1.0, "max_salinity": 2.0, "min_ph": 7.0},
    "HDPE":                   {"cost_index": 1.4, "max_temp_C": 60, "piping_only": True},
    "Stainless Steel 316L":   {"cost_index": 3.0, "max_salinity": 10.0},
    "Copper Nickel":          {"cost_index": 4.0, "min_ph": 6.5},
    "Duplex Stainless Steel": {"cost_index": 4.5},
    "Titanium":               {"cost_index": 9.0},
}
WEIGHTS = {"corrosion": 0.5, "cost": 0.3, "resistance": 0.2}


def salinity_band(s):
    return "fresh(<2)" if s < 2 else "brackish(2-10)" if s < 10 else "saline(>=10)"


class MaterialEngine:
    def __init__(self, df=None):
        df = data_service.load_dataset() if df is None else df
        d = df.assign(band=df.salinity_g_per_kg.map(salinity_band))
        self.emp = d.groupby(["band", "material"]).corrosion_rate_mm_year.mean().to_dict()
        self.overall = d.groupby("material").corrosion_rate_mm_year.mean().to_dict()
        self.resistance = df.groupby("material").material_resistance.first().to_dict()
        self.system_rule = self._derive_system_rule(df)

    @staticmethod
    def _derive_system_rule(df):
        ns = df[df.water_type != "Seawater"]
        hyb = ns[ns.recommended_system == "Hybrid Cooling"].water_stress_index.max()
        cl = ns[ns.recommended_system == "Closed Loop Desalinated Cooling"].water_stress_index.min()
        return {"water_stress_threshold": round(float((hyb + cl) / 2), 2), "separable": bool(hyb <= cl),
                "hybrid_max": round(float(hyb), 2), "closed_loop_min": round(float(cl), 2)}

    def _reject_reason(self, m, r, component):
        rule = MATERIAL_RULES[m]
        if rule.get("max_salinity") is not None and r["salinity_g_per_kg"] > rule["max_salinity"]:
            return f"salinity {r['salinity_g_per_kg']:.1f} g/kg exceeds {rule['max_salinity']} g/kg limit (chloride attack)"
        if r["ph"] < rule.get("min_ph", -1):
            return f"pH {r['ph']:.1f} below minimum {rule['min_ph']}"
        if r["inlet_temp_C"] > rule.get("max_temp_C", 1e9):
            return f"inlet temperature above {rule['max_temp_C']} C limit"
        if rule.get("piping_only") and component == "heat_exchanger":
            return "poor thermal conductivity: suitable for piping only, not heat-exchanger surfaces"
        return None

    def recommend(self, row, component="heat_exchanger"):
        band = salinity_band(row["salinity_g_per_kg"])
        ok, rejected = [], {}
        for m in MATERIAL_RULES:
            why = self._reject_reason(m, row, component)
            (rejected.__setitem__(m, why) if why else ok.append(m))
        if not ok:
            return {"ranking": [], "rejected": rejected, "band": band}
        corr = {m: self.emp.get((band, m), self.overall[m]) for m in ok}
        cmax, cmin = max(corr.values()), min(corr.values())
        costs = {m: MATERIAL_RULES[m]["cost_index"] for m in ok}
        kmax, kmin = max(costs.values()), min(costs.values())
        norm = lambda v, lo, hi: 0.0 if hi == lo else (v - lo) / (hi - lo)
        rank = []
        for m in ok:
            score = (WEIGHTS["corrosion"] * (1 - norm(corr[m], cmin, cmax)) + WEIGHTS["cost"] * (1 - norm(costs[m], kmin, kmax))
                     + WEIGHTS["resistance"] * self.resistance[m])
            rank.append({"material": m, "score": round(score, 4), "empirical_corrosion_mm_year": round(corr[m], 4),
                         "cost_index": costs[m], "resistance": self.resistance[m]})
        rank.sort(key=lambda x: -x["score"])
        return {"ranking": rank, "rejected": rejected, "band": band}

    def reference_label(self, row):
        """What the dataset's own recommended_material column would say (rule on water_type only)."""
        return "Titanium" if row["water_type"] == "Seawater" else "Stainless Steel 316L"

    def system_reference(self, row, water_stress_index):
        if row["water_type"] == "Seawater":
            return "Closed Loop Seawater Heat Exchanger"
        t = self.system_rule["water_stress_threshold"]
        return "Closed Loop Desalinated Cooling" if water_stress_index > t else "Hybrid Cooling"
