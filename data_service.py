"""Dataset loading, validation/quality report, summaries and analytics (all from the real CSV)."""
import hashlib, json
from functools import lru_cache
import numpy as np
import pandas as pd
import config
from services.schema import CATEGORICAL, NUMERIC_RANGES

EXPECTED_MIN_COLS = 40


class DatasetError(RuntimeError):
    pass


def file_sha256(path=config.DATA_PATH):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@lru_cache(maxsize=1)
def load_dataset():
    """Read-only load of the ORIGINAL csv. Callers must .copy() before mutating."""
    if not config.DATA_PATH.exists():
        raise DatasetError(f"Dataset not found at {config.DATA_PATH}. Place AquaShift_AI_Master_Dataset.csv in data/.")
    df = pd.read_csv(config.DATA_PATH)
    if df.shape[1] < EXPECTED_MIN_COLS:
        raise DatasetError(f"Unexpected schema: {df.shape[1]} columns (expected ~45).")
    return df


def _num(x):
    if isinstance(x, (np.floating, float)):
        return None if (np.isnan(x) or np.isinf(x)) else round(float(x), 4)
    if isinstance(x, (np.integer,)):
        return int(x)
    return x


def clean(obj):
    """Make anything JSON-safe (no NaN/inf)."""
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    return _num(obj)


# ---------------------------------------------------------------- quality report
def build_quality_report(df=None):
    df = load_dataset() if df is None else df
    num = df.select_dtypes("number")
    r = {"shape": list(df.shape), "sha256": file_sha256(), "columns": list(df.columns)}
    r["missing_values"] = {c: int(v) for c, v in df.isna().sum().items() if v}
    r["duplicate_rows"] = int(df.duplicated().sum())
    r["duplicate_rows_ignoring_record_id"] = int(df.drop(columns="record_id").duplicated().sum())
    r["dtypes"] = {c: str(t) for c, t in df.dtypes.items()}
    r["provenance"] = {"data_origin_counts": df["data_origin"].value_counts().to_dict(),
                       "real_world_data": bool((df["data_origin"] != "Simulated_Engineering").any()),
                       "note": "Every record is simulator-generated; there is no measured/real-world ground truth."}
    # numeric range validation (physical plausibility for model inputs + sanity bounds for outputs)
    bounds = {**NUMERIC_RANGES, "pue": (1, 3), "cop": (0, 20), "cooling_efficiency_percent": (0, 100),
              "corrosion_rate_mm_year": (0, 5), "sustainability_score": (0, 100),
              "material_compatibility_score": (0, 100), "material_resistance": (0, 1)}
    r["range_violations"] = {c: int(((df[c] < lo) | (df[c] > hi)).sum()) for c, (lo, hi) in bounds.items()
                             if ((df[c] < lo) | (df[c] > hi)).any()}
    r["categorical_validation"] = {
        c: {"unexpected_values": sorted(set(df[c].unique()) - set(v)), "counts": df[c].value_counts().to_dict()}
        for c, v in CATEGORICAL.items()}
    q1, q3 = num.quantile(.25), num.quantile(.75)
    iqr = q3 - q1
    out = ((num < q1 - 3 * iqr) | (num > q3 + 3 * iqr)).sum()
    r["outliers_3xIQR"] = {c: int(v) for c, v in out.items() if v and c != "record_id"}
    r["constant_columns"] = [c for c in df.columns if df[c].nunique() == 1]
    # internal-consistency / leakage findings
    chk = {}
    chk["total_power = it + cooling (max abs err)"] = float((df.total_power_kW - df.it_power_kW - df.cooling_power_kW).abs().max())
    chk["pue = total/it (max abs err)"] = float((df.pue - df.total_power_kW / df.it_power_kW).abs().max())
    chk["corr(cop, it/cooling)"] = float(np.corrcoef(df.cop, df.it_power_kW / df.cooling_power_kW)[0, 1])
    chk["corr(cooling_efficiency_percent, pue)"] = float(df.cooling_efficiency_percent.corr(df.pue))
    chk["maintenance_priority identical to corrosion_risk"] = bool((df.maintenance_priority == df.corrosion_risk).all())
    chk["wue_L_kWh / (water_L_hr / it_kW) mean"] = float((df.wue_L_kWh / (df.water_consumption_L_hr / df.it_power_kW)).mean())
    chk["corrosion_risk thresholds (mm/yr)"] = {k: [float(v.min()), float(v.max())]
                                                for k, v in df.groupby("corrosion_risk").corrosion_rate_mm_year}
    chk["material independent of water_type (max share deviation from 1/6)"] = float(
        (pd.crosstab(df.water_type, df.material, normalize="index") - 1 / 6).abs().max().max())
    chk["sustainability_score == 0 rows"] = int((df.sustainability_score == 0).sum())
    chk["material_compatibility_score == 0 rows"] = int((df.material_compatibility_score == 0).sum())
    r["consistency_checks"] = chk
    r["findings"] = [
        "All rows are Simulated_Engineering: model metrics reflect the simulator, not real-world performance.",
        "wue_L_kWh is ~1000 x (water_consumption_L_hr / it_power_kW): the column is effectively L/MWh. "
        "AquaShift reports WUE in L/kWh = column / 1000.",
        "total_power_kW, pue, cop and cooling_efficiency_percent are deterministic functions of the targets "
        "(or of each other) and are excluded from all predictors.",
        "maintenance_priority duplicates corrosion_risk exactly; corrosion_risk is a threshold on corrosion_rate_mm_year.",
        "material is assigned independently of site/water conditions, so it is not predictable from them; "
        "recommended_material depends only on water_type and recommended_system only on water_type + water_stress_index.",
        "desalination_energy_kWh is constant 0 and is ignored.",
        "sustainability_score and material_compatibility_score contain clipped zeros (see counts).",
        "Only 5 cooling_type values exist; the 6 comparison options are mapped onto cooling_type x water_type (see README).",
    ]
    return clean(r)


def write_quality_report():
    rep = build_quality_report()
    config.REPORTS_DIR.mkdir(exist_ok=True)
    (config.REPORTS_DIR / "dataset_quality_report.json").write_text(json.dumps(rep, indent=2))
    md = ["# AquaShift AI - Dataset Quality Report", f"- Shape: {rep['shape']}", f"- SHA-256: `{rep['sha256']}`",
          f"- Missing values: {rep['missing_values'] or 'none'}", f"- Duplicate rows: {rep['duplicate_rows']}",
          f"- Provenance: {rep['provenance']['data_origin_counts']}",
          f"- Range violations: {rep['range_violations'] or 'none'}",
          f"- Constant columns: {rep['constant_columns']}", "", "## Findings"] + [f"- {f}" for f in rep["findings"]]
    md += ["", "## Outliers (3xIQR)"] + [f"- {k}: {v}" for k, v in rep["outliers_3xIQR"].items()]
    (config.REPORTS_DIR / "dataset_quality_report.md").write_text("\n".join(md))
    return rep


# ---------------------------------------------------------------- summaries
def summary(df=None):
    df = load_dataset() if df is None else df
    return clean({
        "records": len(df), "columns": df.shape[1], "data_origin": df.data_origin.value_counts().to_dict(),
        "avg_cooling_power_kW": df.cooling_power_kW.mean(), "avg_total_power_kW": df.total_power_kW.mean(),
        "avg_water_consumption_L_hr": df.water_consumption_L_hr.mean(), "avg_pue": df.pue.mean(),
        "avg_wue_L_per_kWh": df.wue_L_kWh.mean() / 1000.0, "avg_cop": df.cop.mean(),
        "corrosion_distribution": df.corrosion_risk.value_counts().to_dict(),
        "water_type_distribution": df.water_type.value_counts().to_dict(),
        "cooling_type_distribution": df.cooling_type.value_counts().to_dict(),
        "note": "WUE shown in L/kWh (dataset column wue_L_kWh is in L/MWh).",
    })


def preview(n=20, offset=0):
    df = load_dataset()
    n = max(1, min(int(n), 200)); offset = max(0, int(offset))
    return clean({"total": len(df), "offset": offset, "limit": n,
                  "columns": list(df.columns), "rows": df.iloc[offset:offset + n].to_dict("records")})


def defaults(df=None):
    """Dataset medians / modes used when an optional input is omitted (always reported to the caller)."""
    df = load_dataset() if df is None else df
    d = {c: round(float(df[c].median()), 3) for c in NUMERIC_RANGES}
    d.update({"location": df.location.mode()[0], "climate": df.climate.mode()[0]})
    return d


def training_ranges(df=None):
    df = load_dataset() if df is None else df
    return {c: (float(df[c].min()), float(df[c].max())) for c in NUMERIC_RANGES}


def analytics(metrics=None):
    df = load_dataset()
    g = df.groupby("cooling_type")
    by_cool = g.agg(cooling_power_kW=("cooling_power_kW", "mean"), water_L_hr=("water_consumption_L_hr", "mean"),
                    pue=("pue", "mean"), cop=("cop", "mean"), corrosion_rate=("corrosion_rate_mm_year", "mean"),
                    operating_cost=("annual_operating_cost", "mean"), carbon_t=("annual_carbon_emissions_tonnes", "mean"),
                    sustainability=("sustainability_score", "mean"), n=("record_id", "count")).round(3)
    by_cool["wue_L_per_kWh"] = (g.wue_L_kWh.mean() / 1000).round(4)
    pue_hist, edges = np.histogram(df.pue, bins=20)
    samp = df.sample(500, random_state=1)
    risk_by_mat = pd.crosstab(df.material, df.corrosion_risk, normalize="index").round(4)
    return clean({
        "corrosion_distribution": df.corrosion_risk.value_counts().to_dict(),
        "by_cooling_type": by_cool.to_dict("index"),
        "by_location": df.groupby("location")[["total_power_kW", "pue", "water_consumption_L_hr"]].mean().round(3).to_dict("index"),
        "corrosion_rate_by_material": df.groupby("material").corrosion_rate_mm_year.mean().round(4).to_dict(),
        "corrosion_rate_by_water_type": df.groupby("water_type").corrosion_rate_mm_year.mean().round(4).to_dict(),
        "risk_share_by_material": risk_by_mat.to_dict("index"),
        "pue_histogram": {"counts": pue_hist.tolist(), "edges": [round(float(e), 4) for e in edges]},
        "scatter_it_vs_cooling": {"x": samp.it_power_kW.round(1).tolist(), "y": samp.cooling_power_kW.round(1).tolist()},
        "model_metrics": metrics, "simulated_notice": config.SIMULATED_NOTICE,
    })
