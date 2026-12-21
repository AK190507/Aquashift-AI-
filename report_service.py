"""CSV and PDF report generation (all numbers from the dataset / saved model metrics / live comparison)."""
import io
from datetime import datetime
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
import config
from services import data_service


def cooling_summary_df():
    df = data_service.load_dataset()
    g = df.groupby("cooling_type")
    out = g.agg(records=("record_id", "count"), cooling_power_kW=("cooling_power_kW", "mean"),
                total_power_kW=("total_power_kW", "mean"), water_L_hr=("water_consumption_L_hr", "mean"),
                pue=("pue", "mean"), cop=("cop", "mean"), corrosion_rate_mm_year=("corrosion_rate_mm_year", "mean"),
                maintenance_cost=("maintenance_cost", "mean"), annual_operating_cost=("annual_operating_cost", "mean"),
                carbon_t_year=("annual_carbon_emissions_tonnes", "mean"), sustainability=("sustainability_score", "mean"))
    out.insert(5, "wue_L_per_kWh", g.wue_L_kWh.mean() / 1000)
    return out.round(4).reset_index()


def comparison_df(cmp_):
    rows = []
    for name, o in cmp_["options"].items():
        rows.append({"option": name, **{k: v for k, v in o.items() if not isinstance(v, list)}})
    return pd.DataFrame(rows)


def csv_bytes(section="cooling_summary", comparison=None):
    if section == "comparison" and comparison:
        df = comparison_df(comparison)
    elif section == "dataset_summary":
        s = data_service.summary()
        df = pd.DataFrame([{"metric": k, "value": v} for k, v in s.items() if not isinstance(v, dict)])
    else:
        df = cooling_summary_df()
    return df.to_csv(index=False).encode("utf-8")


def _table(data, widths=None, font=7):
    t = Table(data, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0b5c7a")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                           ("FONTSIZE", (0, 0), (-1, -1), font), ("GRID", (0, 0), (-1, -1), .25, colors.grey),
                           ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef5f8")])]))
    return t


def pdf_bytes(metrics=None, comparison=None, ranking=None):
    buf = io.BytesIO(); st = getSampleStyleSheet()
    doc = SimpleDocTemplate(buf, pagesize=landscape(A4), leftMargin=24, rightMargin=24, topMargin=24, bottomMargin=24)
    s = data_service.summary(); q = data_service.build_quality_report()
    el = [Paragraph("AquaShift AI - Cooling Decision Report", st["Title"]),
          Paragraph(datetime.now().strftime("Generated %Y-%m-%d %H:%M"), st["Normal"]), Spacer(1, 8),
          Paragraph("Dataset overview", st["Heading2"]),
          _table([["Records", "Avg cooling kW", "Avg water L/hr", "Avg PUE", "Avg WUE L/kWh", "Avg COP"],
                  [s["records"], round(s["avg_cooling_power_kW"], 1), round(s["avg_water_consumption_L_hr"], 1),
                   round(s["avg_pue"], 3), round(s["avg_wue_L_per_kWh"], 3), round(s["avg_cop"], 2)]], font=8),
          Spacer(1, 4), Paragraph(f"Corrosion distribution: {s['corrosion_distribution']}. "
                                  f"Data origin: {s['data_origin']} (simulated - not real-world measurements).", st["Normal"]),
          Spacer(1, 8), Paragraph("Cooling type summary (dataset means)", st["Heading2"])]
    d = cooling_summary_df()
    el.append(_table([list(d.columns)] + d.round(2).values.tolist()))
    if comparison:
        el += [Spacer(1, 8), Paragraph("Scenario comparison (normalised per IT kW, scaled to scenario)", st["Heading2"]),
               Paragraph(str(comparison["scenario"]), st["Normal"])]
        cols = ["cooling_power_kW", "pue", "wue_L_per_kWh", "cop", "corrosion_rate_mm_year", "maintenance_cost_year",
                "operating_cost_year", "carbon_t_year", "sustainability_score", "recommended_material"]
        rows = [["option"] + cols] + [[n] + [round(o[c], 3) if isinstance(o[c], float) else o[c] for c in cols]
                                       for n, o in comparison["options"].items()]
        el.append(_table(rows, font=6.5))
        if ranking:
            el += [Spacer(1, 4), Paragraph("Ranking: " + "; ".join(f"{r['option']} ({r['score']})" for r in ranking["ranking"]), st["Normal"])]
    if metrics and metrics.get("models"):
        el += [Spacer(1, 8), Paragraph("Model performance (SIMULATED data)", st["Heading2"]),
               Paragraph(config.SIMULATED_NOTICE, st["Normal"])]
        rows = [["model", "target", "algorithm", "R2 / accuracy", "RMSE / macro-F1"]]
        for k, m in metrics["models"].items():
            t = m["test"]
            rows.append([k, m["target"], m["selected"], round(t.get("r2", t.get("accuracy")), 4), round(t.get("rmse", t.get("macro_f1")), 4)])
        el.append(_table(rows, font=8))
    el += [Spacer(1, 8), Paragraph("Data-quality findings", st["Heading2"])] + [Paragraph("- " + f, st["Normal"]) for f in q["findings"]]
    doc.build(el)
    return buf.getvalue()
