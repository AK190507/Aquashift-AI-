"""AquaShift AI - Flask application.   Run:  python app.py   ->  http://127.0.0.1:5000"""
import logging, sys
from flask import Flask, Response, jsonify, render_template, request
import config
from services import data_service, report_service
from services.optimization_engine import OPTIONS, OptimizationEngine, CRITERIA
from services.prediction_service import ModelNotAvailable, PredictionService, ValidationError
from services.recommendation_engine import MaterialEngine
from services.schema import CATEGORICAL, NUMERIC_RANGES, REQUIRED

log = logging.getLogger("aquashift")


def create_app():
    app = Flask(__name__)
    app.json.sort_keys = False
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    df = data_service.load_dataset()                      # raises DatasetError with a clear message if missing
    mat = MaterialEngine(df); opt = OptimizationEngine(mat, df); pred = PredictionService(mat)
    if pred.missing:
        log.warning("Missing model files: %s - run train.bat. Prediction endpoints will return 503.", pred.missing)

    def body():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            raise ValidationError(["Send a JSON object with Content-Type: application/json."])
        return data

    # ---------------- errors
    @app.errorhandler(ValidationError)
    def _val(e): return jsonify(error="validation_error", messages=e.errors), 422
    @app.errorhandler(ModelNotAvailable)
    def _mna(e): return jsonify(error="model_unavailable", message=str(e)), 503
    @app.errorhandler(ValueError)
    def _ve(e): return jsonify(error="bad_request", message=str(e)), 400
    @app.errorhandler(404)
    def _404(e): return jsonify(error="not_found", message="Unknown route."), 404
    @app.errorhandler(405)
    def _405(e): return jsonify(error="method_not_allowed", message="Wrong HTTP method for this route."), 405
    @app.errorhandler(Exception)
    def _500(e):
        log.exception("Unhandled error")
        return jsonify(error="internal_error", message="Unexpected server error; see server log."), 500

    # ---------------- pages / meta
    @app.get("/")
    def index(): return render_template("index.html")

    @app.get("/health")
    def health():
        return jsonify(status="ok" if not pred.missing else "degraded", records=len(df),
                       models_loaded=sorted(pred.models), models_missing=pred.missing, debug=config.DEBUG)

    @app.get("/api/schema")
    def schema():
        return jsonify(categorical=CATEGORICAL, numeric_ranges=NUMERIC_RANGES, required=REQUIRED, defaults=pred.defaults,
                       training_ranges=pred.train_ranges, comparison_options=list(OPTIONS), criteria=list(CRITERIA))

    # ---------------- dataset
    @app.get("/api/dataset/summary")
    def ds_summary(): return jsonify(data_service.summary(df))

    @app.get("/api/dataset/preview")
    def ds_preview():
        try:
            return jsonify(data_service.preview(request.args.get("limit", 20), request.args.get("offset", 0)))
        except ValueError:
            raise ValueError("limit and offset must be integers.")

    @app.get("/api/dataset/quality")
    def ds_quality(): return jsonify(data_service.build_quality_report(df))

    @app.get("/api/analytics")
    def analytics(): return jsonify(data_service.analytics(pred.metrics))

    # ---------------- predictions
    @app.post("/api/predict/energy")
    def p_energy(): return jsonify(pred.energy(body()))
    @app.post("/api/predict/water")
    def p_water(): return jsonify(pred.water(body()))
    @app.post("/api/predict/corrosion")
    def p_corr(): return jsonify(pred.corrosion(body()))
    @app.post("/api/predict/efficiency")
    def p_eff(): return jsonify(pred.efficiency(body()))
    @app.post("/api/predict/all")
    def p_all(): return jsonify(pred.predict_all(body()))

    # ---------------- recommendation / comparison
    @app.post("/api/recommend")
    def recommend():
        d = body(); _, row, assumed, warns = pred.prepare(d)
        wsi = d.get("water_stress_index")
        wsi = float(wsi) if wsi not in (None, "") else float(df.water_stress_index.median())
        mats = mat.recommend(row, d.get("component", "heat_exchanger"))
        scen = {k: d.get(k) for k in ("it_power_kW", "ambient_temp_C", "server_load_percent", "location") if d.get(k) not in (None, "")}
        scen.setdefault("location", row["location"]); scen.setdefault("it_power_kW", row["it_power_kW"])
        opt_res = opt.recommend(scen, d.get("weights"))
        return jsonify(material={"recommended": mats["ranking"][0]["material"] if mats["ranking"] else None, **mats,
                                 "dataset_reference_label": mat.reference_label(row),
                                 "note": "Ranking = engine score (empirical corrosion, cost index, resistance) after hard constraints; "
                                         "dataset_reference_label is the simulator's own rule (water_type only)."},
                       system_reference={"recommended_system": mat.system_reference(row, wsi), "water_stress_index_used": wsi,
                                         "rule": mat.system_rule},
                       optimized=opt_res, assumed_defaults=assumed, warnings=warns)

    @app.post("/api/compare")
    def compare():
        d = body(); res = opt.compare(d); res["ranking"] = opt.rank(res, d.get("weights")); return jsonify(res)

    # ---------------- reports
    def _scenario_from_args():
        a = request.args
        if "it_power_kW" not in a: return None, None
        sc = {k: a[k] for k in ("it_power_kW", "ambient_temp_C", "server_load_percent", "location") if a.get(k)}
        c = opt.compare(sc); return c, opt.rank(c)

    @app.get("/api/reports/csv")
    def rep_csv():
        section = request.args.get("section", "cooling_summary")
        if section not in ("cooling_summary", "dataset_summary", "comparison"):
            raise ValueError("section must be cooling_summary, dataset_summary or comparison.")
        c, _ = _scenario_from_args()
        if section == "comparison" and not c: raise ValueError("comparison CSV needs it_power_kW (and optional ambient_temp_C, server_load_percent, location).")
        return Response(report_service.csv_bytes(section, c), mimetype="text/csv",
                        headers={"Content-Disposition": f"attachment; filename=aquashift_{section}.csv"})

    @app.get("/api/reports/pdf")
    def rep_pdf():
        c, r = _scenario_from_args()
        return Response(report_service.pdf_bytes(pred.metrics, c, r), mimetype="application/pdf",
                        headers={"Content-Disposition": "attachment; filename=aquashift_report.pdf"})
    return app


if __name__ == "__main__":
    try:
        application = create_app()
    except data_service.DatasetError as e:
        sys.exit(f"ERROR: {e}")
    if config.DEBUG:
        print("WARNING: debug mode is ON - never expose this through a tunnel.")
        application.run(host="127.0.0.1", port=config.PORT, debug=True)
    else:
        print(f"AquaShift AI running at http://{config.HOST}:{config.PORT}  (Ctrl+C to stop)")
        try:
            from waitress import serve
            serve(application, host=config.HOST, port=config.PORT, threads=4)
        except ImportError:
            application.run(host=config.HOST, port=config.PORT, debug=False)
