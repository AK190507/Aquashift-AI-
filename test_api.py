"""Run:  python -m pytest tests -q     (models must be trained first: python train_models.py)"""
import hashlib, json, sys
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from app import create_app
from services import training
from services.schema import INPUT_FEATURES

SAMPLE = {"location": "Thoothukudi", "climate": "Coastal", "water_type": "Seawater", "cooling_type": "Seawater Heat Exchanger",
          "material": "Titanium", "it_power_kW": 2500, "server_load_percent": 65, "ambient_temp_C": 33, "humidity_percent": 70,
          "salinity_g_per_kg": 35, "ph": 8.0, "water_quality_score": 80, "flow_rate_L_min": 250, "pressure_bar": 4.5, "inlet_temp_C": 25}
MIN = {k: SAMPLE[k] for k in ("water_type", "cooling_type", "material", "it_power_kW", "server_load_percent", "ambient_temp_C", "salinity_g_per_kg")}


@pytest.fixture(scope="module")
def c():
    return create_app().test_client()


def test_health(c):
    r = c.get("/health"); j = r.get_json()
    assert r.status_code == 200 and j["records"] == 20000 and j["status"] == "ok" and j["debug"] is False


def test_dataset_endpoints(c):
    s = c.get("/api/dataset/summary").get_json()
    assert s["records"] == 20000 and set(s["corrosion_distribution"]) == {"Low", "Medium", "High"}
    p = c.get("/api/dataset/preview?limit=5").get_json()
    assert len(p["rows"]) == 5 and p["total"] == 20000
    assert c.get("/api/dataset/preview?limit=abc").status_code == 400
    q = c.get("/api/dataset/quality").get_json(); assert q["shape"] == [20000, 45]


@pytest.mark.parametrize("path,key", [("energy", "cooling_power_kW"), ("water", "water_consumption_L_hr"),
                                      ("corrosion", "corrosion_risk"), ("efficiency", "cooling_efficiency_percent")])
def test_predict_full_and_minimal(c, path, key):
    for payload in (SAMPLE, MIN):
        r = c.post(f"/api/predict/{path}", json=payload); assert r.status_code == 200, r.get_json()
        assert key in r.get_json()
    assert c.post(f"/api/predict/{path}", json=MIN).get_json()["assumed_defaults"]


def test_energy_consistency(c):
    j = c.post("/api/predict/energy", json=SAMPLE).get_json()
    assert j["cooling_power_kW"] > 0 and abs(j["total_power_kW"] - SAMPLE["it_power_kW"] - j["cooling_power_kW"]) < 0.02
    assert 1.0 < j["pue_estimate"] < 1.6


def test_predictions_respond_to_inputs(c):                      # guards against hardcoded outputs
    lo = c.post("/api/predict/energy", json={**SAMPLE, "it_power_kW": 500}).get_json()["cooling_power_kW"]
    hi = c.post("/api/predict/energy", json={**SAMPLE, "it_power_kW": 4500}).get_json()["cooling_power_kW"]
    assert hi > 3 * lo
    fresh = c.post("/api/predict/corrosion", json={**SAMPLE, "water_type": "Freshwater", "salinity_g_per_kg": 0.5, "material": "Carbon Steel"}).get_json()
    sea = c.post("/api/predict/corrosion", json={**SAMPLE, "material": "Carbon Steel"}).get_json()
    assert sea["corrosion_rate_mm_year"] > fresh["corrosion_rate_mm_year"]


def test_validation_errors(c):
    r = c.post("/api/predict/energy", json={"it_power_kW": 100}); assert r.status_code == 422 and len(r.get_json()["messages"]) >= 5
    r = c.post("/api/predict/energy", json={**SAMPLE, "humidity_percent": 250}); assert r.status_code == 422
    r = c.post("/api/predict/energy", json={**SAMPLE, "material": "Gold"}); assert r.status_code == 422
    r = c.post("/api/predict/energy", data="not json", content_type="text/plain"); assert r.status_code == 422
    r = c.post("/api/predict/energy", json={**SAMPLE, "it_power_kW": "abc"}); assert r.status_code == 422


def test_extrapolation_warning(c):
    assert c.post("/api/predict/energy", json={**SAMPLE, "ambient_temp_C": 55}).get_json()["warnings"]


def test_recommend(c):
    r = c.post("/api/recommend", json=SAMPLE); assert r.status_code == 200
    j = r.get_json(); assert j["material"]["recommended"] and "Carbon Steel" in j["material"]["rejected"]
    assert j["optimized"]["ranking"]["best"] in j["optimized"]["comparison"]["options"]
    assert j["system_reference"]["recommended_system"] == "Closed Loop Seawater Heat Exchanger"


def test_compare_and_weights(c):
    r = c.post("/api/compare", json={"it_power_kW": 2000, "ambient_temp_C": 30, "server_load_percent": 60}).get_json()
    assert len(r["options"]) == 6 and all(o["rows_used"] >= 40 for o in r["options"].values())
    w = c.post("/api/compare", json={"it_power_kW": 2000, "weights": {"carbon": 1, "energy": 0, "water": 0, "corrosion": 0, "cost": 0, "sustainability": 0}}).get_json()
    assert w["ranking"]["best"]
    assert c.post("/api/compare", json={"it_power_kW": -5}).status_code == 400
    assert c.post("/api/compare", json={"it_power_kW": 100, "weights": {"foo": 1}}).status_code == 400


def test_analytics(c):
    j = c.get("/api/analytics").get_json()
    assert sum(j["corrosion_distribution"].values()) == 20000 and "simulated_notice" in j and j["model_metrics"]["models"]


def test_reports(c):
    r = c.get("/api/reports/csv"); assert r.status_code == 200 and b"cooling_type" in r.data
    r = c.get("/api/reports/csv?section=comparison&it_power_kW=1500"); assert r.status_code == 200 and b"Seawater cooling" in r.data
    assert c.get("/api/reports/csv?section=comparison").status_code == 400
    r = c.get("/api/reports/pdf?it_power_kW=1500"); assert r.status_code == 200 and r.data[:4] == b"%PDF"


def test_errors_json(c):
    assert c.get("/nope").status_code == 404 and c.get("/api/predict/energy").status_code == 405


def test_missing_models_clear_error(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
    cl = create_app().test_client()
    assert cl.get("/health").get_json()["status"] == "degraded"
    r = cl.post("/api/predict/energy", json=SAMPLE); assert r.status_code == 503 and "train" in r.get_json()["message"].lower()


def test_dashboard_page(c):
    assert b"AquaShift" in c.get("/").data


def test_no_leakage_in_features():
    for name, spec in training.SPECS.items():
        training.check_no_leakage(spec["target"], training.features_for(spec["target"]))
    with pytest.raises(ValueError):
        training.check_no_leakage("corrosion_risk", INPUT_FEATURES + ["corrosion_rate_mm_year"])
    with pytest.raises(ValueError):
        training.check_no_leakage("material", INPUT_FEATURES)


def test_original_dataset_untouched():
    h = hashlib.sha256(config.DATA_PATH.read_bytes()).hexdigest()
    assert h == json.loads((config.MODELS_DIR / "metrics.json").read_text())["dataset_sha256"]
