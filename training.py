"""Model training shared by train_models.py and the notebook. Training and inference use the SAME
sklearn Pipeline object (preprocessing + estimator are saved together), so they cannot diverge."""
import json, time, platform
import joblib, numpy as np, pandas as pd, sklearn
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error, r2_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
try:
    from xgboost import XGBRegressor
except Exception:  # xgboost optional
    XGBRegressor = None
import config
from services.schema import CAT_FEATURES, NUM_FEATURES, INPUT_FEATURES, FORBIDDEN_PREDICTORS

SPECS = {
    "energy":         dict(target="cooling_power_kW", kind="reg", log=False, candidates=["rf", "xgb"], reference=["hgb"]),
    "water":          dict(target="water_consumption_L_hr", kind="reg", log=True, candidates=["rf"], reference=["hgb"]),
    "efficiency":     dict(target="cooling_efficiency_percent", kind="reg", log=False, candidates=["rf"], reference=["hgb"]),
    "corrosion_risk": dict(target="corrosion_risk", kind="clf", candidates=["rf"], reference=["hgb"]),
    "corrosion_rate": dict(target="corrosion_rate_mm_year", kind="reg", log=True, candidates=["rf"], reference=["hgb"]),
    "material":       dict(target="material", kind="clf", candidates=["rf"], reference=["hgb"]),
}
RS = config.RANDOM_STATE


def features_for(target):
    """All model inputs except the target itself (matters only for the material classifier)."""
    return [f for f in INPUT_FEATURES if f != target]


def check_no_leakage(target, features=INPUT_FEATURES):
    bad = (set(features) & FORBIDDEN_PREDICTORS) | ({target} & set(features))
    if bad:
        raise ValueError(f"Leakage: {sorted(bad)} used to predict {target}")


def make_estimator(name, kind):
    if kind == "reg":
        return {"rf": lambda: RandomForestRegressor(n_estimators=100, min_samples_leaf=5, max_features=0.6, n_jobs=-1, random_state=RS),
                "hgb": lambda: HistGradientBoostingRegressor(max_iter=250, learning_rate=0.08, random_state=RS),
                "xgb": lambda: XGBRegressor(n_estimators=300, learning_rate=0.06, max_depth=6, subsample=0.9,
                                            n_jobs=-1, random_state=RS)}[name]()
    return {"rf": lambda: RandomForestClassifier(n_estimators=100, min_samples_leaf=5, max_features="sqrt",
                                                 class_weight="balanced_subsample", n_jobs=-1, random_state=RS),
            "hgb": lambda: HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, class_weight="balanced",
                                                          random_state=RS)}[name]()


def build_pipeline(est, log=False, cat=CAT_FEATURES, num=NUM_FEATURES):
    prep = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(cat)),
                              ("num", SimpleImputer(strategy="median"), list(num))])
    if log:
        est = TransformedTargetRegressor(regressor=est, func=np.log1p, inverse_func=np.expm1)
    return Pipeline([("prep", prep), ("model", est)])


def split(df):
    return train_test_split(df, test_size=config.TEST_SIZE, random_state=RS, stratify=df["corrosion_risk"])


def reg_metrics(y, p):
    return {"r2": float(r2_score(y, p)), "rmse": float(np.sqrt(mean_squared_error(y, p))), "mae": float(mean_absolute_error(y, p))}


def clf_metrics(y, p):
    labels = sorted(y.unique())
    return {"accuracy": float(accuracy_score(y, p)), "balanced_accuracy": float(balanced_accuracy_score(y, p)),
            "macro_f1": float(f1_score(y, p, average="macro")), "labels": labels,
            "confusion_matrix": confusion_matrix(y, p, labels=labels).tolist()}


def evaluate(spec, pipe, X, y):
    return reg_metrics(y, pipe.predict(X)) if spec["kind"] == "reg" else clf_metrics(y, pipe.predict(X))


def train_one(name, train, test, verbose=True):
    """Select the best candidate on a validation split, refit on full train, evaluate ONCE on test."""
    spec = SPECS[name]; t = spec["target"]
    feats = features_for(t); check_no_leakage(t, feats)
    cat, num = [f for f in feats if f in CAT_FEATURES], [f for f in feats if f in NUM_FEATURES]
    mk = lambda c: build_pipeline(make_estimator(c, spec["kind"]), spec.get("log", False), cat, num)
    Xtr, ytr, Xte, yte = train[feats], train[t], test[feats], test[t]
    strat = ytr if spec["kind"] == "clf" else None
    Xa, Xv, ya, yv = train_test_split(Xtr, ytr, test_size=0.2, random_state=RS, stratify=strat)
    key = "r2" if spec["kind"] == "reg" else "macro_f1"
    val = {}
    for c in spec["candidates"]:
        if c == "xgb" and XGBRegressor is None:
            continue
        p = mk(c).fit(Xa, ya)
        val[c] = evaluate(spec, p, Xv, yv)
        if verbose: print(f"  [{name}] validation {c}: {key}={val[c][key]:.4f}")
    best = max(val, key=lambda c: val[c][key])
    pipe = mk(best).fit(Xtr, ytr)
    base = (DummyRegressor() if spec["kind"] == "reg" else DummyClassifier(strategy="most_frequent")).fit(Xtr, ytr)
    res = {"target": t, "kind": spec["kind"], "selected": best, "validation": val, "test": evaluate(spec, pipe, Xte, yte),
           "baseline_test": (reg_metrics(yte, base.predict(Xte)) if spec["kind"] == "reg" else clf_metrics(yte, base.predict(Xte))),
           "n_train": len(train), "n_test": len(test), "features": feats}
    if spec["kind"] == "clf":
        res["chance_level_accuracy"] = float(1 / ytr.nunique())
    res["reference_models_test"] = {}   # comparison only - never deployed (spec fixes RF/XGB)
    for c in spec.get("reference", []):
        rp = mk(c).fit(Xtr, ytr)
        res["reference_models_test"][c] = evaluate(spec, rp, Xte, yte)
    sub = test.sample(min(2500, len(test)), random_state=RS)
    pi = permutation_importance(pipe, sub[feats], sub[t], n_repeats=3, random_state=RS, n_jobs=1,
                                scoring="r2" if spec["kind"] == "reg" else "f1_macro")
    imp = dict(sorted(zip(feats, pi.importances_mean.round(5).tolist()), key=lambda kv: -kv[1]))
    res["permutation_importance"] = imp
    if verbose: print(f"  [{name}] selected={best} test={ {k: round(v,4) for k,v in res['test'].items() if isinstance(v,float)} }")
    return pipe, res


def save(name, pipe, res):
    config.MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(pipe, config.MODELS_DIR / f"{name}_model.joblib", compress=3)           # full pipeline (prep + model)
    joblib.dump(pipe.named_steps["prep"], config.MODELS_DIR / f"{name}_preprocessor.joblib")


def run_training(df, targets=None, verbose=True):
    train, test = split(df)
    metrics, merge = {}, config.MODELS_DIR / "metrics.json"
    if targets and merge.exists():
        metrics = json.loads(merge.read_text()).get("models", {})
    for name in (targets or SPECS):
        if verbose: print(f"Training {name} -> {SPECS[name]['target']}")
        t0 = time.time(); pipe, res = train_one(name, train, test, verbose)
        res["train_seconds"] = round(time.time() - t0, 1)
        save(name, pipe, res); metrics[name] = res
    from services.data_service import file_sha256
    out = {"notice": config.SIMULATED_NOTICE, "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "dataset_sha256": file_sha256(), "sklearn": sklearn.__version__, "python": platform.python_version(),
           "input_features": INPUT_FEATURES, "split": {"test_size": config.TEST_SIZE, "random_state": RS},
           "models": metrics}
    merge.write_text(json.dumps(out, indent=2))
    return out
