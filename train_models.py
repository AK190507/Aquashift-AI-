"""Train and serialise all models:  python train_models.py [--targets energy water ...]"""
import argparse, sys
from services import data_service
from services.training import run_training, SPECS

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", nargs="*", choices=list(SPECS))
    a = ap.parse_args()
    try:
        df = data_service.load_dataset().copy()
    except data_service.DatasetError as e:
        sys.exit(f"ERROR: {e}")
    rep = data_service.write_quality_report()
    print("Dataset", rep["shape"], "| missing:", rep["missing_values"] or "none", "| duplicates:", rep["duplicate_rows"])
    out = run_training(df, a.targets)
    print("\nSaved models to models/. NOTE:", out["notice"])
