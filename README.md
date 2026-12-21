# AquaShift AI - Cooling Decision Platform

Flask app + ML models + dashboard built on the **existing** `data/AquaShift_AI_Master_Dataset.csv`
(20,000 rows x 45 columns; never modified - its SHA-256 is stored with the models and checked by the tests).

> **All data is simulated** (`data_origin = Simulated_Engineering`). Every metric in this project measures recovery of the
> simulator's relationships, **not** real-world accuracy. Do not use outputs for real engineering decisions without validation.

## Quick start (Windows, cmd)
```cmd
setup.bat          :: creates venv, installs requirements
train.bat          :: OPTIONAL - retrains all models (~1.5 min); trained models are already included
run.bat            :: or: python app.py   ->  http://127.0.0.1:5000
test.bat           :: 19 API/logic tests
```
Chart.js loads from the jsDelivr CDN, so the browser needs internet access for charts.

## Public HTTPS access (Cloudflare Tunnel)
```cmd
:: terminal 1
python app.py
:: terminal 2
winget install --id Cloudflare.cloudflared     (first time only; reopen the terminal)
cloudflared tunnel --url http://localhost:5000
```
cloudflared prints a `https://<random>.trycloudflare.com` URL - open it from any device.
* Debug is OFF by default. **Never** set `AQUASHIFT_DEBUG=1` while a tunnel is running (it exposes an interactive debugger).
* The app has **no login**. Anyone with the URL can use it, view the dataset preview and download reports. Stop the tunnel (Ctrl+C) when done,
  or put Cloudflare Access in front of a named tunnel for anything longer-lived.

## Project layout
| Path | Purpose |
|---|---|
| `app.py`, `config.py` | Flask app (waitress server), settings |
| `services/schema.py` | model inputs, categories, ranges, forbidden (leaky) columns |
| `services/data_service.py` | load, quality report, summary, analytics |
| `services/training.py`, `train_models.py` | training (shared by script and notebook) |
| `services/prediction_service.py` | validation + inference with the saved pipelines |
| `services/recommendation_engine.py` | rule-based material engine, system rule |
| `services/optimization_engine.py` | normalised 6-option comparison + weighted ranking |
| `services/report_service.py` | CSV / PDF reports |
| `notebooks/AquaShift_AI_Model_Training.ipynb` | executed notebook (EDA, training, comparison, importance, serialisation) |
| `models/` | `*_model.joblib` (preprocessing + estimator in one Pipeline), `*_preprocessor.joblib`, `metrics.json` |
| `reports/` | `dataset_quality_report.{json,md}` |

## API
| Method | Route | Notes |
|---|---|---|
| GET | `/health` | status, record count, loaded/missing models |
| GET | `/api/dataset/summary`, `/api/dataset/preview?limit=&offset=`, `/api/dataset/quality`, `/api/analytics`, `/api/schema` | real dataset values |
| POST | `/api/predict/energy` `/water` `/corrosion` `/efficiency` `/all` | JSON body |
| POST | `/api/recommend` | material engine + system rule + optimised configuration |
| POST | `/api/compare` | 6-option comparison + ranking (`weights` optional) |
| GET | `/api/reports/csv?section=cooling_summary\|dataset_summary\|comparison`, `/api/reports/pdf` | add `it_power_kW`, `ambient_temp_C`, `server_load_percent`, `location` for scenario sections |

Required fields: `water_type, cooling_type, material, it_power_kW, server_load_percent, ambient_temp_C, salinity_g_per_kg`.
Optional fields fall back to dataset medians/modes and are echoed back in `assumed_defaults`. Out-of-training-range inputs return `warnings`.
Errors are JSON: 422 validation, 400 bad request, 503 missing model files (message says to run `train.bat`).
```cmd
curl -X POST http://127.0.0.1:5000/api/predict/energy -H "Content-Type: application/json" ^
  -d "{\"water_type\":\"Seawater\",\"cooling_type\":\"Seawater Heat Exchanger\",\"material\":\"Titanium\",\"it_power_kW\":2500,\"server_load_percent\":65,\"ambient_temp_C\":33,\"salinity_g_per_kg\":35}"
```

## Findings about the dataset that shaped the design
1. **Leakage:** `total_power_kW = it + cooling`, `pue = total/it`, `cop ~ it/cooling`, `cooling_efficiency_percent` is a function of `pue` (corr 1.0),
   `maintenance_priority` == `corrosion_risk`, and `corrosion_risk` is a threshold on `corrosion_rate_mm_year`. All are excluded from predictors.
2. **`material` is unpredictable:** it is assigned independently of every condition (test accuracy ~ chance, 1/6). The material recommendation is therefore a
   rule-based engine (constraints + empirical corrosion from the CSV + a cost index). The cost index and salinity/pH/temperature limits are **engineering assumptions** in
   `recommendation_engine.py`, not dataset facts - edit them for your case. The dataset's own `recommended_material` is a function of `water_type` only
   (Seawater -> Titanium, else 316L) and is shown for reference.
3. **WUE units:** `wue_L_kWh` is really L/**MWh** (~1000 x water/IT kW). The app reports WUE in L/kWh (= column / 1000).
4. `desalination_energy_kWh` is all zeros (ignored). `sustainability_score` and `material_compatibility_score` contain clipped zeros. Outlier counts are in the quality report.
5. **Six comparison options vs five `cooling_type` values.** Mapping used (cooling_type x water_type):
   Seawater = Seawater Heat Exchanger x Seawater; Desalinated = Closed Loop x Desalinated; Closed-loop = Closed Loop x Freshwater;
   Hybrid / Direct liquid / Chilled water = that type x (Freshwater + Desalinated). Rows are matched to the scenario (ambient +/-4 C, load +/-12 pts,
   optional location; widened until >= 40 rows) and all metrics are per IT kW, then scaled to your IT power.

## Model results (simulated data, held-out 20% test set)
See `models/metrics.json` or the Analytics tab. Efficiency is weak (R2 ~0.37) by design - the high-R2 route would require leaking PUE/COP.

## Git
Double-click `git_setup.bat` (needs Git for Windows) to init, commit and optionally push to an empty GitHub repo.
Manual: `git init && git add . && git commit -m "init" && git branch -M main && git remote add origin <url> && git push -u origin main`.
`.gitignore` skips venv/caches. Models (~52 MB) are committed so the app runs after cloning; to exclude them, uncomment `models/*.joblib`
in `.gitignore` and run `train.bat` after cloning. Pull later changes with `git pull`; in Colab use `!git clone <url>`.
