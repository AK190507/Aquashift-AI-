# AquaShift AI - Dataset Quality Report
- Shape: [20000, 45]
- SHA-256: `2801a8031035883fbcd56f31607f249d54614cb4cfeb8144e3b2446aa9380ea7`
- Missing values: none
- Duplicate rows: 0
- Provenance: {'Simulated_Engineering': 20000}
- Range violations: none
- Constant columns: ['data_origin', 'desalination_energy_kWh']

## Findings
- All rows are Simulated_Engineering: model metrics reflect the simulator, not real-world performance.
- wue_L_kWh is ~1000 x (water_consumption_L_hr / it_power_kW): the column is effectively L/MWh. AquaShift reports WUE in L/kWh = column / 1000.
- total_power_kW, pue, cop and cooling_efficiency_percent are deterministic functions of the targets (or of each other) and are excluded from all predictors.
- maintenance_priority duplicates corrosion_risk exactly; corrosion_risk is a threshold on corrosion_rate_mm_year.
- material is assigned independently of site/water conditions, so it is not predictable from them; recommended_material depends only on water_type and recommended_system only on water_type + water_stress_index.
- desalination_energy_kWh is constant 0 and is ignored.
- sustainability_score and material_compatibility_score contain clipped zeros (see counts).
- Only 5 cooling_type values exist; the 6 comparison options are mapped onto cooling_type x water_type (see README).

## Outliers (3xIQR)
- temperature_difference_C: 1297
- water_consumption_L_hr: 3360
- corrosion_rate_mm_year: 1148
- wue_L_kWh: 1783
- annual_water_cost: 2532
- sustainability_score: 1472