"""Single source of truth for model inputs, categories and validation ranges.
Training and inference both import from here, so preprocessing cannot drift."""

CATEGORICAL = {
    "location": ["Chennai", "Dubai", "London", "Mumbai", "Singapore", "Thoothukudi"],
    "climate": ["Arid", "Coastal", "Temperate", "Tropical"],
    "water_type": ["Desalinated", "Freshwater", "Seawater"],
    "cooling_type": ["Chilled Water", "Closed Loop", "Direct Liquid Cooling",
                     "Hybrid Cooling", "Seawater Heat Exchanger"],
    "material": ["Carbon Steel", "Copper Nickel", "Duplex Stainless Steel",
                 "HDPE", "Stainless Steel 316L", "Titanium"],
}
# Hard validation ranges (physical plausibility). Training range is checked separately (warning).
NUMERIC_RANGES = {
    "ambient_temp_C": (-10, 60), "humidity_percent": (0, 100), "salinity_g_per_kg": (0, 45),
    "ph": (0, 14), "water_quality_score": (0, 100), "server_load_percent": (0, 100),
    "it_power_kW": (1, 100000), "flow_rate_L_min": (1, 5000), "pressure_bar": (0.1, 30),
    "inlet_temp_C": (0, 60),
}
CAT_FEATURES = list(CATEGORICAL)
NUM_FEATURES = list(NUMERIC_RANGES)
INPUT_FEATURES = CAT_FEATURES + NUM_FEATURES

# Required from the caller; everything else falls back to a reported dataset default.
REQUIRED = ["water_type", "cooling_type", "material", "it_power_kW",
            "server_load_percent", "ambient_temp_C", "salinity_g_per_kg"]

# Columns that are outputs / deterministic functions of outputs. They must NEVER be predictors.
FORBIDDEN_PREDICTORS = {
    "cooling_power_kW", "total_power_kW", "pue", "cop", "wue_L_kWh", "water_consumption_L_hr",
    "makeup_water_L_hr", "seawater_intake_L_hr", "desalination_energy_kWh", "temperature_difference_C",
    "outlet_temp_C", "material_resistance", "material_compatibility_score", "corrosion_rate_mm_year",
    "corrosion_risk", "maintenance_priority", "cooling_efficiency_percent", "installation_cost",
    "maintenance_cost", "annual_energy_cost", "annual_water_cost", "annual_operating_cost",
    "annual_carbon_emissions_tonnes", "sustainability_score", "recommended_material",
    "recommended_system", "record_id", "data_origin",
}
assert not FORBIDDEN_PREDICTORS & set(INPUT_FEATURES), "leaky column in INPUT_FEATURES"
