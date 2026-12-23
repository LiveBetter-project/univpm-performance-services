# LiveBetter Dashboard 2 — Data Reference

> **Data root:** `C:\Users\utente\Desktop\Projects\LiveBetter\Data`

---

## 1. Overview

The LiveBetter project covers two business cases:

| BC | Name | Domain | Location |
|----|------|--------|----------|
| **BC1** | Intelligent Facility Management | Office / warehouse building | HelloParks PT3, Hungary |
| **BC4** | Automated Home Systems | Residential apartments | Spain |

Each BC has a **raw** data tier (source exports) and a **processed** data tier (cleaned, feature-engineered, ML-ready).

---

## 2. Directory Structure

```
Data/
├── BC1/                                    # Business Case 1 — HelloParks PT3
│   ├── helloparks_data/                    # Raw exports from HelloParks BMS
│   │   └── PT3 building/
│   │       ├── Energy consumptions/         # 15-min interval CSVs
│   │       │   ├── *.csv                    # Root-level meters (MDB_*)
│   │       │   ├── Zone A/Electricity/      # Zone-level electricity meters
│   │       │   ├── Zone A/Water/            # Zone-level water meters
│   │       │   ├── Zone C1/Electricity/
│   │       │   ├── Zone C1/Water/
│   │       │   ├── Zone C2/Electricity/
│   │       │   ├── Zone C2/Water/
│   │       │   ├── Zone E/Electricity/
│   │       │   ├── Zone E/Water/
│   │       │   ├── Zone H/Electricity/
│   │       │   └── Zone H/Water/
│   │       └── Plans/                       # Architectural PDFs (floor plans, sections, elevations)
│   ├── historical_data_EPU/                 # Historical EPU data (MG1 building)
│   │   ├── *.pdf                            # EPC certificate, metering scheme, tenant layout
│   │   ├── *.xlsx                           # Name guide for consumption exports
│   │   └── MG1 Temperature Data 2025/       # 15-min temperature CSVs
│   └── processed/                           # Cleaned + ML-ready outputs
│       ├── electricity_clean.csv
│       ├── electricity_hourly.csv
│       ├── water_clean.csv
│       ├── water_hourly.csv
│       ├── temperature_clean.csv
│       ├── temperature_hourly.csv
│       ├── meter_metadata.csv
│       ├── df_features.csv
│       ├── data_report.html
│       ├── X_train.csv / X_test.csv
│       └── y_train.csv / y_test.csv
│
└── BC4/                                    # Business Case 4 — Residential
    ├── sensor_clean.csv                     # Environmental sensor data (cleaned)
    ├── consumo_clean.csv                    # Energy consumption (cleaned)
    ├── votes_bc4.csv                        # Thermal sensation votes
    ├── merged_ml.csv                        # Sensor + energy + votes merged
    ├── df_features.csv                      # Feature-engineered for ML
    ├── data_report.html
    ├── X_train.csv / X_test.csv
    └── y_train.csv / y_test.csv
```

---

## 3. BC1 — Raw Data

### 3.1 Energy Consumption CSVs (HelloParks)

**Location:** `BC1/helloparks_data/PT3 building/Energy consumptions/`

**Source:** HelloParks BMS export (Hungarian locale)

**Format:**
```
Időbélyeg,<meter_column_name>
2025.jan..01 0:00:03 CET,"254601,9"
```

| Field | Description |
|-------|-------------|
| `Időbélyeg` | Timestamp in Hungarian format (`YYYY.mmm..DD H:MM:SS CET`) |
| Meter column | Cumulative consumption value; column name encodes meter ID + circuit name |
| Decimal separator | Comma (Hungarian locale) |
| Unit | kWh (electricity) or m³ (water) |

**Meter naming convention:**
- `MDB_*` — Main Distribution Board (root-level meters)
- `HDB_*` — Horizontal Distribution Board (zone-level)
- `ODB_*` — Office Distribution Board
- `HDBD_*` — Sub-distribution board
- Suffix: `<meter_id>P<phase>_<circuit_description>`

**Zones:** A, C1, C2, E, H

**Utility types:** Electricity, Water

**Interval:** 15 minutes

**Date range:** 2025-01-01 → 2025-12-31

**Guidance file:** `GUIDANCE - Meter hierarchy.xlsx` — maps meters to zones and circuits

### 3.2 Temperature CSVs (Historical EPU)

**Location:** `BC1/historical_data_EPU/MG1 Temperature Data 2025/`

Same Hungarian format as energy CSVs. Values in °C.

### 3.3 Architectural Plans

**Location:** `BC1/helloparks_data/PT3 building/Plans/`

PDF files: floor plans, sections, elevations for PT3 building.

### 3.4 Historical EPU Documents

**Location:** `BC1/historical_data_EPU/`

- `EPC_MG1_whole building_HET-1011-7095.pdf` — Energy Performance Certificate
- `MG1 Consumption metering scheme in hungarian.pdf` — Metering scheme
- `MG1-PH9-Tenant_layout_260114.pdf` — Tenant layout
- `Name guides for consumption data exports HP MG1.xlsx` — Meter name guide

---

## 4. BC1 — Processed Data

**Location:** `BC1/processed/`

### 4.1 `electricity_clean.csv` / `water_clean.csv` / `temperature_clean.csv`

Unified schema for all cleaned utility data:

| Column | Type | Description |
|--------|------|-------------|
| `timestamp` | datetime | `YYYY-MM-DD HH:MM:SS` |
| `cumulative_value` | float | Cumulative meter reading |
| `unit` | string | `kWh`, `m³`, or `°C` |
| `energy_type` | string | `electricity`, `water`, or `temperature` |
| `board_type` | string | `HDB`, `HDBD`, `MDB`, `ODB`, `Water`, `Temperature` |
| `zone` | string | `A`, `C1`, `C2`, `E`, `H`, or `Building` |
| `meter_id` | string | e.g. `17P2`, `5P1` |
| `sub_board` | string | Sub-board identifier (if any) |
| `circuit_name` | string | Human-readable circuit name |
| `source_file` | string | Original CSV filename |
| `interval_value` | float | Delta between consecutive readings |
| `is_outlier` | bool | Outlier flag |

### 4.2 `electricity_hourly.csv` / `water_hourly.csv` / `temperature_hourly.csv`

Same schema as clean files, resampled to hourly intervals.

### 4.3 `meter_metadata.csv`

One row per meter with summary info:

| Column | Description |
|--------|-------------|
| `source_file` | Original CSV filename |
| `energy_type` | `electricity` or `water` |
| `board_type` | Board type |
| `zone` | Zone code |
| `meter_id` | Meter ID |
| `sub_board` | Sub-board (if any) |
| `circuit_name` | Circuit description |
| `unit` | Measurement unit |
| `n_rows` | Row count |
| `start_date` | First timestamp |
| `end_date` | Last timestamp |

### 4.4 `df_features.csv` — ML Feature Table

Hourly aggregated features per zone:

| Column | Description |
|--------|-------------|
| `timestamp` | Hourly timestamp |
| `zone` | Zone code |
| `total_consumption_kwh` | Target variable (total electricity consumption) |
| `hour` | Hour of day (0–23) |
| `day_of_week` | Day of week (0=Monday) |
| `month` | Month (1–12) |
| `is_weekend` | 0 or 1 |
| `season` | `winter`, `spring`, `summer`, `autumn` |
| `season_code` | Numeric season code |
| `outdoor_temp_c` | Outdoor temperature (°C) |
| `consumption_lag_1h` | Consumption 1 hour prior |
| `consumption_lag_24h` | Consumption 24 hours prior |
| `consumption_rolling_24h_mean` | 24-hour rolling mean consumption |

### 4.5 ML Train/Test Splits

| File | Features (X) | Target (y) |
|------|-------------|------------|
| `X_train.csv` / `X_test.csv` | `hour, day_of_week, month, is_weekend, season_code, outdoor_temp_c, consumption_lag_1h, consumption_lag_24h, consumption_rolling_24h_mean` | — |
| `y_train.csv` / `y_test.csv` | — | `total_consumption_kwh` |

### 4.6 `data_report.html`

Auto-generated profiling report (likely from ydata-profiling or similar).

---

## 5. BC4 — Processed Data

**Location:** `BC4/`

No raw source files are stored in the Data folder for BC4; only cleaned/processed outputs are present.

### 5.1 `sensor_clean.csv` — Environmental Sensors

| Column | Type | Description |
|--------|------|-------------|
| `timestamp` | datetime | 30-min interval |
| `apartment` | string | `v1_B`, `v2_E`, `v3_R`, `v4_A` |
| `room` | string | `Bedroom`, `Office`, `Living Room`, `Exterior`, `Kitchen` |
| `sensor_type` | string | `HOBO`, `BAPPU`, `AWAIR`, `ZONE` |
| `temp_c` | float | Temperature (°C) |
| `rh_pct` | float | Relative humidity (%) |
| `dew_point_c` | float | Dew point (°C) |
| `co2_ppm` | float | CO₂ (ppm) — AWAIR only |
| `tvoc_ppb` | float | Total VOC (ppb) — AWAIR only |
| `co_ppm` | float | CO (ppm) — AWAIR only |
| `noise_db` | float | Noise level (dBA) — AWAIR only |
| `illuminance_lux` | float | Illuminance (lux) — AWAIR only |
| `pm1_ugm3` | float | PM1 (µg/m³) — AWAIR only |
| `pm25_ugm3` | float | PM2.5 (µg/m³) — AWAIR only |
| `pm10_ugm3` | float | PM10 (µg/m³) — AWAIR only |
| `pmv` | float | Predicted Mean Vote |
| `globe_temp_c` | float | Globe temperature (°C) |
| `air_velocity_ms` | float | Air velocity (m/s) |
| `awair_score` | float | Awair overall score |

**Sensor types:**
- **HOBO** — Temperature + RH only (45,831 rows)
- **BAPPU** — Portable air quality monitor (6,679 rows)
- **AWAIR** — Full environmental suite (CO₂, TVOC, noise, illuminance, PM) (17,539 rows)
- **ZONE** — Zone-level aggregate (3,920 rows)

### 5.2 `consumo_clean.csv` — Energy Consumption

| Column | Type | Description |
|--------|------|-------------|
| `timestamp` | datetime | Hourly interval |
| `apartment` | string | `v1_B`, `v3_R`, `v4_A` (no v2_E) |
| `energy_wh` | float | Energy consumption (Wh) |
| `generation_wh` | float | Energy generation (Wh) |
| `tariff_period` | string | Spanish tariff period (`Valle`, `Llano`, `Punta`) |
| `season_tariff` | int | Seasonal tariff code |

### 5.3 `votes_bc4.csv` — Thermal Sensation Votes

| Column | Type | Description |
|--------|------|-------------|
| `id` | int | Vote ID |
| `apartment` | string | Apartment identifier |
| `room` | string | Room name |
| `thermal` | int | Thermal sensation vote (−2 to +3, observed range) |
| `visual` | int | Visual comfort vote |
| `acoustic` | int | Acoustic comfort vote |
| `air_quality` | int | Air quality vote |
| `general` | int | General comfort score |
| `created_at` | datetime | Vote timestamp |

### 5.4 `merged_ml.csv` — Merged ML Dataset

Joins `votes_bc4` + `sensor_clean` (nearest timestamp) + `consumo_clean` (nearest timestamp).

All vote columns + `sensor_*` prefixed sensor columns + `energy_wh`, `generation_wh` + boolean match flags (`sensor_match`, `energy_match`).

### 5.5 `df_features.csv` — ML Feature Table

| Column | Description |
|--------|-------------|
| `id` | Vote ID |
| `apartment` | Apartment |
| `room` | Room |
| `indoor_temp` | Indoor temperature (°C) |
| `indoor_rh` | Indoor relative humidity (%) |
| `outdoor_temp` | Outdoor temperature (°C) |
| `hour` | Hour of day |
| `day_of_week` | Day of week |
| `season` | Season name |
| `season_code` | Numeric season |
| `thermal` | Target: thermal sensation vote |
| `visual` | Visual comfort vote |
| `acoustic` | Acoustic comfort vote |
| `air_quality` | Air quality vote |
| `general` | General comfort score |
| `sensor_type` | Sensor type |
| `sensor_timestamp` | Matched sensor timestamp |
| `sensor_match` | Match success flag |
| `created_at` | Vote timestamp |

### 5.6 ML Train/Test Splits

| File | Features (X) | Target (y) |
|------|-------------|------------|
| `X_train.csv` / `X_test.csv` | `indoor_temp, indoor_rh, outdoor_temp, hour, day_of_week, season_code` | — |
| `y_train.csv` / `y_test.csv` | — | `thermal` (thermal sensation vote) |

---

## 6. Data Pipeline Summary

```
BC1 RAW                          BC1 PROCESSED                    ML
─────────────────────────────────────────────────────────────────────
HelloParks CSVs (Hungarian)  →  electricity_clean.csv         →  df_features.csv  →  X_train/y_train
  (15-min, cumulative,          water_clean.csv                   (hourly, per zone)    X_test/y_test
   comma decimals)              temperature_clean.csv
                                electricity_hourly.csv
                                water_hourly.csv
                                temperature_hourly.csv
                                meter_metadata.csv

BC4 PROCESSED (no raw stored)
─────────────────────────────────────────────────────────────────────
sensor_clean.csv             →  merged_ml.csv                 →  df_features.csv  →  X_train/y_train
consumo_clean.csv               (votes + sensor + energy)         (per vote)            X_test/y_test
votes_bc4.csv                                                     target: thermal
```

---

## 7. Key Notes

- **BC1 raw CSVs** use Hungarian locale: comma decimals, Hungarian month abbreviations in timestamps (`jan.`, `febr.`, etc.), `CET` timezone suffix.
- **BC1 raw values** are cumulative meter readings; `interval_value` in processed files is the delta (actual consumption per interval).
- **BC4 sensor data** has 30-minute intervals; energy data is hourly; votes are irregular (user-submitted).
- **BC4 merge** uses nearest-timestamp matching between votes and sensor/energy readings.
- **HOBO sensors** capture only temperature + RH; **AWAIR sensors** capture the full environmental suite.
- **Apartments in BC4:** `v1_B` (Blanca), `v2_E` (Edward), `v3_R` (Raquel), `v4_A` (Ana) — mapped from the original dashboard's apartment names.
- **BC4 row counts:** sensor_clean: 73,969 rows; consumo_clean: 9,731 rows; votes_bc4: 262 rows; merged_ml: 262 rows; df_features: 234 rows.
- **BC4 date ranges:** sensor: 2026-01-27 → 2026-06-13; energy: 2026-01-01 → 2026-03-24; votes: 2026-02-23 → 2026-06-19.
- **BC4 vote distribution:** 0: 106, -1: 81, 1: 52, -2: 11, 2: 10, 3: 2.
- **BC4 consumo_clean** has ~1,909 rows with empty tariff_period/season_tariff (likely missing tariff data for v4_A).
- **BC4 sensor by apartment:** v4_A: 49,026; v1_B: 13,753; v3_R: 8,593; v2_E: 2,597.
- **Tariff periods (BC4):** `Valle` (off-peak), `Llano` (mid-peak), `Punta` (peak) — Spanish electricity tariff structure.

---

*Created by Dr-Who — LiveBetter Dashboard 2*
