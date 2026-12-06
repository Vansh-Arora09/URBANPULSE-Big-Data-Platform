# URBANPULSE
# Phase 3 — Feature Engineering Decisions

## 1. Overview

Phase 3 focused on transforming the cleaned and validated datasets produced during Phase 2 into feature-rich datasets suitable for distributed analytics, mobility pattern investigation, and predictive modelling.

The objective was to enrich the existing taxi trip records with temporal, trip-related, and geographical information without unnecessarily removing records or modifying the original source attributes.

Feature engineering was divided into three major components:

1. Time-based feature engineering
2. Trip-based feature engineering
3. Location-based feature engineering

After implementing these components, separate validation procedures were performed to verify feature calculations, record preservation, geographical mappings, and data consistency.

---

## 2. Input Datasets

The following Phase 2 datasets were used as inputs:

| Dataset | Records | Purpose |
|---|---:|---|
| `pickup_demand_final.parquet` | 3,876,022 | Temporal and pickup-demand features |
| `trip_duration_final.parquet` | 3,827,802 | Trip duration, distance and speed features |

The official NYC Taxi Zone Lookup dataset was also used to enrich location identifiers with meaningful geographical information.

Reference file:

`dataset/raw/taxi_zone_lookup.csv`

The lookup dataset contained:

- 265 records
- 265 distinct Location IDs
- No duplicate Location IDs
- No missing Location IDs
- No missing zone names

---

## 3. Time-Based Feature Engineering

**Implementation file:** `python/14_time_feature_engineering.py`

The pickup-demand dataset was enriched with temporal features derived from the pickup timestamp.

### 3.1 Features created

| Feature | Description |
|---|---|
| `pickup_date` | Calendar date of the pickup |
| `pickup_hour` | Hour of pickup, from 0 to 23 |
| `pickup_day` | Day of the month |
| `pickup_month` | Pickup month |
| `pickup_year` | Pickup year |
| `pickup_day_of_week` | Numeric weekday representation |
| `pickup_day_name` | Name of the weekday |
| `is_weekend` | Identifies Saturday and Sunday |
| `pickup_time_period` | Categorises pickup into a time period |
| `is_peak_period` | Identifies predefined peak-hour windows |

### 3.2 Time-period classification

The following rules were adopted:

| Time period | Hours |
|---|---|
| Overnight | 00:00–05:59 |
| Morning | 06:00–09:59 |
| Midday | 10:00–15:59 |
| Evening | 16:00–19:59 |
| Night | 20:00–23:59 |

### 3.3 Weekend classification

Spark's `dayofweek()` convention was used:

- Sunday = 1
- Monday = 2
- Tuesday = 3
- Wednesday = 4
- Thursday = 5
- Friday = 6
- Saturday = 7

Saturday and Sunday were classified as weekends.

### 3.4 Peak-period classification

Two predefined time windows were used:

- Morning peak: 07:00–10:59
- Evening peak: 16:00–19:59

These windows represent an analytical definition of potential peak periods. They were not automatically inferred from the observed demand distribution.

### 3.5 Engineering decision

Separate temporal columns were created instead of relying exclusively on the original timestamp.

This makes it easier to perform hour-wise, weekday-wise, weekend-wise, and time-period-based aggregations using Spark.

The original pickup timestamp was retained.

### 3.6 Output

`dataset/processed/pickup_demand_features.parquet`

- Records: 3,876,022
- Columns: 49

---

## 4. Trip-Based Feature Engineering

**Implementation file:** `python/15_trip_feature_engineering.py`

The trip-duration dataset was enriched with features describing journey duration, average speed, and trip categories.

### 4.1 Features created

| Feature | Description |
|---|---|
| `trip_duration_minutes` | Trip duration converted from seconds to minutes |
| `average_speed_mph` | Average trip speed in miles per hour |
| `distance_category` | Classification based on trip distance |
| `duration_category` | Classification based on trip duration |
| `flag_speed_over_100_mph` | Identifies trips with average speed exceeding 100 mph |

### 4.2 Average speed calculation

Average speed was calculated using:

Average Speed = Trip Distance / Trip Duration in Hours

The calculation was performed only for trips with positive duration.

The duration in seconds was converted into hours before calculating speed.

### 4.3 Distance categorisation

| Category | Distance condition |
|---|---|
| Short | Distance ≤ 2 miles |
| Medium | 2 < Distance ≤ 5 miles |
| Long | 5 < Distance ≤ 15 miles |
| Very Long | Distance > 15 miles |

### 4.4 Duration categorisation

| Category | Duration condition |
|---|---|
| Quick | Duration ≤ 10 minutes |
| Short | 10 < Duration ≤ 30 minutes |
| Medium | 30 < Duration ≤ 60 minutes |
| Long | Duration > 60 minutes |

### 4.5 Speed anomaly flag

Trips with calculated average speed exceeding 100 mph were flagged.

The threshold was retained as an anomaly-detection rule rather than used as an automatic deletion condition.

### 4.6 Engineering decision

Trip categories were introduced to simplify behavioural analysis and enable comparisons between short, medium, and long journeys.

No additional records were removed during feature engineering. Existing Phase 2 eligibility rules remained in effect.

### 4.7 Output

`dataset/processed/trip_features.parquet`

- Records: 3,827,802
- Columns: 42

---

## 5. Location-Based Feature Engineering

**Implementation file:** `python/16_location_feature_engineering.py`

The numerical pickup and drop-off location identifiers were enriched using the official NYC Taxi Zone Lookup reference dataset.

The original dataset contained numerical location identifiers such as `PULocationID` and `DOLocationID`. These identifiers were not sufficient for meaningful borough-level and zone-level interpretation.

The reference lookup was therefore used to obtain geographical labels.

### 5.1 Features created

| Feature | Description |
|---|---|
| `pickup_zone` | Name of pickup taxi zone |
| `pickup_borough` | Borough containing pickup zone |
| `pickup_service_zone` | Service classification of pickup zone |
| `dropoff_zone` | Name of drop-off taxi zone |
| `dropoff_borough` | Borough containing drop-off zone |
| `dropoff_service_zone` | Service classification of drop-off zone |

### 5.2 Mapping approach

The official lookup dataset was joined twice:

1. `PULocationID` was matched with `LocationID` to obtain pickup information.
2. `DOLocationID` was matched with `LocationID` to obtain drop-off information.

The lookup was validated before joining to ensure that its Location IDs were unique.

### 5.3 Engineering decision

The original numerical location identifiers were retained alongside their corresponding geographical names.

This allows the system to perform both identifier-based operations and human-readable geographical analysis.

The lookup contains zone names, boroughs, and service-zone classifications. It does not provide geographical boundary polygons or coordinates.

### 5.4 Output datasets

**Pickup dataset**

`dataset/processed/pickup_demand_location_features.parquet`

- Records: 3,876,022
- Columns: 55

**Trip dataset**

`dataset/processed/trip_location_features.parquet`

- Records: 3,827,802
- Columns: 48

Both datasets had zero unmatched pickup and drop-off location mappings.

---

## 6. Feature Validation

**Implementation file:** `python/17_feature_validation.py`

A dedicated validation script was implemented to ensure that the engineered features were calculated correctly and that the transformations did not unintentionally affect the underlying data.

A total of 28 validation checks were performed.

### 6.1 Record count validation

The following record counts were verified:

| Dataset | Input records | Output records |
|---|---:|---:|
| Pickup demand | 3,876,022 | 3,876,022 |
| Pickup location features | 3,876,022 | 3,876,022 |
| Trip duration | 3,827,802 | 3,827,802 |
| Trip location features | 3,827,802 | 3,827,802 |

All record-count checks passed.

### 6.2 Time feature validation

The following conditions were verified:

- All expected temporal features were present.
- Month and year values matched September 2026.
- Hour values remained within 0–23.
- Calendar days remained within 1–30.
- Weekday values remained within 1–7.
- Weekend classification matched the original pickup timestamp.
- Peak-period classification followed the predefined rules.
- Time-period classification followed the defined hour ranges.

All time-feature checks passed.

### 6.3 Trip feature validation

The following conditions were verified:

- Required trip features were available.
- Trip durations remained within the valid range established during Phase 2.
- Duration in minutes matched the duration in seconds.
- Average speed matched the expected calculation.
- Distance categories followed the defined thresholds.
- Duration categories followed the defined thresholds.
- Speed anomaly flags matched the calculated speed values.

All trip-feature checks passed.

### 6.4 Location feature validation

The following conditions were verified:

- All six location features were available in both relevant datasets.
- No NULL values were present in the engineered location fields.
- Pickup location mappings matched the official lookup.
- Drop-off location mappings matched the official lookup.

Mapping mismatches:

- Pickup demand dataset: 0
- Trip dataset: 0

All location-feature checks passed.

### 6.5 Data preservation validation

The following original fields were checked for NULL-value preservation:

- `passenger_count`
- `RatecodeID`
- `store_and_fwd_flag`
- `congestion_surcharge`
- `Airport_fee`
- `request_source`

Quality-flag distributions were also compared between the source and engineered datasets.

All preservation checks passed.

**Final validation result: 28 passed, 0 failed.**

---

## 7. Final Feature Dataset Preparation

**Implementation file:** `python/18_prepare_final_features.py`

After individual feature engineering and validation, two final datasets were prepared for subsequent analytical operations.

### 7.1 Final pickup-demand dataset

`dataset/processed/final_features/pickup_demand_final_features.parquet`

- Records: 3,876,022
- Columns: 55

This dataset contains the original pickup-demand information, quality flags, temporal features, and geographical pickup/drop-off information.

### 7.2 Final trip-analysis dataset

`dataset/processed/final_features/trip_analysis_final_features.parquet`

- Records: 3,827,802
- Columns: 48

This dataset contains the original trip information, quality flags, duration features, average speed, distance and duration categories, and geographical information.

### 7.3 Final preparation validation

The following checks were completed:

| Validation | Result |
|---|---|
| Required pickup features available | PASS |
| Required trip features available | PASS |
| Engineered pickup features contain no NULL values | PASS |
| Engineered trip features contain no NULL values | PASS |
| Pickup record count preserved after saving | PASS |
| Trip record count preserved after saving | PASS |

Final preparation summary:

- Total checks: 4
- Passed: 4
- Failed: 0

---

## 8. Important Engineering Decisions

The following decisions guided Phase 3 implementation:

1. **Separate analytical datasets:** Pickup-demand and trip-analysis records were maintained separately because their Phase 2 eligibility conditions differ.

2. **Preservation of original attributes:** Original taxi trip columns and quality flags were retained in the engineered datasets.

3. **No unnecessary record deletion:** Feature engineering did not introduce additional row filtering.

4. **NULL preservation:** Existing missing values in original fields were not indiscriminately replaced with zero or arbitrary values.

5. **Rule-based feature creation:** Time periods, peak windows, distance categories, and duration categories were defined using explicit rules to ensure reproducibility.

6. **Official geographical reference:** The NYC Taxi Zone Lookup dataset was used instead of manually assigning borough or zone names.

7. **Anomaly retention:** The high-speed flag identifies potentially unusual trips without automatically removing them.

8. **Validation before analytical use:** Feature calculations, location mappings, record counts, and preservation conditions were checked before preparing the final outputs.

9. **Parquet storage:** Final datasets were stored in Parquet format to retain schema information and support efficient Spark processing.

10. **Separate final datasets:** Two final datasets were maintained to support different analytical requirements without forcing an unnecessary row-level merge.

---

## 9. Phase 3 Output Directory

The important Phase 3 outputs are organised as follows:

```text
dataset/
└── processed/
    ├── pickup_demand_features.parquet/
    ├── trip_features.parquet/
    ├── pickup_demand_location_features.parquet/
    ├── trip_location_features.parquet/
    │
    └── final_features/
        ├── pickup_demand_final_features.parquet/
        └── trip_analysis_final_features.parquet/
```

Implementation scripts:

```text
python/
├── 14_time_feature_engineering.py
├── 15_trip_feature_engineering.py
├── 16_location_feature_engineering.py
├── 17_feature_validation.py
└── 18_prepare_final_features.py
```

---

## 10. Conclusion

Phase 3 successfully transformed the cleaned NYC Yellow Taxi dataset into two enriched analytical datasets.

Temporal attributes were derived from pickup timestamps, trip behaviour was represented through duration, speed, and categorical features, and numerical taxi location identifiers were enriched with official geographical information.

The engineered datasets underwent 28 validation checks, all of which passed. Final dataset preparation also completed successfully, with all four preparation checks passing.

The final outputs contain 3,876,022 pickup-demand records with 55 columns and 3,827,802 trip-analysis records with 48 columns.

These datasets establish the feature foundation for the next stage of URBANPULSE: distributed analytics using Apache Spark.

**Phase 3 Status: COMPLETED**

**Next Phase: Phase 4 — Distributed Analytics using Apache Spark.**
