
# URBANPULSE — Phase 2 Cleaning Decisions

## 1. Dataset scope

- Dataset: NYC TLC Yellow Taxi
- Study period: September 2026
- Initial September records: 3,876,022
- Original raw dataset preserved.

## 2. Missing-value treatment

Missing values were investigated across all columns.

The following policy was adopted:

- passenger_count: NULL values retained.
- RatecodeID: NULL values retained.
- store_and_fwd_flag: NULL values retained.
- congestion_surcharge: NULL values retained.
- Airport_fee: NULL values retained.
- request_source: NULL values retained.

No blanket zero or median imputation was performed.

## 3. Outlier treatment

The following conditions were investigated:

- Zero or non-positive trip duration.
- Trip duration exceeding 24 hours.
- Zero trip distance.
- Extreme trip distances.
- Implausible average speeds.
- Negative fare, tip and total amounts.
- Suspiciously high fares on very short trips.

IQR-based outlier detection was used for statistical investigation.
IQR results were not treated as automatic deletion rules.

## 4. Applied treatment rules

- Pickup demand: valid pickup timestamp and pickup zone required.
- Trip duration: duration must be greater than zero and no more than 24 hours.
- Revenue: fare and total amount must be non-negative, and suspicious short-trip high fares are excluded.
- Distance: distance must be positive, duration must be valid, and average speed must not exceed 100 mph.

Original values and quality flags were preserved in the cleaned master dataset.

## 5. Additional anomaly flags

- Speed above 100 mph: 947 records.
- Distance above 500 miles: 48 records.
- Suspicious high-fare short trips: 22 records.

These flags are retained for traceability.

## 6. Final analytical datasets

| Dataset | Records |
|---|---:|
| Cleaned master | 3,876,022 |
| Pickup demand | 3,876,022 |
| Trip duration | 3,827,802 |
| Revenue analysis | 3,861,289 |
| Distance analysis | 3,680,647 |

## 7. Validation

All eight final validation checks passed.

- Master record count preserved.
- NULL values preserved.
- Pickup demand eligibility verified.
- Trip duration eligibility verified.
- Revenue eligibility verified.
- Distance eligibility verified.
- Outlier flags retained.
- September date range verified.

## 8. Conclusion

Phase 2 established a reproducible preprocessing workflow
for the September 2026 taxi dataset.

Instead of deleting every unusual record, the project uses
analysis-specific eligibility rules and preserves original
values for traceability.
