# Energy Intelligence
## Data Quality Report

**Author:** E. Asena Özdemir
**Dataset:** Building Data Genome Project 2
**WBS Code:** 2.1
**Report Version:** 1.0

## 1. Dataset Overview

- Electricity buildings: 1,578
- Metadata buildings: 1,636
- Weather sites: 19
- Electricity timestamps: 17,544
- Potential electricity readings: 27,684,432
- Observation period: 2016-2017

## 2. Missing Value Analysis

    Dataset  Total Cells  Missing Values  Missing Ratio (%)  Completeness (%)
Electricity     27701976         1312095               4.74             95.26
   Metadata        52352           28173              53.81             46.19
    Weather      3311660          652836              19.71             80.29

## 3. Building Data Quality Classification

              Building Count  Percentage (%)
Data Quality                                
Excellent               1278           80.99
Good                     167           10.58
Moderate                  29            1.84
Poor                      40            2.53
Critical                  64            4.06

## 4. Duplicate Records Analysis

    Dataset  Duplicate Rows  Total Rows  Duplicate Ratio (%)
Electricity               0       17544                  0.0
   Metadata               0        1636                  0.0
    Weather               0      331166                  0.0

## 5. Meter Reading Validation

        Reading Type    Count  Percentage (%)
      Total Readings 27684432        100.0000
Non-Missing Readings 26372337         95.2605
    Missing Readings  1312095          4.7395
       Zero Readings  1159758          4.1892
   Negative Readings        0          0.0000
   Positive Readings 25212579         91.0713

## 6. Zero Consumption Classification

All Zero Readings (100%)             4
Very High Zero Ratio (95-100%)       5
High Zero Ratio (50-95%)            13
Zero Ratio Below 50%              1554
No Valid Readings                    2

## 7. Engineering Validation

Building: Bull_education_Dottie
Timestamp: 2017-09-06 15:00:00

Building Area (m²)                  39822.60
Extreme Energy Reading (kWh)       221228.00
Hourly Average Demand (kW)         221228.00
Hourly Average Demand (MW)            221.23
Power Density (W/m²)                 5555.34
Median Hourly Consumption (kWh)      1353.00
Maximum-to-Median Ratio               163.51

The extreme reading is a potential data quality anomaly.
It must not be interpreted as confirmed energy waste.

## 8. Temporal Consistency

- Expected electricity hours: 17,544
- Missing electricity timestamps: 0
- Unexpected electricity timestamps: 0
- Weather missing hours: 2,170
- Timezones: 6
- Timestamp convention and DST handling require source verification.

## 9. Building Coverage

Electricity Buildings       1578.0
Metadata Buildings          1636.0
Matched Buildings           1578.0
Electricity Only               0.0
Metadata Only                 58.0
Electricity Coverage (%)     100.0

## 10. Floor Area Validation

Total Buildings         1636.0
Missing Floor Area         0.0
Zero Floor Area            0.0
Negative Floor Area        0.0
Minimum Area (m²)         26.3
Maximum Area (m²)      81290.1
Median Area (m²)        5074.4

## 11. Preliminary Data Cleaning Strategy

- Prioritize buildings with sufficient data completeness.
- Exclude fully missing and fully zero consumption
  series from initial forecasting.
- Investigate consecutive missing periods.
- Investigate extreme and persistent zero readings.
- Retain essential building metadata.
- Prioritize high-completeness weather variables.
- Preserve electricity records during weather integration.
- Prevent temporal data leakage.
- Validate timestamp alignment and measurement units.

## 12. Conclusion

The dataset is structurally suitable for further
preprocessing and energy consumption forecasting,
subject to the identified data quality limitations.

## References

https://github.com/buds-lab/building-data-genome-project-2

https://doi.org/10.1038/s41597-020-00712-x
