# Astrological Compatibility in Marriages: Empirical Results

## Data & Class Balance (Baseline)
- **Source file:** `data/marriages.csv` (13,662 rows)
- **Sample size (after parsing birth dates):** 13,210 couples
- **With end date / termination (`end_date` present, class 1):** 4,049 (30.65%)
- **Without end date (`end_date` absent, class 0):** 9,161 (69.35%)
- **Astrological features:** 32 (ecliptic longitudes and zodiac signs of Sun, Moon, Venus, and Mars for both partners, plus 16 inter-planetary angular differences)

## Robustness Experiments (LightGBM, 5-fold StratifiedKFold)

To test whether the baseline signal (`OOF ROC-AUC = 0.5968`) reflects a genuine astrological effect or an artifact of historical Wikidata records (where `end_date` frequently records a spouse's death rather than divorce), three experiments were conducted in [`src/robustness_checks.py`](src/robustness_checks.py):

| Experiment | Sample Size | Class 1 (`end_date`) | Class 0 | OOF ROC-AUC | Mean ± Std ROC-AUC (per fold) | OOF F1 (`threshold = 0.5`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **1. Baseline (All Pairs)** | 13,210 | 4,049 (30.65%) | 9,161 (69.35%) | **0.5968** | 0.5968 ± 0.0064 | 0.4272 |
| **2. Modern Cohort Filter (Both Born > 1950)** | 2,015 | 626 (31.07%) | 1,389 (68.93%) | **0.4764** | 0.4772 ± 0.0363 | 0.2409 |
| **3. Shuffled Control (Modern Cohort, `random_state=42`)** | 2,015 | 626 (31.07%) | 1,389 (68.93%) | **0.5168** | 0.5170 ± 0.0329 | 0.2461 |

## Top-10 Most Important Features in Baseline Model (`feature_importances_`, 5-fold mean)

| Rank | Feature | Mean Importance (split count) | Fold Std |
| ---: | --- | ---: | ---: |
| 1 | `diff_moon_moon` | 262.2 | 26.89 |
| 2 | `p1_sun_lon` | 248.2 | 19.18 |
| 3 | `diff_mars_moon` | 241.4 | 22.25 |
| 4 | `diff_moon_mars` | 239.2 | 17.86 |
| 5 | `diff_mars_mars` | 234.6 | 9.31 |
| 6 | `diff_sun_sun` | 233.0 | 11.19 |
| 7 | `diff_mars_sun` | 225.2 | 18.43 |
| 8 | `diff_sun_mars` | 220.6 | 13.31 |
| 9 | `diff_moon_venus` | 218.2 | 29.78 |
| 10 | `diff_venus_mars` | 217.6 | 13.09 |

## Visualizations
- ROC Curve Comparison (Baseline vs Modern Cohort vs Shuffled Control): [`charts/robustness_comparison.png`](charts/robustness_comparison.png)
- Top-10 Most Important Features (Baseline Model): [`charts/feature_importance.png`](charts/feature_importance.png)
- Baseline ROC Curve: [`charts/roc.png`](charts/roc.png)

## Conclusion on Hypothesis 1
**Hypothesis 1 is refuted.** After excluding historical figures (modern cohort filter where both partners were born after 1950, `n = 2,015`), the model's predictive power disappears completely: **OOF ROC-AUC drops from 0.5968 to 0.4764**, which does not exceed random guessing (`0.5000`) or the shuffled-target control (**OOF ROC-AUC = 0.5168**). The initial signal in the full sample (`0.5968`) was an artifact of historical data (notably recording spousal death as `end_date` in Wikidata and cohort-level differences), rather than an objective astrological effect on divorce.
