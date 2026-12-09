# Astrology Reality Check: Do Planets Dictate Marriage Compatibility?

An empirical, cross-cultural literature synthesis and machine-learning audit testing whether planetary positions at birth carry any objective predictive signal for marriage outcomes, or whether observed patterns are driven entirely by psychology, cultural selection, and statistical artifacts.

---

## Research Question

**Do planetary coordinates and astrological compatibility rules objectively influence marriage stability and divorce risk, or are apparent "astrological effects" purely the product of human psychology, cultural pressure, and data bias?**

To answer this rigorously, this repository combines:
1. **A cross-cultural synthesis** of large-scale demographic and registry studies ($N > 10{,}000$ to $10{,}000{,}000+$ couples) across Western, East Asian, and South Asian populations.
2. **An end-to-end machine learning experiment** on **13,210 married couples** from Wikidata using high-precision astronomical ephemerides (PyEphem) and gradient-boosted decision trees (LightGBM), designed to test non-linear planetary interactions beyond simple sun-sign horoscopes.

---

## Competing Hypotheses

- **Hypothesis 1 (Objective Astronomical Signal):** Celestial bodies and their angular relationships at birth (ecliptic longitudes, zodiac signs, and inter-chart aspects) exert a real, measurable causal or predictive influence on partner compatibility and marriage longevity.
- **Hypothesis 2 (Cultural & Statistical Artifact):** Astrology has zero intrinsic physical or predictive effect on marriage outcomes. Any statistical anomalies observed in real-world data arise solely from cultural belief (marriage-market filtering, parental veto, discrimination), confirmation bias (self-fulfilling placebo effects), or methodological/data artifacts (cohort confounding, overfitting).

---

## Cross-Cultural Empirical Literature Summary

Large-scale demographic studies consistently refute Hypothesis 1 while documenting the exact mechanisms behind Hypothesis 2:

| Study | Region & System | Sample Size ($N$) | Key Quantitative Finding | Supported Hypothesis |
| --- | --- | --- | --- | --- |
| **David Voas (2007)**<br>*Ten Million Marriages: A Test of Astrological 'Love Signs'* | United Kingdom<br>*(Western)* | 10,000,000 couples<br>(20M individuals) | Distribution of married couples by zodiac sign matches **pure mathematical chance** (correlation $\approx 0$). | **Hypothesis 2** |
| **Helgertz & Scott (2020)**<br>*The validity of astrological predictions on marriage...* | Sweden<br>*(Western)* | Millions of couples<br>(33-year registries) | Astrological compatibility has **0% effect** on divorce risk across the entire national population. | **Hypothesis 2** |
| **Collischon & Zimmermann (2026)**<br>*Kyklos* | Germany<br>*(Western)* | > 11,000,000 obs.<br>(1M individuals) | **Zero causal effect** of zodiac sign on wages or career status (using a $\pm 7$-day boundary control). | **Hypothesis 2** |
| **Cornaglia et al. (2019)**<br>*Is love written in the stars?* | Spain<br>*(Western)* | Hundreds of thousands of couples + Google Trends | Where horoscopes are searched more, "compatible" couples marry **1–2% more often**; the protective placebo effect on divorce decays to **0 after 7 years**. | **Hypothesis 2**<br>*(Temporary placebo)* |
| **Mohsen Joshanloo (2024)**<br>*Kyklos* | United States<br>*(Western)* | 12,791 individuals | Variance ($R^2$) in marital happiness and depression explained by zodiac sign is **$\le 0.003$ (< 0.3%)**. | **Hypothesis 2** |
| **Lingwei Wu (2026)**<br>*Traditional beliefs matter in the marriage market* | China<br>*(BaZi / Zodiac)* | National census<br>(millions) | "Incompatible" couples form **5.6% less often**, but once married, astrology has **0% effect** on divorce or fertility. | **Hypothesis 2**<br>*(Selection, not outcome)* |
| **Li Yu & Wu Jialin (2011)**<br>*择偶中的生肖匹配* | China<br>*(BaZi / Zodiac)* | 253,247 couples | Fear of "bad compatibility" alters partner search behavior, with no objective effect on marriage outcomes. | **Hypothesis 2** |
| **Vietnam Population Survey (2004–2018)**<br>*CESifo Working Paper* | Vietnam<br>*(Tử Vi)* | 184,853 obs. | Astrological "auspiciousness" coefficient on divorce is **statistically insignificant** ($0.276$, SE $= 0.311$). | **Hypothesis 2** |
| **Guna Milan / Manglik Market Analyses**<br>*(Aggregated matrimonial & divorce datasets)* | India<br>*(Jyotish / Kundali)* | Thousands of profiles; 840+ couples | **~75% of divorced couples** had "ideal" compatibility scores ($> 18$). Manglik women face higher dowry demands due to stigma. | **Hypothesis 2** |
| **Bandi Meghana et al. (2025)**<br>*IEEE* (ML prediction attempt) | *(Unspecified)* | 10,000 medical records | Reported 76.57% XGBoost accuracy is an **overfitting artifact** caused by applying SMOTE to imbalanced data before validation. | **Methodological Flaw** |

### Key Confounding Variables Behind Apparent "Astrological" Patterns

1. **Pre-Marital Filtering & Parental Veto (Marriage Market Selection):** In parts of East Asia (e.g., South Korea and China), surveys indicate up to ~35% of parents may veto a marriage over BaZi incompatibility. Astrology acts as a social gatekeeper before marriage, skewing partner formation statistics without affecting post-marital stability.
2. **Economic & Social Discrimination (Marriage Market Penalty):** In India, *Manglik* status does not cause marital failure astronomically, but forces families to compensate with higher dowries or accept lower socioeconomic matches—introducing real financial and social stress.
3. **Confirmation Bias & Placebo Decay:** Couples who believe they are "astrologically compatible" report higher early confidence (as shown in Spain), but this placebo advantage completely vanishes within 7 years.
4. **Relative Age Effect (Seasonality of Birth):** Birth-month advantages in school and sports cutoffs are frequently misattributed to zodiac traits in low-quality studies.

---

## Wikidata ML Experiment: Testing Continuous Ephemerides

A common defense of astrology argues that demographic studies only test "newspaper sun signs" rather than continuous planetary degrees and inter-chart aspects. To test this directly, we built an ML pipeline on Wikidata marriage records using continuous astronomical coordinates.

### 1. Dataset (`data/marriages.csv`)
- **Source:** Queried via Wikidata SPARQL endpoint (`src/fetch_data.py`), extracting spouse pairs (`P26`) with both partners' birth dates (`P569`) and optional marriage end dates (`P582`).
- **Raw records:** 13,662 deduplicated couple rows.
- **Valid couples after date parsing:** **13,210 couples**:
  - **Class 1 (`end_date` present):** 4,049 (30.65%)
  - **Class 0 (`end_date` absent):** 9,161 (69.35%)

### 2. Feature Engineering (32 Features via PyEphem)
For each partner's birth date (evaluated at `12:00:00 UTC` via `ephem==4.2.1`), we compute:
- **Ecliptic Longitudes (8 features):** Continuous coordinates in $[0^\circ, 360^\circ)$ for **Sun, Moon, Venus, and Mars** for both partners (`p1_*_lon`, `p2_*_lon`).
- **Zodiac Signs (8 categorical features):** Discrete signs ($0\text{–}11$, $\lfloor \text{lon} / 30^\circ \rfloor$) for both partners (`p1_*_sign`, `p2_*_sign`).
- **Pairwise Inter-Planetary Angular Differences (16 features):** Shortest angular separation in $[0^\circ, 180^\circ]$ across all $4 \times 4$ planet pairs between Partner 1 and Partner 2 (`diff_{p1_planet}_{p2_planet}`), capturing synastry aspects (conjunction, sextile, square, trine, opposition) without hand-coded thresholds.

### 3. Model & Robustness Checks (`src/robustness_checks.py`)
We trained a `LightGBM` classifier (`LGBMClassifier(n_estimators=200, learning_rate=0.05, class_weight="balanced")`) using **5-fold `StratifiedKFold`** cross-validation across three controlled experiments:

| Experiment | Sample Size | Class 1 (`end_date`) | Class 0 | OOF ROC-AUC | Mean ± Std ROC-AUC (5-Fold) | OOF F1 (`threshold = 0.5`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **1. Baseline (All Pairs)** | 13,210 | 4,049 (30.65%) | 9,161 (69.35%) | **0.5968** | 0.5968 ± 0.0064 | 0.4272 |
| **2. Modern Cohort Filter (Both Born > 1950)** | 2,015 | 626 (31.07%) | 1,389 (68.93%) | **0.4764** | 0.4772 ± 0.0363 | 0.2409 |
| **3. Shuffled Control (Modern Cohort, `seed=42`)** | 2,015 | 626 (31.07%) | 1,389 (68.93%) | **0.5168** | 0.5170 ± 0.0329 | 0.2461 |

#### Why did the Baseline score `0.5968`?
In Wikidata, the `P582` (`end time`) qualifier on `P26` (`spouse`) does **not** distinguish divorce from the death of a spouse. Historical couples (e.g., 18th–early 20th century figures) almost always have an `end_date` recorded due to widowhood, combined with historical calendar/date-precision artifacts. When we restrict the dataset to **modern couples where both partners were born after 1950** (`n = 2,015`), **OOF ROC-AUC collapses from 0.5968 to 0.4764**, performing no better than random guessing (`0.5000`) or the shuffled-label permutation control (`0.5168`).

### Visualizations

![ROC Comparison](charts/robustness_comparison.png)

![Feature Importance](charts/feature_importance.png)

---

## Limitations & Future Work

- **Conflation of Divorce and Death (`P582`):** Wikidata's `P582` end-time qualifier frequently logs spousal death rather than divorce, especially for older cohorts. Filtering by explicit `P1534` (end cause) or `P580` (start time) in larger registry datasets would further isolate divorce from mortality.
- **Missing Birth Time & Location:** Wikidata birth dates (`P569`) rarely include exact birth times or birthplaces. Consequently, **Ascendant (Rising sign)** and **astrological house cusps** cannot be computed, and the fast-moving Moon longitude (evaluated at 12:00 UTC) carries up to $\sim \pm 6^\circ$ uncertainty.
- **Notability & Selection Bias:** Wikidata over-represents notable public figures (politicians, royalty, actors, authors), who are not representative of the general population.
- **Binary Classification vs. Survival Analysis:** Modeling marriage duration via Cox proportional hazards or survival trees (using `P580` start date and `P582` end date) would capture time-to-event dynamics more faithfully than a binary indicator.

---

## Repository Structure

```text
.
├── charts/
│   ├── feature_importance.png      # Top-10 LightGBM split importances (Baseline)
│   ├── robustness_comparison.png   # 5-fold OOF ROC comparison across 3 checks
│   └── roc.png                     # Baseline OOF ROC curve
├── data/
│   └── marriages.csv               # 13,662 Wikidata spouse pairs (896 KB)
├── research/
│   ├── literature_matrix.md        # Structured cross-cultural empirical review
│   └── raw_*.md                    # Supporting regional literature notes
├── src/
│   ├── fetch_data.py               # Wikidata SPARQL data extraction script
│   ├── train_eval.py               # Baseline 5-fold LightGBM pipeline
│   └── robustness_checks.py        # Cohort filter & permutation control suite
├── results.md                      # Detailed experimental metrics summary
├── requirements.txt                # Exact pinned Python dependencies
└── .gitignore
```

---

## Installation & Usage

1. **Clone the repository and set up a virtual environment:**
   ```bash
   git clone https://github.com/ValeriaRudenko/astrology-reality-check.git
   cd astrology-reality-check
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. **(Optional) Re-fetch data from Wikidata:**
   The dataset is already included at `data/marriages.csv` (< 1 MB) for immediate reproducibility. To query fresh records from Wikidata SPARQL:
   ```bash
   python src/fetch_data.py
   ```

3. **Run the baseline model:**
   ```bash
   python src/train_eval.py
   ```

4. **Run the full robustness suite (Baseline, Modern Cohort > 1950, Permutation Control) and regenerate charts:**
   ```bash
   python src/robustness_checks.py
   ```
