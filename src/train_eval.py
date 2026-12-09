"""Train and evaluate a baseline LightGBM model on 32 PyEphem astrological features."""

from pathlib import Path
import re
import ephem
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "marriages.csv"
DEFAULT_CHART_PATH = PROJECT_ROOT / "charts" / "roc.png"
DEFAULT_RESULTS_PATH = PROJECT_ROOT / "results.md"

PLANETS = {
    "sun": ephem.Sun,
    "moon": ephem.Moon,
    "venus": ephem.Venus,
    "mars": ephem.Mars,
}

DATE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})")


def parse_ephem_date(date_str: str) -> ephem.Date | None:
    """Parse an ISO-like date string into a PyEphem Date fixed at 12:00:00 UTC."""
    if not isinstance(date_str, str):
        return None
    m = DATE_RE.match(date_str.strip())
    if not m:
        return None
    year, month, day = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if year < 1 or month < 1 or month > 12 or day < 1 or day > 31:
        return None
    try:
        return ephem.Date(f"{year}/{month:02d}/{day:02d} 12:00:00")
    except Exception:
        return None


def compute_longitudes(ephem_date: ephem.Date) -> dict[str, float]:
    """Compute ecliptic longitudes (in degrees [0, 360)) for Sun, Moon, Venus, and Mars."""
    lons = {}
    for name, body_cls in PLANETS.items():
        body = body_cls(ephem_date)
        ecl = ephem.Ecliptic(body)
        lons[name] = float(np.degrees(ecl.lon) % 360.0)
    return lons


def angular_diff(lon1: float, lon2: float) -> float:
    """Return the shortest angular separation in degrees [0, 180] between two longitudes."""
    d = abs(lon1 - lon2) % 360.0
    return min(d, 360.0 - d)


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Build the 32-feature astrological matrix and binary end_date target array."""
    records = []
    targets = []

    for _, row in df.iterrows():
        d1 = parse_ephem_date(row["dob1"])
        d2 = parse_ephem_date(row["dob2"])
        if d1 is None or d2 is None:
            continue

        lons1 = compute_longitudes(d1)
        lons2 = compute_longitudes(d2)

        feat = {}
        for name in PLANETS:
            feat[f"p1_{name}_lon"] = lons1[name]
            feat[f"p2_{name}_lon"] = lons2[name]
            feat[f"p1_{name}_sign"] = int(lons1[name] // 30.0)
            feat[f"p2_{name}_sign"] = int(lons2[name] // 30.0)

        for n1 in PLANETS:
            for n2 in PLANETS:
                feat[f"diff_{n1}_{n2}"] = angular_diff(lons1[n1], lons2[n2])

        records.append(feat)
        targets.append(1 if pd.notna(row["end_date"]) and str(row["end_date"]).strip() != "" else 0)

    X = pd.DataFrame(records)
    y = np.array(targets, dtype=int)
    return X, y


def main(
    data_path: Path | str = DEFAULT_DATA_PATH,
    chart_path: Path | str = DEFAULT_CHART_PATH,
    results_path: Path | str = DEFAULT_RESULTS_PATH,
) -> None:
    """Run 5-fold StratifiedKFold baseline evaluation and save ROC plot and summary."""
    df = pd.read_csv(data_path)
    print(f"Loaded {data_path}: shape={df.shape}")

    X, y = build_features(df)
    print(f"Feature matrix shape: {X.shape}")

    n_samples = len(y)
    n_pos = int(y.sum())
    n_neg = int(n_samples - n_pos)
    pos_rate = n_pos / n_samples if n_samples else 0.0
    print(f"Class balance: divorced=1: {n_pos} ({pos_rate:.2%}), not_divorced=0: {n_neg} ({1 - pos_rate:.2%})")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_probs = np.zeros(n_samples)
    fold_aucs = []
    fold_f1s = []

    sign_cols = [c for c in X.columns if c.endswith("_sign")]

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), start=1):
        X_train, y_train = X.iloc[train_idx], y[train_idx]
        X_val, y_val = X.iloc[val_idx], y[val_idx]

        model = LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            random_state=42 + fold,
            class_weight="balanced",
            verbose=-1,
        )
        model.fit(X_train, y_train, categorical_feature=sign_cols)

        probs = model.predict_proba(X_val)[:, 1]
        oof_probs[val_idx] = probs

        auc = roc_auc_score(y_val, probs)
        f1 = f1_score(y_val, (probs >= 0.5).astype(int), zero_division=0)
        fold_aucs.append(auc)
        fold_f1s.append(f1)
        print(f"Fold {fold}: ROC-AUC={auc:.4f}, F1={f1:.4f}")

    oof_auc = roc_auc_score(y, oof_probs)
    oof_f1 = f1_score(y, (oof_probs >= 0.5).astype(int), zero_division=0)
    print(f"OOF ROC-AUC: {oof_auc:.4f} (mean={np.mean(fold_aucs):.4f} ± {np.std(fold_aucs):.4f})")
    print(f"OOF F1:      {oof_f1:.4f} (mean={np.mean(fold_f1s):.4f} ± {np.std(fold_f1s):.4f})")

    out_chart = Path(chart_path)
    out_chart.parent.mkdir(parents=True, exist_ok=True)
    fpr, tpr, _ = roc_curve(y, oof_probs)
    plt.figure(figsize=(7, 6))
    plt.plot(fpr, tpr, lw=2, label=f"LightGBM 5-fold OOF (AUC = {oof_auc:.4f})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random chance (AUC = 0.5000)")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve: Divorce Prediction from Astrological Features")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_chart, dpi=150)
    plt.close()

    results_md = f"""# Astrological Compatibility in Marriages: Baseline Results

## Data & Class Balance
- **Sample size (after parsing birth dates):** {n_samples:,} couples
- **With end date (`end_date` present, class 1):** {n_pos:,} ({pos_rate:.2%})
- **Without end date (`end_date` absent, class 0):** {n_neg:,} ({1 - pos_rate:.2%})
- **Number of astrological features:** {X.shape[1]} (ecliptic longitudes and zodiac signs of Sun, Moon, Venus, and Mars for both partners, plus 16 inter-planetary angular differences)

## Model Metrics (LightGBM, 5-fold StratifiedKFold)
- **OOF ROC-AUC:** {oof_auc:.4f} (fold mean: {np.mean(fold_aucs):.4f} ± {np.std(fold_aucs):.4f})
- **OOF F1 (threshold = 0.5, `class_weight="balanced"`):** {oof_f1:.4f} (fold mean: {np.mean(fold_f1s):.4f} ± {np.std(fold_f1s):.4f})

## Visualization
- ROC curve saved to [`charts/roc.png`](charts/roc.png).
"""
    Path(results_path).write_text(results_md, encoding="utf-8")
    print(f"Saved {out_chart} and {results_path}")


if __name__ == "__main__":
    main()
