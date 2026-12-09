"""Run robustness checks (Baseline, Modern Cohort > 1950, Permutation Control) and generate comparison charts."""

from pathlib import Path
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from train_eval import DATE_RE, build_features

DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "marriages.csv"
DEFAULT_CHARTS_DIR = PROJECT_ROOT / "charts"


def extract_birth_year(date_str: str) -> int | None:
    """Extract four-digit birth year from an ISO-like date string."""
    if not isinstance(date_str, str):
        return None
    m = DATE_RE.match(date_str.strip())
    if not m:
        return None
    return int(m.group(1))


def filter_modern_cohort(df: pd.DataFrame, min_year_exclusive: int = 1950) -> pd.DataFrame:
    """Keep only couples where both partners were born strictly after `min_year_exclusive`."""
    y1 = df["dob1"].apply(extract_birth_year)
    y2 = df["dob2"].apply(extract_birth_year)
    mask = (y1 > min_year_exclusive) & (y2 > min_year_exclusive)
    return df.loc[mask].reset_index(drop=True)


def run_cv_experiment(X: pd.DataFrame, y: np.ndarray, name: str) -> dict:
    """Evaluate a 5-fold StratifiedKFold LightGBM classifier and return OOF metrics and feature importances."""
    n_samples = len(y)
    n_pos = int(y.sum())
    n_neg = int(n_samples - n_pos)
    pos_rate = n_pos / n_samples if n_samples else 0.0

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_probs = np.zeros(n_samples)
    fold_aucs = []
    fold_f1s = []
    fold_importances = []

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

        fold_aucs.append(roc_auc_score(y_val, probs))
        fold_f1s.append(f1_score(y_val, (probs >= 0.5).astype(int), zero_division=0))
        fold_importances.append(model.feature_importances_)

    oof_auc = roc_auc_score(y, oof_probs)
    oof_f1 = f1_score(y, (oof_probs >= 0.5).astype(int), zero_division=0)
    mean_imp = np.mean(fold_importances, axis=0)
    std_imp = np.std(fold_importances, axis=0)

    imp_df = (
        pd.DataFrame(
            {
                "feature": X.columns,
                "importance_mean": mean_imp,
                "importance_std": std_imp,
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )

    print(f"\n=== {name} ===")
    print(f"Samples: {n_samples} | Class 1 (end_date): {n_pos} ({pos_rate:.2%}) | Class 0: {n_neg} ({1 - pos_rate:.2%})")
    print(f"OOF ROC-AUC: {oof_auc:.4f} (mean={np.mean(fold_aucs):.4f} ± {np.std(fold_aucs):.4f})")
    print(f"OOF F1:      {oof_f1:.4f} (mean={np.mean(fold_f1s):.4f} ± {np.std(fold_f1s):.4f})")

    return {
        "name": name,
        "n_samples": n_samples,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "pos_rate": pos_rate,
        "y": y,
        "oof_probs": oof_probs,
        "oof_auc": oof_auc,
        "fold_auc_mean": float(np.mean(fold_aucs)),
        "fold_auc_std": float(np.std(fold_aucs)),
        "oof_f1": oof_f1,
        "fold_f1_mean": float(np.mean(fold_f1s)),
        "fold_f1_std": float(np.std(fold_f1s)),
        "importances": imp_df,
    }


def plot_roc_comparison(results: list[dict], out_path: Path | str) -> None:
    """Plot OOF ROC curves across all robustness experiments."""
    plt.figure(figsize=(8, 6.5))
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    for res, color in zip(results, colors):
        fpr, tpr, _ = roc_curve(res["y"], res["oof_probs"])
        plt.plot(
            fpr,
            tpr,
            lw=2,
            color=color,
            label=f"{res['name']} (n={res['n_samples']}, AUC={res['oof_auc']:.4f})",
        )
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random chance (AUC=0.5000)")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Robustness Checks: ROC Curve Comparison (5-fold StratifiedKFold)")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_top_features(imp_df: pd.DataFrame, out_path: Path | str, top_n: int = 10) -> None:
    """Plot horizontal bar chart of top-N mean feature importances with fold std error bars."""
    top = imp_df.head(top_n).iloc[::-1]
    plt.figure(figsize=(8.5, 5.5))
    bars = plt.barh(
        top["feature"],
        top["importance_mean"],
        xerr=top["importance_std"],
        color="#1f77b4",
        alpha=0.85,
        capsize=3,
    )
    for bar, val, std in zip(bars, top["importance_mean"], top["importance_std"]):
        plt.text(val + std + 4, bar.get_y() + bar.get_height() / 2, f"{val:.1f}", va="center", fontsize=9)
    plt.xlabel("Mean Feature Importance (LightGBM split count, 5-fold CV)")
    plt.title(f"Top-{top_n} Most Important Features (Baseline Model)")
    max_x = (top["importance_mean"] + top["importance_std"]).max()
    plt.xlim(0, max_x * 1.15)
    plt.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main(
    data_path: Path | str = DEFAULT_DATA_PATH,
    charts_dir: Path | str = DEFAULT_CHARTS_DIR,
) -> None:
    """Execute Baseline, Modern Cohort (>1950), and Shuffled Control experiments."""
    df = pd.read_csv(data_path)
    print(f"Loaded {data_path}: shape={df.shape}")

    # 1. Baseline: all couples with valid birth dates
    X_base, y_base = build_features(df)
    res_base = run_cv_experiment(X_base, y_base, "Baseline (All Pairs)")
    print("\nTop-10 Features (Baseline):")
    print(res_base["importances"].head(10).to_string(index=False))

    # 2. Modern Cohort Filter: exclude historical couples (where end_date often reflects death)
    df_modern = filter_modern_cohort(df, min_year_exclusive=1950)
    X_modern, y_modern = build_features(df_modern)
    res_modern = run_cv_experiment(X_modern, y_modern, "Modern Cohort (Both Born > 1950)")

    # 3. Permutation / Shuffle Control on Modern Cohort
    rng = np.random.RandomState(42)
    y_shuffled = rng.permutation(y_modern)
    res_shuf = run_cv_experiment(X_modern, y_shuffled, "Shuffled Control (Modern Cohort, seed=42)")

    out_dir = Path(charts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_roc_comparison([res_base, res_modern, res_shuf], out_dir / "robustness_comparison.png")
    plot_top_features(res_base["importances"], out_dir / "feature_importance.png", top_n=10)
    print(f"\nSaved {out_dir / 'robustness_comparison.png'} and {out_dir / 'feature_importance.png'}")


if __name__ == "__main__":
    main()
