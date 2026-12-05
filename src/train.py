"""Compare four classifiers on the shared chronological splits and save the best.

Run from the project root:  python src/train.py
Outputs (models/): model_comparison.csv, feature_importance.csv, best_model.joblib
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import (
    GradientBoostingClassifier, HistGradientBoostingClassifier, RandomForestClassifier,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ml_pipeline import (  # noqa: E402  (Person 4's shared pipeline)
    FEATURES, TARGETS, build_pipeline, evaluate_split, load_features, make_splits,
)

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DATA_PATH = DATA_DIR / "features.csv"
MODELS_DIR = ROOT / "models"
SEED = 42

# Two small settings per model: enough to tune, cheap enough to rerun.
CANDIDATES = {
    "LogisticRegression": [
        LogisticRegression(C=c, max_iter=1000, class_weight="balanced") for c in (0.1, 1.0)
    ],
    "RandomForest": [
        RandomForestClassifier(n_estimators=200, max_depth=d, min_samples_leaf=50,
                               class_weight="balanced", n_jobs=-1, random_state=SEED) for d in (4, 8)
    ],
    "GradientBoosting": [
        GradientBoostingClassifier(n_estimators=100, learning_rate=lr, max_depth=2,
                                   subsample=0.8, random_state=SEED) for lr in (0.03, 0.1)
    ],
    "HistGradientBoosting": [
        HistGradientBoostingClassifier(max_iter=150, learning_rate=lr, max_depth=3,
                                       min_samples_leaf=100, l2_regularization=1.0,
                                       class_weight="balanced", random_state=SEED) for lr in (0.03, 0.1)
    ],
}

METRICS = ["roc_auc", "average_precision", "precision", "recall", "f1"]


def cv_scores(frame, target, folds, estimator):
    rows = [evaluate_split(frame, target, fold, estimator) for fold in folds]
    return pd.DataFrame(rows)


def short_params(estimator):
    keep = ("C", "max_depth", "learning_rate")
    return ", ".join(f"{k}={v}" for k, v in estimator.get_params().items() if k in keep)


def main():
    MODELS_DIR.mkdir(exist_ok=True)
    frame = load_features(DATA_PATH)
    folds, holdout = make_splits(frame)

    results, best = [], {}
    for label, target in TARGETS.items():
        base_rate = frame[target].mean()
        print(f"\n=== {label} (positive rate {base_rate:.3f}) ===")
        for name, estimators in CANDIDATES.items():
            # Choose the setting using cross-validation only; the holdout is not used for selection.
            scored = [(cv_scores(frame, target, folds, est), est) for est in estimators]
            cv, est = max(scored, key=lambda s: s[0]["roc_auc"].mean())
            test = evaluate_split(frame, target, holdout, est)
            row = {
                "target": label, "model": name, "params": short_params(est),
                "cv_roc_auc_mean": cv["roc_auc"].mean(), "cv_roc_auc_std": cv["roc_auc"].std(),
                "cv_avg_precision": cv["average_precision"].mean(),
                **{f"holdout_{m}": test[m] for m in METRICS},
                "holdout_positive_rate": test["positive_rate"],
            }
            results.append(row)
            best_so_far = best.get(label)
            if best_so_far is None or row["cv_roc_auc_mean"] > best_so_far[0]:
                best[label] = (row["cv_roc_auc_mean"], name, est)
            print(f"{name:22s} CV AUC {row['cv_roc_auc_mean']:.3f}±{row['cv_roc_auc_std']:.3f} "
                  f"| holdout AUC {test['roc_auc']:.3f}  AP {test['average_precision']:.3f} ({short_params(est)})")

    comparison = pd.DataFrame(results).round(4)
    comparison["selected"] = [best[r.target][1] == r.model for r in comparison.itertuples()]
    comparison.to_csv(MODELS_DIR / "model_comparison.csv", index=False)
    comparison.to_csv(DATA_DIR / "model_comparison.csv", index=False)

    # Feature importance: permutation importance on the holdout, so it works for every model type.
    train_idx, test_idx = holdout
    importance_rows, final = [], {}
    for label, target in TARGETS.items():
        _, name, est = best[label]
        train = frame.loc[train_idx].dropna(subset=[target])
        test = frame.loc[test_idx].dropna(subset=[target])
        probe = build_pipeline(est).fit(train[FEATURES], train[target].astype(int))
        perm = permutation_importance(
            probe, test[FEATURES], test[target].astype(int), scoring="roc_auc",
            n_repeats=20, random_state=SEED,
        )
        for feat, mean, std in zip(FEATURES, perm.importances_mean, perm.importances_std):
            importance_rows.append({"target": label, "model": name, "feature": feat,
                                    "auc_drop_mean": mean, "auc_drop_std": std})
        # Final model: refit on every labeled session (the holdout was only for reporting).
        labeled = frame.dropna(subset=[target])
        final[label] = build_pipeline(est).fit(labeled[FEATURES], labeled[target].astype(int))

    imp_df = (pd.DataFrame(importance_rows)
              .sort_values(["target", "auc_drop_mean"], ascending=[True, False]).round(5))
    imp_df.to_csv(MODELS_DIR / "feature_importance.csv", index=False)
    imp_df.to_csv(DATA_DIR / "feature_importance.csv", index=False)

    joblib.dump({
        "pipelines": final,                       # {"Risk": Pipeline, "Opportunity": Pipeline}
        "features": FEATURES,
        "model_names": {k: v[1] for k, v in best.items()},
        "trained_through": str(frame["date"].max().date()),
    }, MODELS_DIR / "best_model.joblib")
    print("\nSaved: model_comparison.csv, feature_importance.csv, best_model.joblib")
    print({k: v[1] for k, v in best.items()})


if __name__ == "__main__":
    main()
