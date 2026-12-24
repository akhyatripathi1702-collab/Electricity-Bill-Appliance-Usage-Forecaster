import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    root_mean_squared_error,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from src.config import DATA_PATH, MODELS_DIR, TARGET_COL
from src.features import MODEL_FEATURE_COLS, build_features, chronological_split
from src.predict import detect_spikes


def tune_tree_depth(X_train, y_train, X_test, y_test, depths=(2, 4, 6, 8, 10, None)):
    rows = []
    for depth in depths:
        model = DecisionTreeRegressor(
            max_depth=depth,
            min_samples_split=10,
            min_samples_leaf=5,
            random_state=42,
        )
        model.fit(X_train, y_train)
        train_pred = model.predict(X_train)
        test_pred = model.predict(X_test)
        rows.append({
            "max_depth": str(depth),
            "train_mae": round(mean_absolute_error(y_train, train_pred), 3),
            "test_mae": round(mean_absolute_error(y_test, test_pred), 3),
            "test_rmse": round(root_mean_squared_error(y_test, test_pred), 3),
            "test_r2": round(r2_score(y_test, test_pred), 4),
        })
    return pd.DataFrame(rows)


def top_features_table(lin_model: Pipeline, tree_model: DecisionTreeRegressor) -> pd.DataFrame:
    lin_coefs = lin_model.named_steps["regressor"].coef_
    tree_imps = tree_model.feature_importances_
    df_imp = pd.DataFrame({
        "feature": MODEL_FEATURE_COLS,
        "lin_std_coef": np.round(lin_coefs, 4),
        "lin_abs_coef": np.round(np.abs(lin_coefs), 4),
        "tree_importance": np.round(tree_imps, 4),
    })
    return df_imp.sort_values("tree_importance", ascending=False).reset_index(drop=True)


def spike_metrics(scored_test_df: pd.DataFrame) -> dict:
    if "is_spike" not in scored_test_df.columns:
        return {}
    y_true = scored_test_df["is_spike"].to_numpy()
    y_pred = scored_test_df["detected_spike"].to_numpy()
    return {
        "injected_spikes_in_test": int(y_true.sum()),
        "detected_spikes_in_test": int(y_pred.sum()),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 3),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 3),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 3),
    }


def main():
    raw_df = pd.read_csv(DATA_PATH)
    featured_df = build_features(raw_df)
    _, test_df, X_train, y_train, X_test, y_test = chronological_split(featured_df)

    lin_model = joblib.load(MODELS_DIR / "linear_regression.joblib")
    tree_model = joblib.load(MODELS_DIR / "decision_tree.joblib")
    spike_stats = joblib.load(MODELS_DIR / "spike_stats.joblib")

    print("\n--- Decision Tree Depth Tuning ---")
    depth_df = tune_tree_depth(X_train, y_train, X_test, y_test)
    print(depth_df.to_string(index=False))

    print("\n--- Top Feature Weights & Importances ---")
    imp_df = top_features_table(lin_model, tree_model)
    print(imp_df.head(10).to_string(index=False))

    tree_test_preds = tree_model.predict(X_test)
    scored_test = detect_spikes(test_df, tree_test_preds, spike_stats)
    print("\n--- Test Set Spike Detection Metrics ---")
    print(spike_metrics(scored_test))


if __name__ == "__main__":
    main()