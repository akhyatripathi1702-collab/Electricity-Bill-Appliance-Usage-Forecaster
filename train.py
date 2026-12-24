import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from src.config import (
    DATA_PATH,
    MODELS_DIR,
    SPIKE_MIN_EXCESS_KWH,
    SPIKE_RATIO_THRESHOLD,
    SPIKE_Z_THRESHOLD,
)
from src.features import build_features, chronological_split


def evaluate_predictions(name: str, y_true: pd.Series, y_pred: np.ndarray) -> dict:
    mae = mean_absolute_error(y_true, y_pred)
    rmse = root_mean_squared_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    print(f"{name:24s} | MAE: {mae:6.2f} kWh | RMSE: {rmse:6.2f} kWh | R2: {r2:6.4f}")
    return {"model": name, "mae": mae, "rmse": rmse, "r2": r2}


def main():
    df = pd.read_csv(DATA_PATH)
    featured_df = build_features(df)
    _, _, X_train, y_train, X_test, y_test = chronological_split(featured_df)

    lin_model = Pipeline([
        ("scaler", StandardScaler()),
        ("regressor", LinearRegression()),
    ])

    tree_model = DecisionTreeRegressor(
        max_depth=6,
        min_samples_split=10,
        min_samples_leaf=5,
        random_state=42,
    )

    lin_model.fit(X_train, y_train)
    tree_model.fit(X_train, y_train)

    print("\n--- Test Set Performance ---")
    lin_test_pred = lin_model.predict(X_test)
    tree_test_pred = tree_model.predict(X_test)

    evaluate_predictions("Linear Regression", y_test, lin_test_pred)
    evaluate_predictions("Decision Tree Regressor", y_test, tree_test_pred)

    train_residuals = y_train.to_numpy() - tree_model.predict(X_train)
    spike_stats = {
        "residual_mean": float(np.mean(train_residuals)),
        "residual_std": float(np.std(train_residuals, ddof=1)),
        "z_threshold": SPIKE_Z_THRESHOLD,
        "ratio_threshold": SPIKE_RATIO_THRESHOLD,
        "min_excess_kwh": SPIKE_MIN_EXCESS_KWH,
    }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(lin_model, MODELS_DIR / "linear_regression.joblib")
    joblib.dump(tree_model, MODELS_DIR / "decision_tree.joblib")
    joblib.dump(spike_stats, MODELS_DIR / "spike_stats.joblib")
    print(f"\nSaved models and spike stats to {MODELS_DIR}")


if __name__ == "__main__":
    main()