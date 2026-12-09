import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
    root_mean_squared_error)

def evaluate(model, X: pd.DataFrame, y: pd.Series) -> dict[str, float]:
    pred = model.predict(X)

    return {
        "rmse": float(root_mean_squared_error(y_true=y, predict=pred)),
        "mae": float(mean_absolute_error(y_true=y, y_pred=pred)),
        "mape": float(mean_absolute_percentage_error(y_true=y, y_pred=pred)),
        "r2": float(r2_score(y_true=y, y_pred=pred))
    }