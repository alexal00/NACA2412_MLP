"""Regression metrics for two-output Cp prediction."""


def regression_metrics(y_true, y_pred, target_names=("cp_intrados", "cp_extrados")):
    """Return MAE, RMSE, R2, and max absolute error per target."""
    raise NotImplementedError("Implement metrics with numpy or scikit-learn.")


def case_level_metrics(df_with_predictions):
    """Compute errors grouped by Reynolds, alpha, and flap angle."""
    raise NotImplementedError("Group by case and compute RMSE per case.")

