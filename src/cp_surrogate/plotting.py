"""Plotting scaffolds for Cp surrogate evaluation."""


def plot_loss_curve(history, output_path=None):
    """Plot training and validation loss vs epoch."""
    raise NotImplementedError("Use matplotlib and save to reports/figures.")


def plot_predicted_vs_true(y_true, y_pred, output_path=None):
    """Scatter predicted Cp values against true Cp values."""
    raise NotImplementedError("Create one panel per target.")


def plot_cp_curve(case_df, prediction_df, output_path=None):
    """Plot true and predicted Cp curves with inverted y-axis."""
    raise NotImplementedError("Plot intrados and extrados vs x_percent.")


def plot_residuals(df_with_predictions, output_path=None):
    """Plot residuals against x_percent and predicted Cp."""
    raise NotImplementedError("Use residual = y_true - y_pred.")

