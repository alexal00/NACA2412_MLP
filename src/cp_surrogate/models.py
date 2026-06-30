"""Baseline models for pressure-coefficient prediction.

The final neural network should be compared against lightweight baselines:

- local linear interpolation over nearby aerodynamic cases,
- a Keras linear regression model with no hidden layers,
- polynomial Ridge regression up to third order,
- random-forest regression.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product

import numpy as np
import pandas as pd

from cp_surrogate.data import FEATURE_COLUMNS, TARGET_COLUMNS

CASE_FEATURE_COLUMNS = ("reynolds", "flap_deg", "alpha_deg")
ROW_FEATURE_COLUMNS = tuple(FEATURE_COLUMNS)
DEFAULT_TARGET_COLUMNS = tuple(TARGET_COLUMNS)


def _require_columns(df: pd.DataFrame, columns: tuple[str, ...] | list[str]) -> None:
    missing_columns = sorted(set(columns).difference(df.columns))
    if missing_columns:
        raise ValueError(f"Dataframe is missing required columns: {missing_columns}")


def _as_2d_array(
    data: pd.DataFrame | np.ndarray | list[list[float]] | list[float],
    *,
    columns: tuple[str, ...] | list[str] | None = None,
    name: str,
) -> np.ndarray:
    if isinstance(data, pd.DataFrame):
        if columns is not None:
            _require_columns(data, list(columns))
            array = data[list(columns)].to_numpy(dtype=float)
        else:
            array = data.to_numpy(dtype=float)
    else:
        array = np.asarray(data, dtype=float)

    if array.ndim == 1:
        array = array.reshape(1, -1)
    if array.ndim != 2:
        raise ValueError(f"{name} must be a 2D array or dataframe.")
    return array


def _as_target_array(
    y: pd.DataFrame | pd.Series | np.ndarray | list[list[float]] | list[float],
    *,
    target_columns: tuple[str, ...] | list[str] | None = DEFAULT_TARGET_COLUMNS,
) -> np.ndarray:
    if isinstance(y, pd.DataFrame):
        if target_columns is not None and set(target_columns).issubset(y.columns):
            array = y[list(target_columns)].to_numpy(dtype=float)
        else:
            array = y.to_numpy(dtype=float)
    elif isinstance(y, pd.Series):
        array = y.to_numpy(dtype=float)
    else:
        array = np.asarray(y, dtype=float)

    if array.ndim == 1:
        array = array.reshape(-1, 1)
    if array.ndim != 2:
        raise ValueError("Targets must be a 1D/2D array, series, or dataframe.")
    return array


def _validate_column_count(
    array: np.ndarray,
    columns: tuple[str, ...] | list[str] | None,
    *,
    name: str,
) -> None:
    if columns is not None and array.shape[1] != len(columns):
        raise ValueError(
            f"{name} has {array.shape[1]} columns, but {len(columns)} names were "
            f"provided: {tuple(columns)}."
        )


def feature_target_arrays(
    df: pd.DataFrame,
    *,
    feature_columns: tuple[str, ...] | list[str] = ROW_FEATURE_COLUMNS,
    target_columns: tuple[str, ...] | list[str] = DEFAULT_TARGET_COLUMNS,
) -> tuple[np.ndarray, np.ndarray]:
    """Return model-ready feature and target arrays from a pressure dataframe."""

    _require_columns(df, [*feature_columns, *target_columns])
    return (
        df[list(feature_columns)].to_numpy(dtype=float),
        df[list(target_columns)].to_numpy(dtype=float),
    )


@dataclass
class LinearCpInterpolator:
    """Multilinear Cp interpolation over Reynolds, flap, alpha, and position.

    The data is stored as one Cp curve per aerodynamic case
    ``(reynolds, flap_deg, alpha_deg)``. For a query point, the interpolator
    first interpolates along ``x_percent`` inside each neighbouring case curve,
    then blends the neighbouring cases linearly in Reynolds/flap/alpha space.

    If a rectangular interpolation corner is missing from the database, the
    available neighbouring corners are renormalized. If no corner exists, the
    model falls back to inverse-distance weighting of the closest cases.
    """

    feature_columns: tuple[str, ...] = ROW_FEATURE_COLUMNS
    target_columns: tuple[str, ...] = DEFAULT_TARGET_COLUMNS
    case_feature_columns: tuple[str, ...] = CASE_FEATURE_COLUMNS
    position_column: str = "x_percent"
    bounds_error: bool = False
    fallback_neighbors: int = 8
    axes_: dict[str, np.ndarray] = field(init=False, default_factory=dict)
    case_curves_: dict[tuple[float, ...], tuple[np.ndarray, np.ndarray]] = field(
        init=False, default_factory=dict
    )
    case_keys_: list[tuple[float, ...]] = field(init=False, default_factory=list)
    case_points_: np.ndarray = field(init=False, repr=False)
    case_scale_: np.ndarray = field(init=False, repr=False)

    def fit(self, df: pd.DataFrame) -> "LinearCpInterpolator":
        """Fit the interpolator from a processed pressure dataframe."""

        required_columns = [
            *self.case_feature_columns,
            self.position_column,
            *self.target_columns,
        ]
        _require_columns(df, required_columns)

        frame = df[required_columns].dropna().copy()
        if frame.empty:
            raise ValueError("Cannot fit interpolator on an empty dataframe.")

        self.axes_ = {
            column: np.sort(frame[column].astype(float).unique())
            for column in self.case_feature_columns
        }
        self.case_curves_ = {}
        group_columns = list(self.case_feature_columns)
        for key, group in frame.groupby(group_columns, sort=True):
            if not isinstance(key, tuple):
                key = (key,)
            case_key = tuple(float(value) for value in key)
            curve = (
                group.groupby(self.position_column, sort=True)[list(self.target_columns)]
                .mean()
                .sort_index()
            )
            x_values = curve.index.to_numpy(dtype=float)
            y_values = curve.to_numpy(dtype=float)
            self.case_curves_[case_key] = (x_values, y_values)

        if not self.case_curves_:
            raise ValueError("No aerodynamic case curves were found.")

        self.case_keys_ = list(self.case_curves_)
        self.case_points_ = np.asarray(self.case_keys_, dtype=float)
        case_scale = np.ptp(self.case_points_, axis=0)
        case_scale[case_scale == 0.0] = 1.0
        self.case_scale_ = case_scale
        return self

    def predict_point(
        self,
        reynolds: float,
        flap_deg: float,
        alpha_deg: float,
        x_percent: float,
    ) -> np.ndarray:
        """Predict Cp targets for one ``(Re, flap, alpha, x_percent)`` point."""

        self._check_is_fitted()
        query = {
            "reynolds": float(reynolds),
            "flap_deg": float(flap_deg),
            "alpha_deg": float(alpha_deg),
            self.position_column: float(x_percent),
        }
        corner_prediction = self._predict_from_interpolation_corners(query)
        if corner_prediction is not None:
            return corner_prediction
        return self._predict_from_nearest_cases(query)

    def predict(self, X: pd.DataFrame | np.ndarray | list[list[float]]) -> np.ndarray:
        """Predict Cp targets for a dataframe or array of row-wise features."""

        self._check_is_fitted()
        features = _as_2d_array(X, columns=self.feature_columns, name="X")
        if features.shape[1] != len(self.feature_columns):
            raise ValueError(
                f"Expected {len(self.feature_columns)} features in order "
                f"{self.feature_columns}, got {features.shape[1]}."
            )
        column_index = {column: index for index, column in enumerate(self.feature_columns)}
        required = [*self.case_feature_columns, self.position_column]
        missing = sorted(set(required).difference(column_index))
        if missing:
            raise ValueError(f"feature_columns is missing required entries: {missing}")

        predictions = []
        for row in features:
            predictions.append(
                self.predict_point(
                    reynolds=row[column_index["reynolds"]],
                    flap_deg=row[column_index["flap_deg"]],
                    alpha_deg=row[column_index["alpha_deg"]],
                    x_percent=row[column_index[self.position_column]],
                )
            )
        return np.vstack(predictions)

    def predict_dataframe(
        self,
        X: pd.DataFrame | np.ndarray | list[list[float]],
    ) -> pd.DataFrame:
        """Predict and return a dataframe with one column per Cp target."""

        index = X.index if isinstance(X, pd.DataFrame) else None
        return pd.DataFrame(self.predict(X), columns=self.target_columns, index=index)

    def _check_is_fitted(self) -> None:
        if not self.case_curves_:
            raise RuntimeError("Fit the interpolator before calling predict.")

    def _axis_bracket(self, column: str, value: float) -> list[tuple[float, float]]:
        axis = self.axes_[column]
        if value < axis[0]:
            if self.bounds_error:
                raise ValueError(f"{column}={value:g} is below the fitted range.")
            return [(float(axis[0]), 1.0)]
        if value > axis[-1]:
            if self.bounds_error:
                raise ValueError(f"{column}={value:g} is above the fitted range.")
            return [(float(axis[-1]), 1.0)]

        insertion_index = int(np.searchsorted(axis, value))
        if insertion_index < len(axis) and np.isclose(axis[insertion_index], value):
            return [(float(axis[insertion_index]), 1.0)]
        if insertion_index == 0:
            return [(float(axis[0]), 1.0)]

        lower = float(axis[insertion_index - 1])
        upper = float(axis[insertion_index])
        fraction = (value - lower) / (upper - lower)
        return [(lower, 1.0 - fraction), (upper, fraction)]

    def _predict_from_interpolation_corners(
        self,
        query: dict[str, float],
    ) -> np.ndarray | None:
        brackets = [
            self._axis_bracket(column, query[column])
            for column in self.case_feature_columns
        ]
        weighted_sum = np.zeros(len(self.target_columns), dtype=float)
        total_weight = 0.0

        for corner in product(*brackets):
            case_key = tuple(value for value, _ in corner)
            case_curve = self.case_curves_.get(case_key)
            if case_curve is None:
                continue
            weight = float(np.prod([axis_weight for _, axis_weight in corner]))
            if weight <= 0.0:
                continue
            weighted_sum += weight * self._interpolate_position(case_curve, query)
            total_weight += weight

        if total_weight == 0.0:
            return None
        return weighted_sum / total_weight

    def _predict_from_nearest_cases(self, query: dict[str, float]) -> np.ndarray:
        if self.fallback_neighbors <= 0:
            raise ValueError("No interpolation corners were available for this query.")

        query_case = np.asarray(
            [query[column] for column in self.case_feature_columns],
            dtype=float,
        )
        distances = np.linalg.norm((self.case_points_ - query_case) / self.case_scale_, axis=1)
        exact_matches = np.flatnonzero(np.isclose(distances, 0.0))
        if len(exact_matches):
            indexes = exact_matches[:1]
            weights = np.ones(1, dtype=float)
        else:
            neighbor_count = min(self.fallback_neighbors, len(self.case_keys_))
            indexes = np.argpartition(distances, neighbor_count - 1)[:neighbor_count]
            weights = 1.0 / np.maximum(distances[indexes], 1e-12)

        weighted_sum = np.zeros(len(self.target_columns), dtype=float)
        total_weight = float(np.sum(weights))
        for index, weight in zip(indexes, weights, strict=True):
            case_curve = self.case_curves_[self.case_keys_[int(index)]]
            weighted_sum += float(weight) * self._interpolate_position(case_curve, query)
        return weighted_sum / total_weight

    def _interpolate_position(
        self,
        case_curve: tuple[np.ndarray, np.ndarray],
        query: dict[str, float],
    ) -> np.ndarray:
        x_values, y_values = case_curve
        position = query[self.position_column]
        if self.bounds_error and (position < x_values[0] or position > x_values[-1]):
            raise ValueError(
                f"{self.position_column}={position:g} is outside the fitted position range."
            )
        return np.asarray(
            [
                np.interp(position, x_values, y_values[:, target_index])
                for target_index in range(y_values.shape[1])
            ],
            dtype=float,
        )


def _import_keras():
    try:
        import tensorflow as tf  # type: ignore[import-not-found]

        return tf.keras
    except ImportError:
        try:
            import os

            os.environ.setdefault("KERAS_BACKEND", "torch")
            import keras  # type: ignore[import-not-found]

            return keras
        except ImportError as exc:
            raise ImportError("Install tensorflow or keras to build Keras models.") from exc


def build_keras_linear_regression(
    *,
    input_dim: int,
    output_dim: int,
    normalize: bool = True,
    X_adapt: np.ndarray | None = None,
    learning_rate: float = 1e-2,
    l2_value: float = 0.0,
):
    """Build a one-layer Keras linear regression model.

    Fitting and hyperparameter search are handled by ``scripts/train_baselines.py``.
    """

    keras = _import_keras()
    inputs = keras.Input(shape=(input_dim,), name="features")
    features = inputs
    if normalize:
        if X_adapt is None:
            raise ValueError("Pass X_adapt when normalize=True.")
        normalizer = keras.layers.Normalization(axis=-1, name="feature_normalization")
        normalizer.adapt(X_adapt)
        features = normalizer(features)

    regularizer = keras.regularizers.l2(l2_value) if l2_value else None
    outputs = keras.layers.Dense(
        output_dim,
        activation="linear",
        kernel_regularizer=regularizer,
        name="cp",
    )(features)
    model = keras.Model(inputs=inputs, outputs=outputs, name="linear_cp_regression")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mse",
        metrics=["mae"],
    )
    return model


def _import_sklearn_for_linear():
    try:
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        return Pipeline, Ridge, StandardScaler
    except ImportError as exc:
        raise ImportError("Install scikit-learn to build linear models.") from exc


def make_sklearn_linear_regression_pipeline(
    *,
    alpha: float = 1e-4,
    normalize: bool = True,
):
    """Build a scikit-learn linear Ridge regression pipeline without fitting it."""

    Pipeline, Ridge, StandardScaler = _import_sklearn_for_linear()
    return Pipeline(
        steps=[
            ("scaler", StandardScaler() if normalize else "passthrough"),
            ("regressor", Ridge(alpha=alpha)),
        ]
    )


def _import_sklearn_for_polynomial():
    try:
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import PolynomialFeatures, StandardScaler

        return Pipeline, PolynomialFeatures, Ridge, StandardScaler
    except ImportError as exc:
        raise ImportError("Install scikit-learn to build polynomial models.") from exc


def make_polynomial_regression_pipeline(
    *,
    degree: int = 3,
    alpha: float = 1e-4,
    normalize: bool = True,
):
    """Build a polynomial Ridge regression pipeline without fitting it."""

    if degree < 1 or degree > 3:
        raise ValueError("Polynomial baseline degree must be between 1 and 3.")
    Pipeline, PolynomialFeatures, Ridge, StandardScaler = _import_sklearn_for_polynomial()
    steps = [
        ("scaler", StandardScaler() if normalize else "passthrough"),
        ("polynomial", PolynomialFeatures(degree=degree, include_bias=False)),
        ("regressor", Ridge(alpha=alpha)),
    ]
    return Pipeline(steps=steps)


def _import_sklearn_for_random_forest():
    try:
        from sklearn.ensemble import RandomForestRegressor

        return RandomForestRegressor
    except ImportError as exc:
        raise ImportError("Install scikit-learn to build random-forest models.") from exc


def make_random_forest_regressor(
    *,
    n_estimators: int = 300,
    max_depth: int | None = None,
    min_samples_leaf: int = 1,
    max_features: float | str | None = 1.0,
    random_state: int = 42,
    n_jobs: int = -1,
):
    """Build a multi-output random-forest regressor without fitting it."""

    RandomForestRegressor = _import_sklearn_for_random_forest()
    return RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        random_state=random_state,
        n_jobs=n_jobs,
    )


__all__ = [
    "build_keras_linear_regression",
    "CASE_FEATURE_COLUMNS",
    "DEFAULT_TARGET_COLUMNS",
    "LinearCpInterpolator",
    "ROW_FEATURE_COLUMNS",
    "feature_target_arrays",
    "make_sklearn_linear_regression_pipeline",
    "make_polynomial_regression_pipeline",
    "make_random_forest_regressor",
]
