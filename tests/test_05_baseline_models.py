from __future__ import annotations

import numpy as np
import pandas as pd

from cp_surrogate.data import FEATURE_COLUMNS, TARGET_COLUMNS
from cp_surrogate.models import LinearCpInterpolator, make_sklearn_linear_regression_pipeline


def _linear_targets(reynolds: float, flap_deg: float, alpha_deg: float, x_percent: float):
    base = 0.001 * reynolds + 2.0 * flap_deg + 3.0 * alpha_deg + 0.5 * x_percent
    return {
        "cp_lower_inviscid": base,
        "cp_lower_viscous": base + 1.0,
        "cp_upper_inviscid": -base,
        "cp_upper_viscous": 2.0 * base,
    }


def _linear_pressure_dataframe() -> pd.DataFrame:
    records = []
    for reynolds in [300_000.0, 400_000.0]:
        for flap_deg in [9.0, 12.0]:
            for alpha_deg in [2.0, 4.0]:
                for x_percent in [0.0, 100.0]:
                    records.append(
                        {
                            "reynolds": reynolds,
                            "flap_deg": flap_deg,
                            "alpha_deg": alpha_deg,
                            "x_percent": x_percent,
                            **_linear_targets(reynolds, flap_deg, alpha_deg, x_percent),
                        }
                    )
    return pd.DataFrame.from_records(records)


def test_linear_interpolator_matches_linear_field_inside_case_grid() -> None:
    interpolator = LinearCpInterpolator().fit(_linear_pressure_dataframe())

    predicted = interpolator.predict_point(
        reynolds=350_000.0,
        flap_deg=11.0,
        alpha_deg=3.0,
        x_percent=25.0,
    )
    expected = np.array(
        list(_linear_targets(350_000.0, 11.0, 3.0, 25.0).values()),
        dtype=float,
    )

    np.testing.assert_allclose(predicted, expected)


def test_linear_interpolator_predict_accepts_project_feature_order() -> None:
    interpolator = LinearCpInterpolator().fit(_linear_pressure_dataframe())
    X = pd.DataFrame(
        [
            {
                "reynolds": 350_000.0,
                "alpha_deg": 3.0,
                "flap_deg": 11.0,
                "x_percent": 25.0,
            }
        ],
        columns=FEATURE_COLUMNS,
    )

    prediction = interpolator.predict(X)

    assert prediction.shape == (1, len(TARGET_COLUMNS))


def test_sklearn_linear_pipeline_fits_multioutput_linear_mapping() -> None:
    X = np.array(
        [
            [300_000.0, -2.0, 0.0, 0.0],
            [400_000.0, 0.0, 3.0, 25.0],
            [500_000.0, 2.0, 6.0, 50.0],
            [600_000.0, 4.0, 9.0, 75.0],
            [700_000.0, 6.0, 12.0, 100.0],
        ],
        dtype=float,
    )
    weights = np.array(
        [
            [1e-6, 0.2, -0.1, 0.01],
            [-2e-6, 0.3, 0.4, -0.02],
            [1.5e-6, -0.1, 0.2, 0.03],
            [0.5e-6, 0.0, -0.3, 0.04],
        ],
        dtype=float,
    )
    y = X @ weights.T + np.array([0.1, -0.2, 0.3, -0.4])

    model = make_sklearn_linear_regression_pipeline(alpha=0.0, normalize=True)
    model.fit(X, y)

    np.testing.assert_allclose(model.predict(X), y, atol=1e-8)
