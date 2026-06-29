"""Aerodynamic utilities for NACA geometry and pressure-coefficient data."""
from __future__ import annotations

from collections.abc import Iterable
import math
import re

import numpy as np
import pandas as pd

CASE_COLUMNS = ["reynolds", "flap_deg", "alpha_deg"]
CP_KINDS = ("inviscid", "viscous")
_NACA4_PATTERN = re.compile(r"NACA\s*([0-9]{4})", re.IGNORECASE)


def extract_naca4_code(value: str | None, default: str = "2412") -> str:
    """Return a four-digit NACA code from a label such as ``NACA 2412 - 12``."""

    if value is None:
        return default

    stripped = str(value).strip()
    if re.fullmatch(r"[0-9]{4}", stripped):
        return stripped

    match = _NACA4_PATTERN.search(stripped)
    if match:
        return match.group(1)

    return default


def naca4_coordinates(
    naca_code: str = "2412",
    *,
    chord: float = 1.0,
    n_points: int = 201,
    x: Iterable[float] | None = None,
    thickness_ratio: float | None = None,
    flap_deflection_deg: float = 0.0,
    flap_hinge: float = 0.75,
    closed_trailing_edge: bool = True,
) -> pd.DataFrame:
    """Calculate upper, lower, and camber-line coordinates for a NACA 4-digit foil.

    Positive flap deflection rotates the trailing-edge portion downward about
    ``flap_hinge`` expressed as a fraction of chord.
    """

    code = extract_naca4_code(naca_code)
    if not re.fullmatch(r"[0-9]{4}", code):
        raise ValueError(f"Expected a four-digit NACA code, got {naca_code!r}.")
    if chord <= 0:
        raise ValueError("chord must be positive.")
    if not 0.0 <= flap_hinge <= 1.0:
        raise ValueError("flap_hinge must be between 0 and 1.")

    if x is None:
        if n_points < 2:
            raise ValueError("n_points must be at least 2.")
        beta = np.linspace(0.0, math.pi, n_points)
        x_over_c = 0.5 * (1.0 - np.cos(beta))
    else:
        x_array = np.asarray(list(x), dtype=float)
        if x_array.ndim != 1 or len(x_array) < 2:
            raise ValueError("x must be a one-dimensional sequence with at least two values.")
        x_over_c = x_array / chord

    if np.any((x_over_c < 0.0) | (x_over_c > 1.0)):
        raise ValueError("x coordinates must lie inside the chord: 0 <= x <= chord.")

    max_camber = int(code[0]) / 100.0
    camber_position = int(code[1]) / 10.0
    thickness = thickness_ratio if thickness_ratio is not None else int(code[2:]) / 100.0
    if thickness <= 0:
        raise ValueError("thickness_ratio must be positive.")

    x_base = x_over_c * chord
    trailing_edge_coeff = 0.1036 if closed_trailing_edge else 0.1015
    y_thickness = (
        5.0
        * thickness
        * chord
        * (
            0.2969 * np.sqrt(x_over_c)
            - 0.1260 * x_over_c
            - 0.3516 * x_over_c**2
            + 0.2843 * x_over_c**3
            - trailing_edge_coeff * x_over_c**4
        )
    )

    camber_y_over_c = np.zeros_like(x_over_c)
    camber_slope = np.zeros_like(x_over_c)
    if max_camber > 0.0 and camber_position > 0.0:
        forward = x_over_c < camber_position
        aft = ~forward
        camber_y_over_c[forward] = (
            max_camber
            / camber_position**2
            * (2.0 * camber_position * x_over_c[forward] - x_over_c[forward] ** 2)
        )
        camber_slope[forward] = (
            2.0
            * max_camber
            / camber_position**2
            * (camber_position - x_over_c[forward])
        )
        camber_y_over_c[aft] = (
            max_camber
            / (1.0 - camber_position) ** 2
            * (
                (1.0 - 2.0 * camber_position)
                + 2.0 * camber_position * x_over_c[aft]
                - x_over_c[aft] ** 2
            )
        )
        camber_slope[aft] = (
            2.0
            * max_camber
            / (1.0 - camber_position) ** 2
            * (camber_position - x_over_c[aft])
        )

    camber_y = camber_y_over_c * chord
    theta = np.arctan(camber_slope)
    upper_x = x_base - y_thickness * np.sin(theta)
    upper_y = camber_y + y_thickness * np.cos(theta)
    lower_x = x_base + y_thickness * np.sin(theta)
    lower_y = camber_y - y_thickness * np.cos(theta)
    camber_x = x_base.copy()

    if not np.isclose(flap_deflection_deg, 0.0):
        hinge_x = flap_hinge * chord
        hinge_y = float(np.interp(hinge_x, x_base, camber_y))
        flap_mask = x_base >= hinge_x
        angle = -math.radians(flap_deflection_deg)
        cos_angle = math.cos(angle)
        sin_angle = math.sin(angle)

        def rotate(points_x: np.ndarray, points_y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            rotated_x = points_x.copy()
            rotated_y = points_y.copy()
            dx = rotated_x[flap_mask] - hinge_x
            dy = rotated_y[flap_mask] - hinge_y
            rotated_x[flap_mask] = hinge_x + dx * cos_angle - dy * sin_angle
            rotated_y[flap_mask] = hinge_y + dx * sin_angle + dy * cos_angle
            return rotated_x, rotated_y

        camber_x, camber_y = rotate(camber_x, camber_y)
        upper_x, upper_y = rotate(upper_x, upper_y)
        lower_x, lower_y = rotate(lower_x, lower_y)

    return pd.DataFrame(
        {
            "x_over_c": x_over_c,
            "camber_x": camber_x,
            "camber_y": camber_y,
            "upper_x": upper_x,
            "upper_y": upper_y,
            "lower_x": lower_x,
            "lower_y": lower_y,
        }
    )


def integrate_pressure_coefficients(
    case_df: pd.DataFrame,
    *,
    cp_kind: str = "viscous",
    naca_code: str | None = None,
    chord: float = 1.0,
    flap_hinge: float = 0.75,
    flap_deflection_deg: float | None = None,
    moment_reference: float = 0.25,
) -> dict[str, float]:
    """Integrate one pressure case into approximate CL, pressure CD, and CM.

    ``cp_kind`` selects the XFLR5 pressure model to integrate: ``"inviscid"``
    uses Cpi-derived columns and ``"viscous"`` uses Cpv-derived columns. The
    processed XFLR5 data stores Cp values against ``x_percent`` rather than
    exported surface coordinates, so ``*_cp`` outputs are reconstructed
    approximations. If global XFLR5 coefficients are present in ``case_df``,
    they are returned as ``cl_xflr5``, ``cd_xflr5``, and ``cm_xflr5`` for
    comparison.
    """

    if cp_kind not in CP_KINDS:
        raise ValueError(f"cp_kind must be one of {CP_KINDS}, got {cp_kind!r}.")

    lower_cp_column = f"cp_lower_{cp_kind}"
    upper_cp_column = f"cp_upper_{cp_kind}"
    required_columns = {"x_percent", lower_cp_column, upper_cp_column, *CASE_COLUMNS}
    missing_columns = sorted(required_columns.difference(case_df.columns))
    if missing_columns:
        raise ValueError(f"case_df is missing columns: {missing_columns}")

    frame = case_df.sort_values("x_percent").reset_index(drop=True)
    if frame.empty:
        raise ValueError("case_df must contain at least one pressure point.")

    for column in CASE_COLUMNS:
        if frame[column].nunique(dropna=True) != 1:
            raise ValueError(f"case_df must contain exactly one {column} value.")

    if naca_code is None:
        airfoil_name = frame["airfoil_name"].iloc[0] if "airfoil_name" in frame else None
        naca_code = extract_naca4_code(airfoil_name)

    alpha_deg = float(frame["alpha_deg"].iloc[0])
    flap_deg = (
        float(frame["flap_deg"].iloc[0])
        if flap_deflection_deg is None
        else float(flap_deflection_deg)
    )
    x_over_c = frame["x_percent"].to_numpy(dtype=float) / 100.0
    cp_lower = frame[lower_cp_column].to_numpy(dtype=float)
    cp_upper = frame[upper_cp_column].to_numpy(dtype=float)

    geometry = naca4_coordinates(
        naca_code,
        chord=chord,
        x=x_over_c * chord,
        flap_deflection_deg=flap_deg,
        flap_hinge=flap_hinge,
    )
    upper_y_over_c = geometry["upper_y"].to_numpy(dtype=float) / chord
    lower_y_over_c = geometry["lower_y"].to_numpy(dtype=float) / chord
    gradient_order = 2 if len(frame) > 2 else 1
    upper_slope = np.gradient(upper_y_over_c, x_over_c, edge_order=gradient_order)
    lower_slope = np.gradient(lower_y_over_c, x_over_c, edge_order=gradient_order)

    cn = float(np.trapezoid(cp_lower - cp_upper, x_over_c))
    ca = float(np.trapezoid(cp_upper * upper_slope - cp_lower * lower_slope, x_over_c))
    alpha_rad = math.radians(alpha_deg)
    cl = cn * math.cos(alpha_rad) - ca * math.sin(alpha_rad)
    cd_pressure = cn * math.sin(alpha_rad) + ca * math.cos(alpha_rad)
    cm = float(np.trapezoid((cp_upper - cp_lower) * (x_over_c - moment_reference), x_over_c))

    result = {
        "reynolds": float(frame["reynolds"].iloc[0]),
        "alpha_deg": alpha_deg,
        "flap_deg": float(frame["flap_deg"].iloc[0]),
        "cp_kind": cp_kind,
        "cn_cp": cn,
        "ca_cp": ca,
        "cl_cp": float(cl),
        "cd_cp": float(cd_pressure),
        "cm_cp": cm,
        "n_points": float(len(frame)),
    }
    for coefficient in ["cl", "cd", "cm"]:
        if coefficient in frame.columns:
            result[f"{coefficient}_xflr5"] = float(frame[coefficient].iloc[0])
    return result


def integrate_pressure_cases(
    df: pd.DataFrame,
    *,
    cp_kind: str = "viscous",
    naca_code: str | None = None,
    chord: float = 1.0,
    flap_hinge: float = 0.75,
) -> pd.DataFrame:
    """Integrate all unique Reynolds/flap/alpha pressure cases in a dataframe."""

    records = [
        integrate_pressure_coefficients(
            case_df,
            cp_kind=cp_kind,
            naca_code=naca_code,
            chord=chord,
            flap_hinge=flap_hinge,
        )
        for _, case_df in df.groupby(CASE_COLUMNS, sort=True)
    ]
    return pd.DataFrame.from_records(records)
