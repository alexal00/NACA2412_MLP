"""Data loading and parsing helpers for XFLR5 pressure exports."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import pandas as pd

FEATURE_COLUMNS = ["reynolds", "alpha_deg", "flap_deg", "x_percent"]
TARGET_COLUMNS = [
    "cp_lower_inviscid",
    "cp_lower_viscous",
    "cp_upper_inviscid",
    "cp_upper_viscous",
]
CASE_COLUMNS = ["reynolds", "alpha_deg", "flap_deg"]
FILE_PATTERN = re.compile(
    r"^Re_(?P<re_million>\d+(?:\.\d+)?)_(?P<flap_deg>-?\d+(?:\.\d+)?)\.csv$"
    )

@dataclass(frozen=True)
class FileMeta:
    source_file: str
    reynolds_million: float
    flap_deg: float


def parse_numeric_row(line: str, expected_items: int) -> list[float] | None:
    parts = [part.strip() for part in line.split(",")]
    if len(parts) != expected_items:
        return None
    try:
        return [float(part) for part in parts]
    except ValueError:
        return None


def _paired_surface_records(
    cp_rows: list[tuple[float, float]],
    *,
    source_file: str,
    alpha_deg: float,
) -> list[dict[str, float | int | bool]]:
    """Pair XFLR5 lower/upper surface rows into chordwise pressure records.

    XFLR5 writes Cp rows around the airfoil surface: upper surface from trailing
    edge to leading edge, then lower surface from leading edge to trailing edge.
    Most provided files contain a single shared leading-edge row, so odd-length
    blocks are split as ``upper + lower - shared_le``.
    """

    raw_points = len(cp_rows)
    if raw_points < 3:
        raise ValueError(
            f"Bloque Cpi/Cpv demasiado corto en {source_file}, alpha={alpha_deg:g}: "
            f"{raw_points} puntos"
        )

    leading_edge_shared = bool(raw_points % 2)
    if leading_edge_shared:
        points_per_surface = (raw_points + 1) // 2
        upper_start_index = points_per_surface - 1
    else:
        points_per_surface = raw_points // 2
        upper_start_index = points_per_surface

    if raw_points - upper_start_index != points_per_surface:
        raise ValueError(
            f"No se pueden emparejar las superficies en {source_file}, "
            f"alpha={alpha_deg:g}: {raw_points} puntos Cpi/Cpv"
        )

    denominator = points_per_surface - 1 if points_per_surface > 1 else 1
    records: list[dict[str, float | int | bool]] = []
    for point_index in range(points_per_surface):
        upper_raw_point_index = points_per_surface - 1 - point_index
        lower_raw_point_index = upper_start_index + point_index
        lower_cpi, lower_cpv = cp_rows[lower_raw_point_index]
        upper_cpi, upper_cpv = cp_rows[upper_raw_point_index]
        records.append(
            {
                "point_index": point_index,
                "lower_raw_point_index": lower_raw_point_index,
                "upper_raw_point_index": upper_raw_point_index,
                "raw_points_in_block": raw_points,
                "points_in_block": points_per_surface,
                "leading_edge_shared": leading_edge_shared,
                "x_percent": 100.0 * point_index / denominator,
                "cp_lower_inviscid": lower_cpi,
                "cp_lower_viscous": lower_cpv,
                "cp_upper_inviscid": upper_cpi,
                "cp_upper_viscous": upper_cpv,
            }
        )
    return records


def parse_xflr5_file(file_path: Path):
    """Parse one XFLR5 pressure CSV file.

    Return a dataframe with one row per chordwise pressure point.

    Required output columns:
    - reynolds
    - alpha_deg
    - flap_deg
    - point_index
    - x_percent
    - cp_lower_inviscid
    - cp_lower_viscous
    - cp_upper_inviscid
    - cp_upper_viscous
    - cl
    - cd
    - cm
    """

    match = FILE_PATTERN.match(file_path.name)
    if not match:
        raise ValueError(f"No filename: {file_path.name}")

    file_meta = FileMeta(
        source_file=file_path.name,
        reynolds_million=float(match.group("re_million")),
        flap_deg=float(match.group("flap_deg")),
    )

    lines = file_path.read_text(encoding="utf-8", errors="replace").splitlines()
    airfoil_name = ""
    for line in lines:
        stripped = line.strip()
        if stripped and stripped.lower() != "xflr5 v6.58" and not stripped.startswith("Reynolds ="):
            airfoil_name = stripped
            break

    records: list[dict[str, float | int | str]] = []
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line.startswith("Reynolds ="):
            i += 1
            continue

        meta_parts = [part.strip() for part in lines[i].split(",")]
        if len(meta_parts) < 6:
            raise ValueError(f"Cabecera de Reynolds no válida en {file_path.name}: {lines[i]!r}")

        reynolds = float(meta_parts[1])
        mach = float(meta_parts[3])
        ncrit = float(meta_parts[5])

        if i + 2 >= len(lines):
            raise ValueError(f"Bloque incompleto en {file_path.name} cerca de la línea {i + 1}")

        alpha_values = parse_numeric_row(lines[i + 2], expected_items=8)
        if alpha_values is None:
            raise ValueError(
                f"Fila de coeficientes no válida en {file_path.name} cerca de la línea {i + 3}: {lines[i + 2]!r}"
            )
        alpha_deg, cd, cl, cm, xtr1, xtr2, tehmom, cpmn = alpha_values

        data_header_index = i + 3
        if data_header_index >= len(lines) or lines[data_header_index].strip() != "Cpi,Cpv":
            raise ValueError(
                f"Cabecera de presiones no encontrada en {file_path.name} cerca de la línea {data_header_index + 1}"
            )

        cp_rows: list[tuple[float, float]] = []
        j = data_header_index + 1
        while j < len(lines):
            raw_line = lines[j].strip()
            if not raw_line:
                break
            if raw_line.startswith("Reynolds ="):
                break

            cp_values = parse_numeric_row(raw_line, expected_items=2)
            if cp_values is None:
                raise ValueError(
                    f"Fila Cpi/Cpv no válida en {file_path.name} cerca de la línea {j + 1}: {lines[j]!r}"
                )

            cp_rows.append((cp_values[0], cp_values[1]))
            j += 1

        base_record = {
            "source_file": file_meta.source_file,
            "airfoil_name": airfoil_name,
            "reynolds_million": file_meta.reynolds_million,
            "reynolds": reynolds,
            "mach": mach,
            "ncrit": ncrit,
            "flap_deg": file_meta.flap_deg,
            "alpha_deg": alpha_deg,
            "cd": cd,
            "cl": cl,
            "cm": cm,
            "xtr1": xtr1,
            "xtr2": xtr2,
            "tehmom": tehmom,
            "cpmn": cpmn,
        }
        for pressure_record in _paired_surface_records(
            cp_rows,
            source_file=file_meta.source_file,
            alpha_deg=alpha_deg,
        ):
            records.append(
                {
                    **base_record,
                    **pressure_record,
                }
            )

        i = j + 1

    if not records:
        raise ValueError(f"No se han encontrado datos en {file_path.name}")

    return pd.DataFrame.from_records(records)


def build_pressure_dataframe(raw_dir: Path):
    """Parse all raw Re_*.csv files and concatenate them."""

    csv_files = sorted(raw_dir.glob("Re_*.csv"))

    if not csv_files:
        raise FileNotFoundError(f"No files with pattern Re_*.csv foun in:{raw_dir}")
    
    file_parsed = [parse_xflr5_file(file) for file in csv_files]
    df = pd.concat(file_parsed, ignore_index=True)
    df = df.sort_values(
        ["reynolds", "flap_deg", "alpha_deg", "point_index"], ignore_index=True
    )

    return df

def save_processed_dataset(df, output_path: Path) -> None:
    """Save the processed dataset as CSV or parquet."""
    csv_path = output_path.with_suffix(".csv")
    df.to_csv(csv_path, index=False)
    print(f"Data saved to: {csv_path.name}")
