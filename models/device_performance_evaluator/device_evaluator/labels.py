"""Regression-calibrated Low, Medium, and High PCE label construction."""

from __future__ import annotations

import numpy as np
import pandas as pd

LABEL_NAMES = {0: "Low PCE", 1: "Medium PCE", 2: "High PCE"}


def fit_label_boundaries(table: pd.DataFrame) -> dict[str, tuple[float, float]]:
    required = {"PVK_Eg", "year", "PCE"}
    missing = required - set(table.columns)
    if missing:
        raise ValueError(f"Label table is missing columns: {sorted(missing)}")
    bandgap_slope, bandgap_intercept = np.polyfit(table.PVK_Eg, table.PCE, 1)
    year_slope, year_intercept = np.polyfit(table.year, table.PCE, 1)
    return {
        "bandgap": (float(bandgap_slope), float(bandgap_intercept)),
        "year": (float(year_slope), float(year_intercept)),
    }


def assign_performance_labels(
    table: pd.DataFrame, boundaries: dict[str, tuple[float, float]] | None = None
) -> pd.DataFrame:
    boundaries = boundaries or fit_label_boundaries(table)
    output = table.copy()
    bg_slope, bg_intercept = boundaries["bandgap"]
    year_slope, year_intercept = boundaries["year"]
    output["bandgap_boundary_pce"] = bg_slope * output.PVK_Eg + bg_intercept
    output["year_boundary_pce"] = year_slope * output.year + year_intercept
    output["bandgap_class"] = np.where(
        output.PCE > output.bandgap_boundary_pce, "high", "low"
    )
    output["year_class"] = np.where(
        output.PCE > output.year_boundary_pce, "high", "low"
    )
    output["label"] = np.where(
        (output.bandgap_class == "low") & (output.year_class == "low"),
        0,
        np.where(
            (output.bandgap_class == "high") & (output.year_class == "high"),
            2,
            1,
        ),
    ).astype(int)
    output["label_name"] = output.label.map(LABEL_NAMES)
    return output
