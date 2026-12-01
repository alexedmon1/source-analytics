"""Electrode regions: per-subject means of a per-electrode measure over a region.

A study's ``electrode_categories`` names groups of electrodes (for the 30-site
mouse array, the six Jonak et al. (2020) regions: left/right x frontal, medial,
posterior). A region's value for one subject and one measure is the mean of
that measure over the region's electrodes **present** in the subject's table: an
electrode missing from a recording, or skipped as bad data, is left out of the
mean rather than imputed, and ``n_electrodes`` records how many were averaged
(``n_electrodes_defined`` how many the region has). A subject with none of a
region's electrodes has no row for it. Values that are not finite are left out
the same way.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

#: Columns carried from the per-electrode rows to the region rows, when present
#: and constant within a subject x measure.
_CARRIED = ("measure_type", "band_lo", "band_hi", "time_lo", "time_hi", "n_epochs")


def electrode_categories(config) -> dict[str, list[str]]:
    """The study's ``electrode_categories`` (region -> electrodes), in config order.

    Empty when the study has none. An entry that is not a list of electrode
    names is skipped with a warning.
    """
    raw = getattr(config, "raw", None) or {}
    cats = raw.get("electrode_categories") or {}
    if not isinstance(cats, dict):
        logger.warning("electrode_categories is not a mapping of region -> electrodes; ignored")
        return {}
    out: dict[str, list[str]] = {}
    for region, members in cats.items():
        if isinstance(members, str):
            members = [members]
        if not isinstance(members, (list, tuple)) or not members:
            logger.warning("electrode_categories[%r] is not a list of electrodes; skipped", region)
            continue
        out[str(region)] = [str(m) for m in members]
    return out


def region_means(
    df: pd.DataFrame,
    categories: dict[str, list[str]],
    *,
    spatial_col: str = "channel",
    keys: tuple[str, ...] = ("subject", "group", "measure_name"),
) -> pd.DataFrame:
    """Per subject x region x measure: the mean over the region's electrodes.

    ``df`` is the per-electrode measure table (one row per subject x electrode x
    measure, the value in ``value``). Returns columns ``keys``, ``region``, the
    carried columns present in ``df`` (measure type, band, window, epochs),
    ``value``, ``n_electrodes`` (electrodes averaged) and ``n_electrodes_defined``
    (electrodes the region has). Regions are in ``categories`` order.
    """
    cols = [*keys, "region", *(c for c in _CARRIED if c in df.columns),
            "value", "n_electrodes", "n_electrodes_defined"]
    if df.empty or not categories:
        return pd.DataFrame(columns=cols)

    keys = tuple(k for k in keys if k in df.columns)
    present = set(df[spatial_col].astype(str))
    for region, members in categories.items():
        absent = [m for m in members if m not in present]
        if absent:
            logger.warning(
                "Region %s: electrode(s) %s in no subject's table; the region mean "
                "is over the rest", region, ", ".join(absent),
            )

    frames = []
    finite = df[np.isfinite(pd.to_numeric(df["value"], errors="coerce"))]
    for region, members in categories.items():
        sub = finite[finite[spatial_col].astype(str).isin(members)]
        if sub.empty:
            continue
        agg = {"value": ("value", "mean"), "n_electrodes": (spatial_col, "nunique")}
        for c in _CARRIED:
            if c in sub.columns:
                agg[c] = (c, "first")
        g = sub.groupby(list(keys), sort=False, dropna=False).agg(**agg).reset_index()
        g["region"] = region
        g["n_electrodes_defined"] = len(members)
        frames.append(g)
    if not frames:
        return pd.DataFrame(columns=cols)
    out = pd.concat(frames, ignore_index=True)

    short = out[out["n_electrodes"] < out["n_electrodes_defined"]]
    if not short.empty:
        for (subj, region), grp in short.groupby(["subject", "region"], sort=False):
            logger.warning(
                "Subject %s, region %s: mean over %d of %d electrodes",
                subj, region, int(grp["n_electrodes"].min()), int(grp["n_electrodes_defined"].iloc[0]),
            )
    out["n_electrodes"] = out["n_electrodes"].astype(int)
    return out[[c for c in cols if c in out.columns]]


def electrode_counts(region_df: pd.DataFrame) -> pd.DataFrame:
    """Per region x measure: the electrodes defined and the fewest any subject's mean used."""
    if region_df.empty:
        return pd.DataFrame(columns=["region", "measure_name", "n_electrodes",
                                     "n_electrodes_min"])
    g = (region_df.groupby(["region", "measure_name"], sort=False)
         .agg(n_electrodes=("n_electrodes_defined", "first"),
              n_electrodes_min=("n_electrodes", "min"))
         .reset_index())
    return g
