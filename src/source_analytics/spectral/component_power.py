"""Band power from summed component power (source-localization 0.9.14, decision D6).

From 0.9.14 a free-orientation source's signed series is its projection on one fixed direction, so a
source pointing the other way is not in it. Its power is the sum of the powers of its x, y and z
component series (``step6_roi_timeseries_vector.pkl``), which is linear in source power and depends on
no choice of direction. source-localization's ``study analyze`` computes band power that way; this module
lets ``roi_psd``, ``roi_aperiodic`` and ``roi_signature`` do the same.

The components enter the epoch sampler as rows of their own, so every component of a parcel is cut at
the same windows as every other series; their power spectra are summed after Welch. A parcel without
components (one-component sources, or a run made before the component file) keeps its signed series.
"""

from __future__ import annotations

import numpy as np

#: ``band_power_series:`` in a study file. ``component_sum`` (the default) sums the component powers where
#: the run wrote components; ``signed`` reads the signed series, which reproduces results from before.
BAND_POWER_SERIES = ("component_sum", "signed")
DEFAULT_BAND_POWER_SERIES = "component_sum"

#: Separates a parcel's name from its component index in the expanded rows. Not a character a parcel
#: name contains.
_SEP = "\x1f"


def band_power_series_setting(raw: dict | None) -> str:
    """The study's ``band_power_series:`` (default ``component_sum``); raises on any other value."""
    value = (raw or {}).get("band_power_series") or DEFAULT_BAND_POWER_SERIES
    value = str(value).strip().lower()
    if value not in BAND_POWER_SERIES:
        raise ValueError(
            f"band_power_series must be one of {', '.join(BAND_POWER_SERIES)}, not {value!r}")
    return value


def band_power_from(n_parcels: int, n_from_components: int) -> str:
    """What a subject's band power was computed from, in source-localization's words."""
    if n_from_components == 0:
        return "signed"
    return "components" if n_from_components == n_parcels else "components where available"


def expand_components(
    roi_ts: dict[str, np.ndarray], components: dict[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], int]:
    """Replace each parcel that has components by one row per component.

    Returns the expanded series (parcel order kept) and how many parcels came from components. A
    component series whose length differs from the parcel's signed series is a run whose files do
    not belong together, and raises.
    """
    out: dict[str, np.ndarray] = {}
    n = 0
    for roi, ts in roi_ts.items():
        comp = components.get(roi)
        if comp is None:
            out[roi] = ts
            continue
        if comp.shape[-1] != np.shape(ts)[-1]:
            raise ValueError(
                f"Parcel {roi!r}: the component series has {comp.shape[-1]} samples and the signed series "
                f"{np.shape(ts)[-1]}; the run's step6 files do not match.")
        for i, row in enumerate(comp):
            out[f"{roi}{_SEP}{i}"] = row
        n += 1
    return out, n


def parcel_of(row: str) -> str:
    """The parcel an expanded row belongs to (the row's own name for a signed series)."""
    return row.partition(_SEP)[0]


def collapse_components(per_row: dict) -> dict:
    """Sum each parcel's component power spectra, undoing :func:`expand_components` on ``{row: (freqs, psd)}``.

    Rows that are not components pass through unchanged; parcel order is kept.
    """
    out: dict = {}
    for key, (freqs, psd) in per_row.items():
        roi, sep, _ = key.partition(_SEP)
        if not sep:
            out[roi] = (freqs, psd)
        elif roi in out:
            out[roi] = (freqs, out[roi][1] + psd)
        else:
            out[roi] = (freqs, np.asarray(psd, dtype=float).copy())
    return out

