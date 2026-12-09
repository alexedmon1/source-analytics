"""Band power from summed component power, for the modules that take spectra of parcel series.

``roi_psd``, ``roi_aperiodic`` and ``roi_signature`` mix this in ahead of their base class. See
``spectral/component_power.py`` for the method and source-localization 0.9.14 (decision D6) for why.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from ..io.run_manifest import COMPONENT_FILE
from ..spectral.component_power import band_power_from, band_power_series_setting, expand_components

logger = logging.getLogger(__name__)

#: One row per subject: what its spectra were computed from. Beside the module's other per-subject CSVs.
BAND_POWER_RECORD = "band_power_series.csv"

_HEADING = "## Band power series"

_FROM_TEXT = {
    "components": "the sum of each parcel's x, y and z component powers (step6_roi_timeseries_vector.pkl)",
    "components where available": ("the sum of the component powers for parcels with components, and the "
                                   "signed series for parcels with one component"),
    "signed": "the signed series (step6_roi_timeseries_signed.pkl)",
}


class ComponentPowerMixin:
    """Spectra from the component series where the run wrote them (``band_power_series: component_sum``)."""

    def _band_power_series(self) -> str:
        return band_power_series_setting(getattr(self.config, "raw", None))

    def _check_subject_inputs(self, subjects) -> None:
        """Refuse a study where some subjects' runs wrote component series and others' did not.

        Their band power would be computed two ways, one of which misses any source perpendicular to
        its signed direction (from source-localization 0.9.14), and pooled into one statistic.
        """
        super()._check_subject_inputs(subjects)
        if self._band_power_series() == "signed":
            return
        written = {s.subject_id: (Path(s.data_dir) / COMPONENT_FILE).exists() for s in subjects}
        if len(set(written.values())) < 2:
            return
        have = sorted(sid for sid, w in written.items() if w)
        lack = sorted(sid for sid, w in written.items() if not w)

        def _few(ids):
            return ", ".join(ids[:3]) + (f" (+{len(ids) - 3} more)" if len(ids) > 3 else "")

        raise ValueError(
            f"{self.name}: some subjects' runs wrote component series ({COMPONENT_FILE}) and others' did not, "
            f"so their band power would be computed two ways and pooled:\n"
            f"  components: {_few(have)}\n  none: {_few(lack)}\n\n"
            "Re-localize the subjects without them on source-localization 0.9.14 or later (Monte Carlo runs: "
            "0.9.2 or later), or set band_power_series: signed in the study file to read the signed series "
            "for every subject, as before 0.9.14.")

    def _spectral_input(self, loader, roi_ts: dict[str, np.ndarray], subject) -> dict[str, np.ndarray]:
        """The series to take spectra of: ``roi_ts`` with each parcel that has components replaced by them.

        Records, per subject, what its band power came from (:data:`BAND_POWER_RECORD`). Pass the result
        through the epoch sampler and the PSD, then ``collapse_components`` on the spectra.
        """
        setting = self._band_power_series()
        components = loader.load_component_series(rois=list(roi_ts)) if setting == "component_sum" else {}
        expanded, n_comp = expand_components(roi_ts, components)
        source = band_power_from(len(roi_ts), n_comp)
        if setting == "component_sum" and source != "components":
            logger.warning(
                "%s: %d of %d parcels have no component series (a run made before source-localization 0.9.14, "
                "or one-component sources); their band power comes from the signed series",
                subject.subject_id, len(roi_ts) - n_comp, len(roi_ts))
        self._band_power_rows.append({
            "subject": f"{subject.group}_{subject.subject_id}", "group": subject.group,
            "band_power_series": setting, "band_power_from": source,
            "n_parcels": len(roi_ts), "n_parcels_from_components": n_comp,
        })
        return expanded

    def _write_band_power_record(self) -> None:
        rows = getattr(self, "_band_power_rows", None)
        if not rows:
            return
        path = self.output_dir / "data" / BAND_POWER_RECORD
        pd.DataFrame(rows).to_csv(path, index=False)
        logger.info("Exported %s (%d subjects)", BAND_POWER_RECORD, len(rows))

    def _read_band_power_record(self) -> pd.DataFrame | None:
        path = self.output_dir / "data" / BAND_POWER_RECORD
        if not path.exists():
            return None
        try:
            return pd.read_csv(path)
        except (OSError, ValueError, pd.errors.EmptyDataError):
            return None

    def _band_power_summary(self) -> dict | None:
        """{setting, from: {value: n subjects}} from the record, or None without one."""
        df = self._read_band_power_record()
        if df is None or df.empty:
            return None
        return {
            "setting": str(df["band_power_series"].iloc[0]),
            "from": {str(k): int(v) for k, v in df["band_power_from"].value_counts().sort_index().items()},
        }

    def _summary_notes(self) -> list[tuple[str, str]]:
        notes = list(super()._summary_notes())
        summary = self._band_power_summary()
        if summary is None:
            return notes
        parts = [f"{_FROM_TEXT.get(src, src)} for {n} subject{'s' if n != 1 else ''}"
                 for src, n in summary["from"].items()]
        text = ("Spectra were computed from " + "; ".join(parts)
                + f" (band_power_series: {summary['setting']}). From source-localization 0.9.14 the signed series "
                "holds one direction per source, so a source perpendicular to it is not in it; the summed "
                "component power is linear in source power and depends on no direction. It does not remove "
                "leakage between parcels.")
        notes.append((_HEADING, text))
        return notes

    def _provenance_extra(self) -> dict:
        extra = dict(super()._provenance_extra())
        summary = self._band_power_summary()
        if summary is not None:
            extra["band_power_series"] = summary
        return extra
