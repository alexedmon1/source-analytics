"""ROI PSD Analysis module: computes PSD, exports CSVs, calls R for stats/viz."""

from __future__ import annotations

import logging
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import StudyConfig
from ..io.discovery import SubjectInfo
from ..io.loader import SubjectLoader
from ..spectral.component_power import collapse_components
from ..spectral.psd import compute_psd_multiroi
from ..spectral.band_power import (
    delta_reference_kwargs,
    extract_band_power_multiroi,
    relative_power_kwargs,
)
from ..results_spec import POWER_CAVEATS, POWER_MEASURES, POWER_UNITS, ResultsSpec, SpecTable
from ._component_power import ComponentPowerMixin
from .base import BaseAnalysis

logger = logging.getLogger(__name__)


def _find_r_script_dir() -> Path:
    """Locate the R/ directory relative to this package."""
    # Walk up from this file to find the R/ directory
    pkg_root = Path(__file__).resolve().parent.parent.parent.parent  # src/../..
    r_dir = pkg_root / "R"
    if r_dir.is_dir():
        return r_dir
    # Fallback: check common locations
    for candidate in [Path.cwd() / "R", Path(__file__).parent.parent.parent / "R"]:
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(
        "Cannot find R/ scripts directory. Expected at: " + str(pkg_root / "R")
    )


class ROIPsdAnalysis(ComponentPowerMixin, BaseAnalysis):
    """ROI-level power spectral density analysis with group comparisons.

    Python computes PSD and band power, exports CSVs.
    R (lme4, ggplot2) handles statistics and visualization.
    """

    name = "roi_psd"
    SELECTABLE = {"band": "frequency band", "hypothesis": "declared hypothesis"}

    RESULTS_SPEC = ResultsSpec(
        domain="spectral",
        measures=POWER_MEASURES,
        units=POWER_UNITS,
        input_file="band_power.csv",
        method="a linear mixed model per band and power measure (lme4/lmerTest: power ~ group * ROI "
               "+ (1 | subject), Satterthwaite df) with emmeans contrasts of the declared hypotheses, "
               "per ROI, per region (the ROIs of a region category averaged, the same model over "
               "regions) and on the group means marginalized over every ROI; equivalence by two "
               "one-sided tests",
        tables=(
            SpecTable("_global_hypotheses.csv", "tests",
                      "one declared hypothesis on one power measure in one band, on the group means "
                      "marginalized over every ROI",
                      "the declared hypotheses over the whole cortex, per band", element=False,
                      headline=True),
            SpecTable("_region_hypotheses.csv", "elements",
                      "one declared hypothesis on one power measure in one band and one region (the "
                      "ROIs of a region category averaged)",
                      "the declared hypotheses per region and band", element=True,
                      spatial="the region tested (empty on omnibus rows)", element_name="region"),
            SpecTable("_hypotheses.csv", "elements",
                      "one declared hypothesis on one power measure in one band and one ROI",
                      "the declared hypotheses per ROI and band", element=True),
        ),
        caveats=POWER_CAVEATS,
    )

    def __init__(self, config: StudyConfig, output_dir: Path):
        super().__init__(config, output_dir)
        self._subject_band_power: list[dict] = []
        self._subject_psd_curves: list[dict] = []
        self._subject_groups: dict[str, str] = {}
        self._sfreq: float | None = None

    def setup(self) -> None:
        self._subject_band_power.clear()
        self._band_power_rows = []
        self._subject_psd_curves.clear()
        self._subject_groups.clear()

    def process_subject(self, subject: SubjectInfo) -> None:
        loader = SubjectLoader(subject.data_dir)

        roi_ts = loader.load_or_extract_roi_timeseries(
            signed=True, atlas_dir=self._atlas_dir, rois=self.config.rois, drop=self.config.drop_parcels,
        )
        sfreq = loader.load_sfreq()
        draws = self._equalize_roi_timeseries(
            self._spectral_input(loader, roi_ts, subject), sfreq)

        if self._sfreq is None:
            self._sfreq = sfreq
        elif sfreq != self._sfreq:
            logger.warning(
                "Subject %s has sfreq=%.0f, expected %.0f",
                subject.subject_id, sfreq, self._sfreq,
            )

        uid = f"{subject.group}_{subject.subject_id}"
        fmax = max(hi for _, hi in self.config.bands.values()) + 10
        self._subject_groups[uid] = subject.group

        # Compute PSD per bootstrap draw and average
        all_psd_arrays: dict[str, list[np.ndarray]] = {}
        all_band_abs: dict[tuple[str, str], list[float]] = {}
        all_band_rel: dict[tuple[str, str], list[float]] = {}
        all_band_dref: dict[tuple[str, str], list[float]] = {}
        freqs_out: np.ndarray | None = None

        # Delta-referenced power (R2) is computed only when the profile supplies a
        # ``delta_reference`` window (external/report); absent → default DV set.
        dref_kwargs = delta_reference_kwargs(self.config.raw.get("delta_reference"))

        for draw_ts in draws:
            roi_psds = collapse_components(compute_psd_multiroi(draw_ts, sfreq, fmax=fmax))

            for roi_name, (freqs, psd) in roi_psds.items():
                freqs_out = freqs
                all_psd_arrays.setdefault(roi_name, []).append(psd)

            band_power = extract_band_power_multiroi(
                roi_psds, self._selected_bands(),
                **relative_power_kwargs(self.config.raw.get("relative_power")),
                **dref_kwargs)
            for roi_name, bp_dict in band_power.items():
                for band_name, power_vals in bp_dict.items():
                    key = (roi_name, band_name)
                    all_band_abs.setdefault(key, []).append(power_vals["absolute"])
                    all_band_rel.setdefault(key, []).append(power_vals["relative"])
                    if "delta_ref" in power_vals:
                        all_band_dref.setdefault(key, []).append(power_vals["delta_ref"])

        # Average PSD curves across draws
        for roi_name, psd_list in all_psd_arrays.items():
            avg_psd = np.mean(psd_list, axis=0)
            for i, freq in enumerate(freqs_out):
                self._subject_psd_curves.append({
                    "subject": uid,
                    "group": subject.group,
                    "roi": roi_name,
                    "freq_hz": float(freq),
                    "psd": float(avg_psd[i]),
                })

        # Average band power across draws
        for (roi_name, band_name), abs_list in all_band_abs.items():
            row = {
                "subject": uid,
                "group": subject.group,
                "roi": roi_name,
                "band": band_name,
                "absolute": float(np.mean(abs_list)),
                "relative": float(np.mean(all_band_rel[(roi_name, band_name)])),
            }
            dref_list = all_band_dref.get((roi_name, band_name))
            if dref_list:
                row["delta_ref"] = float(np.mean(dref_list))
            self._subject_band_power.append(row)

    def aggregate(self) -> None:
        """Export CSVs for R consumption."""
        data_dir = self.output_dir / "data"

        # Band power CSV
        band_df = pd.DataFrame(self._subject_band_power)
        if band_df.empty:
            logger.warning("No band power data collected")
            return

        band_df.to_csv(data_dir / "band_power.csv", index=False)
        self._write_band_power_record()
        logger.info("Exported band_power.csv (%d rows)", len(band_df))

        # PSD curves CSV
        psd_df = pd.DataFrame(self._subject_psd_curves)
        if not psd_df.empty:
            psd_df.to_csv(data_dir / "psd_curves.csv", index=False)
            logger.info("Exported psd_curves.csv (%d rows)", len(psd_df))

    def statistics(self) -> None:
        """Delegated to R — this is a no-op in Python."""
        pass

    def figures(self) -> None:
        """Regenerate R figures + brain effect-size mosaics from persisted tables.

        base.run() clears fig_dir before this step; the brain mosaics must be
        (re)rendered here, not only in summary(), or `--steps figures` alone
        deletes them and regenerates nothing (feedback: figures must regenerate
        from persisted data).
        """
        self._call_r_figures_only("roi_psd_analysis.R", "band_power.csv")
        if self._generate_figures:
            self._render_brain_mosaics()

    def summary(self) -> None:
        """Call Rscript for statistics, figures, and summary."""
        data_dir = self.output_dir / "data"

        # Verify CSVs exist
        if not (data_dir / "band_power.csv").exists():
            logger.error("band_power.csv not found — skipping R analysis")
            return

        # Find R scripts
        try:
            r_dir = _find_r_script_dir()
        except FileNotFoundError as e:
            logger.error(str(e))
            return

        r_script = r_dir / "roi_psd_analysis.R"
        if not r_script.exists():
            logger.error("R script not found: %s", r_script)
            return

        # Find the study config YAML path
        # Copy config to data dir so R can read it
        config_path = data_dir / "study_config.yaml"
        import yaml
        # Always write config so sfreq is up-to-date
        config_data = self._r_config_data()
        if self._sfreq is not None:
            config_data["sfreq"] = self._sfreq
        with open(config_path, "w") as f:
            yaml.dump(config_data, f, default_flow_style=False)

        # Call Rscript
        cmd = [
            "Rscript", str(r_script),
            "--data-dir", str(data_dir),
            "--config", str(config_path),
            "--output-dir", str(self.output_dir),
            "--fig-dir", str(self.fig_dir),
            "--tbl-dir", str(self.tbl_dir),
        ]
        cmd.extend(self._r_no_figures_flags())
        cmd.extend(self._r_roi_categories_flags())

        # Hypothesis selection (--hypothesis NAME[,NAME]) → R. Honors both a manual
        # --hypothesis and a profile's include_hypotheses (R re-parses the raw
        # config, so a narrowed profile must forward its names explicitly).
        cmd.extend(self._r_hypothesis_flag())

        logger.info("Calling R: %s", " ".join(cmd))
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self._r_timeout,
            )
            if result.stdout:
                for line in result.stdout.strip().split("\n"):
                    logger.info("[R] %s", line)
            if result.stderr:
                for line in result.stderr.strip().split("\n"):
                    if line.strip():
                        logger.info("[R] %s", line)
            if result.returncode != 0:
                self._r_step_failed("R script failed with exit code %d", result.returncode)
        except FileNotFoundError:
            logger.error("Rscript not found. Install R to enable statistics and visualization.")
        except subprocess.TimeoutExpired:
            self._r_step_failed("R script timed out after %s s", self._r_timeout)

        # Render brain mosaics from posthoc effect sizes
        if self._generate_figures:
            self._render_brain_mosaics()

    def _render_brain_mosaics(self) -> None:
        """Render brain ROI mosaics from ROI PSD posthoc CSVs."""
        from ..viz.brain_roi import render_posthoc_mosaics

        tbl_dir = self.tbl_dir
        fig_dir = self.fig_dir

        posthoc_csv = tbl_dir / "roi_psd_posthoc_roi.csv"
        if not posthoc_csv.exists():
            logger.info("No ROI PSD posthoc ROI CSV — skipping brain mosaics")
            return

        roi_cats = self.config.roi_categories
        if not roi_cats:
            logger.info("No roi_categories in config — skipping brain mosaics")
            return

        render_posthoc_mosaics(
            posthoc_csv,
            roi_cats,
            fig_dir,
            analysis_name="roi_psd",
            effect_col="effect_size",
            roi_col="spatial",
            p_col="p_value",
            q_col="q_value",
            correction_label="FDR",
            facet_cols=["hypothesis", "band", "dv"],
            colorbar_label="Cohen's d",
            auto_slices=True, atlas=self._atlas_dir,
            tag_cols={"hypothesis": "contrast", "dv": "measure", "band": "facet:band"},
            tags={"shows": "roi_psd_hypotheses.csv"},
        )
