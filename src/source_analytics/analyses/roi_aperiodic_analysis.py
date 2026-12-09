"""ROI Aperiodic analysis module: fits 1/f spectral parameters, exports CSV, calls R."""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import StudyConfig
from ..io.discovery import SubjectInfo
from ..io.loader import SubjectLoader
from ..spectral.component_power import collapse_components
from ..spectral.psd import compute_psd_multiroi
from ..spectral.aperiodic import fit_aperiodic_multiroi, resolve_freq_range
from ..results_spec import ResultsSpec, SpecTable
from ._component_power import ComponentPowerMixin
from .base import BaseAnalysis

logger = logging.getLogger(__name__)


def _find_r_script_dir() -> Path:
    """Locate the R/ directory relative to this package."""
    pkg_root = Path(__file__).resolve().parent.parent.parent.parent
    r_dir = pkg_root / "R"
    if r_dir.is_dir():
        return r_dir
    for candidate in [Path.cwd() / "R", Path(__file__).parent.parent.parent / "R"]:
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(
        "Cannot find R/ scripts directory. Expected at: " + str(pkg_root / "R")
    )


class ROIAperiodicAnalysis(ComponentPowerMixin, BaseAnalysis):
    """ROI-level aperiodic (1/f) spectral analysis with group comparisons.

    Python fits specparam/FOOOF per ROI per subject, exports CSV.
    R runs LMM statistics (exponent, offset) and generates figures.
    """

    name = "roi_aperiodic"
    SELECTABLE = {"hypothesis": "declared hypothesis"}
    RESULTS_SPEC = ResultsSpec(
        domain="aperiodic",
        measures={"exponent": "aperiodic_exponent", "offset": "aperiodic_offset"},
        units={"exponent": "unitless (the 1/f exponent)", "offset": "log10 power (the 1 Hz-referenced offset)"},
        input_file="aperiodic_params.csv",
        method="a linear mixed model per parameter (lme4/lmerTest: parameter ~ group * ROI "
               "+ (1 | subject), Satterthwaite df) with emmeans contrasts of the declared "
               "hypotheses; equivalence by two one-sided tests",
        tables=(
            SpecTable("_global_hypotheses.csv", "tests",
                      "one declared hypothesis on one aperiodic parameter, on the group means "
                      "marginalized over every ROI",
                      "the declared hypotheses over the whole cortex", element=False, headline=True),
            SpecTable("_region_hypotheses.csv", "elements",
                      "one declared hypothesis on one parameter in one region (the ROIs of a region "
                      "category averaged)",
                      "the declared hypotheses per region", element=True, element_name="region"),
            SpecTable("_hypotheses.csv", "elements",
                      "one declared hypothesis on one parameter in one ROI",
                      "the declared hypotheses per ROI", element=True),
        ),
        caveats=(("The offset is referenced to 1 Hz, so it is coupled to the exponent; "
                  "aperiodic_params.csv also carries offset_centered, which is not tested here."),),
    )

    def __init__(self, config: StudyConfig, output_dir: Path):
        super().__init__(config, output_dir)
        self._subject_aperiodic: list[dict] = []
        self._subject_groups: dict[str, str] = {}
        self._sfreq: float | None = None

    def setup(self) -> None:
        self._subject_aperiodic.clear()
        self._band_power_rows = []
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
        self._subject_groups[uid] = subject.group

        # Fit aperiodic per bootstrap draw and average numeric params
        roi_params_accum: dict[str, list[dict]] = {}

        for draw_ts in draws:
            roi_psds = collapse_components(compute_psd_multiroi(draw_ts, sfreq, fmin=1.0, fmax=100.0))
            aperiodic_params = fit_aperiodic_multiroi(
                roi_psds, freq_range=resolve_freq_range(
                    self.config.raw.get("roi_aperiodic")))
            for roi_name, params in aperiodic_params.items():
                roi_params_accum.setdefault(roi_name, []).append(params)

        # Average across draws
        for roi_name, params_list in roi_params_accum.items():
            n = len(params_list)
            self._subject_aperiodic.append({
                "subject": uid,
                "group": subject.group,
                "roi": roi_name,
                "exponent": sum(p["exponent"] for p in params_list) / n,
                "offset": sum(p["offset"] for p in params_list) / n,
                # Offset at the fit-window centre — report this one alongside
                # exponent; the 1 Hz-referenced offset is mechanically coupled
                # to the slope (see spectral.aperiodic.centered_offset).
                "offset_centered": sum(p["offset_centered"] for p in params_list) / n,
                "r_squared": sum(p["r_squared"] for p in params_list) / n,
                "n_peaks": sum(p["n_peaks"] for p in params_list) / n,
                "error": sum(p["error"] for p in params_list) / n,
                "method": params_list[0]["method"],
                "fit_fmin": params_list[0]["fit_fmin"],
                "fit_fmax": params_list[0]["fit_fmax"],
            })

    def aggregate(self) -> None:
        """Export aperiodic_params.csv for R consumption."""
        data_dir = self.output_dir / "data"

        df = pd.DataFrame(self._subject_aperiodic)
        if df.empty:
            logger.warning("No aperiodic data collected")
            return

        df.to_csv(data_dir / "aperiodic_params.csv", index=False)
        self._write_band_power_record()
        logger.info("Exported aperiodic_params.csv (%d rows)", len(df))

        # Log summary
        method = df["method"].iloc[0] if len(df) > 0 else "unknown"
        logger.info("Fitting method: %s", method)
        valid = df.dropna(subset=["exponent"])
        if len(valid) > 0:
            logger.info(
                "Exponent: mean=%.3f, std=%.3f",
                valid["exponent"].mean(), valid["exponent"].std(),
            )
            logger.info(
                "Offset: mean=%.3f, std=%.3f",
                valid["offset"].mean(), valid["offset"].std(),
            )

    def statistics(self) -> None:
        """Delegated to R."""
        pass

    def figures(self) -> None:
        """Regenerate R figures + brain effect-size mosaics from persisted tables.

        base.run() clears fig_dir first, so the mosaics must render here, not
        only in summary(), or `--steps figures` deletes them without redrawing.
        """
        self._call_r_figures_only("roi_aperiodic_analysis.R", "aperiodic_params.csv")
        if self._generate_figures:
            self._render_brain_mosaics()

    def summary(self) -> None:
        """Call Rscript for statistics, figures, and summary."""
        data_dir = self.output_dir / "data"

        if not (data_dir / "aperiodic_params.csv").exists():
            logger.error("aperiodic_params.csv not found -- skipping R analysis")
            return

        try:
            r_dir = _find_r_script_dir()
        except FileNotFoundError as e:
            logger.error(str(e))
            return

        r_script = r_dir / "roi_aperiodic_analysis.R"
        if not r_script.exists():
            logger.error("R script not found: %s", r_script)
            return

        # Write study config YAML with sfreq
        config_path = data_dir / "study_config.yaml"
        import yaml

        config_data = self._r_config_data()
        if self._sfreq is not None:
            config_data["sfreq"] = self._sfreq
        with open(config_path, "w") as f:
            yaml.dump(config_data, f, default_flow_style=False)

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

        # Hypothesis selection → R; honors manual --hypothesis and a profile's
        # include_hypotheses (see BaseAnalysis._r_hypothesis_flag).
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
        """Render brain ROI mosaics from ROI aperiodic posthoc CSVs."""
        from ..viz.brain_roi import render_posthoc_mosaics

        tbl_dir = self.tbl_dir
        fig_dir = self.fig_dir

        posthoc_csv = tbl_dir / "roi_aperiodic_posthoc_roi.csv"
        if not posthoc_csv.exists():
            logger.info("No ROI aperiodic posthoc ROI CSV — skipping brain mosaics")
            return

        roi_cats = self.config.roi_categories
        if not roi_cats:
            logger.info("No roi_categories in config — skipping brain mosaics")
            return

        render_posthoc_mosaics(
            posthoc_csv,
            roi_cats,
            fig_dir,
            analysis_name="roi_aperiodic",
            effect_col="effect_size",
            roi_col="spatial",
            p_col="p_value",
            q_col="q_value",
            correction_label="FDR",
            facet_cols=["hypothesis", "dv"],
            colorbar_label="Cohen's d",
            auto_slices=True, atlas=self._atlas_dir,
            tag_cols={"hypothesis": "contrast", "dv": "measure"},
            tags={"shows": "roi_aperiodic_hypotheses.csv"},
        )
