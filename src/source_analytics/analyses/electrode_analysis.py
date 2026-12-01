"""Electrode-level PSD and band power analysis.

Mirrors the PSD analysis module but operates on raw scalp EEG channels
instead of source-localized ROI time courses.  Uses ``subject_roster.csv``
to map each discovered subject to its raw ``.set/.fdt`` file.
"""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import StudyConfig
from ..io.discovery import SubjectInfo
from ..io.electrode_loader import load_eeglab_set
from ..spectral.epoch_sampler import sample_epochs
from ..spectral.psd import compute_psd
from ..spectral.band_power import (
    delta_reference_kwargs,
    extract_band_power,
    relative_power_kwargs,
)
from ..results_spec import POWER_CAVEATS, POWER_MEASURES, POWER_UNITS, ResultsSpec, SpecTable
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


class ElectrodeAnalysis(BaseAnalysis):
    """Electrode-level power spectral density analysis.

    Python computes per-channel PSD and band power, exports CSVs.
    R handles LMM statistics (group * channel) and visualization.

    Requires ``electrode.subject_roster`` in the study config pointing
    to a CSV with columns: ``subject_id, group, eeg_filename, eeg_dir``.
    """

    name = "electrode_psd"
    SELECTABLE = {"band": "frequency band", "hypothesis": "declared hypothesis"}

    RESULTS_SPEC = ResultsSpec(
        domain="spectral",
        measures=POWER_MEASURES,
        units=POWER_UNITS,
        input_file="electrode_band_power.csv",
        element="electrode",
        method="a linear mixed model per band and power measure (lme4/lmerTest: power ~ group * "
               "electrode + (1 | subject), Satterthwaite df) with emmeans contrasts of the declared "
               "hypotheses per electrode; equivalence by two one-sided tests",
        tables=(
            SpecTable("_hypotheses.csv", "elements",
                      "one declared hypothesis on one power measure in one band at one electrode",
                      "the declared hypotheses per electrode and band", element=True, headline=True),
        ),
        caveats=(*POWER_CAVEATS,
                 ("Scalp electrodes record overlapping sources (volume conduction), so neighbouring "
                  "electrodes' tests are correlated, not separate findings."),
                 ("The region-nested model (electrode_omnibus_region_nested.csv, "
                  "electrode_posthoc_region_nested.csv) is a legacy table, not part of this analysis.")),
    )

    def __init__(self, config: StudyConfig, output_dir: Path):
        super().__init__(config, output_dir)
        self._subject_band_power: list[dict] = []
        self._subject_psd_curves: list[dict] = []
        self._sfreq: float | None = None
        self._roster: pd.DataFrame | None = None

    def setup(self) -> None:
        self._subject_band_power.clear()
        self._subject_psd_curves.clear()

        roster_path = self.config.electrode.get("subject_roster")
        if not roster_path:
            raise ValueError(
                "electrode.subject_roster not set in study config. "
                "Add 'electrode: {subject_roster: /path/to/subject_roster.csv}' "
                "to analysis.yaml."
            )
        roster_path = Path(roster_path)
        if not roster_path.exists():
            raise FileNotFoundError(f"Subject roster not found: {roster_path}")

        self._roster = pd.read_csv(roster_path)
        logger.info("Loaded subject roster: %d entries from %s", len(self._roster), roster_path)

        # Build lookup: subject_id -> row
        required_cols = {"subject_id", "eeg_filename", "eeg_dir"}
        missing = required_cols - set(self._roster.columns)
        if missing:
            raise ValueError(
                f"Subject roster missing required columns: {missing}. "
                f"Available: {list(self._roster.columns)}"
            )

    def _find_eeg_path(self, subject: SubjectInfo) -> Path | None:
        """Look up the raw EEG file path for a subject from the roster."""
        # Match on subject_id AND group to avoid collisions when the same
        # base ID exists in multiple groups (e.g., Dsbpro_0 in KO and WT).
        roster_group = subject.pipeline_dir.parent.name  # e.g., "KO ICV"
        matches = self._roster[
            (self._roster["subject_id"] == subject.subject_id)
            & (self._roster["group"] == roster_group)
        ]
        if matches.empty:
            # Fallback: match by subject_id only (safe when IDs are unique)
            matches = self._roster[self._roster["subject_id"] == subject.subject_id]
        if matches.empty:
            # Try matching by pipeline_dir basename
            matches = self._roster[
                self._roster["subject_id"] == subject.pipeline_dir.name
            ]
        if matches.empty:
            logger.warning(
                "Subject %s not found in roster, skipping electrode analysis",
                subject.subject_id,
            )
            return None

        if len(matches) > 1:
            logger.warning(
                "Multiple roster matches for %s in group %s, using first",
                subject.subject_id, roster_group,
            )

        row = matches.iloc[0]
        eeg_path = Path(row["eeg_dir"]) / row["eeg_filename"]
        if not eeg_path.exists():
            logger.warning("Raw EEG file not found: %s", eeg_path)
            return None
        return eeg_path

    def _get_electrode_draws(
        self, data: np.ndarray, sfreq: float,
    ) -> list[np.ndarray]:
        """Apply epoch sampling to raw electrode data.

        Returns a list of 2-D arrays (n_channels, n_samples), one per
        bootstrap draw.  When epoch sampling is disabled, returns a
        single-element list with the original data.
        """
        if not self._epoch_equalize:
            return [data]

        n_bootstrap = self._epoch_n_bootstrap

        # n_bootstrap=0: no sampling, use full timeseries
        if n_bootstrap <= 0:
            return [data]

        if n_bootstrap == 1:
            epochs = sample_epochs(
                data, sfreq,
                epoch_duration_sec=self._epoch_duration_sec,
                n_epochs=self._epoch_n_epochs,
                seed=self._epoch_seed,
            )
            # (n_epochs, n_channels, epoch_len) → (n_channels, n_epochs * epoch_len)
            n_ep, n_ch, ep_len = epochs.shape
            return [epochs.transpose(1, 0, 2).reshape(n_ch, n_ep * ep_len)]

        rng = np.random.default_rng(self._epoch_seed)
        draw_seeds = rng.integers(0, 2**31, size=n_bootstrap)
        draws: list[np.ndarray] = []
        for s in draw_seeds:
            epochs = sample_epochs(
                data, sfreq,
                epoch_duration_sec=self._epoch_duration_sec,
                n_epochs=self._epoch_n_epochs,
                seed=int(s),
            )
            n_ep, n_ch, ep_len = epochs.shape
            draws.append(epochs.transpose(1, 0, 2).reshape(n_ch, n_ep * ep_len))

        logger.info(
            "Electrode bootstrap: %d draws × %d epochs",
            n_bootstrap, self._epoch_n_epochs,
        )
        return draws

    def process_subject(self, subject: SubjectInfo) -> None:
        eeg_path = self._find_eeg_path(subject)
        if eeg_path is None:
            return

        target_sfreq = (
            self.config.electrode.get("target_sfreq")
            or self.config.raw.get(self.name, {}).get("target_sfreq")
        )
        data, sfreq, ch_names, _ = load_eeglab_set(
            eeg_path, target_sfreq=target_sfreq,
            exclude_events=self._exclude_events(),
        )

        if self._sfreq is None:
            self._sfreq = sfreq
        elif sfreq != self._sfreq:
            logger.warning(
                "Subject %s has sfreq=%.0f, expected %.0f",
                subject.subject_id, sfreq, self._sfreq,
            )

        uid = f"{subject.group}_{subject.subject_id}"
        fmax = max(hi for _, hi in self.config.bands.values()) + 10

        # Get bootstrap draws (list of 2-D arrays)
        draws = self._get_electrode_draws(data, sfreq)

        # Accumulate PSD and band power per channel across draws
        ch_psd_accum: dict[str, list[np.ndarray]] = {}
        ch_bp_accum: dict[tuple[str, str], list[dict]] = {}
        freqs_out: np.ndarray | None = None

        # Delta-referenced power (R2) mirrors roi_psd: computed only when the
        # config supplies a ``delta_reference`` window; absent → default DV set.
        dref_kwargs = delta_reference_kwargs(self.config.raw.get("delta_reference"))

        for draw_data in draws:
            for ch_idx, ch_name in enumerate(ch_names):
                ch_data = draw_data[ch_idx, :]

                if np.all(ch_data == 0) or np.any(np.isnan(ch_data)):
                    continue

                freqs, psd = compute_psd(ch_data, sfreq, fmax=fmax)
                if freqs_out is None:
                    freqs_out = freqs
                ch_psd_accum.setdefault(ch_name, []).append(psd)

                bp = extract_band_power(
                    freqs, psd, self._selected_bands(),
                    **relative_power_kwargs(self.config.raw.get("relative_power")),
                    **dref_kwargs)
                for band_name, power_vals in bp.items():
                    key = (ch_name, band_name)
                    ch_bp_accum.setdefault(key, []).append(power_vals)

        # Average PSD curves across draws
        for ch_name, psd_list in ch_psd_accum.items():
            avg_psd = np.mean(psd_list, axis=0)
            for i, freq in enumerate(freqs_out):
                self._subject_psd_curves.append({
                    "subject": uid,
                    "group": subject.group,
                    "channel": ch_name,
                    "freq_hz": float(freq),
                    "psd": float(avg_psd[i]),
                })

        # Average band power across draws
        for (ch_name, band_name), bp_list in ch_bp_accum.items():
            n = len(bp_list)
            row = {
                "subject": uid,
                "group": subject.group,
                "channel": ch_name,
                "band": band_name,
                "absolute": sum(p["absolute"] for p in bp_list) / n,
                "relative": sum(p["relative"] for p in bp_list) / n,
            }
            dref_vals = [p["delta_ref"] for p in bp_list if "delta_ref" in p]
            if dref_vals:
                row["delta_ref"] = sum(dref_vals) / len(dref_vals)
            self._subject_band_power.append(row)

    def aggregate(self) -> None:
        """Export CSVs for R consumption."""
        data_dir = self.output_dir / "data"

        band_df = pd.DataFrame(self._subject_band_power)
        if band_df.empty:
            logger.warning("No electrode band power data collected")
            return

        band_df.to_csv(data_dir / "electrode_band_power.csv", index=False)
        logger.info("Exported electrode_band_power.csv (%d rows)", len(band_df))

        psd_df = pd.DataFrame(self._subject_psd_curves)
        if not psd_df.empty:
            psd_df.to_csv(data_dir / "electrode_psd_curves.csv", index=False)
            logger.info("Exported electrode_psd_curves.csv (%d rows)", len(psd_df))

    def statistics(self) -> None:
        """Delegated to R."""
        pass

    def figures(self) -> None:
        """Regenerate figures from persisted tables via R (--figures-only).

        The full stats+figures pass runs in ``summary()`` (one Rscript call); this
        step exists so ``--steps figures`` alone rebuilds the figures from the
        persisted ``data/`` + ``tables/`` without recomputing LMMs, per the
        figures-regenerable standard. base.run() clears fig_dir before this, so a
        no-op here would silently delete the figures (it did).
        """
        self._call_r_figures_only("electrode_analysis.R", "electrode_band_power.csv")

    def summary(self) -> None:
        """Call Rscript for statistics, figures, and summary."""
        data_dir = self.output_dir / "data"

        if not (data_dir / "electrode_band_power.csv").exists():
            logger.error("electrode_band_power.csv not found — skipping R analysis")
            return

        try:
            r_dir = _find_r_script_dir()
        except FileNotFoundError as e:
            logger.error(str(e))
            return

        r_script = r_dir / "electrode_analysis.R"
        if not r_script.exists():
            logger.error("R script not found: %s", r_script)
            return

        # Write study config YAML for R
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

        # Hypothesis selection → R; honors manual --hypothesis and a profile's
        # include_hypotheses (see BaseAnalysis._r_hypothesis_flag).
        cmd.extend(self._r_hypothesis_flag())

        logger.info("Calling R: %s", " ".join(cmd))
        try:
            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=self._r_timeout,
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
