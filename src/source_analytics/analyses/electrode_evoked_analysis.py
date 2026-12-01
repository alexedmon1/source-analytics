"""Electrode-level evoked response analysis: ITC, ERSP, STP for trial-based paradigms.

Mirrors ROIEvokedAnalysis but operates on raw scalp EEG channels
instead of source-localized ROI time courses.  Uses ``electrode.subject_roster``
to map each discovered subject to its raw ``.set/.fdt`` file.

Epochs whose event name matches ``electrode.exclude_events`` are dropped on
load (``io.electrode_loader``); ``data/electrode_evoked_epochs.csv`` records,
per subject, how many the file held, kept and dropped, and ``n_epochs`` in the
measures table is the kept count. With ``electrode_categories`` in the study
config, each measure is also averaged over each region's electrodes
(``data/electrode_evoked_region_measures.csv``) and the declared hypotheses are
tested on those means too (``electrode_evoked_region_hypotheses.csv``).
"""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ..config import StudyConfig
from ..io.discovery import SubjectInfo
from ..io.electrode_loader import load_eeglab_epochs
from ..results_spec import ResultsSpec, SpecTable
from ..spectral.evoked import erp_measures, subtract_evoked
from ..spectral.tfr import (
    morlet_tfr_avg_power_itc,
    compute_ersp,
    debias_itc,
    extract_measure_in_band,
    extract_measure_in_tiles,
    resolve_n_cycles,
)
from ._electrode_regions import electrode_categories, region_means
from ._evoked_hypotheses import write_evoked_hypotheses, write_evoked_region_hypotheses
from .base import BaseAnalysis, find_r_script_dir

logger = logging.getLogger(__name__)

MEASURES_CSV = "electrode_evoked_measures.csv"
REGION_MEASURES_CSV = "electrode_evoked_region_measures.csv"
EPOCHS_CSV = "electrode_evoked_epochs.csv"

#: The measure vocabulary's name (Lumière) for each measure type. Debiased ITC
#: and induced power have no entry of their own there, so they are listed under
#: ITC, ERSP and STP; ``measure_name`` and its levels say which rows are which.
VOCAB_OF_TYPE = {"itc": "itc", "itc_debiased": "itc", "ersp": "ersp", "stp": "stp",
                 "induced": "ersp", "induced_stp": "stp"}
UNITS_OF_TYPE = {
    "itc": "unitless, 0 to 1 (inter-trial phase coherence: the length of the mean unit phase vector)",
    "itc_debiased": "unitless, 0 to 1 (ITC with its trial-count bias removed: "
                    "sqrt(max(0, (n ITC^2 - 1) / (n - 1))), n the kept epochs)",
    "ersp": "dB relative to the baseline",
    "stp": "power (signal units squared), trial-averaged",
    "induced": "dB relative to the baseline, after the trial average is subtracted",
    "induced_stp": "power (signal units squared) after the trial average is subtracted",
    "erp_amplitude": "signal units of the recording (baseline-corrected average waveform)",
    "erp_latency": "seconds from the stimulus",
}
LABEL_OF_TYPE = {"itc": "ITC", "itc_debiased": "debiased ITC", "ersp": "ERSP", "stp": "STP",
                 "induced": "induced ERSP", "induced_stp": "induced STP",
                 "erp_amplitude": "ERP amplitude", "erp_latency": "ERP latency"}
#: Each evoked measure fixes its own band and window, so the band column is empty.
BAND_COLUMN = {"Description": "empty: there is no band axis, as each measure fixes its own band and "
                              "time window (measure_name's levels give them)"}
VOLUME_CONDUCTION = ("Scalp electrodes record overlapping sources (volume conduction), so "
                     "neighbouring electrodes' and regions' tests are correlated, not separate findings.")


class ElectrodeEvokedAnalysis(BaseAnalysis):
    """Electrode-level ITC, ERSP, and STP analysis for evoked (trial-based) paradigms.

    Combines the electrode data loading approach of ``ElectrodeAnalysis``
    with the TFR computation pipeline of ``ROIEvokedAnalysis``.

    Requires:
    - ``evoked`` section in the study YAML (epoch_samples, sfreq, baseline, tf_params, measures)
    - ``electrode.subject_roster`` pointing to a CSV with columns:
      subject_id, group, eeg_filename, eeg_dir
    """

    name = "electrode_evoked"

    SELECTABLE = {"hypothesis": "declared hypothesis"}

    # The class's description; ``results_spec()`` fills in this study's measures,
    # regions and epoch exclusion for each run.
    RESULTS_SPEC = ResultsSpec(
        domain="evoked",
        measures=dict(VOCAB_OF_TYPE, erp="erp_amplitude"),
        units={t: UNITS_OF_TYPE[t] for t in VOCAB_OF_TYPE},
        input_file=MEASURES_CSV,
        element="electrode",
        measure_col="measure_name",
        method="per declared hypothesis, measure and electrode (or region): a one-way linear model "
               "of the subjects' values on group (one value per subject, pooled residual SD; the "
               "Python tabular hypothesis adapter), with the declared contrast or omnibus F; "
               "equivalence by two one-sided tests",
        tables=(
            SpecTable("_hypotheses.csv", "elements",
                      "one declared hypothesis on one measure at one electrode",
                      "the declared hypotheses per electrode", element=True, headline=True),
            SpecTable("_region_hypotheses.csv", "elements",
                      "one declared hypothesis on one measure in one electrode region",
                      "the declared hypotheses on each region's mean of its electrodes",
                      element=True, element_name="region",
                      spatial="the electrode region tested (electrode_categories in the study config)"),
        ),
        caveats=(VOLUME_CONDUCTION,),
    )

    def __init__(self, config: StudyConfig, output_dir: Path):
        super().__init__(config, output_dir)
        self._measure_rows: list[dict] = []
        self._tfr_rows: list[dict] = []
        self._epoch_rows: list[dict] = []
        self._sfreq: float | None = None
        self._roster: pd.DataFrame | None = None

    def _get_evoked_config(self) -> dict:
        """Get and validate the evoked config section.

        Checks (in order): config.evoked, config.raw["roi_evoked"]
        (shared evoked params), config.raw[self.name],
        config.raw["evoked"].
        """
        def _has_evoked_keys(d: dict) -> bool:
            return bool(d) and "epoch_samples" in d

        evoked = self.config.evoked if _has_evoked_keys(self.config.evoked) else {}
        if not evoked:
            evoked = self.config.raw.get(self.name, {})
            if not _has_evoked_keys(evoked):
                evoked = {}
        if not evoked:
            evoked = self.config.raw.get("evoked", {})
        if not evoked:
            # Share evoked params with roi_evoked (may be in raw or analyses dict)
            evoked = self.config.raw.get("roi_evoked", {})
        if not evoked:
            analyses = self.config.raw.get("analyses", {})
            evoked = analyses.get("roi_evoked", {})
        if not evoked:
            raise ValueError(
                "No 'evoked' section in study config. "
                "Electrode evoked analysis requires epoch_samples, sfreq, "
                "baseline, tf_params, and measures."
            )
        required = ["epoch_samples", "sfreq", "baseline", "tf_params", "measures"]
        missing = [k for k in required if k not in evoked]
        if missing:
            raise ValueError(f"Evoked config missing required keys: {missing}")
        return evoked

    def setup(self) -> None:
        self._measure_rows.clear()
        self._tfr_rows.clear()
        self._epoch_rows.clear()

        # Validate evoked config early
        self._get_evoked_config()

        # Load and validate subject roster
        # Check config.electrode first, then analysis-specific raw config
        roster_path = self.config.electrode.get("subject_roster")
        if not roster_path:
            roster_path = self.config.raw.get(self.name, {}).get("subject_roster")
        if not roster_path:
            raise ValueError(
                "electrode.subject_roster not set in study config. "
                "Add 'electrode: {subject_roster: /path/to/roster.csv}' "
                "to analysis.yaml."
            )
        roster_path = Path(roster_path)
        if not roster_path.exists():
            raise FileNotFoundError(f"Subject roster not found: {roster_path}")

        self._roster = pd.read_csv(roster_path)
        logger.info(
            "Loaded subject roster: %d entries from %s",
            len(self._roster), roster_path,
        )

        required_cols = {"subject_id", "eeg_filename", "eeg_dir"}
        missing = required_cols - set(self._roster.columns)
        if missing:
            raise ValueError(
                f"Subject roster missing required columns: {missing}. "
                f"Available: {list(self._roster.columns)}"
            )

    def _find_eeg_path(self, subject: SubjectInfo) -> Path | None:
        """Look up the raw EEG file path for a subject from the roster."""
        roster_group = subject.pipeline_dir.parent.name
        matches = self._roster[
            (self._roster["subject_id"] == subject.subject_id)
            & (self._roster["group"] == roster_group)
        ]
        if matches.empty:
            matches = self._roster[self._roster["subject_id"] == subject.subject_id]
        if matches.empty:
            matches = self._roster[
                self._roster["subject_id"] == subject.pipeline_dir.name
            ]
        if matches.empty:
            logger.warning(
                "Subject %s not found in roster, skipping electrode evoked",
                subject.subject_id,
            )
            return None

        row = matches.iloc[0]
        eeg_path = Path(row["eeg_dir"]) / row["eeg_filename"]
        if not eeg_path.exists():
            logger.warning("Raw EEG file not found: %s", eeg_path)
            return None
        return eeg_path

    def process_subject(self, subject: SubjectInfo) -> None:
        eeg_path = self._find_eeg_path(subject)
        if eeg_path is None:
            return

        evoked_cfg = self._get_evoked_config()
        epoch_samples = evoked_cfg["epoch_samples"]
        sfreq = float(evoked_cfg["sfreq"])
        baseline = tuple(evoked_cfg["baseline"])
        tf_params = evoked_cfg["tf_params"]
        measures = evoked_cfg["measures"]

        self._sfreq = sfreq

        # Load epoched electrode data
        target_sfreq = (
            self.config.electrode.get("target_sfreq")
            or self.config.raw.get(self.name, {}).get("target_sfreq")
        )
        exclude = self._exclude_events()
        epochs_3d, file_sfreq, ch_names, file_epoch_samples, selection = load_eeglab_epochs(
            eeg_path, target_sfreq=target_sfreq, exclude_events=exclude,
            return_selection=True,
        )
        self._epoch_rows.append({
            "subject": f"{subject.group}_{subject.subject_id}",
            "group": subject.group,
            "eeg_file": eeg_path.name,
            "n_epochs_file": selection.n_total,
            "n_epochs_kept": selection.n_kept,
            "n_epochs_dropped": selection.n_dropped,
            "exclude_events": ";".join(selection.patterns),
            "dropped_names": ";".join(f"{k}={v}" for k, v in sorted(selection.dropped_names.items())),
        })
        if exclude:
            logger.info(
                "Subject %s: %d of %d epochs kept, %d dropped (exclude_events %s)",
                subject.subject_id, selection.n_kept, selection.n_total,
                selection.n_dropped, list(exclude),
            )

        # Validate epoch structure
        if file_epoch_samples != epoch_samples:
            logger.warning(
                "Subject %s: epoch_samples=%d in file, expected %d from config. Using file value.",
                subject.subject_id, file_epoch_samples, epoch_samples,
            )
            epoch_samples = file_epoch_samples

        if file_sfreq != sfreq:
            logger.warning(
                "Subject %s has sfreq=%.0f, expected %.0f from config",
                subject.subject_id, file_sfreq, sfreq,
            )

        n_epochs = epochs_3d.shape[0]
        n_channels = epochs_3d.shape[1]

        # Build frequency vector
        fmin, fmax = tf_params["freq_range"]
        freqs = np.arange(fmin, fmax + 1, 1.0)

        # n_cycles: scalar, "adaptive", or [lo, hi] as a linear ramp (see
        # spectral.tfr.resolve_n_cycles). Shared with roi_evoked so the three
        # modules cannot drift apart on the config contract.
        n_cycles = resolve_n_cycles(freqs, tf_params.get("n_cycles", 7))

        # Compute xmin from baseline
        xmin = baseline[0]

        uid = f"{subject.group}_{subject.subject_id}"

        # Optional: export full TF maps for one channel
        export_ch = evoked_cfg.get("export_tfr_channel", None)

        # Process one channel at a time to limit memory
        for ch_idx, ch_name in enumerate(ch_names):
            ch_epochs = epochs_3d[:, ch_idx, :]  # (n_epochs, epoch_samples)

            # Skip channels with bad data
            if np.all(ch_epochs == 0) or np.any(np.isnan(ch_epochs)):
                logger.warning(
                    "Subject %s channel %s has bad data, skipping",
                    subject.subject_id, ch_name,
                )
                continue

            logger.debug(
                "  %s: %s (%d epochs x %d samples)",
                uid, ch_name, n_epochs, epoch_samples,
            )

            # Compute avg power and ITC
            avg_power, itc_map = morlet_tfr_avg_power_itc(
                ch_epochs, sfreq, freqs, n_cycles,
            )

            stp_map = avg_power
            ersp_map = compute_ersp(avg_power, sfreq, baseline, xmin=xmin)

            measure_maps = {"itc": itc_map, "ersp": ersp_map, "stp": stp_map}

            # ITC is biased upward at low trial counts — pure noise gives about
            # 1/sqrt(n) — so subjects with different trial counts are not on the
            # same scale. Offered alongside raw ITC rather than replacing it.
            if n_epochs >= 2:
                measure_maps["itc_debiased"] = debias_itc(itc_map, n_epochs)

            # Induced power: the same pipeline on trials with the phase-locked
            # average removed. Only computed when a measure asks for it, since
            # it doubles the TFR cost.
            if self._needs_induced(measures) and n_epochs >= 2:
                induced_power, _ = morlet_tfr_avg_power_itc(
                    subtract_evoked(ch_epochs), sfreq, freqs, n_cycles,
                )
                measure_maps["induced"] = compute_ersp(
                    induced_power, sfreq, baseline, xmin=xmin
                )
                measure_maps["induced_stp"] = induced_power

            # ERP measures work on the trial-averaged waveform, not on a TF map
            erp_specs = [m for m in measures if m.get("type") == "erp"]
            if erp_specs:
                specs = [{"name": m["name"],
                          "time_window": tuple(m["time_window"]),
                          "polarity": m.get("polarity", "abs"),
                          "type": m.get("erp_type", "peak")} for m in erp_specs]
                for key, value in erp_measures(
                    ch_epochs, sfreq, xmin, tuple(baseline), specs
                ).items():
                    self._measure_rows.append({
                        "subject": uid, "group": subject.group, "channel": ch_name,
                        "measure_name": key, "measure_type": "erp",
                        "band_lo": np.nan, "band_hi": np.nan,
                        "time_lo": np.nan, "time_hi": np.nan,
                        "value": value, "n_epochs": n_epochs,
                    })

            for mdef in measures:
                mtype = mdef["type"]
                mname = mdef["name"]

                if mtype == "erp":
                    continue  # handled above, off the averaged waveform

                if mtype not in measure_maps:
                    logger.warning("Unknown measure type '%s' — skipping", mtype)
                    continue

                # One rectangle, or a union of tiles for a response that
                # sweeps in frequency over time (the chirp).
                tiles = mdef.get("tiles")
                if tiles:
                    value = extract_measure_in_tiles(
                        measure_maps[mtype], freqs, sfreq, tiles, xmin=xmin
                    )
                    band = (min(t["band"][0] for t in tiles),
                            max(t["band"][1] for t in tiles))
                    time_window = (min(t["time_window"][0] for t in tiles),
                                   max(t["time_window"][1] for t in tiles))
                else:
                    band = tuple(mdef["band"])
                    time_window = tuple(mdef["time_window"])
                    value = extract_measure_in_band(
                        measure_maps[mtype], freqs, sfreq, band, time_window,
                        xmin=xmin,
                    )

                self._measure_rows.append({
                    "subject": uid,
                    "group": subject.group,
                    "channel": ch_name,
                    "measure_name": mname,
                    "measure_type": mtype,
                    "band_lo": band[0],
                    "band_hi": band[1],
                    "time_lo": time_window[0],
                    "time_hi": time_window[1],
                    "value": value,
                    "n_epochs": n_epochs,
                })

            # Export full TF maps for selected channel
            if export_ch and ch_name == export_ch:
                times = xmin + np.arange(epoch_samples) / sfreq
                for fi, freq in enumerate(freqs):
                    for ti, t in enumerate(times):
                        if ti % max(1, int(sfreq / 100)) != 0:
                            continue
                        self._tfr_rows.append({
                            "subject": uid,
                            "group": subject.group,
                            "freq": float(freq),
                            "time": float(t),
                            "itc": float(itc_map[fi, ti]),
                            "ersp": float(ersp_map[fi, ti]),
                            "stp": float(stp_map[fi, ti]),
                        })

            del avg_power, itc_map, ersp_map, stp_map

    def aggregate(self) -> None:
        """Export CSVs for R consumption."""
        data_dir = self.output_dir / "data"

        measures_df = pd.DataFrame(self._measure_rows)
        if measures_df.empty:
            logger.warning("No electrode evoked measure data collected")
            return

        measures_df.to_csv(data_dir / MEASURES_CSV, index=False)
        logger.info("Exported %s (%d rows)", MEASURES_CSV, len(measures_df))

        if self._epoch_rows:
            pd.DataFrame(self._epoch_rows).to_csv(data_dir / EPOCHS_CSV, index=False)
            logger.info("Exported %s (%d subjects)", EPOCHS_CSV, len(self._epoch_rows))

        categories = electrode_categories(self.config)
        if categories:
            region_df = region_means(measures_df, categories, spatial_col="channel")
            region_df.to_csv(data_dir / REGION_MEASURES_CSV, index=False)
            logger.info("Exported %s (%d rows, %d regions)", REGION_MEASURES_CSV,
                        len(region_df), region_df["region"].nunique() if len(region_df) else 0)

        if self._tfr_rows:
            tfr_df = pd.DataFrame(self._tfr_rows)
            tfr_df.to_csv(data_dir / "electrode_evoked_tfr.csv", index=False)
            logger.info(
                "Exported electrode_evoked_tfr.csv (%d rows)", len(tfr_df)
            )

    def statistics(self) -> None:
        """Declared hypotheses over the channel measure table (additive).

        Delegates to the shared evoked wiring — see
        :mod:`._evoked_hypotheses` for why the measure is the facet and the
        band coordinate is null. The descriptive LMM in
        ``electrode_evoked_analysis.R`` is unaffected and still runs.
        """
        write_evoked_hypotheses(self, spatial_col="channel", measures_csv=MEASURES_CSV)
        categories = electrode_categories(self.config)
        if categories:
            write_evoked_region_hypotheses(
                self, categories, spatial_col="channel", measures_csv=MEASURES_CSV)

    # ------------------------------------------------------------ results spec
    def _measure_definitions(self) -> list[dict]:
        """The study's measures as the tables name them, each with its kind, band and window."""
        try:
            measures = self._get_evoked_config().get("measures") or []
        except ValueError:
            return []
        defs = []
        for m in measures:
            mtype, name = m.get("type"), m.get("name")
            if not name:
                continue
            if mtype == "erp":
                kinds = [(name, "erp_amplitude")]
                if m.get("erp_type", "peak") == "peak":
                    kinds.append((f"{name}_latency", "erp_latency"))
                band = None
            elif mtype in VOCAB_OF_TYPE:
                kinds = [(name, mtype)]
                tiles = m.get("tiles")
                band = ([min(t["band"][0] for t in tiles), max(t["band"][1] for t in tiles)]
                        if tiles else list(m.get("band") or []) or None)
            else:
                continue
            tiles = m.get("tiles")
            window = ([min(t["time_window"][0] for t in tiles), max(t["time_window"][1] for t in tiles)]
                      if tiles else list(m.get("time_window") or []) or None)
            for n, kind in kinds:
                d = {"name": n, "kind": kind, "label": LABEL_OF_TYPE[kind]}
                if band:
                    d["band_hz"] = [float(b) for b in band]
                if window:
                    d["time_s"] = [float(t) for t in window]
                if tiles:
                    d["tiles"] = len(tiles)
                defs.append(d)
        return defs

    def _epoch_summary(self) -> dict:
        """Epoch exclusion for the design: the patterns, and kept / dropped per recording."""
        out: dict = {"exclude_events": list(self._exclude_events())}
        path = self.output_dir / "data" / EPOCHS_CSV
        rows = pd.DataFrame(self._epoch_rows) if self._epoch_rows else (
            pd.read_csv(path) if path.exists() else pd.DataFrame())
        if not rows.empty and "n_epochs_kept" in rows.columns:
            out.update({
                "recordings": len(rows),
                "kept_per_recording": {"min": int(rows["n_epochs_kept"].min()),
                                       "median": float(rows["n_epochs_kept"].median()),
                                       "max": int(rows["n_epochs_kept"].max())},
                "dropped_total": int(rows["n_epochs_dropped"].sum()),
                "recordings_with_drops": int((rows["n_epochs_dropped"] > 0).sum()),
                "table": f"data/{EPOCHS_CSV} in the analysis working tree",
            })
        return out

    def results_spec(self) -> ResultsSpec:
        """``RESULTS_SPEC`` with this study's measures, regions and epoch exclusion filled in.

        The tables name measures by the study's own ``measure_name``; each is mapped to
        the vocabulary by its type (``VOCAB_OF_TYPE``) and described by its kind, band
        and window. The region table is the headline when the study has regions.
        """
        import dataclasses

        base = type(self).RESULTS_SPEC
        defs = self._measure_definitions()
        categories = electrode_categories(self.config)
        epochs = self._epoch_summary()

        vocab = {d["name"]: VOCAB_OF_TYPE.get(d["kind"], d["kind"]) for d in defs} or base.measures
        units = {d["name"]: UNITS_OF_TYPE[d["kind"]] for d in defs} or base.units

        def level(d: dict) -> str:
            bits = [d["label"]]
            if d.get("band_hz"):
                bits.append("{:g}-{:g} Hz".format(*d["band_hz"]))
            if d.get("time_s"):
                bits.append("{:g} to {:g} s".format(*d["time_s"]))
            if d.get("tiles"):
                bits.append(f"over {d['tiles']} time-frequency tiles")
            return ", ".join(bits)

        name_col = {"Description": "the study's name for the measure (evoked.measures in the study "
                                   "config); measure gives the vocabulary's"}
        if defs:
            name_col["Levels"] = {d["name"]: level(d) for d in defs}

        el, reg = base.tables
        tables = (dataclasses.replace(el, headline=not categories),
                  dataclasses.replace(reg, headline=True)) if categories else (el,)

        kinds = list(dict.fromkeys(d["label"] for d in defs))
        what = ", ".join(kinds) if kinds else "evoked measures"
        where = (f" and their means over the {len(categories)} electrode regions "
                 f"({', '.join(categories)})" if categories else "")
        if epochs["exclude_events"]:
            drop = (" Epochs whose event name matches " + ", ".join(epochs["exclude_events"])
                    + " were dropped before anything was computed.")
        else:
            drop = " Every epoch in each recording was used."
        description = (f"{what} at each scalp electrode{where}, compared between groups by the "
                       f"study's declared hypotheses.{drop}")

        caveats = list(base.caveats)
        if any(d["kind"] == "itc_debiased" for d in defs):
            caveats.append("Debiased ITC has no name of its own in the measure vocabulary, so it is "
                           "listed as itc; measure_name says which rows are debiased.")
        if any(d["kind"] in ("induced", "induced_stp") for d in defs):
            caveats.append("Induced power (the trial average subtracted first) is listed as ersp or "
                           "stp; measure_name says which rows are induced.")
        if any(d["kind"] == "itc" for d in defs):
            caveats.append("Raw ITC is biased upward at low epoch counts (pure noise gives about "
                           "1/sqrt(n) at n epochs), so recordings with fewer kept epochs read "
                           "higher; debiased ITC removes the bias.")
        if categories:
            caveats.append("A region's value is the mean of its electrodes present in the "
                           "subject's recording; n_electrodes_min in the region table is below "
                           "n_electrodes where a subject's mean was over fewer.")

        design = {"measure_definitions": defs, "epochs": epochs}
        if categories:
            design["regions"] = {r: list(m) for r, m in categories.items()}
        return dataclasses.replace(
            base, measures=vocab, units=units, tables=tables, description=description,
            design=design, caveats=tuple(caveats),
            extra_columns=(("measure_name", name_col), ("band", BAND_COLUMN)),
        )

    def figures(self) -> None:
        """Regenerate R figures from existing data/tables."""
        self._call_r_figures_only(
            "electrode_evoked_analysis.R", "electrode_evoked_measures.csv"
        )

    def summary(self) -> None:
        """Call Rscript for statistics, figures, and summary."""
        data_dir = self.output_dir / "data"

        if not (data_dir / "electrode_evoked_measures.csv").exists():
            logger.error(
                "electrode_evoked_measures.csv not found — skipping R analysis"
            )
            return

        try:
            r_dir = find_r_script_dir()
        except FileNotFoundError as e:
            logger.error(str(e))
            return

        r_script = r_dir / "electrode_evoked_analysis.R"
        if not r_script.exists():
            logger.error("R script not found: %s", r_script)
            return

        # Write config YAML for R
        config_path = data_dir / "study_config.yaml"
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
        # --hypothesis NAME[,NAME] narrows the R-side pairwise contrast list too.
        wanted_hyp = self._selection.get("hypothesis")
        if wanted_hyp:
            cmd.extend(["--hypothesis", ",".join(sorted(wanted_hyp))])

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
            logger.error(
                "Rscript not found. Install R to enable statistics and visualization."
            )
        except subprocess.TimeoutExpired:
            self._r_step_failed("R script timed out after %s s", self._r_timeout)
