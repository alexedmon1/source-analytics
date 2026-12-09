# CLAUDE.md — source-analytics

Group-level statistics for source-localized EEG. **Python** orchestrates, loads
reconstructions, does signal processing, and runs the permutation/cluster stats
for vertex and sensor maps. **R** (lme4/lmerTest/emmeans, ggplot2) does the LMM
statistics and figures for the ROI/electrode modules. Python calls `Rscript`.

`README.md` is the user manual and is kept in sync with the code. For methods,
`docs/methods/` is authoritative. When the two disagree with the code, fix the doc.

## Setup

```bash
uv venv && source .venv/bin/activate
uv pip install -e ".[all]"        # mne / scikit-learn / networkx / nibabel extras
Rscript -e 'install.packages(c("ggplot2","dplyr","tidyr","readr","forcats","lme4","lmerTest","effectsize","emmeans","yaml","argparse","optparse","patchwork","scales","ggsignif"))'
```

Tests: `.venv/bin/python -m pytest -q`. R syntax check:
`for f in R/*.R; do Rscript -e "invisible(parse(file='$f'))"; done`.

## Usage

```bash
source-analytics init /path/to/rest_roi --name study        # writes rest_roi/analysis/study.yaml
source-analytics validate --study study.yaml
source-analytics list --study study.yaml
source-analytics run --study study.yaml --paradigm resting --analysis roi_psd
source-analytics run ... --steps statistics,figures,summary  # figures are OFF by default
scripts/run_study.sh study.yaml                             # whole study, dependency order
```

## Layout

```
src/source_analytics/
  cli.py            run / validate / list / figure / init / bayes / benchmark / posthoc
  core.py           ANALYSIS_REGISTRY (+ deprecated aliases), ANALYSIS_METADATA, StudyAnalyzer
  config.py         StudyConfig, DesignSpec (design:/hypotheses:), profiles, paradigm scoping
  analyses/         one module per analysis, all subclass analyses/base.BaseAnalysis
  hypothesis/       Python adapters (tabular / permutation / edge) for declared hypotheses
  posthoc/          post-hoc tests on existing results, declared under posthoc: (WPET; docs/methods/WPET.md)
  spectral/, stats/, io/, viz/, atlas/
R/                  <module>_analysis.R scripts, hypothesis.R (emmeans adapter), stats_utils.R
scripts/run_study.sh
docs/methods/       APERIODIC_FIT_WINDOW, CONNECTIVITY_METHODS, HYPOTHESIS, DESIGN_SPEC
```

Lifecycle per module: `setup → process(_subject) → aggregate → statistics →
figures → summary`. `DEFAULT_RUN_STEPS` excludes `figures`.

## Output contract

- Working tree: `paths.analytics/[<profile>/]<paradigm>/<analysis>/` holds
  `data/` (per-subject CSVs + `study_config.yaml` snapshot) and `ANALYSIS_SUMMARY.md`.
- Published: `paths.results/[<profile>/]{tables,figures}/<paradigm>/<analysis>/`
  (`BaseAnalysis.tbl_dir` / `fig_dir`). The Lumière gallery (`gallery build`) reads these.
- Every inferential module writes `<analysis>_hypotheses.csv` (one row per
  band × spatial cell, or per cluster for map modules) into `tables/`.
- Every tabular row carries the minimum detectable effect, because DUET (OPEN.md
  #151) reads each finding's size against it and only the fitted model has the SE
  and df: `mde` = `(qt(1-α/2, df) + qt(power, df)) * SE` (normal quantiles when
  df is NA/Inf), `mde_percent` = `100 * mde / |reference mean|` (NA for slopes,
  omnibus rows, or a reference mean within one residual SD of zero), `mde_power`
  0.80, `mde_alpha` 0.05 **nominal (uncorrected), by the user's decision**, and
  `mde_note` (empty, or `not computed: <reason>` -- mde is never NA without one).
  `SE` is the contract's `se`; do not rename it or add a lowercase twin. Omnibus,
  cluster-permutation and NBS rows get the note, not a number. Helpers:
  `mde_from_se` / `.add_mde` in `R/hypothesis.R`, `hypothesis/power.py` in
  Python. The column names are shared with neurofaune and neurovrai.
- Every tabular row also carries `n`, `n_a` / `n_b` and the effect's 95% interval
  (`effect_size_lcl` / `effect_size_ucl`); R and Python adapters write the same, and
  `hypothesis.tabular.omega2_ci` matches `effectsize::F_to_omega2` (pinned in tests).
- Results specification (optional `results` extra, Lumière): a module with a
  `RESULTS_SPEC` gets `analysis.json` and column dictionaries beside its tables after
  its statistics run (`results_spec.py`, called from `BaseAnalysis.run`). It must
  never fail a run. A new hypothesis-table column needs a description in
  `results_spec.columns`, or the module's spec is not written (logged). Opted in:
  `roi_aperiodic`.
- `source-analytics gallery build` (`gallery.py`) runs each opted-in module's
  `figures()` from its tables, lists the figures in `analysis.json`, and calls
  `lumiere.gallery.build`. source-lightbox is no longer used; when an output name changes,
  check Lumière (`lumiere/gallery/digest.py`, `gallery/static/gallery.js`), not source-lightbox.
- Band power CSVs carry `absolute` (mean power density, dB/Hz) and `relative`.
  There is no `dB` column.
- `roi_psd` / `roi_aperiodic` / `roi_signature` spectra are the summed x/y/z component powers where the run wrote
  `step6_roi_timeseries_vector.pkl` (source-localization 0.9.14, D6), else the signed series;
  `data/band_power_series.csv` says which per subject. `band_power_series: signed` restores the old path.

## Conventions

- Known defects and open follow-ups are in `docs/KNOWN_ISSUES.md`; check it before
  touching effect sizes, the MDE columns or the lock file.

- Deprecated analysis names (`psd`, `pac`, `vertex_mvpa`, …) are in
  `core._DEPRECATED_NAMES`; output always goes under the canonical name.
- R scripts derive contrasts with `contrasts_from_spec(parse_design_spec(config))`
  from `R/hypothesis.R`; never read `config$contrasts` directly. For descriptive /
  diagnostic models that must not stop the run, use `diagnostic_contrasts(config)`,
  which reports a spec that fails to parse instead of swallowing it.
- Optional deps are lazy: mne (evoked/TFR), scikit-learn (signature), networkx
  (graph). The package must import without them.
- Adding an analysis: subclass `BaseAnalysis`, register in `ANALYSIS_REGISTRY`,
  add an `ANALYSIS_METADATA` entry (`category`, `level`, `domain`, and
  `supplements`/`requires` for secondaries), declare `SELECTABLE`, add the R
  script if it uses emmeans, then add it to the README catalog and
  `scripts/run_study.sh`. Keep the timeout value and its log message in step.
