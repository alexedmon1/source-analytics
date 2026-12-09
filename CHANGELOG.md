# Changelog

## Unreleased

### Added

- **`roi_signature` takes its spectra from summed component power too** (item d991, after D10 step 4b). Where the
  run wrote `step6_roi_timeseries_vector.pkl`, each parcel's relative band power comes from the sum of its x, y and
  z component spectra, cut at the same epochs, as in `roi_psd` and `roi_aperiodic`; before, it read the signed
  series, which from source-localization 0.9.14 misses a source perpendicular to its direction. **Its features and
  accuracies change on such runs.** Runs without the file give the same features as before (pinned: components of
  [signed, 0, 0] reproduce them), `data/band_power_series.csv` records the source per subject, a study mixing runs
  with and without the file is refused, and `band_power_series: signed` restores the old features.
- **Band power from summed component power (D10 step 4b; source-localization 0.9.14, its decision D6).** From
  0.9.14 a free-orientation source's signed series is its projection on one fixed direction, so a source pointing
  the other way is not in it. `roi_psd` and `roi_aperiodic` now take the power spectrum of each of a parcel's x, y
  and z component series (`step6_roi_timeseries_vector.pkl`) and sum them, as source-localization's `study analyze`
  does; a parcel with one component keeps its signed series. Monte Carlo runs with free sources, which have
  written components since 0.9.2, use them too, so **their `roi_psd` and `roi_aperiodic` numbers change**. Runs
  without the file give the same numbers as before (the components are cut at the same random epochs; pinned in
  tests). `data/band_power_series.csv` records per subject what its spectra came from, and `ANALYSIS_SUMMARY.md`,
  `provenance.json` (`band_power_series`) and `analysis.json` say it. A study where some runs wrote components and
  others did not is refused; `band_power_series: signed` in the study file reads the signed series for everyone and
  reproduces the earlier numbers. The Bayesian engine reads `roi_psd`'s `band_power.csv`, so it follows.
- **The pooling check compares the signed series' orientation** (`inverse.signed_orientation`, source-localization
  0.9.14: `leadfield`, or `per_epoch_variance` before it), so a study mixing runs from before and after 0.9.14 is
  refused, naming the setting, unless the newer runs were made with the old rule. It is in `provenance.json` too.
- **`source-analytics posthoc wpet`: the within-parcel exclusion test** (`posthoc/`, `docs/methods/WPET.md`). Tests whether
  an electrode field is consistent with one structure alone inside a parcel, against named others, using
  source-localization's head-model export. It can exclude a structure and cannot name one. Declared in the study YAML's
  `posthoc.wpet` block; writes `tables/<paradigm>/wpet/`. KO-WT difference fields are refused. Reads head-model export
  version 2 (source-localization 0.9.0 and later: leadfields solved outermost first after the BEM-order fix) and
  refuses version 1, whose leadfields come from the misordered BEM; re-export those.
- **Each row's statistic is named, for Lumière's region figures** (results specification 0.5.1, Lumière adc6788).
  A hypothesis table's `stat` (and a permutation table's `peak_stat`) is t on some rows and F on others; its column
  dictionary now says `StatName: per_row`, and `stat_type` is the standard `stat_name` column that names it. Before,
  the dictionary said so only in words, so Lumière drew t and F rows unnamed on one scale; now it draws them as
  separate figures, each named, and a t figure gives its df.
- **The atlas beside an ROI module's tables, for Lumière's region figures.** With the `results` extra, an ROI
  module's `analysis.json` (now results specification 0.5, Lumière ac063c5) lists the atlas's label image, a
  `lookup.tsv` of its parcels and the atlas's template, copied into `atlas/` in the tables folder. The lookup spells
  each parcel as the hypothesis tables do (name or abbreviation, whichever they use). Lumière's gallery draws from
  them its standard statistic, significance and effect figures, one parcel per row value; region-category tables
  are not drawn on the parcels. An atlas that cannot be resolved lists no maps and is logged.
- **Electrode epochs dropped by event name** (`electrode.exclude_events`, fnmatch patterns, e.g. `["dummy*"]`;
  default none, so nothing changes without it). The EEGLAB loader names each epoch as MNE's `read_epochs_eeglab`
  does (its event type, or its events' types joined by `/`) and drops the matching epochs before anything is
  computed, in every electrode module (`electrode_evoked`, `electrode_psd`, `electrode_aperiodic`,
  `electrode_connectivity`, `electrode_signature`); an analysis's own `exclude_events` wins. Recordings of
  stimulus-locked and non-locked ("dummy") epochs had all their epochs in ITC, which diluted it.
  `electrode_evoked` writes `data/electrode_evoked_epochs.csv` (per subject: epochs in the file, kept, dropped,
  the dropped names), and its `n_epochs` is the kept count. Checked against MNE's reading of the same file.
- **`electrode_evoked` region summary.** With the study's `electrode_categories` (for the mouse array, the six
  Jonak et al. 2020 regions), each measure is averaged per subject over each region's electrodes present
  (`data/electrode_evoked_region_measures.csv`, with the electrodes averaged), and the declared hypotheses are
  run on those means with the same adapter: `electrode_evoked_region_hypotheses.csv` beside
  `electrode_evoked_hypotheses.csv`, one correction family per measure across the regions, with the contract
  columns (n, n_a/n_b, the effect's interval, MDE) and `n_electrodes` / `n_electrodes_min`.
- **`electrode_evoked` writes `analysis.json`** (Lumière results specification, id
  `eeg/sensor/evoked/<paradigm>`), describing both hypothesis tables, the region table the headline when there
  are regions. It is filled in from the study each run: the study's measure names mapped to the vocabulary by
  type (debiased ITC as `itc`, the vocabulary having no name for it), and `design.measure_definitions`,
  `design.regions` and `design.epochs` (the exclusion and the kept and dropped counts). A module can now fill
  in its spec per run (`BaseAnalysis.results_spec()`; `ResultsSpec.description` / `.design`), which the gallery
  also reads. `results_spec.columns` describes `n_electrodes` and `n_electrodes_min`.

- **source-localization's run records are read** (D10 plan step 1b). The pooling check now also compares the
  inverse's regularisation (`inverse.snr` / `lambda2`), the BEM mesh's vertices, the analytic sphere's electrode
  placement and electrode centring, the inverse standardisation (`step5_inverse_standardisation.json`), and for
  Monte Carlo runs the draws, the directions (`step6_mc_directions.json`) and the 0.9.13 magnitude readout. A record
  an older run lacks reads as that release's only value, as source-localization's `study/run_status.py` decides it,
  so a study mixing 0.9.11 and 0.9.12 runs is refused, naming the settings. `provenance.json` records them. Before
  this, the Monte Carlo draws were in `RunManifest.signature` but not in the check that ran, so cohorts with
  different draws were pooled.
- **Missing parcels are reported before anything runs.** A region-level module reads each subject's
  `step6_roi_coverage.json` (0.9.11 leaves empty parcels out of the outputs) and stops, listing the parcels missing
  per subject and the two fixes: the new study key `drop_parcels:` (leave the parcel out of the study) or
  `exclude: true` (leave the subject out). Before, a study that named its ROIs lost those subjects one by one to a
  bare KeyError, and one that did not pooled subjects with different parcel sets.
- **Spatial-leakage caveat on region-level results**: a paragraph at the end of `ANALYSIS_SUMMARY.md` and an entry
  in `analysis.json`'s caveats. In source-localization's 20 Nov simulation a 6 dB difference in one parcel made
  42-100% of the other parcels significant.

- **The benchmark runs its arms, not only scores them** (D10 plan step 1, M1; ported from bayes-sl). `benchmark run
  --arm engine|F0|F1|F1c` runs a method on a frozen cohort set's simulated studies: the engine (prior set W or I),
  the `roi_psd` R step unchanged, and the engine's model fitted by lme4 without priors (mice resampled, or the
  conditional covariance). Parts run in parallel with their own TMPDIR and are retried up to 3 times, for the cmdstan
  CSVs that vanish on `/mnt/e`; `--r-dir` runs a frozen engine copy. `benchmark claims` turns runs into the scorer's
  claims table. `benchmark probs` gives "which region differs most" probabilities (and P(cortex > deep), P(right >
  left)) from each arm's joint draws. `benchmark location --twins` adds the gain over each study's no-difference twin:
  hits the difference caused, with a bootstrap interval over reps. Checked against bayes-sl's stored fits (with
  `SA_BAYES_BENCH`): its L4 probabilities, its R2 two-source scorecard and its final location scorecard (L6) are
  reproduced to 1e-9, and a rerun repeats its stored F0, F1, F1c and engine W and I fits exactly. `docs/methods/BENCHMARK.md`.

- **Where the data came from, in `provenance.json` (Lumière 0.4.5's `derived_from`).** Each analysis names the
  source-localization run(s) it read, upstream of source-analytics: the version, the stage ("source localization",
  or "field projection" for a field readout) and the settings' one-line description. A cohort localized with more
  than one source-localization version gets one entry each, saying how many of its recordings each made; the
  localization record counts every version (`localization.versions`), since a cohort must agree on its settings but
  not on the package version. Sensor-level analyses, with no localization manifests, name nothing. The gallery
  shows it as each analysis's "Data from" line. Lumière moves from e5919ad to 98072ed (0.4.5) for it.

### Changed

- **The uncorrected standardized difference is called Cohen's d, not Hedges' g** (KNOWN_ISSUES 1). The value,
  the estimate over the model's residual SD (or a per-edge difference over the pooled SD), never had Hedges'
  small-sample correction, so the old name overstated it; the values do not change. The hypothesis tables say
  `effect_size_type = cohens_d` (R adapter and the Python tabular adapter: roi_graph, evoked). The legacy
  post-hoc tables' `hedges_g`, `hedges_g_lcl` and `hedges_g_ucl` columns are now `cohens_d`, `cohens_d_lcl` and
  `cohens_d_ucl` (`R/stats_utils.R`; roi_aperiodic, roi_evoked, electrode_evoked, roi_connectivity, roi_pac,
  roi_transfer_entropy). Reports, figures and their annotations say Cohen's d and "d="; the report, the summary
  figures and the results specification still read tables written before under the old name. Genuinely corrected
  Hedges' g keeps its name (electrode_aperiodic's legacy tables, roi_graph's global metrics,
  electrode_comparison, the cluster helper behind electrode_connectivity, roi_network and TFCE). A reader outside
  this package that looks for `hedges_g` in the legacy tables needs the new name. Lumière's gallery already reads
  `cohens_d` as a signed difference labelled d; source-lightbox, no longer used, is not updated.
- **`mde_percent` divides by the design reference group's mean in every post-hoc table**, as it does in the
  hypothesis tables. The `R/stats_utils.R` post-hoc tables divided by `emmean_b`, which for a contrast like
  `{WT: +1, KO: -1}` with reference WT is the KO mean. They now use `.add_posthoc_mde` (`R/hypothesis.R`):
  `emmean_a` when `group_a` is `design.reference`, otherwise `emmean_b`. Contrast records from
  `contrasts_from_spec` carry `reference` for it. Only `mde_percent` changes, and only for such contrasts.

### Fixed

- **The README's input table said `roi_psd` and `roi_aperiodic` read the magnitude series.** They read the signed series (and now the component series); the magnitude series is read only by the legacy `signed=False` path.
- The on-the-fly ROI extraction (runs without `step6_*` files) returned its first, uncached result without applying
  the study's ROI list; it is applied now, as it was on every later call.

- **The module scripts' own post-hoc tables carry the MDE columns** (KNOWN_ISSUES 5): roi_evoked ROI and region,
  electrode_evoked channel and region, and electrode_aperiodic region_nested, which also gains `df`, `emmean_a`
  and `emmean_b`.
- **electrode_aperiodic's region tier fits.** Its model was `dv ~ group * region + (1 | subject/channel)`, but
  the params table has one row per subject x channel, so the `subject:channel` term was the residual itself and
  lme4 refused every fit: the region omnibus was all NA and the region post-hoc table was never written. It is
  now `(1 | subject)`, the model the PSD region-nested tier fits. Region tables appear for electrode_aperiodic
  where there were none.
- **A design spec that fails to parse is reported, not swallowed, by the descriptive models.** Six R modules
  (roi_psd, electrode_psd, roi_aperiodic, electrode_aperiodic, roi_evoked, electrode_evoked) wrapped
  `contrasts_from_spec(parse_design_spec(config))` in a `tryCatch` that fell back to `config$contrasts` without a
  word, so a bad spec left their descriptive/diagnostic tables empty with nothing in the log. They now call
  `diagnostic_contrasts(config)` (`R/hypothesis.R`), which logs the parse error before falling back. The
  hypothesis tables are unaffected. Found re-checking the 2026-09-04 audit.
- **README: the Bayesian engine's R packages.** The R install section now names `brms`, `posterior`, `digest`,
  `jsonlite` and `cmdstanr`/CmdStan, and links to the user guide's install steps.

## v0.10.0 — 2026-11-11 (a group's level against 0; Lumière galleries; network figures)

The Bayesian engine reads a group's own level against 0 on uncentred outcomes (engine 2026.11.10.1); centred runs
are unchanged (E0 replay passes). With main's results work: Lumière 0.4.4 as the results extra, and the network and
directed modules draw their own figures; equivalence rows without a margin above 0 are no longer written.

### Added

- **Group levels against 0 (engine 2026.11.10.1).** A declared table with `center: false` keeps its outcome's 0 (z is
  scaled, not centred), so a contrast whose weights do not sum to 0 (`{KO: 1}`) reads a group's own level against 0,
  per band and per ROI cell (the ROI cell includes its ROI x band level). For difference scores, e.g. bayes-sl's SL
  learning effect (structured - random zITC) per genotype. With it: the ROI x band SD prior is half-N(0, 0.5), not 3
  (`prior.w.roi_band_sd_uncentred`); set I may carry an entry on one group's level (`prior.i.level_entry`); the
  gate's null puts every level at 0 and scores levels in ROI cells against their ROI x band level; centring is part of
  the gate id. Catalogue: `model.group_levels_uncentred`. Tests: `tests/bayes/test_uncentred.py` (a slow fit recovers
  known levels and checks the gate's truths). Centred runs are unchanged: the E0 replay (FORGE readouts, gate verdicts
  and simulator draws) passes digit for digit; gates from 2026.11.09.1 need rerunning only because the engine version
  is in the gate id.
- **Lumière:** the results extra is `lumiere` (github.com/alexedmon1/lumiere, c977884; formerly neurobox-dev), imported
  as `lumiere`. Galleries built by `gallery build` are Lumière's: the suite's top bar and sections, its mark, its
  significance summary, `.lumiere-gallery` as their marker. An environment that had `neurobox-dev` should drop it
  (`uv pip uninstall neurobox-dev`) before installing `lumiere`: both provide a `neurobox` folder.
- **The network and directed modules draw the figures source-lightbox drew** (results plan 5b.4), from
  their own hypotheses tables, each recorded in `figures.jsonl`:
  - `roi_nbs` (and `roi_network`): `roi_nbs_components__<measure>.png`, the largest component per declared
    hypothesis and band, * where significant (FWE); and `circos__<measure>__<band>__<hypothesis>.png`, a
    significance circos of each significant component of a two-group contrast (`__c<id>` when a test has
    several). Equivalence hypotheses form no components and are not shown.
  - `roi_graph`: `roi_graph_hypotheses__<graph metric>__<hypothesis>.png`, ROI x band heatmaps of the declared
    test's t, one panel per connectivity measure, * from the table's `significant` (lightbox showed one
    contrast at one measure).
  - `roi_directed`: `roi_directed_global_hypotheses__<dv>.png`, the whole-brain test's Hedges g per declared
    contrast and band (lightbox showed the disease effect only).
  - `viz/hypothesis_heatmaps.py`: the grid and panel helpers they share.
  - A significant omnibus (all-groups) NBS component gets `circos__<measure>__<band>__<hypothesis>.png` too
    (`viz.connectivity_plots.plot_omnibus_network`): its edges coloured by F (no direction) with the cut
    (p < 0.01) marked, beside each group's mean of the measure over exactly those edges, per animal, ± SE,
    labelled as descriptive and not a further test.
  - NBS circos are coloured by each edge's t (`plot_significance_circos(edge_stat=, stat_threshold=)`), with
    the cut (`threshold`, |t| ≥ 2.5 unless set) marked on the colour bar and the component's FWE p in the
    title: NBS tests the network, not any one edge, and a raw difference in connectivity units said neither.

### Fixed

- The Bayesian report listed a single declared outcome letter by letter ("outcomes (bands): L, o, w, ...").
- **Lumière 0.4.4** (e5919ad, from 50ab668): the summary keeps a facet's own case unless it is a known name or one
  plain word; the package says its version (0.4.4, the specification's); the functional vocabulary has `ReHo_zscore`
  and `fALFF_zscore`. All 541 tests pass.
- **Figures say what they show:** each figure the network and directed modules draw has a caption that starts with
  what it shows (the gallery's card title), and roi_graph's whole-network bars say on the figure and in the
  caption that their stars are Welch t-tests between pairs of groups, BH over every bar, not the declared tests.
  roi_graph's description names the declared tests (a one-way model's t, the omnibus F, TOST; BH per family).
  Lumière pinned at 50ab668.
- **Only the caveats that apply:** the shared caveats (Hedges g, its interval, the MDE, legacy tables) are written
  into `analysis.json` only where the tables have what they warn about (`results_spec.common_caveats`), so the
  NBS is no longer told about effect sizes it does not have.
- **roi_nbs describes itself as it runs:** Welch's t for a two-group contrast, a weighted t for several groups,
  the F for the omnibus (threshold p < 0.01), equivalence summarized per edge; its `n_edges` and `direction`
  columns are the specification's `n_edges` and `observed_direction` (Lumière 0.4.3, now pinned at 8c86e70), so
  the gallery's summary gives each network's size and direction.
- **No two numbers on a colour bar overlap**, in any figure the Python side saves: `viz_ticks.install()`
  (run by `analyses/base.py` and `viz/__init__.py`) hides colour-bar tick labels that would collide, keeping
  the ends and the figure's own marks (`viz_ticks.keep_ticks`, e.g. the NBS cut) first. R's figures space
  their legends themselves. The NBS circos colour bar also sits clear of the ROI names below the circle.
- **Equivalence rows always state a margin above 0.** A cell whose equivalence margin is not above 0 now gets no
  row, in the Python tabular adapter and in R (`.adapt_equivalence`, the per-edge `.adapt_cell`). Such a cell
  either does not vary (residual SD 0, as for a graph metric that is 0 in every subject: 550 of FORGE roi_graph's
  8,190 equivalence rows) or has no `gap_fraction` reference. Those rows were written with a margin of 0 or blank and
  `equivalent` False, which read as "not equivalent", and failed `neurobox check`. Methods: HYPOTHESIS.md §6.

## v0.9.0 — 2026-11-09 (the Bayesian group engine; field runs; figures say what they show)

The Bayesian engine (engine plan E0-E6: configuration, provenance and gate ids, the gate's equivalence rule, the
report and the user guide), the engine and its catalogue on the no-ROI residual-SD prior (engine 2026.11.09.1),
declared outcome tables, and field runs from source-localization 0.8.0's field mode; with the results-plan work on
`main` (figures record what they show). No frequentist number changes.

### Added

- **Reading a Bayesian run (engine plan E4).** Results table schema 1 (`bayes/report.py` `TABLE_COLUMNS`, checked
  against the R code); `<table>_<dv>_report.md` written after every fit (`--no-report` to skip) or by
  `source-analytics bayes-report --table ...`: the run with catalogue ids, W and I side by side with each estimate in
  the outcome's own unit and the gate's false-effect rate beside it, the gate per set, convergence, prior and
  posterior predictive. `R/bayes/ppc.R`: the posterior predictive on saved fits (read only; not part of any gate id).
- **User guide (engine plan E6):** `docs/guides/BAYES_USER_GUIDE.md` (install, the `bayes:` block, gate and fit, the
  table's columns and the report, long runs under systemd, worked examples), linked from the README and the docs site.
- **Declared outcome tables for the Bayesian engine** (`bayes.tables`, `bayes/declared.py`). Any per-subject table
  can feed the engine from config: an analysis's table across paradigms (`source`, optionally another `output_dir`)
  or any CSV (`csv`, e.g. source-localization's `field region-values`), with outcomes selected by column values
  (`combine: mean` over rows), `spatial: none` for models with no ROI, `groups` mapping (and pooling) table groups
  onto design levels, and `subject_groups` for tables without a group column. One set-I file may serve several
  tables. Checked on a97d (identical to the hand-built job) and FORGE L3 (same decisions).
- **Field runs.** `read_run_manifest` recognises source-localization's field mode (`field_run.json`, which takes
  precedence over `config_resolved.yaml`): `RunManifest.readout_mode` (`source` / `field`), `template` (name, version,
  sha256) and `projection` (catalogue id, version). An analysis refuses a cohort mixing field and source runs,
  templates or projections; provenance records the three fields. Scoring the library's Sentinel field runs with
  `roi_evoked` reproduces surface-evoked's tables to a relative 2.5e-13.
- **Bayesian engine catalogue.** Every model, prior and decision rule of the engine is declared once, with a stable
  id, a version and its values (`source_analytics/bayes/catalogue.py`): the group-level model and its no-ROI form,
  each set-W prior (group levels, covariates, ROI-deviation SD, ROI x band SD, subject SD, log sigma with and without
  ROI/subject terms), the set-I contrast entry, the contrast and equivalence decision rules, convergence, and the
  gate's thresholds. `docs/methods/BAYES_CATALOGUE.md` is generated from it and linked from the README and the docs
  site. `tests/bayes/test_catalogue.py` builds the engine's real prior tables in R and fails if a catalogued prior or
  constant differs from the code, if any prior reaches Stan without an entry, or if the page is stale.
- **Engine 2026.11.09.1:** with no ROI and no subject term, log sigma ~ N(log 1, 0.5) (was N(log 0.5, 0.5)); the gate
  draws from the same prior. Other designs unchanged.
- The Bayesian engine and benchmark method pages are now linked from the README and the docs site.
- **Figures say what they show** (Esprit's results plan, 5b.4): the code that draws a figure records its test
  (measure, contrast, facets), kind and source table in `figures.jsonl` beside the images
  (`figure_record.record_figure`; `record_figure()` in R/stats_utils.R), and `gallery build` lists them in
  `analysis.json` with the measure under the specification's name, so the gallery groups and filters figures by
  fields, not file names. Recorded: the brain mosaics of roi_psd, roi_aperiodic and roi_cross_freq (PAC); the R
  figures of roi_psd, roi_aperiodic, roi_cross_freq (PAC, AAC, PPC), roi_connectivity, roi_directed and
  electrode_psd; and the Python figures of roi_connectivity (circos and matrices), roi_graph (global metrics), the
  signature modules (importance, null, confusion: contrast, band and classifier) and electrode_comparison. A figure
  is recorded only once it is on disk, so a run without figures records none. Figures with no record are listed as
  before. The results extra pins neurobox-dev `dd3b7a7` (a figure of one contrast across its bands matches its
  tests).

- **`electrode_comparison` describes its results by the shared specification as a diagnostic** (Esprit's
  results plan, 5b.4): the sensor-source agreement tables (correlation across subjects, each contrast's Hedges' g
  at the sensor and source level, overall, per region and for the aperiodic parameters), with uncorrected
  correlation p stated and no effect claimed. A table may name its own measure column (`SpecTable.measure_col`).

- **`roi_connectivity` writes descriptive tables and describes them by the shared specification** (Esprit's
  results plan, 5b.4). Its statistics step, which did nothing, now writes `roi_connectivity_group_summary.csv`
  (each group's mean and SD of every connectivity measure per band, over the whole network) and
  `roi_connectivity_group_edges.csv` (the same per ROI pair: the matrices the figures draw), from the saved edges.
  The description says `role: descriptive`: no tests, no effect; the group comparisons are `roi_nbs` and
  `roi_graph`. The writer takes a module's role (`ResultsSpec.role`).

- **`roi_signature` and `electrode_signature` describe their results by the shared specification** (Esprit's
  results plan, 5b.4): one row per contrast, band and classifier, with balanced accuracy as the effect and an
  approximate 95% interval (`balanced_accuracy_lcl`/`_ucl`: the mean of the two groups' Wilson intervals), the
  groups and their sizes, and a **new BH-FDR q-value** over each contrast's bands x classifiers (`q_value`,
  `significant` is now q < 0.05, `fdr_family`). Before, every row's p was uncorrected.
- **`--steps statistics` works for the signature modules from the saved features** (`data/<name>_features.csv`),
  without reprocessing the recordings.

### Fixed

- **A figures-only run (`--steps figures`) no longer replaces the tables' provenance record.** It rewrote
  `provenance.json` as if the tables came from the figures run's code, dropping what the results description had
  added, so the folder stopped conforming to the specification.
- **The signature tables' `ci_lower`/`ci_upper` and `balanced_ci_*` are the permutation null's 2.5th-97.5th
  percentiles, the band chance falls in, not confidence intervals of the observed accuracy**; the code and the
  results description now say so. The results' real interval is `balanced_accuracy_lcl`/`_ucl`. The results
  extra pins neurobox-dev `bc128b0`.

- **`roi_nbs` and `electrode_connectivity` describe their results by the shared specification** (Esprit's
  results plan, 5b.4). Each row is an element: an NBS component (sub-network) or a cluster of neighbouring
  electrodes, with its permutation p (family-wise over the network or montage within each test,
  `inference.correction`), its peak statistic, size and mass, and no effect size, with the reason stated
  (`effect.measure: null`). `roi_nbs` also lists the component edges table. `electrode_connectivity`'s measure is
  the functional connectivity density, with the connectivity measure it was computed from as a facet. The writer
  takes a module's own column descriptions (`extra_columns`), a correction where there are no FDR families, and
  an effect statement.
- **The equivalence summaries of permutation modules state their margin** (`margin_sd`, in each edge's or
  electrode's pooled SDs): the checker requires the bound on every equivalence row.

- **`roi_graph` describes its results by the shared specification** (Esprit's results plan, 5b.4): degree,
  clustering and betweenness per ROI, band and connectivity measure (the graph metric is the measure, the
  connectivity measure a second facet, `FacetName` `connectivity`). The writer takes a module's measure column
  (`ResultsSpec.measure_col`, default `dv`) and further facets (`extra_facets`).
- **`roi_graph --steps statistics` works without recomputing the graphs**: the declared hypotheses come from
  the per-subject nodal metrics an earlier run saved (`data/roi_graph_nodal_metrics.csv`). Before, a
  statistics-only run wrote nothing, because the graphs live only in memory during a full run. The legacy
  `roi_graph_stats.csv` still needs a full run.

- **`roi_directed` and `electrode_aperiodic` describe their results by the shared specification** (Esprit's
  results plan, 5b.4). `roi_directed`: transfer entropy, net TE and DTF, per band, overall (each subject's mean
  over every directed ROI pair; net TE has no overall row), per directed region pair and per directed ROI pair,
  with the DTF direction caveat. `electrode_aperiodic`: exponent and offset per electrode. Both are written
  after their next statistics run; tables computed before the hypothesis layer gave `n`, the effect's interval
  and the MDE (FORGE's, for example) need that run. The `results` extra pins neurobox-dev `6b3813f`
  (`net_transfer_entropy` in the vocabulary).

- **Each element column names what one element is** (results spec 0.4.2 `ElementName`): `ROI`, `region`,
  `electrode`, and for coupling `region pair` and `ROI pair`. The study gallery's new significance summary
  (neurobox-dev `274467a`, Esprit's results plan 5b.2) uses it to say "14 ROIs" or "2 regions" per contrast
  and test. The `results` extra now pins neurobox-dev `5a83bca` (spec 0.4.2; the summary shows each contrast's 5 strongest tests). Folders written earlier gain the
  names when their results description is written again; their tables are unchanged.

- **`source-analytics gallery build --study study.yaml`: the study's gallery through the shared shell**
  (neurobox-dev's `neurobox.gallery`; Esprit's results plan, step 5). For each module with a `RESULTS_SPEC`
  and an `analysis.json` (today `roi_aperiodic`), it runs the module's figures step from its tables (R figures
  and brain mosaics), copies the figures into the analysis folder and lists them in `analysis.json` (kind
  inferred from the name, `drawn_by`), checks the folder again, and builds one static gallery for the study,
  with the localization summaries source-localization's `study qc` writes. Settings from `gallery.yaml` beside
  the study config, else from the config (`gallery_title`, `groups`, `group_order`, `paths.gallery`). The
  shell refuses to replace a folder it did not build, so today's source-lightbox gallery at `paths.gallery`
  is safe: pass `--out`. On FORGE treatment `roi_based` (in scratch): the same 24 `roi_aperiodic` figures as
  today's gallery, 7.8 MB in all against 3.2 GB. The `results` extra now pins neurobox-dev `4fb16ed`.

- **`roi_aperiodic` describes its results by the shared results specification** (neurobox-dev, schema 0.4;
  Esprit's results plan, step 4). With the new optional extra `results` installed
  (`pip install 'source-analytics[results]'`, also in `all`), a run that computes statistics writes, beside the
  published tables, an `analysis.json` (id `eeg/roi/aperiodic/<paradigm>`, `domain` aperiodic, `task` rest, the
  atlas, the correction families read from `fdr_family`, caveats), a column dictionary for each of its three
  hypothesis tables (global = `tests`, region and ROI = `elements`), and the specification's fields in
  `provenance.json`, whose existing fields stay as they are for source-lightbox. The writer
  (`results_spec.py`) is generic over the hypothesis layer; a module opts in with a `RESULTS_SPEC`. Writing it
  turns R's `NA` into empty cells in those three tables and adds a `measure` column (the vocabulary's name for
  `dv`). Without the extra nothing changes; a folder that does not conform is logged, never fails a run. On a
  fresh FORGE treatment `roi_based` run (60 animals, 746 rows): conforms, no warnings.
- **Every hypothesis-layer row gives its sample size and an interval for its effect:** `n` (subjects in the
  fitted model), `n_a` / `n_b` (each side of a two-group contrast), and `effect_size_lcl` / `effect_size_ucl`,
  95%. For a standardized difference the interval is the estimate's over the residual SD (treated as known, so
  slightly narrow); for omnibus rows it is partial omega squared's two-sided interval, exactly as
  `effectsize::F_to_omega2` computes it (the Python side, `hypothesis.tabular.omega2_ci`, reproduces it to
  1e-4); for regressions, the standardized slope's. R and Python adapters alike.

### Fixed

- **`uv.lock` matches `pyproject.toml` again** (it recorded 0.8.0; KNOWN_ISSUES 2), so `uv run` no longer
  rewrites it.

- **Summaries and heatmap subtitles name the correction the q-values actually received.** The modules whose
  per-contrast tests come from the hypothesis layer (`roi_psd`, `electrode` at channel level, `roi_aperiodic`,
  `roi_pac`, `roi_transfer_entropy`) still wrote "Holm correction" and "gated on significant omnibus effects".
  Their q-values are in fact corrected within each hypothesis family by the method the design spec sets (BH by
  default), and they are not gated. FORGE `roi_aperiodic` (written 2026-09-10) shows it: all six of its tables'
  q-values match Benjamini-Hochberg in every family and none matches Holm, yet its `ANALYSIS_SUMMARY.md` said
  Holm. The wording is now read from each table's `fdr_family` (`correction_phrase()` in `R/hypothesis.R`), so a
  hypothesis with `fdr: {method: holm}` is reported as Holm. Tables without `fdr_family` come from the legacy
  post-hoc paths that do apply Holm (`roi_evoked`, `electrode_evoked`, `roi_connectivity`, `electrode`
  region-nested), and keep saying so. No number changes. **Re-run an analysis to regenerate its
  `ANALYSIS_SUMMARY.md` and figure subtitles.**

### Changed

- **Transfer entropy's history lag is band-matched by default.** `compute_transfer_entropy(lag="band")` sets the
  lag per band to one eighth of the band-centre period, `round(fs / (8 f_c))` (at 500 Hz: theta 9, beta 3, low
  gamma 2 samples); `roi_directed` reads it from `te_lag` (default `band`). The previous default, `lag=1`, is
  one call away (`te_lag: 1`). On simulated MEA30 data a fixed lag that is a large fraction of the period
  reversed the inferred direction: lag 5 at 500 Hz was wrong for 58% of short-lag low-gamma couplings, the band
  rule 13%. With longer true lags every fixed lag, the band rule included, was wrong for 19-39% in beta and low
  gamma, so the change removes the worst case but does not make TE's direction reliable. (Corrected 2026-10-09:
  this entry first said "≤ 1% wrong", which held only for the conditions that passed.)
  **`te` / `net_te` values change; re-run `roi_directed` to update them.**

### Added

- **Minimum detectable effect on every tabular hypothesis row** (for DUET OPEN.md #151, which reads each
  finding's size against it). New columns `mde` (`(qt(0.975, df) + qt(0.80, df)) * SE`, normal quantiles when
  df is infinite), `mde_percent` (of the reference group's mean; blank for slopes, omnibus rows, and a reference
  mean within one residual SD of zero), `mde_power` (0.80), `mde_alpha` (0.05, nominal: no multiple-comparison
  correction, by decision) and `mde_note` (`not computed: <reason>` wherever `mde` is blank). Written by the
  emmeans adapter (contrast, TOST, emtrends; omnibus gets the note), the directed-edge adapter, the Python
  tabular adapter, and the `stats_utils.R` post-hoc tables (`run_posthoc_global` also gains `emmean_a` /
  `emmean_b`). Cluster-permutation and NBS rows carry the note. The existing `SE` column is the contract's
  standard error. Helpers: `mde_from_se` (R/hypothesis.R), `source_analytics.hypothesis.power`.

- **`compute_connectivity_matrix(metrics=...)`** computes only the requested metrics (a family that shares a
  pass is computed together), with values identical to a full call; `roi_connectivity` passes its selected
  metrics, so `--metric` now saves the compute as well as the columns. Unknown names raise.
- **Direction caveats for dPLI and DTF, from a planted-network validation on the MEA30 array.** `roi_connectivity`
  and `electrode_connectivity` log `DPLI_DIRECTION_NOTE` when dPLI is selected (its sign followed the sources'
  relative polarity, not their timing); `roi_directed` logs `DTF_DIRECTION_NOTE` when DTF is selected (false
  directions from mixing, toward the stronger source). `docs/methods/CONNECTIVITY_METHODS.md` gains a DTF entry
  and a "Validation on MEA30" section: coupling is detected but no node pair is resolvable on that array.

- **Attribution maps, `viz/attribution_map.py`.** The display behind the published MS1
  brain figures (NIMG-26-1224, Figures 4-6), which lived only in that revision's
  `figures/brainmap.py` and was hard-wired to Allen-32 and one operator's error table. Each
  parcel's Hedges' g is spread by a Gaussian whose sigma is its measured peak displacement,
  overlapping parcels combine as a unit-integral weighted average (values never exceed the
  tested range; opposite signs cancel), and significant parcels get a bold outline. Look,
  colour map and slices are the paper's.
  - The atlas and the displacement table are parameters, so any atlas and any operator can
    use it; the 10x affine convention is read from the header by `atlas.load_atlas`.
  - `attribution_field_range` + `shared_limit` set one colour scale for a set of maps from
    what the maps reach, as the paper did. A fixed limit picked from the raw effects left
    most maps using a fraction of the ramp.
  - A map that exceeds its limit raises instead of clipping; a parcel absent from the atlas
    or the displacement table raises instead of silently vanishing (the original skipped it).
  - `attribution_caption` returns the paper's caption wording with the table's range.

## v0.8.2 — 2026-09-18 (results record what produced them)

### Added

- **`provenance.json`, written beside every analysis's tables.** `_version.py`'s
  docstring said the git-describe string was stamped into run manifests and compute
  keys; nothing consumed it, so `__version__` was resolved carefully and then thrown
  away. It is now recorded where it matters — next to the numbers it describes.

  The record carries the source-analytics version and git-describe string, the
  installed plugins (marking which provided the analysis), the paradigm/profile, the
  lifecycle steps that actually ran, the subjects and group counts, and the
  **localization settings the cohort shares** — source-localization version, preset,
  atlas, BEM, source space, spacing, inverse method, orientation, sampling mode, and
  the Monte Carlo draw parameters — carried forward from each subject's
  `config_resolved.yaml`. A different atlas, inverse or sampling mode is a different
  measurement, and a CSV cannot say which it was.

  - **Monte Carlo parcel caveats are copied in**, so the parcels a run rarely sampled
    or could not separate from a neighbour stay attached to the tables rather than
    only appearing in the log that produced them.
  - **Subjects localized before source-localization 0.4.2** carry no manifest and are
    counted as `n_unrecorded`, never guessed at.
  - **It cannot fail a run.** Written last, after the numbers exist; assembling and
    writing both swallow errors. `provenance.read_provenance(tbl_dir)` returns `None`
    when it is absent or corrupt.
  - It is `.json`, so source-lightbox's `*.csv` table glob does not mistake it for a
    stats table (verified against a real gallery build).

## v0.8.1 — 2026-09-18 (the version string stops borrowing a neighbour's repo)

### Fixed

- **`source_analytics.__version__` could report another project's version.**
  `_version.py` prefers `git describe` over installed metadata, because the dev
  workflow runs from a checkout where the metadata goes stale. It derived the repo
  root as `Path(__file__).parents[2]` and ran `git -C` there — but `git -C` does not
  fail on a directory that is not a repository, it walks *up* until it finds one. For
  an installed (non-editable) package that root is `<venv>/lib/pythonX.Y`, so any
  virtualenv sitting inside a git repository made source-analytics describe *that*
  repository. Observed while verifying the v0.8.0 re-pin: the source-analytics-vertex
  venv reported the plugin's commit, `76d899d-dirty`, as the source-analytics version.

  `git describe` is now run only when `rev-parse --show-toplevel` is the derived root
  itself. A real checkout (and a git worktree, whose toplevel is the worktree root)
  still describes itself; an installed copy falls through to installed metadata, which
  is the correct answer for it. `tests/test_version.py` covers both, and the
  enclosing-repo case fails without the check.

## v0.8.0 — 2026-09-18 (the vertex analyses move to a plugin; Monte Carlo runs recognised)

### Behaviour changes (read these before upgrading)

- **The vertex analyses are no longer part of source-analytics.** vertex_cluster,
  vertex_connectivity, vertex_cross_freq, vertex_directed, vertex_evoked, vertex_graph,
  vertex_nbs, vertex_network, vertex_signature, vertex_spatial, vertex_specparam, and
  fcd_comparison (which reads vertex_connectivity's output) moved to the private
  `source-analytics-vertex` package. So did `spectral.vertex`, `spectral.vertex_aperiodic`,
  the five `R/vertex_*.R` scripts, the vertex figure-registry schemas and the glass-brain
  summary figures. A config or `--analysis` that names one of them now fails with a
  message naming the plugin. To keep running them, install the plugin, or pin v0.7.1.
  Vertex maps depend on where one set of sources sits. The ROI analyses on Monte Carlo
  source operators replace them.
- `source_analytics.analyses` no longer exports the vertex classes or their old aliases
  (`WholebrainAnalysis`, `MVPAAnalysis`, `VertexMVPAAnalysis`, `SpecparamVertexAnalysis`,
  `SpatialLMMAnalysis`). The plugin exports them.

### Added

- **Monte Carlo runs are recognised, not just tolerated.**
  source-localization 0.5.0 added `source_space.source_sampling: monte_carlo`, which
  averages the ROI operator over many sparse source draws instead of solving one
  arbitrary grid. Its parcel series were already readable here — same
  `step6_roi_timeseries_signed.pkl`, same epoch-major layout, and every remaining
  analysis asks for `signed=True` — but nothing could tell such a run apart from a
  fixed-grid one. Now:
  - `source_analytics.io.run_manifest` reads `data/config_resolved.yaml`, the manifest
    source-localization 0.4.2+ writes beside its outputs: atlas, BEM, source space,
    inverse method, orientation and sampling mode. Absent for older runs, which read as
    unknown rather than as fixed.
  - `SubjectLoader.manifest`, `.is_monte_carlo`, `.monte_carlo_report` and
    `.parcel_caveats()`.
  - **`BaseAnalysis.run` refuses a cohort that was not localized the same way.** Pooling
    a fixed-grid subject with a Monte Carlo one, or two atlases, is a group statistic
    over two different measurements, and is otherwise silent: the arrays have the same
    shape and the parcel names line up. Subjects with no manifest are skipped, not
    guessed at.
  - **The Monte Carlo parcel caveats are logged before the numbers are produced.** A run
    flags parcels whose sensor topography it cannot separate from a neighbour's, and
    parcels it sampled in under half the draws. Both yield ordinary-looking table rows,
    so the warning is repeated where someone reads it.
  - Asking a Monte Carlo run for source-level data raises `MonteCarloRunError` naming the
    method, instead of `FileNotFoundError` advising a re-run that would produce the same
    absence. No grid is solved, so there is nothing below the parcels — by construction.
- **`source-analytics list` answers "what can this install run?"**, not only "which
  analyses". `--atlases` lists the registered parcellations with their parcel counts and
  brain coverage, read from source-localization's `registry.yaml` so the listing cannot
  drift from what is selectable. `--plugins` lists installed plugins and names the
  analyses that left core. `--all` prints everything.
- `atlas.atlas_meta(name)` exposes a registry entry's descriptive `meta:` block.

### Documentation

- **The README no longer advertises the vertex analyses.** They were removed from the
  package but left in the catalog tables, the study-config example, the core-concepts
  levels, the run-in-order script and the extras table — twelve modules documented as
  available that fail at `--analysis`. It now has a "Retired: the vertex level" section
  instead, naming the plugin and the version that reproduces published results.
  `tests/test_readme_catalog.py` asserts both directions: every registered analysis is
  documented, and no retired one appears outside the section explaining the retirement.
- The handoff section documents `config_resolved.yaml`, `monte_carlo_report.json`, and
  what a Monte Carlo run does and does not carry.

- **Analysis plugins** (`source_analytics.plugins`). A package adds analyses through the
  `source_analytics.plugins` entry-point group. It provides `ANALYSES`, `METADATA` and
  `ALIASES`, and optionally `register_figures(registry)`. `source-analytics run`/`list`/
  `figure` and `analysis_meta()` pick plugin analyses up. A plugin that fails to import
  is logged and skipped. One that reuses an existing analysis name raises.

### Fixed

- **nibabel is a core dependency.** `viz/__init__` imports `viz.brain_roi`, which
  imports nibabel at module level. Without the `atlas` extra, `import
  source_analytics.core` (and so the CLI) failed, although pyproject said the
  package imports without any extra. The ROI modules' atlas readers need it anyway.
  The `atlas` extra is kept, so existing install commands still work.

### Unchanged

- Kept in core because core modules use them: `spectral.vertex_connectivity`
  (electrode_connectivity's kernels), `viz.glass_brain`, `analyses._network_base`, the
  cluster-permutation statistics, and the `BaseAnalysis` helpers the vertex modules call
  (`_vertex_epoch_config`, `_label_vertex_regions`, cluster-state persistence).
- electrode_signature still compares against a `vertex_signature` table in its own
  paradigm, if the plugin wrote one.

## v0.7.1 — 2026-09-11 (R step failures fail the run; PAC mosaics)

### Behaviour changes (read these before re-running a study)

- **A failed or timed-out R statistics step now fails the run** (exit 1). A run over a
  whole paradigm still finishes its other modules first, then lists the failures. It
  used to log the failure and exit 0: on the FORGE treatment re-run, roi_directed (all
  three source arms) and roi_cross_freq's AAC/PPC tier were killed by a one-hour limit,
  and region tables from the previous code version went on looking current.
- **R statistics steps have no default time limit.** They were hard-coded to 3600 s
  (roi_psd, roi_aperiodic, roi_connectivity, roi_directed, roi_cross_freq,
  vertex_cluster) or 600 s (electrode and evoked modules). Set `r_timeout_sec` in a
  module's config block to impose one. The three vertex modules with their own limit
  lose it too; unlike the rest they still only log a failed step, which is left for
  the vertex split.

### Fixed

- **roi_cross_freq draws its PAC mosaics.** The mosaic call named legacy columns
  (`hedges_g`, `region`, `contrast`, `freq_pair`) that the native hypothesis table
  does not have, so none was ever drawn. It now reads `effect_size` / `spatial` /
  `hypothesis` / `band`, and the figures step draws them; `summary()` only did so
  when figures were requested in the same run.

## v0.7.0 — 2026-09-10 (audit remediation, per-atlas resolution, roi_signature)

A repo audit (2026-09-04) compared the README/CLAUDE.md against the code and
found 24 defects plus a dozen false README claims. All verified and fixed here.

### Behaviour changes (read these before re-running a study)

- **Atlases resolve by name to their own files.** `pipeline.atlas` is looked up in
  source-localization's `registry.yaml`, so allen26 and allen64 no longer pick up
  allen32's labels, mapping and `roi_categories.yaml` from the shared `allen/`
  directory. For allen26 studies this changes every region-level table
  (Frontal-Anterior and Olfactory were silently dropped; Deep Subcortical was built
  from 4 of its 8 parcels) and every ROI mosaic (the six merged parcels drew blank).
  ROI-level results are unchanged, and allen32/antwerp studies resolve to the same
  files as before. An atlas name that cannot be resolved is now an error, not a guess.
- **The R region tier uses the study's categories.** Every ROI R entry point replaced
  the study's (or a profile's) `roi_categories` with the atlas-directory file whenever
  one existed. Python now hands R the effective map and R prefers it
  (`resolve_roi_categories` in `stats_utils.R`); the file is only a fallback for a
  config that carries none.
- **The 10x voxel convention is read from the NIfTI header**, as source-localization
  does, not guessed from the filename. `Atlas_3DRoisLeftRight.Labels.nii` has stored
  true units since source-localization 2026-03-12 but was still shrunk 10x on the
  default-affine path. **No statistic changes**: ROI extraction and cluster/NBS region
  labels use the raw affine, which was always right. The only visible effect is
  cosmetic: the mm axis ranges and slice labels of `plot_brain_roi_mosaic` /
  `plot_brain_roi` when drawn on Antwerp, and no analysis module draws them on Antwerp.
  (`load_vertex_roi_labels`, the other default-affine consumer, has never run: it reads
  the mapping file's top-level keys as label ids and raises on every atlas, and
  `vertex_network` swallows the error and falls back to spatial node labels. Left for
  the vertex split.)
- **`electrode_signature` compares only within its own paradigm**, preferring
  `roi_signature` over `vertex_signature`. It used to take the first
  `vertex_signature_results.csv` anywhere under the results tree, which can be a
  stale table from another run. `signature_source_vs_sensor.csv` gains a
  `source_module` column.
- **Signature fits run single-threaded** (`threadpoolctl`, installed with scikit-learn).
  A run fits a tiny model LOOCV x (1 + n_permutations) times, and a multithreaded BLAS
  spent that time synchronising threads: logistic fits ran 60-90x slower (FORGE
  electrode features: 105-128 s vs 1.4-1.7 s per 21 LOOCV passes, same accuracy).
  Results are unchanged; a signature module that took days now takes about an hour.

- **Vertex `absolute` band power is now a density (dB/Hz)**, `10*log10(integral / bandwidth)`,
  matching the ROI/electrode definition. Previously `vertex_cluster` / `vertex_specparam`
  reported `10*log10(integral)`. Within-band group statistics are unaffected (a per-band
  constant shift); absolute values and their plots move by `10*log10(bandwidth)` per band.
- **Vertex modules now honour the top-level `epoch_sampling:` block and per-analysis
  overrides** (precedence: global → `vertex.epoch_sampling` → analysis block). Previously only
  the `vertex:` block was read. `vertex_cluster` now epoch-samples when the merged config
  enables it (it never did before). `n_bootstrap: 0` = full timeseries on the vertex sampler
  too (it used to fall through to a single random draw).
- **`--jobs`**: an explicit CLI value (including `1`) wins over the YAML `jobs:`; when omitted
  the YAML value is used. `--jobs 0` / `-1` now actually auto-parallelize (they were coerced
  to `1`). `roi_connectivity` and `electrode_connectivity` are parallel-capable too.
- **`--force` now removes previous output** (published `tables/` + `figures/` always; the
  working `data/` when the `process` step runs). It used to only bypass `--strict-output`.
- **`vertex_spatial` is retired in Python as well**: no subjects are loaded and R is not
  called; it writes empty result tables + a note. (R already did this after Python had
  processed every subject.)
- **`roi_connectivity` reads a `metrics:` list** from its config block (like
  `vertex_connectivity`). Unknown names error.
- **`roi_directed` hypothesis tables are renamed** to the canonical prefix
  (`roi_directed_{global,directed_edges,region}_hypotheses.csv`, `roi_directed_omnibus_lmm.csv`,
  `roi_directed_global_bar.png`) and cover DTF as well as TE; DTF-only runs no longer skip R.
- **`fcd_comparison` finds its two primaries across paradigm dirs** (they normally live under
  `resting` and `vertex`); `sensor_dir` / `source_dir` overrides are accepted.
- Deprecated analysis names print/check the **canonical** output directory.

### Added

- **`roi_signature`**: ROI-level neural signature (decoding on per-parcel relative band
  power), the source-side counterpart of `electrode_signature` with the identical
  feature estimator. It needs no vertex estimate, so it runs on any ROI output,
  including Monte Carlo operators. `sensor_paradigm:` compares it against an
  `electrode_signature` run in another paradigm.
- **`resolve_atlas` / `AtlasSpec`**, and `atlas_files:` in the study config for atlases
  that are not registered. Also `header_is_inflated` and `registered_atlases`.

- **`<module>_subnetwork_edges.csv`** next to `roi_nbs_hypotheses.csv` (ROI edge modules):
  one row per supra-threshold edge of every NBS component (`hypothesis, band, dv,
  component_id, component_p, significant, node_i, node_j, roi_i, roi_j, stat`). The
  component rows only carry counts; this sidecar is the edge-level membership behind them,
  and is what `source-lightbox` now draws its connectivity circos from (the retired
  `roi_connectivity_posthoc_region_pair.csv` used to play that role). Vertex modules, whose
  nodes have no names, do not write it.
- `plot_significance_circos(sig_label=...)` names what the opaque edges are in the axis
  title (default unchanged: "region pairs p < 0.05 uncorrected").

### Fixed

- Evoked R scripts (`roi_evoked`, `electrode_evoked`) looped `config$contrasts`, which is NULL
  under `design:`/`hypotheses:`, so their LMM/post-hoc tables came out empty. They now derive
  contrasts from the design spec like `roi_psd_analysis.R`.
- `vertex_evoked` joins the hypothesis contract: `--hypothesis` is accepted and
  `vertex_evoked_hypotheses.csv` is written via the permutation adapter; `list` shows an
  "Evoked Response (Vertex Level)" heading.
- AAC / PPC from `roi_cross_freq` now get hypothesis statistics
  (`R/roi_cross_freq_edges_analysis.R`: `roi_cross_freq_{aac,ppc}_{global,directed_edges,region}_hypotheses.csv`);
  the old log claimed they ran "via the gating path".
- `R/roi_connectivity_analysis.R` no longer requires coherence columns; it adapts to the
  metric columns present (`--metric aec` alone works).
- `aggregate_to_regions()` keeps `delta_ref`, so region-level hypotheses work for that DV.
- The package imports without `mne` (lazy TFR import with a clear ImportError); `matplotlib`
  is a declared core dependency; extras are documented.
- R scripts are packaged into wheels/sdists (`share/source-analytics/R`); `find_r_script_dir()`
  checks that location and honours `SOURCE_ANALYTICS_R_DIR`.
- `init` writes a config that parses as-is: `design:`/`hypotheses:` (omnibus + pairwise
  contrasts), canonical bands, one `paradigms:` block, both discovery layouts; `--output -`
  streams YAML to stdout. It no longer emits the legacy `contrasts:` form.
- R-timeout log messages now report the real timeout (they said 600 s for 3600 s runs).
- `ANALYSIS_METADATA` `about` text: aperiodic default window is 12–45 Hz (not 2–50); PSD
  `absolute` is described as dB/Hz density; `electrode_comparison` / `fcd_comparison` carry
  `supplements` + `requires`.
- Helper-script `source()` calls in the R modules are hard failures again (were silently
  swallowed by `tryCatch`).
- Removed the orphaned `R/network_analysis.R` and the dead lookups for non-existent
  `roi_network_analysis.R` / `vertex_network_analysis.R`; removed the stale
  `run_connectivity_network.sh`; added `scripts/run_study.sh` (dependency-ordered recipe).

### Docs

- README synced to the code: `init` behaviour, figures off by default, real analytics/results
  trees (paradigm + profile segments), install extras, R package list (`ggsignif`, `optparse`;
  `stringr` dropped), `vertex_signature` naming, `fcd_comparison` / `electrode_signature` in
  the catalog, `electrode_comparison` needing `roi_psd`, `--jobs` / `--profile` /
  `--paradigm` semantics, no signed-STC fallback, no `dB` column, referenced-group subject
  filtering, `circos_metrics` passthrough, epoch-sampling defaults.
- CLAUDE.md rewritten (it described the original PSD-only package).

## v0.6.0 — 2026-08

- `fcd_comparison`: source-vs-sensor functional-connectivity-density comparison module.
- Evoked build-out: ERP amplitude/latency measures, induced power, debiased ITC, cycle ramps and
  tiled extraction, wired into all three evoked modules; declared hypotheses for `roi_evoked` /
  `electrode_evoked` with the measure as the FDR facet.
- `vertex_specparam`: two-fit peak detection, fit-window diagnostic, persisted `offset_centered`.
- Aperiodic default fit window 12–45 Hz (cited in `docs/methods/APERIODIC_FIT_WINDOW.md`);
  `vertex_specparam` no longer fits through the line-noise notch.
- `electrode_signature` module; `vertex_mvpa` renamed to `vertex_signature` (multi-model neural
  signature, true AUC, valid permutation p, balanced accuracy).
- `delta_ref` (delta-referenced power) DV for `roi_psd` / `electrode_psd` under a profile.
- `--profile` runs via `StudyConfig.for_profile()` writing to `analytics/<profile>/` and
  `results/<profile>/`; profile-narrowed hypotheses forwarded to R.
- `--jobs` parallel per-subject processing for the vertex modules, `roi_connectivity` and
  `electrode_connectivity`; precomputed-connectivity cache for `vertex_graph`.
- Fully-qualified `fdr_family` (member-set identity); canonical low→high band order everywhere.
- ROI PSD `absolute` switched to power density (dB/Hz) with a restricted relative-power range.
- Figures: module figure dir cleared before regeneration; figures regenerable from persisted
  data; effect-size mosaics; anatomical-coverage labels for significant clusters; NBS
  subnetwork figures; circos polish.
- NBS significant-edge mask is now filled (it was allocated and never written).
- Packaging: `specparam` floor made resolvable (`>=2.0.0rc6`); version single-sourced from git.

## v0.5.0 — 2026-06

- Declarative hypothesis layer: `design:` / `hypotheses:` (kinds `omnibus`, `contrast`,
  `regression`, `equivalence`) with declarative FDR family scope and method; emmeans (R)
  tabular adapter, Python permutation (map + cluster) adapter, edge/NBS adapter and
  directed-edge adapter; `--hypothesis NAME` selection. Auto-gating retired.
- `config.contrasts` derived from the design spec (stored bridge removed); a legacy
  `contrasts:` block is lifted into the spec.
- Module renames: `roi_pac` → `roi_cross_freq` (PAC + AAC + PPC), `roi_transfer_entropy` →
  `roi_directed` (TE + DTF); connectivity network split into `*_graph` + `*_nbs`.
- New modules: `vertex_cross_freq`, `vertex_directed` (ridge-MVAR DTF), `vertex_evoked`,
  `electrode_connectivity` (source-vs-sensor FC comparator).
- New kernels: wPLI, dPLI, AAC, n:m PPC with surrogate significance, Hipp-2012 AEC
  (vectorized), directed-aware FCD.
- Per-sub-output selection: `--metric` / `--band` / `--select`.
- `vertex_spatial` GLS statistics retired (R side).
- `ANALYSIS_METADATA` domains + `supplements`; MIT license; README rewritten around the
  source-localization handoff.

## v0.4.0 — 2026-04-25

### Compatibility

- Bump for `source-localization` v0.2.0 Allen32 ROI rename. Four composite ROI labels were renamed upstream for nomenclature accuracy:

| Identifier (v0.2.0) | Legacy alias | Reason |
|---|---|---|
| `Frontal_Anterior_{L,R}` | `Prefrontal_mPFC_{L,R}` | Composite includes ORB and FRP areas, which are lateral / ventral, not medial — the "mPFC" qualifier was misleading. |
| `Basal_Ganglia_{L,R}` | `Striatum_{L,R}` | Composite includes pallidum (globus pallidus), which is anatomically distinct from striatum. |
| `Amygdalar_Complex_{L,R}` | `Amygdala_{L,R}` | Composite includes claustrum and endopiriform nucleus, which are adjacent to but distinct from amygdala. |
| `Brainstem_Tectum_{L,R}` | `Brainstem_{L,R}` | Composite includes superior and inferior colliculi (dorsal-midbrain tectum), not just brainstem proper. |

10-region category `Prefrontal` → `Frontal-Anterior`. Region membership and label IDs (1–32) are unchanged — these are nomenclature clarifications only and have no effect on numerical results.

### No code changes

`source-analytics` consumes ROI labels dynamically from upstream YAML/JSON; no string-literal references to the renamed labels exist in this codebase. This bump documents the compatibility cut so downstream pinning has a clear boundary. Pre-v0.2.0 derivatives (e.g., the FORGE `ms1-v6-frozen` Zenodo deposit) can be read transparently via the `deprecated_aliases` block added in `source-localization` v0.2.0 / `roi_categories.yaml`.

## v0.3.0 — earlier

(no changelog entries before v0.4.0)
