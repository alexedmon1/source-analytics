"""BaseAnalysis: abstract base class for all analysis modules."""

from __future__ import annotations

import logging
import subprocess
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from pathlib import Path

from .. import viz_ticks
from ..config import StudyConfig
from ..io.discovery import SubjectInfo
from ..io.run_manifest import COHORT_FIELDS

logger = logging.getLogger(__name__)
viz_ticks.install()  # no colour bar's numbers overlap, in any module's figures


class RStepFailed(RuntimeError):
    """An R statistics step failed or timed out, so its tables were not (re)written.

    Raised rather than logged: a failed or timed-out R step used to leave the run
    exiting 0, so a batch reported success over tables that were never rewritten.
    """

VALID_STEPS = {"setup", "process", "aggregate", "statistics", "figures", "summary"}
DEFAULT_RUN_STEPS = VALID_STEPS - {"figures"}


def find_r_script_dir() -> Path:
    """Locate the R/ scripts directory.

    Checked in order: ``SOURCE_ANALYTICS_R_DIR`` (env override), the repo
    checkout (``R/`` beside ``src/``, the editable-install case), the wheel's
    data files (``<sys.prefix>/share/source-analytics/R``, see
    ``[tool.setuptools.data-files]`` in pyproject.toml), then ``./R``.
    """
    import os
    import sys

    env = os.environ.get("SOURCE_ANALYTICS_R_DIR")
    candidates: list[Path] = [Path(env)] if env else []
    pkg_root = Path(__file__).resolve().parent.parent.parent.parent  # src/../..
    candidates += [
        pkg_root / "R",
        Path(sys.prefix) / "share" / "source-analytics" / "R",
        Path(__file__).parent.parent.parent / "R",
        Path.cwd() / "R",
    ]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(
        "Cannot find the R/ scripts directory. Looked in: "
        + ", ".join(str(c) for c in candidates)
        + ". Set SOURCE_ANALYTICS_R_DIR to point at it."
    )


class BaseAnalysis(ABC):
    """Abstract base for analysis modules.

    Lifecycle: setup → process_subject (per subject) → aggregate → statistics → figures → summary
    """

    name: str = "base"

    # Sub-output dimensions this analysis can filter via ``--select`` (and the
    # ``--metric`` / ``--band`` shorthands). Maps dimension name -> short label
    # used in ``--list`` / help. Empty = the whole module is the unit (no
    # per-output selection). Declaring a dim is a promise that ``setup`` (or
    # earlier) routes the corresponding configured list through ``self._select``.
    SELECTABLE: dict[str, str] = {}

    # How this module's hypothesis tables are described by the results
    # specification (Lumière; see results_spec.py). None = not described yet.
    RESULTS_SPEC = None

    def results_spec(self):
        """The results specification for this run: ``RESULTS_SPEC`` unless a module
        fills it in from its config (results_spec.write calls this)."""
        return self.RESULTS_SPEC

    def __init__(self, config: StudyConfig, output_dir: Path):
        self.config = config
        self.output_dir = output_dir
        self._generate_figures = True
        # Active sub-output selection (dim -> normalized allowed values), set by
        # run(select=...). Empty = run every configured sub-output. See _select.
        self._selection: dict[str, frozenset[str]] = {}
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "data").mkdir(exist_ok=True)
        # figures and tables go under results_dir
        self.fig_dir.mkdir(parents=True, exist_ok=True)
        self.tbl_dir.mkdir(parents=True, exist_ok=True)

        # Resolve the study's atlas to its OWN file set (labels, mapping,
        # categories, anatomy). The attribute keeps its old name so every
        # ``atlas_dir=self._atlas_dir`` call site passes the spec straight
        # through: the atlas functions accept a spec wherever they took a dir.
        from ..atlas.atlas_utils import AtlasSpec, resolve_atlas

        try:
            self._atlas_dir: AtlasSpec | None = resolve_atlas(
                config.raw.get("atlas_dir"),
                atlas_name=config.raw.get("pipeline", {}).get("atlas"),
                files=config.raw.get("atlas_files"),
            )
        except FileNotFoundError:
            self._atlas_dir = None

        # Epoch sampling config (applies to both ROI and vertex analyses)
        # Per-analysis override: analyses can set epoch_sampling in their
        # paradigm config block to override the global settings.
        analysis_cfg = config.raw.get(self.name, {})
        analysis_epoch = analysis_cfg.get("epoch_sampling", {})
        global_epoch = config.raw.get("epoch_sampling", {})
        epoch_cfg = {**global_epoch, **analysis_epoch}
        self._epoch_equalize: bool = epoch_cfg.get("enabled", False)
        self._epoch_duration_sec: float = epoch_cfg.get("epoch_duration_sec", 2.0)
        self._epoch_n_epochs: int = epoch_cfg.get("n_epochs", 80)
        self._epoch_seed: int | None = epoch_cfg.get("seed", None)
        self._epoch_n_bootstrap: int = epoch_cfg.get("n_bootstrap", 1)

    @property
    def fig_dir(self) -> Path:
        """Directory for figures (under results_dir)."""
        paradigm = self.config.paradigm_name or ""
        return self.config.results_dir / "figures" / paradigm / self.name

    @property
    def tbl_dir(self) -> Path:
        """Directory for tables (under results_dir)."""
        paradigm = self.config.paradigm_name or ""
        return self.config.results_dir / "tables" / paradigm / self.name

    def _clear_fig_dir(self) -> None:
        """Remove image files from this module's figure dir before regenerating.

        Figures are a full regeneration from persisted data, so lingering images
        from a previous run (e.g. renamed/gated-out figures) must not survive —
        otherwise stale, misleading plots pile up alongside the current set.
        """
        if not self.fig_dir.exists():
            return
        n = 0
        for p in self.fig_dir.iterdir():
            if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".svg", ".pdf"}:
                try:
                    p.unlink()
                    n += 1
                except OSError as e:  # noqa: PERF203
                    logger.warning("Could not remove stale figure %s: %s", p.name, e)
        from ..figure_record import clear_records

        clear_records(self.fig_dir)  # what the old images showed goes with them
        if n:
            logger.info("Cleared %d stale figure(s) from %s", n, self.fig_dir.name)

    def _equalize_roi_timeseries(
        self, roi_ts: dict[str, "np.ndarray"], sfreq: float,
    ) -> list[dict[str, "np.ndarray"]]:
        """Apply epoch equalization to ROI timeseries if configured.

        Randomly samples ``n_epochs`` non-overlapping windows per
        bootstrap draw.  Returns a list of dicts (one per draw).
        Analyses should compute their metric on each draw independently,
        then average across draws.

        No-op if ``epoch_sampling.enabled`` is False in config, in
        which case a single-element list containing the original
        timeseries is returned.
        """
        if not self._epoch_equalize:
            return [roi_ts]

        from ..spectral.epoch_sampler import sample_roi_epochs

        return sample_roi_epochs(
            roi_ts, sfreq,
            epoch_duration_sec=self._epoch_duration_sec,
            n_epochs=self._epoch_n_epochs,
            seed=self._epoch_seed,
            n_bootstrap=self._epoch_n_bootstrap,
        )

    @staticmethod
    def _select_norm(value: str) -> str:
        """Normalize a metric/band token for selection matching.

        Lowercases and collapses spaces/hyphens to underscores so that
        ``--band "Low Gamma"``, ``low-gamma`` and ``low_gamma`` all match the
        same configured band, and metric names are case-insensitive.
        """
        return str(value).strip().lower().replace(" ", "_").replace("-", "_")

    def _select(self, dim: str, available: "list") -> "list":
        """Filter a module's configured sub-outputs by an active ``--select``.

        ``available`` is the list the module would otherwise process for this
        dimension (e.g. its configured connectivity metrics, or its bands). If
        the user requested ``--select {dim}=...`` (or ``--metric``/``--band``),
        only the requested members are kept — matched via :meth:`_select_norm`,
        order preserved from ``available``. With no active selection for ``dim``
        the list is returned unchanged, so the default behaviour (run all) is
        untouched. Raises ``ValueError`` if a selection is active but matches
        nothing (a typo'd request should fail loudly, not silently run zero
        work). Requested-but-absent members are warned and ignored.
        """
        wanted = self._selection.get(dim)
        if not wanted:
            return list(available)
        norm_map = {self._select_norm(a): a for a in available}
        keep = [a for a in available if self._select_norm(a) in wanted]
        unknown = set(wanted) - set(norm_map)
        if unknown:
            logger.warning(
                "%s: --select %s requested %s not in available set %s; ignoring",
                self.name, dim, sorted(unknown), sorted(norm_map),
            )
        if not keep:
            raise ValueError(
                f"{self.name}: --select {dim}={sorted(wanted)} matched none of "
                f"the available {dim}(s) {sorted(norm_map)}"
            )
        logger.info("%s: --select %s -> %s", self.name, dim, keep)
        return keep

    def _selected_bands(self) -> dict:
        """``config.bands`` filtered by an active ``--select band=...``.

        Convenience for the many modules that iterate frequency bands: use
        ``self._selected_bands().items()`` in place of ``self.config.bands``.
        Returns all bands when no band selection is active. Cached per run so
        repeated per-subject calls don't re-log the active filter.
        """
        cache = getattr(self, "_bands_cache", None)
        if cache is None:
            names = self._select("band", list(self.config.bands.keys()))
            cache = {n: self.config.bands[n] for n in names}
            self._bands_cache = cache
        return cache

    def _pairwise_contrasts(self) -> list:
        """Pairwise contrast records derived from the declared hypotheses.

        The per-vertex / per-edge map modules iterate these to drive their
        two-sample cluster / NBS tests directly from ``design:``/``hypotheses:``,
        instead of the legacy ``config.contrasts`` bridge. Each record exposes
        ``.name`` / ``.group_a`` / ``.group_b`` / ``.label`` / ``.role`` — a drop-in
        for the old ``config.contrasts`` iteration. Returns the same pairwise
        contrast/equivalence set the bridge produced (omnibus/regression/multi-
        group hypotheses have no two-sample analogue and are handled only by the
        hypothesis layer's cluster table).
        """
        from ..config import _contrasts_from_design_spec
        spec = self.config.design_spec
        return _contrasts_from_design_spec(spec) if spec is not None else []

    # ---- Figure-state persistence (regenerable figures) ------------------
    # Standard: figures() must be regenerable from persisted data via
    # `--steps figures` alone — never dependent on in-memory state from an
    # earlier step in the same process. Map/cluster modules use these to
    # persist their cluster-test results in statistics() and reload them in
    # figures(); the good model is vertex_cluster.

    def _save_cluster_state(self, **extra) -> None:
        """Pickle this module's cluster-test results + coords so figures() can
        regenerate without re-running statistics. Writes data/<name>_results.pkl."""
        import pickle
        path = self.output_dir / "data" / f"{self.name}_results.pkl"
        state = {
            "cluster_results": getattr(self, "_cluster_results", {}),
            "source_coords": getattr(self, "_source_coords", None),
            **extra,
        }
        with open(path, "wb") as f:
            pickle.dump(state, f)
        logger.info("Saved %s", path.name)

    def _load_cluster_state(self) -> bool:
        """Reload cluster-test results from data/<name>_results.pkl (for
        `--steps figures`). Returns True if loaded."""
        import pickle
        path = self.output_dir / "data" / f"{self.name}_results.pkl"
        if not path.exists():
            logger.warning("No saved figure state at %s", path)
            return False
        with open(path, "rb") as f:
            saved = pickle.load(f)
        self._cluster_results = saved.get("cluster_results", {})
        if saved.get("source_coords") is not None:
            self._source_coords = saved["source_coords"]
        logger.info("Loaded %s figure state from %s", self.name, path.name)
        return True

    @abstractmethod
    def setup(self) -> None:
        """Initialize analysis-specific data structures."""
        ...

    def process_subject(self, subject: SubjectInfo) -> None:
        """Process a single subject's data. Called once per subject (serial path).

        Default implementation = compute the per-subject payload then merge it,
        so a module that implements the parallel-friendly
        :meth:`_compute_subject` / :meth:`_merge_subject` pair gets the serial
        path for free. Legacy modules override this directly instead.
        """
        payload = self._compute_subject(subject)
        if payload is not None:
            self._merge_subject(payload)

    # ---- Parallel-friendly per-subject contract (opt-in) ------------------ #
    # A module becomes ``--jobs`` parallel-capable by implementing BOTH of these:
    #   _compute_subject: pure, loads the subject's data and RETURNS a picklable
    #                     payload; MUST NOT mutate self (runs in a worker process).
    #   _merge_subject:   stores a payload into self's accumulators (runs in the
    #                     parent, serially — order-independent).
    def _compute_subject(self, subject: SubjectInfo):
        """Pure per-subject compute → picklable payload (or None). Override to
        enable ``--jobs`` parallelism."""
        raise NotImplementedError(
            f"{self.name} does not implement _compute_subject; it must either "
            "override process_subject (serial) or provide _compute_subject/_merge_subject."
        )

    def _merge_subject(self, payload) -> None:
        """Merge a payload from :meth:`_compute_subject` into self."""
        raise NotImplementedError

    def _parallel_capable(self) -> bool:
        """True when this module overrides the parallel per-subject compute."""
        return type(self)._compute_subject is not BaseAnalysis._compute_subject

    def _resolve_jobs(self, jobs: int | None) -> int:
        """Effective worker count.

        An explicit CLI ``--jobs N`` (any integer, including ``1``) wins. When
        the CLI gave nothing (``None``), ``jobs:`` in the study config is used,
        else serial. ``0``/``-1`` from either source mean "all but one core".
        """
        import os

        n = jobs
        if n is None:
            cfg_n = self.config.raw.get("jobs")
            n = int(cfg_n) if cfg_n is not None else 1
        n = int(n)
        if n <= 0:  # -1 / 0 → auto: leave one core free
            n = max(1, (os.cpu_count() or 1) - 1)
        return max(1, n)

    def _exclude_events(self) -> tuple[str, ...]:
        """Event-name patterns whose epochs the electrode modules drop on load.

        ``electrode.exclude_events`` (fnmatch patterns, e.g. ``["dummy*"]``) for
        every electrode module that reads EEGLAB files; this analysis's own
        section (``<analysis>: {exclude_events: [...]}``) wins when it has the
        key, so ``[]`` there turns it off for one module. Default: none.
        See ``io.electrode_loader`` for what an epoch's name is.
        """
        from ..io.electrode_loader import normalize_patterns

        own = self.config.raw.get(self.name) or {}
        if isinstance(own, dict) and "exclude_events" in own:
            return normalize_patterns(own.get("exclude_events"))
        return normalize_patterns((self.config.electrode or {}).get("exclude_events"))

    def _vertex_epoch_config(self) -> dict | None:
        """Merged epoch-sampling config for the vertex modules, or None if disabled.

        Precedence (lowest → highest): top-level ``epoch_sampling:`` → the
        ``vertex:`` block's ``epoch_sampling:`` → this analysis's own
        ``epoch_sampling:`` (under ``paradigms.<p>.analyses.<name>``). The ROI
        and electrode modules already merge global + per-analysis in
        ``__init__``; the vertex modules used to read only the ``vertex:``
        block, so the documented global default never reached them.
        """
        raw = self.config.raw or {}
        global_cfg = raw.get("epoch_sampling") or {}
        vertex_cfg = (self.config.vertex or {}).get("epoch_sampling") or {}
        analysis_cfg = (raw.get(self.name) or {}).get("epoch_sampling") or {}
        merged = {**global_cfg, **vertex_cfg, **analysis_cfg}
        if not merged.get("enabled", False):
            return None
        return merged

    def _process_subjects_parallel(self, subjects: list[SubjectInfo], n_jobs: int) -> None:
        """Compute per-subject payloads in worker processes, merge in the parent.

        Each worker runs :meth:`_compute_subject` (pure; self-loads the subject's
        data) and returns a picklable payload; the parent merges serially, so the
        result is identical to the serial path regardless of worker count/order.
        """
        from joblib import Parallel, delayed, parallel_config

        threads = _threads_per_worker(n_jobs)
        logger.info("Step 2/6: Processing %d subjects (%d parallel workers, %d library threads each)",
                    len(subjects), n_jobs, threads)
        # Each worker's BLAS/OpenMP threads are capped so workers x threads stays within the
        # cores. joblib's loky backend does this by default; it is set here so the cap does
        # not depend on that default or on an outer parallel_config.
        with parallel_config(backend="loky", inner_max_num_threads=threads):
            results = Parallel(n_jobs=n_jobs)(
                delayed(_compute_subject_worker)(self, s) for s in subjects
            )
        merged = 0
        for subject, payload in zip(subjects, results):
            if payload is None:
                continue
            try:
                self._merge_subject(payload)
                merged += 1
            except Exception as e:  # noqa: BLE001
                logger.error("  Failed to merge %s: %s", subject.subject_id, e)
        logger.info("  Merged %d/%d subjects", merged, len(subjects))
        self._check_not_all_failed(len(subjects) - merged, len(subjects))

    @staticmethod
    def _needs_induced(measures: list[dict]) -> bool:
        """Whether any measure asks for induced power.

        Induced doubles the TFR cost — it is a second full pass over the trials
        with the phase-locked average removed — so it is computed only on
        demand rather than alongside evoked power for every run.

        Lives on the base class because every evoked module has to answer the
        question identically; two copies would be two chances to disagree about
        what a config means.
        """
        return any(m.get("type") in ("induced", "induced_stp") for m in measures)

    @staticmethod
    def _check_not_all_failed(failed: int, total: int) -> None:
        """Raise when no subject survived processing.

        A per-subject exception is caught and logged so one bad recording does
        not sink a run. But when *every* subject raises, the cause is the code
        or the config, not the data — and the run would otherwise aggregate
        nothing, log a warning, and exit 0, which reads as success. A missing
        method on the analysis class did exactly that across 26 subjects.
        """
        if total and failed == total:
            raise RuntimeError(
                f"All {total} subjects failed to process — see the errors above. "
                "This is a code or configuration fault, not bad data."
            )

    @abstractmethod
    def aggregate(self) -> None:
        """Aggregate subject-level results into group-level summaries."""
        ...

    @abstractmethod
    def statistics(self) -> None:
        """Run statistical tests on aggregated data."""
        ...

    @abstractmethod
    def figures(self) -> None:
        """Generate publication-quality figures."""
        ...

    @abstractmethod
    def summary(self) -> None:
        """Write markdown summary report."""
        ...

    def _call_r_figures_only(self, r_script_name: str, data_csv: str) -> bool:
        """Call an R analysis script with --figures-only to regenerate figures.

        Parameters
        ----------
        r_script_name : str
            Name of the R script (e.g. "psd_analysis.R").
        data_csv : str
            Name of the required data CSV (e.g. "band_power.csv").
            Used to verify that data exists before calling R.

        Returns
        -------
        bool
            True if the R script ran successfully.
        """
        data_dir = self.output_dir / "data"
        if not (data_dir / data_csv).exists():
            logger.warning(
                "%s not found — skipping R figure regeneration", data_csv,
            )
            return False

        try:
            r_dir = find_r_script_dir()
        except FileNotFoundError as e:
            logger.error(str(e))
            return False

        r_script = r_dir / r_script_name
        if not r_script.exists():
            logger.error("R script not found: %s", r_script)
            return False

        # (Re)write the study config YAML the R side reads. ALWAYS refresh it from
        # the current config — the config can change between runs (e.g. a new
        # top-level `dvs`/`delta_reference`), and a stale cached copy would silently
        # feed R the old config (delta_ref never computed, etc.). sfreq is carried
        # over from a prior write when this run has no process step (figures-only).
        import yaml
        config_path = data_dir / "study_config.yaml"
        config_data = self._r_config_data()
        sfreq = getattr(self, "_sfreq", None)
        if sfreq is None and config_path.exists():
            try:
                sfreq = (yaml.safe_load(config_path.read_text()) or {}).get("sfreq")
            except Exception:
                sfreq = None
        if sfreq is not None:
            config_data["sfreq"] = sfreq
        with open(config_path, "w") as f:
            yaml.dump(config_data, f, default_flow_style=False)

        cmd = [
            "Rscript", str(r_script),
            "--data-dir", str(data_dir),
            "--config", str(config_path),
            "--output-dir", str(self.output_dir),
            "--fig-dir", str(self.fig_dir),
            "--tbl-dir", str(self.tbl_dir),
            "--figures-only",
        ]
        cmd.extend(self._r_roi_categories_flags())

        logger.info("Calling R (figures-only): %s", " ".join(cmd))
        try:
            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=300,
            )
            if result.stderr:
                for line in result.stderr.strip().split("\n"):
                    if line.strip():
                        logger.info("[R] %s", line)
            if result.returncode != 0:
                logger.error(
                    "R figures-only failed (exit %d)", result.returncode,
                )
                return False
            return True
        except FileNotFoundError:
            logger.error("Rscript not found — install R for figure generation")
            return False
        except subprocess.TimeoutExpired:
            logger.error("R figures-only timed out after 300s")
            return False

    @property
    def _r_timeout(self) -> float | None:
        """Wall-clock limit for this module's R statistics step, in seconds, or None.

        Set per module with ``r_timeout_sec`` in its config block. There is no
        default: these steps are long -- roi_directed's directed-edge tier runs past
        an hour on 26 parcels -- and a limit that silently kills them is worse than
        waiting for them.
        """
        value = self.config.raw.get(self.name, {}).get("r_timeout_sec")
        return float(value) if value else None

    def _r_step_failed(self, msg: str, *args) -> None:
        """Log an R statistics-step failure and raise :class:`RStepFailed`."""
        text = msg % args if args else msg
        logger.error(text)
        raise RStepFailed(f"{self.name}: {text}")

    def _r_roi_categories_flags(self) -> list[str]:
        """``['--roi-categories', path]`` for the resolved atlas's own category file.

        Only a fallback for R: ``_r_config_data`` already hands R the effective
        categories, and the R side prefers them (``resolve_roi_categories``).
        """
        spec = self._atlas_dir
        if spec is not None and spec.roi_categories is not None and spec.roi_categories.exists():
            return ["--roi-categories", str(spec.roi_categories)]
        return []

    def _r_config_data(self) -> dict:
        """The config the R side reads (``study_config.yaml``).

        ``raw`` plus the EFFECTIVE ``roi_categories``: the study's own map, a
        profile's narrowing of it, or the atlas default. ``raw`` carries neither of
        the last two, and R used to fill the gap from the category file in the
        atlas *directory* -- in ``allen/``, allen32's -- so allen26 studies lost two
        categories and built Deep Subcortical from 4 of its 8 parcels.
        """
        data = dict(self.config.raw)
        if self.config.roi_categories:
            data["roi_categories"] = {
                cat: list(rois) for cat, rois in self.config.roi_categories.items()}
        return data

    def _r_no_figures_flags(self) -> list[str]:
        """Return ['--no-figures'] if figure generation is disabled, else []."""
        if not self._generate_figures:
            return ["--no-figures"]
        return []

    def _r_hypothesis_flag(self) -> list[str]:
        """``--hypothesis NAME[,NAME]`` for R modules, honoring a profile.

        ``for_profile()`` narrows ``design_spec.hypotheses`` (``include_hypotheses``),
        but R-delegated modules serialize the *raw* config and re-parse every
        hypothesis — so a narrowed profile must forward its hypothesis names
        explicitly or R silently runs all of them. Intersect with any user
        ``--hypothesis`` selection. Returns ``[]`` for the default profile with no
        selection, so a non-profile run stays byte-identical (no flag passed).
        """
        selection = self._selection.get("hypothesis")  # frozenset[str] | None
        profile_names: list[str] | None = None
        if getattr(self.config, "profile_name", None) is not None and self.config.design_spec:
            profile_names = [h.name for h in self.config.design_spec.hypotheses]
        if selection and profile_names is not None:
            names = [n for n in profile_names if n in selection]
        elif selection:
            names = sorted(selection)
        elif profile_names is not None:
            names = profile_names
        else:
            names = None
        return ["--hypothesis", ",".join(names)] if names else []

    # ---- Anatomical labeling of vertex clusters --------------------------- #
    def _label_vertex_regions(self, coords_mm) -> list[str | None]:
        """One atlas-ROI name per vertex, for describing where clusters sit.

        Returns an all-``None`` list when no atlas or no coords are available, so
        callers can add a (blank) ``region`` column unconditionally.
        """
        import numpy as np

        n = 0 if coords_mm is None else len(coords_mm)
        if self._atlas_dir is None or n == 0:
            return [None] * n
        try:
            from ..atlas.atlas_utils import label_vertices_to_rois
            return label_vertices_to_rois(np.asarray(coords_mm, dtype=float), self._atlas_dir)
        except Exception as e:  # noqa: BLE001 — labeling is descriptive, never fatal
            logger.warning("Vertex ROI labeling failed (%s); regions omitted", e)
            return [None] * n

    @staticmethod
    def _cluster_region(vertex_rois: list[str | None], mask) -> str:
        """Anatomical-coverage string ('ROI x%, … (+N ROIs ≤5%)') for the cluster
        selected by ``mask`` (a boolean array over vertices)."""
        import numpy as np
        from ..atlas.atlas_utils import format_region_coverage

        idx = np.where(mask)[0]
        labels = [vertex_rois[i] for i in idx if i < len(vertex_rois)]
        return format_region_coverage(labels)

    def _record_run(self, subjects, manifests, steps) -> dict | None:
        """Write this run's provenance record, unless it computed no tables.

        The record describes the tables, so a run that wrote none (``--steps figures``)
        keeps the record of the run that did: replacing it would say the tables came from
        this run's code, and would drop what the results specification added to it.
        """
        existing = Path(self.tbl_dir) / "provenance.json"
        if not set(steps) & {"statistics", "summary"} and existing.exists():
            logger.info("No tables computed: keeping %s from the run that wrote them", existing.name)
            return None
        return self._write_provenance(subjects, manifests, steps)

    def _write_provenance(self, subjects, manifests, steps) -> dict | None:
        """Record what produced this analysis's tables, beside the tables.

        A stats CSV cannot say which source-analytics computed it or how the
        recordings were localized, and those decide the numbers. `provenance.json`
        answers both next to the output, rather than requiring the reader to find
        the study config, the localization tree and the installed versions.
        """
        from ..provenance import build_provenance, write_provenance

        try:
            record = build_provenance(
                analysis=self.name,
                paradigm=self.config.paradigm_name,
                profile=self.config.profile_name,
                study_config=getattr(self.config, "name", None),
                subjects=subjects,
                manifests=manifests,
                steps=steps,
            )
        except Exception as exc:  # noqa: BLE001 - never fail a finished run
            logger.warning("Could not assemble provenance for %s: %s", self.name, exc)
            return None
        try:
            record.update(self._provenance_extra())
        except Exception as exc:  # noqa: BLE001 - never fail a finished run
            logger.warning("Could not add %s's own provenance fields: %s", self.name, exc)
        path = write_provenance(self.tbl_dir, record)
        if path is not None:
            logger.info("Provenance: %s", path)
        return record

    #: What subjects must share to be pooled (``io.run_manifest.COHORT_FIELDS``, also behind
    #: ``RunManifest.signature``).
    _COHORT_FIELDS = COHORT_FIELDS

    def _check_cohort_homogeneous(self, subjects: list[SubjectInfo]) -> dict:
        """Refuse to pool subjects that were localized differently.

        Returns the manifests it read, keyed by subject id, so the provenance
        record does not re-read them.

        Every number this package produces is conditioned on the forward model
        and the inverse that made the parcel series. Averaging a fixed-grid
        subject with a Monte Carlo one, or two different atlases, is a group
        statistic over two different measurements. It is silent otherwise: the
        arrays have the same shape and the parcel names line up.

        Subjects whose run predates ``config_resolved.yaml`` carry no manifest
        and are skipped rather than guessed at.
        """
        from ..io.run_manifest import read_run_manifest

        manifests = {}
        for subject in subjects:
            m = read_run_manifest(subject.data_dir)
            if m is not None:
                manifests[subject.subject_id] = m
        if len(manifests) < 2:
            self._log_monte_carlo_caveats(manifests)
            return manifests

        disagreements = []
        for attr, label in self._COHORT_FIELDS:
            values = {}
            for sid, m in manifests.items():
                values.setdefault(getattr(m, attr), []).append(sid)
            if len(values) > 1:
                shown = "; ".join(
                    f"{v!r}: {', '.join(sorted(sids)[:3])}"
                    + (f" (+{len(sids) - 3} more)" if len(sids) > 3 else "")
                    for v, sids in sorted(values.items(), key=lambda kv: str(kv[0]))
                )
                disagreements.append(f"  {label} — {shown}")

        if disagreements:
            raise ValueError(
                f"{self.name}: the subjects in this cohort were not localized the "
                f"same way, so pooling them would average different measurements:\n"
                + "\n".join(disagreements)
                + "\n\nRe-localize the odd ones out, or split them into separate "
                "studies. Each run records what built it in "
                "data/config_resolved.yaml and its step records "
                "(step5_inverse_standardisation.json, step6_mc_directions.json); a "
                "setting a run's record leaves out is read as the only value its "
                "source-localization release had."
            )

        self._log_monte_carlo_caveats(manifests)
        return manifests

    @property
    def _reads_parcels(self) -> bool:
        """True for modules that read source parcels (``level: roi`` in ANALYSIS_METADATA)."""
        from ..core import ANALYSIS_METADATA

        return ANALYSIS_METADATA.get(self.name, {}).get("level") == "roi"

    def _check_subject_inputs(self, subjects: list[SubjectInfo]) -> None:
        """A module's own check of its subjects' inputs, before any is processed. None by default."""

    def _summary_notes(self) -> list[tuple[str, str]]:
        """(heading, text) sections a module adds to its ANALYSIS_SUMMARY.md after the summary step."""
        return []

    def _provenance_extra(self) -> dict:
        """Top-level fields a module adds to its provenance record. None by default."""
        return {}

    def _append_summary_notes(self) -> None:
        """Add :meth:`_summary_notes` to ANALYSIS_SUMMARY.md, each once. Never fails the run."""
        path = self.output_dir / "ANALYSIS_SUMMARY.md"
        try:
            notes = self._summary_notes()
            if not notes or not path.exists():
                return
            text = path.read_text()
            added = [f"{heading}\n\n{body}" for heading, body in notes if heading not in text]
            if added:
                path.write_text(text.rstrip("\n") + "\n\n" + "\n\n".join(added) + "\n")
        except Exception as exc:  # noqa: BLE001 - a note must not fail a finished run
            logger.warning("Could not add %s's notes to %s: %s", self.name, path, exc)

    _LEAKAGE_HEADING = "## Caveat: spatial leakage between regions"

    def _append_region_caveat(self, manifests: dict) -> None:
        """Add the spatial-leakage caveat to a region-level module's ANALYSIS_SUMMARY.md.

        The modules (and their R scripts) write the summary; the caveat is the
        same for all of them, so it is added here, once, after they have. Not for
        field readouts, where the measurement is a fixed projection, not a parcel.
        """
        if not self._reads_parcels or any(m.readout_mode == "field" for m in manifests.values()):
            return
        from ..io.run_manifest import REGION_LEAKAGE_CAVEAT

        path = self.output_dir / "ANALYSIS_SUMMARY.md"
        try:
            if not path.exists():
                return
            text = path.read_text()
            if self._LEAKAGE_HEADING in text:
                return
            path.write_text(text.rstrip("\n") + f"\n\n{self._LEAKAGE_HEADING}\n\n{REGION_LEAKAGE_CAVEAT}\n")
        except OSError as exc:                     # a caveat must not fail a finished run
            logger.warning("Could not add the leakage caveat to %s: %s", path, exc)

    def _check_parcel_coverage(self, subjects: list[SubjectInfo]) -> None:
        """Refuse, before any subject is processed, a study whose subjects lack parcels it uses.

        From source-localization 0.9.11 a parcel with no sources is left out of a
        run's outputs (``step6_roi_coverage.json`` lists it), where it used to be
        zero-filled. A study that names its ROIs would otherwise fail per subject
        with a bare KeyError halfway through; one that does not would silently pool
        subjects with different parcel sets, so a parcel's group statistic would
        rest on whichever subjects happen to have it. Either way the choice is the
        user's: leave the parcel out of the study, or leave the subject out.

        A parcel empty in every subject of a study that does not name its ROIs is
        consistent (it is in nobody's data) and only logged. Runs without the
        record are not checked; the loader's error is the backstop.
        """
        if not self._reads_parcels:
            return
        from ..io.run_manifest import read_empty_parcels

        drop = set(self.config.drop_parcels)
        empty = {}
        for subject in subjects:
            parcels = read_empty_parcels(subject.data_dir)
            if parcels is not None:
                empty[subject.subject_id] = [p for p in parcels if p not in drop]
        if not empty:
            return

        declared = set(self.config.rois)
        if declared:
            problems = {sid: [p for p in ps if p in declared] for sid, ps in empty.items()}
        else:
            # Empty in every subject (all of them recorded): in nobody's data, so nothing to reconcile.
            nowhere = (set.intersection(*(set(ps) for ps in empty.values()))
                       if len(empty) == len(subjects) else set())
            if nowhere:
                logger.info("Parcel(s) with no sources in any subject's run, so not in this study: %s",
                            ", ".join(sorted(nowhere)))
            problems = {sid: [p for p in ps if p not in nowhere] for sid, ps in empty.items()}
        problems = {sid: sorted(ps) for sid, ps in problems.items() if ps}
        if not problems:
            return

        parcels = sorted({p for ps in problems.values() for p in ps})
        ids = [sid.removeprefix("sub-") for sid in sorted(problems)]
        raise ValueError(
            f"{self.name}: {len(problems)} subject(s)' runs have no sources in parcel(s) this study uses "
            f"(step6_roi_coverage.json; source-localization leaves empty parcels out of its outputs from "
            f"0.9.11):\n"
            + "\n".join(f"  {sid}: {', '.join(ps)}" for sid, ps in sorted(problems.items()))
            + "\n\nChoose one in the study file and run again:\n"
            f"  - leave the parcel(s) out of the whole study (every subject keeps its place):\n"
            f"      drop_parcels: [{', '.join(parcels)}]\n"
            f"  - leave the subject(s) out (every parcel keeps its place): exclude: true on "
            f"{', '.join(ids)} under subjects:"
        )

    def _log_monte_carlo_caveats(self, manifests: dict) -> None:
        """Say once, up front, which parcels this cohort cannot resolve.

        A Monte Carlo run flags parcels the montage cannot separate from a
        neighbour and parcels it rarely sampled. Both produce ordinary-looking
        rows in every table downstream, so the warning belongs where someone
        reads it, not only in the localization log.
        """
        if not any(m.is_monte_carlo for m in manifests.values()):
            return

        from ..io.run_manifest import parcel_caveats, read_monte_carlo_report

        sample = next(iter(manifests.values()))
        logger.info("Monte Carlo cohort: %s", sample.describe())

        caveats: dict[str, set[str]] = {}
        for subject_dir in {m.path.parent for m in manifests.values() if m.path}:
            for parcel, why in parcel_caveats(
                    read_monte_carlo_report(subject_dir)).items():
                caveats.setdefault(parcel, set()).add(why)
        if not caveats:
            return
        logger.warning(
            "%d parcel(s) carry a Monte Carlo caveat — their individual values "
            "are not interpretable on their own:", len(caveats))
        for parcel in sorted(caveats):
            logger.warning("    %s: %s", parcel, "; ".join(sorted(caveats[parcel])))

    def run(
        self,
        subjects: list[SubjectInfo],
        steps: set[str] | None = None,
        select: dict[str, frozenset[str]] | None = None,
        jobs: int | None = None,
    ) -> None:
        """Execute the analysis lifecycle.

        Parameters
        ----------
        subjects : list[SubjectInfo]
            Subjects to process.
        steps : set[str] | None
            If provided, only run these steps (from VALID_STEPS).
            ``setup`` always runs. If None, run DEFAULT_RUN_STEPS
            (all steps except ``figures``).
        select : dict[str, frozenset[str]] | None
            Sub-output selection (dim -> normalized allowed values). Applied via
            :meth:`_select` inside each module's ``setup``. Set before ``setup``
            runs so the configured metric/band lists can be filtered. None = run
            every configured sub-output.
        """
        logger.info("=== %s Analysis ===", self.name)
        started = datetime.now(timezone.utc).isoformat(timespec="seconds")
        manifests = self._check_cohort_homogeneous(subjects)
        self._check_parcel_coverage(subjects)
        self._check_subject_inputs(subjects)
        if select:
            self._selection = select
        if steps is None:
            steps = DEFAULT_RUN_STEPS
        self._generate_figures = "figures" in steps
        logger.info("Running steps: %s", ", ".join(sorted(steps)))

        def _should_run(step: str) -> bool:
            return step in steps

        logger.info("Step 1/6: Setup")
        self.setup()

        if _should_run("process"):
            n_jobs = self._resolve_jobs(jobs)
            if n_jobs > 1 and self._parallel_capable() and len(subjects) > 1:
                self._process_subjects_parallel(subjects, n_jobs)
            else:
                logger.info("Step 2/6: Processing %d subjects", len(subjects))
                failed = 0
                for i, subject in enumerate(subjects, 1):
                    logger.info("  [%d/%d] %s (%s)", i, len(subjects), subject.subject_id, subject.group)
                    try:
                        self.process_subject(subject)
                    except Exception as e:
                        failed += 1
                        logger.error("  Failed to process %s: %s", subject.subject_id, e)
                self._check_not_all_failed(failed, len(subjects))
        else:
            logger.info("Step 2/6: Processing — skipped")

        if _should_run("aggregate"):
            logger.info("Step 3/6: Aggregating")
            self.aggregate()
        else:
            logger.info("Step 3/6: Aggregating — skipped")

        if _should_run("statistics"):
            logger.info("Step 4/6: Statistics")
            self.statistics()
        else:
            logger.info("Step 4/6: Statistics — skipped")

        if _should_run("figures"):
            logger.info("Step 5/6: Figures")
            self._clear_fig_dir()  # stale figures from a prior run must not linger
            self.figures()
        else:
            logger.info("Step 5/6: Figures — skipped")

        if _should_run("summary"):
            logger.info("Step 6/6: Summary")
            self.summary()
            self._append_summary_notes()
            self._append_region_caveat(manifests)
        else:
            logger.info("Step 6/6: Summary — skipped")

        # Written last, so `steps` records what actually ran. A record about a
        # run must not be able to fail the run, so write_provenance swallows I/O
        # errors; nothing downstream requires the file to exist.
        record = self._record_run(subjects, manifests, steps)

        # The results specification (optional extra): analysis.json and column
        # dictionaries beside freshly computed tables. Never fails the run.
        if self.RESULTS_SPEC is not None and steps & {"statistics", "summary"}:
            from ..results_spec import write as write_results_spec

            write_results_spec(self, record, started)

        logger.info("=== %s complete ===", self.name)


def _threads_per_worker(n_workers: int) -> int:
    """Library threads each of ``n_workers`` processes may use so the total stays within the cores."""
    import os
    try:
        cores = len(os.sched_getaffinity(0))
    except AttributeError:
        cores = os.cpu_count() or 1
    return max(1, cores // max(1, int(n_workers)))


def _compute_subject_worker(analysis: "BaseAnalysis", subject: SubjectInfo):
    """Top-level worker for the parallel process step (picklable entry point).

    Runs in a joblib worker process: computes ONE subject's payload via
    ``analysis._compute_subject`` and returns it. Failures are logged and return
    ``None`` so a bad subject can't abort the whole sweep.
    """
    try:
        return analysis._compute_subject(subject)
    except Exception as e:  # noqa: BLE001
        logger.error("  Failed to process %s: %s", subject.subject_id, e)
        return None
