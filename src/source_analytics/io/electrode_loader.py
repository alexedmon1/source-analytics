"""Load raw EEGLAB .set/.fdt files for electrode-level analysis.

Uses scipy.io.loadmat for .set metadata and numpy for .fdt binary data.
No MNE dependency required.

Supports both wrapped (``mat["EEG"]``) and unwrapped (top-level fields)
EEGLAB .set formats.

Epochs can be dropped by event name before anything is computed
(``exclude_events``: fnmatch patterns). An epoch's name is its event type as
MNE's ``read_epochs_eeglab`` names it: the type of its one event, or the types
of its events joined by ``/`` when it holds several (``EEG.epoch(i).eventtype``,
or ``EEG.event`` grouped by ``event.epoch`` when the file has no ``EEG.epoch``).
So ``["dummy*"]`` drops the same epochs as keeping
``not name.startswith("dummy")`` on an MNE ``Epochs``.
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly
from math import gcd

logger = logging.getLogger(__name__)


def _get_field(container, name):
    """Get a field from either a mat_struct or a dict."""
    if isinstance(container, dict):
        return container[name]
    return getattr(container, name)


def _has_field(container, name):
    """Check if a field exists in either a mat_struct or a dict."""
    if isinstance(container, dict):
        return name in container
    return hasattr(container, name)


@dataclass(frozen=True)
class EpochSelection:
    """Which epochs of a recording were kept, after ``exclude_events``."""

    n_total: int
    n_kept: int
    #: the fnmatch patterns applied (empty: nothing was asked to be dropped)
    patterns: tuple[str, ...] = ()
    #: dropped epoch name -> how many epochs of that name were dropped
    dropped_names: dict[str, int] = field(default_factory=dict)
    #: False when the file carries no epoch names, so nothing could be matched
    named: bool = True

    @property
    def n_dropped(self) -> int:
        return self.n_total - self.n_kept


def normalize_patterns(exclude_events) -> tuple[str, ...]:
    """``exclude_events`` from a config as a tuple of patterns.

    ``None`` or an empty list mean nothing is dropped; a single string is one
    pattern.
    """
    if exclude_events is None:
        return ()
    if isinstance(exclude_events, str):
        exclude_events = [exclude_events]
    try:
        pats = tuple(str(p) for p in exclude_events if str(p).strip())
    except TypeError:
        raise ValueError(
            f"exclude_events must be a list of event-name patterns; got {exclude_events!r}"
        ) from None
    return pats


def _event_type_name(value) -> str:
    """One epoch's ``eventtype`` as MNE names it (types joined by ``/``)."""
    if isinstance(value, str):
        return value
    if isinstance(value, np.ndarray):
        items = value.ravel().tolist()
        if not items:
            return ""
        return "/".join(_event_type_name(v) for v in items)
    if value is None:
        return ""
    return str(value)


def _as_list(container) -> list:
    if isinstance(container, np.ndarray):
        return list(container.ravel())
    return [container]


def epoch_names(eeg, n_trials: int) -> list[str] | None:
    """Each epoch's event name, or ``None`` when the file does not say.

    Read from ``EEG.epoch(i).eventtype``; when the file has no ``EEG.epoch``,
    from ``EEG.event`` grouped by ``event.epoch`` (1-based), in file order.
    """
    names: list[str] | None = None
    if _has_field(eeg, "epoch"):
        epochs = _get_field(eeg, "epoch")
        items = [e for e in _as_list(epochs) if not isinstance(e, np.ndarray) or e.size]
        if items and all(hasattr(e, "eventtype") or isinstance(e, dict) for e in items):
            names = [
                _event_type_name(_get_field(e, "eventtype")) if _has_field(e, "eventtype") else ""
                for e in items
            ]
    if names is None and _has_field(eeg, "event"):
        events = [e for e in _as_list(_get_field(eeg, "event"))
                  if not isinstance(e, np.ndarray) or e.size]
        if events and all(_has_field(e, "epoch") and _has_field(e, "type") for e in events):
            by_epoch: dict[int, list[str]] = {}
            for e in events:
                by_epoch.setdefault(int(_get_field(e, "epoch")), []).append(
                    _event_type_name(_get_field(e, "type")))
            names = ["/".join(by_epoch.get(i, [])) for i in range(1, n_trials + 1)]
    if names is not None and len(names) != n_trials:
        logger.warning(
            "The file names %d epochs but holds %d; epoch names not used.",
            len(names), n_trials,
        )
        return None
    return names


def select_epochs(names: list[str] | None, n_trials: int,
                  patterns: tuple[str, ...]) -> tuple[np.ndarray, EpochSelection]:
    """Boolean keep-mask over the epochs, and what it did.

    An epoch is dropped when its name matches any pattern (``fnmatchcase``).
    No patterns, or no names in the file, keeps every epoch.
    """
    keep = np.ones(n_trials, dtype=bool)
    if not patterns:
        return keep, EpochSelection(n_trials, n_trials)
    if names is None:
        logger.warning(
            "exclude_events %s set, but the file names no epochs: all %d epochs kept.",
            list(patterns), n_trials,
        )
        return keep, EpochSelection(n_trials, n_trials, patterns, {}, named=False)
    dropped: Counter = Counter()
    for i, name in enumerate(names):
        if any(fnmatchcase(name, p) for p in patterns):
            keep[i] = False
            dropped[name] += 1
    return keep, EpochSelection(n_trials, int(keep.sum()), patterns, dict(dropped))


def _log_selection(set_path: Path, sel: EpochSelection) -> None:
    if not sel.patterns:
        return
    if sel.n_dropped:
        logger.info(
            "%s: kept %d of %d epochs; dropped %d matching %s (%s)",
            set_path.name, sel.n_kept, sel.n_total, sel.n_dropped, list(sel.patterns),
            ", ".join(f"{k}: {v}" for k, v in sorted(sel.dropped_names.items())),
        )
    else:
        logger.info(
            "%s: kept all %d epochs; none matched %s",
            set_path.name, sel.n_total, list(sel.patterns),
        )
    if sel.n_kept == 0:
        raise ValueError(
            f"{set_path.name}: every one of its {sel.n_total} epochs matched "
            f"exclude_events {list(sel.patterns)}"
        )


def _resample_2d(data: np.ndarray, sfreq: float, target_sfreq: float) -> np.ndarray:
    """Resample 2-D array (channels x samples) using polyphase filtering.

    Uses scipy.signal.resample_poly with an integer up/down ratio derived
    from the GCD of the two rates.  An anti-aliasing low-pass filter is
    applied automatically by resample_poly.
    """
    ratio = target_sfreq / sfreq
    up = int(target_sfreq)
    down = int(sfreq)
    g = gcd(up, down)
    up, down = up // g, down // g

    resampled = resample_poly(data, up, down, axis=-1)
    logger.info(
        "Resampled: %.0f -> %.0f Hz (up=%d, down=%d), %d -> %d samples",
        sfreq, target_sfreq, up, down, data.shape[-1], resampled.shape[-1],
    )
    return resampled


def load_eeglab_set(
    set_path: str | Path,
    target_sfreq: float | None = None,
    exclude_events=None,
    return_selection: bool = False,
):
    """Load an EEGLAB .set/.fdt file pair.

    Parameters
    ----------
    set_path : Path
        Path to the ``.set`` file. The corresponding ``.fdt`` file is
        expected in the same directory.
    target_sfreq : float, optional
        If provided, resample the data to this sampling rate using
        polyphase filtering (anti-aliased).
    exclude_events : list of str, optional
        fnmatch patterns; epochs whose event name matches any are dropped
        before the epochs are concatenated (see the module docstring for
        what an epoch's name is). Default: none dropped.
    return_selection : bool
        Also return the :class:`EpochSelection` (a fifth value).

    Returns
    -------
    data : ndarray, shape (n_channels, n_samples)
        Continuous EEG data (epochs concatenated along time axis).
    sfreq : float
        Sampling frequency in Hz (after resampling if applied).
    ch_names : list[str]
        Channel names (e.g. ``["E1", "E2", ...]``).
    ch_coords : ndarray or None
        3-D electrode coordinates, shape ``(n_channels, 3)``, or *None*
        if coordinates are not available.
    """
    set_path = Path(set_path)
    if not set_path.exists():
        raise FileNotFoundError(f"EEG .set file not found: {set_path}")

    # Load .set metadata
    mat = loadmat(str(set_path), squeeze_me=True, struct_as_record=False)

    # Handle both wrapped ("EEG" struct) and unwrapped (top-level) formats
    if "EEG" in mat:
        eeg = mat["EEG"]
    else:
        eeg = mat  # top-level fields

    sfreq = float(_get_field(eeg, "srate"))
    n_channels = int(_get_field(eeg, "nbchan"))
    n_points = int(_get_field(eeg, "pnts"))
    n_trials = int(_get_field(eeg, "trials")) if _has_field(eeg, "trials") else 1

    # Extract channel names and coordinates
    ch_names = []
    ch_coords_list = []
    chanlocs = _get_field(eeg, "chanlocs")
    if not hasattr(chanlocs, "__len__"):
        chanlocs = [chanlocs]

    for ch in chanlocs:
        label = str(ch.labels) if hasattr(ch, "labels") else f"Ch{len(ch_names)+1}"
        ch_names.append(label)

        try:
            x = float(ch.X) if hasattr(ch, "X") and ch.X is not None else np.nan
            y = float(ch.Y) if hasattr(ch, "Y") and ch.Y is not None else np.nan
            z = float(ch.Z) if hasattr(ch, "Z") and ch.Z is not None else np.nan
            ch_coords_list.append([x, y, z])
        except (TypeError, ValueError):
            ch_coords_list.append([np.nan, np.nan, np.nan])

    ch_coords = np.array(ch_coords_list)
    if np.all(np.isnan(ch_coords)):
        ch_coords = None

    # Load data — may be inline or in a .fdt file
    data = None
    data_field = _get_field(eeg, "data")

    if isinstance(data_field, np.ndarray) and data_field.size > 0:
        # Data is stored inline in the .set file
        data = np.array(data_field, dtype=np.float64)
    else:
        # Data is in a separate .fdt file
        fdt_name = str(data_field) if isinstance(data_field, str) else set_path.stem + ".fdt"
        fdt_path = set_path.parent / fdt_name
        if not fdt_path.exists():
            fdt_path = set_path.with_suffix(".fdt")
        if not fdt_path.exists():
            raise FileNotFoundError(
                f"EEG .fdt data file not found: tried {set_path.parent / fdt_name} "
                f"and {set_path.with_suffix('.fdt')}"
            )

        data = np.fromfile(str(fdt_path), dtype=np.float32).astype(np.float64)

    # Reshape to (n_channels, n_points * n_trials)
    # EEGLAB .fdt format: data stored as (n_channels, n_points, n_trials) in column-major (Fortran) order
    total_samples = n_points * n_trials
    expected_size = n_channels * total_samples

    patterns = normalize_patterns(exclude_events)
    if data.size == expected_size:
        # Reshape: EEGLAB stores as (channels, points, trials) in column-major
        data = data.reshape((n_channels, n_points, n_trials), order="F")
        keep, selection = select_epochs(
            epoch_names(eeg, n_trials) if patterns else None, n_trials, patterns)
        _log_selection(set_path, selection)
        if not keep.all():
            data = data[:, :, keep]
        # Concatenate epochs along time axis
        data = data.reshape(n_channels, n_points * selection.n_kept, order="F")
    else:
        logger.warning(
            "Data size %d does not match expected %d x %d x %d = %d. "
            "Attempting best-effort reshape.",
            data.size, n_channels, n_points, n_trials, expected_size,
        )
        if patterns:
            logger.warning(
                "%s: epochs cannot be told apart, so exclude_events %s is not applied.",
                set_path.name, list(patterns),
            )
        selection = EpochSelection(n_trials, n_trials, patterns, {}, named=False)
        n_samples_actual = data.size // n_channels
        data = data[: n_channels * n_samples_actual].reshape(n_channels, n_samples_actual)

    logger.info(
        "Loaded %s: %d channels, %d samples (%.1f s, %d epochs), sfreq=%.0f Hz",
        set_path.name, n_channels, data.shape[1],
        data.shape[1] / sfreq, selection.n_kept, sfreq,
    )

    if target_sfreq is not None and sfreq > target_sfreq:
        data = _resample_2d(data, sfreq, target_sfreq)
        sfreq = target_sfreq
    elif target_sfreq is not None and sfreq < target_sfreq:
        logger.info(
            "Skipping resample: file sfreq (%.0f Hz) < target (%.0f Hz)",
            sfreq, target_sfreq,
        )

    if return_selection:
        return data, sfreq, ch_names, ch_coords, selection
    return data, sfreq, ch_names, ch_coords


def load_eeglab_epochs(
    set_path: str | Path,
    target_sfreq: float | None = None,
    exclude_events=None,
    return_selection: bool = False,
):
    """Load an EEGLAB .set/.fdt file and return data with epoch structure preserved.

    Parameters
    ----------
    set_path : Path
        Path to the ``.set`` file.
    target_sfreq : float, optional
        If provided, resample each epoch to this sampling rate.
    exclude_events : list of str, optional
        fnmatch patterns; epochs whose event name matches any are dropped
        (see the module docstring for what an epoch's name is). Default:
        none dropped.
    return_selection : bool
        Also return the :class:`EpochSelection` (a fifth value): how many
        epochs the file held, how many were kept, and which names were dropped.

    Returns
    -------
    epochs : ndarray, shape (n_epochs, n_channels, epoch_samples)
        Epoched EEG data (after resampling if applied).
    sfreq : float
        Sampling frequency in Hz (after resampling if applied).
    ch_names : list[str]
        Channel names.
    epoch_samples : int
        Number of samples per epoch (after resampling if applied).
    """
    set_path = Path(set_path)
    if not set_path.exists():
        raise FileNotFoundError(f"EEG .set file not found: {set_path}")

    mat = loadmat(str(set_path), squeeze_me=True, struct_as_record=False)

    if "EEG" in mat:
        eeg = mat["EEG"]
    else:
        eeg = mat

    sfreq = float(_get_field(eeg, "srate"))
    n_channels = int(_get_field(eeg, "nbchan"))
    n_points = int(_get_field(eeg, "pnts"))
    n_trials = int(_get_field(eeg, "trials")) if _has_field(eeg, "trials") else 1

    # Extract channel names
    ch_names = []
    chanlocs = _get_field(eeg, "chanlocs")
    if not hasattr(chanlocs, "__len__"):
        chanlocs = [chanlocs]
    for ch in chanlocs:
        label = str(ch.labels) if hasattr(ch, "labels") else f"Ch{len(ch_names)+1}"
        ch_names.append(label)

    # Load data
    data_field = _get_field(eeg, "data")
    if isinstance(data_field, np.ndarray) and data_field.size > 0:
        data = np.array(data_field, dtype=np.float64)
    else:
        fdt_name = str(data_field) if isinstance(data_field, str) else set_path.stem + ".fdt"
        fdt_path = set_path.parent / fdt_name
        if not fdt_path.exists():
            fdt_path = set_path.with_suffix(".fdt")
        if not fdt_path.exists():
            raise FileNotFoundError(
                f"EEG .fdt data file not found: tried {set_path.parent / fdt_name} "
                f"and {set_path.with_suffix('.fdt')}"
            )
        data = np.fromfile(str(fdt_path), dtype=np.float32).astype(np.float64)

    # Reshape to (n_channels, n_points, n_trials) preserving epoch structure
    total_samples = n_points * n_trials
    expected_size = n_channels * total_samples

    if data.size != expected_size:
        raise ValueError(
            f"Data size {data.size} does not match expected "
            f"{n_channels} x {n_points} x {n_trials} = {expected_size}"
        )

    # EEGLAB stores as (channels, points, trials) in column-major (Fortran) order
    data = data.reshape((n_channels, n_points, n_trials), order="F")
    # Transpose to (n_trials, n_channels, n_points)
    epochs = np.transpose(data, (2, 0, 1))

    patterns = normalize_patterns(exclude_events)
    keep, selection = select_epochs(
        epoch_names(eeg, n_trials) if patterns else None, n_trials, patterns)
    _log_selection(set_path, selection)
    if not keep.all():
        epochs = epochs[keep]

    logger.info(
        "Loaded epochs from %s: %d epochs x %d channels x %d samples, sfreq=%.0f Hz",
        set_path.name, epochs.shape[0], n_channels, n_points, sfreq,
    )

    if target_sfreq is not None and sfreq > target_sfreq:
        # Resample each epoch: reshape to (n_epochs * n_channels, n_points),
        # resample along time axis, then reshape back
        orig_shape = epochs.shape  # (n_epochs, n_channels, n_points)
        flat = epochs.reshape(-1, n_points)
        flat = _resample_2d(flat, sfreq, target_sfreq)
        new_n_points = flat.shape[-1]
        epochs = flat.reshape(orig_shape[0], orig_shape[1], new_n_points)
        sfreq = target_sfreq
        n_points = new_n_points
    elif target_sfreq is not None and sfreq < target_sfreq:
        logger.info(
            "Skipping resample: file sfreq (%.0f Hz) < target (%.0f Hz)",
            sfreq, target_sfreq,
        )

    if return_selection:
        return epochs, sfreq, ch_names, n_points, selection
    return epochs, sfreq, ch_names, n_points
