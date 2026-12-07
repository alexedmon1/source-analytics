"""The within-parcel exclusion test, WPET(X | P, others): is this field consistent with structure X alone, inside parcel
P, tested against the named others? It can exclude a structure and cannot name one (docs/methods/WPET.md).

D = (share of the field left unexplained by the best X configuration) - (same for the best comparison configuration), so
D > 0 is away from X. Taking the best of each class favours the class with more positions, so D is judged against its own
null, never against 0: X alone planted, at the field's own size, in the data's own background.

Head models come from source-localization's export file; nothing here imports that package.
"""
from __future__ import annotations

import json
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

EXPORT_VERSION = 2   # source-localization's head-ensemble export: 2 = leadfields solved outermost first (BEM-order fix, 44f3a69); 1 is refused
_BATCH = 256
_CONFIDENCE = (0.025, 0.975)


@dataclass
class HeadModels:
    """An export file with the average reference applied. ``G`` is (models, positions, channels, 3); model 0 is nominal."""
    path: Path
    G: np.ndarray
    positions_mm: np.ndarray
    parcel_label: np.ndarray
    ccf_id: np.ndarray
    meta: dict

    @property
    def channels(self) -> list[str]:
        return list(self.meta["channel_names"])

    @property
    def offset_mm(self) -> float:
        return float(np.linalg.norm(self.meta.get("offset_mm", (0.0, 0.0, 0.0))))


def load_head_models(path: Path) -> HeadModels:
    with np.load(path) as z:
        meta = json.loads(str(z["meta_json"]))
        if meta["export_version"] > EXPORT_VERSION:
            raise ValueError(f"{path} has export version {meta['export_version']}; this code reads {EXPORT_VERSION}")
        if meta["export_version"] < 2:
            raise ValueError(f"{path} has export version {meta['export_version']}: its leadfields predate the BEM-order fix "
                             f"(source-localization b5de19f); re-export it")
        G = z["leadfields"]
        return HeadModels(Path(path), G - G.mean(2, keepdims=True), z["positions_mm"], z["parcel_label"], z["ccf_id"], meta)


def check_same_grid(a: HeadModels, b: HeadModels) -> None:
    """A shifted frame moves the electrodes, not the grid, the atlas or the channels."""
    if a.channels != b.channels or a.meta["atlas"] != b.meta["atlas"] or not np.array_equal(a.positions_mm, b.positions_mm):
        raise ValueError(f"{a.path} and {b.path} are not the same grid, atlas and channels")
    if a.G.shape[0] != b.G.shape[0]:
        raise ValueError(f"{a.path} and {b.path} hold different numbers of head models")


def load_fields(path: Path, channels: list[str], groups=None) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """(mice, channels) average-referenced fields, group and subject per row, from ``subject, group, <channels>``."""
    df = pd.read_csv(path, dtype={"subject": str, "group": str})
    missing = {"subject", "group", *channels} - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    if groups is not None:
        unknown = set(groups) - set(df["group"])
        if unknown:
            raise ValueError(f"{path}: no mice in groups {sorted(unknown)}")
        df = df[df["group"].isin(groups)]
    if df["subject"].duplicated().any():
        raise ValueError(f"{path}: one field per mouse; repeated: {sorted(df['subject'][df['subject'].duplicated()])}")
    F = df[channels].to_numpy(float)
    if not np.isfinite(F).all():
        raise ValueError(f"{path}: non-finite values")
    return F - F.mean(1, keepdims=True), df["group"].to_numpy(), df["subject"].tolist()


def residuals(F: np.ndarray, groups: np.ndarray, inflate: bool = True) -> np.ndarray:
    """Each mouse's field minus its group's mean. ``inflate`` restores the variance taking out a mean removes."""
    out = np.empty_like(F)
    for g in np.unique(groups):
        i = groups == g
        n = int(i.sum())
        if n < 2:
            raise ValueError(f"group {g} has {n} mouse; a background needs at least two")
        out[i] = (F[i] - F[i].mean(0)) * (np.sqrt(n / (n - 1)) if inflate else 1.0)
    return out


def oas_covariance(X: np.ndarray) -> np.ndarray:
    """Oracle approximating shrinkage of zero-mean samples X (features, samples); the formula scikit-learn uses, which is
    optional here."""
    p, n = X.shape
    C = X @ X.T / n
    mu = np.trace(C) / p
    alpha = np.mean(C ** 2)
    den = (n + 1) * (alpha - mu ** 2 / p)
    s = 1.0 if den == 0 else min((alpha + mu ** 2) / den, 1.0)
    return (1 - s) * C + s * mu * np.eye(p)


def average_reference_basis(n: int) -> np.ndarray:
    return np.linalg.svd(np.eye(n) - 1.0 / n)[0][:, : n - 1]


def whitener(n_channels: int, noise: np.ndarray | None) -> np.ndarray:
    """(m, channels), the average-reference projection, then the noise's inverse square root when ``noise`` (mice,
    channels) is given. Fixed before the tested field is read: it comes from its own file."""
    B = average_reference_basis(n_channels)
    if noise is None:
        return B.T
    w, V = np.linalg.eigh(oas_covariance(B.T @ noise.T))
    return V @ np.diag(w ** -0.5) @ V.T @ B.T


def structure_ids(meta: dict, acronyms) -> set[int]:
    """The ids of these CCFv3 acronyms and all their descendants. An unknown acronym raises."""
    ontology = {int(k): v for k, v in meta["ccf_ontology"].items()}
    by_acronym = {v["acronym"]: k for k, v in ontology.items()}
    unknown = set(acronyms) - set(by_acronym)
    if unknown:
        raise ValueError(f"not CCFv3 acronyms: {sorted(unknown)}")
    children: dict[int, list[int]] = {}
    for k, v in ontology.items():
        children.setdefault(v["parent"], []).append(k)
    ids, stack = set(), [by_acronym[a] for a in acronyms]
    while stack:
        k = stack.pop()
        ids.add(k)
        stack.extend(children.get(k, []))
    return ids


def parcel_id(meta: dict, parcel: str) -> int:
    ids = [int(k) for k, v in meta["parcel_names"].items() if v == parcel]
    if not ids:
        raise ValueError(f"{parcel} is not a parcel of atlas {meta['atlas']}")
    return ids[0]


class Configurations:
    """The source model's configurations on a grid. A pair is a right-side position and its mirror, labelled by the right
    position; a dipole is one position. ``columns(G, where)`` gives (..., configurations, channels, c)."""

    def __init__(self, hm: HeadModels, source_model: str, midline_mm: float = 0.25):
        from scipy.spatial import cKDTree
        self.source_model, self.positions_mm = source_model, hm.positions_mm
        if source_model == "pair":
            self.primary = np.flatnonzero(hm.positions_mm[:, 0] > midline_mm)
            self.mirror = cKDTree(hm.positions_mm).query(hm.positions_mm[self.primary] * [-1, 1, 1])[1]
        else:
            self.primary, self.mirror = np.arange(len(hm.positions_mm)), None

    def select(self, hm: HeadModels, ids: set[int] | None, parcel: int | None) -> np.ndarray:
        """Indices into the configurations whose position lies in these CCFv3 ids and this parcel."""
        keep = np.ones(len(self.primary), bool)
        if ids is not None:
            keep &= np.isin(hm.ccf_id[self.primary], list(ids))
        if parcel is not None:
            keep &= hm.parcel_label[self.primary] == parcel
        return np.flatnonzero(keep)

    def columns(self, G: np.ndarray, where: np.ndarray) -> np.ndarray:
        a = G[..., self.primary[where], :, :]
        return a if self.mirror is None else np.concatenate([a, G[..., self.mirror[where], :, :]], axis=-1)


def bases(GW: np.ndarray) -> np.ndarray:
    """Orthonormal basis of each configuration's patterns: (m, channels, c) -> same shape."""
    return np.linalg.qr(GW)[0]


def unexplained(Y: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Share of each field in Y (t, channels) left unexplained by the best configuration in Q (m, channels, c)."""
    Y = np.atleast_2d(Y)
    power = (Y ** 2).sum(1)
    out = np.empty(len(Y))
    for s in range(0, len(Y), _BATCH):
        y = Y[s:s + _BATCH]
        out[s:s + _BATCH] = ((np.einsum("mck,tc->tmk", Q, y, optimize=True) ** 2).sum(2)).max(1)
    return 1 - out / power


def differences(Y: np.ndarray, Q_by_candidate: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """D per candidate as X: unexplained under X minus unexplained under the best of the others."""
    U = {k: unexplained(Y, Q) for k, Q in Q_by_candidate.items()}
    return {x: U[x] - np.min([U[o] for o in U if o != x], axis=0) for x in U}


def rng_for(seed: int, *labels: str) -> np.random.Generator:
    """A stream named by what it draws, so adding, removing or reordering tests leaves every other number alone."""
    return np.random.default_rng([seed, *(zlib.crc32(s.encode()) for s in labels)])


def mean_noise(rng: np.random.Generator, res: np.ndarray, n_mice: int, t: int) -> np.ndarray:
    """t group means of n_mice residuals, resampled over mice."""
    out = np.empty((t, res.shape[1]))
    for s in range(0, t, _BATCH):
        k = min(_BATCH, t - s)
        out[s:s + k] = res[rng.integers(len(res), size=(k, n_mice))].mean(1)
    return out


def plant(rng: np.random.Generator, G: np.ndarray, sources: list[np.ndarray], conf: Configurations, W: np.ndarray,
          amplitude: float, noise: np.ndarray) -> np.ndarray:
    """Fields with a planted source: per draw a head model other than the nominal, a random position from each source list
    and random moments, scaled to ``amplitude`` in the whitened frame, added to ``noise`` (t, channels). Returns whitened
    fields. Several source lists make an equal-power mix."""
    t = len(noise)
    k = rng.integers(1, G.shape[0], size=t)
    field = np.zeros_like(noise)
    for src in sources:
        i = src[rng.integers(len(src), size=t)]
        g = _one_per_draw(conf, G, k, i)
        v = np.einsum("tck,tk->tc", g, rng.standard_normal((t, g.shape[2])))
        field += v / np.linalg.norm(v @ W.T, axis=1, keepdims=True)
    field *= amplitude / np.linalg.norm(field @ W.T, axis=1, keepdims=True)
    return (field + noise) @ W.T


def _one_per_draw(conf: Configurations, G: np.ndarray, k: np.ndarray, i: np.ndarray) -> np.ndarray:
    a = G[k, conf.primary[i]]
    return a if conf.mirror is None else np.concatenate([a, G[k, conf.mirror[i]]], axis=2)


def two_sided_p(d: float, null: np.ndarray) -> float:
    n = len(null)
    return float(min(1.0, 2 * min((1 + np.sum(null >= d)) / (n + 1), (1 + np.sum(null <= d)) / (n + 1))))


def holm(p: np.ndarray) -> np.ndarray:
    """Holm's step-down adjustment."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    out = np.empty(len(p))
    out[order] = np.minimum(adj, 1.0)
    return out


def bootstrap_interval(rng: np.random.Generator, F: np.ndarray, groups: np.ndarray, W: np.ndarray,
                       Q_by_candidate: dict[str, np.ndarray], n_boot: int) -> dict[str, tuple[float, float]]:
    """Percentile interval of D, resampling mice within group. A precision for D, not a test: D's reference is its null."""
    Y = np.zeros((n_boot, W.shape[0]))
    weights = np.empty(len(F))
    for g in np.unique(groups):
        weights[groups == g] = (groups == g).sum() / len(F)
    for g in np.unique(groups):
        i = np.flatnonzero(groups == g)
        Y += (F[i[rng.integers(len(i), size=(n_boot, len(i)))]].mean(1) * weights[i[0]]) @ W.T
    D = differences(Y, Q_by_candidate)
    return {x: (float(np.quantile(v, _CONFIDENCE[0])), float(np.quantile(v, _CONFIDENCE[1]))) for x, v in D.items()}
