"""``source-analytics posthoc wpet``: every declared test in every frame, Holm per candidate, tables and provenance.

All declared tests always run together, so a family's Holm adjustment cannot shrink by selecting tests. Writes
``tables/<paradigm>/wpet/{wpet_hypotheses.csv, wpet_other_truths.csv, provenance.json}``.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from ..provenance import SCHEMA_VERSION, write_provenance
from .config import WpetConfig, WpetTest
from . import wpet as W

NOMINAL = "nominal"
MDE_NOTE = "not computed: an exclusion test against a simulated null; see wpet_other_truths.csv for its rates"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _candidate_classes(hm: W.HeadModels, conf: W.Configurations, test: WpetTest) -> dict[str, np.ndarray]:
    parcel = W.parcel_id(hm.meta, test.parcel)
    ids = {name: W.structure_ids(hm.meta, acr) for name, acr in test.candidates.items()}
    names = list(ids)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if ids[a] & ids[b]:
                raise ValueError(f"{test.name}: candidates {a} and {b} overlap")
    out = {name: conf.select(hm, v, parcel) for name, v in ids.items()}
    empty = [k for k, v in out.items() if not len(v)]
    if empty:
        raise ValueError(f"{test.name}: no {test.source_model} configuration of {empty} lies in {test.parcel}")
    return out


def _run_test(test: WpetTest, cfg: WpetConfig, nominal: W.HeadModels, shifted: dict[str, W.HeadModels]):
    """Rows for wpet_hypotheses.csv (one per candidate and frame) and wpet_other_truths.csv, before Holm."""
    channels = nominal.channels
    F, groups, subjects = W.load_fields(test.fields, channels, test.groups)
    conf = W.Configurations(nominal, test.source_model)
    classes = _candidate_classes(nominal, conf, test)
    noise_mice: set[str] = set()
    if test.whitening is None:
        Wh = W.whitener(len(channels), None)
    else:
        Fw, gw, sw = W.load_fields(test.whitening, channels)
        noise_mice = set(sw)
        Wh = W.whitener(len(channels), W.residuals(Fw, gw, inflate=False))
    res = W.residuals(F, groups)
    y = F.mean(0)
    Yw = y @ Wh.T
    n = len(F)
    # the field against the background's own group means
    rng = W.rng_for(cfg.seed, test.name, "detect")
    noise_power = ((W.mean_noise(rng, res, n, cfg.n_null) @ Wh.T) ** 2).sum(1)
    power = float(Yw @ Yw)
    detectable = power > float(np.quantile(noise_power, 0.95))
    amplitude = np.sqrt(max(power - float(noise_power.mean()), 0.0))
    Q = {c: W.bases(np.einsum("ac,mck->mak", Wh, conf.columns(nominal.G[0], idx))) for c, idx in classes.items()}
    D = W.differences(Yw[None], Q)
    D = {x: float(v[0]) for x, v in D.items()}
    U = {c: float(W.unexplained(Yw[None], q)[0]) for c, q in Q.items()}
    interval = W.bootstrap_interval(W.rng_for(cfg.seed, test.name, "bootstrap"), F, groups, Wh, Q, cfg.n_boot)
    # D under each head model, fitted as if that model were the head
    per_model = {x: [] for x in classes}
    for k in range(nominal.G.shape[0]):
        Qk = {c: W.bases(np.einsum("ac,mck->mak", Wh, conf.columns(nominal.G[k], idx))) for c, idx in classes.items()}
        for x, v in W.differences(Yw[None], Qk).items():
            per_model[x].append(float(v[0]))
    # truths: each candidate, an equal mix of the first two, the rest of the parcel, and any declared
    parcel = W.parcel_id(nominal.meta, test.parcel)
    named = sorted({i for idx in classes.values() for i in idx.tolist()})
    rest = np.setdiff1d(conf.select(nominal, None, parcel), named)
    truths = {c: [idx] for c, idx in classes.items()}
    first, second = list(classes)[:2]
    truths[f"mix_{first}_{second}"] = [classes[first], classes[second]]
    if len(rest):
        truths["rest_of_parcel"] = [rest]
    for name, acr in (test.other_truths or {}).items():
        idx = conf.select(nominal, W.structure_ids(nominal.meta, acr), None)
        if not len(idx):
            raise ValueError(f"{test.name}: other truth {name} has no configuration")
        truths[f"other_{name}"] = [idx]

    rows, other = [], []
    for frame, hm in ((NOMINAL, nominal), *shifted.items()):
        sims = {}
        for truth, sources in truths.items():
            rng = W.rng_for(cfg.seed, test.name, frame, truth)
            noise = W.mean_noise(rng, res, n, cfg.n_null)
            Y = W.plant(rng, hm.G, sources, conf, Wh, amplitude, noise)
            sims[truth] = W.differences(Y, Q)
        for x in classes:
            null = sims[x][x]
            lo, hi = np.quantile(null, W._CONFIDENCE)
            p = W.two_sided_p(D[x], null)
            d_range = dict(null_q025=float(lo), null_median=float(np.median(null)), null_q975=float(hi))
            shares = np.array(per_model[x])
            rows.append(dict(
                test=test.name, paradigm=test.paradigm, parcel=test.parcel, atlas=nominal.meta["atlas"], x=x,
                comparison="+".join(c for c in classes if c != x), source_model=test.source_model, frame=frame,
                offset_mm=hm.offset_mm, n_mice=n, groups=",".join(sorted(set(groups))), n_configurations_x=len(classes[x]),
                n_configurations_comparison=sum(len(classes[c]) for c in classes if c != x), D=D[x],
                D_ci_low=interval[x][0], D_ci_high=interval[x][1], **d_range, p=p, side=(
                    "away_from_x" if D[x] > d_range["null_median"] else "toward_x"),
                unexplained_x=U[x], unexplained_comparison=min(U[c] for c in classes if c != x), field_power=power,
                background_power=float(noise_power.mean()), snr=(amplitude ** 2 / float(noise_power.mean())),
                detectable=detectable, share_head_models_above_null=float(np.mean(shares > hi)),
                share_head_models_below_null=float(np.mean(shares < lo)),
                whitening=test.whitening.name if test.whitening else "none",
                whitening_shares_mice=bool(noise_mice & set(subjects)),
                mde=np.nan, mde_percent=np.nan, mde_power=0.8, mde_alpha=0.05, mde_note=MDE_NOTE))
            for truth, d in sims.items():
                other.append(dict(
                    test=test.name, paradigm=test.paradigm, x=x, frame=frame, truth=truth,
                    D_q05=float(np.quantile(d[x], 0.05)), D_median=float(np.median(d[x])), D_q95=float(np.quantile(d[x], 0.95)),
                    rate_above_null=float(np.mean(d[x] > hi)), rate_below_null=float(np.mean(d[x] < lo))))
    return rows, other


def _outcomes(df: pd.DataFrame, alpha: float) -> pd.DataFrame:
    """Holm over the tests, per candidate and frame, then the wording (docs/methods/WPET.md section 4)."""
    df = df.copy()
    df["p_holm"] = np.nan
    for _, i in df.groupby(["x", "frame"]).groups.items():
        df.loc[i, "p_holm"] = W.holm(df.loc[i, "p"].to_numpy())
    df["outside_null"] = df["p_holm"] < alpha
    away = df["outside_null"] & (df["side"] == "away_from_x")
    df["excluded_in_frame"] = away & df["detectable"]
    df["outcome"] = ""
    for (test, x), part in df.groupby(["test", "x"]):
        nominal = part[part["frame"] == NOMINAL].iloc[0]
        not_at = part[(part["frame"] != NOMINAL) & ~part["excluded_in_frame"]]
        if not nominal["detectable"]:
            text = "not tested: field not detected above the background"
        elif not nominal["excluded_in_frame"]:
            text = f"{x} alone not excluded"
        elif len(not_at):
            text = f"{x} alone excluded in the nominal frame, not at a registration error of {not_at['offset_mm'].min():.2g} mm"
        else:
            text = f"{x} alone excluded"
        df.loc[part.index, "outcome"] = text
    return df


def run_wpet(cfg: WpetConfig, results_dir: Path, version: str | None = None) -> dict[str, Path]:
    """Every declared test; returns the table written per paradigm. Input errors raise before a table is written."""
    nominal = W.load_head_models(cfg.head_models)
    if nominal.offset_mm != 0:
        raise ValueError(f"{cfg.head_models} is shifted by {nominal.offset_mm} mm; head_models must be the nominal frame")
    shifted = {}
    for name, path in cfg.shifted_head_models.items():
        hm = W.load_head_models(path)
        W.check_same_grid(nominal, hm)
        if hm.offset_mm == 0:
            raise ValueError(f"{path} is declared as shifted but its offset is 0 mm")
        shifted[name] = hm
    rows, other = [], []
    for test in cfg.tests:
        r, o = _run_test(test, cfg, nominal, shifted)
        rows += r
        other += o
    hyp = _outcomes(pd.DataFrame(rows), cfg.alpha)
    oth = pd.DataFrame(other)
    written = {}
    for paradigm, part in hyp.groupby("paradigm"):
        out = Path(results_dir) / "tables" / str(paradigm) / "wpet"
        out.mkdir(parents=True, exist_ok=True)
        part.to_csv(out / "wpet_hypotheses.csv", index=False)
        oth[oth["paradigm"] == paradigm].to_csv(out / "wpet_other_truths.csv", index=False)
        tests = [t for t in cfg.tests if t.paradigm == paradigm]
        write_provenance(out, dict(
            schema_version=SCHEMA_VERSION, analysis="wpet", source_analytics_version=version, seed=cfg.seed,
            n_null=cfg.n_null, n_boot=cfg.n_boot, alpha=cfg.alpha,
            holm_family="every declared test, per candidate and frame", n_tests_declared=len(cfg.tests),
            head_models={k: dict(path=str(hm.path), sha256=_sha256(hm.path), offset_mm=hm.meta.get("offset_mm"),
                                 source_localization_version=hm.meta.get("source_localization_version"),
                                 geometry_signature=hm.meta.get("geometry_signature"))
                         for k, hm in ((NOMINAL, nominal), *shifted.items())},
            tests=[dict(name=t.name, parcel=t.parcel, candidates=t.candidates, source_model=t.source_model,
                        groups=t.groups, other_truths=t.other_truths, fields=str(t.fields), fields_sha256=_sha256(t.fields),
                        whitening=str(t.whitening) if t.whitening else None,
                        whitening_sha256=_sha256(t.whitening) if t.whitening else None) for t in tests]))
        written[str(paradigm)] = out / "wpet_hypotheses.csv"
    return written
