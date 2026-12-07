"""WPET on a synthetic export: two well-separated structures in one parcel, simple dipole leadfields, known truth."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from source_analytics.posthoc import PosthocConfigError, load_head_models, oas_covariance, parse_wpet_config, run_wpet
from source_analytics.posthoc import wpet as W
from source_analytics.posthoc.run import _outcomes

CH = [f"E{i:02d}" for i in range(30)]
ONTOLOGY = {"1": dict(acronym="root", name="root", parent=None), "10": dict(acronym="AA", name="a", parent=1),
            "11": dict(acronym="AA1", name="a child", parent=10), "20": dict(acronym="BB", name="b", parent=1),
            "30": dict(acronym="CC", name="c", parent=1), "40": dict(acronym="DD", name="d", parent=1)}


def _electrodes(rng):
    a = rng.uniform(0, 2 * np.pi, 30)
    r = np.sqrt(rng.uniform(0, 1, 30)) * 5
    return np.c_[r * np.cos(a), r * np.sin(a), np.full(30, 6.0) - 0.05 * r ** 2]


def _leadfield(pos, el):
    """Dipole in an infinite medium: (positions, channels, 3)."""
    d = el[None] - pos[:, None]
    return d / (np.linalg.norm(d, axis=2, keepdims=True) ** 3)


def _export(path, offset=(0.0, 0.0, 0.0), n_models=9):
    rng = np.random.default_rng(1)
    el = _electrodes(rng)
    x, y, z = np.meshgrid([0.75, 1.25, 1.75, -0.75, -1.25, -1.75], np.arange(-3, 3.01, 0.5), [0.0, 1.0], indexing="ij")
    pos = np.c_[x.ravel(), y.ravel(), z.ravel()]
    ccf = np.where(pos[:, 1] > 1.0, 11, np.where(pos[:, 1] < -1.0, 20, 30))
    parcel = np.where(pos[:, 2] == 0.0, 7, 8)
    ccf[(parcel == 8)] = 40
    G = np.stack([_leadfield(pos, el + np.asarray(offset) + (0 if k == 0 else rng.normal(0, 0.1, 3))) for k in range(n_models)])
    meta = dict(export_version=2, source_localization_version="test", atlas="allen26", spacing_mm=0.5, channel_names=CH,
                offset_mm=list(offset), frame="atlas-space mm", geometry_signature="test",
                parcel_names={"7": "Tectum", "8": "Other"}, ccf_ontology=ONTOLOGY)
    np.savez(path, leadfields=G, truth_leadfields=G[:2], positions_mm=pos, electrode_pos_mm=el, parcel_label=parcel,
             ccf_id=ccf, meta_json=np.array(json.dumps(meta)))
    return path


def _fields(path, hm, ccf_ids, seed, n=12, amp=1.0, noise=0.03, group="6"):
    rng = np.random.default_rng(seed)
    conf = W.Configurations(hm, "pair")
    i = conf.select(hm, set(ccf_ids), 7)[0]
    g = conf.columns(hm.G[0], np.array([i]))[0]
    v = g @ np.array([0, 0, 1.0, 0, 0, 1.0])
    v = v / np.linalg.norm(v)
    F = amp * v + noise * rng.standard_normal((n, 30))
    df = pd.DataFrame(F, columns=CH)
    df.insert(0, "group", group)
    df.insert(0, "subject", [f"{group}_{i}" for i in range(n)])
    df.to_csv(path, index=False)
    return path


def _study(tmp_path, fields="fields.csv", whitening="none", shifted=None, extra=None, test_extra=None):
    block = dict(head_models="nominal.npz", shifted_head_models=shifted or {"caudal": "shifted.npz"}, n_null=300, n_boot=200,
                 tests=[dict(name="t1", paradigm="chirp", fields=fields, parcel="Tectum",
                             candidates=dict(A=["AA"], B=["BB"]), whitening=whitening, **(test_extra or {}))])
    block.update(extra or {})
    return dict(posthoc=dict(wpet=block))


@pytest.fixture(scope="module")
def heads(tmp_path_factory):
    d = tmp_path_factory.mktemp("heads")
    _export(d / "nominal.npz")
    _export(d / "shifted.npz", offset=(0.0, -0.5, 0.0))
    _export(d / "far.npz", offset=(0.0, -3.0, 0.0))
    return d


def _run(tmp_path, heads, ids, **kw):
    hm = load_head_models(heads / "nominal.npz")
    _fields(tmp_path / "fields.csv", hm, ids, seed=kw.pop("seed", 2), amp=kw.pop("amp", 1.0), noise=kw.pop("noise", 0.03))
    for name in ("nominal.npz", "shifted.npz", "far.npz"):
        if not (tmp_path / name).exists():
            (tmp_path / name).symlink_to(heads / name)
    cfg = parse_wpet_config(_study(tmp_path, **kw)["posthoc"], tmp_path)
    written = run_wpet(cfg, tmp_path / "results", version="test")
    return pd.read_csv(written["chirp"], dtype={"groups": str}), tmp_path / "results/tables/chirp/wpet"


def test_oas_matches_scikit_learn():
    sk = pytest.importorskip("sklearn.covariance")
    X = np.random.default_rng(0).standard_normal((29, 12))
    assert np.allclose(oas_covariance(X), sk.oas(X.T, assume_centered=True)[0])


def test_descendants_and_unknown_acronym(heads):
    meta = load_head_models(heads / "nominal.npz").meta
    assert W.structure_ids(meta, ["AA"]) == {10, 11}
    with pytest.raises(ValueError, match="not CCFv3"):
        W.structure_ids(meta, ["ZZ"])


def test_holm():
    assert np.allclose(W.holm(np.array([0.01, 0.04, 0.03])), [0.03, 0.06, 0.06])


def test_two_sided_p_floor_and_symmetry():
    null = np.arange(999.0)
    assert W.two_sided_p(5000.0, null) == pytest.approx(2 / 1000)
    assert W.two_sided_p(-5000.0, null) == pytest.approx(2 / 1000)
    assert W.two_sided_p(499.0, null) == 1.0


def test_d_is_antisymmetric_with_two_candidates(tmp_path, heads):
    df, _ = _run(tmp_path, heads, {10, 11})
    n = df[df.frame == "nominal"].set_index("x")
    assert n.loc["A", "D"] == pytest.approx(-n.loc["B", "D"])


def test_true_source_excluded_and_other_not(tmp_path, heads):
    df, _ = _run(tmp_path, heads, {20})                    # the source is in BB
    n = df[df.frame == "nominal"].set_index("x")
    assert n.loc["B", "outcome"] == "B alone not excluded"
    assert n.loc["A", "excluded_in_frame"]
    assert n.loc["A", "side"] == "away_from_x"
    assert n.loc["A", "unexplained_x"] > n.loc["A", "unexplained_comparison"]


def test_field_below_background_is_not_tested(tmp_path, heads):
    df, _ = _run(tmp_path, heads, {20}, amp=0.0, noise=0.03)
    assert set(df.outcome) == {"not tested: field not detected above the background"}
    assert not df.excluded_in_frame.any()


def test_false_exclusion_rate_near_alpha(tmp_path, heads):
    """X true across fresh fields and streams: X alone is outside its null at about the two-sided 5%, on each side about 2.5%."""
    hm = load_head_models(heads / "nominal.npz")
    conf = W.Configurations(hm, "pair")
    a = conf.select(hm, {10, 11}, 7)
    b = conf.select(hm, {20}, 7)
    Wh = W.whitener(30, None)
    Q = {c: W.bases(np.einsum("ac,mck->mak", Wh, conf.columns(hm.G[0], i))) for c, i in (("A", a), ("B", b))}
    rng = np.random.default_rng(5)
    res = rng.standard_normal((12, 30)) * 0.03
    res -= res.mean(1, keepdims=True)
    amp = 0.6
    null = W.differences(W.plant(rng, hm.G, [a], conf, Wh, amp, W.mean_noise(rng, res, 12, 2000)), Q)["A"]
    fresh = W.differences(W.plant(rng, hm.G, [a], conf, Wh, amp, W.mean_noise(rng, res, 12, 2000)), Q)["A"]
    lo, hi = np.quantile(null, W._CONFIDENCE)
    rate = np.mean((fresh > hi) | (fresh < lo))
    assert 0.03 < rate < 0.07


def _outcome_table(nominal_p, shifted_p, detectable=True, side="away_from_x"):
    return pd.DataFrame([dict(test="t", x="A", frame=f, offset_mm=o, p=p, side=side, detectable=detectable)
                         for f, o, p in (("nominal", 0.0, nominal_p), ("rostral", 0.5, shifted_p))])


@pytest.mark.parametrize("nominal,shifted,detectable,side,wording", [
    (0.01, 0.01, True, "away_from_x", "A alone excluded"),
    (0.01, 0.40, True, "away_from_x", "A alone excluded in the nominal frame, not at a registration error of 0.5 mm"),
    (0.40, 0.01, True, "away_from_x", "A alone not excluded"),
    (0.01, 0.01, True, "toward_x", "A alone not excluded"),
    (0.01, 0.01, False, "away_from_x", "not tested: field not detected above the background"),
])
def test_wording(nominal, shifted, detectable, side, wording):
    out = _outcomes(_outcome_table(nominal, shifted, detectable, side), 0.05)
    assert set(out.outcome) == {wording}


def test_shifted_frame_changes_the_null_not_the_field(tmp_path, heads):
    df, _ = _run(tmp_path, heads, {20}, shifted={"far": "far.npz"})
    a = df[df.x == "A"]
    assert a.D.nunique() == 1
    assert a[a.frame == "nominal"].iloc[0].null_q975 != a[a.frame == "far"].iloc[0].null_q975


def test_outputs_contract_and_determinism(tmp_path, heads):
    df, out = _run(tmp_path, heads, {20})
    assert (out / "wpet_other_truths.csv").exists()
    prov = json.loads((out / "provenance.json").read_text())
    assert prov["tests"][0]["fields_sha256"] and prov["head_models"]["caudal"]["sha256"]
    assert df.mde.isna().all() and df.mde_note.str.startswith("not computed: ").all()
    assert {"A", "B", "mix_A_B", "rest_of_parcel"} <= set(pd.read_csv(out / "wpet_other_truths.csv").truth)
    again, _ = _run(tmp_path, heads, {20})
    pd.testing.assert_frame_equal(df, again)


def test_adding_a_test_leaves_other_streams_alone(tmp_path, heads):
    df, _ = _run(tmp_path, heads, {20})
    block = _study(tmp_path)["posthoc"]
    second = dict(block["wpet"]["tests"][0], name="t2")
    block["wpet"]["tests"].append(second)
    written = run_wpet(parse_wpet_config(block, tmp_path), tmp_path / "results2")
    both = pd.read_csv(written["chirp"], dtype={"groups": str})
    one = both[both.test == "t1"].reset_index(drop=True)
    assert np.allclose(one.null_q975, df.null_q975) and np.allclose(one.p, df.p)
    assert (both[both.test == "t1"].p_holm.to_numpy() >= one.p.to_numpy()).all()   # the family grew, so Holm can only rise


def test_whitening_file_recorded_and_shared_mice_flagged(tmp_path, heads):
    df, _ = _run(tmp_path, heads, {20}, whitening="fields.csv")
    assert df.whitening_shares_mice.all()
    assert set(df.whitening) == {"fields.csv"}


@pytest.mark.parametrize("change,match", [
    (dict(test_extra=dict(field="difference")), "difference field is refused"),
    (dict(test_extra=dict(bad=1)), "unknown keys"),
    (dict(test_extra=dict(source_model="tripole")), "source_model"),
    (dict(extra=dict(n_null=5)), "at least 100"),
    (dict(extra=dict(alpha=2)), "alpha"),
])
def test_config_refusals(tmp_path, change, match):
    with pytest.raises(PosthocConfigError, match=match):
        parse_wpet_config(_study(tmp_path, **change)["posthoc"], tmp_path)


def test_config_needs_a_shifted_frame_and_stated_whitening(tmp_path):
    block = _study(tmp_path)["posthoc"]
    block["wpet"]["shifted_head_models"] = {}
    with pytest.raises(PosthocConfigError, match="shifted frame"):
        parse_wpet_config(block, tmp_path)
    block = _study(tmp_path)["posthoc"]
    del block["wpet"]["tests"][0]["whitening"]
    with pytest.raises(PosthocConfigError, match="whitening must be stated"):
        parse_wpet_config(block, tmp_path)


def test_run_refuses_overlap_unknown_parcel_and_shifted_nominal(tmp_path, heads):
    hm = load_head_models(heads / "nominal.npz")
    _fields(tmp_path / "fields.csv", hm, {20}, seed=2)
    for name in ("nominal.npz", "shifted.npz"):
        (tmp_path / name).symlink_to(heads / name)
    over = _study(tmp_path)["posthoc"]
    over["wpet"]["tests"][0]["candidates"] = dict(A=["AA"], B=["AA1"])
    with pytest.raises(ValueError, match="overlap"):
        run_wpet(parse_wpet_config(over, tmp_path), tmp_path / "r")
    bad = _study(tmp_path)["posthoc"]
    bad["wpet"]["tests"][0]["parcel"] = "Nope"
    with pytest.raises(ValueError, match="not a parcel"):
        run_wpet(parse_wpet_config(bad, tmp_path), tmp_path / "r")
    swapped = _study(tmp_path, shifted={"z": "nominal.npz"})["posthoc"]
    with pytest.raises(ValueError, match="offset is 0"):
        run_wpet(parse_wpet_config(swapped, tmp_path), tmp_path / "r")


def test_cli_end_to_end(tmp_path, heads, monkeypatch, capsys):
    from source_analytics import cli
    hm = load_head_models(heads / "nominal.npz")
    _fields(tmp_path / "fields.csv", hm, {20}, seed=2)
    for name in ("nominal.npz", "shifted.npz"):
        (tmp_path / name).symlink_to(heads / name)
    study = _study(tmp_path)
    study.update(name="t", paths=dict(results="./res", analytics="./ana", localization="./loc"), subjects=[], groups={})
    (tmp_path / "study.yaml").write_text(yaml.safe_dump(study))
    monkeypatch.setattr("sys.argv", ["source-analytics", "posthoc", "wpet", "--study", str(tmp_path / "study.yaml"),
                                     "--out", str(tmp_path / "out")])
    cli.main()
    assert (tmp_path / "out/tables/chirp/wpet/wpet_hypotheses.csv").exists()
    assert "wpet: chirp" in capsys.readouterr().out
