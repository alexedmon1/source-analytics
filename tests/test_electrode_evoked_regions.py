"""electrode_evoked: epochs dropped by event name, the region summary, and its results spec.

Synthetic EEGLAB files (``scipy.io.savemat`` + a Fortran-ordered ``.fdt``), laid out
as EEGLAB writes them, so the loader, MNE and the module read the same bytes.

  1. ``exclude_events`` drops the epochs whose name matches, names an epoch as MNE
     does (several events joined by ``/``), keeps everything by default and on a
     recording with no matching names, and is resolved from ``electrode:`` with the
     analysis's own section winning;
  2. a region's value is the mean of its member electrodes present, with the count;
  3. the region hypothesis table carries the contract columns, one family per measure
     across the regions;
  4. a run writes the epochs table, the kept count as ``n_epochs``, both hypothesis
     tables, and an ``analysis.json`` that Lumière's checker passes.

Run: .venv/bin/python -m pytest tests/test_electrode_evoked_regions.py -q
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.io import savemat

from source_analytics.analyses._electrode_regions import (
    electrode_categories,
    electrode_counts,
    region_means,
)
from source_analytics.analyses._evoked_hypotheses import write_evoked_region_hypotheses
from source_analytics.analyses.electrode_evoked_analysis import ElectrodeEvokedAnalysis
from source_analytics.config import DesignSpec, Hypothesis, StudyConfig
from source_analytics.io.discovery import SubjectInfo
from source_analytics.io.electrode_loader import (
    load_eeglab_epochs,
    load_eeglab_set,
    normalize_patterns,
)

#: The six Jonak et al. (2020) regions of the 30-site mouse array
#: (source-localization's data/electrodes/mouse_array_regions.yaml).
JONAK = {
    "Left Frontal": ["E12", "E13", "E14", "E15"],
    "Right Frontal": ["E16", "E17", "E18", "E19"],
    "Left Medial": ["E7", "E8", "E9", "E10", "E11"],
    "Right Medial": ["E20", "E21", "E22", "E23", "E24"],
    "Left Posterior": ["E1", "E2", "E3", "E4", "E5", "E6"],
    "Right Posterior": ["E25", "E26", "E27", "E28", "E29", "E30"],
}
ARRAY = [f"E{i}" for i in range(1, 31)]

#: Contract columns every tabular hypothesis row carries (CLAUDE.md, output contract).
CONTRACT = ("n", "n_a", "n_b", "estimate", "SE", "df", "p_value", "q_value", "fdr_family",
            "effect_size", "effect_size_type", "effect_size_lcl", "effect_size_ucl",
            "mde", "mde_percent", "mde_power", "mde_alpha", "mde_note")


# ------------------------------------------------------------- EEGLAB files ---
def write_set(path: Path, data: np.ndarray, sfreq: float, names, ch_names=None,
              xmin: float = -0.1, epoch_struct: bool = True, wrapped: bool = True) -> Path:
    """An epoched EEGLAB .set/.fdt pair. ``data`` is (epochs, channels, samples); ``names``
    one event type per epoch, or a list of types for an epoch holding several events."""
    n_tr, n_ch, n_pts = data.shape
    ch_names = ch_names or [f"E{i + 1}" for i in range(n_ch)]
    chanlocs = np.zeros((1, n_ch), dtype=[("labels", "O"), ("X", "O"), ("Y", "O"), ("Z", "O"),
                                          ("type", "O")])
    for i, c in enumerate(ch_names):
        chanlocs[0, i] = (c, float(i), 0.0, 0.0, "EEG")
    lat0 = round(-xmin * sfreq) + 1
    events, epochs = [], []
    for k, nm in enumerate(names):
        types = nm if isinstance(nm, list) else [nm]
        idx = []
        for t in types:
            events.append((t, float(k * n_pts + lat0), k + 1))
            idx.append(len(events))
        if len(types) == 1:
            epochs.append((types[0], 0.0, float(idx[0])))
        else:
            epochs.append((np.array(types, dtype=object), np.zeros(len(types)), np.array(idx, float)))
    ev = np.zeros((1, len(events)), dtype=[("type", "O"), ("latency", "O"), ("epoch", "O")])
    for i, e in enumerate(events):
        ev[0, i] = e
    ep = np.zeros((1, len(epochs)), dtype=[("eventtype", "O"), ("eventlatency", "O"), ("event", "O")])
    for i, e in enumerate(epochs):
        ep[0, i] = e
    fdt = path.with_suffix(".fdt")
    np.transpose(data, (1, 2, 0)).astype(np.float32).ravel(order="F").tofile(fdt)
    eeg = {"setname": "synthetic", "filename": path.name, "srate": float(sfreq), "nbchan": n_ch,
           "pnts": n_pts, "trials": n_tr, "xmin": xmin, "xmax": xmin + (n_pts - 1) / sfreq,
           "data": fdt.name, "chanlocs": chanlocs, "event": ev,
           "epoch": ep if epoch_struct else np.array([]),
           "icawinv": np.array([]), "icasphere": np.array([]), "icaweights": np.array([]),
           "icaact": np.array([]), "times": np.array([]), "ref": "common", "urevent": np.array([]),
           "chaninfo": {"nosedir": "+X"}, "comments": ""}
    savemat(path, {"EEG": eeg} if wrapped else eeg, appendmat=False)
    return path


NAMES = ["stim", "dummy", "stim", "dummy_2", ["dummy", "stim"], ["stim", "dummy"]]
KEPT = [0, 2, 5]       # "stim/dummy" does not start with "dummy": kept, as MNE names it


@pytest.fixture
def labelled(tmp_path):
    rng = np.random.default_rng(0)
    data = rng.normal(size=(len(NAMES), 3, 50))
    data += np.arange(len(NAMES))[:, None, None]          # each epoch identifiable by its offset
    return write_set(tmp_path / "rec.set", data, 250.0, NAMES), data


# --------------------------------------------------------- 1. the loader ---
def test_default_keeps_every_epoch(labelled):
    path, data = labelled
    out = load_eeglab_epochs(path)
    assert len(out) == 4                                    # the signature callers already use
    assert np.allclose(out[0], data, atol=1e-5)
    *_, sel = load_eeglab_epochs(path, return_selection=True)
    assert (sel.n_total, sel.n_kept, sel.n_dropped, sel.patterns) == (6, 6, 0, ())


def test_exclude_events_drops_the_matching_epochs(labelled):
    path, data = labelled
    epochs, _, ch, n_pts, sel = load_eeglab_epochs(path, exclude_events=["dummy*"], return_selection=True)
    assert epochs.shape == (3, 3, 50) and n_pts == 50 and ch == ["E1", "E2", "E3"]
    assert np.allclose(epochs, data[KEPT], atol=1e-5)
    assert (sel.n_total, sel.n_kept, sel.n_dropped) == (6, 3, 3)
    assert sel.dropped_names == {"dummy": 1, "dummy_2": 1, "dummy/stim": 1}


def test_exact_pattern_and_several_patterns(labelled):
    path, _ = labelled
    *_, sel = load_eeglab_epochs(path, exclude_events=["dummy"], return_selection=True)
    assert sel.dropped_names == {"dummy": 1}               # fnmatch: no wildcard, whole name
    *_, sel = load_eeglab_epochs(path, exclude_events=["dummy", "*/dummy"], return_selection=True)
    assert sel.dropped_names == {"dummy": 1, "stim/dummy": 1}


def test_a_recording_without_dummy_epochs_keeps_them_all(tmp_path):
    data = np.random.default_rng(1).normal(size=(4, 2, 20))
    path = write_set(tmp_path / "clean.set", data, 250.0, ["stim"] * 4)
    epochs, *_, sel = load_eeglab_epochs(path, exclude_events=["dummy*"], return_selection=True)
    assert epochs.shape[0] == 4 and sel.n_dropped == 0 and sel.named


def test_names_from_the_event_list_when_the_file_has_no_epoch_struct(tmp_path, labelled):
    _, data = labelled
    path = write_set(tmp_path / "noepoch.set", data, 250.0, NAMES, epoch_struct=False)
    epochs, *_, sel = load_eeglab_epochs(path, exclude_events="dummy*", return_selection=True)
    assert np.allclose(epochs, data[KEPT], atol=1e-5) and sel.n_kept == 3


def test_unwrapped_set_files_are_read_too(tmp_path, labelled):
    _, data = labelled
    path = write_set(tmp_path / "flat.set", data, 250.0, NAMES, wrapped=False)
    epochs, *_ = load_eeglab_epochs(path, exclude_events=["dummy*"])
    assert np.allclose(epochs, data[KEPT], atol=1e-5)


def test_the_continuous_loader_drops_before_concatenating(labelled):
    path, data = labelled
    cont, _sfreq, _ch, _coords, sel = load_eeglab_set(path, exclude_events=["dummy*"], return_selection=True)
    assert cont.shape == (3, 3 * 50) and sel.n_kept == 3
    assert np.allclose(cont[:, 50:100], data[2], atol=1e-5)
    assert load_eeglab_set(path)[0].shape == (3, 6 * 50)


def test_dropping_every_epoch_is_an_error(labelled):
    path, _ = labelled
    with pytest.raises(ValueError, match="every one of its 6 epochs"):
        load_eeglab_epochs(path, exclude_events=["*"])


def test_patterns_from_config():
    assert normalize_patterns(None) == () and normalize_patterns([]) == ()
    assert normalize_patterns("dummy*") == ("dummy*",)
    assert normalize_patterns(["dummy*", "x"]) == ("dummy*", "x")


def test_the_same_epochs_as_the_mne_reference(labelled):
    """The reference rule (another project's sensor script) on MNE's reading of the file."""
    mne = pytest.importorskip("mne")
    path, _ = labelled
    ep = mne.read_epochs_eeglab(str(path), verbose="error")
    inv = {v: k for k, v in ep.event_id.items()}
    keep = np.flatnonzero([not inv[c].startswith("dummy") for c in ep.events[:, 2]])
    ours, *_ = load_eeglab_epochs(path, exclude_events=["dummy*"])
    assert list(keep) == KEPT
    assert np.allclose(ep.get_data()[keep], ours * 1e-6, atol=1e-11)   # MNE reads microvolts as volts


def _with_config(electrode=None, own=None, name="electrode_evoked"):
    a = ElectrodeEvokedAnalysis.__new__(ElectrodeEvokedAnalysis)
    raw = {name: own} if own is not None else {}
    a.config = SimpleNamespace(electrode=electrode or {}, raw=raw)
    return a


def test_exclude_events_resolution():
    assert _with_config()._exclude_events() == ()
    assert _with_config({"exclude_events": ["dummy*"]})._exclude_events() == ("dummy*",)
    # the analysis's own section wins, so [] there turns it off for one module
    assert _with_config({"exclude_events": ["dummy*"]}, {"exclude_events": []})._exclude_events() == ()
    assert _with_config({}, {"exclude_events": "x*"})._exclude_events() == ("x*",)


# ---------------------------------------------------------- 2. region means ---
def _electrode_rows(rng, subjects=("s1", "s2"), measures=("itc_40", "itc_40_debiased"), drop=()):
    rows = []
    for s in subjects:
        for m in measures:
            for ch in ARRAY:
                if (s, ch) in drop:
                    continue
                rows.append({"subject": s, "group": "WT", "channel": ch, "measure_name": m,
                             "measure_type": "itc" if m == "itc_40" else "itc_debiased",
                             "band_lo": 38.0, "band_hi": 42.0, "time_lo": 0.1, "time_hi": 0.35,
                             "value": float(rng.uniform()), "n_epochs": 12})
    return pd.DataFrame(rows)


def test_a_region_is_the_mean_of_its_electrodes():
    df = _electrode_rows(np.random.default_rng(2))
    reg = region_means(df, JONAK)
    assert len(reg) == 2 * 2 * 6
    assert list(dict.fromkeys(reg["region"])) == list(JONAK)
    for _, r in reg.iterrows():
        members = df[(df.subject == r.subject) & (df.measure_name == r.measure_name)
                     & df.channel.isin(JONAK[r.region])]
        assert r.value == pytest.approx(members.value.mean(), abs=1e-12)
        assert r.n_electrodes == r.n_electrodes_defined == len(JONAK[r.region])
        assert r.measure_type == members.measure_type.iloc[0] and r.n_epochs == 12


def test_a_missing_electrode_is_left_out_and_counted():
    rng = np.random.default_rng(3)
    df = _electrode_rows(rng, drop={("s1", "E12"), ("s1", "E13")})
    df.loc[(df.subject == "s2") & (df.channel == "E1"), "value"] = np.nan     # a bad value
    reg = region_means(df, JONAK)
    lf = reg[(reg.subject == "s1") & (reg.region == "Left Frontal") & (reg.measure_name == "itc_40")].iloc[0]
    want = df[(df.subject == "s1") & (df.measure_name == "itc_40") & df.channel.isin(["E14", "E15"])].value
    assert lf.value == pytest.approx(want.mean()) and (lf.n_electrodes, lf.n_electrodes_defined) == (2, 4)
    lp = reg[(reg.subject == "s2") & (reg.region == "Left Posterior") & (reg.measure_name == "itc_40")].iloc[0]
    assert lp.n_electrodes == 5 and np.isfinite(lp.value)
    counts = electrode_counts(reg).set_index(["region", "measure_name"])
    assert tuple(counts.loc[("Left Frontal", "itc_40")]) == (4, 2)
    assert tuple(counts.loc[("Right Frontal", "itc_40")]) == (4, 4)


def test_a_subject_with_none_of_a_regions_electrodes_has_no_row():
    df = _electrode_rows(np.random.default_rng(4), drop={("s1", c) for c in JONAK["Left Frontal"]})
    reg = region_means(df, JONAK)
    assert reg[(reg.subject == "s1") & (reg.region == "Left Frontal")].empty
    assert len(reg[(reg.subject == "s2") & (reg.region == "Left Frontal")]) == 2


def test_electrode_categories_from_the_study_config():
    assert electrode_categories(SimpleNamespace(raw={})) == {}
    cats = electrode_categories(SimpleNamespace(raw={"electrode_categories": {**JONAK, "Bad": 3}}))
    assert cats == JONAK


# --------------------------------------------------- 3. region hypotheses ---
GROUPS = ["WT", "KO"]


def _measure_rows(seed=5, n_per_group=6):
    """KO > WT on itc_40 over the Left Frontal electrodes only."""
    rng = np.random.default_rng(seed)
    rows = []
    for g in GROUPS:
        for i in range(n_per_group):
            for m in ("itc_40", "itc_40_debiased"):
                for ch in ARRAY:
                    val = 0.4 + rng.normal(0, 0.05)
                    if g == "KO" and m == "itc_40" and ch in JONAK["Left Frontal"]:
                        val += 0.15
                    rows.append({"subject": f"{g}_{i}", "group": g, "channel": ch, "measure_name": m,
                                 "measure_type": "itc", "band_lo": 38.0, "band_hi": 42.0,
                                 "time_lo": 0.1, "time_hi": 0.35, "value": val, "n_epochs": 40})
    return rows


def _analysis(tmp_path, rows, hyps=None):
    spec = DesignSpec(factor="group", reference="WT", levels=GROUPS,
                      hypotheses=hyps or [Hypothesis(name="genotype", kind="contrast",
                                                     weights={"KO": 1.0, "WT": -1.0})])
    tbl = tmp_path / "tables"
    tbl.mkdir(parents=True, exist_ok=True)
    return SimpleNamespace(name="electrode_evoked", config=SimpleNamespace(design_spec=spec, bands={}),
                           tbl_dir=tbl, output_dir=tmp_path, _selection={}, _measure_rows=rows)


def test_the_region_table_carries_the_contract_columns(tmp_path):
    an = _analysis(tmp_path, _measure_rows())
    out = write_evoked_region_hypotheses(an, JONAK, spatial_col="channel",
                                         measures_csv="electrode_evoked_measures.csv")
    df = pd.read_csv(tmp_path / "tables" / "electrode_evoked_region_hypotheses.csv")
    assert len(df) == len(out) == 2 * 6
    for col in (*CONTRACT, "n_electrodes", "n_electrodes_min"):
        assert col in df.columns, col
    assert set(df.spatial) == set(JONAK)
    assert (df.n == 12).all() and (df.n_a == 6).all() and (df.n_b == 6).all()
    assert df.mde.notna().all() and (df.mde_note.isna() | (df.mde_note == "")).all()
    assert (df.effect_size_lcl < df.effect_size).all() and (df.effect_size < df.effect_size_ucl).all()
    assert (df.n_electrodes == df.spatial.map(lambda r: len(JONAK[r]))).all()
    cols = list(df.columns)
    assert cols[cols.index("measure_name") + 1: cols.index("measure_name") + 3] == ["n_electrodes",
                                                                                   "n_electrodes_min"]


def test_each_measure_is_one_family_across_the_regions(tmp_path):
    an = _analysis(tmp_path, _measure_rows())
    write_evoked_region_hypotheses(an, JONAK, spatial_col="channel",
                                   measures_csv="electrode_evoked_measures.csv")
    df = pd.read_csv(tmp_path / "tables" / "electrode_evoked_region_hypotheses.csv")
    assert (df.groupby("measure_name").fdr_family.nunique() == 1).all()
    assert df.fdr_family.nunique() == 2 and df.fdr_family.str.contains(r"\[6\]").all()
    hit = df[(df.measure_name == "itc_40") & (df.spatial == "Left Frontal")].iloc[0]
    assert hit.significant and hit.estimate > 0 and hit.group_a == "KO"
    others = df[(df.measure_name == "itc_40") & (df.spatial != "Left Frontal")]
    assert not others.significant.any()


def test_the_region_test_is_the_test_of_the_region_means(tmp_path):
    """The planted region's estimate is the KO-WT difference of the subjects' region means."""
    rows = _measure_rows()
    an = _analysis(tmp_path, rows)
    write_evoked_region_hypotheses(an, JONAK, spatial_col="channel",
                                   measures_csv="electrode_evoked_measures.csv")
    df = pd.read_csv(tmp_path / "tables" / "electrode_evoked_region_hypotheses.csv")
    el = pd.DataFrame(rows)
    sub = el[(el.measure_name == "itc_40") & el.channel.isin(JONAK["Left Frontal"])]
    per_subject = sub.groupby(["subject", "group"]).value.mean().groupby("group").mean()
    hit = df[(df.measure_name == "itc_40") & (df.spatial == "Left Frontal")].iloc[0]
    assert hit.estimate == pytest.approx(per_subject["KO"] - per_subject["WT"], abs=1e-12)


def test_no_regions_or_no_hypotheses_write_nothing(tmp_path):
    an = _analysis(tmp_path, _measure_rows())
    assert write_evoked_region_hypotheses(an, {}, spatial_col="channel", measures_csv="x.csv") is None
    an.config.design_spec.hypotheses = []
    assert write_evoked_region_hypotheses(an, JONAK, spatial_col="channel", measures_csv="x.csv") is None
    assert not (tmp_path / "tables" / "electrode_evoked_region_hypotheses.csv").exists()


# ------------------------------------------------------------ 4. a run ---
SFREQ, N_PTS = 250.0, 125


def _study(tmp_path, *, exclude=("dummy*",), regions=True, n_per_group=3):
    """KO and WT recordings on the 30-site array: 12 phase-locked 40 Hz epochs and 8 'dummy'
    epochs of random phase each, the KO response larger."""
    rng = np.random.default_rng(11)
    t = np.arange(N_PTS) / SFREQ - 0.1
    eeg_dir = tmp_path / "eeg"
    eeg_dir.mkdir(parents=True)
    roster, subjects = [], []
    for g, amp in (("WT", 0.6), ("KO", 1.0)):
        for i in range(n_per_group):
            sid = f"{g}{i}"
            ep = rng.normal(0, 1, (20, len(ARRAY), N_PTS))
            ep[:12] += amp * np.sin(2 * np.pi * 40 * t)
            ep[12:] += amp * np.sin(2 * np.pi * 40 * t[None, None, :] + rng.uniform(0, 2 * np.pi, (8, 1, 1)))
            write_set(eeg_dir / f"{sid}.set", ep, SFREQ, ["stim"] * 12 + ["dummy"] * 8, ch_names=ARRAY)
            roster.append({"subject_id": sid, "group": g, "eeg_filename": f"{sid}.set", "eeg_dir": str(eeg_dir)})
            subjects.append(SubjectInfo(sid, g, tmp_path / g / sid, tmp_path / g / sid))
    pd.DataFrame(roster).to_csv(tmp_path / "roster.csv", index=False)
    electrode = {"subject_roster": str(tmp_path / "roster.csv")}
    if exclude:
        electrode["exclude_events"] = list(exclude)
    evoked = {"epoch_samples": N_PTS, "sfreq": SFREQ, "baseline": [-0.1, 0.0],
              "tf_params": {"freq_range": [38, 42], "n_cycles": 7},
              "measures": [{"name": "itc_40", "type": "itc", "band": [38, 42], "time_window": [0.1, 0.35]},
                           {"name": "itc_40_debiased", "type": "itc_debiased", "band": [38, 42],
                            "time_window": [0.1, 0.35]}]}
    raw = {"name": "synthetic", "groups": {"WT": "WT", "KO": "KO"}, "group_order": ["WT", "KO"],
           "electrode": electrode, "evoked": evoked,
           "design": {"factor": "group", "reference": "WT", "levels": ["WT", "KO"]},
           "hypotheses": [{"name": "genotype", "kind": "contrast", "label": "KO vs WT", "role": "phenotype",
                           "weights": {"KO": 1, "WT": -1}}]}
    if regions:
        raw["electrode_categories"] = JONAK
    cfg = StudyConfig(name="synthetic", output_dir=tmp_path / "analytics", results_dir=tmp_path / "results",
                      groups=raw["groups"], group_order=raw["group_order"], group_colors={}, bands={},
                      roi_categories={}, discovery={}, electrode=electrode, evoked=evoked,
                      design_spec=DesignSpec.from_dict(raw), raw=raw, paradigm_name="assr40")
    out = tmp_path / "analytics" / "assr40" / "electrode_evoked"
    (out / "data").mkdir(parents=True)
    return ElectrodeEvokedAnalysis(cfg, out), subjects


STEPS = {"process", "aggregate", "statistics"}


def test_a_run_drops_the_dummy_epochs_and_records_it(tmp_path):
    a, subjects = _study(tmp_path)
    a.run(subjects, steps=STEPS)
    data = a.output_dir / "data"
    epochs = pd.read_csv(data / "electrode_evoked_epochs.csv")
    assert len(epochs) == 6
    assert (epochs.n_epochs_file == 20).all() and (epochs.n_epochs_kept == 12).all()
    assert (epochs.n_epochs_dropped == 8).all() and (epochs.exclude_events == "dummy*").all()
    assert (epochs.dropped_names == "dummy=8").all()
    measures = pd.read_csv(data / "electrode_evoked_measures.csv")
    assert (measures.n_epochs == 12).all()                  # the kept count

    region = pd.read_csv(data / "electrode_evoked_region_measures.csv")
    assert len(region) == 6 * 6 * 2
    one = region[(region.subject == "KO_KO0") & (region.region == "Right Medial")
                 & (region.measure_name == "itc_40")].iloc[0]
    members = measures[(measures.subject == "KO_KO0") & (measures.measure_name == "itc_40")
                       & measures.channel.isin(JONAK["Right Medial"])]
    assert one.value == pytest.approx(members.value.mean()) and one.n_electrodes == 5


def test_without_exclusion_the_dummy_epochs_dilute_itc(tmp_path):
    kept, subjects = _study(tmp_path / "kept")
    kept.run(subjects, steps={"process", "aggregate"})
    every, subjects = _study(tmp_path / "every", exclude=())
    every.run(subjects, steps={"process", "aggregate"})
    m_kept = pd.read_csv(kept.output_dir / "data" / "electrode_evoked_measures.csv")
    m_every = pd.read_csv(every.output_dir / "data" / "electrode_evoked_measures.csv")
    assert (m_every.n_epochs == 20).all()
    ep = pd.read_csv(every.output_dir / "data" / "electrode_evoked_epochs.csv")
    assert (ep.n_epochs_dropped == 0).all() and ep.exclude_events.isna().all()
    itc = lambda m: m[m.measure_name == "itc_40"].value.mean()
    assert itc(m_kept) > itc(m_every) + 0.1


def test_a_run_writes_both_tables_and_a_conforming_analysis_json(tmp_path):
    lumiere = pytest.importorskip("lumiere")
    a, subjects = _study(tmp_path)
    a.run(subjects, steps=STEPS)
    tbl = Path(a.tbl_dir)
    el = pd.read_csv(tbl / "electrode_evoked_hypotheses.csv")
    reg = pd.read_csv(tbl / "electrode_evoked_region_hypotheses.csv")
    assert len(el) == 30 * 2 and len(reg) == 6 * 2
    for col in CONTRACT:
        assert col in el.columns and col in reg.columns, col
    assert (reg[reg.measure_name == "itc_40"].estimate > 0).all()

    (rep,) = lumiere.check(tbl)
    assert rep.ok and not rep.warnings, (rep.errors, rep.warnings)
    doc = json.loads((tbl / "analysis.json").read_text())
    assert doc["id"] == "eeg/sensor/evoked/assr40" and doc["domain"] == "evoked"
    assert doc["measures"] == ["itc"]
    assert [t["path"] for t in doc["tables"]] == ["electrode_evoked_hypotheses.csv",
                                                  "electrode_evoked_region_hypotheses.csv"]
    assert [bool(t.get("headline")) for t in doc["tables"]] == [False, True]
    design = doc["design"]
    assert design["n"] == 6 and design["groups"] == {"KO": 3, "WT": 3}
    assert [d["kind"] for d in design["measure_definitions"]] == ["itc", "itc_debiased"]
    assert design["measure_definitions"][0]["band_hz"] == [38.0, 42.0]
    assert design["regions"] == JONAK
    assert design["epochs"]["exclude_events"] == ["dummy*"]
    assert design["epochs"]["dropped_total"] == 48 and design["epochs"]["kept_per_recording"]["min"] == 12
    assert "dummy*" in doc["description"] and "Left Frontal" in doc["description"]
    assert any("Debiased ITC" in c for c in doc["caveats"])

    cols = json.loads((tbl / "electrode_evoked_region_hypotheses.json").read_text())
    assert cols["spatial"]["ElementName"] == "region"
    assert set(cols["measure_name"]["Levels"]) == {"itc_40", "itc_40_debiased"}
    assert "n_electrodes_min" in cols
    assert json.loads((tbl / "electrode_evoked_hypotheses.json").read_text())["spatial"]["ElementName"] == "electrode"

    cli = shutil.which("lumiere")
    if cli:                                            # the installed command, when there is one
        res = subprocess.run([cli, "check", str(tbl)], capture_output=True, text=True, check=False)
        assert res.returncode == 0, res.stdout + res.stderr


def test_without_regions_the_electrode_table_is_the_headline(tmp_path):
    lumiere = pytest.importorskip("lumiere")
    a, subjects = _study(tmp_path, regions=False, exclude=())
    a.run(subjects, steps=STEPS)
    tbl = Path(a.tbl_dir)
    assert not (tbl / "electrode_evoked_region_hypotheses.csv").exists()
    assert not (a.output_dir / "data" / "electrode_evoked_region_measures.csv").exists()
    (rep,) = lumiere.check(tbl)
    assert rep.ok, rep.errors
    doc = json.loads((tbl / "analysis.json").read_text())
    assert [t["path"] for t in doc["tables"]] == ["electrode_evoked_hypotheses.csv"]
    assert doc["tables"][0]["headline"] and "regions" not in doc["design"]
    assert doc["design"]["epochs"]["exclude_events"] == []


def test_statistics_alone_reads_the_saved_measures(tmp_path):
    a, subjects = _study(tmp_path)
    a.run(subjects, steps={"process", "aggregate"})
    tbl = Path(a.tbl_dir)
    assert not (tbl / "electrode_evoked_region_hypotheses.csv").exists()
    again = ElectrodeEvokedAnalysis(a.config, a.output_dir)      # nothing in memory
    again.run([], steps={"statistics"})
    reg = pd.read_csv(tbl / "electrode_evoked_region_hypotheses.csv")
    assert len(reg) == 12 and (reg.n_electrodes == reg.n_electrodes_min).all()
