"""D10 step 4b: band power from summed component power (source-localization 0.9.14, decision D6).

From 0.9.14 the signed series is each source's projection on one fixed direction, so roi_psd and roi_aperiodic
take spectra of the x, y and z component series (step6_roi_timeseries_vector.pkl) and sum them, as
source-localization's study analyze does. The pooling check compares inverse.signed_orientation.
"""

from __future__ import annotations

import json
import pickle

import numpy as np
import pandas as pd
import pytest
from test_run_records import _analysis, _config, _run, _subjects

from source_analytics.io.loader import SubjectLoader
from source_analytics.io.run_manifest import COHORT_FIELDS, COMPONENT_FILE, read_run_manifest
from source_analytics.spectral.component_power import (
    band_power_from,
    band_power_series_setting,
    collapse_components,
    expand_components,
)
from source_analytics.spectral.epoch_sampler import sample_roi_epochs
from source_analytics.spectral.psd import compute_psd_multiroi

STD = "step5_inverse_standardisation.json"
FREE = {"method": "sLORETA", "orientation": "free", "inverse_standardisation": "per-source-v1"}


def _free(signed_orientation=None, **kw):
    inv = {"signed_orientation": signed_orientation} if signed_orientation else None
    return _config(orientation="free", source_type="volume", inverse=inv, **kw)


# ------------------------------------------------------------ the run record ---

class TestSignedOrientation:
    def test_in_the_pooling_check(self):
        assert "signed_orientation" in {attr for attr, _ in COHORT_FIELDS}

    def test_record_wins(self, tmp_path):
        m = read_run_manifest(_run(tmp_path, "a", _free("per_epoch_variance", version="0.9.14"),
                                   records={STD: {**FREE, "signed_orientation": "leadfield"}}))
        assert m.signed_orientation == "leadfield"

    def test_record_before_0914_reads_per_epoch_variance(self, tmp_path):
        m = read_run_manifest(_run(tmp_path, "a", _free(version="0.9.13"), records={STD: FREE}))
        assert m.signed_orientation == "per_epoch_variance"

    def test_configuration_without_record(self, tmp_path):
        m = read_run_manifest(_run(tmp_path, "a", _free("leadfield", version="0.9.14")))
        assert m.signed_orientation == "leadfield"

    @pytest.mark.parametrize("snapshot, records", [
        (_config(), None),                                                       # fixed orientation
        (_free(sampling="monte_carlo"), None),                                   # Monte Carlo
        (_free(version="0.9.14"), {STD: {**FREE, "signed_orientation": "n/a (one component)"}}),
    ])
    def test_not_applicable_is_none(self, tmp_path, snapshot, records):
        assert read_run_manifest(_run(tmp_path, "a", snapshot, records=records)).signed_orientation is None

    def test_beamformer_is_none(self, tmp_path):
        snap = _free()
        snap["config"]["inverse"]["method"] = "LCMV"
        assert read_run_manifest(_run(tmp_path, "a", snap)).signed_orientation is None

    def test_mixed_study_is_refused_naming_the_setting(self, tmp_path):
        subjects = _subjects(tmp_path, [
            ("sub-1", {"snapshot": _free(version="0.9.13"), "records": {STD: FREE}}),
            ("sub-2", {"snapshot": _free("leadfield", version="0.9.14"),
                       "records": {STD: {**FREE, "signed_orientation": "leadfield"}}})])
        with pytest.raises(ValueError, match="signed series orientation"):
            _analysis()._check_cohort_homogeneous(subjects)

    def test_0914_run_with_the_old_rule_pools_with_0913(self, tmp_path):
        subjects = _subjects(tmp_path, [
            ("sub-1", {"snapshot": _free(version="0.9.13"), "records": {STD: FREE}}),
            ("sub-2", {"snapshot": _free("per_epoch_variance", version="0.9.14"),
                       "records": {STD: {**FREE, "signed_orientation": "per_epoch_variance"}}})])
        _analysis()._check_cohort_homogeneous(subjects)

    def test_provenance(self, tmp_path):
        from source_analytics.provenance import _localization

        m = read_run_manifest(_run(tmp_path, "a", _free("leadfield", version="0.9.14")))
        assert _localization({"a": m}, 1)["signed_orientation"] == "leadfield"


# ------------------------------------------------------------------ the method ---

SFREQ = 250.0


def _sines(n=5000, seed=0):
    """x, y, z components with power at 10, 20 and 40 Hz, and a signed series that is x alone."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / SFREQ
    comp = np.stack([np.sin(2 * np.pi * f * t) * a for f, a in ((10, 1.0), (20, 0.7), (40, 0.4))])
    return comp + 0.05 * rng.standard_normal(comp.shape)


class TestMethod:
    def test_setting(self):
        assert band_power_series_setting({}) == "component_sum"
        assert band_power_series_setting({"band_power_series": "Signed"}) == "signed"
        with pytest.raises(ValueError, match="band_power_series"):
            band_power_series_setting({"band_power_series": "magnitude"})

    def test_from(self):
        assert band_power_from(3, 0) == "signed"
        assert band_power_from(3, 3) == "components"
        assert band_power_from(3, 1) == "components where available"

    def test_summed_spectrum_is_the_sum_of_the_component_spectra(self):
        comp = _sines()
        roi_ts = {"A": comp[0], "B": comp[1]}
        expanded, n = expand_components(roi_ts, {"A": comp})
        assert n == 1 and list(expanded)[-1] == "B"
        summed = collapse_components(compute_psd_multiroi(expanded, SFREQ))
        each = compute_psd_multiroi({str(i): c for i, c in enumerate(comp)}, SFREQ)
        np.testing.assert_allclose(summed["A"][1], sum(p for _f, p in each.values()))
        np.testing.assert_array_equal(summed["B"][1], compute_psd_multiroi({"B": comp[1]}, SFREQ)["B"][1])
        assert list(summed) == ["A", "B"]

    def test_signed_series_misses_the_perpendicular_power(self):
        comp = _sines()
        summed = collapse_components(compute_psd_multiroi(expand_components({"A": comp[0]}, {"A": comp})[0], SFREQ))
        signed = compute_psd_multiroi({"A": comp[0]}, SFREQ)
        f = summed["A"][0]
        at40 = np.argmin(np.abs(f - 40))
        assert summed["A"][1][at40] > 50 * signed["A"][1][at40]

    def test_mismatched_lengths_raise(self):
        with pytest.raises(ValueError, match="do not match"):
            expand_components({"A": np.zeros(100)}, {"A": np.zeros((3, 90))})

    @pytest.mark.parametrize("n_bootstrap", [1, 3])
    def test_epoch_windows_do_not_depend_on_the_extra_rows(self, n_bootstrap):
        """Exactness: a run without components gives the same numbers as before this change."""
        comp = _sines(n=SFREQ * 40)
        roi_ts = {"A": comp[0], "B": comp[1]}
        expanded, _ = expand_components(roi_ts, {"A": comp})
        kw = dict(epoch_duration_sec=2.0, n_epochs=5, seed=7, n_bootstrap=n_bootstrap)
        before = sample_roi_epochs(roi_ts, SFREQ, **kw)
        after = sample_roi_epochs(expanded, SFREQ, **kw)
        for b, a in zip(before, after, strict=True):
            np.testing.assert_array_equal(b["B"], a["B"])
            # x component is the signed series here, so its windows must match A's
            np.testing.assert_array_equal(b["A"], a["A\x1f0"])


# ------------------------------------------------------------------ the loader ---

class TestLoader:
    def test_component_file(self, tmp_path):
        data = _run(tmp_path, "a")
        with open(data / COMPONENT_FILE, "wb") as f:
            pickle.dump({"Auditory_L": np.zeros((3, 100)), "Auditory_R": np.zeros((1, 100)),
                         "Thalamus_L": None}, f)
        loader = SubjectLoader(data)
        assert loader.has_component_series()
        assert list(loader.load_component_series()) == ["Auditory_L"]       # one component: signed series
        assert loader.load_component_series(rois=["Auditory_R"]) == {}

    def test_no_component_file(self, tmp_path):
        loader = SubjectLoader(_run(tmp_path, "a"))
        assert not loader.has_component_series() and loader.load_component_series() == {}


# --------------------------------------------------------------- the modules ---

def _add_components(study_dir, subjects=None, scale_y=0.8):
    """Write a component file beside each subject's signed series: x = signed, y = scaled copy at 40 Hz, z noise."""
    for data_dir in sorted(study_dir.glob("*/*/data")):
        if subjects is not None and data_dir.parent.name not in subjects:
            continue
        with open(data_dir / "step6_roi_timeseries_signed.pkl", "rb") as f:
            signed = pickle.load(f)
        rng = np.random.default_rng(1)
        comps = {}
        for roi, ts in signed.items():
            t = np.arange(len(ts)) / 500.0
            y = scale_y * np.sin(2 * np.pi * 40 * t)
            z = 0.1 * rng.standard_normal(len(ts))
            comps[roi] = np.stack([ts, y, z]).astype(np.float32)
        with open(data_dir / COMPONENT_FILE, "wb") as f:
            pickle.dump(comps, f)


def _run_module(sample_config_yaml, name, raw=None):
    from source_analytics.config import StudyConfig
    from source_analytics.core import StudyAnalyzer

    config = StudyConfig.from_yaml(sample_config_yaml)
    config.raw.update(raw or {})
    StudyAnalyzer(config).run_analysis(name, steps={"process", "aggregate"})
    return config.output_dir / name


class TestModules:
    def test_roi_psd_sums_components(self, sample_config_yaml, synthetic_study_dir):
        signed_dir = _run_module(sample_config_yaml, "roi_psd")
        before = pd.read_csv(signed_dir / "data" / "band_power.csv")
        rec = pd.read_csv(signed_dir / "data" / "band_power_series.csv")
        assert set(rec["band_power_from"]) == {"signed"} and set(rec["band_power_series"]) == {"component_sum"}

        _add_components(synthetic_study_dir)
        after_dir = _run_module(sample_config_yaml, "roi_psd")
        after = pd.read_csv(after_dir / "data" / "band_power.csv")
        rec = pd.read_csv(after_dir / "data" / "band_power_series.csv")
        assert set(rec["band_power_from"]) == {"components"}
        assert (rec["n_parcels_from_components"] == rec["n_parcels"]).all()
        assert set(after.columns) == set(before.columns)                 # the R contract is unchanged
        key = ["subject", "roi", "band"]
        m = before.merge(after, on=key, suffixes=("_signed", "_sum"))
        assert (m["absolute_sum"] >= m["absolute_signed"] - 1e-9).all()
        gamma = m[m["band"].str.lower().str.contains("gamma")]
        assert (gamma["absolute_sum"] > gamma["absolute_signed"] + 3).any()   # the 40 Hz y component, in dB

    def test_opt_out_reproduces_the_signed_numbers(self, sample_config_yaml, synthetic_study_dir):
        before = pd.read_csv(_run_module(sample_config_yaml, "roi_psd") / "data" / "band_power.csv")
        _add_components(synthetic_study_dir)
        out = _run_module(sample_config_yaml, "roi_psd", raw={"band_power_series": "signed"})
        pd.testing.assert_frame_equal(before, pd.read_csv(out / "data" / "band_power.csv"))
        assert set(pd.read_csv(out / "data" / "band_power_series.csv")["band_power_from"]) == {"signed"}

    def test_roi_aperiodic_uses_components(self, sample_config_yaml, synthetic_study_dir):
        _add_components(synthetic_study_dir)
        out = _run_module(sample_config_yaml, "roi_aperiodic")
        assert set(pd.read_csv(out / "data" / "band_power_series.csv")["band_power_from"]) == {"components"}

    def test_roi_signature_sums_components(self, sample_config_yaml, synthetic_study_dir):
        """d991: roi_signature's features follow roi_psd. Exactness first: components [signed, 0, 0] give the signed
        features exactly (the extra rows move no epoch window); then a real 40 Hz y component raises gamma."""
        feats = lambda d: pd.read_csv(d / "data" / "roi_signature_features.csv")   # noqa: E731
        signed = feats(_run_module(sample_config_yaml, "roi_signature"))
        _add_components(synthetic_study_dir, scale_y=0.0)
        for data_dir in synthetic_study_dir.glob("*/*/data"):                # z = 0 too: x alone is the signal
            with open(data_dir / COMPONENT_FILE, "rb") as f:
                comps = pickle.load(f)
            with open(data_dir / COMPONENT_FILE, "wb") as f:
                pickle.dump({r: np.stack([c[0], 0 * c[1], 0 * c[2]]) for r, c in comps.items()}, f)
        out = _run_module(sample_config_yaml, "roi_signature")
        rec = pd.read_csv(out / "data" / "band_power_series.csv")
        assert set(rec["band_power_from"]) == {"components"}
        pd.testing.assert_frame_equal(signed, feats(out), rtol=1e-6)        # float32 component file

        _add_components(synthetic_study_dir)
        summed = feats(_run_module(sample_config_yaml, "roi_signature"))
        m = signed.merge(summed, on=["subject", "roi", "band"], suffixes=("_signed", "_sum"))
        gamma = m[m["band"].str.lower().str.contains("gamma")]
        assert (gamma["relative_sum"] > gamma["relative_signed"]).all()
        opt_out = feats(_run_module(sample_config_yaml, "roi_signature", raw={"band_power_series": "signed"}))
        pd.testing.assert_frame_equal(signed, opt_out)

    def test_roi_signature_refuses_mixed_component_files(self, sample_config_yaml, synthetic_study_dir):
        _add_components(synthetic_study_dir, subjects={"subj_000"})
        with pytest.raises(ValueError, match="component series"):
            _run_module(sample_config_yaml, "roi_signature")

    def test_mixed_component_files_are_refused(self, sample_config_yaml, synthetic_study_dir):
        _add_components(synthetic_study_dir, subjects={"subj_000"})
        with pytest.raises(ValueError, match="component series"):
            _run_module(sample_config_yaml, "roi_psd")
        _run_module(sample_config_yaml, "roi_psd", raw={"band_power_series": "signed"})   # the way out

    def test_summary_note_and_provenance(self, tmp_path):
        a = _analysis()
        a.output_dir = tmp_path
        (tmp_path / "data").mkdir()
        a._band_power_rows = [
            {"subject": f"G_s{i}", "group": "G", "band_power_series": "component_sum", "band_power_from": src,
             "n_parcels": 3, "n_parcels_from_components": 3 if src == "components" else 0}
            for i, src in enumerate(["components", "components", "signed"])]
        a._write_band_power_record()
        (tmp_path / "ANALYSIS_SUMMARY.md").write_text("# roi_psd\n")
        a._append_summary_notes()
        a._append_summary_notes()                                            # once only
        text = (tmp_path / "ANALYSIS_SUMMARY.md").read_text()
        assert text.count("## Band power series") == 1
        assert "for 2 subjects" in text and "for 1 subject " in text
        extra = a._provenance_extra()
        assert extra == {"band_power_series": {"setting": "component_sum",
                                               "from": {"components": 2, "signed": 1}}}

        from source_analytics.results_spec import band_power_caveats
        (note,) = band_power_caveats(extra)
        assert "(2 subjects)" in note and "predate" in note
        assert band_power_caveats({}) == []
        json.dumps(extra)
