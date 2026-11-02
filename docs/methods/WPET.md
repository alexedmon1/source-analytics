# The within-parcel exclusion test (WPET)

`source-analytics posthoc wpet --study study.yaml [--out DIR]`

## 1. What it is

WPET(X | P, others): is this electrode field consistent with structure X alone, inside parcel P, tested against the named
other structures? **It can exclude a structure. It cannot name one.** Passing over X says nothing about which of the others is
the source. It is a post-hoc test on an existing field, not a map, not a parcel test and not a structure label.

A 30-electrode skull array carries about 16-23 spatial degrees of freedom, so a parcel is normally as far as a location goes.
This test exists because a restricted question (X, or these others?) can sometimes be answered where a location cannot.

## 2. Inputs

- **Head models**: source-localization's export (`python -m source_localization.validation.head_ensemble`), once nominal
  and at least once at a registration error (`--offset-mm`). Every run reports a shifted frame.
- **Fields**: a CSV with `subject`, `group` and one column per channel, one field per mouse, already aligned across mice. How
  the fields were derived, from which mice, and whether those mice informed the test is the user's to state.
- **Whitening**: a second fields file, or `none`; it must be stated. Its within-group residuals give an OAS covariance in the
  average-reference space. It should come from mice not being tested; `whitening_shares_mice` says when it does not.

Settings live in the study YAML's `posthoc.wpet` block (`posthoc/config.py`). All declared tests always run together, so
choosing tests cannot shrink a Holm family.

## 3. Statistics

- **Field.** The mean of the selected mice's fields. **Configurations.** A mirrored pair (labelled by its right-side
  position) or one dipole, free moments, least squares under the nominal head model. A position with an invalid CCFv3 id
  belongs to no candidate.
- **D** = unexplained share under the best X configuration, minus the same under the best comparison configuration. D > 0
  favours the comparison, but its reference is the null, which is not centred on 0: `side` is `away_from_x` when D lies above the
  null's median. With two candidates D for one is minus D for the other.
- **Null**: D when X alone is the truth. Each draw takes a head model other than the nominal one, a random X configuration,
  random moments, and the residuals of the tested mice (each mouse minus its group mean, variance restored, resampled over
  mice into a group mean). The source's size is set so the simulated field has the real field's power, with the background's
  mean power subtracted. A shifted frame draws from the shifted head models and fits under the nominal, so it changes the null
  and never the observed D.
- **p** is two-sided and empirical, floor `2/(n_null+1)`. **Holm** runs over all declared tests, per candidate and frame.
- **Interval**: percentile bootstrap of D over mice within group, a precision for D. D's reference is its null, not 0.
- **Detection**: the field's power must exceed the 95th percentile of the background's. Otherwise nothing is tested.

## 4. Wording

| Outcome | Wording |
|---|---|
| Holm-adjusted p below alpha, away from X, in the nominal frame and every shifted frame | "X alone excluded" |
| The same in the nominal frame only | "X alone excluded in the nominal frame, not at a registration error of N mm" |
| Otherwise, including outside the null on X's side | "X alone not excluded" |
| Field not detected | "not tested: field not detected above the background" |

Never "the source is in Y", even when Y is the only candidate left. A D outside the null on X's side has `side = toward_x`
and is reported, not read as support for X.

## 5. Difference fields are refused

A KO-WT difference field is a smaller signal on the same between-mouse noise. In simulation from real residuals (Sentinel
groups 1 and 6; surface-evoked troubleshooting log 83), with a detection gate, false exclusion was about 5% and noise or head-model
placement alone 1-5%, but at the real KO/WT ratios the test found a true SC difference 19-33% of the time, and 5-10%
unwhitened. "Not excluded" would then say almost nothing. Test each group's response field instead.

## 6. Output

`tables/<paradigm>/wpet/`:

- `wpet_hypotheses.csv`: one row per test, candidate and frame: D, interval, null range, `p`, `p_holm`, `side`, `snr`,
  `detectable`, the share of head models whose D lies outside the null on each side, `excluded_in_frame`, `outcome`. MDE columns
  carry the "not computed" note, since this is an exclusion test against a simulated null.
- `wpet_other_truths.csv`: D's range and how often it leaves X's null, when the truth is each candidate (the row with the truth
  a comparison is the test's power at this field's size), an equal mix of the first two, the rest of the parcel, or a declared
  other truth. `rate_above_null` uses X's unadjusted 95% range.
- `provenance.json`: settings, versions and the SHA-256 of every input.

## 7. What it does not do

- **The outcome can depend on the whitener**, so the whitener is fixed before the field is read and an unwhitened run reported
  beside it. On discovery mice (log 84), the WT ASSR and chirp results excluded X at a 0.5 mm error when whitened and not when
  unwhitened, and one KO result changed with which mice supplied the whitener.
- The null's moments are random and one head model serves the whole group; neither the real moments nor mouse-by-mouse
  placement are modelled.
- A registration error is only covered as far as the shifted files declare it.
- Latency is not modelled: a field is one pattern.
