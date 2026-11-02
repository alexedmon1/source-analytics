"""The study YAML's ``posthoc:`` block. Everything that changes a number is here, fixed before a field is read.

    posthoc:
      wpet:
        head_models: heads/nominal.npz          # source-localization's export; relative to the study YAML
        shifted_head_models:                    # the same export at a registration error; at least one
          rostral_0p5: heads/rostral_0p5.npz
        n_null: 2000
        n_boot: 2000
        alpha: 0.05
        seed: 20261030
        tests:
          - name: chirp_tectum
            paradigm: chirp
            fields: fields/chirp_heldout.csv    # subject, group, one column per channel: one aligned field per mouse
            groups: [6]                         # the mice whose average is tested; default: every row
            field: response                     # a difference field is refused (docs/methods/WPET.md section 5)
            parcel: Brainstem_Tectum
            candidates: {IC: [IC], SC: [SCs, SCm]}   # candidate: CCFv3 acronyms, descendants included
            other_truths: {PAG: [PAG]}          # reported, never fitted
            source_model: pair                  # pair (mirrored) or dipole
            whitening: fields/chirp_discovery.csv    # a fields file, or none

Unknown keys and bad values raise ``PosthocConfigError`` before any file is read.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

SOURCE_MODELS = ("pair", "dipole")
_BLOCK_KEYS = {"head_models", "shifted_head_models", "n_null", "n_boot", "alpha", "seed", "tests"}
_TEST_KEYS = {"name", "paradigm", "fields", "groups", "field", "parcel", "candidates", "other_truths", "source_model",
              "whitening"}


class PosthocConfigError(ValueError):
    """The ``posthoc:`` block is invalid."""


@dataclass(frozen=True)
class WpetTest:
    name: str
    paradigm: str
    fields: Path
    parcel: str
    candidates: dict[str, tuple[str, ...]]
    whitening: Path | None
    groups: tuple[str, ...] | None = None
    other_truths: dict[str, tuple[str, ...]] | None = None
    source_model: str = "pair"


@dataclass(frozen=True)
class WpetConfig:
    head_models: Path
    shifted_head_models: dict[str, Path]
    tests: tuple[WpetTest, ...]
    n_null: int = 2000
    n_boot: int = 2000
    alpha: float = 0.05
    seed: int = 20261030


def _unknown(block: dict, known: set, where: str) -> None:
    extra = set(block) - known
    if extra:
        raise PosthocConfigError(f"{where}: unknown keys {sorted(extra)}")


def _structures(value, where: str) -> dict[str, tuple[str, ...]]:
    if not isinstance(value, dict) or not value:
        raise PosthocConfigError(f"{where}: must map a name to CCFv3 acronyms")
    out = {}
    for name, acronyms in value.items():
        acronyms = [acronyms] if isinstance(acronyms, str) else acronyms
        if not isinstance(acronyms, (list, tuple)) or not acronyms:
            raise PosthocConfigError(f"{where}: {name} names no CCFv3 structure")
        out[str(name)] = tuple(str(a) for a in acronyms)
    return out


def _test(raw: dict, base: Path) -> WpetTest:
    if not isinstance(raw, dict):
        raise PosthocConfigError("posthoc.wpet.tests: each test must be a mapping")
    name = raw.get("name")
    where = f"posthoc.wpet.tests[{name}]"
    _unknown(raw, _TEST_KEYS, where)
    missing = {"name", "paradigm", "fields", "parcel", "candidates", "whitening"} - set(raw)
    if missing:
        raise PosthocConfigError(f"{where}: missing {sorted(missing)}; whitening must be stated, as a file or none")
    if raw.get("field", "response") != "response":
        raise PosthocConfigError(
            f"{where}: only a response field can be tested. A KO-WT difference field is refused: in simulation from real "
            "residuals the test found a true SC difference 19-33% of the time (docs/methods/WPET.md section 5). Test each "
            "group's response field instead")
    candidates = _structures(raw["candidates"], f"{where}.candidates")
    if len(candidates) < 2:
        raise PosthocConfigError(f"{where}.candidates: the test needs at least two")
    model = raw.get("source_model", "pair")
    if model not in SOURCE_MODELS:
        raise PosthocConfigError(f"{where}.source_model: {model!r} is not one of {SOURCE_MODELS}")
    white = raw["whitening"]
    groups = raw.get("groups")
    return WpetTest(name=str(name), paradigm=str(raw["paradigm"]), fields=base / raw["fields"], parcel=str(raw["parcel"]),
                    candidates=candidates, whitening=None if white in (None, "none") else base / white,
                    groups=None if groups is None else tuple(str(g) for g in groups),
                    other_truths=_structures(raw["other_truths"], f"{where}.other_truths") if raw.get("other_truths") else None,
                    source_model=model)


def parse_wpet_config(block, base: Path) -> WpetConfig:
    """``block`` is the study YAML's ``posthoc`` mapping; paths resolve against ``base``, the study YAML's directory."""
    if not isinstance(block, dict) or "wpet" not in block:
        raise PosthocConfigError("the study YAML has no posthoc.wpet block")
    w = block["wpet"]
    _unknown(w, _BLOCK_KEYS, "posthoc.wpet")
    missing = {"head_models", "shifted_head_models", "tests"} - set(w)
    if missing:
        raise PosthocConfigError(f"posthoc.wpet: missing {sorted(missing)}")
    shifted = w["shifted_head_models"]
    if not isinstance(shifted, dict) or not shifted:
        raise PosthocConfigError("posthoc.wpet.shifted_head_models: every run reports a shifted frame; name at least one")
    if not isinstance(w["tests"], list) or not w["tests"]:
        raise PosthocConfigError("posthoc.wpet.tests: declare at least one")
    tests = tuple(_test(t, base) for t in w["tests"])
    names = [t.name for t in tests]
    if len(set(names)) != len(names):
        raise PosthocConfigError(f"posthoc.wpet.tests: duplicate names in {names}")
    n_null, n_boot, alpha = int(w.get("n_null", 2000)), int(w.get("n_boot", 2000)), float(w.get("alpha", 0.05))
    if n_null < 100 or n_boot < 100:
        raise PosthocConfigError("posthoc.wpet: n_null and n_boot must be at least 100")
    if not 0 < alpha < 1:
        raise PosthocConfigError("posthoc.wpet.alpha must lie between 0 and 1")
    return WpetConfig(head_models=base / w["head_models"], shifted_head_models={str(k): base / v for k, v in shifted.items()},
                      tests=tests, n_null=n_null, n_boot=n_boot, alpha=alpha, seed=int(w.get("seed", 20261030)))
