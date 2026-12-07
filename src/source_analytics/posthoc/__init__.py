"""Post-hoc tests called on existing results (``source-analytics posthoc <test>``), each declared in the study YAML's
``posthoc:`` block. They read files and write tables beside the study's; they never touch an analysis module's output.

    config.py  the posthoc: block (WpetConfig, WpetTest, parse_wpet_config)
    wpet.py    the within-parcel exclusion test's statistics (docs/methods/WPET.md)
    run.py     run_wpet: every declared test, Holm, tables, provenance
"""
from .config import PosthocConfigError, WpetConfig, WpetTest, parse_wpet_config
from .run import run_wpet
from .wpet import HeadModels, load_fields, load_head_models, oas_covariance

__all__ = ["HeadModels", "PosthocConfigError", "WpetConfig", "WpetTest", "load_fields", "load_head_models",
           "oas_covariance", "parse_wpet_config", "run_wpet"]
