"""Shared infrastructure: configuration, logging, run bookkeeping and JSON I/O."""

from common.config import Config, ConfigError, load_config, repo_root, snapshot
from common.geometry_io import read_json, to_jsonable, write_csv, write_json
from common.logging_utils import FailureReason, FailureReport, setup_logger
from common.runtime import environment_info, make_run_dir, resolve, set_global_seed

__all__ = [
    "Config",
    "ConfigError",
    "load_config",
    "repo_root",
    "snapshot",
    "read_json",
    "to_jsonable",
    "write_csv",
    "write_json",
    "FailureReason",
    "FailureReport",
    "setup_logger",
    "environment_info",
    "make_run_dir",
    "resolve",
    "set_global_seed",
]
