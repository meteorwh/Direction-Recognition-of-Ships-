"""Loading, validating and snapshotting the single YAML configuration.

Every threshold, seed, path and hyper-parameter of this project lives in
``configs/default.yaml``.  This module is the only way the rest of the code
reads them, so that

* a typo in a key cannot silently fall back to a code-side default
  (:func:`load_config` validates the whole tree against the shipped schema),
* command line overrides are explicit and auditable (``--set a.b=value``),
* each run stores the resolved configuration and the git commit next to its
  results (:func:`snapshot`).
"""

from __future__ import annotations

import copy
import datetime as _dt
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import yaml

DEFAULT_CONFIG_RELATIVE = ("configs", "default.yaml")
_MISSING = object()


class ConfigError(ValueError):
    """Raised for a missing/unknown configuration key or an invalid override."""


def repo_root() -> Path:
    """Return the repository root, i.e. the directory that contains ``configs/``."""
    return Path(__file__).resolve().parents[1]


def default_config_path() -> Path:
    """Return the path of the shipped default configuration."""
    return repo_root().joinpath(*DEFAULT_CONFIG_RELATIVE)


class Config:
    """Immutable-by-convention view over the configuration tree.

    Values are addressed with dotted paths (``cfg["eval.timing.warmup_iters"]``)
    so that call sites read like the YAML file itself and no module has to know
    the nesting structure.
    """

    def __init__(self, data: Mapping[str, Any], source: Path | None = None) -> None:
        self._data: dict[str, Any] = copy.deepcopy(dict(data))
        self.source = source

    # ------------------------------------------------------------------ access
    def __getitem__(self, key: str) -> Any:
        value = self.get(key, _MISSING)
        if value is _MISSING:
            raise ConfigError(f"missing configuration key {key!r} (source: {self.source})")
        return value

    def __contains__(self, key: str) -> bool:
        return self.get(key, _MISSING) is not _MISSING

    def __iter__(self) -> Iterator[str]:
        """Iterate over the top-level keys of the current node."""
        return iter(self._data)

    def get(self, key: str, default: Any = None) -> Any:
        """Return the value at a dotted path, or ``default`` when absent."""
        node: Any = self._data
        for part in key.split("."):
            if not isinstance(node, Mapping) or part not in node:
                return default
            node = node[part]
        return node

    def require(self, key: str) -> Any:
        """Return a mandatory value (raises :class:`ConfigError` when missing)."""
        return self[key]

    def section(self, key: str) -> "Config":
        """Return a nested mapping as its own :class:`Config`."""
        value = self[key]
        if not isinstance(value, Mapping):
            raise ConfigError(f"{key!r} is not a mapping but {type(value).__name__}")
        return Config(value, self.source)

    def to_dict(self) -> dict[str, Any]:
        """Return a deep copy of the raw tree (safe to serialise or mutate)."""
        return copy.deepcopy(self._data)

    def leaves(self) -> Iterator[tuple[str, Any]]:
        """Yield ``(dotted_path, value)`` for every scalar leaf."""

        def walk(node: Any, prefix: str) -> Iterator[tuple[str, Any]]:
            if isinstance(node, Mapping):
                for k, v in node.items():
                    yield from walk(v, f"{prefix}.{k}" if prefix else str(k))
            else:
                yield prefix, node

        yield from walk(self._data, "")

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"Config(source={self.source!s}, keys={sorted(self._data)})"


# --------------------------------------------------------------------------- load
def load_config(
    path: str | Path | None = None,
    overrides: Sequence[str] | None = None,
    *,
    validate: bool = True,
) -> Config:
    """Load ``configs/default.yaml`` (or *path*) and apply ``--set`` overrides.

    Parameters
    ----------
    path:
        Configuration file; defaults to :func:`default_config_path`.
    overrides:
        Strings of the form ``dotted.key=value``.  Values are parsed as YAML so
        ``true``, ``0.1`` and ``[1, 2]`` all work.
    validate:
        When true, every key of the loaded file must exist in the shipped
        default schema and have a compatible type.
    """
    source = Path(path).resolve() if path is not None else default_config_path()
    if not source.is_file():
        raise ConfigError(f"configuration file not found: {source}")
    data = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping):
        raise ConfigError(f"{source} does not contain a YAML mapping")

    if overrides:
        merged = copy.deepcopy(dict(data))
        for item in overrides:
            dotted, value = _parse_override(item)
            _assign(merged, dotted, value)
        data = merged

    cfg = Config(data, source)
    if validate:
        schema_path = default_config_path()
        schema = yaml.safe_load(schema_path.read_text(encoding="utf-8"))
        validate_against(schema, cfg.to_dict(), "config")
    return cfg


def _parse_override(item: str) -> tuple[str, Any]:
    if "=" not in item:
        raise ConfigError(f"override {item!r} must look like 'a.b.c=value'")
    dotted, raw = item.split("=", 1)
    dotted = dotted.strip()
    if not dotted:
        raise ConfigError(f"override {item!r} has an empty key")
    try:
        value = yaml.safe_load(raw)
    except yaml.YAMLError as exc:  # pragma: no cover - defensive
        raise ConfigError(f"cannot parse override value {raw!r}: {exc}") from exc
    return dotted, value


def _assign(tree: dict[str, Any], dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    node: Any = tree
    for part in parts[:-1]:
        if part not in node or not isinstance(node[part], Mapping):
            raise ConfigError(f"override {dotted!r} points into a non-existing section {part!r}")
        node = node[part]
    if parts[-1] not in node:
        raise ConfigError(f"override {dotted!r} does not match any key of the default config")
    node[parts[-1]] = value


# ----------------------------------------------------------------------- validate
def validate_against(schema: Any, actual: Any, prefix: str) -> None:
    """Recursively check that *actual* mirrors *schema* in keys and types."""
    if isinstance(schema, Mapping):
        if not isinstance(actual, Mapping):
            raise ConfigError(f"{prefix}: expected a mapping, got {type(actual).__name__}")
        unknown = sorted(set(actual) - set(schema))
        if unknown:
            raise ConfigError(f"{prefix}: unknown key(s) {unknown}")
        missing = sorted(set(schema) - set(actual))
        if missing:
            raise ConfigError(f"{prefix}: missing key(s) {missing}")
        for key in schema:
            validate_against(schema[key], actual[key], f"{prefix}.{key}")
        return
    if isinstance(schema, list):
        if not isinstance(actual, list):
            raise ConfigError(f"{prefix}: expected a list, got {type(actual).__name__}")
        if schema:  # validate element types against the first default element
            for index, item in enumerate(actual):
                validate_against(schema[0], item, f"{prefix}[{index}]")
        return
    _check_scalar(schema, actual, prefix)


def _check_scalar(schema: Any, actual: Any, prefix: str) -> None:
    if isinstance(schema, bool):
        ok = isinstance(actual, bool)
    elif isinstance(schema, (int, float)):
        ok = isinstance(actual, (int, float)) and not isinstance(actual, bool)
    elif schema is None:
        ok = True
    else:
        ok = isinstance(actual, type(schema))
    if not ok:
        raise ConfigError(
            f"{prefix}: expected {type(schema).__name__}, got {type(actual).__name__} ({actual!r})"
        )


# ----------------------------------------------------------------------- snapshot
def git_commit(short: bool = False) -> str:
    """Return the current git commit hash, or ``"unknown"`` outside a repo."""
    cmd = ["git", "rev-parse", ("--short" if short else "HEAD")]
    try:
        out = subprocess.run(
            cmd, cwd=repo_root(), capture_output=True, text=True, timeout=10, check=False
        )
    except (OSError, subprocess.SubprocessError):  # pragma: no cover - environment specific
        return "unknown"
    if out.returncode != 0:
        return "unknown"
    return out.stdout.strip() or "unknown"


def snapshot(cfg: Config, run_dir: str | Path, argv: Sequence[str] | None = None) -> Path:
    """Write the resolved config + run metadata into *run_dir*.

    Returns the path of the written ``run_meta.json``.
    """
    out = Path(run_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(
        yaml.safe_dump(cfg.to_dict(), sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    meta = {
        "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "argv": list(argv if argv is not None else sys.argv),
        "git_commit": git_commit(),
        "config_source": str(cfg.source),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
    meta_path = out / "run_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta_path
