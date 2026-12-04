"""Pytest bootstrap.

Two environment quirks are handled here:

* the repository root is put on ``sys.path`` so the project packages import
  without installation;
* pytest's ``tmpdir`` plugin is disabled in ``pytest.ini`` and ``tmp_path`` is
  re-implemented.  pytest creates its temporary directories with mode ``0o700``,
  which on Windows maps to an owner-only ACL that the current token cannot open
  in this container, so every test using ``tmp_path`` failed before it started.
  The fixture below creates an ordinary (umask) directory inside ``runs/``
  instead, which is also convenient for post-mortem inspection.
"""

from __future__ import annotations

import shutil
import sys
import uuid
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture()
def tmp_path() -> Path:
    """Function-scoped scratch directory inside the repository."""
    path = ROOT / "runs" / "_pytest" / uuid.uuid4().hex
    path.mkdir(parents=True, exist_ok=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)
