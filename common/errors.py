"""Exceptions shared by the geometry stage."""

from __future__ import annotations

from common.logging_utils import FailureReason


class GeometryError(RuntimeError):
    """A geometry step could not produce a usable result.

    ``reason`` is a :class:`FailureReason` (or a free-form string) so the caller
    can record the failure without parsing a message.
    """

    def __init__(self, reason: FailureReason | str, detail: str = "") -> None:
        self.reason = reason.value if isinstance(reason, FailureReason) else str(reason)
        self.detail = detail
        message = f"{self.reason}: {detail}" if detail else self.reason
        super().__init__(message)
