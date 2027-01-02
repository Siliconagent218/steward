"""Structured DS request failures."""

from __future__ import annotations


class DsError(Exception):
    """A DS request failed with a stable error code.

    :param status: HTTP status returned to the caller.
    :param code: machine-readable error code from the v1 interface note.
    :param message: actionable English explanation.
    :param retryable: whether the caller may retry the same request.
    """

    def __init__(self, status: int, code: str, message: str, retryable: bool = False):
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.retryable = retryable
