"""JSON client for the first-phase DS HTTP API."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any

from steward.ds.errors import DsError


class DsClient:
    """Call a local DS process as one actor.

    :param base_url: DS origin, for example ``http://127.0.0.1:7430``.
    :param actor: ``X-Steward-Actor`` value.
    :param purpose: default ``X-Steward-Purpose``.
    """

    def __init__(self, base_url: str, actor: str, purpose: str = "navigate"):
        self.base_url = base_url.rstrip("/")
        self.actor = actor
        self.purpose = purpose

    def request(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
        *,
        purpose: str | None = None,
        idempotency_key: str | None = None,
        raw: bool = False,
    ) -> Any:
        """Send one DS request.

        :param method: HTTP method.
        :param path: path beginning with ``/v1``.
        :param body: JSON body for POST.
        :param purpose: override the default purpose.
        :param idempotency_key: required by write routes.
        :param raw: return bytes instead of JSON.
        :returns: decoded JSON or raw bytes.
        """
        data = None if body is None else json.dumps(body, ensure_ascii=False).encode()
        headers = {
            "Content-Type": "application/json",
            "X-Steward-Actor": self.actor,
            "X-Steward-Purpose": purpose or self.purpose,
        }
        if idempotency_key:
            headers["Idempotency-Key"] = idempotency_key
        req = urllib.request.Request(self.base_url + path, data=data, method=method, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                payload = resp.read()
                if raw or not resp.headers.get("Content-Type", "").startswith("application/json"):
                    return payload
                return json.loads(payload) if payload else {}
        except urllib.error.HTTPError as exc:
            raw_error = exc.read()
            try:
                parsed = json.loads(raw_error)
                error = parsed.get("error") or {}
                raise DsError(exc.code, error.get("code", "invalid_request"), error.get("message", str(exc)), bool(error.get("retryable"))) from None
            except (json.JSONDecodeError, AttributeError):
                raise DsError(exc.code, "invalid_request", raw_error.decode() or str(exc)) from None
        except urllib.error.URLError as exc:
            raise DsError(503, "unavailable", f"DS is unreachable: {exc.reason}", retryable=True) from None
        except OSError as exc:
            raise DsError(503, "unavailable", f"DS is unreachable: {exc}", retryable=True) from None
