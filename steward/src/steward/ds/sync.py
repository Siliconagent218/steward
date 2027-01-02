"""Optional robot-side DS sync and session logging.

``ds-sync`` caches approved records for one robot. Ego reads the local cache. The System 1
control loop does not wait on DS. Collaboration with the world plane stays off unless both
``STEWARD_DS_URL`` and ``STEWARD_DS_COLLAB=1`` are set.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from steward.ds.client import DsClient
from steward.ds.errors import DsError


def ds_url() -> str | None:
    """Return the configured DS URL, if any.

    :returns: URL text or ``None`` when DS is off.
    """
    value = os.environ.get("STEWARD_DS_URL", "").strip()
    return value or None


def collaboration_enabled() -> bool:
    """Whether a world collaboration trial may read approved DS maps.

    Closed evaluation stays off unless the operator sets both the DS URL and
    ``STEWARD_DS_COLLAB=1``.

    :returns: True only for an explicitly opened collaboration trial.
    """
    return bool(ds_url()) and os.environ.get("STEWARD_DS_COLLAB", "").strip() == "1"


class DsSync:
    """Cache approved DS records for one robot and log what Ego may see.

    :param client: DS client bound to this robot identity.
    :param cache_dir: local cache directory.
    :param session_log: JSONL file that records model-visible DS content.
    """

    def __init__(self, client: DsClient, cache_dir: Path, session_log: Path):
        self.client = client
        self.cache_dir = Path(cache_dir)
        self.session_log = Path(session_log)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.session_log.parent.mkdir(parents=True, exist_ok=True)
        self.active_release: str | None = None

    def present(self, kind: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Record content that may enter the Ego context.

        :param kind: record kind, for example ``map_query``.
        :param payload: exact presented content.
        :returns: the logged event.
        """
        event = {
            "type": "ds_present",
            "actor": self.client.actor,
            "kind": kind,
            "presentedAt": datetime.now(timezone.utc).isoformat(),
            "payload": payload,
        }
        with self.session_log.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, ensure_ascii=False) + "\n")
        return event

    def publish_observation(self, observation: dict[str, Any], idempotency_key: str) -> dict[str, Any]:
        """Publish one shared observation.

        :param observation: maps/observations body.
        :param idempotency_key: write idempotency key.
        :returns: DS acknowledgement.
        """
        result = self.client.request("POST", "/v1/maps/observations", observation, purpose="navigate", idempotency_key=idempotency_key)
        self.present("map_observation", result)
        return result

    def query_map(self, query: dict[str, Any]) -> dict[str, Any]:
        """Query shared maps and cache the snapshot.

        :param query: maps/query body.
        :returns: DS query result.
        """
        result = self.client.request("POST", "/v1/maps/query", query, purpose=query.get("purpose") or "navigate")
        cache_path = self.cache_dir / "map-snapshot.json"
        cache_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        self.present("map_query", result)
        return result

    def cached_map(self) -> dict[str, Any] | None:
        """Return the last successful map snapshot, if any.

        :returns: cached query result.
        """
        path = self.cache_dir / "map-snapshot.json"
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def resolve_pick(self, scene_tags: list[str] | None = None) -> dict[str, Any]:
        """Resolve approved ``pick`` implementations.

        :param scene_tags: local scene tags.
        :returns: resolve result.
        """
        body = {
            "robotModel": "steward-bot",
            "system1Role": "manipulation",
            "instruction": "pick",
            "sceneTags": scene_tags or [],
            "deviceProfile": "single-arm-v2",
        }
        result = self.client.request("POST", "/v1/isa/resolve", body, purpose="pick")
        self.present("isa_resolve", result)
        return result

    def stage_release(self, release_id: str, expected_sha256: str | None = None) -> Path:
        """Download and verify one approved package without activating it.

        Download or checksum failure leaves ``active_release`` unchanged.

        :param release_id: approved release id.
        :param expected_sha256: optional digest from the manifest.
        :returns: local package path.
        """
        previous = self.active_release
        try:
            manifest = json.loads(self.client.request("GET", f"/v1/objects/{release_id}-manifest", raw=True))
            package = self.client.request("GET", f"/v1/objects/{release_id}-package", raw=True)
        except DsError:
            self.active_release = previous
            raise
        digest = hashlib.sha256(package).hexdigest()
        wanted = expected_sha256 or manifest.get("sha256")
        if digest != wanted:
            self.active_release = previous
            raise DsError(409, "conflict", "downloaded package failed checksum verification")
        path = self.cache_dir / f"{release_id}.pkg"
        path.write_bytes(package)
        self.present("isa_staged", {"releaseId": release_id, "sha256": digest})
        return path

    def activate_release(self, release_id: str) -> str:
        """Activate a previously staged package at a local safe stop.

        :param release_id: staged release id.
        :returns: the active release id.
        """
        path = self.cache_dir / f"{release_id}.pkg"
        if not path.exists():
            raise DsError(412, "precondition_failed", "release is not staged locally")
        self.active_release = release_id
        self.present("isa_activated", {"releaseId": release_id})
        return release_id

    def local_stop_available(self) -> bool:
        """Report that a local stop does not need DS.

        :returns: always True; DS never holds the actuator loop.
        """
        return True
