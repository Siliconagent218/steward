"""In-process DS catalogue for the first local loop."""

from __future__ import annotations

import hashlib
import json
import threading
import uuid
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from steward.ds.errors import DsError
from steward.ds.timeutil import format_time, parse_time

FORBIDDEN_FIELDS = ("worldState", "groundTruth", "gtPose", "egoState")

ACTORS: dict[str, dict[str, Any]] = {
    "robot-a": {
        "maps_read": True,
        "maps_write": True,
        "conversations": True,
        "isa_resolve": True,
        "releases_submit": False,
        "releases_approve": False,
        "download_unapproved": False,
    },
    "robot-b": {
        "maps_read": True,
        "maps_write": True,
        "conversations": True,
        "isa_resolve": True,
        "releases_submit": False,
        "releases_approve": False,
        "download_unapproved": False,
    },
    "trainer": {
        "maps_read": True,
        "maps_write": False,
        "conversations": True,
        "isa_resolve": True,
        "releases_submit": True,
        "releases_approve": False,
        "download_unapproved": True,
    },
    "approver": {
        "maps_read": False,
        "maps_write": False,
        "conversations": False,
        "isa_resolve": True,
        "releases_submit": False,
        "releases_approve": True,
        "download_unapproved": True,
    },
    "outsider": {
        "maps_read": False,
        "maps_write": False,
        "conversations": False,
        "isa_resolve": False,
        "releases_submit": False,
        "releases_approve": False,
        "download_unapproved": False,
    },
}

PLACES = {
    "kitchen-1": {
        "placeId": "kitchen-1",
        "world": "sim",
        "building": "示例楼",
        "floor": 3,
        "room": "厨房",
    }
}


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _require_object(body: object) -> dict[str, Any]:
    if not isinstance(body, dict):
        raise DsError(400, "invalid_request", "JSON object body is required")
    return body


def _reject_forbidden(payload: Any) -> None:
    if isinstance(payload, dict):
        for key, value in payload.items():
            if key in FORBIDDEN_FIELDS:
                raise DsError(400, "invalid_request", f"{key} is not accepted by DS")
            _reject_forbidden(value)
    elif isinstance(payload, list):
        for item in payload:
            _reject_forbidden(item)


class DsService:
    """Authoritative first-phase DS records.

    :param data_dir: directory for object bytes; created if missing.
    """

    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._observations: list[dict[str, Any]] = []
        self._idempotency: dict[tuple[str, str, str], dict[str, Any]] = {}
        self._conversations: dict[str, dict[str, Any]] = {}
        self._releases: dict[str, dict[str, Any]] = {}
        self._objects: dict[str, dict[str, Any]] = {}
        self._seed_releases()

    def actor(self, actor_id: str | None) -> dict[str, Any]:
        """Return the local actor record.

        :param actor_id: ``X-Steward-Actor`` value.
        :returns: actor permissions.
        """
        if not actor_id or actor_id not in ACTORS:
            raise DsError(401, "unauthenticated", "X-Steward-Actor is missing or unknown")
        return ACTORS[actor_id]

    def submit_observation(self, actor_id: str, purpose: str | None, body: object, idem: str | None) -> dict[str, Any]:
        """Store one shared map observation.

        :param actor_id: contributing robot.
        :param purpose: declared use.
        :param body: observation JSON.
        :param idem: idempotency key.
        :returns: stored observation identity.
        """
        actor = self.actor(actor_id)
        if not actor["maps_write"]:
            raise DsError(403, "forbidden", "actor cannot publish shared maps")
        if purpose not in {"navigate", "pick", "inspect"}:
            raise DsError(403, "forbidden", "map publication requires navigate, pick, or inspect")
        payload = _require_object(body)
        _reject_forbidden(payload)
        return self._idempotent(actor_id, "POST /v1/maps/observations", idem, payload, lambda: self._store_observation(actor_id, payload))

    def query_maps(self, actor_id: str, purpose: str | None, body: object) -> dict[str, Any]:
        """Query shared observations visible at ``knownAt``.

        :param actor_id: querying identity.
        :param purpose: declared use; must match the body purpose.
        :param body: query JSON.
        :returns: snapshot records or an unknown result.
        """
        actor = self.actor(actor_id)
        if not actor["maps_read"]:
            raise DsError(403, "forbidden", "actor cannot read shared maps")
        payload = _require_object(body)
        _reject_forbidden(payload)
        query_purpose = payload.get("purpose")
        if query_purpose not in {"navigate", "pick", "inspect"}:
            raise DsError(400, "invalid_request", "purpose must be navigate, pick, or inspect")
        if purpose and purpose != query_purpose:
            raise DsError(403, "forbidden", "X-Steward-Purpose does not match the query")
        place_id = self._resolve_place(payload.get("place"), payload.get("world", "sim"))
        valid_at = parse_time(payload.get("validAt"), "validAt")
        known_at = parse_time(payload.get("knownAt"), "knownAt")
        records = []
        with self._lock:
            for item in self._observations:
                if item["placeId"] != place_id:
                    continue
                if item["world"] != payload.get("world", "sim"):
                    continue
                if parse_time(item["recordedAt"], "recordedAt") > known_at:
                    continue
                if parse_time(item["validFrom"], "validFrom") > valid_at:
                    continue
                valid_to = item.get("validTo")
                if valid_to and parse_time(valid_to, "validTo") <= valid_at:
                    continue
                records.append(self._public_observation(item))
            version = max((item["version"] for item in self._observations if item["placeId"] == place_id), default=0)
        return {
            "placeId": place_id,
            "snapshotVersion": version,
            "indexCutoff": format_time(known_at),
            "records": records,
            "unknown": not records,
            "character": payload.get("character") or {},
        }

    def resolve_isa(self, actor_id: str, purpose: str | None, body: object) -> dict[str, Any]:
        """Return approved implementations for one instruction.

        :param actor_id: robot or trainer identity.
        :param purpose: declared use.
        :param body: resolve JSON.
        :returns: candidate list; empty when none qualify.
        """
        actor = self.actor(actor_id)
        if not actor["isa_resolve"]:
            raise DsError(403, "forbidden", "actor cannot resolve ISA implementations")
        if purpose not in {None, "pick", "navigate", "inspect"}:
            raise DsError(403, "forbidden", "ISA resolve requires a robot purpose")
        payload = _require_object(body)
        _reject_forbidden(payload)
        model = payload.get("robotModel")
        role = payload.get("system1Role")
        instruction = payload.get("instruction")
        if not all(isinstance(value, str) and value for value in (model, role, instruction)):
            raise DsError(400, "invalid_request", "robotModel, system1Role and instruction are required")
        tags = payload.get("sceneTags") or []
        if not isinstance(tags, list):
            raise DsError(400, "invalid_request", "sceneTags must be a list")
        candidates = []
        with self._lock:
            for release in self._releases.values():
                if release["status"] != "approved":
                    continue
                if release["robotModel"] != model or release["system1Role"] != role or release["instruction"] != instruction:
                    continue
                required = set(release.get("sceneTags") or [])
                if required and not required.issubset(set(tags)):
                    continue
                candidates.append({
                    "release": release["releaseId"],
                    "manifestRef": f"/v1/objects/{release['manifestId']}",
                    "requiredSensors": list(release.get("requiredSensors") or []),
                    "offlineAllowed": False,
                    "sceneTags": list(release.get("sceneTags") or []),
                })
        reason = None if candidates else "no approved implementation matches the request"
        return {"candidates": candidates, "reason": reason}

    def submit_release(self, actor_id: str, purpose: str | None, body: object, idem: str | None) -> tuple[int, dict[str, Any]]:
        """Accept a candidate implementation.

        :param actor_id: trainer identity.
        :param purpose: declared use.
        :param body: release JSON.
        :param idem: idempotency key.
        :returns: HTTP status and operation payload.
        """
        actor = self.actor(actor_id)
        if not actor["releases_submit"]:
            raise DsError(403, "forbidden", "actor cannot submit releases")
        if purpose not in {None, "train"}:
            raise DsError(403, "forbidden", "release submission requires train purpose")
        payload = _require_object(body)
        _reject_forbidden(payload)
        stored = self._idempotent(actor_id, "POST /v1/releases", idem, payload, lambda: self._store_release(actor_id, payload))
        return 202, stored

    def approve_release(self, actor_id: str, release_id: str) -> dict[str, Any]:
        """Approve a candidate so robots may resolve it.

        :param actor_id: approver identity.
        :param release_id: candidate id.
        :returns: approved release summary.
        """
        actor = self.actor(actor_id)
        if not actor["releases_approve"]:
            raise DsError(403, "forbidden", "actor cannot approve releases")
        with self._lock:
            release = self._releases.get(release_id)
            if release is None:
                raise DsError(404, "not_found", "release not found")
            release["status"] = "approved"
            return {"releaseId": release_id, "status": "approved"}

    def get_object(self, actor_id: str, object_id: str) -> tuple[bytes, str]:
        """Return object bytes after an access check.

        :param actor_id: downloading identity.
        :param object_id: object id from a manifest reference.
        :returns: bytes and content type.
        """
        actor = self.actor(actor_id)
        with self._lock:
            item = self._objects.get(object_id)
            if item is None:
                raise DsError(404, "not_found", "object not found")
            release_id = item.get("releaseId")
            if release_id:
                release = self._releases[release_id]
                if release["status"] != "approved" and not actor["download_unapproved"]:
                    raise DsError(403, "forbidden", "unapproved implementation cannot be downloaded")
                if not actor["isa_resolve"] and not actor["download_unapproved"]:
                    raise DsError(403, "forbidden", "actor cannot download ISA objects")
            path = Path(item["path"])
        return path.read_bytes(), item["contentType"]

    def create_conversation(self, actor_id: str, body: object, idem: str | None) -> dict[str, Any]:
        """Create a private chat or task group.

        :param actor_id: creating identity.
        :param body: conversation JSON.
        :param idem: idempotency key.
        :returns: conversation id and members.
        """
        actor = self.actor(actor_id)
        if not actor["conversations"]:
            raise DsError(403, "forbidden", "actor cannot create conversations")
        payload = _require_object(body)
        _reject_forbidden(payload)
        return self._idempotent(actor_id, "POST /v1/conversations", idem, payload, lambda: self._store_conversation(actor_id, payload))

    def post_message(self, actor_id: str, conversation_id: str, body: object, idem: str | None) -> dict[str, Any]:
        """Append a message. Delivery does not claim the request.

        :param actor_id: sender.
        :param conversation_id: conversation id.
        :param body: message JSON.
        :param idem: idempotency key.
        :returns: stored message.
        """
        actor = self.actor(actor_id)
        if not actor["conversations"]:
            raise DsError(403, "forbidden", "actor cannot send messages")
        payload = _require_object(body)
        _reject_forbidden(payload)
        return self._idempotent(
            actor_id,
            f"POST /v1/conversations/{conversation_id}/messages",
            idem,
            payload,
            lambda: self._store_message(actor_id, conversation_id, payload),
        )

    def list_messages(self, actor_id: str, conversation_id: str, after: str | None) -> dict[str, Any]:
        """Read messages the actor is still allowed to see.

        :param actor_id: reader.
        :param conversation_id: conversation id.
        :param after: exclusive sequence cursor.
        :returns: visible messages.
        """
        self.actor(actor_id)
        with self._lock:
            conversation = self._conversations.get(conversation_id)
            if conversation is None:
                raise DsError(404, "not_found", "conversation not found")
            if actor_id not in conversation["members"]:
                raise DsError(403, "forbidden", "actor is not a conversation member")
            cursor = int(after or 0)
            messages = [deepcopy(item) for item in conversation["messages"] if item["seq"] > cursor]
        return {"conversationId": conversation_id, "messages": messages}

    def claim_message(self, actor_id: str, conversation_id: str, body: object, idem: str | None) -> dict[str, Any]:
        """Claim a help request. A second claim is rejected.

        :param actor_id: claimant.
        :param conversation_id: conversation id.
        :param body: ``{"messageId": ...}``.
        :param idem: idempotency key.
        :returns: claim record.
        """
        actor = self.actor(actor_id)
        if not actor["conversations"]:
            raise DsError(403, "forbidden", "actor cannot claim messages")
        payload = _require_object(body)
        return self._idempotent(
            actor_id,
            f"POST /v1/conversations/{conversation_id}/claims",
            idem,
            payload,
            lambda: self._store_claim(actor_id, conversation_id, payload),
        )

    def _idempotent(self, actor_id: str, route: str, idem: str | None, payload: dict[str, Any], produce) -> dict[str, Any]:
        if not idem:
            raise DsError(400, "invalid_request", "Idempotency-Key is required")
        key = (actor_id, route, idem)
        encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        with self._lock:
            previous = self._idempotency.get(key)
            if previous is not None:
                if previous["payload"] != encoded:
                    raise DsError(409, "conflict", "Idempotency-Key was reused with different content")
                return deepcopy(previous["result"])
        result = produce()
        with self._lock:
            self._idempotency[key] = {"payload": encoded, "result": deepcopy(result)}
        return result

    def _store_observation(self, actor_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        place_id = payload.get("placeId")
        if place_id not in PLACES:
            raise DsError(404, "not_found", "place not found")
        if payload.get("visibility") != "shared":
            raise DsError(400, "invalid_request", "visibility must be shared")
        observed_at = format_time(parse_time(payload.get("observedAt"), "observedAt"))
        valid_from = format_time(parse_time(payload.get("validFrom"), "validFrom"))
        valid_to = payload.get("validTo")
        if valid_to is not None:
            valid_to = format_time(parse_time(valid_to, "validTo"))
        geometry = payload.get("geometry")
        if not isinstance(geometry, dict) or not geometry.get("kind"):
            raise DsError(400, "invalid_request", "geometry.kind is required")
        device_id = payload.get("deviceObservationId")
        if not isinstance(device_id, str) or not device_id:
            raise DsError(400, "invalid_request", "deviceObservationId is required")
        with self._lock:
            for item in self._observations:
                if item["actorId"] == actor_id and item["deviceObservationId"] == device_id:
                    return {
                        "observationId": item["observationId"],
                        "placeId": item["placeId"],
                        "recordedAt": item["recordedAt"],
                        "version": item["version"],
                    }
            version = 1 + max((item["version"] for item in self._observations if item["placeId"] == place_id), default=0)
            recorded_at = format_time(_now())
            record = {
                "observationId": f"obs-{uuid.uuid4().hex[:12]}",
                "actorId": actor_id,
                "placeId": place_id,
                "world": payload.get("world", "sim"),
                "observedAt": observed_at,
                "recordedAt": recorded_at,
                "validFrom": valid_from,
                "validTo": valid_to,
                "frame": payload.get("frame") or "local",
                "geometry": deepcopy(geometry),
                "uncertaintyM": payload.get("uncertaintyM"),
                "visibility": "shared",
                "deviceObservationId": device_id,
                "version": version,
            }
            self._observations.append(record)
        return {
            "observationId": record["observationId"],
            "placeId": place_id,
            "recordedAt": recorded_at,
            "version": version,
        }

    def _resolve_place(self, place: object, world: object) -> str:
        if not isinstance(place, dict):
            raise DsError(400, "invalid_request", "place is required")
        place_id = place.get("placeId")
        if isinstance(place_id, str) and place_id in PLACES:
            return place_id
        for candidate in PLACES.values():
            if (
                candidate["world"] == world
                and place.get("building") == candidate["building"]
                and place.get("floor") == candidate["floor"]
                and place.get("room") == candidate["room"]
            ):
                return candidate["placeId"]
        raise DsError(404, "not_found", "place not found")

    def _public_observation(self, item: dict[str, Any]) -> dict[str, Any]:
        return {
            "observationId": item["observationId"],
            "placeId": item["placeId"],
            "observedAt": item["observedAt"],
            "recordedAt": item["recordedAt"],
            "validFrom": item["validFrom"],
            "validTo": item["validTo"],
            "frame": item["frame"],
            "geometry": deepcopy(item["geometry"]),
            "uncertaintyM": item["uncertaintyM"],
            "version": item["version"],
        }

    def _seed_releases(self) -> None:
        self._write_release(
            release_id="pick-generic-v1",
            actor_id="trainer",
            robot_model="steward-bot",
            role="manipulation",
            instruction="pick",
            scene_tags=[],
            status="approved",
            package=b"pick-generic-v1-placeholder",
        )
        self._write_release(
            release_id="pick-transparent-v2",
            actor_id="trainer",
            robot_model="steward-bot",
            role="manipulation",
            instruction="pick",
            scene_tags=["transparent-cup"],
            status="candidate",
            package=b"pick-transparent-v2-placeholder",
        )

    def _store_release(self, actor_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        release_id = payload.get("releaseId")
        if not isinstance(release_id, str) or not release_id:
            raise DsError(400, "invalid_request", "releaseId is required")
        with self._lock:
            if release_id in self._releases:
                raise DsError(409, "conflict", "releaseId already exists")
        self._write_release(
            release_id=release_id,
            actor_id=actor_id,
            robot_model=str(payload.get("robotModel") or ""),
            role=str(payload.get("system1Role") or ""),
            instruction=str(payload.get("instruction") or ""),
            scene_tags=list(payload.get("sceneTags") or []),
            status="candidate",
            package=str(payload.get("package") or release_id).encode(),
        )
        return {"operationId": f"op-{release_id}", "releaseId": release_id, "status": "candidate"}

    def _write_release(
        self,
        *,
        release_id: str,
        actor_id: str,
        robot_model: str,
        role: str,
        instruction: str,
        scene_tags: list[str],
        status: str,
        package: bytes,
    ) -> None:
        if not robot_model or not role or not instruction:
            raise DsError(400, "invalid_request", "robotModel, system1Role and instruction are required")
        manifest_id = f"{release_id}-manifest"
        package_id = f"{release_id}-package"
        manifest = {
            "releaseId": release_id,
            "robotModel": robot_model,
            "system1Role": role,
            "instruction": instruction,
            "sceneTags": scene_tags,
            "packageId": package_id,
            "sha256": _digest(package),
        }
        manifest_bytes = json.dumps(manifest, ensure_ascii=False, sort_keys=True).encode()
        self._put_object(manifest_id, manifest_bytes, "application/json", release_id)
        self._put_object(package_id, package, "application/octet-stream", release_id)
        with self._lock:
            self._releases[release_id] = {
                "releaseId": release_id,
                "actorId": actor_id,
                "robotModel": robot_model,
                "system1Role": role,
                "instruction": instruction,
                "sceneTags": scene_tags,
                "status": status,
                "manifestId": manifest_id,
                "packageId": package_id,
                "requiredSensors": ["rgbd", "gripper-encoder"],
            }

    def _put_object(self, object_id: str, data: bytes, content_type: str, release_id: str | None) -> None:
        path = self.data_dir / object_id
        path.write_bytes(data)
        with self._lock:
            self._objects[object_id] = {
                "path": str(path),
                "contentType": content_type,
                "releaseId": release_id,
            }

    def _store_conversation(self, actor_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        members = payload.get("members")
        if not isinstance(members, list) or actor_id not in members:
            raise DsError(400, "invalid_request", "members must include the creator")
        for member in members:
            if member not in ACTORS:
                raise DsError(400, "invalid_request", f"unknown member {member}")
        conversation_id = f"conv-{uuid.uuid4().hex[:12]}"
        record = {
            "conversationId": conversation_id,
            "kind": payload.get("kind") or "group",
            "members": list(members),
            "task": payload.get("task"),
            "messages": [],
            "claims": {},
        }
        with self._lock:
            self._conversations[conversation_id] = record
        return {"conversationId": conversation_id, "members": list(members), "kind": record["kind"]}

    def _store_message(self, actor_id: str, conversation_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        text = payload.get("text")
        if not isinstance(text, str) or not text:
            raise DsError(400, "invalid_request", "text is required")
        with self._lock:
            conversation = self._conversations.get(conversation_id)
            if conversation is None:
                raise DsError(404, "not_found", "conversation not found")
            if actor_id not in conversation["members"]:
                raise DsError(403, "forbidden", "actor is not a conversation member")
            seq = len(conversation["messages"]) + 1
            message = {
                "messageId": f"msg-{uuid.uuid4().hex[:12]}",
                "seq": seq,
                "sender": actor_id,
                "kind": payload.get("kind") or "text",
                "text": text,
                "delivered": True,
                "claimedBy": None,
            }
            conversation["messages"].append(message)
            return deepcopy(message)

    def _store_claim(self, actor_id: str, conversation_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        message_id = payload.get("messageId")
        with self._lock:
            conversation = self._conversations.get(conversation_id)
            if conversation is None:
                raise DsError(404, "not_found", "conversation not found")
            if actor_id not in conversation["members"]:
                raise DsError(403, "forbidden", "actor is not a conversation member")
            message = next((item for item in conversation["messages"] if item["messageId"] == message_id), None)
            if message is None:
                raise DsError(404, "not_found", "message not found")
            claimed = conversation["claims"].get(message_id)
            if claimed and claimed != actor_id:
                raise DsError(409, "conflict", "message already claimed")
            conversation["claims"][message_id] = actor_id
            message["claimedBy"] = actor_id
            return {"messageId": message_id, "claimedBy": actor_id}
