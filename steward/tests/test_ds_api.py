"""First-phase DS HTTP API: maps, ISA, conversations, isolation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from steward.ds.client import DsClient
from steward.ds.errors import DsError
from steward.ds.http import DsServer
from steward.ds.service import DsService

pytestmark = pytest.mark.steward_extension


@pytest.fixture
def ds(tmp_path: Path):
    server = DsServer(DsService(tmp_path / "objects"), port=0).start()
    try:
        yield server
    finally:
        server.stop()


def _client(ds, actor: str, purpose: str = "navigate") -> DsClient:
    return DsClient(ds.url, actor, purpose)


OBS = {
    "world": "sim",
    "placeId": "kitchen-1",
    "observedAt": "2027-01-01T09:03:00+08:00",
    "validFrom": "2027-01-01T09:03:00+08:00",
    "validTo": "2027-01-01T09:20:00+08:00",
    "frame": "kitchen-local",
    "geometry": {"kind": "obstacle", "label": "cart", "boundsM": {"min": [1.2, 0.4, 0.0], "max": [1.8, 1.0, 0.9]}},
    "uncertaintyM": 0.05,
    "visibility": "shared",
    "deviceObservationId": "a-cart-1",
}


def test_health_does_not_require_an_actor(ds):
    from urllib.request import urlopen

    with urlopen(ds.url + "/v1/health", timeout=5) as resp:
        payload = json.loads(resp.read())
    assert payload["ok"] is True


def test_robot_a_publishes_and_robot_b_queries_the_shared_obstacle(ds):
    robot_a = _client(ds, "robot-a")
    stored = robot_a.request("POST", "/v1/maps/observations", OBS, idempotency_key="obs-1")
    assert stored["placeId"] == "kitchen-1"
    robot_b = _client(ds, "robot-b")
    result = robot_b.request("POST", "/v1/maps/query", {
        "world": "sim",
        "place": {"placeId": "kitchen-1"},
        "validAt": "2027-01-01T09:05:00+08:00",
        "knownAt": stored["recordedAt"],
        "purpose": "navigate",
        "character": {"widthM": 0.62, "turnRadiusM": 0.50},
    })
    assert result["unknown"] is False
    assert result["records"][0]["geometry"]["label"] == "cart"
    assert "gtPose" not in json.dumps(result)
    assert result["character"]["widthM"] == 0.62


def test_late_revision_is_hidden_from_the_original_known_at(ds):
    robot_a = _client(ds, "robot-a")
    stored = robot_a.request("POST", "/v1/maps/observations", OBS, idempotency_key="obs-late")
    robot_b = _client(ds, "robot-b")
    early = robot_b.request("POST", "/v1/maps/query", {
        "world": "sim",
        "place": {"building": "示例楼", "floor": 3, "room": "厨房"},
        "validAt": "2027-01-01T09:05:00+08:00",
        "knownAt": "2027-01-01T09:05:00+08:00",
        "purpose": "navigate",
    })
    assert early["unknown"] is True
    later = robot_b.request("POST", "/v1/maps/query", {
        "world": "sim",
        "place": {"placeId": "kitchen-1"},
        "validAt": "2027-01-01T09:05:00+08:00",
        "knownAt": stored["recordedAt"],
        "purpose": "navigate",
    })
    assert later["unknown"] is False


def test_outsider_cannot_read_maps_or_see_ground_truth_fields(ds):
    outsider = _client(ds, "outsider")
    with pytest.raises(DsError) as denied:
        outsider.request("POST", "/v1/maps/query", {
            "world": "sim",
            "place": {"placeId": "kitchen-1"},
            "validAt": "2027-01-01T09:05:00+08:00",
            "knownAt": "2027-01-01T09:10:00+08:00",
            "purpose": "navigate",
        })
    assert denied.value.status == 403
    robot_a = _client(ds, "robot-a")
    with pytest.raises(DsError) as rejected:
        robot_a.request("POST", "/v1/maps/observations", {**OBS, "gtPose": [0, 0, 0]}, idempotency_key="gt")
    assert rejected.value.status == 400


def test_unapproved_pick_is_hidden_until_approver_accepts_it(ds):
    robot_b = _client(ds, "robot-b", "pick")
    before = robot_b.request("POST", "/v1/isa/resolve", {
        "robotModel": "steward-bot",
        "system1Role": "manipulation",
        "instruction": "pick",
        "sceneTags": ["transparent-cup"],
        "deviceProfile": "single-arm-v2",
    }, purpose="pick")
    releases = {item["release"] for item in before["candidates"]}
    assert "pick-generic-v1" in releases
    assert "pick-transparent-v2" not in releases
    with pytest.raises(DsError) as blocked:
        robot_b.request("GET", "/v1/objects/pick-transparent-v2-package", raw=True, purpose="pick")
    assert blocked.value.status == 403
    trainer = _client(ds, "trainer", "train")
    accepted = trainer.request("POST", "/v1/releases", {
        "releaseId": "pick-transparent-v2b",
        "robotModel": "steward-bot",
        "system1Role": "manipulation",
        "instruction": "pick",
        "sceneTags": ["transparent-cup"],
        "package": "candidate-bytes",
    }, purpose="train", idempotency_key="rel-1")
    assert accepted["status"] == "candidate"
    approver = _client(ds, "approver", "approve")
    approver.request("POST", "/v1/releases/pick-transparent-v2/approve", {}, purpose="approve")
    after = robot_b.request("POST", "/v1/isa/resolve", {
        "robotModel": "steward-bot",
        "system1Role": "manipulation",
        "instruction": "pick",
        "sceneTags": ["transparent-cup"],
        "deviceProfile": "single-arm-v2",
    }, purpose="pick")
    assert "pick-transparent-v2" in {item["release"] for item in after["candidates"]}
    package = robot_b.request("GET", "/v1/objects/pick-transparent-v2-package", raw=True, purpose="pick")
    assert package == b"pick-transparent-v2-placeholder"


def test_help_message_is_delivered_before_it_is_claimed(ds):
    robot_b = _client(ds, "robot-b", "pick")
    trainer = _client(ds, "trainer", "train")
    conversation = robot_b.request("POST", "/v1/conversations", {
        "kind": "group",
        "members": ["robot-b", "trainer"],
        "task": "pick-transparent-cup",
    }, purpose="pick", idempotency_key="conv-1")
    message = robot_b.request("POST", f"/v1/conversations/{conversation['conversationId']}/messages", {
        "kind": "help",
        "text": "pick failed: gripper feedback cannot confirm the transparent cup",
    }, purpose="pick", idempotency_key="msg-1")
    assert message["delivered"] is True
    assert message["claimedBy"] is None
    inbox = trainer.request("GET", f"/v1/conversations/{conversation['conversationId']}/messages?after=0", purpose="train")
    assert inbox["messages"][0]["messageId"] == message["messageId"]
    claimed = trainer.request("POST", f"/v1/conversations/{conversation['conversationId']}/claims", {
        "messageId": message["messageId"],
    }, purpose="train", idempotency_key="claim-1")
    assert claimed["claimedBy"] == "trainer"
    with pytest.raises(DsError) as duplicate:
        robot_b.request("POST", f"/v1/conversations/{conversation['conversationId']}/claims", {
            "messageId": message["messageId"],
        }, purpose="pick", idempotency_key="claim-2")
    assert duplicate.value.status == 409
