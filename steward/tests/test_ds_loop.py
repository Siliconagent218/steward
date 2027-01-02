"""Local closed loop: two robots, one room, one pick, two implementations."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from steward.ds.client import DsClient
from steward.ds.http import DsServer
from steward.ds.service import DsService
from steward.ds.sync import DsSync, collaboration_enabled

pytestmark = pytest.mark.steward_extension


@pytest.fixture
def ds(tmp_path: Path):
    server = DsServer(DsService(tmp_path / "objects"), port=0).start()
    try:
        yield server
    finally:
        server.stop()


def test_two_robots_share_a_kitchen_map_and_switch_pick_after_approval(ds, tmp_path: Path, monkeypatch):
    monkeypatch.delenv("STEWARD_DS_URL", raising=False)
    monkeypatch.delenv("STEWARD_DS_COLLAB", raising=False)
    assert collaboration_enabled() is False

    sync_a = DsSync(DsClient(ds.url, "robot-a"), tmp_path / "a", tmp_path / "a-session.jsonl")
    sync_b = DsSync(DsClient(ds.url, "robot-b", "pick"), tmp_path / "b", tmp_path / "b-session.jsonl")
    published = sync_a.publish_observation({
        "world": "sim",
        "placeId": "kitchen-1",
        "observedAt": "2027-01-01T09:03:00+08:00",
        "validFrom": "2027-01-01T09:03:00+08:00",
        "validTo": "2027-01-01T09:20:00+08:00",
        "frame": "kitchen-local",
        "geometry": {"kind": "obstacle", "label": "cart", "boundsM": {"min": [1.2, 0.4, 0.0], "max": [1.8, 1.0, 0.9]}},
        "uncertaintyM": 0.05,
        "visibility": "shared",
        "deviceObservationId": "loop-cart-1",
    }, "loop-obs-1")
    query = sync_b.query_map({
        "world": "sim",
        "place": {"placeId": "kitchen-1"},
        "validAt": "2027-01-01T09:05:00+08:00",
        "knownAt": published["recordedAt"],
        "purpose": "navigate",
        "character": {"widthM": 0.62, "turnRadiusM": 0.50},
    })
    assert query["records"][0]["geometry"]["label"] == "cart"
    assert query["character"]["widthM"] == 0.62

    before = sync_b.resolve_pick(["transparent-cup"])
    assert {item["release"] for item in before["candidates"]} == {"pick-generic-v1"}
    sync_b.stage_release("pick-generic-v1")
    assert sync_b.activate_release("pick-generic-v1") == "pick-generic-v1"

    robot_b = DsClient(ds.url, "robot-b", "pick")
    trainer = DsClient(ds.url, "trainer", "train")
    conversation = robot_b.request("POST", "/v1/conversations", {
        "kind": "group",
        "members": ["robot-b", "trainer"],
        "task": "pick-transparent-cup",
    }, purpose="pick", idempotency_key="loop-conv")
    help_message = robot_b.request("POST", f"/v1/conversations/{conversation['conversationId']}/messages", {
        "kind": "help",
        "text": "pick failed on the transparent cup",
    }, purpose="pick", idempotency_key="loop-help")
    trainer.request("POST", f"/v1/conversations/{conversation['conversationId']}/claims", {
        "messageId": help_message["messageId"],
    }, purpose="train", idempotency_key="loop-claim")
    trainer.request("POST", f"/v1/conversations/{conversation['conversationId']}/messages", {
        "kind": "result",
        "text": "retest requested; candidate pick-transparent-v2 awaits approval",
    }, purpose="train", idempotency_key="loop-retest")
    DsClient(ds.url, "approver", "approve").request(
        "POST", "/v1/releases/pick-transparent-v2/approve", {}, purpose="approve"
    )

    after = sync_b.resolve_pick(["transparent-cup"])
    assert "pick-transparent-v2" in {item["release"] for item in after["candidates"]}
    sync_b.stage_release("pick-transparent-v2")
    assert sync_b.activate_release("pick-transparent-v2") == "pick-transparent-v2"
    assert sync_b.local_stop_available() is True

    log_lines = (tmp_path / "b-session.jsonl").read_text(encoding="utf-8").strip().splitlines()
    kinds = [json.loads(line)["kind"] for line in log_lines]
    assert "map_query" in kinds
    assert "isa_activated" in kinds


def test_download_failure_keeps_the_current_release(ds, tmp_path: Path):
    sync_b = DsSync(DsClient(ds.url, "robot-b", "pick"), tmp_path / "b", tmp_path / "b-session.jsonl")
    sync_b.stage_release("pick-generic-v1")
    sync_b.activate_release("pick-generic-v1")
    with pytest.raises(Exception):
        sync_b.stage_release("pick-transparent-v2")
    assert sync_b.active_release == "pick-generic-v1"
    ds.stop()
    assert sync_b.local_stop_available() is True
    assert sync_b.cached_map() is None
