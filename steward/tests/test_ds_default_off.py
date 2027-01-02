"""DS stays off unless an operator starts it."""

from __future__ import annotations

import pytest

from steward.cli import main
from steward.ds.sync import collaboration_enabled, ds_url

pytestmark = pytest.mark.steward_extension


def test_cli_lists_ds_and_up_does_not_require_it(capsys):
    with pytest.raises(SystemExit) as stopped:
        main(["--help"])
    assert stopped.value.code == 0
    help_text = capsys.readouterr().out
    assert "ds" in help_text
    with pytest.raises(SystemExit) as up_help:
        main(["up", "--help"])
    assert up_help.value.code == 0
    up_text = capsys.readouterr().out
    assert "--scenario" in up_text
    assert "STEWARD_DS" not in up_text


def test_collaboration_stays_closed_without_explicit_flags(monkeypatch):
    monkeypatch.delenv("STEWARD_DS_URL", raising=False)
    monkeypatch.delenv("STEWARD_DS_COLLAB", raising=False)
    assert ds_url() is None
    assert collaboration_enabled() is False
    monkeypatch.setenv("STEWARD_DS_URL", "http://127.0.0.1:7430")
    assert collaboration_enabled() is False
    monkeypatch.setenv("STEWARD_DS_COLLAB", "1")
    assert collaboration_enabled() is True
