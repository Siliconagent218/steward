"""Steward Data System: shared maps, conversations and System 1 releases.

The service is off unless started explicitly. It stores reusable versions and evidence. It does
not advance the world clock, rewrite Ego State, or command actuators.
"""

from steward.ds.http import DsServer
from steward.ds.service import DsService

__all__ = ["DsServer", "DsService"]
