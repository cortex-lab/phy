"""Shared fixtures of the bounded long-recording tests."""

import pytest

from phy.apps.large_recording.history_memory import HISTORY_MEMORY_ENV, WORKING_BYTES


@pytest.fixture(autouse=True)
def _fixed_history_memory_budget(monkeypatch):
    """Pin the parent-history budget: its default depends on the machine's memory.

    Tests of the default policy remove the variable explicitly.
    """
    monkeypatch.setenv(HISTORY_MEMORY_ENV, str(WORKING_BYTES))
