"""Shared, opt-in fixtures for desktop tests."""

import gc

import pytest


@pytest.fixture
def release_tk_cycles():
    """Reclaim destroyed windows on the main thread before another test starts workers."""
    yield
    # A Tk root can outlive destroy() through Python callbacks. If the next
    # test's PNG or review worker collects it, Tcl runs finalizers off-thread.
    gc.collect()
