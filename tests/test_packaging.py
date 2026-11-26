"""The packaged example configs stay identical to config/examples."""

from __future__ import annotations

from importlib import resources

from conftest_helpers import ROOT

NAMES = ("pates_closed_loop.yaml", "pates_closed_loop_stations.json")


def test_packaged_examples_match_repository_copies():
    pkg = resources.files("pates") / "examples"
    for name in NAMES:
        assert (pkg / name).read_bytes() == (ROOT / "config/examples" / name).read_bytes(), name
