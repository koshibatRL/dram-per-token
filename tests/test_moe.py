import sys

import pytest

from dram_per_token.moe import picked


def test_arguments_pick_from_every_group(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["program", "b"])
    assert picked(["a", "b"], ["c", "d"]) == [["b"], ["c", "d"]]


def test_an_unknown_argument_starts_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["program", "b", "typo"])
    with pytest.raises(SystemExit, match="typo"):
        picked(["a", "b"])
