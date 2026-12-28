import pytest

from dram_per_token.awake import BLOCKS, IN_BLOCK
from dram_per_token.chain import SEEN
from dram_per_token.chain import texts as chain_texts
from dram_per_token.draws import plan
from dram_per_token.moe import SETUPS
from dram_per_token.server import ONE, PLAIN, ROW, report_answers
from dram_per_token.server import texts as server_texts
from dram_per_token.stages import texts as stages_texts
from tests.test_server import rows


def test_texts_are_new_and_every_model_draws() -> None:
    found = plan()
    assert len(set(found.texts)) == BLOCKS * IN_BLOCK
    assert not set(found.texts) & {*SEEN, *chain_texts(), *stages_texts(), *server_texts()}
    assert set(found.options) == set(SETUPS)
    assert all("--temp" in options and "--seed" in options for options in found.options.values())
    assert found.builds[ONE] == found.builds[ROW] != found.builds[PLAIN]


def test_the_report_leaves_out_what_chance_decides(capsys: pytest.CaptureFixture[str]) -> None:
    assert report_answers(rows(), drawn=True)
    text = capsys.readouterr().out
    assert text.count("questions  ") == 1 and text.count("speed  ") == 3
    assert "tokens as b13728" not in text
