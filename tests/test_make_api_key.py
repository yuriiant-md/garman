"""make api-key (#50): a new key for the farmer, and the line of its hash for .env."""

import pytest

from scripts.make_api_key import main
from src.api.keys import parse_keys


def test_the_printed_key_lets_the_farmer_in_by_the_printed_line(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["farmer_c"]) == 0

    lines = [line.strip() for line in capsys.readouterr().out.splitlines() if line.strip()]
    key = lines[lines.index(next(line for line in lines if line.startswith("Key"))) + 1]
    entry = next(line for line in lines if line.startswith("farmer_c:"))
    assert key not in entry
    caller = parse_keys(entry).caller(key)
    assert caller is not None
    assert caller.farmer == "farmer_c"


def test_two_runs_make_two_keys(capsys: pytest.CaptureFixture[str]) -> None:
    main(["farmer_c"])
    main(["farmer_c"])

    entries = [line for line in capsys.readouterr().out.split() if line.startswith("farmer_c:")]
    assert len(set(entries)) == 2


@pytest.mark.parametrize("farmer", ["../farmer_c", "Farmer C", ""])
def test_a_farmer_that_is_not_an_id_is_refused(farmer: str) -> None:
    with pytest.raises(SystemExit) as stop:
        main([farmer])

    assert stop.value.code == 2
