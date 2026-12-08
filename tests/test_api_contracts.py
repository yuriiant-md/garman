"""The farmer's shelf as the page lists it (#67): GET /contracts, the key's farmer only;
a fake model and Redis, real PDFs made by pymupdf, no network."""

from pathlib import Path

import pytest

from src.api.config import RateLimit
from src.api.uploads import part_path
from tests.test_api import CONFIG, KEY_B, serve
from tests.test_api_jobs import TWO_CLAUSES, desk_with_folder, pdf_bytes

pytestmark = pytest.mark.anyio


def put(folder: Path, contract_id: str, content: bytes) -> None:
    (folder / f"{contract_id}.pdf").write_bytes(content)


async def test_the_farmer_sees_each_own_contract_with_its_clauses(tmp_path: Path) -> None:
    # Arrange
    desk = desk_with_folder(tmp_path)
    put(desk.contracts, "k_001", pdf_bytes(TWO_CLAUSES))
    put(desk.contracts, "k_002", pdf_bytes("1.1. Price.\n1.2. Term.\n1.3. Fine."))

    # Act
    async with serve(("farmer_a", desk)) as client:
        reply = await client.get("/contracts")

    # Assert
    assert reply.status_code == 200
    assert reply.json() == {
        "farmer": "farmer_a",  # the key's own farmer, for the page's corner
        "contracts": [
            {"contract_id": "k_001", "clauses": 2, "note": None},
            {"contract_id": "k_002", "clauses": 3, "note": None},
        ],
    }


async def test_an_empty_shelf_is_an_empty_list(tmp_path: Path) -> None:
    async with serve(("farmer_a", desk_with_folder(tmp_path))) as client:
        reply = await client.get("/contracts")

    assert reply.json() == {"farmer": "farmer_a", "contracts": []}


async def test_a_contract_still_uploading_is_not_listed(tmp_path: Path) -> None:
    # Arrange: the job has not read k_002 yet, its file is a part
    desk = desk_with_folder(tmp_path)
    put(desk.contracts, "k_001", pdf_bytes(TWO_CLAUSES))
    part_path(desk.contracts, "k_002").write_bytes(pdf_bytes(TWO_CLAUSES))

    # Act
    async with serve(("farmer_a", desk)) as client:
        reply = await client.get("/contracts")

    # Assert
    assert [c["contract_id"] for c in reply.json()["contracts"]] == ["k_001"]


async def test_a_contract_that_cannot_be_read_is_listed_with_a_note(tmp_path: Path) -> None:
    desk = desk_with_folder(tmp_path)
    put(desk.contracts, "k_001", b"%PDF-1.7 not a real pdf")

    async with serve(("farmer_a", desk)) as client:
        (listed,) = (await client.get("/contracts")).json()["contracts"]

    assert listed["clauses"] == 0
    assert listed["note"]


async def test_another_farmer_sees_only_their_own_shelf(tmp_path: Path) -> None:
    # Arrange: both shelves under one root, as the service has them
    mine = desk_with_folder(tmp_path)
    theirs = desk_with_folder(tmp_path, farmer="farmer_b")
    assert mine.contracts.parent == theirs.contracts.parent
    put(mine.contracts, "k_001", pdf_bytes(TWO_CLAUSES))
    put(theirs.contracts, "k_009", pdf_bytes(TWO_CLAUSES))

    # Act
    async with serve(("farmer_a", mine), ("farmer_b", theirs), key=KEY_B) as client:
        reply = await client.get("/contracts")

    # Assert
    assert [c["contract_id"] for c in reply.json()["contracts"]] == ["k_009"]


async def test_no_key_is_a_401_and_no_list(tmp_path: Path) -> None:
    desk = desk_with_folder(tmp_path)
    put(desk.contracts, "k_001", pdf_bytes(TWO_CLAUSES))

    async with serve(("farmer_a", desk), key=None) as client:
        reply = await client.get("/contracts")

    assert reply.status_code == 401
    assert "k_001" not in reply.text


async def test_listing_reads_every_pdf_so_it_is_counted_against_the_rate_limit(
    tmp_path: Path,
) -> None:
    config = CONFIG.model_copy(update={"rate_limit": RateLimit(requests=1, window_s=60)})

    async with serve(("farmer_a", desk_with_folder(tmp_path)), config=config) as client:
        codes = [(await client.get("/contracts")).status_code for _ in range(2)]

    assert codes == [200, 429]
