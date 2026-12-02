from pathlib import Path

import pytest

from scripts import transcribe_photos
from src.documents.photo import TRANSCRIPT_NAME, PageText
from src.llm.calls import CallKind, ModelCallError
from tests.test_documents_photo import FakeReader, photo


def contract_folder(root: Path, farmer: str = "farmer_a", contract: str = "k_002") -> Path:
    folder = root / farmer / contract
    photo(folder / "page_1.jpg")
    photo(folder / "page_2.jpg")
    return folder


def use_reader(monkeypatch: pytest.MonkeyPatch, reader: FakeReader) -> None:
    monkeypatch.setattr(transcribe_photos, "build_reader", lambda: reader)
    monkeypatch.setattr(transcribe_photos, "load_prices", lambda section: (0.1, 0.5))


def no_reader() -> FakeReader:
    raise AssertionError("the API must not be called for a request that is refused")


@pytest.mark.parametrize(
    ("farmer", "contract"), [("../farmer_b", "k_002"), ("farmer_a", "k_002/../../x"), ("A", "k")]
)
def test_an_id_that_could_be_a_path_is_refused_before_any_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, farmer: str, contract: str
) -> None:
    monkeypatch.setattr(transcribe_photos, "build_reader", no_reader)

    with pytest.raises(SystemExit, match="invalid"):
        transcribe_photos.main([farmer, contract, "--root", str(tmp_path)])


def test_a_contract_with_no_photo_folder_is_refused_before_any_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "farmer_a").mkdir()
    monkeypatch.setattr(transcribe_photos, "build_reader", no_reader)

    with pytest.raises(SystemExit, match="no photo folder k_002 for farmer_a"):
        transcribe_photos.main(["farmer_a", "k_002", "--root", str(tmp_path)])


def test_the_pages_are_written_and_the_price_is_told(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = contract_folder(tmp_path)
    use_reader(monkeypatch, FakeReader({"page_1.jpg": "1.1. Ціна.", "page_2.jpg": "2.1. Строк."}))

    code = transcribe_photos.main(["farmer_a", "k_002", "--root", str(tmp_path)])

    assert code == 0
    assert (folder / "page_2.txt").read_text(encoding="utf-8") == "2.1. Строк."
    assert (folder / TRANSCRIPT_NAME).is_file()
    out = capsys.readouterr().out
    assert "read 2, kept 0" in out
    assert "$0.0005" in out  # 2000 tokens in at $0.1 and 600 out at $0.5 per 1M


def test_a_page_left_unread_fails_the_run_and_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    contract_folder(tmp_path)
    use_reader(monkeypatch, FakeReader({"page_1.jpg": "1.1. Ціна.", "page_2.jpg": None}))

    code = transcribe_photos.main(["farmer_a", "k_002", "--root", str(tmp_path)])

    assert code == 1
    assert "page 2:" in capsys.readouterr().out


def test_a_missing_page_is_told_plainly_before_any_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "farmer_a" / "k_002"
    photo(folder / "page_2.jpg")
    monkeypatch.setattr(transcribe_photos, "build_reader", no_reader)

    with pytest.raises(SystemExit, match="k_002: page 1 is missing"):
        transcribe_photos.main(["farmer_a", "k_002", "--root", str(tmp_path)])


def test_an_unreachable_model_stops_the_run_and_keeps_the_pages_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = contract_folder(tmp_path)

    class BrokenAfterOnePage(FakeReader):
        def read(self, photo: Path) -> PageText:
            if self.read_photos:
                raise ModelCallError(CallKind.CONNECTION, "the API is unreachable")
            return super().read(photo)

    use_reader(monkeypatch, BrokenAfterOnePage({"page_1.jpg": "1.1. Ціна."}))

    with pytest.raises(SystemExit, match="the API is unreachable.*run the command again"):
        transcribe_photos.main(["farmer_a", "k_002", "--root", str(tmp_path)])

    assert (folder / "page_1.txt").is_file()
