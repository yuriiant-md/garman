import subprocess
from pathlib import Path

import pytest

from scripts import compare_ocr
from scripts.compare_ocr import (
    Comparison,
    char_error_rate,
    clause_numbers,
    compare_pages,
    field_errors,
)
from src.documents.photo import image_png
from src.extraction.scoring import FieldScore
from tests.test_documents_photo import phone_photo

PAGES = (
    (
        "ДОГОВІР ПОСТАВКИ № 1\n1. ПРЕДМЕТ ДОГОВОРУ\n1.1. Продавець передає пшеницю.\n"
        "1.2. Покупець приймає і оплачує її.\n"
    ),
    "2. ЦІНА\n2.1. Ціна 9 400 грн за тонну.\n2.2. Оплата протягом 5 днів.\n",
)


# --- characters


def test_the_same_text_has_no_errors() -> None:
    assert char_error_rate("1.1. Ціна 9 400 грн.", "1.1. Ціна 9 400 грн.") == 0.0


def test_one_wrong_character_in_ten_is_a_tenth() -> None:
    assert char_error_rate("Ціна 9 400", "Ціна 9 4O0") == pytest.approx(0.1)


def test_line_breaks_and_extra_spaces_are_not_errors() -> None:
    reference = "1.1. Продавець передає\nпшеницю."
    read = "1.1.  Продавець передає пшеницю.\n"

    assert char_error_rate(reference, read) == 0.0


def test_typography_is_not_a_reading_error() -> None:
    # the PDF's text layer: a soft hyphen at the line end, a typographic apostrophe and dash
    reference = "Товар нале\xad\nжить Постачальнику – він зобов’язується"
    read = "Товар належить Постачальнику - він зобов'язується"

    assert char_error_rate(reference, read) == 0.0


def test_an_ordinary_hyphen_is_kept_because_words_hold_it() -> None:
    assert char_error_rate("форс-мажор", "форсмажор") == pytest.approx(1 / 10)


def test_lost_text_counts_in_full() -> None:
    assert char_error_rate("Ціна 9 400", "") == 1.0


def test_an_empty_reference_cannot_be_measured() -> None:
    with pytest.raises(ValueError, match="empty reference"):
        char_error_rate("  \n", "текст")


# --- clause numbers, as get_clause finds them


def test_clause_numbers_are_the_ones_the_contracts_server_would_find() -> None:
    assert clause_numbers(PAGES) == frozenset({"1.1", "1.2", "2.1", "2.2"})


def test_a_lost_number_and_an_invented_one_are_both_counted() -> None:
    read = (
        PAGES[0],
        "2. ЦІНА\n2.1. Ціна 9 400 грн за тонну.\nОплата протягом 5 днів.\n2.3. Інше.\n",
    )

    comparison = compare_pages(PAGES, read)

    assert comparison.clauses_found == 3
    assert comparison.clauses_expected == 4
    assert comparison.lost == ("2.2",)
    assert comparison.invented == ("2.3",)


def test_a_page_with_no_text_is_compared_as_empty() -> None:
    comparison = compare_pages(PAGES, (PAGES[0], None))

    assert comparison.page_cer == (0.0, 1.0)
    assert comparison.lost == ("2.1", "2.2")


def test_the_page_count_must_match_the_reference() -> None:
    with pytest.raises(ValueError, match="2 reference pages, 1 read"):
        compare_pages(PAGES, (PAGES[0],))


def test_a_comparison_is_whole_text_cer_not_a_mean_of_pages() -> None:
    comparison = compare_pages(PAGES, PAGES)

    assert isinstance(comparison, Comparison)
    assert comparison.cer == 0.0


# --- local OCR


def test_tesseract_reads_the_photo_turned_upright_at_full_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    photo = phone_photo(tmp_path / "page_1.jpg", width=300, height=400)
    calls: list[tuple[list[str], bytes]] = []

    def fake_run(
        args: list[str], *, input: bytes, **kwargs: object
    ) -> subprocess.CompletedProcess[bytes]:
        calls.append((args, input))
        return subprocess.CompletedProcess(args, 0, stdout="1.1. Текст сторінки.\n".encode())

    monkeypatch.setattr(compare_ocr.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(compare_ocr.subprocess, "run", fake_run)

    reading = compare_ocr.read_with_tesseract([photo])

    [(args, sent)] = calls
    assert args[1] == "stdin"  # not the file: Tesseract does not turn a photo by its EXIF tag
    assert sent == image_png(photo)
    assert reading.pages == ("1.1. Текст сторінки.\n",)


def test_a_tesseract_failure_names_the_page_not_its_folder_or_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "secret_farm"
    folder.mkdir()
    photo = phone_photo(folder / "page_1.jpg", width=300, height=400)

    def failing_run(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        raise subprocess.CalledProcessError(1, args, stderr=f"cannot read {folder}".encode())

    monkeypatch.setattr(compare_ocr.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(compare_ocr.subprocess, "run", failing_run)

    with pytest.raises(SystemExit, match="page_1.jpg") as error:
        compare_ocr.read_with_tesseract([photo])

    assert "secret_farm" not in str(error.value)


# --- extraction


def test_the_extraction_summary_names_the_fields_that_went_wrong_without_values() -> None:
    scores = (
        FieldScore("price_per_tonne", 4100, 4100, correct=True, fabricated=False),
        FieldScore("contract_date", "2016-10-27", "2016-10-26", correct=False, fabricated=False),
        FieldScore("payment_days", None, 5, correct=False, fabricated=True),
        FieldScore("penalties[0].rate", None, None, correct=True, fabricated=False),
    )

    errors = field_errors(scores)

    assert errors == {"wrong_fields": ("contract_date",), "fabricated_fields": ("payment_days",)}
