import base64
from pathlib import Path

import pymupdf
import pytest

from src.documents.photo import (
    MAX_LONG_EDGE,
    NO_TEXT,
    PageText,
    PhotoError,
    VisionReader,
    image_jpeg,
    page_photos,
)
from src.extraction.prompts import Prompt
from tests.test_anthropic_extractor import HAIKU_55, FakeClient, text_reply

PROMPT = Prompt(version="v1", text="Перепиши сторінку дослівно.", sha256="abc")


def photo(path: Path, width: int = 300, height: int = 400) -> Path:
    pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, width, height), False)
    pixmap.clear_with(255)
    path.parent.mkdir(parents=True, exist_ok=True)
    pixmap.save(path)
    return path


def jpeg_size(data: bytes) -> tuple[int, int]:
    pixmap = pymupdf.Pixmap(data)
    return pixmap.width, pixmap.height


# --- the pages of a photographed contract


def test_pages_are_ordered_by_their_number_not_by_name(tmp_path: Path) -> None:
    for number in (10, 2, 1, 9, 3, 4, 5, 6, 7, 8):
        photo(tmp_path / f"page_{number}.jpg")

    pages = page_photos(tmp_path)

    assert [path.stem for path in pages] == [f"page_{n}" for n in range(1, 11)]


def test_files_that_are_not_pages_are_left_out(tmp_path: Path) -> None:
    photo(tmp_path / "page_1.png")
    (tmp_path / "notes.txt").write_text("не сторінка", encoding="utf-8")
    (tmp_path / ".DS_Store").write_bytes(b"\0")

    assert page_photos(tmp_path) == (tmp_path / "page_1.png",)


def test_a_missing_page_is_refused_because_clauses_would_be_lost(tmp_path: Path) -> None:
    photo(tmp_path / "page_1.jpg")
    photo(tmp_path / "page_3.jpg")

    with pytest.raises(PhotoError, match="page 2 is missing"):
        page_photos(tmp_path)


def test_one_page_in_two_files_is_refused(tmp_path: Path) -> None:
    photo(tmp_path / "page_1.jpg")
    photo(tmp_path / "page_1.png")

    with pytest.raises(PhotoError, match="page 1 is in more than one file"):
        page_photos(tmp_path)


def test_a_page_in_a_format_the_model_cannot_read_is_refused(tmp_path: Path) -> None:
    (tmp_path / "page_1.heic").write_bytes(b"\0")

    with pytest.raises(PhotoError, match="JPEG or PNG"):
        page_photos(tmp_path)


def test_a_folder_with_no_pages_is_refused(tmp_path: Path) -> None:
    with pytest.raises(PhotoError, match="no page photos"):
        page_photos(tmp_path)


# --- the image sent to the model


def test_a_large_photo_is_scaled_down_to_the_long_edge_keeping_its_shape(tmp_path: Path) -> None:
    path = photo(tmp_path / "page_1.png", width=3000, height=4000)

    width, height = jpeg_size(image_jpeg(path))

    assert height == MAX_LONG_EDGE
    assert width == pytest.approx(MAX_LONG_EDGE * 3 / 4, abs=1)


def test_a_small_photo_keeps_its_size(tmp_path: Path) -> None:
    path = photo(tmp_path / "page_1.png", width=300, height=400)

    assert jpeg_size(image_jpeg(path)) == (300, 400)


def test_a_broken_image_is_refused_without_naming_its_folder(tmp_path: Path) -> None:
    path = tmp_path / "secret_farm" / "page_1.jpg"
    path.parent.mkdir()
    path.write_bytes(b"not an image")

    with pytest.raises(PhotoError, match="page_1.jpg") as error:
        image_jpeg(path)

    assert "secret_farm" not in str(error.value)


# --- one page, one call


def read(tmp_path: Path, outcome: object) -> tuple[PageText, FakeClient]:
    client = FakeClient(outcome)
    reader = VisionReader(HAIKU_55, PROMPT, client=client)  # type: ignore[arg-type]
    page = reader.read(photo(tmp_path / "page_1.jpg"))
    return page, client


def test_the_page_text_is_the_reply_with_its_tokens(tmp_path: Path) -> None:
    page, client = read(tmp_path, text_reply("1.1. Ціна — 9 400 грн за тонну.\n"))

    assert page.text == "1.1. Ціна — 9 400 грн за тонну."
    assert page.error is None
    assert (page.input_tokens, page.output_tokens, page.attempts) == (1200, 300, 1)
    assert len(client.calls) == 1


def test_one_call_sends_the_prompt_as_system_and_the_photo_as_jpeg(tmp_path: Path) -> None:
    _, client = read(tmp_path, text_reply("1.1. Ціна."))

    call = client.calls[0]
    assert call["model"] == "claude-haiku-5-5"
    assert call["system"] == PROMPT.text
    [message] = call["messages"]
    image, request = message["content"]
    assert image["source"]["media_type"] == "image/jpeg"
    assert base64.b64decode(image["source"]["data"])[:2] == b"\xff\xd8"  # a JPEG
    assert request["type"] == "text"


def test_an_empty_reply_is_asked_once_more_and_both_are_paid(tmp_path: Path) -> None:
    page, client = read(tmp_path, [text_reply("  \n"), text_reply("1.1. Ціна.")])

    assert page.text == "1.1. Ціна."
    assert (page.input_tokens, page.output_tokens, page.attempts) == (2400, 600, 2)
    assert client.calls[1]["messages"][-1] == {"role": "user", "content": NO_TEXT}


def test_a_page_still_empty_after_the_fix_has_no_text_and_says_why(tmp_path: Path) -> None:
    page, _ = read(tmp_path, [text_reply(""), text_reply("")])

    assert page.text is None
    assert page.error == NO_TEXT
    assert page.attempts == 2


def test_a_cut_off_page_is_not_kept_or_asked_again(tmp_path: Path) -> None:
    page, client = read(tmp_path, text_reply("1.1. Ціна — 9 4", stop_reason="max_tokens"))

    assert page.text is None
    assert page.error is not None and "cut off" in page.error
    assert len(client.calls) == 1
