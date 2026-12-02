import base64
import json
import struct
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf
import pytest

from src.documents.photo import (
    MAX_LONG_EDGE,
    NO_TEXT,
    TRANSCRIPT_NAME,
    PageText,
    PhotoError,
    Transcription,
    VisionReader,
    image_jpeg,
    image_png,
    page_photos,
    transcribe_folder,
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


ROTATE_90_CLOCKWISE = 6  # EXIF Orientation: how a phone held upright stores its photo


def with_orientation(jpeg: bytes, orientation: int) -> bytes:
    """The JPEG with an EXIF block that holds one tag, Orientation (0x0112), as a phone writes it:
    the pixels stay as the sensor took them, the tag says how to turn them for viewing."""
    entry = struct.pack(">HHIHH", 0x0112, 3, 1, orientation, 0)  # SHORT, one value, padded
    tiff = b"MM\x00\x2a" + struct.pack(">I", 8) + struct.pack(">H", 1) + entry + b"\0\0\0\0"
    exif = b"Exif\0\0" + tiff
    return jpeg[:2] + b"\xff\xe1" + struct.pack(">H", len(exif) + 2) + exif + jpeg[2:]


def phone_photo(path: Path, width: int, height: int) -> Path:
    """A page shot upright: stored lying on its side (height × width), turned back by the tag."""
    sideways = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, height, width), False)
    sideways.clear_with(255)
    path.write_bytes(with_orientation(sideways.tobytes("jpeg"), ROTATE_90_CLOCKWISE))
    return path


def banded_photo(path: Path, orientation: int) -> Path:
    """A 300 × 400 page with a dark band along its top, stored as a phone stores it for this
    EXIF orientation: 3 upside down, 6 and 8 on their side (6 turns clockwise to view, 8 back)."""
    width, height = (400, 300) if orientation in (6, 8) else (300, 400)
    band = {  # where the page's top is stored
        3: pymupdf.IRect(0, height * 3 // 4, width, height),  # at the bottom
        6: pymupdf.IRect(0, 0, width // 4, height),  # at the left
        8: pymupdf.IRect(width * 3 // 4, 0, width, height),  # at the right
    }[orientation]
    pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, width, height), False)
    pixmap.clear_with(255)
    pixmap.set_rect(band, (0, 0, 0))
    path.write_bytes(with_orientation(pixmap.tobytes("jpeg"), orientation))
    return path


@pytest.mark.parametrize("orientation", [3, 6, 8])
def test_a_phone_photo_is_turned_by_its_exif_orientation_so_its_top_is_on_top(
    tmp_path: Path, orientation: int
) -> None:
    path = banded_photo(tmp_path / "page_1.jpg", orientation)

    upright = pymupdf.Pixmap(image_jpeg(path))

    assert (upright.width, upright.height) == (300, 400)
    assert sum(upright.pixel(150, 20)) < 100  # the dark band
    assert sum(upright.pixel(150, 380)) > 600  # the white page below it


def test_a_large_phone_photo_is_turned_before_it_is_scaled(tmp_path: Path) -> None:
    path = phone_photo(tmp_path / "page_1.jpg", width=3024, height=4032)

    width, height = jpeg_size(image_jpeg(path))

    assert height == MAX_LONG_EDGE
    assert width == pytest.approx(MAX_LONG_EDGE * 3 / 4, abs=1)


def test_a_scan_marked_300_dpi_keeps_its_pixels(tmp_path: Path) -> None:
    pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 600, 800), False)
    pixmap.clear_with(255)
    pixmap.set_dpi(300, 300)  # 800 px at 300 dpi is a page 192 points tall
    pixmap.save(tmp_path / "page_1.png")

    assert jpeg_size(image_jpeg(tmp_path / "page_1.png")) == (600, 800)


def test_for_local_ocr_the_photo_is_upright_full_size_and_lossless(tmp_path: Path) -> None:
    path = phone_photo(tmp_path / "page_1.jpg", width=3024, height=4032)

    data = image_png(path)

    assert data.startswith(b"\x89PNG")  # JPEG blurs small type, and Tesseract reads less of it
    assert jpeg_size(data) == (3024, 4032)


def test_a_broken_image_for_local_ocr_is_refused_without_naming_its_folder(
    tmp_path: Path,
) -> None:
    path = tmp_path / "secret_farm" / "page_1.png"
    path.parent.mkdir()
    path.write_bytes(b"not an image")

    with pytest.raises(PhotoError, match="page_1.png") as error:
        image_png(path)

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


def test_the_reader_names_the_model_and_prompt_its_text_comes_from() -> None:
    reader = VisionReader(HAIKU_55, PROMPT, client=FakeClient([]))  # type: ignore[arg-type]

    assert reader.source == {"model": "claude-haiku-5-5", "prompt": "v1"}


# --- a folder of photos read once


@dataclass
class FakeReader:
    """Reads each photo as the text given for its name; None is a page the model gave no text."""

    texts: dict[str, str | None]
    source: dict[str, str] = field(default_factory=lambda: {"model": "m", "prompt": "v1"})
    read_photos: list[str] = field(default_factory=list)

    def read(self, photo: Path) -> PageText:
        self.read_photos.append(photo.name)
        text = self.texts[photo.name]
        return PageText(
            text=text,
            error=None if text else NO_TEXT,
            input_tokens=1000,
            output_tokens=300,
            attempts=1 if text else 2,
        )


def test_page_texts_next_to_the_photos_are_not_taken_for_pages(tmp_path: Path) -> None:
    photo(tmp_path / "page_1.jpg")
    (tmp_path / "page_1.txt").write_text("1.1. Ціна.", encoding="utf-8")
    (tmp_path / TRANSCRIPT_NAME).write_text("{}", encoding="utf-8")

    assert page_photos(tmp_path) == (tmp_path / "page_1.jpg",)


def test_each_page_is_written_next_to_its_photo(tmp_path: Path) -> None:
    photo(tmp_path / "page_1.jpg")
    photo(tmp_path / "page_2.png")
    reader = FakeReader({"page_1.jpg": "1.1. Ціна.", "page_2.png": "2.1. Оплата."})

    done = transcribe_folder(tmp_path, reader)

    assert (tmp_path / "page_1.txt").read_text(encoding="utf-8") == "1.1. Ціна."
    assert (tmp_path / "page_2.txt").read_text(encoding="utf-8") == "2.1. Оплата."
    assert done == Transcription(
        written=(1, 2), kept=(), failed=(), input_tokens=2000, output_tokens=600
    )


def test_a_page_read_before_is_not_paid_for_again(tmp_path: Path) -> None:
    photo(tmp_path / "page_1.jpg")
    photo(tmp_path / "page_2.jpg")
    (tmp_path / "page_1.txt").write_text("1.1. Ціна.", encoding="utf-8")
    reader = FakeReader({"page_2.jpg": "2.1. Оплата."})

    done = transcribe_folder(tmp_path, reader)

    assert reader.read_photos == ["page_2.jpg"]
    assert (done.written, done.kept) == ((2,), (1,))


def test_a_page_with_no_text_is_not_written_so_the_next_run_reads_it_again(
    tmp_path: Path,
) -> None:
    photo(tmp_path / "page_1.jpg")
    photo(tmp_path / "page_2.jpg")
    reader = FakeReader({"page_1.jpg": "1.1. Ціна.", "page_2.jpg": None})

    done = transcribe_folder(tmp_path, reader)

    assert done.failed == ((2, NO_TEXT),)
    assert not (tmp_path / "page_2.txt").exists()
    assert (done.input_tokens, done.output_tokens) == (2000, 600)  # a failed page is paid too


def test_the_transcript_says_which_model_and_prompt_wrote_each_page(tmp_path: Path) -> None:
    photo(tmp_path / "page_1.jpg")
    transcribe_folder(tmp_path, FakeReader({"page_1.jpg": "1.1. Ціна."}))
    photo(tmp_path / "page_2.jpg")
    later = FakeReader({"page_2.jpg": "2.1. Оплата."}, source={"model": "m", "prompt": "v2"})

    transcribe_folder(tmp_path, later)

    transcript = json.loads((tmp_path / TRANSCRIPT_NAME).read_text(encoding="utf-8"))
    assert transcript == {
        "1": {"model": "m", "prompt": "v1", "input_tokens": 1000, "output_tokens": 300},
        "2": {"model": "m", "prompt": "v2", "input_tokens": 1000, "output_tokens": 300},
    }


def test_a_page_text_in_capitals_is_not_taken_for_a_page(tmp_path: Path) -> None:
    photo(tmp_path / "page_1.jpg")
    (tmp_path / "page_2.TXT").write_text("1.1. Ціна.", encoding="utf-8")

    assert page_photos(tmp_path) == (tmp_path / "page_1.jpg",)


def test_a_page_whose_text_fails_to_be_written_leaves_no_file_so_it_is_read_again(
    tmp_path: Path,
) -> None:
    photo(tmp_path / "page_1.jpg")
    unwritable = "1.1. Ціна \ud800"  # a lone surrogate fails in UTF-8, as a full disk would

    with pytest.raises(UnicodeEncodeError):
        transcribe_folder(tmp_path, FakeReader({"page_1.jpg": unwritable}))

    assert sorted(path.name for path in tmp_path.iterdir()) == ["page_1.jpg"]
