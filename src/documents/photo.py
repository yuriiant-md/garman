"""A photographed contract page → its text: one page, one model call (#32).

The farmer photographs the contract page by page; the photos of one contract are a folder of
page_1.jpg, page_2.jpg, … The number orders them, and a missing page is refused: its clauses
would be gone without a trace, and the answers would cite the wrong page.

Privacy: the model sees the photo as it is, before any masking. Masking (src/documents/masking.py)
runs on the text the model writes out, like on a PDF's text, so nothing personal leaves the
server afterwards; the photo itself has already gone to the API.
"""

import base64
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import anthropic
import pymupdf
from anthropic.types import ImageBlockParam, Message, MessageParam

from src.extraction.anthropic_extractor import AnthropicConfig
from src.extraction.prompts import Prompt
from src.llm.calls import call_with_one_fix

PAGE_STEM = re.compile(r"page_([1-9][0-9]?)")  # page_1 … page_99, no leading zero
IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png"})
# The API scales a larger image down to about this long edge itself: sending more pixels only
# costs upload time. An A4 page at 1568 px still shows 10 pt type clearly enough to read.
MAX_LONG_EDGE = 1568
JPEG_QUALITY = 90
REQUEST = "Write out this page."
NO_TEXT = "The reply has no text. Write out the text of the page, as the rules say."
CUT_OFF = "the page text was cut off at max_tokens"


class PhotoError(ValueError):
    """Photos that cannot be read as pages; the message names a file, never its folder."""


@dataclass(frozen=True)
class PageText:
    text: str | None  # None when no usable text came: `error` says why
    error: str | None
    input_tokens: int
    output_tokens: int
    attempts: int


def page_photos(folder: Path) -> tuple[Path, ...]:
    """The page photos of one contract, page 1 first; a gap, a double or a HEIC is refused."""
    pages: dict[int, Path] = {}
    for path in sorted(folder.iterdir()):
        match = PAGE_STEM.fullmatch(path.stem)
        if match is None:
            continue
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            raise PhotoError(f"{path.name}: send the page as JPEG or PNG")
        number = int(match.group(1))
        if number in pages:
            raise PhotoError(f"page {number} is in more than one file")
        pages[number] = path
    if not pages:
        raise PhotoError("no page photos: expected page_1.jpg, page_2.jpg, …")
    missing = sorted(set(range(1, max(pages) + 1)) - pages.keys())
    if missing:
        raise PhotoError(f"page {missing[0]} is missing: photograph every page")
    return tuple(pages[number] for number in sorted(pages))


def image_jpeg(path: Path) -> bytes:
    """The photo for the model: upright, its long edge cut to MAX_LONG_EDGE, as JPEG."""
    return _upright(path, MAX_LONG_EDGE).tobytes("jpeg", jpg_quality=JPEG_QUALITY)


def image_png(path: Path) -> bytes:
    """The photo for local OCR: upright, every pixel, lossless. JPEG blurs small type, and on our
    photos Tesseract found 4 clauses in 31 fewer from it (REPORT.md, stage 3, section 9)."""
    return _upright(path, None).tobytes("png")


def _upright(path: Path, long_edge: int | None) -> pymupdf.Pixmap:
    """The photo turned upright, its long edge cut to long_edge (None keeps every pixel).

    A phone stores the pixels as the sensor took them, often on their side, and an EXIF tag says
    how to turn them. A Pixmap ignores the tag; an image opened as a document is turned by it.
    """
    try:
        # Only the pixel count is needed, as the page size below is in points, not pixels; pymupdf
        # has no cheaper way to it than a decode, which a page photographed once can afford.
        raw = pymupdf.Pixmap(path)
        pixels = max(raw.width, raw.height)
        del raw  # a 12 MP photo decodes to ≈ 36 MB, and the page is decoded again below
        with pymupdf.open(path) as document:
            page = document[0]
            target = pixels if long_edge is None else min(long_edge, pixels)
            zoom = target / max(page.rect.width, page.rect.height)
            return page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
    # pymupdf's own text names the full path; a bad format is its FzErrorBase, not RuntimeError
    except (pymupdf.mupdf.FzErrorBase, RuntimeError, ValueError):
        raise PhotoError(f"{path.name}: not a readable image") from None


class VisionReader:
    """Reads a page photo with a vision model; the SDK retries and times out on its own."""

    def __init__(
        self, config: AnthropicConfig, prompt: Prompt, client: anthropic.Anthropic | None = None
    ) -> None:
        self.config = config
        self.prompt = prompt
        self._client = client or anthropic.Anthropic(
            timeout=config.timeout_s, max_retries=config.max_retries
        )

    def read(self, photo: Path) -> PageText:
        """The page's text; ModelCallError when the API cannot be reached or refuses the call."""
        replies = call_with_one_fix(self._create, [_page_message(photo)], _check, _fix)
        return PageText(
            text=replies.value,
            error=replies.error,
            input_tokens=replies.input_tokens,
            output_tokens=replies.output_tokens,
            attempts=replies.attempts,
        )

    def _create(self, messages: Sequence[MessageParam]) -> Message:
        return self._client.messages.create(
            model=self.config.model,
            max_tokens=self.config.max_tokens,
            system=self.prompt.text,
            messages=list(messages),
        )


def _page_message(photo: Path) -> MessageParam:
    image: ImageBlockParam = {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": "image/jpeg",
            "data": base64.b64encode(image_jpeg(photo)).decode("ascii"),
        },
    }
    return {"role": "user", "content": [image, {"type": "text", "text": REQUEST}]}


def _check(reply: Message) -> tuple[str | None, str | None]:
    if reply.stop_reason == "max_tokens":  # half a page would pass for a whole one
        return None, CUT_OFF
    text = "".join(block.text for block in reply.content if block.type == "text").strip()
    return (text, None) if text else (None, NO_TEXT)


def _fix(reply: Message, error: str) -> list[MessageParam]:
    """An empty reply cannot be sent back as an assistant turn: the API rejects empty text, so
    only the request is added; the API joins it to the user turn before it."""
    return [{"role": "user", "content": error}]
