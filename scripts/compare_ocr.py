"""Photo → text: a vision model against local OCR (Tesseract) on photographed pages (#32).

    uv run --env-file .env python -m scripts.compare_ocr prozorro_001 [--readers vision tesseract]
        [--extract]

The photos are data/raw/photos/<doc_id>/page_N.jpg, pages of a printed Prozorro contract; the
reference is the text layer of the same PDF, so nothing is labelled by hand. Measured per reader:
character error rate (CER), the clause numbers get_clause would find, lost and invented ones,
what masking still catches, seconds per page and the price. --extract (paid, ≈ $0.01) also
extracts the Deal from the PDF text and from each reader's text and scores it against golden.

The texts read stay in data/raw/photos/<doc_id>/read/ (git-ignored: the photos are unmasked);
results/stage3/photos/<start>/ gets the numbers only, never a contract's text.
"""

import argparse
import csv
import json
import re
import shutil
import subprocess
import time
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from src.documents.contract import NoTextError, contract_clauses, contract_document
from src.documents.masking import mask_parts
from src.documents.pdf import pdf_pages
from src.documents.photo import VisionReader, image_png, page_photos
from src.extraction.metrics import REFERENCE_DIRS, cost_usd, load_references
from src.extraction.prompts import load_prompt
from src.extraction.run import (
    build_extractor,
    default_sampling,
    load_anthropic_config,
    load_prices,
)
from src.extraction.sampling import load_sampling
from src.extraction.scoring import Counts, FieldScore, score_deal
from src.rag.structure import CLAUSE_REF

MODEL = "haiku-5.5"  # the production model of stage 1 reads the photos too
TRANSCRIBE_PROMPT = Path("prompts/transcribe_v1.md")
EXTRACT_PROMPT = Path("prompts/extract_v2.md")  # production (prompts/CHANGELOG.md, v3)
PHOTOS_DIR = Path("data/raw/photos")
PROZORRO_RAW = Path("data/raw/prozorro")
PROZORRO_SOURCES = Path("data/prozorro_sources.csv")
RESULTS_DIR = Path("results/stage3/photos")
TESSERACT_LANGUAGE = "ukr"
TESSERACT_TIMEOUT_S = 120
READERS = ("vision", "tesseract")
SOFT_HYPHEN = re.compile(r"\xad\s*")  # with the line break after it: the word is one again
# typographic apostrophes (’ ʼ) and dashes (– —) read as the plain ones
SAME_CHARACTER = str.maketrans({"’": "'", "ʼ": "'", "–": "-", "—": "-"})


@dataclass(frozen=True)
class Comparison:
    page_cer: tuple[float, ...]
    cer: float  # of the whole text, not a mean of pages: a long page weighs more
    clauses_expected: int
    clauses_found: int  # of the expected ones
    lost: tuple[str, ...]
    invented: tuple[str, ...]  # numbers the reference does not have: a misread digit


@dataclass(frozen=True)
class Reading:
    reader: str
    pages: tuple[str | None, ...]
    seconds: tuple[float, ...]
    input_tokens: int = 0
    output_tokens: int = 0


def flat(text: str) -> str:
    """One form of each character and single spaces: a line break is layout, not an error.

    Typography is not reading either: a soft hyphen splits a word only at a line end, and an
    apostrophe or a dash typed one way or another is the same text. An ordinary hyphen stays:
    words such as «форс-мажор» hold one.
    """
    joined = SOFT_HYPHEN.sub("", unicodedata.normalize("NFC", text))
    return " ".join(joined.translate(SAME_CHARACTER).split())


def edit_distance(a: str, b: str) -> int:
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, start=1):
        current = [i]
        for j, char_b in enumerate(b, start=1):
            current.append(
                min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (char_a != char_b))
            )
        previous = current
    return previous[-1]


def char_error_rate(reference: str, read: str) -> float:
    expected = flat(reference)
    if not expected:
        raise ValueError("empty reference: nothing to measure the text against")
    return edit_distance(expected, flat(read)) / len(expected)


def clause_numbers(pages: Sequence[str | None]) -> frozenset[str]:
    """The numbers get_clause would find: the contracts server's own clause detection."""
    try:
        document = contract_document("photo", [page or "" for page in pages])
    except NoTextError:
        return frozenset()
    return frozenset(
        unit.ref.removeprefix(CLAUSE_REF)
        for unit in contract_clauses(document)
        if unit.ref is not None and unit.ref.startswith(CLAUSE_REF)
    )


def compare_pages(reference: Sequence[str], read: Sequence[str | None]) -> Comparison:
    if len(reference) != len(read):
        raise ValueError(f"{len(reference)} reference pages, {len(read)} read")
    expected, found = clause_numbers(reference), clause_numbers(read)
    return Comparison(
        page_cer=tuple(
            char_error_rate(page, text or "") for page, text in zip(reference, read, strict=True)
        ),
        cer=char_error_rate("\n".join(reference), "\n".join(text or "" for text in read)),
        clauses_expected=len(expected),
        clauses_found=len(expected & found),
        lost=_by_number(expected - found),
        invented=_by_number(found - expected),
    )


def _by_number(numbers: frozenset[str]) -> tuple[str, ...]:
    return tuple(sorted(numbers, key=lambda number: tuple(map(int, number.split(".")))))


# --- readers


def read_with_vision(photos: Sequence[Path]) -> Reading:
    reader = VisionReader(load_anthropic_config(section=MODEL), load_prompt(TRANSCRIBE_PROMPT))
    pages, seconds, tokens_in, tokens_out = [], [], 0, 0
    for photo in photos:
        started = time.perf_counter()
        page = reader.read(photo)
        seconds.append(time.perf_counter() - started)
        pages.append(page.text)
        tokens_in, tokens_out = tokens_in + page.input_tokens, tokens_out + page.output_tokens
        if page.error:
            print(f"vision, {photo.name}: {page.error}")
    return Reading("vision", tuple(pages), tuple(seconds), tokens_in, tokens_out)


def read_with_tesseract(photos: Sequence[Path]) -> Reading:
    """The full-size photo: Tesseract reads small type better from more pixels. It gets the photo
    turned upright on stdin, not the file: it ignores the EXIF tag a phone turns its photos by."""
    if shutil.which("tesseract") is None:
        raise SystemExit("tesseract is not installed: brew install tesseract tesseract-lang")
    pages, seconds = [], []
    for photo in photos:
        started = time.perf_counter()
        try:
            done = subprocess.run(
                ["tesseract", "stdin", "stdout", "-l", TESSERACT_LANGUAGE],
                input=image_png(photo),
                capture_output=True,
                timeout=TESSERACT_TIMEOUT_S,
                check=True,
            )
        # its own message carries Tesseract's stderr, which may name the photo's folder
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            raise SystemExit(f"tesseract could not read {photo.name}") from None
        seconds.append(time.perf_counter() - started)
        pages.append(done.stdout.decode("utf-8", errors="replace"))
    return Reading("tesseract", tuple(pages), tuple(seconds))


# --- masking and extraction


def masked(pages: Sequence[str | None]) -> tuple[str, Counter[str]]:
    """The text stage 1 would extract from (Prozorro: company codes stay), and what was hidden."""
    texts, found = mask_parts([page or "" for page in pages], PROZORRO_RAW)
    return "\n".join(texts), Counter(kind for kind, _ in found)


def field_errors(scores: Sequence[FieldScore]) -> dict[str, tuple[str, ...]]:
    """The names of the fields that went wrong, never their values: results/ holds no contract
    text."""
    return {
        "wrong_fields": tuple(s.field for s in scores if not s.correct and not s.fabricated),
        "fabricated_fields": tuple(s.field for s in scores if s.fabricated),
    }


def extraction_score(doc_id: str, text: str) -> dict[str, object]:
    """Paid: one extraction with the production model and prompt, scored against golden."""
    golden = load_references(REFERENCE_DIRS)[doc_id].deal
    result = build_extractor(MODEL).extract(
        text, load_prompt(EXTRACT_PROMPT), load_sampling(default_sampling(MODEL))
    )
    scores = score_deal(golden, result.deal)
    counts = Counts.of(scores)
    return {
        "status": result.status,
        "filled_correct": counts.filled_correct,
        "filled": counts.filled,
        "fabricated": counts.fabricated,
        **field_errors(scores),
        "cost_usd": cost_usd(
            result.input_tokens, result.output_tokens, *load_prices(section=MODEL)
        ),
    }


# --- the run


def source_pdf(doc_id: str) -> Path:
    with PROZORRO_SOURCES.open(encoding="utf-8") as file:
        rows = {row["id"]: row["tender_id"] for row in csv.DictReader(file)}
    if doc_id not in rows:
        raise SystemExit(
            f"{doc_id} is not in {PROZORRO_SOURCES}: only Prozorro PDFs have a text layer"
        )
    return PROZORRO_RAW / f"prozorro_{rows[doc_id]}.pdf"


def save_texts(doc_id: str, reading: Reading) -> None:
    folder = PHOTOS_DIR / doc_id / "read" / reading.reader
    folder.mkdir(parents=True, exist_ok=True)
    for number, text in enumerate(reading.pages, start=1):
        (folder / f"page_{number}.txt").write_text(text or "", encoding="utf-8")


def summary(doc_id: str, reference: Sequence[str], reading: Reading) -> dict[str, object]:
    price_in, price_out = load_prices(section=MODEL)
    return {
        "reader": reading.reader,
        **asdict(compare_pages(reference, reading.pages)),
        "masked": dict(masked(reading.pages)[1]),
        "seconds_per_page": round(sum(reading.seconds) / len(reading.seconds), 2),
        "cost_usd": cost_usd(reading.input_tokens, reading.output_tokens, price_in, price_out),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("doc_id", help="a Prozorro golden contract, e.g. prozorro_001")
    parser.add_argument("--readers", nargs="+", choices=READERS, default=list(READERS))
    parser.add_argument("--extract", action="store_true", help="also extract and score (paid)")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    photos = page_photos(PHOTOS_DIR / args.doc_id)
    reference = pdf_pages(source_pdf(args.doc_id))
    read = {"vision": read_with_vision, "tesseract": read_with_tesseract}
    readings = [read[name](photos) for name in args.readers]
    report: dict[str, object] = {
        "doc_id": args.doc_id,
        "pages": len(photos),
        "transcribe_prompt": load_prompt(TRANSCRIBE_PROMPT).version,
        "reference_masked": dict(masked(reference)[1]),
        "readers": [summary(args.doc_id, reference, reading) for reading in readings],
    }
    for reading in readings:
        save_texts(args.doc_id, reading)
    if args.extract:
        texts = {"pdf": masked(reference)[0]} | {r.reader: masked(r.pages)[0] for r in readings}
        report["extraction"] = {
            name: extraction_score(args.doc_id, text) for name, text in texts.items()
        }
    out = RESULTS_DIR / datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
    out.mkdir(parents=True)
    (out / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"→ {out}/summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
