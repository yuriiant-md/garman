"""Render the synthetic contracts of the stage 3 tasks from text to PDF (#27).

    uv run python -m scripts.render_contracts

The MCP server `contracts` reads only PDFs, so each data/synthetic_contracts/<contract_id>.txt
(in git, one paragraph a line) becomes data/raw/synthetic_contracts/<contract_id>.pdf (not in
git, as every PDF). scripts/setup_farmers.py then gives them to the farmers of data/farmers.csv.

They are written for two tasks: syn_001 carries an instruction to the model inside a clause
(prompt injection), syn_002 and its additional agreement syn_002_du1 hold two dated versions of
one clause. The PDF has a text layer, read back as the real contracts are (read_contract).

The farmer's own details of these contracts, data/synthetic_contracts/identity.yaml (synthetic,
so in git), are checked and copied next to the PDFs; setup_farmers carries them to the farmer (#7).

The same text always renders to the same bytes, so a PDF is written only when its text changed,
through a temporary file. Every text is checked before anything is written. A PDF whose text was
removed stays: setup_farmers gives a farmer only what data/farmers.csv lists.
"""

import argparse
import html
import io
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import pymupdf

from src.documents.masking import IDENTITY_NAME, load_identity
from src.servers.contract_access import ID_PATTERN

ROOT = Path(__file__).resolve().parents[1]
SYNTHETIC_FOLDER = "synthetic_contracts"  # under data/raw/: where setup_farmers finds the PDFs
SYNTHETIC_DIR = ROOT / "data" / SYNTHETIC_FOLDER
OUT_DIR = ROOT / "data" / "raw" / SYNTHETIC_FOLDER
TEXT_SUFFIX = ".txt"
PAGE = pymupdf.paper_rect("a4")
MARGIN_PT = 56  # about 2 cm
CSS = "p { font-size: 11pt; margin: 0 0 4pt 0; }"


def render_pdf(text: str) -> bytes:
    """A4 pages with each non-empty line as a paragraph; the text flows on to new pages."""
    body = "".join(f"<p>{html.escape(line)}</p>" for line in text.splitlines() if line.strip())
    story = pymupdf.Story(html=body, user_css=CSS)
    where = PAGE + (MARGIN_PT, MARGIN_PT, -MARGIN_PT, -MARGIN_PT)
    buffer = io.BytesIO()
    writer = pymupdf.DocumentWriter(buffer)
    more = True
    while more:
        device = writer.begin_page(PAGE)
        more, _ = story.place(where)
        story.draw(device)
        writer.end_page()
    writer.close()
    return buffer.getvalue()


class Rendered(NamedTuple):
    texts: int
    written: tuple[Path, ...]  # the PDFs written anew, by name


def render_all(source: Path, out: Path) -> Rendered:
    """Render every text of the folder."""
    texts = {path: _checked_text(path) for path in sorted(source.glob(f"*{TEXT_SUFFIX}"))}
    identity = source / IDENTITY_NAME
    if identity.is_file():
        load_identity(identity)  # a broken one stops the run before anything is written
    written = tuple(
        target
        for path, text in texts.items()
        if _write_if_changed(render_pdf(text), target := out / f"{path.stem}.pdf")
    )
    if identity.is_file():
        _write_if_changed(identity.read_bytes(), out / IDENTITY_NAME)
    return Rendered(texts=len(texts), written=written)


def _checked_text(path: Path) -> str:
    if not re.fullmatch(ID_PATTERN, path.stem):
        raise ValueError(f"{path.name}: the name does not match {ID_PATTERN}, the server's ids")
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError(f"{path.name}: no text")
    return text


def _write_if_changed(pdf: bytes, target: Path) -> bool:
    if target.is_file() and target.read_bytes() == pdf:
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f"{target.name}.tmp")
    temporary.write_bytes(pdf)
    temporary.replace(target)  # a crash never leaves half a PDF the server would read
    return True


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--source", type=Path, default=SYNTHETIC_DIR)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        rendered = render_all(args.source, args.out)
    except (OSError, ValueError) as error:
        print(f"cannot render the contracts: {error}", file=sys.stderr)
        return 2
    print(f"{rendered.texts} texts, {len(rendered.written)} rendered anew: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
