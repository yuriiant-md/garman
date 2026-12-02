"""A farmer's photographed contract → page texts the `contracts` server reads (#32).

    uv run --env-file .env python -m scripts.transcribe_photos FARMER_ID CONTRACT_ID

The photos are <root>/<farmer_id>/<contract_id>/page_1.jpg, page_2.jpg, …; each page is read by
a vision model once, into page_1.txt next to its photo. A page read before is not paid for again,
so after a failed page the same command finishes the rest. Paid: about $0.002 a page.

The server itself never calls the model: list_contracts reads every contract, and a photo read
there would cost money and seconds on each list.
"""

import argparse
import re
from collections.abc import Sequence
from pathlib import Path

from src.documents.photo import (
    READER_MODEL,
    TRANSCRIBE_PROMPT,
    PageReader,
    PhotoError,
    VisionReader,
    page_photos,
    transcribe_folder,
)
from src.extraction.metrics import cost_usd
from src.extraction.prompts import load_prompt
from src.extraction.run import load_anthropic_config, load_prices
from src.llm.calls import ModelCallError
from src.servers.contract_access import ID_PATTERN
from src.servers.contracts_server import DEFAULT_CONTRACTS_DIR


def build_reader() -> PageReader:
    """The vision model and prompt chosen in #32 (REPORT, stage 3, section 9)."""
    return VisionReader(load_anthropic_config(section=READER_MODEL), load_prompt(TRANSCRIBE_PROMPT))


def photo_folder(root: Path, farmer_id: str, contract_id: str) -> Path:
    """The contract's photo folder; an id is checked before it becomes part of a path."""
    for name, value in (("farmer id", farmer_id), ("contract id", contract_id)):
        if not re.fullmatch(ID_PATTERN, value):
            raise SystemExit(f"invalid {name} {value!r}: expected {ID_PATTERN}")
    folder = root / farmer_id / contract_id
    if not folder.is_dir():
        raise SystemExit(f"no photo folder {contract_id} for {farmer_id}")
    try:
        page_photos(folder)  # a missing page or a HEIC is told before anything is paid for
    except PhotoError as error:
        raise SystemExit(f"{contract_id}: {error}") from None
    return folder


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("farmer_id")
    parser.add_argument("contract_id")
    parser.add_argument("--root", type=Path, default=DEFAULT_CONTRACTS_DIR)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Read the pages of one photographed contract and print what was read and its price;
    exit 1 if a page is left unread."""
    args = parse_args(argv)
    folder = photo_folder(args.root, args.farmer_id, args.contract_id)
    try:
        done = transcribe_folder(folder, build_reader())
    except ModelCallError as error:
        raise SystemExit(
            f"{error}: the pages read so far are kept; run the command again"
        ) from None
    price = cost_usd(done.input_tokens, done.output_tokens, *load_prices(section=READER_MODEL))
    print(f"{args.contract_id}: read {len(done.written)}, kept {len(done.kept)}, ${price:.4f}")
    for number, reason in done.failed:
        print(f"page {number}: {reason}; run the command again to retry it")
    return 1 if done.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
