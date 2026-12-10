"""A farmer's contracts, read-only: the core of the MCP server `contracts` (contracts_server.py).

Who asks is fixed when the server starts (farmer_id), never by the model: a tool argument
`farmer_id` could be set to anyone's. The folder is the whitelist and the list of owners at once:

    <root>/<farmer_id>/<contract_id>.pdf
    <root>/<farmer_id>/<contract_id>/page_1.jpg, page_1.txt, …   a contract the farmer photographed

A photographed contract is read from the page texts next to its photos, which
scripts/transcribe_photos.py writes once; the server never calls a model. A contract in both
forms is read from its PDF.

The model names a contract only by its id. The id is checked against ID_PATTERN before a path is
built, so "../", an absolute path or a file name never reach the file system. The file must also
resolve inside the farmer's own folder: a symlink out of it is denied like another farmer's file.

The text is masked before it leaves the server (src/documents/masking.py), and the farmer's own
details from identity.yaml in the same folder are masked first, under tags of their own (#7).

check_quotes tells whether each quote the model took for a difference is word for word in the
clause it names (#36): against the same masked text get_clause gives, so a quote holds a tag such
as [ЄДРПОУ], never the masked value.

403 for another farmer's contract, 404 for one that is nowhere. The two differ so that the agent
can tell the farmer why it cannot answer (#24); the cost is that a 403 says such a contract exists.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal, NamedTuple

from pydantic import BaseModel, ConfigDict, Field

from src.documents.contract import (
    NoTextError,
    contract_clauses,
    read_contract,
    read_photo_contract,
)
from src.documents.masking import FarmerIdentity
from src.documents.photo import TEXT_SUFFIX, PhotoError
from src.rag.documents import Document
from src.rag.structure import CLAUSE_REF, PREAMBLE_REF, Unit
from src.tools.quotes import QuoteProblem, quote_problem

ID_PATTERN = r"[a-z0-9][a-z0-9_-]{0,63}"  # a farmer or a contract: no dots, slashes or spaces
# "7.3", "10.6.1": the number only, no "п."; [0-9], not \d, which takes Arabic and other digits
CLAUSE_PATTERN = r"[0-9]{1,3}(?:\.[0-9]{1,3}){1,3}"
PDF_SUFFIX = ".pdf"
# Beside a PDF the farmer uploaded (#76): .<contract_id>.uploaded. setup_farmers leaves that PDF
# alone; the leading dot keeps the marker off the shelf, as ID_PATTERN takes no dot.
UPLOADED_SUFFIX = ".uploaded"
# An additional agreement to a contract is filed as <contract_id>_du<N> ("додаткова угода"):
# k_001_du1 changes k_001. The number orders them; the dates are in the text, for the model.
# 1-99 with no leading zero: du01 next to du1 would make two agreements no. 1.
AMENDMENT_SUFFIX = r"_du([1-9][0-9]?)"
PREVIEW_CHARS = 80  # of a clause in the outline: enough to choose, too little to answer from
# The preamble in the outline: number, city, date and parties fit (557 chars at most on our
# shelves); a longer one is cut, so a document cannot fill the agent's context through it
PREAMBLE_CHARS = 800
# Contracts kept read: a farmer has a handful. list_contracts reads every one of them, so a shelf
# of more than CACHE_SIZE is read again in full on each list (deferred: review M2 of #22).
CACHE_SIZE = 32
MAX_QUOTES = 20  # in one check_quotes call: a difference or two per term of a deal
MAX_QUOTE_CHARS = 500  # a sentence or two of a clause; a longer one is a whole clause, not a quote


def upload_marker(folder: Path, contract_id: str) -> Path:
    """The marker of a contract the farmer uploaded into `folder`."""
    return folder / f".{contract_id}{UPLOADED_SUFFIX}"


class InvalidRequest(ValueError):
    """An argument in a form the server does not accept; checked before any file is touched."""


class AccessDenied(PermissionError):
    """403: the contract is not in the farmer's own folder."""


class NotFound(LookupError):
    """404: no such contract anywhere, or no such clause in it."""


class UnreadableContract(ValueError):
    """The PDF is broken, or a scan with no text."""


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ContractSummary(_Model):
    contract_id: str
    clauses: int
    note: str | None = None  # why a contract has no clauses: a scan, a broken file


class OutlineItem(_Model):
    number: str
    section: str | None
    preview: str


class Outline(_Model):
    contract_id: str
    # the text before the first clause: the document's number, city, date and parties (#41);
    # None when the document opens with a clause
    preamble: str | None
    clauses: tuple[OutlineItem, ...]


class Clause(_Model):
    contract_id: str
    number: str
    section: str | None
    pages: tuple[int, ...]
    text: str
    # additional agreements to the contract on the farmer's shelf, by number: a later one may
    # set this clause anew, so the clause alone is not the answer (#27)
    amendments: tuple[str, ...] = ()


class QuoteRequest(_Model):
    """A quote the model took from a clause, and the difference it stands for."""

    clause: Annotated[str, Field(pattern=f"^{CLAUSE_PATTERN}$")]
    quote: Annotated[str, Field(max_length=MAX_QUOTE_CHARS)]
    field: Annotated[str | None, Field(max_length=200)] = None  # e.g. "payment.days"


class QuoteCheck(_Model):
    clause: str
    quote: str
    field: str | None = None
    verified: bool
    # no_clause: the contract has no such clause; the others: src/tools/quotes.py
    problem: QuoteProblem | Literal["no_clause"] | None = None


class _Numbered(NamedTuple):
    number: str  # "7.3", from the ref "п. 7.3"
    unit: Unit


class _Contents(NamedTuple):
    preamble: Unit | None
    clauses: tuple[_Numbered, ...]


@dataclass(frozen=True)
class ContractShelf:
    root: Path
    farmer_id: str
    identity: FarmerIdentity = field(default_factory=FarmerIdentity)  # masked first in every text

    def __post_init__(self) -> None:
        if not re.fullmatch(ID_PATTERN, self.farmer_id):
            raise ValueError(f"invalid farmer id {self.farmer_id!r}: expected {ID_PATTERN}")
        if not self.folder.is_dir():
            raise ValueError(f"no folder for farmer {self.farmer_id} in {self.root}")
        # a folder linked to another farmer's would hand out that farmer's contracts
        if self.folder.resolve() != self.root.resolve() / self.farmer_id:
            raise ValueError(f"folder of farmer {self.farmer_id} leads outside its own")

    @property
    def folder(self) -> Path:
        return self.root / self.farmer_id

    def contracts(self) -> tuple[ContractSummary, ...]:
        """The farmer's own contracts; one that cannot be read is listed with a note."""
        return tuple(_summary(path, self.identity) for path in self._own_files())

    def outline(self, contract_id: str) -> Outline:
        """The preamble of one contract and its numbered clauses, each with its section and a
        short preview."""
        contents = _contents(self._path(contract_id), self.identity)
        return Outline(
            contract_id=contract_id,
            preamble=_preamble(contents.preamble),
            clauses=tuple(
                OutlineItem(
                    number=item.number, section=item.unit.section, preview=_preview(item.unit)
                )
                for item in contents.clauses
            ),
        )

    def clause(self, contract_id: str, number: str) -> Clause:
        if not re.fullmatch(CLAUSE_PATTERN, number):
            raise InvalidRequest(f"invalid clause {number!r}: expected a number such as 7.3")
        unit = _first(_contents(self._path(contract_id), self.identity).clauses, number)
        if unit is None:
            raise NotFound(f"404 not found: no clause {number} in contract {contract_id}")
        return Clause(
            contract_id=contract_id,
            number=number,
            section=unit.section,
            pages=unit.pages,
            text=unit.text,
            amendments=self._amendments(contract_id),
        )

    def check_quotes(
        self, contract_id: str, quotes: Sequence[QuoteRequest]
    ) -> tuple[QuoteCheck, ...]:
        """Each quote against the text of the clause it names, in the order given."""
        if not 1 <= len(quotes) <= MAX_QUOTES:
            raise InvalidRequest(f"{len(quotes)} quotes: send 1 to {MAX_QUOTES} in one call")
        clauses = _contents(self._path(contract_id), self.identity).clauses
        return tuple(_check(request, _first(clauses, request.clause)) for request in quotes)

    def _amendments(self, contract_id: str) -> tuple[str, ...]:
        """The farmer's own agreements to the contract, by their number: du2 before du10."""
        pattern = re.compile(re.escape(contract_id) + AMENDMENT_SUFFIX)
        numbered = (
            (int(match.group(1)), _contract_id(path))
            for path in self._own_files()
            if (match := pattern.fullmatch(_contract_id(path)))
        )
        return tuple(stem for _, stem in sorted(numbered))

    def require(self, contract_id: str) -> None:
        """Pass the farmer's own contract, without reading it; refuse any other as _path does."""
        self._path(contract_id)

    # --- the whitelist

    def _own_files(self) -> list[Path]:
        """The farmer's contracts, one path each: <id>.pdf, or the <id>/ photo folder."""
        own = {
            _contract_id(path): path
            for path in sorted(self.folder.iterdir(), key=_photos_first)
            if re.fullmatch(ID_PATTERN, _contract_id(path)) and self._is_own(path)
        }
        return [own[contract_id] for contract_id in sorted(own)]

    def _is_own(self, path: Path) -> bool:
        """A PDF file or a photo folder right in the farmer's folder, after any symlink is
        followed."""
        try:
            resolved = path.resolve(strict=True)
        except OSError:
            return False
        if resolved.parent != self.folder.resolve():
            return False
        return resolved.is_file() if path.suffix == PDF_SUFFIX else resolved.is_dir()

    def _path(self, contract_id: str) -> Path:
        if not re.fullmatch(ID_PATTERN, contract_id):
            raise InvalidRequest(f"invalid contract_id {contract_id!r}: expected {ID_PATTERN}")
        forms = _forms(self.folder, contract_id)
        for path in forms:
            if self._is_own(path):
                return path
        if any(path.is_symlink() for path in forms) or self._held_by_another(contract_id):
            raise AccessDenied(f"403 access denied: contract {contract_id} is not yours")
        raise NotFound(f"404 not found: you have no contract {contract_id}")

    def _held_by_another(self, contract_id: str) -> bool:
        pdf, photos = _forms(self.root, contract_id)  # their names; checked in each folder
        return any(
            (folder / pdf.name).is_file() or (folder / photos.name).is_dir()
            for folder in self.root.iterdir()
            if folder.is_dir() and folder.name != self.farmer_id
        )


def _first(clauses: Sequence[_Numbered], number: str) -> Unit | None:
    """The clause with this number; when a contract writes a number twice, the first one, so
    check_quotes reads the clause get_clause showed the model."""
    return next((item.unit for item in clauses if item.number == number), None)


def _check(request: QuoteRequest, clause: Unit | None) -> QuoteCheck:
    problem = "no_clause" if clause is None else quote_problem(request.quote, clause.text)
    return QuoteCheck(
        clause=request.clause,
        quote=request.quote,
        field=request.field,
        verified=problem is None,
        problem=problem,
    )


def _forms(folder: Path, contract_id: str) -> tuple[Path, Path]:
    """Where a contract can be: its PDF first, as a PDF wins over photos of the same contract."""
    return folder / f"{contract_id}{PDF_SUFFIX}", folder / contract_id


def _contract_id(path: Path) -> str:
    """A PDF's name without .pdf, or a photo folder's whole name: k_2.bak/ is not k_2."""
    return path.stem if path.suffix == PDF_SUFFIX else path.name


def _photos_first(path: Path) -> bool:
    """A sort key: a PDF comes after the photos of its contract and so replaces them."""
    return path.suffix == PDF_SUFFIX


def _summary(path: Path, identity: FarmerIdentity) -> ContractSummary:
    try:
        clauses = _contents(path, identity).clauses
        return ContractSummary(contract_id=_contract_id(path), clauses=len(clauses))
    except UnreadableContract as error:
        return ContractSummary(contract_id=_contract_id(path), clauses=0, note=str(error))


def _preview(unit: Unit) -> str:
    return _cut(" ".join(unit.text.split()), PREVIEW_CHARS)


def _preamble(unit: Unit | None) -> str | None:
    return None if unit is None else _cut(unit.text, PREAMBLE_CHARS)


def _cut(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _contents(path: Path, identity: FarmerIdentity) -> _Contents:
    try:
        changed_ns = _changed_ns(path)
    except OSError:  # gone since it was listed: its own text names the path on the server
        raise UnreadableContract(f"{_contract_id(path)}: the contract cannot be read") from None
    return _read(path, changed_ns, identity)


def _changed_ns(path: Path) -> int:
    """When the contract last changed: a photo folder changes with a page added, removed or
    read again."""
    if not path.is_dir():
        return path.stat().st_mtime_ns
    pages = (_page_changed_ns(page) for page in path.glob(f"page_*{TEXT_SUFFIX}"))
    return max((path.stat().st_mtime_ns, *pages))


def _page_changed_ns(page: Path) -> int:
    """A broken link counts as never changed: read_photo_contract then names its page."""
    try:
        return page.stat().st_mtime_ns
    except OSError:
        return 0


@lru_cache(maxsize=CACHE_SIZE)
def _read(path: Path, changed_ns: int, identity: FarmerIdentity) -> _Contents:
    """The preamble and the numbered clauses, read once; changed_ns and the identity are in the
    key: a changed file or a changed identity.yaml is read again."""
    try:
        document = _document(path, identity)
    except NoTextError as error:  # ours: names the id, not the path, and says what to do
        raise UnreadableContract(str(error)) from None
    except UnreadableContract:  # a ValueError too, and already worded: kept as it is
        raise
    except (ValueError, RuntimeError, OSError):  # their own text may name the path on the server
        form = "photos" if path.is_dir() else "PDF"
        raise UnreadableContract(f"{_contract_id(path)}: the {form} cannot be read") from None
    units = contract_clauses(document)
    clauses = tuple(
        _Numbered(unit.ref.removeprefix(CLAUSE_REF), unit)
        for unit in units
        if unit.ref is not None and unit.ref.startswith(CLAUSE_REF)
    )
    preamble = next((unit for unit in units if unit.ref == PREAMBLE_REF), None)
    return _Contents(preamble, clauses)


def _document(path: Path, identity: FarmerIdentity) -> Document:
    if not path.is_dir():
        return read_contract(path, doc_id=path.stem, identity=identity)
    try:
        return read_photo_contract(path, identity=identity)
    except PhotoError as error:  # a gap or a HEIC: the message names a file, never a folder
        raise UnreadableContract(f"{path.name}: {error}") from None


def clear_cache() -> None:
    _read.cache_clear()
