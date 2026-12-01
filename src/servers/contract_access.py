"""A farmer's contracts, read-only: the core of the MCP server `contracts` (contracts_server.py).

Who asks is fixed when the server starts (farmer_id), never by the model: a tool argument
`farmer_id` could be set to anyone's. The folder is the whitelist and the list of owners at once:

    <root>/<farmer_id>/<contract_id>.pdf

The model names a contract only by its id. The id is checked against ID_PATTERN before a path is
built, so "../", an absolute path or a file name never reach the file system. The file must also
resolve inside the farmer's own folder: a symlink out of it is denied like another farmer's file.

The text is masked before it leaves the server (src/documents/masking.py), and the farmer's own
details from identity.yaml in the same folder are masked first, under tags of their own (#7).

403 for another farmer's contract, 404 for one that is nowhere. The two differ so that the agent
can tell the farmer why it cannot answer (#24); the cost is that a 403 says such a contract exists.
"""

import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

from pydantic import BaseModel, ConfigDict

from src.documents.contract import NoTextError, contract_clauses, read_contract
from src.documents.masking import FarmerIdentity
from src.rag.structure import CLAUSE_REF, PREAMBLE_REF, Unit

ID_PATTERN = r"[a-z0-9][a-z0-9_-]{0,63}"  # a farmer or a contract: no dots, slashes or spaces
# "7.3", "10.6.1": the number only, no "п."; [0-9], not \d, which takes Arabic and other digits
CLAUSE_PATTERN = r"[0-9]{1,3}(?:\.[0-9]{1,3}){1,3}"
# An additional agreement to a contract is filed as <contract_id>_du<N>.pdf ("додаткова угода"):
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
        for item in _contents(self._path(contract_id), self.identity).clauses:
            if item.number == number:
                return Clause(
                    contract_id=contract_id,
                    number=number,
                    section=item.unit.section,
                    pages=item.unit.pages,
                    text=item.unit.text,
                    amendments=self._amendments(contract_id),
                )
        raise NotFound(f"404 not found: no clause {number} in contract {contract_id}")

    def _amendments(self, contract_id: str) -> tuple[str, ...]:
        """The farmer's own agreements to the contract, by their number: du2 before du10."""
        pattern = re.compile(re.escape(contract_id) + AMENDMENT_SUFFIX)
        numbered = (
            (int(match.group(1)), path.stem)
            for path in self._own_files()
            if (match := pattern.fullmatch(path.stem))
        )
        return tuple(stem for _, stem in sorted(numbered))

    def require(self, contract_id: str) -> None:
        """Pass the farmer's own contract, without reading it; refuse any other as _path does."""
        self._path(contract_id)

    # --- the whitelist

    def _own_files(self) -> list[Path]:
        return sorted(
            path
            for path in self.folder.glob("*.pdf")
            if re.fullmatch(ID_PATTERN, path.stem) and self._is_own(path)
        )

    def _is_own(self, path: Path) -> bool:
        """A regular file right in the farmer's folder, after any symlink is followed."""
        try:
            resolved = path.resolve(strict=True)
        except OSError:
            return False
        return resolved.is_file() and resolved.parent == self.folder.resolve()

    def _path(self, contract_id: str) -> Path:
        if not re.fullmatch(ID_PATTERN, contract_id):
            raise InvalidRequest(f"invalid contract_id {contract_id!r}: expected {ID_PATTERN}")
        path = self.folder / f"{contract_id}.pdf"
        if self._is_own(path):
            return path
        if path.is_symlink() or self._held_by_another(contract_id):
            raise AccessDenied(f"403 access denied: contract {contract_id} is not yours")
        raise NotFound(f"404 not found: you have no contract {contract_id}")

    def _held_by_another(self, contract_id: str) -> bool:
        return any(
            (folder / f"{contract_id}.pdf").is_file()
            for folder in self.root.iterdir()
            if folder.is_dir() and folder.name != self.farmer_id
        )


def _summary(path: Path, identity: FarmerIdentity) -> ContractSummary:
    try:
        clauses = _contents(path, identity).clauses
        return ContractSummary(contract_id=path.stem, clauses=len(clauses))
    except UnreadableContract as error:
        return ContractSummary(contract_id=path.stem, clauses=0, note=str(error))


def _preview(unit: Unit) -> str:
    return _cut(" ".join(unit.text.split()), PREVIEW_CHARS)


def _preamble(unit: Unit | None) -> str | None:
    return None if unit is None else _cut(unit.text, PREAMBLE_CHARS)


def _cut(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _contents(path: Path, identity: FarmerIdentity) -> _Contents:
    return _read(path, path.stat().st_mtime_ns, identity)


@lru_cache(maxsize=CACHE_SIZE)
def _read(path: Path, mtime_ns: int, identity: FarmerIdentity) -> _Contents:
    """The preamble and the numbered clauses, read once; mtime_ns and the identity are in the
    key: a changed file or a changed identity.yaml is read again."""
    try:
        document = read_contract(path, doc_id=path.stem, identity=identity)
    except NoTextError as error:  # ours: names the id, not the path, and says what to do
        raise UnreadableContract(str(error)) from None
    except (ValueError, RuntimeError):  # pymupdf's own text may name the path on the server
        raise UnreadableContract(f"{path.stem}: the PDF cannot be read") from None
    units = contract_clauses(document)
    clauses = tuple(
        _Numbered(unit.ref.removeprefix(CLAUSE_REF), unit)
        for unit in units
        if unit.ref is not None and unit.ref.startswith(CLAUSE_REF)
    )
    preamble = next((unit for unit in units if unit.ref == PREAMBLE_REF), None)
    return _Contents(preamble, clauses)


def clear_cache() -> None:
    _read.cache_clear()
