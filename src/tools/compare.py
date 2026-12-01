"""What a contract changed against what was agreed: two Deals compared field by field.

The agreed deal comes from a recap or a chosen offer, the other from the contract; both have
the Deal schema of stage 1. Python compares them, never the model:
- changed: both state the term, differently;
- removed: agreed, but the contract does not state it;
- added: the contract states a term nobody agreed on (often the trap itself).

Each deal is laid out as leaves with dotted paths (`payment.days`, `delivery.date_to`). Lists
are keyed, not ordered: a grade by its name (`grades[3].amount_per_t`), an indicator by name and
limit (`grades[3].indicators[moisture/max].value`), a penalty by its breach and payer
(`penalties[late_payment/buyer].amount`, then `#2` for a second one in list order; an unstated
breach or payer counts as `other`). A field empty on both sides
is not counted; text is compared without case and extra spaces. An only grade with no name
is the only grade of the other side: a class not stated is not another class.
"""

from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict

from src.schemas.deal import Deal, GradeTerms, IndicatorName, Penalty, QualityIndicator

type Leaf = str | bool | int | float | None
KEYED_LISTS = {"grades", "penalties"}
UNNAMED_GRADE = "unnamed"
OTHER = "other"  # an unstated breach or payer keys as "other": one penalty, never two


class FieldChange(BaseModel):
    """One term that differs: its path, what was agreed and what the contract says."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    field: str
    agreed: Leaf = None
    contract: Leaf = None


class DealDiff(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    changed: tuple[FieldChange, ...] = ()
    removed: tuple[FieldChange, ...] = ()
    added: tuple[FieldChange, ...] = ()
    matched: int = 0  # terms both state the same way


def _flatten(data: Mapping[str, Any], prefix: str = "") -> Iterator[tuple[str, Leaf]]:
    for key, value in data.items():
        if isinstance(value, Mapping):
            yield from _flatten(value, f"{prefix}{key}.")
        else:
            yield f"{prefix}{key}", value


def _name(value: StrEnum | None) -> str:
    return value.value if value is not None else OTHER


def _indicator_leaves(prefix: str, indicator: QualityIndicator) -> Iterator[tuple[str, Leaf]]:
    name = indicator.name.value
    if indicator.name is IndicatorName.OTHER and indicator.raw_name:  # "other" always has one
        name = indicator.raw_name.casefold()
    path = f"{prefix}.indicators[{name}/{indicator.limit.value}]"
    yield f"{path}.value", indicator.value
    yield f"{path}.unit", indicator.unit.value


def _grade_leaves(grade: GradeTerms) -> Iterator[tuple[str, Leaf]]:
    prefix = f"grades[{grade.grade or UNNAMED_GRADE}]"
    yield f"{prefix}.amount_per_t", grade.amount_per_t
    for indicator in grade.indicators or ():
        yield from _indicator_leaves(prefix, indicator)


def _penalty_leaves(penalties: Sequence[Penalty]) -> Iterator[tuple[str, Leaf]]:
    seen: Counter[str] = Counter()
    for penalty in penalties:
        key = f"{_name(penalty.trigger)}/{_name(penalty.payer)}"
        seen[key] += 1
        prefix = f"penalties[{key}{'' if seen[key] == 1 else f'#{seen[key]}'}]"
        yield f"{prefix}.amount", penalty.amount
        yield f"{prefix}.unit", penalty.unit.value if penalty.unit else None
        yield f"{prefix}.cap_pct", penalty.cap_pct


def deal_fields(deal: Deal) -> dict[str, Leaf]:
    """Every term the deal states, by its path; dates as ISO text."""
    plain = _flatten(deal.model_dump(mode="json", exclude=KEYED_LISTS))
    grades = (leaf for grade in deal.grades or () for leaf in _grade_leaves(grade))
    leaves = (*plain, *grades, *_penalty_leaves(deal.penalties or ()))
    return {path: value for path, value in leaves if value is not None}


def _same(agreed: Leaf, contract: Leaf) -> bool:
    if isinstance(agreed, str) and isinstance(contract, str):
        return " ".join(agreed.split()).casefold() == " ".join(contract.split()).casefold()
    return agreed == contract


def _named(deal: Deal, grade: str) -> Deal:
    only = (deal.grades or [])[0].model_copy(update={"grade": grade})
    return deal.model_copy(update={"grades": [only]})


def _pair_only_grades(agreed: Deal, contract: Deal) -> tuple[Deal, Deal]:
    """One grade on each side, one of them unnamed: it takes the other's name."""
    if len(agreed.grades or ()) != 1 or len(contract.grades or ()) != 1:
        return agreed, contract
    ours, theirs = (agreed.grades or [])[0].grade, (contract.grades or [])[0].grade
    if ours is None and theirs is not None:
        return _named(agreed, theirs), contract
    if theirs is None and ours is not None:
        return agreed, _named(contract, ours)
    return agreed, contract


def compare_deals(agreed: Deal, contract: Deal) -> DealDiff:
    """The terms the contract changed, left out or added against the agreed deal."""
    ours, theirs = (deal_fields(deal) for deal in _pair_only_grades(agreed, contract))
    both = [path for path in ours if path in theirs]
    return DealDiff(
        changed=tuple(
            FieldChange(field=path, agreed=ours[path], contract=theirs[path])
            for path in both
            if not _same(ours[path], theirs[path])
        ),
        removed=tuple(
            FieldChange(field=path, agreed=value)
            for path, value in ours.items()
            if path not in theirs
        ),
        added=tuple(
            FieldChange(field=path, contract=value)
            for path, value in theirs.items()
            if path not in ours
        ),
        matched=sum(_same(ours[path], theirs[path]) for path in both),
    )
