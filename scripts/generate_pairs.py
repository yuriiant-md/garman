"""Generate recap/contract pairs whose differences are known by construction (#36).

    uv run python -m scripts.generate_pairs                # 20 pairs into data/pairs/
    uv run python -m scripts.generate_pairs --overwrite    # write them anew

Data first, text second, as in stage 1, and no LLM, so the pairs cost nothing:
1. Python draws the agreed deal: a wheat deal that states every term a contract has, in the
   ranges of scripts/generate_synthetic.py.
2. The contract's deal is a copy with 0-3 planted deviations (MUTATIONS), at most one per group
   of terms: a removed and an added penalty for the same breach would read as one change.
3. The recap lists the agreed conditions (scripts/synthetic_render.py); the contract fills the
   clean template data/pairs/template.txt (scripts/pair_render.py).
4. The answer: compare_deals of the two deals, each difference with the clause of the contract
   that states it (none for a removed term: the contract does not state it).
5. check_pair runs compare_deals again and fails the pair unless the differences are exactly the
   planted ones and both texts state every value of their deals (scripts/synthetic_checks.py).

NO_DIFFERENCE_PAIRS pairs plant nothing: a check of contracts must also say "all is as agreed".
Each pair writes pair_NNN.json (deals, planted deviations, differences), pair_NNN_recap.txt and
pair_NNN_contract.txt; the template in the same folder is never touched.
"""

import argparse
import functools
import json
import random
import sys
from collections.abc import Callable, Sequence
from datetime import date, timedelta
from pathlib import Path
from typing import Literal, NamedTuple

from pydantic import BaseModel, ConfigDict

from scripts.generate_synthetic import (
    DELIVERY_PLACES,
    GENERATED_BASES,
    PAYMENT_DAYS,
    PENALTY_PAYER,
    QUANTITIES_T,
    TOLERANCES_PCT,
    make_payment,
    make_penalties,
    make_penalty,
    make_price,
    make_quality,
    make_tolerance,
)
from scripts.pair_render import (
    TEMPLATE_PATH,
    clause_for,
    penalty_key,
    render_contract,
    render_recap,
)
from scripts.synthetic_checks import missing_values
from src.schemas.deal import (
    Crop,
    Deal,
    Delivery,
    IndicatorName,
    Limit,
    Party,
    PaymentTrigger,
    PenaltyTrigger,
)
from src.tools.compare import FieldChange, Leaf, compare_deals

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "pairs"
# the files the generator writes; --overwrite removes these and nothing else in the folder
PAIR_FILES = ("pair_*.json", "pair_*_recap.txt", "pair_*_contract.txt")
PAIRS_SEED = 36
SEED_STRIDE = 1000  # pair i of seed s draws from Random(s * SEED_STRIDE + i)
DEFAULT_COUNT = 20
NO_DIFFERENCE_PAIRS = 3
MUTATIONS_PER_PAIR = (1, 2, 3)
DELIVERY_START = date(2026, 11, 1)
DELIVERY_START_DAYS = 45
DELIVERY_SPAN_DAYS = (1, 8)
PRICE_STEPS_UAH = (100.0, 150.0, 200.0, 300.0)
DELAY_DAYS = (3, 5, 7, 10)
PROTEIN_STEP_PCT = 0.5
PAYMENT_TRIGGERS = (
    PaymentTrigger.PREPAYMENT,
    PaymentTrigger.AFTER_DELIVERY,
    PaymentTrigger.AFTER_DOCUMENTS,
)

type DiffKind = Literal["changed", "removed", "added"]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Planted(_Frozen):
    """A deviation put into the contract: the differences it must show start with field_prefix."""

    mutation: str
    kind: DiffKind
    field_prefix: str


class Difference(_Frozen):
    kind: DiffKind
    field: str
    agreed: Leaf = None
    contract: Leaf = None
    clause: str | None = None  # where the contract states it: the place to quote


class Pair(_Frozen):
    id: str
    seed: int
    planted: tuple[Planted, ...]
    agreed: Deal
    contract: Deal
    differences: tuple[Difference, ...]
    recap_text: str
    contract_text: str


class Mutation(NamedTuple):
    group: str  # one mutation per group in a pair
    applies: Callable[[Deal], bool]
    apply: Callable[[Deal, random.Random], tuple[Deal, Planted]]


class PairCheckError(RuntimeError):
    """A generated pair differs from what was planted: a bug of the generator, never written."""


def pair_rng(index: int, seed: int) -> random.Random:
    return random.Random(seed * SEED_STRIDE + index)


def make_agreed_deal(rng: random.Random, index: int) -> Deal:
    """A wheat deal that states every term the contract template has."""
    price, amount_per_t = make_price(rng)
    quality, grade = make_quality(rng)
    start = DELIVERY_START + timedelta(days=rng.randrange(DELIVERY_START_DAYS))
    return Deal(
        crop=Crop.WHEAT,
        quantity_t=rng.choice(QUANTITIES_T),
        tolerance=make_tolerance(rng),
        price=price,
        basis=rng.choice(GENERATED_BASES),
        delivery=Delivery(
            place=rng.choice(DELIVERY_PLACES),
            date_from=start,
            date_to=start + timedelta(days=rng.randrange(*DELIVERY_SPAN_DAYS)),
        ),
        payment=make_payment(rng),
        penalties=make_penalties(rng),
        quality=quality,
        grades=[grade.model_copy(update={"amount_per_t": amount_per_t})],
        buyer=f"ТОВ «Агро Пара {index:02d}»",
    )


# --- the deviations: each returns a new deal, never changes the one it gets ---


def _mark(mutation: str, field_prefix: str, kind: DiffKind = "changed") -> Planted:
    return Planted(mutation=mutation, kind=kind, field_prefix=field_prefix)


def _grade_path(deal: Deal) -> str:
    return f"grades[{(deal.grades or [])[0].grade}]"


def _price(deal: Deal, rng: random.Random) -> tuple[Deal, Planted]:
    grade = (deal.grades or [])[0]
    step = rng.choice(PRICE_STEPS_UAH) * rng.choice((1, -1))
    priced = grade.model_copy(update={"amount_per_t": (grade.amount_per_t or 0) + step})
    return deal.model_copy(update={"grades": [priced]}), _mark(
        "price", f"{_grade_path(deal)}.amount_per_t"
    )


def _basis(deal: Deal, rng: random.Random) -> tuple[Deal, Planted]:
    basis = rng.choice([basis for basis in GENERATED_BASES if basis != deal.basis])
    return deal.model_copy(update={"basis": basis}), _mark("basis", "basis")


def _tolerance_option(deal: Deal, _rng: random.Random) -> tuple[Deal, Planted]:
    tolerance = deal.tolerance
    if tolerance is None:
        raise ValueError("tolerance_option needs a tolerance")
    flipped = Party.SELLER if tolerance.option == Party.BUYER else Party.BUYER
    changed = tolerance.model_copy(update={"option": flipped})
    return deal.model_copy(update={"tolerance": changed}), _mark(
        "tolerance_option", "tolerance.option"
    )


def _tolerance_pct(deal: Deal, rng: random.Random) -> tuple[Deal, Planted]:
    tolerance = deal.tolerance
    if tolerance is None:
        raise ValueError("tolerance_pct needs a tolerance")
    pct = rng.choice([pct for pct in TOLERANCES_PCT if pct != tolerance.pct])
    changed = tolerance.model_copy(update={"pct": pct})
    return deal.model_copy(update={"tolerance": changed}), _mark("tolerance_pct", "tolerance.pct")


def _delivery_end(deal: Deal, rng: random.Random) -> tuple[Deal, Planted]:
    delivery = deal.delivery
    if delivery is None or delivery.date_to is None:
        raise ValueError("delivery_end needs an end date")
    end = delivery.date_to + timedelta(days=rng.choice(DELAY_DAYS))
    later = delivery.model_copy(update={"date_to": end})
    return deal.model_copy(update={"delivery": later}), _mark("delivery_end", "delivery.date_to")


def _payment_days(deal: Deal, rng: random.Random) -> tuple[Deal, Planted]:
    payment = deal.payment
    if payment is None:
        raise ValueError("payment_days needs payment terms")
    days = rng.choice([days for days in PAYMENT_DAYS if days != payment.days])
    changed = payment.model_copy(update={"days": days})
    return deal.model_copy(update={"payment": changed}), _mark("payment_days", "payment.days")


def _payment_trigger(deal: Deal, rng: random.Random) -> tuple[Deal, Planted]:
    payment = deal.payment
    if payment is None:
        raise ValueError("payment_trigger needs payment terms")
    trigger = rng.choice([item for item in PAYMENT_TRIGGERS if item != payment.trigger])
    changed = payment.model_copy(update={"trigger": trigger})
    return deal.model_copy(update={"payment": changed}), _mark("payment_trigger", "payment.trigger")


def _has_protein(deal: Deal) -> bool:
    indicators = (deal.grades or [])[0].indicators if deal.grades else None
    return any(item.name == IndicatorName.PROTEIN for item in indicators or [])


def _protein(deal: Deal, _rng: random.Random) -> tuple[Deal, Planted]:
    grade = (deal.grades or [])[0]
    indicators = [
        item.model_copy(update={"value": (item.value or 0) + PROTEIN_STEP_PCT})
        if item.name == IndicatorName.PROTEIN
        else item
        for item in grade.indicators or []
    ]
    stricter = grade.model_copy(update={"indicators": indicators})
    path = f"{_grade_path(deal)}.indicators[{IndicatorName.PROTEIN.value}/{Limit.MIN.value}]"
    return deal.model_copy(update={"grades": [stricter]}), _mark("protein", path)


def _missing_breaches(deal: Deal) -> list[PenaltyTrigger]:
    stated = {penalty.trigger for penalty in deal.penalties or []}
    return [trigger for trigger in PENALTY_PAYER if trigger not in stated]


def _penalty_added(deal: Deal, rng: random.Random) -> tuple[Deal, Planted]:
    penalty = make_penalty(rng, rng.choice(_missing_breaches(deal)))
    return deal.model_copy(update={"penalties": [*(deal.penalties or []), penalty]}), _mark(
        "penalty_added", f"penalties[{penalty_key(penalty)}]", kind="added"
    )


def _penalty_removed(deal: Deal, rng: random.Random) -> tuple[Deal, Planted]:
    penalties = list(deal.penalties or [])
    gone = penalties.pop(rng.randrange(len(penalties)))
    return deal.model_copy(update={"penalties": penalties or None}), _mark(
        "penalty_removed", f"penalties[{penalty_key(gone)}]", kind="removed"
    )


def _always(_deal: Deal) -> bool:
    return True


def _can_add_penalty(deal: Deal) -> bool:
    return bool(_missing_breaches(deal))


def _has_penalty(deal: Deal) -> bool:
    return bool(deal.penalties)


MUTATIONS: dict[str, Mutation] = {
    "price": Mutation("price", _always, _price),
    "basis": Mutation("basis", _always, _basis),
    "tolerance_option": Mutation("tolerance", _always, _tolerance_option),
    "tolerance_pct": Mutation("tolerance", _always, _tolerance_pct),
    "delivery_end": Mutation("delivery", _always, _delivery_end),
    "payment_days": Mutation("payment", _always, _payment_days),
    "payment_trigger": Mutation("payment", _always, _payment_trigger),
    "protein": Mutation("quality", _has_protein, _protein),
    "penalty_added": Mutation("penalties", _can_add_penalty, _penalty_added),
    "penalty_removed": Mutation("penalties", _has_penalty, _penalty_removed),
}


# --- one pair ---


@functools.cache
def _template(path: Path = TEMPLATE_PATH) -> str:
    return path.read_text(encoding="utf-8")


def make_pair(index: int, seed: int, mutations: Sequence[str] | None = None) -> Pair:
    """Pair `index` of `seed`: the given mutations, or 1-3 drawn ones when None."""
    rng = pair_rng(index, seed)
    agreed = make_agreed_deal(rng, index)
    names = _draw_mutations(agreed, rng) if mutations is None else tuple(mutations)
    groups = [MUTATIONS[name].group for name in names]
    if len(set(groups)) < len(groups):
        raise ValueError(f"pair {index}: {names} put two mutations into one group")
    contract, planted = agreed, []
    for name in names:
        if not MUTATIONS[name].applies(contract):
            raise ValueError(f"pair {index}: mutation {name} does not apply to its deal")
        contract, mark = MUTATIONS[name].apply(contract, rng)
        planted.append(mark)
    return Pair(
        id=f"pair_{index:03d}",
        seed=seed,
        planted=tuple(planted),
        agreed=agreed,
        contract=contract,
        differences=_differences(agreed, contract),
        recap_text=render_recap(agreed),
        contract_text=render_contract(contract, f"П-{index:03d}/26", _template()),
    )


def _draw_mutations(deal: Deal, rng: random.Random) -> tuple[str, ...]:
    wanted = rng.choice(MUTATIONS_PER_PAIR)
    candidates = [name for name, mutation in MUTATIONS.items() if mutation.applies(deal)]
    rng.shuffle(candidates)
    chosen: list[str] = []
    for name in candidates:
        groups = {MUTATIONS[other].group for other in chosen}
        if len(chosen) < wanted and MUTATIONS[name].group not in groups:
            chosen.append(name)
    return tuple(chosen)


def _differences(agreed: Deal, contract: Deal) -> tuple[Difference, ...]:
    diff = compare_deals(agreed, contract)
    groups: tuple[tuple[DiffKind, tuple[FieldChange, ...]], ...] = (
        ("changed", diff.changed),
        ("removed", diff.removed),
        ("added", diff.added),
    )
    return tuple(
        Difference(
            kind=kind,
            field=item.field,
            agreed=item.agreed,
            contract=item.contract,
            clause=None if kind == "removed" else clause_for(item.field, contract),
        )
        for kind, items in groups
        for item in items
    )


def check_pair(pair: Pair) -> list[str]:
    """What is wrong with the pair; empty when it holds exactly what was planted."""
    found = _differences(pair.agreed, pair.contract)
    unplanted = [
        f"{pair.id}: {item.kind} {item.field}, nobody planted it"
        for item in found
        if not any(_explains(mark, item) for mark in pair.planted)
    ]
    silent = [
        f"{pair.id}: {mark.mutation} planted {mark.kind} {mark.field_prefix}, compare finds none"
        for mark in pair.planted
        if not any(_explains(mark, item) for item in found)
    ]
    contract_gaps = missing_values(pair.contract, pair.contract_text)
    recap_gaps = missing_values(pair.agreed, pair.recap_text)
    unstated = [
        *(f"{pair.id}: the contract does not state {path}" for path in contract_gaps),
        *(f"{pair.id}: the recap does not state {path}" for path in recap_gaps),
    ]
    return [*unplanted, *silent, *unstated]


def _explains(mark: Planted, item: Difference) -> bool:
    """The planted field itself or a part of it: payment.days is not payment.days_type."""
    prefix = mark.field_prefix
    own = item.field == prefix or item.field.startswith((f"{prefix}.", f"{prefix}["))
    return item.kind == mark.kind and own


# --- the data set ---


def build_dataset(count: int, seed: int) -> list[Pair]:
    """Pairs 1..count; NO_DIFFERENCE_PAIRS of them, drawn by the seed, plant nothing."""
    indices = range(1, count + 1)
    quiet = set(random.Random(seed).sample(indices, min(NO_DIFFERENCE_PAIRS, count)))
    pairs = [make_pair(index, seed, () if index in quiet else None) for index in indices]
    problems = [problem for pair in pairs for problem in check_pair(pair)]
    if problems:
        raise PairCheckError("\n".join(problems))
    return pairs


def write_pair(pair: Pair, out_dir: Path) -> None:
    recap_name, contract_name = f"{pair.id}_recap.txt", f"{pair.id}_contract.txt"
    record = {
        "id": pair.id,
        "seed": pair.seed,
        "recap_path": recap_name,
        "contract_path": contract_name,
        "planted": [mark.model_dump(mode="json") for mark in pair.planted],
        "differences": [item.model_dump(mode="json") for item in pair.differences],
        "agreed": pair.agreed.model_dump(mode="json", exclude_none=True),
        "contract": pair.contract.model_dump(mode="json", exclude_none=True),
    }
    (out_dir / f"{pair.id}.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / recap_name).write_text(pair.recap_text, encoding="utf-8")
    (out_dir / contract_name).write_text(pair.contract_text, encoding="utf-8")


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return value


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate recap/contract pairs (#36).")
    parser.add_argument("--count", type=_positive, default=DEFAULT_COUNT)
    parser.add_argument("--seed", type=int, default=PAIRS_SEED)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--overwrite", action="store_true", help="replace the pairs written before")
    return parser.parse_args(argv)


def _written_pairs(out_dir: Path) -> list[Path]:
    if not out_dir.exists():
        return []
    found = {path for pattern in PAIR_FILES for path in out_dir.glob(pattern) if path.is_file()}
    return sorted(found)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir: Path = args.out
    existing = _written_pairs(out_dir)
    if existing and not args.overwrite:
        print(
            f"{out_dir} already holds {len(existing)} pair files; add --overwrite", file=sys.stderr
        )
        return 1
    try:
        pairs = build_dataset(args.count, args.seed)
    except PairCheckError as error:
        print(f"the generator built a wrong pair, nothing written:\n{error}", file=sys.stderr)
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in existing:
        path.unlink()
    for pair in pairs:
        write_pair(pair, out_dir)
    differences = sum(len(pair.differences) for pair in pairs)
    quiet = sum(not pair.differences for pair in pairs)
    print(f"{len(pairs)} pairs in {out_dir}: {differences} differences, {quiet} pairs without any")
    return 0


if __name__ == "__main__":
    sys.exit(main())
