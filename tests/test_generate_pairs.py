import json
import random

import pytest

from scripts.generate_pairs import (
    MUTATIONS,
    NO_DIFFERENCE_PAIRS,
    build_dataset,
    check_pair,
    main,
    make_agreed_deal,
    make_pair,
    pair_rng,
)
from scripts.pair_render import clause_for
from scripts.synthetic_checks import missing_values
from scripts.synthetic_render import PENALTY_EVENTS, number_text
from src.schemas.deal import DaysType, Deal, Party, Penalty, PenaltyTrigger, PenaltyUnit
from src.tools.compare import compare_deals

SEED = 36
PAIRS = [make_pair(index, SEED) for index in range(200)]


def _first_index_where(name: str, applies: bool = True) -> int:
    return next(
        index
        for index in range(100)
        if MUTATIONS[name].applies(make_agreed_deal(pair_rng(index, SEED), index)) is applies
    )


def _clause_line(pair, clause: str) -> str:
    return next(line for line in pair.contract_text.splitlines() if line.startswith(f"{clause}. "))


def test_agreed_deal_states_every_term_a_contract_has() -> None:
    deal = make_agreed_deal(random.Random(1), 1)

    assert deal.crop is not None and deal.quantity_t is not None and deal.basis is not None
    assert deal.tolerance is not None and deal.tolerance.option is not None
    assert deal.price is not None and deal.price.vat_included is not None
    assert deal.delivery is not None and deal.delivery.date_from and deal.delivery.date_to
    assert deal.payment is not None and deal.payment.days is not None
    assert deal.penalties and deal.quality is not None
    assert deal.grades and deal.grades[0].amount_per_t is not None


def test_same_index_and_seed_give_the_same_pair() -> None:
    assert make_pair(7, SEED) == make_pair(7, SEED)
    assert make_pair(7, SEED) != make_pair(7, SEED + 1)


@pytest.mark.parametrize("pair", PAIRS, ids=lambda pair: pair.id)
def test_contract_text_states_every_value_of_its_deal(pair) -> None:
    assert missing_values(pair.contract, pair.contract_text) == []


@pytest.mark.parametrize("pair", PAIRS[:50], ids=lambda pair: pair.id)
def test_recap_states_every_value_of_the_agreed_deal(pair) -> None:
    assert missing_values(pair.agreed, pair.recap_text) == []


@pytest.mark.parametrize("pair", PAIRS, ids=lambda pair: pair.id)
def test_differences_are_exactly_the_planted_ones(pair) -> None:
    assert check_pair(pair) == []


@pytest.mark.parametrize("name", sorted(MUTATIONS))
def test_each_mutation_yields_a_difference_of_its_own(name: str) -> None:
    index = _first_index_where(name)

    pair = make_pair(index, SEED, mutations=(name,))

    (planted,) = pair.planted
    assert pair.differences
    for difference in pair.differences:
        assert difference.kind == planted.kind
        assert difference.field.startswith(planted.field_prefix)


@pytest.mark.parametrize("pair", PAIRS, ids=lambda pair: pair.id)
def test_a_contract_side_difference_names_a_clause_of_the_contract(pair) -> None:
    lines = pair.contract_text.splitlines()
    for difference in pair.differences:
        if difference.kind == "removed":
            assert difference.clause is None  # the contract does not state it: nothing to quote
        else:
            assert any(line.startswith(f"{difference.clause}. ") for line in lines)


def test_a_changed_price_points_at_clause_2_1_and_states_the_new_price() -> None:
    pair = make_pair(_first_index_where("price"), SEED, mutations=("price",))

    (difference,) = pair.differences
    clause = next(line for line in pair.contract_text.splitlines() if line.startswith("2.1. "))
    assert difference.kind == "changed" and difference.clause == "2.1"
    assert difference.agreed != difference.contract
    assert f"{difference.contract:,.0f}".replace(",", " ") in clause


def test_differences_are_what_compare_deals_reports() -> None:
    pair = PAIRS[3]

    diff = compare_deals(pair.agreed, pair.contract)

    expected = {
        (item.field, kind)
        for kind in ("changed", "removed", "added")
        for item in getattr(diff, kind)
    }
    assert {(item.field, item.kind) for item in pair.differences} == expected


def test_check_pair_reports_a_difference_nobody_planted() -> None:
    pair = make_pair(_first_index_where("basis"), SEED, mutations=())
    quantity = (pair.contract.quantity_t or 0) + 50
    contract = pair.contract.model_copy(update={"quantity_t": quantity})
    tampered = pair.model_copy(update={"contract": contract})

    assert any("quantity_t" in problem for problem in check_pair(tampered))


def test_check_pair_reports_a_planted_change_that_left_no_difference() -> None:
    pair = make_pair(_first_index_where("basis"), SEED, mutations=("basis",))
    tampered = pair.model_copy(update={"contract": pair.agreed})

    assert any("basis" in problem for problem in check_pair(tampered))


def test_a_mutation_that_does_not_apply_is_refused() -> None:
    deal = make_agreed_deal(pair_rng(0, SEED), 0)
    no_protein = (deal.grades or [])[0].model_copy(update={"indicators": []})
    feed = deal.model_copy(update={"grades": [no_protein]})

    assert not MUTATIONS["protein"].applies(feed)
    with pytest.raises(ValueError, match="does not apply"):
        make_pair(_first_index_where("protein", applies=False), SEED, mutations=("protein",))


@pytest.mark.parametrize(
    "mutations", [("price", "price"), ("tolerance_option", "tolerance_pct")], ids=str
)
def test_two_mutations_of_one_group_are_refused(mutations: tuple[str, ...]) -> None:
    with pytest.raises(ValueError, match="one group"):
        make_pair(_first_index_where("price"), SEED, mutations=mutations)


def test_an_added_penalty_points_at_its_own_clause() -> None:
    pair = make_pair(_first_index_where("penalty_added"), SEED, mutations=("penalty_added",))

    added = (pair.contract.penalties or [])[-1]
    clauses = {difference.clause for difference in pair.differences}
    assert added.trigger is not None
    assert clauses == {f"5.{len(pair.contract.penalties or [])}"}
    assert PENALTY_EVENTS[added.trigger] in _clause_line(pair, clauses.pop() or "")


def test_a_stricter_protein_points_at_clause_4_1_and_states_the_new_limit() -> None:
    pair = make_pair(_first_index_where("protein"), SEED, mutations=("protein",))

    (difference,) = pair.differences
    assert difference.clause == "4.1" and isinstance(difference.contract, float)
    assert f"протеїн не менше {number_text(difference.contract)} %" in _clause_line(pair, "4.1")


def test_a_difference_in_a_sibling_field_is_not_taken_for_the_planted_one() -> None:
    pair = make_pair(_first_index_where("payment_days"), SEED, mutations=("payment_days",))
    payment = pair.contract.payment
    assert payment is not None
    other_type = DaysType.CALENDAR if payment.days_type == DaysType.BANKING else DaysType.BANKING
    contract = pair.contract.model_copy(
        update={"payment": payment.model_copy(update={"days_type": other_type})}
    )

    problems = check_pair(pair.model_copy(update={"contract": contract}))

    assert any("payment.days_type, nobody planted it" in problem for problem in problems)


def _penalty(trigger: PenaltyTrigger, payer: Party, amount: float) -> Penalty:
    return Penalty(trigger=trigger, payer=payer, amount=amount, unit=PenaltyUnit.ONE_TIME_PCT)


def test_clause_for_names_the_clause_of_each_kind_of_term() -> None:
    late = PenaltyTrigger.LATE_DELIVERY
    deal = Deal(
        penalties=[
            _penalty(PenaltyTrigger.LATE_PAYMENT, Party.BUYER, 1.0),
            _penalty(late, Party.SELLER, 5.0),
            _penalty(late, Party.SELLER, 10.0),
        ]
    )

    assert clause_for("payment.days", deal) == "6.1"
    assert clause_for("payment.vat_after_registration", deal) == "6.2"
    assert clause_for("grades[2].indicators[moisture/max].value", deal) == "4.1"
    assert clause_for("grades[feed].amount_per_t", deal) == "2.1"
    assert clause_for("penalties[late_delivery/seller].amount", deal) == "5.2"
    assert clause_for("penalties[late_delivery/seller#2].amount", deal) == "5.3"


def test_clause_for_names_no_clause_for_the_buyer_or_a_term_the_contract_lacks() -> None:
    deal = Deal(penalties=[_penalty(PenaltyTrigger.LATE_PAYMENT, Party.BUYER, 1.0)])

    assert clause_for("buyer", deal) is None
    assert clause_for("penalties[late_payment/buyer#2].amount", deal) is None
    assert clause_for("penalties[under_delivery/seller].amount", deal) is None


def test_dataset_holds_pairs_without_differences_and_unique_ids() -> None:
    pairs = build_dataset(20, SEED)

    assert len(pairs) == 20
    assert len({pair.id for pair in pairs}) == 20
    assert sum(not pair.differences for pair in pairs) == NO_DIFFERENCE_PAIRS
    assert all(pair.differences for pair in pairs if pair.planted)


def test_main_writes_the_pairs_and_refuses_to_overwrite(tmp_path) -> None:
    out = tmp_path / "pairs"

    assert main(["--count", "3", "--out", str(out)]) == 0
    assert main(["--count", "3", "--out", str(out)]) == 1
    assert main(["--count", "3", "--out", str(out), "--overwrite"]) == 0

    names = sorted(path.name for path in out.iterdir())
    assert names == [
        f"pair_{index:03d}{suffix}"
        for index in (1, 2, 3)
        for suffix in (".json", "_contract.txt", "_recap.txt")
    ]


def test_overwrite_removes_only_the_files_the_generator_writes(tmp_path) -> None:
    (tmp_path / "template.txt").write_text("шаблон", encoding="utf-8")
    (tmp_path / "pair_drafts").mkdir()
    (tmp_path / "pair_notes.md").write_text("нотатки", encoding="utf-8")

    assert main(["--count", "2", "--out", str(tmp_path)]) == 0
    assert main(["--count", "1", "--out", str(tmp_path), "--overwrite"]) == 0

    assert (tmp_path / "template.txt").read_text(encoding="utf-8") == "шаблон"
    assert (tmp_path / "pair_drafts").is_dir() and (tmp_path / "pair_notes.md").exists()
    assert not (tmp_path / "pair_002.json").exists()


def test_a_written_pair_reads_back_as_the_same_deals_and_texts(tmp_path) -> None:
    main(["--count", "1", "--out", str(tmp_path)])
    (pair,) = build_dataset(1, SEED)

    saved = json.loads((tmp_path / "pair_001.json").read_text(encoding="utf-8"))

    assert Deal.model_validate(saved["agreed"]) == pair.agreed
    assert Deal.model_validate(saved["contract"]) == pair.contract
    assert saved["differences"] == [item.model_dump(mode="json") for item in pair.differences]
    assert (tmp_path / "pair_001_contract.txt").read_text(encoding="utf-8") == pair.contract_text
    assert (tmp_path / "pair_001_recap.txt").read_text(encoding="utf-8") == pair.recap_text
