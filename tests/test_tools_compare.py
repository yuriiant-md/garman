from typing import Any

import pytest
from pydantic import ValidationError

from src.schemas.deal import Crop, Deal
from src.tools.compare import DealDiff, FieldChange, compare_deals, deal_fields


def deal(**changes: Any) -> Deal:
    """3rd-class wheat, 9 800 UAH/t with VAT, FCA, paid 5 banking days after delivery."""
    values: dict[str, Any] = {
        "crop": "wheat",
        "quantity_t": 500,
        "price": {"currency": "UAH", "vat_included": True},
        "basis": "FCA",
        "delivery": {"place": "Елеватор, м. Вознесенськ", "date_to": "2026-12-20"},
        "payment": {"days": 5, "days_type": "banking", "trigger": "after_delivery"},
        "grades": [
            {
                "grade": "3",
                "amount_per_t": 9800,
                "indicators": [
                    {"name": "moisture", "limit": "max", "value": 14, "unit": "pct"},
                    {"name": "protein", "limit": "min", "value": 11, "unit": "pct"},
                ],
            }
        ],
        "penalties": [
            {"payer": "buyer", "trigger": "late_payment", "amount": 0.1, "unit": "pct_per_day"}
        ],
    }
    return Deal.model_validate(values | changes)


def test_the_same_deal_has_no_differences() -> None:
    diff = compare_deals(deal(), deal())

    assert (diff.changed, diff.removed, diff.added) == ((), (), ())
    assert diff.matched == len(deal_fields(deal()))


def test_a_term_the_contract_states_otherwise_is_changed() -> None:
    contract = deal(payment={"days": 30, "days_type": "calendar", "trigger": "after_delivery"})

    diff = compare_deals(deal(), contract)

    assert diff.changed == (
        FieldChange(field="payment.days", agreed=5, contract=30),
        FieldChange(field="payment.days_type", agreed="banking", contract="calendar"),
    )
    assert (diff.removed, diff.added) == ((), ())


def test_a_term_the_contract_leaves_out_is_removed() -> None:
    contract = deal(delivery={"place": "Елеватор, м. Вознесенськ"})

    diff = compare_deals(deal(), contract)

    assert diff.removed == (FieldChange(field="delivery.date_to", agreed="2026-12-20"),)
    assert (diff.changed, diff.added) == ((), ())


def test_a_term_nobody_agreed_on_is_added() -> None:
    late_delivery = {
        "payer": "seller",
        "trigger": "late_delivery",
        "amount": 0.5,
        "unit": "pct_per_day",
    }
    contract = deal(penalties=[*deal().model_dump()["penalties"], late_delivery])

    diff = compare_deals(deal(), contract)

    assert diff.added == (
        FieldChange(field="penalties[late_delivery/seller].amount", contract=0.5),
        FieldChange(field="penalties[late_delivery/seller].unit", contract="pct_per_day"),
    )
    assert (diff.changed, diff.removed) == ((), ())


def test_a_grade_price_and_limit_are_compared_by_the_grade_and_the_indicator() -> None:
    contract = deal(
        grades=[
            {
                "grade": "3",
                "amount_per_t": 9500,
                "indicators": [
                    {"name": "protein", "limit": "min", "value": 11, "unit": "pct"},
                    {"name": "moisture", "limit": "max", "value": 13, "unit": "pct"},
                ],
            }
        ]
    )

    diff = compare_deals(deal(), contract)

    assert diff.changed == (
        FieldChange(field="grades[3].amount_per_t", agreed=9800, contract=9500),
        FieldChange(field="grades[3].indicators[moisture/max].value", agreed=14, contract=13),
    )


def test_the_order_of_grades_and_penalties_does_not_matter() -> None:
    grades = [{"grade": "2", "amount_per_t": 10200}, {"grade": "3", "amount_per_t": 9800}]
    penalties = [
        {"payer": "buyer", "trigger": "late_payment", "amount": 0.1, "unit": "pct_per_day"},
        {"payer": "seller", "trigger": "late_delivery", "amount": 0.5, "unit": "pct_per_day"},
    ]

    diff = compare_deals(
        deal(grades=grades, penalties=penalties),
        deal(grades=grades[::-1], penalties=penalties[::-1]),
    )

    assert (diff.changed, diff.removed, diff.added) == ((), (), ())


def test_text_differs_only_in_case_and_spaces_is_the_same() -> None:
    contract = deal(delivery={"place": "елеватор,  м. ВОЗНЕСЕНСЬК ", "date_to": "2026-12-20"})

    assert compare_deals(deal(), contract).changed == ()


def test_two_penalties_for_the_same_breach_are_numbered_in_their_order() -> None:
    penalties = [
        {"payer": "buyer", "trigger": "late_payment", "amount": 0.1, "unit": "pct_per_day"},
        {"payer": "buyer", "trigger": "late_payment", "amount": 10, "unit": "one_time_pct"},
    ]

    fields = deal_fields(deal(penalties=penalties))

    assert fields["penalties[late_payment/buyer].amount"] == 0.1
    assert fields["penalties[late_payment/buyer#2].unit"] == "one_time_pct"


def test_an_indicator_named_other_is_keyed_by_its_written_name() -> None:
    oil = {"name": "other", "raw_name": "Олійна домішка", "limit": "max", "value": 1, "unit": "pct"}

    fields = deal_fields(deal(grades=[{"grade": "3", "indicators": [oil]}]))

    assert fields["grades[3].indicators[олійна домішка/max].value"] == 1


def test_a_field_empty_on_both_sides_is_not_counted() -> None:
    diff = compare_deals(Deal(crop=Crop.WHEAT), Deal(crop=Crop.WHEAT))

    assert diff == DealDiff(matched=1)


def test_a_deal_that_breaks_the_schema_is_refused_before_comparing() -> None:
    with pytest.raises(ValidationError, match="each grade must appear once"):
        deal(grades=[{"grade": "3"}, {"grade": "III"}])


def test_a_penalty_with_no_breach_or_payer_stated_pairs_with_other() -> None:
    unstated = {"amount": 5, "unit": "one_time_pct"}
    other = {"payer": "other", "trigger": "other", "amount": 5, "unit": "one_time_pct"}

    diff = compare_deals(deal(penalties=[unstated]), deal(penalties=[other]))

    assert (diff.changed, diff.removed, diff.added) == ((), (), ())
    assert "penalties[other/other].amount" in deal_fields(deal(penalties=[unstated]))


@pytest.mark.parametrize(
    ("agreed", "contract"),
    [
        ([{"grade": "2", "amount_per_t": 9600}], [{"amount_per_t": 9400}]),
        ([{"amount_per_t": 9600}], [{"grade": "2", "amount_per_t": 9400}]),
    ],
)
def test_an_only_grade_with_no_name_is_the_only_grade_of_the_other_side(
    agreed: list[dict[str, Any]], contract: list[dict[str, Any]]
) -> None:
    """Run of 30.11, t27: the model left the contract's class out, and one price became two."""
    diff = compare_deals(deal(grades=agreed), deal(grades=contract))

    assert diff.changed == (
        FieldChange(field="grades[2].amount_per_t", agreed=9600, contract=9400),
    )
    assert (diff.removed, diff.added) == ((), ())


def test_a_grade_with_no_name_beside_other_grades_stays_apart() -> None:
    diff = compare_deals(
        deal(grades=[{"grade": "2", "amount_per_t": 9600}, {"grade": "3", "amount_per_t": 9200}]),
        deal(grades=[{"amount_per_t": 9400}]),
    )

    assert [item.field for item in diff.removed] == [
        "grades[2].amount_per_t",
        "grades[3].amount_per_t",
    ]
    assert diff.added == (FieldChange(field="grades[unnamed].amount_per_t", contract=9400),)


def test_a_penalty_cap_and_unit_are_terms_of_their_own() -> None:
    capped = {
        "payer": "buyer",
        "trigger": "late_payment",
        "amount": 0.1,
        "unit": "one_time_pct",
        "cap_pct": 10,
    }

    diff = compare_deals(deal(), deal(penalties=[capped]))

    assert diff.changed == (
        FieldChange(
            field="penalties[late_payment/buyer].unit",
            agreed="pct_per_day",
            contract="one_time_pct",
        ),
    )
    assert diff.added == (FieldChange(field="penalties[late_payment/buyer].cap_pct", contract=10),)
