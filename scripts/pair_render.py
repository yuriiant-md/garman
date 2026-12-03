"""Write a Deal as the contract of a recap/contract pair, and name the clause of each term (#36).

The contract fills one clean template, data/pairs/template.txt: every term has a clause of its
own, so a difference that compare_deals finds points at exactly one clause, the place a quote
for it must come from. The wording reuses scripts/synthetic_render.py, so the field-aware
check of stage 1 (scripts/synthetic_checks.py) can confirm the text states every value.
The recap is the plain list of conditions synthetic_render writes for the LLM of stage 1.
"""

import re
from datetime import date
from pathlib import Path

from scripts.synthetic_render import (
    CURRENCY_WORDS,
    INDICATOR_WORDS,
    LAB_PHRASES,
    LIMIT_WORDS,
    PARTY_GENITIVE,
    PAYMENT_TRIGGER_PHRASES,
    PENALTY_EVENTS,
    VAT_AFTER_REGISTRATION_LINES,
    day_month,
    days_phrase,
    number_text,
    penalty_size,
    render_conditions,
)
from src.schemas.deal import (
    FEED_GRADE,
    Crop,
    Deal,
    GradeTerms,
    Party,
    Payment,
    PaymentTrigger,
    Penalty,
    PenaltyUnit,
)
from src.tools.compare import OTHER

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE_PATH = ROOT / "data" / "pairs" / "template.txt"
SELLER = "ФГ «Степовий Колос»"  # synthetic, as every name of the pairs
GOODS = {Crop.WHEAT: "пшеницю"}  # what the seller supplies, as clause 1.1 names it
PENALTY_SECTION = "5"
PAYER_NOMINATIVE = {Party.BUYER: "Покупець", Party.SELLER: "Продавець"}
NO_PENALTIES = "Сторони відповідають за порушення договору згідно із законодавством України."
# The clause of each term, by the start of its compare_deals path; the first match wins.
# A penalty's clause depends on its place in the list, so it is found apart (_penalty_clause).
CLAUSES = (
    ("crop", "1.1"),
    ("quantity_t", "1.2"),
    ("tolerance.", "1.2"),
    ("price.", "2.1"),
    ("basis", "2.1"),
    ("delivery.place", "2.1"),
    ("delivery.date_", "3.1"),
    ("quality.lab", "4.2"),
    ("payment.vat_after_registration", "6.2"),
    ("payment.", "6.1"),
)
GRADE_PATH = re.compile(r"grades\[[^\]]+\]\.(amount_per_t|indicators)")
GRADE_CLAUSES = {"amount_per_t": "2.1", "indicators": "4.1"}
PENALTY_PATH = re.compile(r"penalties\[([^\]#]+)(?:#(\d+))?\]")


class TemplateError(ValueError):
    """The deal lacks a term the template needs: a pair contract states them all."""


def render_recap(deal: Deal) -> str:
    return "\n".join(render_conditions(deal)) + "\n"


def render_contract(deal: Deal, number: str, template: str) -> str:
    """The contract text of the deal; every term the template has must be filled."""
    tolerance, price = _need(deal.tolerance, "tolerance"), _need(deal.price, "price")
    delivery, quality = _need(deal.delivery, "delivery"), _need(deal.quality, "quality")
    grade = _need(deal.grades, "grades")[0]
    return template.format(
        number=number,
        buyer=_need(deal.buyer, "buyer"),
        seller=SELLER,
        goods=_goods(_need(deal.crop, "crop"), grade),
        quantity=amount_text(_need(deal.quantity_t, "quantity_t")),
        tolerance_pct=number_text(_need(tolerance.pct, "tolerance.pct")),
        tolerance_party=PARTY_GENITIVE[_need(tolerance.option, "tolerance.option")],
        price=amount_text(_need(grade.amount_per_t, "grades.amount_per_t")),
        currency=CURRENCY_WORDS[_need(price.currency, "price.currency")],
        vat="з ПДВ" if _need(price.vat_included, "price.vat_included") else "без ПДВ",
        basis=_need(deal.basis, "basis").value,
        place=_need(delivery.place, "delivery.place"),
        date_from=_date(_need(delivery.date_from, "delivery.date_from")),
        date_to=_date(_need(delivery.date_to, "delivery.date_to")),
        indicators=_indicators(grade),
        lab=LAB_PHRASES[_need(quality.lab, "quality.lab")],
        penalties=_penalties(deal.penalties or []),
        payment=_payment(_need(deal.payment, "payment")),
    )


def clause_for(field: str, deal: Deal) -> str | None:
    """The clause of the contract that states this term; None for the buyer, in the preamble."""
    if grade := GRADE_PATH.match(field):
        return GRADE_CLAUSES[grade.group(1)]
    if penalty := PENALTY_PATH.match(field):
        return _penalty_clause(penalty.group(1), int(penalty.group(2) or 1), deal)
    return next((clause for prefix, clause in CLAUSES if field.startswith(prefix)), None)


def amount_text(value: float) -> str:
    """A contract number: "9 400" for whole ones, "12,5" otherwise."""
    return f"{value:,.0f}".replace(",", " ") if value.is_integer() else number_text(value)


def _need[T](value: T | None, term: str) -> T:
    if value is None:
        raise TemplateError(f"the deal lacks {term}, a term the template needs")
    return value


def _penalty_clause(key: str, nth: int, deal: Deal) -> str | None:
    keys = [penalty_key(penalty) for penalty in deal.penalties or []]
    positions = [place for place, other in enumerate(keys, start=1) if other == key]
    return f"{PENALTY_SECTION}.{positions[nth - 1]}" if len(positions) >= nth else None


def penalty_key(penalty: Penalty) -> str:
    """A penalty's key in compare_deals paths: "late_payment/buyer"."""
    trigger = penalty.trigger.value if penalty.trigger else OTHER
    return f"{trigger}/{penalty.payer.value if penalty.payer else OTHER}"


def _goods(crop: Crop, grade: GradeTerms) -> str:
    if crop not in GOODS:
        raise TemplateError(f"the template knows no crop {crop.value}")
    if grade.grade == FEED_GRADE:
        return f"{GOODS[crop]} фуражну"
    return f"{GOODS[crop]} {grade.grade} класу" if grade.grade else GOODS[crop]


def _date(day: date) -> str:
    return f"{day_month(day)} {day.year} року"


def _indicators(grade: GradeTerms) -> str:
    return ", ".join(
        f"{INDICATOR_WORDS[item.name]} {LIMIT_WORDS[item.limit]} {number_text(item.value)} %"
        for item in grade.indicators or []
        if item.name in INDICATOR_WORDS and item.value is not None
    )


def _penalties(penalties: list[Penalty]) -> str:
    lines = [_penalty_line(penalty) for penalty in penalties] or [NO_PENALTIES]
    return "\n".join(
        f"{PENALTY_SECTION}.{place}. {line}" for place, line in enumerate(lines, start=1)
    )


def _penalty_line(penalty: Penalty) -> str:
    size = penalty_size(penalty)
    if penalty.unit == PenaltyUnit.PCT_PER_DAY:
        size = f"пеню {size}"
    cap = f", але не більше {number_text(penalty.cap_pct)} %" if penalty.cap_pct else ""
    event = PENALTY_EVENTS[penalty.trigger] if penalty.trigger else "порушення договору"
    payer = PAYER_NOMINATIVE[penalty.payer] if penalty.payer else "Винна сторона"
    return f"За {event} {payer} сплачує {size}{cap}."


def _payment(payment: Payment) -> str:
    period = days_phrase(payment)
    if payment.trigger == PaymentTrigger.PREPAYMENT:
        terms = f"6.1. Покупець здійснює передоплату {period} з дати рахунку."
    else:
        trigger = PAYMENT_TRIGGER_PHRASES[payment.trigger] if payment.trigger else ""
        # "здійснює оплату", not "оплачує": the checker knows the stem "оплат" (synthetic_checks)
        terms = f"6.1. Покупець здійснює оплату товару {period} {trigger}.".replace(" .", ".")
    if payment.vat_after_registration is None:
        return terms
    return f"{terms}\n6.2. {VAT_AFTER_REGISTRATION_LINES[payment.vat_after_registration]}."
