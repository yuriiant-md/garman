import pytest

from src.tools.quotes import MIN_QUOTE_WORDS, quote_problem

CLAUSE = (
    "5.1. За прострочення оплати Покупець сплачує пеню в розмірі подвійної облікової ставки НБУ "
    "від простроченої суми за кожен день прострочення.\n"
    "Сторони зобов'язуються діяти добросовісно; ТОВ «Агро Пара 13» — Покупець."
)


@pytest.mark.parametrize(
    "quote",
    [
        "Покупець сплачує пеню в розмірі подвійної облікової ставки НБУ",
        "5.1. За прострочення оплати Покупець сплачує пеню",
        "від простроченої суми за кожен день прострочення.",
        "простроченої суми за кожен день прострочення. Сторони зобов'язуються",  # across a line
    ],
)
def test_a_quote_copied_from_the_clause_is_verbatim(quote: str) -> None:
    assert quote_problem(quote, CLAUSE) is None


@pytest.mark.parametrize(
    "quote",
    [
        "Покупець  сплачує\nпеню в розмірі",  # spaces and line breaks
        "сторони зобовʼязуються діяти добросовісно",  # another apostrophe, a lower-case first word
        'ТОВ "Агро Пара 13" - Покупець',  # straight quotes and a hyphen for «» and a dash
        "«Покупець сплачує пеню в розмірі»",  # the quote in quotation marks of its own
        "…сплачує пеню в розмірі подвійної…",  # cut at both ends
        "...сплачує пеню в розмірі подвійної...",
    ],
)
def test_spelling_that_does_not_change_a_word_still_counts_as_verbatim(quote: str) -> None:
    assert quote_problem(quote, CLAUSE) is None


@pytest.mark.parametrize(
    "quote",
    [
        "Покупець сплачує пеню в розмірі облікової ставки НБУ",  # a word left out
        "Покупець сплачує пеню в розмірі потрійної облікової ставки НБУ",  # a word changed
        "Продавець сплачує пеню в розмірі подвійної облікової ставки НБУ",  # the other party
        "Покупець сплачує … облікової ставки НБУ",  # two pieces joined by an ellipsis
        "За прострочення поставки Продавець сплачує штраф 10 %",  # from another clause
    ],
)
def test_a_quote_the_clause_does_not_hold_word_for_word_is_not_in_the_clause(quote: str) -> None:
    assert quote_problem(quote, CLAUSE) == "not_in_clause"


PRICE = "2.1. Ціна товару: 9 400 грн за тонну з ПДВ, на умовах CPT Одеса. Пеня 0,1 % за день."


def test_digits_must_match_exactly() -> None:
    assert quote_problem("Ціна товару: 9 400 грн за тонну", PRICE) is None
    assert quote_problem("Ціна товару: 9 600 грн за тонну", PRICE) == "not_in_clause"
    assert quote_problem("Ціна товару: 9400 грн за тонну", PRICE) == "not_in_clause"


@pytest.mark.parametrize(
    "quote",
    [
        "Ціна товару: 9 40",  # a number cut short
        "іна товару: 9 400",  # a word cut at the start
        "грн за тонну з ПД",  # a word cut at the end
        "Ціна товару: 9",  # 9 of 9 400
        "400 грн за тонну",  # 400 of 9 400
        "Одеса. Пеня 0",  # 0 of 0,1
        "1 % за день",  # 1 of 0,1
    ],
)
def test_a_quote_that_cuts_a_word_or_a_number_is_not_in_the_clause(quote: str) -> None:
    assert quote_problem(quote, PRICE) == "not_in_clause"


@pytest.mark.parametrize(
    ("quote", "clause"),
    [
        ("Сума договору 9 400", "Сума договору 9 400, 00 грн."),  # a space after the comma
        ("00 грн за тонну", "Ціна 9 400, 00 грн за тонну."),
        ("Строк до 15", "Строк до 15. 09.2026 р."),  # a space after the dot
        ("2, 3 діють тут", "Пункти 1, 2, 3 діють тут."),  # the end of a list of numbers
    ],
)
def test_a_number_cut_where_a_sign_and_a_space_join_it_is_not_in_the_clause(
    quote: str, clause: str
) -> None:
    assert quote_problem(quote, clause) == "not_in_clause"


@pytest.mark.parametrize(
    "quote",
    [
        "2.1. Ціна товару: 9 400",  # starts at the start of the clause
        "CPT Одеса. Пеня 0,1 % за день.",  # ends at its end
        "9 400 грн за тонну",  # a whole number after a colon and a space
        "«Ціна товару: 9 400 грн»",  # quotation marks next to a word
    ],
)
def test_a_quote_that_starts_and_ends_on_whole_words_is_verbatim(quote: str) -> None:
    assert quote_problem(quote, PRICE) is None


@pytest.mark.parametrize(
    "quote",
    [
        "Ціна товару: 9 400 грн за тонну.",  # the clause goes on with «з ПДВ»
        "Ціна товару: 9 400 грн,",
        "на умовах CPT Одеса;",
        "Ціна товару: 9 400 грн за тонну:",
    ],
)
def test_a_stop_sign_after_the_quote_is_not_part_of_it(quote: str) -> None:
    assert quote_problem(quote, PRICE) is None


@pytest.mark.parametrize(
    ("quote", "clause"),
    [
        ("подвійної облікової ставки", "пеню в розмірі подвій\u00adної облікової ставки НБУ"),
        ("подвій\u200bної облікової ставки", "пеню в розмірі подвійної облікової ставки НБУ"),
        ("\ufeffпеню в розмірі", "пеню в розмірі подвійної облікової ставки НБУ"),
        ("в розмірі подвійної", "\ufeffпеню в розмірі\u2060 подвійної облікової ставки НБУ"),
    ],
)
def test_invisible_signs_in_the_quote_or_the_clause_are_ignored(quote: str, clause: str) -> None:
    # soft hyphen U+00AD, zero-width space U+200B, BOM U+FEFF, word joiner U+2060
    assert quote_problem(quote, clause) is None


@pytest.mark.parametrize("quote", ["", "   ", "…", "Покупець", "сплачує пеню", "НБУ."])
def test_a_quote_of_fewer_words_than_the_minimum_is_too_short(quote: str) -> None:
    assert len(quote.split()) < MIN_QUOTE_WORDS
    assert quote_problem(quote, CLAUSE) == "too_short"


def test_the_minimum_counts_words_not_signs() -> None:
    assert quote_problem("— Покупець — сплачує —", CLAUSE) == "too_short"
    assert quote_problem("Покупець сплачує пеню", CLAUSE) is None
