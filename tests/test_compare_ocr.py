import pytest

from scripts.compare_ocr import Comparison, char_error_rate, clause_numbers, compare_pages

PAGES = (
    (
        "ДОГОВІР ПОСТАВКИ № 1\n1. ПРЕДМЕТ ДОГОВОРУ\n1.1. Продавець передає пшеницю.\n"
        "1.2. Покупець приймає і оплачує її.\n"
    ),
    "2. ЦІНА\n2.1. Ціна 9 400 грн за тонну.\n2.2. Оплата протягом 5 днів.\n",
)


# --- characters


def test_the_same_text_has_no_errors() -> None:
    assert char_error_rate("1.1. Ціна 9 400 грн.", "1.1. Ціна 9 400 грн.") == 0.0


def test_one_wrong_character_in_ten_is_a_tenth() -> None:
    assert char_error_rate("Ціна 9 400", "Ціна 9 4O0") == pytest.approx(0.1)


def test_line_breaks_and_extra_spaces_are_not_errors() -> None:
    reference = "1.1. Продавець передає\nпшеницю."
    read = "1.1.  Продавець передає пшеницю.\n"

    assert char_error_rate(reference, read) == 0.0


def test_lost_text_counts_in_full() -> None:
    assert char_error_rate("Ціна 9 400", "") == 1.0


def test_an_empty_reference_cannot_be_measured() -> None:
    with pytest.raises(ValueError, match="empty reference"):
        char_error_rate("  \n", "текст")


# --- clause numbers, as get_clause finds them


def test_clause_numbers_are_the_ones_the_contracts_server_would_find() -> None:
    assert clause_numbers(PAGES) == frozenset({"1.1", "1.2", "2.1", "2.2"})


def test_a_lost_number_and_an_invented_one_are_both_counted() -> None:
    read = (
        PAGES[0],
        "2. ЦІНА\n2.1. Ціна 9 400 грн за тонну.\nОплата протягом 5 днів.\n2.3. Інше.\n",
    )

    comparison = compare_pages(PAGES, read)

    assert comparison.clauses_found == 3
    assert comparison.clauses_expected == 4
    assert comparison.lost == ("2.2",)
    assert comparison.invented == ("2.3",)


def test_a_page_with_no_text_is_compared_as_empty() -> None:
    comparison = compare_pages(PAGES, (PAGES[0], None))

    assert comparison.page_cer == (0.0, 1.0)
    assert comparison.lost == ("2.1", "2.2")


def test_the_page_count_must_match_the_reference() -> None:
    with pytest.raises(ValueError, match="2 reference pages, 1 read"):
        compare_pages(PAGES, (PAGES[0],))


def test_a_comparison_is_whole_text_cer_not_a_mean_of_pages() -> None:
    comparison = compare_pages(PAGES, PAGES)

    assert isinstance(comparison, Comparison)
    assert comparison.cer == 0.0
