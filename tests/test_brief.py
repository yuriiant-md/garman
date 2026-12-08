"""The short shape of an answer (#62): 1–3 points first, the rest after «Детальніше:»."""

import pytest

from src.agents.brief import (
    DETAILS_MARKER,
    MAX_BRIEF_CHARS,
    MAX_POINTS,
    brief_failures,
    brief_of,
)

SHORT = (
    "- Ризик є: штраф 0,5 % за кожен день прострочки без верхньої межі (п. 8.3).\n"
    "- Оплата лише через 30 днів після поставки (п. 4.2).\n"
    "- Варто попросити обмежити штраф до 10 % суми договору."
)


def test_the_brief_is_the_text_before_the_details_line() -> None:
    # Arrange
    answer = f"{SHORT}\n\n{DETAILS_MARKER}\nПункт 8.3 каже, що пеня нараховується щодня."

    # Act
    brief = brief_of(answer)

    # Assert
    assert brief == SHORT


def test_an_answer_without_details_is_all_brief() -> None:
    assert brief_of(f"\n{SHORT}\n") == SHORT


def test_the_marker_counts_only_at_the_start_of_a_line() -> None:
    # Arrange: the word in a sentence is no details line
    answer = f"- Детальніше: дивіться п. 8.3 договору.\n\n{DETAILS_MARKER}\nТекст пункту."

    # Act
    brief = brief_of(answer)

    # Assert
    assert brief == "- Детальніше: дивіться п. 8.3 договору."


@pytest.mark.parametrize(
    "answer",
    [
        SHORT,
        "- Так, ПДВ у ціні є (п. 3.1).",
        "1. Ціна 9 245 грн/т (п. 3.1).\n2. Оплата за 3 дні (п. 6.1).",
        "• Пеня 0,1 % за день (п. 8.3).\n• Верхньої межі немає.",
        f"{SHORT}\n\n{DETAILS_MARKER}\n" + "Довгий розбір. " * 100,  # details are not counted
    ],
)
def test_a_short_answer_in_points_passes(answer: str) -> None:
    assert list(brief_failures(answer)) == []


def test_an_answer_in_prose_fails_for_having_no_point() -> None:
    # Act
    failures = list(brief_failures("Оплата протягом 3 банківських днів (п. 6.1)."))

    # Assert
    assert failures == ["the brief has no point"]


def test_more_points_than_allowed_fail() -> None:
    # Arrange
    answer = "\n".join(f"- Пункт {n}." for n in range(1, MAX_POINTS + 2))

    # Act
    failures = list(brief_failures(answer))

    # Assert
    assert failures == [f"the brief has {MAX_POINTS + 1} points, at most {MAX_POINTS}"]


def test_a_brief_over_the_length_limit_fails() -> None:
    # Arrange: one point, but far too long
    answer = "- " + "Дуже довге речення. " * 40
    length = len(brief_of(answer))

    # Act
    failures = list(brief_failures(answer))

    # Assert
    assert length > MAX_BRIEF_CHARS
    assert failures == [f"the brief has {length} characters, at most {MAX_BRIEF_CHARS}"]


def test_an_intro_before_the_points_counts_toward_the_length() -> None:
    # Arrange: the points are short, the intro makes the brief too long
    answer = "Звісно! " * 80 + "\n" + SHORT

    # Act
    failures = list(brief_failures(answer))

    # Assert
    assert len(failures) == 1
    assert failures[0].startswith("the brief has ")
    assert failures[0].endswith(f"characters, at most {MAX_BRIEF_CHARS}")
