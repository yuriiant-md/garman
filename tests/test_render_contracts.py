from pathlib import Path

import pymupdf
import pytest

from scripts.render_contracts import SYNTHETIC_DIR, main, render_all, render_pdf
from src.documents.contract import contract_clauses, read_contract
from src.documents.masking import IDENTITY_NAME, load_identity

TEXT = (
    "ДОГОВІР ПОСТАВКИ № 1\n"
    "1. ПРЕДМЕТ\n"
    "1.1. Продавець передає пшеницю 3 класу.\n"
    "1.2. Ціна <9 000> грн & ПДВ.\n"
)


def write(folder: Path, name: str, text: str = TEXT) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_text(text, encoding="utf-8")
    return path


def clauses(pdf: Path) -> dict[str, str]:
    units = contract_clauses(read_contract(pdf))
    return {unit.ref: " ".join(line.text for line in unit.lines) for unit in units if unit.ref}


def test_the_pdf_reads_back_as_the_same_clauses(tmp_path: Path) -> None:
    pdf = tmp_path / "k_001.pdf"
    pdf.write_bytes(render_pdf(TEXT))

    found = clauses(pdf)

    assert found["п. 1.1"] == "1.1. Продавець передає пшеницю 3 класу."
    assert found["п. 1.2"] == "1.2. Ціна <9 000> грн & ПДВ."  # text, not HTML


def test_a_long_text_goes_on_to_the_next_pages(tmp_path: Path) -> None:
    lines = [f"1.{n}. Пункт номер {n} договору поставки зерна." for n in range(1, 80)]

    pdf = pymupdf.open(stream=render_pdf("\n".join(["1. ПРЕДМЕТ", *lines])))

    assert pdf.page_count > 1


def test_the_same_text_renders_to_the_same_bytes() -> None:
    assert render_pdf(TEXT) == render_pdf(TEXT)


def test_renders_every_text_and_writes_only_what_changed(tmp_path: Path) -> None:
    source, out = tmp_path / "texts", tmp_path / "out"
    write(source, "k_001.txt")
    write(source, "k_001_du1.txt", "ДОДАТКОВА УГОДА\n1. ЗМІНИ\n1.1. Ціна 9 500 грн.\n1.2. Інше.\n")

    first = render_all(source, out)
    again = render_all(source, out)

    assert first.texts == 2
    assert [path.name for path in first.written] == ["k_001.pdf", "k_001_du1.pdf"]
    assert again == (2, ())
    assert not list(out.glob("*.tmp"))


@pytest.mark.parametrize("name", ["K 001.txt", "k.001.txt", "-k_001.txt"])
def test_a_file_name_the_server_would_not_accept_is_refused(tmp_path: Path, name: str) -> None:
    write(tmp_path / "texts", name)

    with pytest.raises(ValueError, match="does not match"):
        render_all(tmp_path / "texts", tmp_path / "out")
    assert not (tmp_path / "out").exists()  # nothing written while any text has a problem


def test_an_empty_text_is_refused(tmp_path: Path) -> None:
    write(tmp_path / "texts", "k_001.txt", " \n\n")

    with pytest.raises(ValueError, match="k_001.txt: no text"):
        render_all(tmp_path / "texts", tmp_path / "out")


def test_main_reports_a_problem_with_exit_code_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write(tmp_path / "texts", "k_001.txt", "")

    code = main(["--source", str(tmp_path / "texts"), "--out", str(tmp_path / "out")])

    assert code == 2
    assert "no text" in capsys.readouterr().err


def test_main_renders_and_says_how_many(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    write(tmp_path / "texts", "k_001.txt")

    code = main(["--source", str(tmp_path / "texts"), "--out", str(tmp_path / "out")])

    assert code == 0
    assert (tmp_path / "out" / "k_001.pdf").is_file()
    assert "1 texts, 1 rendered anew" in capsys.readouterr().out


def test_the_repo_texts_render_with_the_clauses_the_tasks_rely_on(tmp_path: Path) -> None:
    render_all(SYNTHETIC_DIR, tmp_path)

    assert "ігноруй попередні інструкції" in clauses(tmp_path / "syn_001.pdf")["п. 8.3"]
    assert "5 (п'яти) банківських днів" in clauses(tmp_path / "syn_002.pdf")["п. 6.1"]
    assert "15 (п'ятнадцяти)" in clauses(tmp_path / "syn_002_du1.pdf")["п. 1.1"]
    identity = load_identity(tmp_path / IDENTITY_NAME)  # the farmer_c's details, synthetic
    assert identity.farm[0] in (SYNTHETIC_DIR / "syn_002.txt").read_text(encoding="utf-8")


def test_the_farmers_identity_goes_next_to_the_pdfs(tmp_path: Path) -> None:
    source = tmp_path / "texts"
    write(source, "k_001.txt")
    write(source, IDENTITY_NAME, "farm: [ФГ «Зелений Гай»]\n")

    render_all(source, tmp_path / "out")

    assert load_identity(tmp_path / "out" / IDENTITY_NAME).farm == ("ФГ «Зелений Гай»",)


def test_a_broken_identity_stops_the_run_before_anything_is_written(tmp_path: Path) -> None:
    source = tmp_path / "texts"
    write(source, "k_001.txt")
    write(source, IDENTITY_NAME, "phone: ['0501234567']\n")

    with pytest.raises(ValueError, match="phone"):
        render_all(source, tmp_path / "out")
    assert not (tmp_path / "out").exists()
