"""The demo page (#59): one static page at `/`, a thin client over the public API.

No service on app.state: the page and its files are served without Redis, a key or a model.
Only the sign-in probe builds a service, to check what the page relies on.
"""

import json
import re
import shutil
import subprocess
from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest

from src.agents.brief import BULLETS, DETAILS_MARKER
from src.api.app import STATIC_DIR, create_app
from src.api.jobs import JOB_ID_PATTERN
from src.servers.contract_access import ID_PATTERN
from tests.agent_fixtures import FakeModel, turn
from tests.test_api import make_desk, serve

# what app.js may call: the endpoints a curl or a later bot calls too
PUBLIC_ENDPOINTS = frozenset({"/ask/stream", "/confirm", "/contracts", "/jobs/"})
ASSETS = ("answer.css", "answer.js", "app.js", "shelf.js", "style.css", "favicon.svg")
SCRIPTS = ("answer.js", "app.js", "shelf.js")
SVG_NAMESPACE = "http://www.w3.org/2000/svg"  # an xmlns or createElementNS: a name, not a fetch
# a path in a JS string: "/ask/stream", '/jobs/', `/contracts`
JS_PATH = re.compile(r"""["'`](/[a-z][a-z/]*)["'`]""")
# an entry of app.js's map of routes (`ask: "/ask/stream",`) and a call through it, with its
# method when it is not a GET: fetch(API.ask, { method: "POST", …
API_ENTRY = re.compile(r'^\s+(\w+): "(/[a-z/]*)",$', re.MULTILINE)
FETCH_CALL = re.compile(r'fetch\(API\.(\w+)[^{]*\{\s*(?:method: "([A-Z]+)")?')
TEMPLATED = {"/jobs/": "/jobs/{job_id}"}  # the page adds the id
INLINE_SCRIPT = re.compile(r"<script(?![^>]*\bsrc=)", re.IGNORECASE)
INLINE_HANDLER = re.compile(r"\son[a-z]+\s*=", re.IGNORECASE)
INLINE_STYLE = re.compile(r"\sstyle\s*=", re.IGNORECASE)
# the sign-in probe of app.js: a job id no one has, asked with the key being checked
PROBE_JOB_ID_JS = re.compile(r'PROBE_JOB_ID = "0"\.repeat\((\d+)\);')
# the longest contract id app.js makes of a file name
CONTRACT_ID_MAX_JS = re.compile(r"CONTRACT_ID_MAX = (\d+);")
# the longest id ID_PATTERN takes: its first character and {0,N} more
ID_PATTERN_MAX = re.compile(r"\{0,(\d+)\}$")
# the line after which app.js folds an answer: the marker of the prompt and of brief.py (#62)
DETAILS_MARKER_JS = re.compile(r'^const DETAILS_MARKER = "([^"]+)";', re.MULTILINE)
# what answer.js marks in an answer (#67): **bold**, a clause or an article, a sum in hryvnias
MARKS_JS = re.compile(r"^const MARKS = /(.+)/;$", re.MULTILINE)
# the bullets answer.js draws as a list: the class in LIST_ITEM's first group, /^\s*(?:([-*•])…
LIST_BULLETS_JS = re.compile(r"^const LIST_ITEM = /\^\\s\*\(\?:\(\[([^\]]+)\]\)", re.MULTILINE)

pytestmark = pytest.mark.anyio


@pytest.fixture
async def client() -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=create_app())
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield client


def _text(name: str) -> str:
    return (STATIC_DIR / name).read_text(encoding="utf-8")


async def test_page_is_served_at_root_without_a_key(client: httpx.AsyncClient) -> None:
    reply = await client.get("/")

    assert reply.status_code == 200
    assert reply.headers["content-type"].startswith("text/html")
    assert '<html lang="uk">' in reply.text


async def test_page_forbids_scripts_and_styles_from_elsewhere(client: httpx.AsyncClient) -> None:
    reply = await client.get("/")

    policy = reply.headers["content-security-policy"]
    assert "default-src 'self'" in policy
    assert "frame-ancestors 'none'" in policy
    assert "unsafe-inline" not in policy
    assert reply.headers["x-content-type-options"] == "nosniff"


async def test_page_answers_a_head_for_probes(client: httpx.AsyncClient) -> None:
    reply = await client.head("/")

    assert reply.status_code == 200


def test_static_folder_holds_only_the_pages_files() -> None:
    """A draft or a .DS_Store left there would be served to anyone."""
    assert sorted(path.name for path in STATIC_DIR.iterdir()) == sorted(("index.html", *ASSETS))


@pytest.mark.parametrize("name", ASSETS)
async def test_page_files_are_served(client: httpx.AsyncClient, name: str) -> None:
    reply = await client.get(f"/static/{name}")

    assert reply.status_code == 200
    assert reply.text == _text(name)


async def test_page_calls_only_public_api_endpoints(client: httpx.AsyncClient) -> None:
    paths = (await client.get("/openapi.json")).json()["paths"]
    script = "\n".join(_text(name) for name in SCRIPTS)  # the map is app.js's, the calls anywhere

    api = dict(API_ENTRY.findall(script))
    calls = FETCH_CALL.findall(script)

    assert set(api.values()) == PUBLIC_ENDPOINTS
    assert set(JS_PATH.findall(script)) == set(api.values())  # no path outside the map
    assert len(calls) == script.count("fetch(")  # every call goes through the map
    assert {name for name, _ in calls} == set(api)
    for name, method in calls:  # each with the method the schema has for its route
        route = TEMPLATED.get(api[name], api[name])
        assert (method or "GET").lower() in paths[route], (name, method)


async def test_page_and_its_files_stay_out_of_the_api_schema(client: httpx.AsyncClient) -> None:
    schema = (await client.get("/openapi.json")).json()

    assert "/" not in schema["paths"]
    assert not any(path.startswith("/static") for path in schema["paths"])


@pytest.mark.parametrize("name", ("index.html", *ASSETS))
def test_page_loads_nothing_from_other_hosts(name: str) -> None:
    text = _text(name).replace(SVG_NAMESPACE, "")  # a name, nothing is fetched from it

    assert not re.search(r"https?://", text), name


def test_page_has_no_inline_code_the_policy_would_block() -> None:
    html = _text("index.html")

    assert not INLINE_SCRIPT.search(html)
    assert not INLINE_HANDLER.search(html)
    assert not INLINE_STYLE.search(html)


@pytest.mark.parametrize("name", SCRIPTS)
def test_page_never_writes_the_models_text_as_html(name: str) -> None:
    script = _text(name)

    assert "innerHTML" not in script
    assert "insertAdjacentHTML" not in script
    assert "document.write" not in script


async def test_sign_in_probe_tells_a_known_key_from_a_wrong_one(tmp_path: Path) -> None:
    """The page signs in with GET /jobs/<a job no one has>: 404 lets the farmer in, 401 not."""
    match = PROBE_JOB_ID_JS.search(_text("app.js"))
    assert match, "PROBE_JOB_ID not found in app.js"
    job_id = "0" * int(match.group(1))
    assert re.fullmatch(JOB_ID_PATTERN, job_id)  # else a 422, whatever the key
    probe = f"/jobs/{job_id}"
    desk = ("farmer_a", make_desk(FakeModel(turn("ok")), tmp_path))

    async with serve(desk) as known:
        let_in = await known.get(probe)
    async with serve(desk, key="not-a-key") as stranger:
        refused = await stranger.get(probe)

    assert let_in.status_code == 404
    assert refused.status_code == 401


def test_page_has_no_contract_id_field() -> None:
    html = _text("index.html")

    assert 'name="contract_id"' not in html
    assert '<input class="visually-hidden" id="contract-file" type="file"' in html


def test_contract_id_of_a_file_name_is_no_longer_than_the_service_takes() -> None:
    js = CONTRACT_ID_MAX_JS.search(_text("app.js"))
    service = ID_PATTERN_MAX.search(ID_PATTERN)
    assert js, "CONTRACT_ID_MAX not found in app.js"
    assert service, ID_PATTERN

    assert int(js.group(1)) == 1 + int(service.group(1))


def test_page_folds_an_answer_at_the_marker_the_prompt_writes() -> None:
    # Act
    js = DETAILS_MARKER_JS.search(_text("answer.js"))

    # Assert: the page, brief.py and the prompt name one marker, so the fold is where the
    # prompt puts it and where the length check stops counting
    assert js, "DETAILS_MARKER not found in answer.js"
    assert js.group(1) == DETAILS_MARKER


def test_page_draws_as_a_list_every_point_the_brief_check_counts() -> None:
    # Act
    js = LIST_BULLETS_JS.search(_text("answer.js"))

    # Assert: a line brief.py counts as a point is a list item on the page, and no other
    assert js, "LIST_ITEM not found in answer.js"
    assert set(js.group(1)) == set(BULLETS)


def test_page_marks_with_no_lookbehind_old_safari_cannot_parse() -> None:
    """Safari before 16.4 (iOS 15) throws on (?<!…) or (?<=…): answer.js would not load at all."""
    line = MARKS_JS.search(_text("answer.js"))
    assert line, "MARKS not found in answer.js"

    assert "(?<" not in line.group(1)


def _marks() -> re.Pattern[str]:
    js = MARKS_JS.search(_text("answer.js"))
    assert js, "MARKS not found in answer.js"
    return re.compile(js.group(1))  # its syntax is common to JS and Python


MARKED = [
    ("Ціна 9 400 грн/т (п. 3.1).", ["9 400 грн/т", "п. 3.1"]),
    ("На 500 т це −125 000 грн.", ["−125 000 грн"]),
    ("Пеня за ст. 625 ЦК, п.6.1 і п. 7.3.2.", ["ст. 625", "п.6.1", "п. 7.3.2"]),
    ("Разом 1,2 млн грн, а ще 9400грн і 12 500,50 грн.", ["1,2 млн грн", "9400грн", "12 500,50 грн"]),
    ("**Важливо:** оплата за 3 дні.", ["**Важливо:**"]),
    ("500 т, 10 %, 2025 року, ±5 %: без позначок.", []),
    ("Ст. 625 ЦК і П. 4.2 з великої літери.", ["Ст. 625", "П. 4.2"]),
]


@pytest.mark.parametrize(("text", "marked"), MARKED)
def test_page_marks_the_clauses_and_the_sums_of_an_answer(text: str, marked: list[str]) -> None:
    # Act: a JS split keeps the captured marks at the odd places, as re.split does
    parts = _marks().split(text)

    # Assert
    assert parts[1::2] == marked


def test_page_loads_its_answer_rendering_before_the_page_script() -> None:
    html = _text("index.html")

    assert html.index('src="/static/answer.js"') < html.index('src="/static/app.js"')


def test_page_names_the_product_in_latin_letters() -> None:
    html = _text("index.html")

    assert "<title>Garman</title>" in html
    assert "Гарман" not in html + "".join(_text(name) for name in SCRIPTS)


@pytest.mark.skipif(shutil.which("node") is None, reason="no node to run the page's script")
def test_the_browser_engine_marks_the_samples_as_python_does() -> None:
    """The check above reads the pattern with Python's re; node runs answer.js's own line, so a
    syntax only JS refuses, or a class JS reads otherwise, fails here."""
    # Arrange
    line = MARKS_JS.search(_text("answer.js"))
    assert line, "MARKS not found in answer.js"
    script = (
        f"const MARKS = /{line.group(1)}/;"
        "const cases = JSON.parse(process.argv[1]);"
        "console.log(JSON.stringify(cases.map((text) => text.split(MARKS).filter((_, i) => i % 2))));"
    )
    texts = [text for text, _ in MARKED]

    # Act
    run = subprocess.run(  # node from PATH and our own script, no shell
        ["node", "-e", script, json.dumps(texts)],
        capture_output=True, text=True, timeout=30, check=True,
    )

    # Assert
    assert json.loads(run.stdout) == [marked for _, marked in MARKED]
