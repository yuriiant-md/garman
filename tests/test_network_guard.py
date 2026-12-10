"""The tests run without the network (#51): conftest.py refuses any try off this machine.

The tests that try on purpose forgive the guard at their end; any other test with a try fails at
its teardown.
"""

import asyncio
import contextlib
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from tests.conftest import NetworkGuard, is_local

TEST_NET = "203.0.113.1"  # TEST-NET-3 (RFC 5737): never a real host
REPO = Path(__file__).resolve().parents[1]


def test_a_connection_off_this_machine_is_refused(no_network: NetworkGuard) -> None:
    with (
        socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock,
        pytest.raises(RuntimeError, match="network"),
    ):
        sock.connect((TEST_NET, 80))
    no_network.forgive()


def test_an_asyncio_connection_is_refused(no_network: NetworkGuard) -> None:
    """The path of redis.asyncio, httpx and the API client."""
    with pytest.raises(RuntimeError, match="network"):
        asyncio.run(asyncio.open_connection(TEST_NET, 80))
    no_network.forgive()


@pytest.mark.parametrize(
    ("lookup", "args"),
    [("getaddrinfo", ("example.com", 443)), ("gethostbyname", ("example.com",))],
)
def test_a_name_lookup_off_this_machine_is_refused(
    no_network: NetworkGuard, lookup: str, args: tuple[object, ...]
) -> None:
    with pytest.raises(RuntimeError, match="network"):
        getattr(socket, lookup)(*args)  # the guarded function, patched for this test
    no_network.forgive()


def test_a_datagram_off_this_machine_is_refused(no_network: NetworkGuard) -> None:
    with (
        socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock,
        pytest.raises(RuntimeError, match="network"),
    ):
        sock.sendto(b"x", (TEST_NET, 53))
    no_network.forgive()


def test_a_swallowed_refusal_is_still_kept(no_network: NetworkGuard) -> None:
    """Code that catches every Exception cannot hide a try: the teardown fails on it."""
    with (
        socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock,
        contextlib.suppress(Exception),  # what the agent's housekeeping does
    ):
        sock.connect((TEST_NET, 80))

    assert no_network.tries == [str((TEST_NET, 80))]
    no_network.forgive()


SWALLOWING_TEST = """
import contextlib, socket

def test_swallows_the_refusal():
    with socket.socket() as sock, contextlib.suppress(Exception):
        sock.connect(("203.0.113.1", 80))
"""


def test_a_test_that_swallows_a_refusal_fails_at_its_teardown(tmp_path: Path) -> None:
    """A pytest of its own, with this conftest as a plugin: the inner test catches the
    RuntimeError and passes its body, and the guard's teardown still fails it."""
    (tmp_path / "test_inner.py").write_text(SWALLOWING_TEST, encoding="utf-8")

    run = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "tests.conftest", "-p", "no:cacheprovider",
         "--rootdir", str(tmp_path), str(tmp_path)],
        cwd=REPO, env={**os.environ, "PYTHONPATH": str(REPO)},
        capture_output=True, text=True, timeout=60, check=False,
    )

    assert run.returncode == 1, run.stdout + run.stderr
    assert "1 passed, 1 error" in run.stdout
    assert "the test tried the network: ('203.0.113.1', 80)" in run.stdout


@pytest.mark.parametrize(
    ("host", "local"),
    [
        ("127.0.0.1", True),
        ("127.5.6.7", True),
        ("::1", True),
        ("::1%lo0", True),
        ("localhost", True),
        ("LOCALHOST.", True),
        (b"localhost", True),
        (None, True),
        ("0.0.0.0", False),
        ("10.0.0.1", False),
        ("example.com", False),
        ("127.0.0.1.evil.com", False),
        ("localhost.evil.com", False),
    ],
)
def test_what_counts_as_this_machine(host: object, local: bool) -> None:
    assert is_local(host) is local


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "::1"])
def test_this_machine_stays_reachable(host: str) -> None:
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as sock:
        # nothing listens on port 9: refused by the system, not by the guard
        assert sock.connect_ex((host, 9)) != 0


def test_a_unix_socket_is_allowed() -> None:
    left, right = socket.socketpair(socket.AF_UNIX)
    with left, right:
        left.sendall(b"ok")
        assert right.recv(2) == b"ok"
