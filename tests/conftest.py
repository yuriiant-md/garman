"""Shared pytest setup.

- Async tests run on asyncio, the loop FastAPI runs the service on.
- No test reaches the network (#51). A TCP connection, a UDP datagram or a name lookup off this
  machine is refused with a RuntimeError, so a test that would call the API, download a model or
  ask a remote server fails at once, on a laptop as in CI. Each try is also kept, and a test with
  one fails at its teardown: code that catches every Exception (the agent's housekeeping, the
  service's error answers) cannot hide it. This machine stays open (loopback, Unix sockets): the
  tests of a service that is down use 127.0.0.1, and CI's Redis test talks to a local container.
  The guard holds in the test's own process, from the test's start: a child process (an MCP
  server a test starts) and a module- or session-scoped fixture are outside it. It patches the
  `socket` module and class, which asyncio, httpx, redis and the API client go through; a name
  bound earlier by `from socket import getaddrinfo`, and `sendmsg`, are not covered.
"""

import ipaddress
import socket
from collections.abc import Callable, Iterator
from typing import Any

import pytest

LOCAL_NAMES = frozenset({"localhost", ""})
INET = (socket.AF_INET, socket.AF_INET6)


def is_local(host: object) -> bool:
    """Whether `host` (a name or an address) is this machine."""
    if host is None:
        return True  # getaddrinfo(None, port): this machine's own addresses
    if isinstance(host, bytes):
        host = host.decode()
    name = str(host).lower().rstrip(".")
    if name in LOCAL_NAMES:
        return True
    try:
        return ipaddress.ip_address(name.split("%")[0]).is_loopback  # "::1%lo0" too
    except ValueError:
        return False


class NetworkGuard:
    """The tries of one test to reach off this machine: each is refused and kept."""

    def __init__(self) -> None:
        self.tries: list[str] = []

    def refuse(self, target: object) -> RuntimeError:
        self.tries.append(str(target))
        return RuntimeError(f"a test tried the network ({target}): tests must run offline")

    def forgive(self) -> None:
        """For the guard's own tests, which try the network on purpose."""
        self.tries.clear()

    def lookup(self, real: Callable[..., Any]) -> Callable[..., Any]:
        def check(host: object, *args: Any, **kwargs: Any) -> Any:
            if not is_local(host):
                raise self.refuse(host)
            return real(host, *args, **kwargs)

        return check

    def send(self, real: Callable[..., Any]) -> Callable[..., Any]:
        """connect and connect_ex (address last and only), sendto (address last)."""

        def check(sock: socket.socket, *args: Any) -> Any:
            address = args[-1]
            if sock.family in INET and not is_local(address[0]):
                raise self.refuse(address)
            return real(sock, *args)

        return check


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[NetworkGuard]:
    guard = NetworkGuard()
    for name in ("getaddrinfo", "gethostbyname", "gethostbyname_ex"):
        monkeypatch.setattr(socket, name, guard.lookup(getattr(socket, name)))
    for name in ("connect", "connect_ex", "sendto"):
        monkeypatch.setattr(socket.socket, name, guard.send(getattr(socket.socket, name)))
    yield guard
    if guard.tries:
        pytest.fail(f"the test tried the network: {', '.join(guard.tries)}", pytrace=False)


@pytest.fixture
def anyio_backend() -> str:
    """For tests marked anyio: asyncio only, even if trio gets installed later."""
    return "asyncio"
