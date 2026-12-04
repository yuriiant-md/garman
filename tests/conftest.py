"""Shared pytest setup: async tests run on asyncio, the loop FastAPI runs the service on."""

import pytest


@pytest.fixture
def anyio_backend() -> str:
    """For tests marked anyio: asyncio only, even if trio gets installed later."""
    return "asyncio"
