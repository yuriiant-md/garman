"""API keys (#50): the key a request carries names its farmer.

The service keeps no key, only its sha256: the list is GARMAN_API_KEYS in .env,
`farmer:sha256,farmer:sha256`, read once at the start. A key is 32 random bytes (new_key), so
its hash cannot be turned back into it, and a leaked list lets no one in. A key is found by its
hash, a dict lookup: no comparison of the secret itself whose time could tell it.

The list lives in .env, not in Redis: whoever can write to Redis could otherwise let themselves
in, while Redis here only counts (limits.py) and keeps answers (cache.py). A key is withdrawn by
taking its line out and restarting the service. make api-key makes a new one (scripts/).
"""

import hashlib
import logging
import re
import secrets
from collections.abc import Mapping
from dataclasses import dataclass

from src.servers.contract_access import ID_PATTERN

API_KEYS_ENV = "GARMAN_API_KEYS"
KEY_BYTES = 32  # 256 bits, as token_urlsafe gives them: 43 characters
ENTRY = re.compile(rf"(?P<farmer>{ID_PATTERN}):(?P<hash>[0-9a-f]{{64}})")

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Caller:
    """Who a request is from: the key's farmer, and the key's hash to count its requests by."""

    farmer: str
    key_id: str


@dataclass(frozen=True)
class ApiKeys:
    by_hash: Mapping[str, str]  # sha256 of a key → its farmer

    def caller(self, key: str | None) -> Caller | None:
        """The farmer of `key`; None for no key or an unknown one."""
        if not key:
            return None
        key_id = key_hash(key)
        farmer = self.by_hash.get(key_id)
        return Caller(farmer=farmer, key_id=key_id) if farmer else None

    def farmers(self) -> set[str]:
        return set(self.by_hash.values())


def new_key() -> str:
    return secrets.token_urlsafe(KEY_BYTES)


def key_hash(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def parse_keys(text: str) -> ApiKeys:
    """`farmer:sha256` entries, comma-separated; a broken entry is a ValueError, never skipped:
    a farmer silently left without access is found only by the farmer."""
    by_hash: dict[str, str] = {}
    for number, entry in enumerate((e.strip() for e in text.split(",") if e.strip()), start=1):
        found = ENTRY.fullmatch(entry)
        if found is None:  # the entry is not quoted: it may hold a key pasted in by mistake
            raise ValueError(f"{API_KEYS_ENV}: entry {number} is not farmer:sha256")
        if found["hash"] in by_hash:
            raise ValueError(f"{API_KEYS_ENV}: entry {number} repeats a key")
        by_hash[found["hash"]] = found["farmer"]
    return ApiKeys(by_hash)


def load_keys(environ: Mapping[str, str]) -> ApiKeys:
    keys = parse_keys(environ.get(API_KEYS_ENV, ""))
    if not keys.by_hash:
        logger.warning("%s is empty: every request is refused (make api-key)", API_KEYS_ENV)
    return keys
