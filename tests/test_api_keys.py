"""API keys (#50): a key names its farmer; the service keeps only the key's sha256."""

import pytest

from src.api.keys import ApiKeys, Caller, key_hash, load_keys, new_key, parse_keys

KEY_A = "key-of-farmer-a"
KEY_C = "key-of-farmer-c"
LISTED = f"farmer_a:{key_hash(KEY_A)}, farmer_c:{key_hash(KEY_C)}"


def test_a_listed_key_names_its_farmer_and_is_known_by_its_hash_only() -> None:
    keys = parse_keys(LISTED)

    assert keys.caller(KEY_A) == Caller(farmer="farmer_a", key_id=key_hash(KEY_A))
    assert keys.caller(KEY_C) == Caller(farmer="farmer_c", key_id=key_hash(KEY_C))
    assert KEY_A not in repr(keys)


@pytest.mark.parametrize("key", [None, "", "not-a-listed-key", key_hash(KEY_A)])
def test_no_key_an_unknown_key_or_the_hash_itself_names_no_one(key: str | None) -> None:
    assert parse_keys(LISTED).caller(key) is None


def test_a_farmer_may_have_two_keys() -> None:
    keys = parse_keys(f"farmer_a:{key_hash('one')},farmer_a:{key_hash('two')}")

    assert keys.caller("one") is not None
    assert keys.caller("two") is not None
    assert keys.farmers() == {"farmer_a"}


@pytest.mark.parametrize(
    "text",
    [
        "farmer_a",  # no hash
        f"farmer_a:{key_hash(KEY_A)[:-1]}",  # a hash one character short
        f"farmer_a:{key_hash(KEY_A).upper()}",  # not the lowercase hex sha256 gives
        f"../farmer_a:{key_hash(KEY_A)}",  # a farmer as a path
        f"farmer_a:{key_hash(KEY_A)},farmer_c:{key_hash(KEY_A)}",  # one key for two farmers
        f"farmer_a:{KEY_A}",  # the key itself instead of its hash
    ],
)
def test_a_broken_list_stops_the_start(text: str) -> None:
    with pytest.raises(ValueError):
        parse_keys(text)


def test_no_list_is_a_service_that_lets_no_one_in() -> None:
    assert load_keys({}) == ApiKeys({})
    assert load_keys({"GARMAN_API_KEYS": "  "}).caller(KEY_A) is None


def test_the_list_is_read_from_the_environment() -> None:
    assert load_keys({"GARMAN_API_KEYS": LISTED}).caller(KEY_A) is not None


def test_new_keys_are_long_random_and_url_safe() -> None:
    keys = {new_key() for _ in range(100)}

    assert len(keys) == 100
    assert all(len(key) >= 43 and key.replace("-", "").replace("_", "").isalnum() for key in keys)
