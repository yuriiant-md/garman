"""Make an API key of the service (#50) for a farmer.

    make api-key FARMER=farmer_c
    uv run python -m scripts.make_api_key farmer_c

Prints the key, once: it goes to the farmer (or into the demo page, the curl of the README) and
is kept nowhere. Prints also the line to add to GARMAN_API_KEYS in .env: the farmer and the key's
sha256 (src/api/keys.py). Nothing is written by this script: a secret goes into .env by hand.
Restart the service to let the new key in; take its line out and restart to withdraw it.
"""

import argparse
import re
import sys
from collections.abc import Sequence

from src.api.keys import API_KEYS_ENV, key_hash, new_key
from src.servers.contract_access import ID_PATTERN


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Make an API key of the service for a farmer.")
    parser.add_argument("farmer", help="the farmer's id, as in data/raw/farmers/, e.g. farmer_c")
    args = parser.parse_args(argv)
    if not re.fullmatch(ID_PATTERN, args.farmer):
        parser.error(f"not a farmer id: {args.farmer!r}")
    key = new_key()
    print(f"Key of {args.farmer}, shown only now (give it to the farmer):")
    print(f"  {key}")
    print(f"Add this to {API_KEYS_ENV} in .env (comma-separated), then restart the service:")
    print(f"  {args.farmer}:{key_hash(key)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
