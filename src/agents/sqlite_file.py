"""One SQLite file the agent's memories share: one transaction and one write lock per call.

The profile (profile.py) and the feedback (feedback.py) keep their tables in one file, one
row per farmer and key or per feedback. Each call opens the file anew and keeps nothing open,
so a new session reads what the last one wrote. A read and its write share one write lock
(BEGIN IMMEDIATE, `transaction`): a second writer waits for it up to LOCK_TIMEOUT_S, then fails.
A call that only reads (`reading`) takes no write lock: a question does not wait for a writer.
"""

import logging
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path

LOCK_TIMEOUT_S = 5.0  # how long a call waits for another writer before it fails

logger = logging.getLogger(__name__)


@contextmanager
def transaction(path: Path, schema: str) -> Iterator[sqlite3.Connection]:
    """A connection to `path` with `schema` made and the write lock taken; errors roll back."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # isolation_level=None: no hidden BEGIN of the sqlite3 module, the one below is ours
    connect = sqlite3.connect(path, timeout=LOCK_TIMEOUT_S, isolation_level=None)
    with closing(connect) as connection:
        connection.execute(schema)
        connection.execute("BEGIN IMMEDIATE")
        try:
            yield connection
        except BaseException:
            _roll_back(connection)
            raise
        connection.execute("COMMIT")


@contextmanager
def reading(path: Path, schema: str) -> Iterator[sqlite3.Connection]:
    """A connection to `path` for reads only, no write lock; `schema` is made if it is missing."""
    connect = sqlite3.connect(path, timeout=LOCK_TIMEOUT_S, isolation_level=None)
    with closing(connect) as connection:
        connection.execute(schema)  # a no-op once the table exists
        yield connection


def _roll_back(connection: sqlite3.Connection) -> None:
    """Undo the call's writes; a failure here is logged, the error that caused it is raised."""
    try:
        connection.execute("ROLLBACK")
    except sqlite3.Error as error:  # the file is closed next, which rolls back anyway
        logger.error("rollback failed: %s", error)
