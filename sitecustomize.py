"""Use a modern SQLite build when the host Python ships an old sqlite3."""

import sys

try:
    import pysqlite3
except ImportError:
    pass
else:
    sys.modules["sqlite3"] = pysqlite3
