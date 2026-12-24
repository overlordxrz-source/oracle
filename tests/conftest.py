"""Offline by default: tests must not start the live feeds or touch the real live database."""

import os
import tempfile

os.environ["ORACLE_LIVE"] = "0"
os.environ["ORACLE_LIVE_DB"] = os.path.join(tempfile.mkdtemp(prefix="oracle-test-"), "live.db")
