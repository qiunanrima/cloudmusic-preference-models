import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import prospective_outside as replay


class SnapshotTimeTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        folder = Path(temp.name)
        lock = folder / "lock.json"
        lock.write_text(json.dumps({"baseline": [], "methods": replay.METHODS,
                                    "songs": [["a", 1, 1, 1], ["b", 0, 0, 0]]}), encoding="utf-8")
        self.digest = hashlib.sha256(lock.read_bytes()).hexdigest()
        self.snapshot = folder / "snapshot.txt"
        self.snapshot.write_text("a", encoding="utf-8")
        self.times = folder / "times.json"
        self.end = replay.FREEZE_MS + 1000
        self.enterContext(patch.object(replay, "LOCK", lock))

    def run_at(self, stamp):
        self.times.write_text(json.dumps({"a": stamp}), encoding="utf-8")
        with redirect_stdout(io.StringIO()) as stream:
            replay.evaluate(self.snapshot, self.digest, self.times, self.end)
        return stream.getvalue()

    def test_freeze_excluded_snapshot_included(self):
        self.assertIn("in frozen candidates: 0", self.run_at(replay.FREEZE_MS))
        self.assertIn("in frozen candidates: 1", self.run_at(self.end))

    def test_after_snapshot_rejected(self):
        with self.assertRaisesRegex(ValueError, "after snapshot"):
            self.run_at(self.end + 1)

    def test_snapshot_requires_times_and_positive_interval(self):
        with self.assertRaisesRegex(ValueError, "requires addition"):
            replay.evaluate(self.snapshot, self.digest, snapshot_ms=self.end)
        with self.assertRaisesRegex(ValueError, "follow publication"):
            replay.evaluate(self.snapshot, self.digest, self.times, replay.FREEZE_MS)
