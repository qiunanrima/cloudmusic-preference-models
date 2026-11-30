import hashlib
import io
import json
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from prospective_knn import CUTOFF, replay


class SupplementTest(unittest.TestCase):
    def test_fixed_quota_and_time_boundaries(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            lock, snapshot, times = (folder / x for x in ("lock", "snapshot", "times"))
            rows = [[str(i), -i, -i, -i, i] for i in range(51)]
            lock.write_text(json.dumps({"baseline": [], "methods": ["four_center", "single_center",
                            "ar_weighted", "october_knn"], "songs": rows}), encoding="utf-8")
            digest = hashlib.sha256(lock.read_bytes()).hexdigest()
            snapshot.write_text("0\n50\n25", encoding="utf-8")
            times.write_text(json.dumps({"0": CUTOFF + 1, "50": CUTOFF}), encoding="utf-8")
            end = int(datetime.fromisoformat("2026-12-31T00:00:00+08:00").timestamp()*1000)
            with self.assertRaisesRegex(ValueError, "endpoint"):
                replay(snapshot, digest, times, end-1, lock)
            with redirect_stdout(io.StringIO()) as output:
                replay(snapshot, digest, times, end, lock)
            self.assertIn("unknown time: 1", output.getvalue())
            self.assertIn("diffusion minus KNN hits@50 1", output.getvalue())
