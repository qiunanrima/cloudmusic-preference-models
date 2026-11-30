import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import prospective_replay_counts as replay


class SupplementaryBaselineTest(unittest.TestCase):
    def test_new_origin_preserves_original_predictor(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            lock, baseline, later = [root / n for n in ("lock", "baseline", "later")]
            lock.write_text(json.dumps(dict(start="2026-11-29T00:00:00+08:00", methods=["count"],
                                            rows=[["a", 1], ["b", 2]])))
            baseline.write_text(json.dumps(dict(updatedAt="2026-12-01T00:00:00+08:00",
                                                counts={"a": {"playCount": 5}, "b": {"playCount": 2}})))
            later.write_text(json.dumps(dict(updatedAt="2026-12-31T00:00:00+08:00",
                                             counts={"a": {"playCount": 5}, "b": {"playCount": 3}})))
            digest = hashlib.sha256(lock.read_bytes()).hexdigest()
            base_digest = hashlib.sha256(baseline.read_bytes()).hexdigest()
            with patch.object(replay, "LOCK", lock), redirect_stdout(io.StringIO()) as out:
                replay.evaluate(later, digest, baseline=baseline, baseline_digest=base_digest)
                with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                    replay.evaluate(later, digest, baseline=baseline, baseline_digest="bad")
            self.assertIn("usable, missing, decreased, positive 2 0 0 1", out.getvalue())
            self.assertIn("AUC 1.0", out.getvalue())
