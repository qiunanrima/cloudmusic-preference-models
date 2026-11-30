import hashlib
import io
import json
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import prospective_replay_counts as replay


class DenominatorTest(unittest.TestCase):
    def test_actual_evaluator_intersection(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            lock,baseline,later=(root/n for n in ("lock","baseline","later"))
            lock.write_text(json.dumps(dict(start="2026-11-29T00:00:00+08:00",methods=["count"],
                                            rows=[[str(i),i] for i in range(7)])))
            baseline.write_text(json.dumps(dict(updatedAt="2026-12-01T00:45:00+08:00",
                                                counts={str(i):{"playCount":i+1} for i in range(1,7)})))
            start="2026-12-31T00:00:00+08:00"
            counts={"0":dict(playCount=9,observedAt=start), "2":dict(playCount=9),
                    "3":dict(playCount=9,observedAt="2026-12-30T23:59:59+08:00"),
                    "4":dict(playCount=4,observedAt=start), "5":dict(playCount=6,observedAt=start),
                    "6":dict(playCount=8,observedAt=start)}
            later.write_text(json.dumps(dict(updatedAt=start,counts=counts)))
            digest=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
            with patch.object(replay,"LOCK",lock), redirect_stdout(io.StringIO()) as output:
                replay.evaluate(later,digest(lock),datetime.fromisoformat(start),baseline,digest(baseline))
            self.assertIn("usable, missing, decreased, positive 2 2 1 1",output.getvalue())
            self.assertIn("stale, unknown observation time 1 1",output.getvalue())
