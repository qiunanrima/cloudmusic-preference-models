import unittest
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from copy import deepcopy
from endpoint_bridge import prepare
from prepare_prospective_endpoint import main


class EndpointTest(unittest.TestCase):
    def setUp(self):
        self.s = dict(uid="U", generatedAt="2026-12-31T00:00:03+08:00", songCount=2,
                      playlists=[dict(id="P", tracks=2, trackCount=2,
                                      capturedAt="2026-12-31T00:00:01+08:00")],
                      songs=[dict(id="1", playlists={"P": 1798646401000}),
                             dict(id="2", playlists={"P": None})])
        self.f = dict(items={i: dict(id=i, ok=True, path=i+".mp3") for i in ("1", "2")})

    def test_complete_and_unknown(self):
        names, times, stamp, counts = prepare(self.s,self.f,"U","P")
        self.assertEqual(names, ["1.mp3","2.mp3"])
        self.assertEqual(times, {"1.mp3":1798646401000,"2.mp3":None})
        self.assertEqual(stamp, 1798646401000)
        self.assertEqual(counts["unresolved"], 0)

    def test_partial_mapping_and_missing_capture(self):
        self.f["items"]["1"]["id"] = "2"
        del self.s["playlists"][0]["capturedAt"]
        _, _, stamp, counts = prepare(self.s,self.f,"U","P")
        self.assertIsNone(stamp)
        self.assertEqual(counts["unresolved"], 1)

    def test_export_and_incomplete_refusal(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            snap, fetch, dest = (root/x for x in ("s","f","result"))
            snap.write_text(json.dumps(self.s))
            fetch.write_text(json.dumps(self.f))
            with patch.object(sys,"argv",["prepare",str(snap),str(fetch),"U","P","--export",str(dest)]):
                main()
                self.assertEqual((dest/"snapshot_ms.txt").read_text(),"1798646401000")
                self.assertEqual((dest/"filenames.txt").read_text().splitlines(),["1.mp3","2.mp3"])
                self.assertIsNone(json.loads((dest/"added_times.json").read_text())["2.mp3"])
                del self.f["items"]["1"]
                fetch.write_text(json.dumps(self.f))
                with self.assertRaisesRegex(ValueError,"complete ID"):
                    main()

    def test_reject_identity_completeness_time_and_collisions(self):
        for uid,pid in (("other","P"),("U","other")):
            with self.assertRaises(ValueError):
                prepare(self.s,self.f,uid,pid)
        for key,value in (("tracks",1),("capturedAt","2026-12-31T00:00:04+08:00"),
                          ("capturedAt","2026-12-31"),("error","partial")):
            s=deepcopy(self.s)
            s["playlists"][0][key]=value
            with self.assertRaises(ValueError):
                prepare(s,self.f,"U","P")
        self.f["items"]["2"]["path"]="other/1.mp3"
        with self.assertRaisesRegex(ValueError,"collide"):
            prepare(self.s,self.f,"U","P")
