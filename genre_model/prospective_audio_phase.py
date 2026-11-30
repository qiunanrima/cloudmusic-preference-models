"""Freeze an additional paired three-window comparison on the original discovery pool."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path

import numpy as np

from check_discovery_window_cohesion import outside_windows
from prospective_outside import LOCK, OUT, evaluate


SOURCE = "b1f854e5bd42c75c52f3e2bed84ea1f83d7659c5b0c45d19312168d884dc392d"
DEST = OUT / "prospective_phase_20261201.json"
CUTOFF = int(datetime.fromisoformat("2026-12-02T00:00:00+08:00").timestamp()*1000)


def freeze():
    raw = LOCK.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == SOURCE
    original = json.loads(raw)
    with np.load(OUT / "outside_ar_diffusion_full_20261130.npz") as d:
        names, labels, scores = d["files"], d["new_like"], d["diffusion"]
    names, scores = names[~labels], scores[~labels]
    index = np.argsort(names)
    names, scores = names[index], scores[index]
    np.testing.assert_array_equal(names, [r[0] for r in original["songs"]])
    for row, x, s in zip(original["songs"], outside_windows(names, np.zeros(len(names), bool)), scores, strict=True):
        thirds = x.astype(np.float64).reshape(3, 5, -1)
        phase = (thirds @ thirds.transpose(0, 2, 1)).mean(axis=1).sum(axis=0).argmax()
        row.extend([float(s[2::5].mean()), float(s[phase::5].mean())])
    original["methods"].extend(["fixed_three", "audio_phase_three"])
    original["cutoff_ms"] = CUTOFF
    payload = json.dumps(original, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    if DEST.exists():
        if DEST.read_bytes() != payload:
            raise ValueError("Existing supplementary freeze differs")
    else:
        with DEST.open("xb") as f:
            f.write(payload)
    print(len(names), hashlib.sha256(payload).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("freeze")
    ev = sub.add_parser("evaluate")
    ev.add_argument("snapshot", type=Path)
    ev.add_argument("digest")
    ev.add_argument("added_times", type=Path)
    ev.add_argument("snapshot_ms", type=int)
    args = parser.parse_args()
    if args.command == "freeze":
        freeze()
    else:
        hits = evaluate(args.snapshot, args.digest, args.added_times, args.snapshot_ms, lock=DEST, cutoff=CUTOFF)
        audio, fixed = hits["audio_phase_three"], hits["fixed_three"]
        print("shared / audio-only / fixed-only hits@50", len(audio & fixed), len(audio - fixed), len(fixed - audio))
        print("audio-selected minus fixed hits@50", len(audio) - len(fixed))
