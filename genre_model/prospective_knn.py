"""Freeze October KNN beside the original four-step center score."""
import argparse
import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from check_frozen_knn_outside import paired_inputs
from prospective_audio_phase import CUTOFF, SOURCE
from prospective_outside import OUT, LOCK, evaluate
from supplement import extend


DEST = OUT / "prospective_knn_20261201.json"


def freeze():
    source = LOCK.read_bytes()
    assert hashlib.sha256(source).hexdigest() == SOURCE
    original = json.loads(source)
    names, labels, diffusion, scores, *_ = paired_inputs()
    selected = ~labels
    order = np.argsort(names[selected])
    pool = names[selected][order]
    np.testing.assert_array_equal(pool, [r[0] for r in original["songs"]])
    np.testing.assert_array_equal(diffusion[selected][order], [r[1] for r in original["songs"]])
    data = extend(original, dict(zip(pool.tolist(), scores[selected][order].tolist())))
    data["cutoff_ms"] = CUTOFF
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    if DEST.exists():
        assert DEST.read_bytes() == payload
    else:
        now = datetime.now(timezone(timedelta(hours=8)))
        if now.timestamp() * 1000 >= CUTOFF:
            raise ValueError("Supplementary publication cutoff reached")
        with DEST.open("xb") as stream:
            stream.write(payload)
        print("created", now.isoformat(timespec="seconds"))
    print("SHA256", hashlib.sha256(payload).hexdigest(), "candidates", len(pool))
    orders = [np.lexsort((pool, -values[selected][order])) for values in (diffusion, scores)]
    for k in (10, 50, 100):
        print("overlap", k, len(set(orders[0][:k]) & set(orders[1][:k])))


def replay(snapshot, digest, added_times, snapshot_ms, lock=DEST):
    endpoint = datetime.fromisoformat("2026-12-31T00:00:00+08:00")
    if snapshot_ms < int(endpoint.timestamp()*1000):
        raise ValueError("Snapshot precedes planned endpoint")
    hits = evaluate(snapshot, digest, added_times, snapshot_ms, lock=lock, cutoff=CUTOFF)
    diff, knn = hits["four_center"], hits["october_knn"]
    print("shared / diffusion-only / KNN-only hits@50", len(diff & knn), len(diff-knn), len(knn-diff))
    print("diffusion minus KNN hits@50", len(diff)-len(knn))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("freeze")
    ev = commands.add_parser("evaluate")
    ev.add_argument("snapshot", type=Path)
    ev.add_argument("digest")
    ev.add_argument("added_times", type=Path)
    ev.add_argument("snapshot_ms", type=int)
    args = parser.parse_args()
    if args.command == "freeze":
        freeze()
    else:
        replay(args.snapshot, args.digest, args.added_times, args.snapshot_ms)
