"""Freeze filename-level discovery scores and evaluate a later verified playlist."""
import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from export_128k_comparison import OUT, ROOT, readrows
from snapshot_identity import verified_basenames


BASE = ROOT / "ncm-playback-dl/tmp/liked_files_verified_20261129.txt"
LOCK = OUT / "prospective_outside_20261130.json"
METHODS = ("four_center", "single_center", "ar_weighted")
# Publication of the frozen fingerprint (commit 547b820).
FREEZE_MS = int(datetime.fromisoformat("2026-11-30T19:48:03+08:00").timestamp() * 1000)


def liked(path):
    return verified_basenames(path.read_text(encoding="utf-8-sig").splitlines())


def freeze():
    rows = readrows(OUT / "outside_likes_full_20261130.csv")
    names = np.array([r["file"] for r in rows])
    cases = np.array([r["new_like"] == "True" for r in rows])
    baseline = liked(BASE)
    assert len(set(names)) == len(names) and baseline.isdisjoint(names[~cases])
    with np.load(OUT / "outside_timestep_selection_full_20261130.npz") as t, np.load(
            OUT / "outside_ar_diffusion_full_20261130.npz") as ar:
        for data, key in ((t, "labels"), (ar, "new_like")):
            np.testing.assert_array_equal(data["files"], names)
            np.testing.assert_array_equal(data[key], cases)
        assert int(t["selected"]) == 15
        single = t["scores"][t["steps"].tolist().index(15), :, 7]
        weighted = (ar["weights"] * ar["ar"]).sum(axis=1)
    songs = sorted([[r["file"], float(r["mse_center"]), float(single[i]), float(weighted[i])]
                    for i,r in enumerate(rows) if not cases[i]])
    data = {"baseline":sorted(baseline), "methods":METHODS, "songs":songs}
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    if LOCK.exists():
        if LOCK.read_bytes() != payload:
            raise ValueError("Existing frozen scores differ")
    else:
        with LOCK.open("xb") as stream:
            stream.write(payload)
    print(len(songs), "candidates;", len(baseline), "baseline filenames;", hashlib.sha256(payload).hexdigest())


def evaluate(snapshot, expected, added_times=None, snapshot_ms=None, *, lock=None, cutoff=FREEZE_MS):
    if snapshot_ms is not None:
        if added_times is None:
            raise ValueError("Snapshot time requires addition timestamps")
        if type(snapshot_ms) is not int or not cutoff < snapshot_ms < 10**13:
            raise ValueError("Snapshot time must follow publication and use epoch milliseconds")
    payload = (LOCK if lock is None else lock).read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError("Frozen scores disagree with published checksum")
    data = json.loads(payload)
    additions = liked(snapshot) - set(data["baseline"])
    excluded = set()
    if added_times is not None:
        times = json.loads(added_times.read_text(encoding="utf-8-sig"))
        if not isinstance(times, dict):
            raise ValueError("Expected filename to playlist addition timestamp (epoch ms) mapping")
        before, unknown = set(), set()
        for name in additions:
            stamp = times.get(name)
            if stamp is None:
                unknown.add(name)
            elif type(stamp) is not int or not 10**12 <= stamp < 10**13:
                raise ValueError(f"Expected epoch milliseconds for {name!r}")
            elif snapshot_ms is not None and stamp > snapshot_ms:
                raise ValueError(f"Addition timestamp after snapshot for {name!r}")
            elif stamp <= cutoff:
                before.add(name)
        excluded = before | unknown
        additions -= excluded
        print(f"At/before publication: {len(before)}, unknown time: {len(unknown)}")
    names = np.array([r[0] for r in data["songs"]])
    y = np.array([n in additions for n in names])
    eligible = np.array([n not in excluded for n in names])
    print(f"Verified new filenames: {len(additions)}, in frozen candidates: {y.sum()}, outside: {len(additions)-y.sum()}")
    top50_hits = {}
    for j,method in enumerate(data["methods"], 1):
        v = np.array([r[j] for r in data["songs"]])
        order = np.lexsort((names, -v))
        top50_hits[method] = additions.intersection(names[order[:50]])
        auc = f"{roc_auc_score(y[eligible],v[eligible]):.4f}" if y[eligible].any() and (~y[eligible]).any() else "undefined"
        print(method, "AUC", auc, "hits@10/50/100", [int(y[order[:k]].sum()) for k in (10,50,100)])
    single, four = top50_hits["single_center"], top50_hits["four_center"]
    print(f"Diffusion hits@50 shared: {len(single & four)}, single-only: {len(single - four)}, "
          f"four-only: {len(four - single)}, single minus four: {len(single) - len(four):+d}")
    return top50_hits


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("freeze")
    compare = commands.add_parser("evaluate")
    compare.add_argument("snapshot", type=Path)
    compare.add_argument("expected_sha256")
    compare.add_argument("--added-times", type=Path, help="Verified filename to playlist addition time (epoch ms) JSON; omit only for a manually screened snapshot")
    compare.add_argument("--snapshot-ms", type=int, help="Actual snapshot capture time (inclusive epoch ms), used with --added-times")
    args = parser.parse_args()
    if args.command == "freeze":
        freeze()
    else:
        evaluate(args.snapshot, args.expected_sha256, args.added_times, args.snapshot_ms)
