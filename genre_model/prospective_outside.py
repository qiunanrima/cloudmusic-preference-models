"""Freeze filename-level discovery scores and evaluate a later verified playlist."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from export_128k_comparison import OUT, ROOT, readrows


BASE = ROOT / "ncm-playback-dl/tmp/liked_files_verified_20261129.txt"
LOCK = OUT / "prospective_outside_20261130.json"
METHODS = ("four_center", "single_center", "ar_weighted")


def liked(path):
    return {Path(s.strip()).name for s in path.read_text(encoding="utf-8-sig").splitlines() if s.strip()}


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


def evaluate(snapshot, expected):
    payload = LOCK.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError("Frozen scores disagree with published checksum")
    data = json.loads(payload)
    additions = liked(snapshot) - set(data["baseline"])
    names = np.array([r[0] for r in data["songs"]])
    y = np.array([n in additions for n in names])
    print(f"Verified new filenames: {len(additions)}, in frozen candidates: {y.sum()}, outside: {len(additions)-y.sum()}")
    for j,method in enumerate(data["methods"], 1):
        v = np.array([r[j] for r in data["songs"]])
        order = np.lexsort((names, -v))
        auc = f"{roc_auc_score(y,v):.4f}" if y.any() and (~y).any() else "undefined"
        print(method, "AUC", auc, "hits@10/50/100", [int(y[order[:k]].sum()) for k in (10,50,100)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("freeze")
    compare = commands.add_parser("evaluate")
    compare.add_argument("snapshot", type=Path)
    compare.add_argument("expected_sha256")
    args = parser.parse_args()
    if args.command == "freeze":
        freeze()
    else:
        evaluate(args.snapshot, args.expected_sha256)
