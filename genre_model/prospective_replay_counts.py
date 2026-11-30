"""Freeze November replay forecasts and evaluate a later verified count snapshot."""
import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from export_128k_comparison import DIRS, OUT, ROOT, load
from preference_knn import PreferenceModel

LOCK = OUT / "replay_forecasts_from_november.json"
METHODS = ("count", "recent_add", "count_per_day", "diffusion_peak")


def freeze(playlist):
    tmp = ROOT / "ncm-playback-dl/tmp"
    counts = load(tmp / "playcounts_20261129.json")
    cutoff = datetime.fromisoformat(counts["updatedAt"]).timestamp() * 1000
    signals = load(tmp / "signals_merged_20261129.json")
    assert playlist in {str(p["id"]) for p in signals["playlists"]}
    by_id = {str(s["id"]): s for s in signals["songs"]}
    model = PreferenceModel(DIRS["knn_preference"])
    rows = []
    with np.load(OUT / "archive_windows_20261130.npz") as data:
        for name, delta, windows in zip(data["files"], data["delta"], data["RelativeDiff"]):
            j = model.by_name[name]
            sid, = model.behavior[j]["signal_ids"]
            n = counts["counts"][sid]["playCount"]
            assert n == model.counts[j] + delta
            added = by_id.get(sid, {}).get("at", {}).get(playlist)
            if type(added) is int and 0 < added <= cutoff:
                age = max(1., (cutoff - added) / 86400000)
                rows.append([sid, n, -age, n / age, float(windows.max())])
    assert rows and len({r[0] for r in rows}) == len(rows)
    payload = json.dumps(dict(start=counts["updatedAt"], methods=METHODS, rows=sorted(rows)),
                         allow_nan=False, separators=(",", ":")).encode()
    if LOCK.exists():
        if LOCK.read_bytes() != payload:
            raise ValueError("Existing replay freeze differs")
    else:
        with LOCK.open("xb") as f:
            f.write(payload)
    print(len(rows), hashlib.sha256(payload).hexdigest())


def evaluate(snapshot, digest):
    raw = LOCK.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Frozen replay checksum mismatch")
    lock = json.loads(raw)
    later = load(snapshot)
    if datetime.fromisoformat(later["updatedAt"]) <= datetime.fromisoformat(lock["start"]):
        raise ValueError("Expected later count snapshot")
    valid, outcomes = [], []
    missing = decreased = 0
    for sid, start, *other in lock["rows"]:
        count = later["counts"].get(sid, {}).get("playCount")
        if count is None:
            missing += 1
        elif type(count) is not int or count < 0:
            raise ValueError("Invalid play count")
        elif count < start:
            decreased += 1
        else:
            valid.append([start, *other])
            outcomes.append(count - start)
    y = np.array(outcomes)
    print("usable, missing, decreased, positive", len(y), missing, decreased, (y > 0).sum())
    for i, method in enumerate(lock["methods"]):
        s = np.array([r[i] for r in valid])
        rho = spearmanr(y, s).statistic if len(np.unique(y)) > 1 and len(np.unique(s)) > 1 else None
        auc = roc_auc_score(y > 0, s) if len(np.unique(y > 0)) == 2 else None
        print(method, "Spearman", rho, "AUC", auc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    subs.add_parser("freeze").add_argument("playlist")
    ev = subs.add_parser("evaluate")
    ev.add_argument("snapshot", type=Path)
    ev.add_argument("digest")
    args = parser.parse_args()
    if args.command == "freeze":
        freeze(args.playlist)
    else:
        evaluate(args.snapshot, args.digest)
