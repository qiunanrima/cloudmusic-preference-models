"""Describe the short interval between the two published replay baselines."""
import hashlib
import json

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from export_128k_comparison import DIRS, OUT, ROOT
from preference_knn import PreferenceModel
from prospective_replay_counts import LOCK


def checked_json(path, digest):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Unexpected snapshot: {path.name}")
    return json.loads(raw.decode("utf-8-sig"))


def main():
    lock = checked_json(LOCK, "0824345d7a94b0aab7fa63f865fe64d74ff5ce2b1ee8c4db58c064d9c655bbf9")
    tmp = ROOT / "ncm-playback-dl/tmp"
    recent = checked_json(tmp / "replay_counts_20261201.json",
                          "2f1b6be09198e3edc8a6e8063136a7ab043b5e91f2423ea5f7a446c1f04ef1d2")
    october = json.loads((tmp / "playcounts.json").read_text(encoding="utf-8-sig"))
    ids = [r[0] for r in lock["rows"]]
    assert len(set(ids)) == len(ids) == 360 and set(ids) == set(recent["counts"])
    frozen = np.array([r[1:] for r in lock["rows"]])
    previous = frozen[:, 0] - np.array([october["counts"][sid]["playCount"] for sid in ids])
    model = PreferenceModel(DIRS["knn_preference"])
    with np.load(OUT / "archive_windows_20261130.npz") as data:
        archived = {}
        for name, delta in zip(data["files"], data["delta"]):
            sid, = model.behavior[model.by_name[name]]["signal_ids"]
            archived[sid] = delta
        np.testing.assert_array_equal(previous, [archived[sid] for sid in ids])
    y = np.array([recent["counts"][sid]["playCount"] for sid in ids]) - frozen[:, 0]
    assert (y >= 0).all()
    for method, s in zip([*lock["methods"], "previous increment"], [*frozen.T, previous]):
        cutoff = np.sort(s)[-50]
        high, tied = s > cutoff, s == cutoff
        slots = 50 - high.sum()
        hits = (y[high] > 0).sum() + slots * (y[tied] > 0).mean()
        print(method, "rho/AUC", spearmanr(y, s).statistic, roc_auc_score(y > 0, s),
              "expected hits@50", hits, "cutoff tie size/free slots", tied.sum(), slots)


if __name__ == "__main__":
    main()
