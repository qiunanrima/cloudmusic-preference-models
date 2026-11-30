"""Fit October-to-November replay ranks and score the following short interval."""
import argparse
from datetime import datetime

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from check_short_replay import checked_json
from prospective_replay_counts import LOCK, ROOT, load


def replay_data(playlist):
    tmp = ROOT / "ncm-playback-dl/tmp"
    old = load(tmp / "playcounts.json")
    cutoff = datetime.fromisoformat(old["updatedAt"]).timestamp() * 1000
    additions = {str(s["id"]): s.get("at", {}).get(playlist)
                 for s in load(tmp / "signals_final.json")["songs"]}
    lock = checked_json(LOCK, "0824345d7a94b0aab7fa63f865fe64d74ff5ce2b1ee8c4db58c064d9c655bbf9")
    later = checked_json(tmp / "replay_counts_20261201.json",
                         "2f1b6be09198e3edc8a6e8063136a7ab043b5e91f2423ea5f7a446c1f04ef1d2")
    ids = [r[0] for r in lock["rows"]]
    assert len(set(ids)) == len(ids) == 360 and set(ids) == set(later["counts"])
    assert all(type(additions[i]) is int and 0 < additions[i] <= cutoff for i in ids)
    age = np.maximum(1., [(cutoff - additions[i]) / 86400000 for i in ids])
    count = np.array([old["counts"][i]["playCount"] for i in ids])
    nov, neg_age, rate, peak = np.array([r[1:] for r in lock["rows"]]).T
    prev = nov - count
    y = np.array([later["counts"][i]["playCount"] for i in ids]) - nov
    assert (prev >= 0).all() and (y >= 0).all()
    train = np.column_stack([np.log1p(count), np.log(age), peak])
    test = np.column_stack([np.log1p(nov), np.log(-neg_age), peak])
    return ids, train, test, prev, y, rate


def main(playlist):
    _, train, test, prev, y, rate = replay_data(playlist)
    scores = {"rate": rate}
    for n in (2, 3):
        model = make_pipeline(StandardScaler(), Ridge(alpha=1))
        model.fit(train[:, :n], np.log1p(prev))
        scores[f"ridge-{n}"] = model.predict(test[:, :n])
    print("songs / replayed / plays", len(y), (y > 0).sum(), y.sum())
    for name, s in scores.items():
        cut = np.sort(s)[-50]
        above, tied = s > cut, s == cut
        hits = (y[above] > 0).sum() + (50 - above.sum()) * (y[tied] > 0).mean()
        print(name, spearmanr(y, s).statistic, roc_auc_score(y > 0, s), hits)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("playlist")
    main(parser.parse_args().playlist)
