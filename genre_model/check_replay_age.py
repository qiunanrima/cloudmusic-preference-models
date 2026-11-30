"""Compare history, favorite-list age and diffusion on the same verified recordings."""
import argparse
from datetime import datetime

import numpy as np
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score

from export_128k_comparison import DIRS, OUT, ROOT, load
from preference_knn import PreferenceModel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("playlist_id", help="Verified ID of the account owner's favorites playlist")
    liked_id = parser.parse_args().playlist_id
    with np.load(OUT / "archive_windows_20261130.npz") as d:
        files, outcome, groups, diffusion = (d[k] for k in ("files", "delta", "groups", "RelativeDiff"))
    tmp = ROOT / "ncm-playback-dl/tmp"
    signals, counts = load(tmp / "signals_final.json"), load(tmp / "playcounts.json")
    cutoff = datetime.fromisoformat(counts["updatedAt"]).timestamp() * 1000
    assert liked_id in {str(p["id"]) for p in signals["playlists"]}
    by_id = {str(s["id"]): s for s in signals["songs"]}
    model = PreferenceModel(DIRS["knn_preference"])
    selected, plays, age, first_before = [], [], [], []
    for i, name in enumerate(files):
        j = model.by_name[name]
        sid, = model.behavior[j]["signal_ids"]
        record = counts["counts"][sid]
        assert record["playCount"] == model.counts[j]
        added = by_id[sid]["at"].get(liked_id)
        if not isinstance(added, int) or not 0 < added <= cutoff:
            continue
        selected.append(i)
        plays.append(record["playCount"])
        age.append(max(1., (cutoff - added) / 86400000))
        first = record.get("firstListenAt")
        if isinstance(first, int) and 0 < first <= cutoff:
            first_before.append(first < added)
    y, g = outcome[selected], groups[selected]
    age, plays = np.array(age), np.array(plays)
    rate = plays / age
    print("included/total, replayed, groups, first listen before add / known", len(y), len(files),
          (y > 0).sum(), len(np.unique(g)), sum(first_before), len(first_before))
    for key, v in (("count", plays), ("recent add", -age), ("count per day", rate),
                   ("diffusion peak", diffusion[selected].max(axis=1))):
        print(key, "rho, AUC", spearmanr(y, v).statistic, roc_auc_score(y > 0, v))
    cols = np.column_stack((y, plays, -age, rate))
    blocks = [np.flatnonzero(g == group) for group in np.unique(g)]
    rng = np.random.default_rng(731)
    boot = []
    for _ in range(2000):
        idx = np.concatenate([blocks[j] for j in rng.integers(len(blocks), size=len(blocks))])
        corr = np.corrcoef(rankdata(cols[idx], axis=0).T)[0]
        boot.append([corr[3] - corr[1], corr[3] - corr[2]])
    print("rate minus count/recency rho intervals", np.quantile(boot, [.025, .975], axis=0))


if __name__ == "__main__":
    main()
