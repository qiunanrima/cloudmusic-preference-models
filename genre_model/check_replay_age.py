"""Compare history, favorite-list age and diffusion on the same verified recordings."""
import argparse
from datetime import datetime

import numpy as np
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score

from export_128k_comparison import DIRS, OUT, ROOT, load
from preference_knn import PreferenceModel
from preference_data import artists


def compare_increment(plays, age, extra, y, groups, label):
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    history = np.column_stack((np.log1p(plays), np.log(age)))
    features = (history, np.column_stack((history, extra)))
    predicted = np.full((len(y), 2), np.nan)
    for train, test in GroupKFold(5).split(history, groups=groups):
        assert set(groups[train]).isdisjoint(groups[test])
        for j, x in enumerate(features):
            model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
            model.fit(x[train], np.log1p(y[train]))
            predicted[test, j] = model.predict(x[test])
    assert np.isfinite(predicted).all()
    for key, values in zip(("behavior", label), predicted.T):
        print(key, "rho/AUC/log MAE", spearmanr(y, values).statistic,
              roc_auc_score(y > 0, values), np.abs(np.log1p(y) - values).mean())
    blocks = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    cols = np.column_stack((y, predicted))
    rng = np.random.default_rng(731)
    boot = []
    for _ in range(2000):
        ids = np.concatenate([blocks[j] for j in rng.integers(len(blocks), size=len(blocks))])
        corr = np.corrcoef(rankdata(cols[ids], axis=0).T)[0]
        boot.append(corr[2] - corr[1])
    print("conditional on OOF predictions, delta rho interval", np.quantile(boot, [.025, .975]))


def within_group_order(y, groups, methods, credits=None):
    totals, pairs = [], []
    for group in np.unique(groups):
        ids = np.flatnonzero(groups == group)
        a, b = np.triu_indices(len(ids), 1)
        a, b = ids[a], ids[b]
        keep = y[a] != y[b]
        if credits is not None:
            keep &= np.array([bool(credits[i] & credits[j]) for i, j in zip(a, b)], dtype=bool)
        a, b = a[keep], b[keep]
        if len(a):
            direction = np.sign(y[a] - y[b])
            totals.append([np.sum((1 + direction * np.sign(v[a] - v[b])) / 2)
                           for _, v in methods])
            pairs.append(len(a))
    rates = np.array(totals) / np.array(pairs)[:, None]
    print("informative groups, pairs, largest group pairs", len(pairs), sum(pairs), max(pairs))
    print("methods", [name for name, _ in methods], "pair weighted", np.average(rates, axis=0, weights=pairs),
          "group weighted", rates.mean(axis=0))
    rng = np.random.default_rng(731)
    draws = rng.integers(len(rates), size=(2000, len(rates)))
    differences = rates[:, 2:3] - rates[:, :2]
    print("equal group rate-minus-count/recency intervals",
          np.quantile(differences[draws].mean(axis=1), [.025, .975], axis=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("playlist_id", help="Verified ID of the account owner's favorites playlist")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--first-listen", action="store_true", help="Compare both recorded time origins")
    modes.add_argument("--audio-increment", action="store_true", help="Compare grouped out-of-fold replay regressions")
    modes.add_argument("--weekly-membership", action="store_true", help="Compare October weekly leaderboard coverage")
    modes.add_argument("--other-recordings", action="store_true", help="Repeat history-only baselines on other verified IDs")
    parser.add_argument("--within-groups", action="store_true", help="Also measure pair ordering within artist groups for the fixed baselines")
    args = parser.parse_args()
    liked_id = args.playlist_id
    with np.load(OUT / "archive_windows_20261130.npz") as d:
        files, outcome, groups, diffusion = (d[k] for k in ("files", "delta", "groups", "RelativeDiff"))
    tmp = ROOT / "ncm-playback-dl/tmp"
    signals, counts = load(tmp / "signals_final.json"), load(tmp / "playcounts.json")
    cutoff = datetime.fromisoformat(counts["updatedAt"]).timestamp() * 1000
    assert liked_id in {str(p["id"]) for p in signals["playlists"]}
    by_id = {str(s["id"]): s for s in signals["songs"]}
    model = PreferenceModel(DIRS["knn_preference"])
    if args.other_recordings:
        used = {model.behavior[model.by_name[f]]["signal_ids"][0] for f in files}
        with np.load(OUT / "replay_delta_20261129.npz") as d:
            all_files = d["files"]
            ids = np.array([model.behavior[model.by_name[f]]["signal_ids"][0] for f in all_files])
            unique, freq = np.unique(ids, return_counts=True)
            keep = ~np.isin(ids, list(used)) & np.isin(ids, unique[freq == 1])
            files, outcome, groups = (d[k][keep] for k in ("files", "delta", "groups"))
            print("archive size, overlapping ID rows, ambiguous extra rows", len(ids),
                  np.isin(ids, list(used)).sum(), (~np.isin(ids, list(used)) & ~keep).sum())
    selected, plays, age, first_before = [], [], [], []
    listen_age, day_gap, earlier = [], [], []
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
        valid = isinstance(first, int) and 0 < first <= cutoff
        earlier.append(valid and first < added)
        listen_age.append(max(1., (cutoff - first) / 86400000) if valid else np.nan)
        # Compare local calendar dates in the playlist's UTC+8 zone.
        day_gap.append((added + 28800000) // 86400000 - (first + 28800000) // 86400000
                       if valid else np.nan)
        if isinstance(first, int) and 0 < first <= cutoff:
            first_before.append(first < added)
    y, g = outcome[selected], groups[selected]
    age, plays = np.array(age), np.array(plays)
    if args.weekly_membership:
        raw = load(tmp / "signals_all.json")
        assert datetime.fromisoformat(raw["generatedAt"].replace("Z", "+00:00")).timestamp() * 1000 <= cutoff
        records = {str(s["id"]): s for s in raw["songs"]}
        weeks = [records[model.behavior[model.by_name[files[i]]]["signal_ids"][0]] for i in selected]
        assert all(isinstance(s["inTopWeek"], bool) for s in weeks)
        listed = np.array([s["inTopWeek"] for s in weeks])
        counts_in_list = [s["weekPlayCount"] for s in weeks if s["inTopWeek"]]
        print("listed counts", np.unique(counts_in_list, return_counts=True))
        for mask in (listed, ~listed):
            print("songs, groups, replayed, total increments", mask.sum(), len(np.unique(g[mask])),
                  (y[mask] > 0).sum(), y[mask].sum())
        compare_increment(plays, age, listed, y, g, "behavior+week membership")
        return
    if args.audio_increment:
        compare_increment(plays, age, diffusion[selected].max(axis=1), y, g, "behavior+peak")
        return
    rate = plays / age
    if args.first_listen:
        listen_age, day_gap = np.array(listen_age), np.array(day_gap)
        known = np.isfinite(listen_age)
        for key, mask in (("all matched", known), ("earlier timestamp", np.array(earlier)),
                          ("earlier calendar date", day_gap > 0), ("same calendar date", day_gap == 0),
                          ("later calendar date", day_gap < 0)):
            if mask.sum() < 2 or len(np.unique(y[mask])) < 2:
                print(key, mask.sum(), "insufficient outcomes")
                continue
            columns = [rate[mask], plays[mask] / listen_age[mask]]
            print(key, mask.sum(), "rho", [spearmanr(y[mask], v).statistic for v in columns],
                  "AUC", [roc_auc_score(y[mask] > 0, v) for v in columns]
                  if len(np.unique(y[mask] > 0)) == 2 else "undefined")
        cols = np.column_stack((y[known], rate[known], plays[known] / listen_age[known]))
        blocks = [np.flatnonzero(g[known] == group) for group in np.unique(g[known])]
        rng = np.random.default_rng(731)
        boot = []
        for _ in range(2000):
            idx = np.concatenate([blocks[j] for j in rng.integers(len(blocks), size=len(blocks))])
            corr = np.corrcoef(rankdata(cols[idx], axis=0).T)[0]
            boot.append(corr[2] - corr[1])
        print("first minus add rho interval", np.quantile(boot, [.025, .975]))
        return
    print("included/total, replayed, groups, first listen before add / known", len(y), len(files),
          (y > 0).sum(), len(np.unique(g)), sum(first_before), len(first_before))
    methods = [("count", plays), ("recent add", -age), ("count per day", rate)]
    if not args.other_recordings:
        methods.append(("diffusion peak", diffusion[selected].max(axis=1)))
    if args.within_groups:
        within_group_order(y, g, methods)
        credits = [artists(model.rows[model.by_name[files[i]]].get("歌手")) for i in selected]
        print("direct shared credit only, missing credits", sum(not c for c in credits))
        within_group_order(y, g, methods, credits)
    for key, v in methods:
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
