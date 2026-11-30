"""Retrospective case-control discovery test using October models and November new likes."""
import csv
import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from benchmark_window_rerank import scorer
from cache_liked_windows import CACHE
from export_128k_comparison import ROOT, OUT, DIRS, load, readrows
from msclap_audio import AudioEmbedder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Evaluate every eligible background control")
    parser.add_argument("--playlist-id", required=True, help="Favorite playlist ID in both local snapshots")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = ROOT/"ncm-playback-dl/tmp"
    old = {str(s["id"]) for s in load(tmp/"signals_final.json")["songs"] if args.playlist_id in s["at"]}
    added = [s for s in load(tmp/"signals_20261129.json")["songs"]
             if args.playlist_id in s["playlists"] and str(s["id"]) not in old]
    log = load(tmp/"fetch_20261129.json")["items"]
    archive = {r["file"]:r for r in readrows(DIRS["diffusion_background"]/"relative_ranking.csv")}
    positives = [Path(log[str(s["id"])]["path"]) for s in added
                 if log.get(str(s["id"]),{}).get("ok")]
    assert all(p.name not in archive for p in positives)
    liked = {Path(p).name for p in (tmp/"liked_files_verified_20261129.txt").read_text(encoding="utf-8").splitlines()}
    candidates = sorted(Path(r["audio_path"]) for r in readrows(
        DIRS["diffusion_background"]/"candidate_recommendations_heldout.csv")
                        if r["file"] not in liked and Path(r["audio_path"]).is_file())
    rng = np.random.default_rng(731)
    controls = candidates if args.full else [candidates[i] for i in rng.choice(len(candidates),60,replace=False)]
    paths = positives+controls
    print("new IDs, matched cases, control pool, sampled",len(added),len(positives),len(candidates),len(controls),flush=True)
    folder = CACHE.parent/"outside_windows_20261130"
    folder.mkdir(exist_ok=True)
    encoder = AudioEmbedder()
    vectors = []
    for p in paths:
        if p in positives:
            with np.load(CACHE/(p.name+".npz")) as d:
                vectors.append(d["windows"])
        else:
            cache = folder/(p.name+".npy")
            if not cache.exists():
                temp = cache.with_suffix(".tmp.npy")
                np.save(temp,encoder.embed_file(p,blocks=15))
                temp.replace(cache)
            vectors.append(np.load(cache))
        if args.full and len(vectors)%100==0:
            print("cached",len(vectors),"/",len(paths),flush=True)
    del encoder
    torch.set_num_threads(4)
    compute = scorer("RelativeDiff",torch.device("cuda"))
    y = np.arange(len(paths))<len(positives)
    pred = {}
    for label,absolute in [("mse",False),("mae",True)]:
        scores = compute(np.concatenate(vectors),absolute=absolute).reshape(-1,15)
        for mode,v in [("center",scores[:,7]),("mean",scores.mean(axis=1))]:
            key = label+"_"+mode
            pred[key] = v
            print(key,"auc",roc_auc_score(y,v),"new likes in top10",sum(y[np.argsort(-v)[:10]]))
    filename = "outside_likes_full_20261130.csv" if args.full else "outside_likes_20261130.csv"
    with (OUT/filename).open("w",encoding="utf-8-sig",newline="") as f:
        w = csv.writer(f)
        w.writerow(["file","new_like",*pred])
        w.writerows(zip([p.name for p in paths],y,*pred.values()))
    if args.full:
        assert len(set(paths))==len(paths) and all(np.isfinite(v).all() for v in pred.values())
        report = ["# 歌单外新增收藏全候选测试 · 2026-11-30", "",
                  f"冻结十月相对扩散模型，{len(positives)} 首十一月新增收藏与 {len(controls)} 首可用背景留出歌曲共同排序。中央窗取同次十五窗的第八窗，使用相同噪声和模型。主对照为平方误差，绝对误差作为附加方案。", "",
                  "| 打分 | AUC | 前10命中 | 前50命中 | 前100命中 | 新收藏中位名次 |",
                  "|---|---:|---:|---:|---:|---:|"]
        ranks = {}
        for key,v in pred.items():
            # Break score ties by filename, independent of the case/control label.
            order = np.lexsort(([p.name for p in paths],-v))
            ranks[key] = np.argsort(order)+1
            hits = [int(y[order[:k]].sum()) for k in (10,50,100)]
            report.append(f"| {key} | {roc_auc_score(y,v):.4f} | {hits[0]} | {hits[1]} | {hits[2]} | {np.median(ranks[key][y]):.0f} |")
        report += ["", "| 新增收藏 | 中央窗名次 | 十五窗名次（MSE） |","|---|---:|---:|"]
        for i in np.flatnonzero(y):
            report.append(f"| {paths[i].name} | {ranks['mse_center'][i]} | {ranks['mse_mean'][i]} |")
        report += ["", "候选以可定位的下载日志和文件名为准。16 个新增 ID 中 1 个缺同版音频。未收藏歌曲缺乏明确负反馈，15 首新增案例来自同一月份；此处是事后冷启动回放。只扩大了对照池，独立正例数没有增加。", "",
                   "复跑命令为 python evaluate_outside_likes.py --playlist-id <ID> --full。逐曲原始分数位于 outputs/"+filename+"。"]
        (OUT.parent/"TEST_20261130_OUTSIDE_FULL.md").write_text("\n".join(report)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
