"""Compare diffusion rankings before and after collapsing byte-identical audio."""
import argparse
from collections import defaultdict
from hashlib import file_digest
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from export_128k_comparison import DIRS, OUT, ROOT, load, readrows


def audit(rows, paths):
    names = np.array([r["file"] for r in rows])
    assert len(set(names)) == len(names)
    y = np.array([r["new_like"] == "True" for r in rows])
    scores = {key: np.array([float(r[key]) for r in rows])
              for key in ("mse_center", "mse_mean", "mae_center", "mae_mean")}
    sizes = defaultdict(list)
    for i, name in enumerate(names):
        sizes[paths[name].stat().st_size].append(i)
    keep = np.ones(len(rows), dtype=bool)
    for indices in sizes.values():
        if len(indices) < 2:
            continue
        hashes = defaultdict(list)
        for i in indices:
            with paths[names[i]].open("rb") as stream:
                hashes[file_digest(stream, "sha256").digest()].append(i)
        for group in hashes.values():
            if len(group) > 1:
                if len(set(y[group])) > 1:
                    raise ValueError("Conflicting labels for identical audio")
                ordered = sorted(group, key=lambda i: names[i])
                keep[ordered[1:]] = False
    report = ["# 歌单外扩散排名按音频内容去重", "",
              f"原候选 {len(y)} 首，按完整文件 SHA-256 去重后 {keep.sum()} 首；"
              f"新增收藏由 {y.sum()} 首变为 {y[keep].sum()} 首。文件大小不同直接判异，同内容取文件名排序第一项。", "",
              "| 评分 | 候选口径 | AUC | 前10命中 | 前50命中 | 前100命中 |",
              "|---|---|---:|---:|---:|---:|"]
    for key, v in scores.items():
        for label, mask in [("原始", np.ones_like(keep)), ("去重", keep)]:
            ordered = np.lexsort((names[mask], -v[mask]))
            hit = y[mask][ordered]
            metrics = [str(hit[:k].sum()) if len(hit) >= k else "—" for k in (10,50,100)]
            report.append(f"| {key} | {label} | {roc_auc_score(y[mask],v[mask]):.6f} | " +
                          " | ".join(metrics) + " |")
    report += ["", "只折叠逐字节相同的文件；同一录音的不同编码可能仍保留。候选不足指定名次数时以横线表示。"]
    return "\n".join(report)+"\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    suffix = "_full" if parser.parse_args().full else ""
    rows = readrows(OUT / f"outside_likes{suffix}_20261130.csv")
    paths = {r["file"]: Path(r["audio_path"]) for r in readrows(
        DIRS["diffusion_background"] / "candidate_recommendations_heldout.csv")}
    for r in load(ROOT / "ncm-playback-dl/tmp/fetch_20261129.json")["items"].values():
        if r.get("ok"):
            p = Path(r["path"])
            paths.setdefault(p.name, p)
    report = audit(rows, paths)
    (OUT.parent / f"TEST_20261130_OUTSIDE_DEDUP{suffix.upper()}.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
