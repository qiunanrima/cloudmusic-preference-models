"""Audit selected-step and four-step diffusion on the original four queries."""
from pathlib import Path

import numpy as np
import torch

from benchmark_window_rerank import scorer
from cache_liked_windows import CACHE
from export_128k_comparison import OUT, ROOT, readrows
from msclap_audio import read_vectors


def main():
    torch.set_num_threads(2)
    compute = scorer("RelativeDiff", torch.device("cpu"))
    meta = {r["file"]: r for r in readrows(OUT / "four_song_all_models_128k.csv")}
    similarity = {r["song"]: float(r["archived_center_cosine"])
                  for r in readrows(OUT / "four_sampling_20261129.csv")}
    paths, x = read_vectors(OUT / "four_song_vectors_128k.npz")
    with np.load(OUT / "october_holdout_timestep_20261130.npz") as ref:
        names, four, single = ref["files"], ref["four"], ref["single"]
        selected = int(ref["selected"])
    a, b = compute(x), compute(x, timesteps=(selected,))
    report = ["# 四首指定歌曲的单步扩散复核", "",
              f"两个模型配置共享十月中央窗编码、种子 2026 及每步八次噪声。百分位使用各自的 {len(names)} 首十月留出中央窗分数，"
              "按文件名排除查询自身，以低于查询的比例加同分比例的一半计算。余弦来自此前归档的最近收藏近邻。", "",
              "| 文件 | 十月身份 | 最近邻余弦 | 四步百分位 | 单步百分位 |",
              "|---|---|---:|---:|---:|"]
    multi = []
    for path, first, second in zip(map(Path, paths), a, b):
        keep = names != path.name
        pct = [100*(np.mean(r[keep]<v)+.5*np.mean(r[keep]==v)) for r,v in ((four,first),(single,second))]
        report.append(f"| {path.name} | {meta[path.name]['density_favorite_split']} | {similarity[path.name]:.4f} | {pct[0]:.2f} | {pct[1]:.2f} |")
        cached = CACHE / (path.name + ".npz")
        if cached.exists() and (ROOT / path.name).is_file():
            with np.load(cached) as data:
                windows = data["windows"]
            f, s = compute(windows), compute(windows, timesteps=(selected,))
            multi.append(f"| {path.name} | {f[7]:+.5f} | {f.mean():+.5f} | {s[7]:+.5f} | {s.mean():+.5f} |")
    report += ["", "下表在同一次十五窗提取内部比较原始相对去噪分。", "",
               "| 文件 | 四步中央 | 四步均分 | 单步中央 | 单步均分 |", "|---|---:|---:|---:|---:|",
               *multi, "", "两首 MP4 使用历史中央窗向量，暂缺可复核的十五窗输入。四曲含训练曲和未标记曲，不能据此估计独立喜欢/不喜欢 AUC。"]
    doc = "\n".join(report)+"\n"
    (OUT.parent / "TEST_20261130_FOUR_TIMESTEP.md").write_text(doc, encoding="utf-8")
    print(doc)


if __name__ == "__main__":
    main()
