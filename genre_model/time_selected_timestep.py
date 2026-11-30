"""Time paired CPU scoring on the same cached November windows."""
from statistics import median
from time import perf_counter

import numpy as np
import torch

from benchmark_window_rerank import scorer
from cache_liked_windows import CACHE
from export_128k_comparison import OUT


def main():
    torch.set_num_threads(2)
    with np.load(OUT / "outside_timestep_selection_20261130.npz") as data:
        names, labels = data["files"], data["labels"]
        steps = tuple(data["steps"].tolist())
        step = int(data["selected"])
        reference = {steps: data["scores"].mean(axis=0), (step,): data["scores"][steps.index(step)]}
    windows = []
    for name, liked in zip(names, labels):
        if liked:
            with np.load(CACHE / (name + ".npz")) as data:
                windows.append(data["windows"])
        else:
            windows.append(np.load(CACHE.parent / "outside_windows_20261130" / (name + ".npy")))
    x = np.concatenate(windows)
    compute = scorer("RelativeDiff", torch.device("cpu"))
    durations = {key: [] for key in reference}
    for key in reference:
        compute(x, timesteps=key)
    for key in (steps, (step,), (step,), steps) * 2:
        start = perf_counter()
        scores = compute(x, timesteps=key).reshape(len(names), -1)
        order = np.lexsort((names, -scores.mean(axis=1)))
        durations[key].append(perf_counter() - start)
        np.testing.assert_allclose(scores, reference[key], atol=1e-6, rtol=0)
        np.testing.assert_array_equal(order, np.lexsort((names, -reference[key].mean(axis=1))))
    ratio = median(durations[steps]) / median(durations[(step,)])
    report = ["# 扩散噪声步的 CPU 评分耗时", "",
              f"同批 {len(names)} 首、{len(x)} 个已缓存窗口，PyTorch 两个 CPU 线程。两种配置各预热一次，"
              "按四步、单步、单步、四步的顺序重复两轮。计时从向量标准化到两支网络去噪、均分及排序完成。"
              "每次计时后检查全部逐窗分数（绝对容差 1e-6）及整榜顺序与归档一致。", "",
              "| 噪声步 | 四次实测（秒） | 中位数（秒） |", "|---|---|---:|"]
    for key, times in durations.items():
        report.append(f"| {', '.join(map(str,key))} | {', '.join(f'{t:.3f}' for t in times)} | {median(times):.3f} |")
    report += ["", f"两组中位数之比为 {ratio:.2f}，单步评分耗时减少 {1-1/ratio:.1%}。"
               "模型加载、转码和 MS-CLAP 编码在计时区间之外。全量音频特征提取在同机运行，结果仅代表本机此次并发负载。"]
    (OUT.parent / "TEST_20261130_TIMESTEP_CPU_TIMING.md").write_text("\n".join(report)+"\n",encoding="utf-8")
    print("\n".join(report))


if __name__ == "__main__":
    main()
