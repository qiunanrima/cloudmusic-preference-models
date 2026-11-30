"""Select one noise step on October validation; compare on November discoveries."""
import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from benchmark_window_rerank import scorer
from cache_liked_windows import CACHE
from export_128k_comparison import DIRS, OUT, load, readrows
from msclap_audio import default_vector_cache, read_vectors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    suffix = "_full" if parser.parse_args().full else ""
    torch.set_num_threads(2)
    steps = [5, 15, 30, 50]
    compute = scorer("RelativeDiff", torch.device("cpu"))
    def score_steps(x):
        return np.stack([compute(x, timesteps=(t,)) for t in steps])
    pos = load(DIRS["conditional_diffusion"] / "split.json")["validation"]
    bg = load(DIRS["diffusion_background"] / "split.json")["background_validation"]
    paths, embeddings = read_vectors(default_vector_cache())
    index = {Path(p).name: i for i,p in enumerate(paths)}
    valid = score_steps(embeddings[[index[n] for n in pos+bg]])
    y_valid = np.arange(len(pos+bg)) < len(pos)
    aucs = [roc_auc_score(y_valid, v) for v in valid]
    selected = int(np.argmax(aucs))

    rows = readrows(OUT / f"outside_likes{suffix}_20261130.csv")
    names = [r["file"] for r in rows]
    assert set(names).isdisjoint(pos+bg)
    y = np.array([r["new_like"] == "True" for r in rows])
    windows = []
    for name, liked in zip(names, y):
        if liked:
            with np.load(CACHE / (name + ".npz")) as data:
                windows.append(data["windows"])
        else:
            windows.append(np.load(CACHE.parent / "outside_windows_20261130" / (name+".npy")))
    scores = score_steps(np.concatenate(windows)).reshape(len(steps), len(names), 15)
    baseline = scores.mean(axis=0)
    np.testing.assert_allclose(baseline.mean(axis=1), [float(r["mse_mean"]) for r in rows], atol=1e-5)
    report = ["# 用十月验证集选择扩散噪声步", "",
              f"冻结十月双模型，每步共享八次噪声。在十月验证集的 {len(pos)} 首收藏与 {len(bg)} 首未标记曲上，"
              "按归档中央窗 AUC 选择一个噪声步；同分取较小步。十一月分数在选定后才参与比较。",
              "", "| 噪声步 | 十月验证 AUC |", "|---:|---:|"]
    report += [f"| {t} | {a:.4f} |" for t,a in zip(steps, aucs)]
    report += ["", f"选中 t={steps[selected]}。十一月有 {y.sum()} 首新增收藏及 {(~y).sum()} 首对照。",
               "", "| 噪声步 | 中央窗 AUC | 十五窗均分 AUC | 前十命中（中央／均分） |", "|---|---:|---:|---:|"]
    for name, s in [("四步均分", baseline), (str(steps[selected]), scores[selected])]:
        a,b = s[:,7], s.mean(axis=1)
        hits = [y[np.lexsort((names,-v))[:10]].sum() for v in (a,b)]
        report.append(f"| {name} | {roc_auc_score(y,a):.4f} | {roc_auc_score(y,b):.4f} | {hits[0]}／{hits[1]} |")
    report += ["", "按两类歌曲分别配对重采样 5,000 次（种子 731），单步减四步的 AUC 差值及 95% 百分位区间如下。"]
    for mode, a, b in [("中央窗", scores[selected,:,7], baseline[:,7]),
                       ("十五窗均分", scores[selected].mean(axis=1), baseline.mean(axis=1))]:
        def credits(v):
            d = v[y, None] - v[~y]
            return (d > 0).astype(float) + .5*(d == 0)
        delta = credits(a) - credits(b)
        np.testing.assert_allclose(delta.mean(), roc_auc_score(y,a) - roc_auc_score(y,b), atol=1e-12)
        rng = np.random.default_rng(731)
        boot = []
        for _ in range(5000):
            positives = rng.integers(delta.shape[0], size=delta.shape[0])
            controls = rng.integers(delta.shape[1], size=delta.shape[1])
            boot.append(delta[positives].mean(axis=0)[controls].mean())
        lo,hi = np.quantile(boot,[.025,.975])
        report.append(f"- {mode} {delta.mean():+.4f}，区间 [{lo:+.4f}, {hi:+.4f}]。")
    filename = f"outside_timestep_selection{suffix}_20261130.npz"
    report += ["", "单步使用四步方案四分之一的去噪前向批次数。十月用历史中央窗缓存，十一月用重新提取的窗口；"
               "两期录音来源和任务也有差异。十一月的同一批案例先前已用于其他探索，本轮未按其结果挑选噪声步。",
               "", f"[逐步分数](outputs/{filename})"]
    np.savez_compressed(OUT / filename, steps=steps, selected=steps[selected],
                        valid_files=pos+bg, valid_scores=valid, valid_labels=y_valid, files=names, labels=y, scores=scores)
    (OUT.parent / f"TEST_20261130_OUTSIDE_TIMESTEP{suffix.upper()}.md").write_text("\n".join(report)+"\n",encoding="utf-8")
    print("\n".join(report))


if __name__ == "__main__":
    main()
