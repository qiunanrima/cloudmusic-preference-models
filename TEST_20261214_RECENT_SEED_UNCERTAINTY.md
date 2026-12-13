# 近期种子排序：独立敏感性复核（2026-12-14）

这是冻结输入上的探索性中期诊断。仅使用 12 月 1→3 日增长的 37 首作种子，仅评估同期持平的 323 首在 3→14 日是否增长。持平不代表不喜欢，歌单外歌曲未标记。本次没有调参、改冻结输入或修改原审计脚本。

## 复核定义

沿用 `genre_model/audit_replay_audio_rank_20261214.py` 的四份输入、SHA-256 校验、完整时间及计数检查；按全部 360 首冻结 `recent_add` 的线性四分位切点、右闭区间分带，同分不拆分。

模型固定为 `F:/CloudMusic/models_archive/knn_preference/20261030_128k_liked_files_v1/`。只按 `songs.json` 中 `behavior.signal_ids` 单一 ID 唯一映射到 `model.npz` 同行 `vectors` 和 `recording_groups`，不使用歌名或其他猜测。向量转 float64 后单位化，全部 360 首必须覆盖，否则停止。

对每个候选，先排除其相同 recording_group 的所有歌曲：A 为剩余种子的平均余弦；B 为 A 减去剩余冻结歌曲的平均余弦，背景包含种子；C 为冻结 `count_per_day`；D 为 B、C 在固定 323 候选中各自升序平均秩的等权和（和或均值不改变排序）。AUC 对同分计 0.5。前 50 按分数降序、字符串 ID 升序；增量为入选歌曲 3→14 日播放次数差之和。

固定 37 首种子、323 候选分数和 D 的原始秩；按候选 recording_group 的原始值升序排列组，`numpy.random.default_rng(20261214)` 每次有放回抽取同样数量的组，重复组的所有候选均重复保留，共 5000 次。同一抽样同时计算四法全局 AUC。样本缺任一结局类别则该次无效。对有效的 B−A、B−C、D−C 差值取线性插值的 2.5% 和 97.5% 分位数，不在重抽样中重排 D 或重新拟合分数。

## 匿名汇总结果

覆盖 360/360（100%），唯一 ID 对应唯一模型行。种子 37 首，候选 323 首，其中 3→14 日增长 178 首、持平 145 首，全局增长×持平配对数 25,810。全部冻结歌曲共 358 个录音组；候选共 321 个录音组，每组 1–2 首。排除候选同录音组后，每个候选均保留 37 首种子，背景为 358–359 首。

| 方法 | 全局 AUC | 带内配对数加权 AUC | 前50增长命中 | 前50增量 |
| --- | ---: | ---: | ---: | ---: |
| A：种子平均余弦 | 0.457148392 | 0.448508634 | 23 | 35 |
| B：背景校正 | 0.568655560 | 0.568445840 | 30 | 43 |
| C：冻结日均次数 | 0.537427354 | 0.526530612 | 29 | 48 |
| D：B、C 等权秩和 | 0.576501356 | 0.569387755 | 31 | 41 |

独立点估计四舍五入至六位为 D 0.576501、C 0.537427、B 0.568656、A 0.457148，与指定核对值全部一致。

四带按 recent_add 从低到高；全部 360 首每带均为 90 首。下表仅统计固定 323 候选，带内增长×持平配对数总计 6,370，加权 AUC 为各带 AUC 按该配对数加权。

| 分带 | 候选 | 增长 | 持平 | 配对数 | A AUC | B AUC | C AUC | D AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 80 | 41 | 39 | 1599 | 0.342089 | 0.681676 | 0.522201 | 0.661664 |
| 2 | 85 | 50 | 35 | 1750 | 0.424000 | 0.512000 | 0.480571 | 0.510857 |
| 3 | 82 | 39 | 43 | 1677 | 0.513417 | 0.596303 | 0.545021 | 0.591831 |
| 4 | 76 | 48 | 28 | 1344 | 0.526042 | 0.472470 | 0.568452 | 0.507813 |

按 321 个候选录音组有放回抽取 321 组，5000 次中有效 5000 次、无效 0 次：

| 全局 AUC 差 | 点估计 | 配对百分位 95% 区间 |
| --- | ---: | ---: |
| B−A | 0.111507168 | [−0.002708211, 0.223450562] |
| B−C | 0.031228206 | [−0.059986315, 0.120531321] |
| D−C | 0.039074002 | [−0.010933943, 0.087609220] |

三项点差均为正，但区间均跨 0；这次条件性敏感性复核不足以确认优势方向稳定。

输入 SHA-256（按预测、12月1日、12月3日、12月14日顺序）：

```text
0824345d7a94b0aab7fa63f865fe64d74ff5ce2b1ee8c4db58c064d9c655bbf9
2f1b6be09198e3edc8a6e8063136a7ab043b5e91f2423ea5f7a446c1f04ef1d2
ea084fc44da1fe3067a08da5aa8b4835ea400f7215489c076d4831c515b0f189
58414026a8707606eb2dcead739cf26f23e2ee73c401f6d48b9d241b1992acf9
```

本次读取的预先冻结模型文件 SHA-256（复算同时强制校验）：

```text
songs.json  0fb36157e8ca51ccf28ec4170ad71a6a75f58b6b4f11dc0ac6aaa83c68c15c1b
model.npz   3534ba072fb9567ec3d0b67e6a47a95447a207def31acf269be502558f6d6bc8
```

## 可直接运行的独立复算

在仓库根目录 PowerShell 运行以下命令；只用指定 Python，禁止输出逐曲或逐组内容。代码异常统一隐藏明细，不显示 traceback。代码在本报告内，无需另建或修改脚本。

```powershell
& 'C:/Users/QiuNan/.conda/envs/genre/python.exe' -B -c "from pathlib import Path; p=Path('TEST_20261214_RECENT_SEED_UNCERTAINTY.md'); fence=chr(96)*3; s=p.read_text(encoding='utf-8').split(fence+'python',1)[1].split(fence,1)[0]; exec(compile(s,str(p),'exec'))"
```

```python
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata


def main():
    sys.path.insert(0, str(Path.cwd() / 'genre_model'))
    import audit_replay_audio_rank_20261214 as frozen

    # Reuse only frozen input validation and band definitions, not scoring/AUC.
    raws = [frozen.audit._read(p) for p in frozen.DEFAULT_PATHS]
    validation = frozen.evaluate(raws)
    _, cohort, forecast = frozen.audit.forecast_audit._forecast(
        frozen.audit._json(raws[0]))
    counts = [frozen.audit._counts(frozen.audit._json(raw), cohort, label)[0]
              for raw, label in zip(raws[1:], ('baseline', 'checkpoint', 'endpoint'))]
    ids = sorted(cohort)
    assert len(ids) == 360
    seed = np.array([counts[1][sid] > counts[0][sid] for sid in ids])
    candidate = np.flatnonzero(~seed)
    assert seed.sum() == 37 and len(candidate) == 323
    assert all(counts[1][ids[i]] == counts[0][ids[i]] for i in candidate)

    directory = Path('F:/CloudMusic/models_archive/knn_preference/20261030_128k_liked_files_v1')
    model_raw = {name: (directory / name).read_bytes()
                 for name in ('songs.json', 'model.npz')}
    expected_model = {
        'songs.json': '0fb36157e8ca51ccf28ec4170ad71a6a75f58b6b4f11dc0ac6aaa83c68c15c1b',
        'model.npz': '3534ba072fb9567ec3d0b67e6a47a95447a207def31acf269be502558f6d6bc8'}
    assert all(hashlib.sha256(raw).hexdigest() == expected_model[name]
               for name, raw in model_raw.items())
    songs = json.loads(model_raw['songs.json'].decode('utf-8-sig'))
    by_id = {}
    occurrences = {sid: 0 for sid in ids}
    for i, row in enumerate(songs):
        signals = row['behavior']['signal_ids']
        assert isinstance(signals, list)
        for sid in signals:
            if str(sid) in occurrences:
                occurrences[str(sid)] += 1
        if len(signals) == 1 and str(signals[0]) in cohort:
            sid = str(signals[0])
            assert sid not in by_id
            by_id[sid] = i
    assert set(by_id) == cohort and all(n == 1 for n in occurrences.values())
    rows = np.array([by_id[sid] for sid in ids])
    assert len(np.unique(rows)) == 360
    with np.load(directory / 'model.npz', allow_pickle=False) as model:
        all_vectors = model['vectors']
        all_groups = model['recording_groups']
        assert len(all_vectors) == len(all_groups) == len(songs)
        vectors = all_vectors[rows].astype(np.float64)
        groups = all_groups[rows]
    assert vectors.ndim == 2 and groups.ndim == 1
    assert np.isfinite(vectors).all()
    norms = np.linalg.norm(vectors, axis=1)
    assert (norms > 0).all()
    vectors /= norms[:, None]
    cosine = vectors @ vectors.T
    different = groups[:, None] != groups[None, :]
    a, b, seed_sizes, background_sizes = [], [], [], []
    for i in candidate:
        eligible_seed = different[i] & seed
        background = different[i]
        assert eligible_seed.any() and background.any()
        score = cosine[i, eligible_seed].mean()
        a.append(score)
        b.append(score - cosine[i, background].mean())
        seed_sizes.append(int(eligible_seed.sum()))
        background_sizes.append(int(background.sum()))
    c = np.array([forecast['count_per_day'][ids[i]] for i in candidate], dtype=np.float64)
    d = rankdata(b, method='average') + rankdata(c, method='average')
    scores = np.column_stack((a, b, c, d))
    assert np.isfinite(scores).all()
    delta = np.array([counts[2][ids[i]] - counts[1][ids[i]] for i in candidate])
    assert (delta >= 0).all()
    y = delta > 0
    cuts, band_map, band_sizes = frozen.matched._bands(cohort, forecast)
    bands = np.array([band_map[ids[i]] for i in candidate])

    def auc(labels, values):
        npos = int(labels.sum())
        nneg = len(labels) - npos
        if npos == 0 or nneg == 0:
            return None
        ranks = rankdata(values, method='average', axis=0)
        return (ranks[labels].sum(axis=0) - npos * (npos + 1) / 2) / (npos * nneg)

    point = auc(y, scores)
    expected = np.array([0.457148, 0.568656, 0.537427, 0.576501])
    assert np.all(np.abs(point - expected) < 0.0000005)
    cells = []
    weighted = np.zeros(4)
    total_pairs = 0
    for band in range(4):
        mask = bands == band
        npos = int(y[mask].sum())
        nneg = int(mask.sum()) - npos
        pairs = npos * nneg
        value = auc(y[mask], scores[mask])
        cells.append(dict(band=band + 1, candidates=int(mask.sum()),
                          growth=npos, unchanged=nneg, pairs=pairs,
                          auc=None if value is None else value.tolist()))
        if pairs:
            weighted += pairs * value
            total_pairs += pairs
    assert total_pairs > 0
    top = {}
    for j, method in enumerate('ABCD'):
        selected = sorted(range(323), key=lambda k: (-scores[k, j], ids[candidate[k]]))[:50]
        top[method] = dict(growth_hits=int(y[selected].sum()),
                           increment=int(delta[selected].sum()))

    candidate_groups = groups[candidate]
    group_values = sorted(set(candidate_groups.tolist()))
    members = [np.flatnonzero(candidate_groups == group) for group in group_values]
    rng = np.random.default_rng(20261214)
    differences = []
    for _ in range(5000):
        draws = rng.integers(0, len(members), size=len(members))
        sample = np.concatenate([members[j] for j in draws])
        value = auc(y[sample], scores[sample])
        if value is not None:
            differences.append([value[1] - value[0], value[1] - value[2],
                                value[3] - value[2]])
    assert differences
    intervals = np.quantile(differences, [0.025, 0.975], axis=0, method='linear')
    point_differences = [point[1] - point[0], point[1] - point[2], point[3] - point[2]]
    summary = dict(
        schema='recent-seed-uncertainty-20261214-v1',
        input_sha256=validation['sha256'],
        model_sha256={name: hashlib.sha256(raw).hexdigest() for name, raw in model_raw.items()},
        coverage=dict(frozen=360, mapped=360, seeds=37, candidates=323,
                      growth=int(y.sum()), unchanged=int((~y).sum()),
                      cohort_groups=len(set(groups.tolist())), candidate_groups=len(members),
                      group_size_min=min(map(len, members)), group_size_max=max(map(len, members)),
                      eligible_seeds_min=min(seed_sizes), eligible_seeds_max=max(seed_sizes),
                      background_min=min(background_sizes), background_max=max(background_sizes)),
        method_order=list('ABCD'), band_sizes_360=band_sizes,
        global_pairs=int(y.sum() * (~y).sum()), global_auc=point.tolist(),
        bands=cells, within_band_pairs=total_pairs,
        within_band_auc=(weighted / total_pairs).tolist(), top50=top,
        bootstrap=dict(requested=5000, valid=len(differences), invalid=5000-len(differences),
                       seed=20261214, groups=len(members), comparisons={
                           name: dict(point=float(point_differences[j]),
                                      percentile95=intervals[:, j].tolist())
                           for j, name in enumerate(('B-A', 'B-C', 'D-C'))}))
    # Detect concurrent input changes; never print IDs, labels, vectors or groups.
    assert all(frozen.audit._read(p) == raw for p, raw in zip(frozen.DEFAULT_PATHS, raws))
    assert all((directory / name).read_bytes() == raw for name, raw in model_raw.items())
    print(json.dumps(summary, ensure_ascii=True, indent=2, allow_nan=False))


try:
    main()
except Exception:
    print('Aggregate verification failed; private details suppressed.', file=sys.stderr)
    raise SystemExit(2) from None
```

## 解释边界

区间条件于当前冻结歌单、37 首固定种子、已有向量与录音组、固定分数和 323 候选；只反映候选录音组重抽样下的差值波动，不包含种子选择、模型训练、时间过程和未来分布的不确定性。录音组之间也不保证独立。该探索性百分位区间没有做多重比较校正，不能据此宣称未来效果或因果效果，不能外推未来，不能解释为喜欢概率或负偏好。
