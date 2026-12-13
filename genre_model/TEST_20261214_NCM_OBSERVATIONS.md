# 2026-12-14 网易云累计播放数中期观察

本机使用 `genre` Python，只读四份指定文件，未调用客户端、computer use 或 Astra。本文仅发布匿名汇总，不发布逐曲 ID、歌名、计数、分数或观测时间。歌单外歌曲保持**未标记**，不得当作负样本；歌单内没有增长也不等于不喜欢。

## 固定口径与时间边界

冻结预测四列为 `count`（累计播放数）、`recent_add`（最近入单优先）、`count_per_day`（累计次数／入单天数）、`diffusion_peak`（扩散峰值）。每法按**冻结分数降序、字符串 ID 升序**取固定前 50，不重算分数、不调参、不换人或递补。两个窗口分别计算 `counts[ID].playCount` 的末次快照减起始快照；差值严格大于 0 为命中，增量为前 50 的差值之和。本次所有差值非负，故净增量与正向增量相等。

以下时间统一为 UTC+8；逐曲观测范围仅给出跨曲最早／最晚的匿名边界，并非所有歌曲共享同一时刻。

| 快照 | 逐行观测范围 | 文件 `updatedAt` |
|---|---|---|
| 12 月 1 日基线 | 2026-12-01 00:38:42.001428—00:43:03.695016 | 2026-12-01 00:43:03.695195 |
| 12 月 3 日 checkpoint 037 | 2026-12-03 07:50:15.867—08:05:04.854 | 2026-12-03 08:05:05.405879 |
| 12 月 14 日快照 | 2026-12-14 00:45:29.749210—00:51:25.729830 | 2026-12-14 00:51:25.729934 |

三个计数集合均与冻结清单精确一致，共 **360 首共同有效**。缺失／无效计数、未知观测时间、逐曲时间倒序及计数下降均为 0；12 月 3 日逐行时间均不早于含边界 `2026-12-03T07:50:00+08:00`，12 月 14 日均不早于当日零点。

## 匿名结果

| 累计数差分窗口 | 有效首数 | 增长首数 | 持平首数 | 总增量 |
|---|---:|---:|---:|---:|
| 12 月 1 日 → 12 月 14 日 | 360 | 215 | 145 | +331 |
| 12 月 3 日 → 12 月 14 日 | 360 | 202 | 158 | +292 |

| 冻结方法 | 12 月 1 日后：前 50 命中 | 前 50 增量 | 12 月 3 日后：前 50 命中 | 前 50 增量 |
|---|---:|---:|---:|---:|
| 累计播放数 `count` | 30/50 | +47 | 30/50 | +43 |
| 最近入单优先 `recent_add` | 38/50 | +82 | 36/50 | +68 |
| 累计次数／入单天数 `count_per_day` | 36/50 | +81 | 35/50 | +67 |
| 冻结扩散峰值 `diffusion_peak` | 33/50 | +48 | 32/50 | +42 |

这里“前期”为 12 月 1 日 → 12 月 3 日，“后期”为 12 月 3 日 → 12 月 14 日。前期增长 **37 首、+39 次**；其中后期继续增长 **24 首（24/37 = 64.86%）**，其余 13 首后期持平。前期持平的 323 首中，后期增长 178 首、持平 145 首。核对：24 + 178 = 202，37 + 178 = 215，39 + 292 = 331。

## 中期限制

这是已查看结果的描述性中期观察，**不是预注册的 2026-12-31 或之后首份合格终点**，不替代或提前结算终点评估。两个窗口共享同一末次快照且互相嵌套，不能视为独立重复验证；前后两期时长也不同，增长比例不能直接解释为增长速率或持续性的变化。快照为逐曲异步累计数，无法恢复具体播放时刻、推荐曝光或点击，差额不构成因果效果。上述单账号、固定歌单结果不外推到歌单外或未来表现，也不据此修改冻结分数和榜单。

## 完整性与复现

从仓库根目录运行以下 PowerShell 命令；仅标准输出匿名汇总，不生成额外文件。四份输入按下表顺序逐字节核验 SHA-256；错误只给出固定提示，不回显私有内容。

| 输入 | SHA-256 |
|---|---|
| 冻结预测 | `0824345d7a94b0aab7fa63f865fe64d74ff5ce2b1ee8c4db58c064d9c655bbf9` |
| 12 月 1 日基线 | `2f1b6be09198e3edc8a6e8063136a7ab043b5e91f2423ea5f7a446c1f04ef1d2` |
| 12 月 3 日 checkpoint 037 | `ea084fc44da1fe3067a08da5aa8b4835ea400f7215489c076d4831c515b0f189` |
| 12 月 14 日快照 | `58414026a8707606eb2dcead739cf26f23e2ee73c401f6d48b9d241b1992acf9` |

```powershell
$env:PYTHONIOENCODING = 'utf-8'
@'
import hashlib, json, math
from pathlib import Path
from datetime import datetime, timedelta, timezone
try:
    root = Path('F:/CloudMusic/ncm-playback-dl/tmp')
    paths = [Path('F:/CloudMusic/genre_model/outputs/replay_forecasts_from_november.json'),
             root/'replay_counts_20261201.json',
             root/'replay_recovery_20261203_0750/checkpoint_037.private.json',
             root/'replay_counts_20261214.private.json']
    expected = ['0824345d7a94b0aab7fa63f865fe64d74ff5ce2b1ee8c4db58c064d9c655bbf9',
                '2f1b6be09198e3edc8a6e8063136a7ab043b5e91f2423ea5f7a446c1f04ef1d2',
                'ea084fc44da1fe3067a08da5aa8b4835ea400f7215489c076d4831c515b0f189',
                '58414026a8707606eb2dcead739cf26f23e2ee73c401f6d48b9d241b1992acf9']
    raw = [p.read_bytes() for p in paths]
    assert [hashlib.sha256(b).hexdigest() for b in raw] == expected
    forecast, *docs = [json.loads(b.decode('utf-8-sig')) for b in raw]
    methods = ['count', 'recent_add', 'count_per_day', 'diffusion_peak']
    assert forecast['methods'] == methods
    rows = forecast['rows']
    ids = {r[0] for r in rows}
    assert len(rows) == len(ids) == 360 and all(isinstance(i, str) for i in ids)
    assert all(len(r) == 5 and all(type(v) in (int, float) and math.isfinite(v)
               for v in r[1:]) for r in rows)
    def stamp(s):
        t = datetime.fromisoformat(s.replace('Z', '+00:00'))
        assert t.tzinfo is not None
        return t
    counts, times, boundaries = [], [], []
    tz = timezone(timedelta(hours=8))
    for doc in docs:
        c = doc['counts']
        assert set(c) == ids
        assert all(type(c[i]['playCount']) is int and c[i]['playCount'] >= 0 for i in ids)
        t = {i: stamp(c[i]['observedAt']) for i in ids}
        updated = stamp(doc['updatedAt'])
        assert max(t.values()) <= updated
        counts.append({i: c[i]['playCount'] for i in ids})
        times.append(t)
        boundaries.append([v.astimezone(tz).isoformat()
                           for v in (min(t.values()), max(t.values()), updated)])
    assert stamp(forecast['start']) < stamp(docs[0]['updatedAt'])
    assert min(times[1].values()) >= stamp('2026-12-03T07:50:00+08:00')
    assert min(times[2].values()) >= stamp('2026-12-14T00:00:00+08:00')
    assert all(times[0][i] < times[1][i] < times[2][i] for i in ids)
    early = {i: counts[1][i]-counts[0][i] for i in ids}
    windows = [{i: counts[2][i]-counts[k][i] for i in ids} for k in (0, 1)]
    assert all(v >= 0 for d in [early]+windows for v in d.values())
    summary = [{'growth': sum(v > 0 for v in d.values()),
                'unchanged': sum(v == 0 for v in d.values()),
                'increment': sum(d.values())} for d in windows]
    assert summary == [{'growth': 215, 'unchanged': 145, 'increment': 331},
                       {'growth': 202, 'unchanged': 158, 'increment': 292}]
    persistence = {'early_growth': sum(v > 0 for v in early.values()),
                   'early_increment': sum(early.values()),
                   'continued_growth': sum(early[i] > 0 and windows[1][i] > 0 for i in ids)}
    assert persistence == {'early_growth': 37, 'early_increment': 39, 'continued_growth': 24}
    metrics = {}
    for col, method in enumerate(methods, 1):
        top = [r[0] for r in sorted(rows, key=lambda r: (-r[col], r[0]))[:50]]
        metrics[method] = [{'hits': sum(d[i] > 0 for i in top),
                            'increment': sum(d[i] for i in top)} for d in windows]
    print(json.dumps({'valid_common': len(ids), 'boundaries_utc8': boundaries,
                      'windows': summary, 'persistence': persistence,
                      'top50': metrics}, ensure_ascii=False, indent=2))
except Exception:
    raise SystemExit('Aggregate validation failed; private details suppressed.') from None
'@ | & 'C:\Users\QiuNan\.conda\envs\genre\python.exe' -B -
```

本次验证：上述匿名汇总实算通过，四份摘要匹配，360 首集合、计数和逐行时间校验通过。只新增本文档；私有输入不纳入版本控制。
