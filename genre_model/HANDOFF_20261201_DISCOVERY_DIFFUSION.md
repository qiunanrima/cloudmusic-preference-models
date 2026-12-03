# 歌单外推荐与扩散交接（2026-12-03）

## 已核验的中期状态

- **360 首重听回放：** 冻结清单、基线和检查点均精确覆盖 360 首；37 首增加、323 首持平，累计增加 **39 次**。这是 12 月 3 日中期观察，不替代期末结果。[中期回放与排名](TEST_20261203_INTERIM_REPLAY_FORECAST.md) · [两区间持续性](TEST_20261203_INTERIM_REPLAY_PERSISTENCE.md)

  | 冻结排序 | 增量 Spearman | 新增 AUC | 前 50 增长命中（命中增量） |
  |---|---:|---:|---:|
  | 累计播放数 | −0.0259 | 0.4751 | 4（4） |
  | 最近入单优先 | 0.0740 | 0.5677 | 12（14） |
  | 累计次数／入单天数 | 0.0940 | 0.5869 | 12（14） |
  | 冻结扩散峰值 | −0.0668 | 0.4370 | 6（6） |

- **收藏对账：** 已核验快照为 **1,497 首**；对账报告记载自 12 月 2 日起已知新增 **0**、时间未知 **0**。未核实的本地音频不能推作缺失。[12 月 3 日收藏对账](TEST_20261203_LIKE_RECONCILIATION.md)

- **盲听回顾评估：** 60 首、132 个有向偏好对；留一歌曲 logistic 成对一致率 53.8889%，固定 RelativeDiff 为 50.5556%，差 +3.3333 个百分点（95% 区间 −10.0000 至 +17.2222，包含零）。这是回顾性同曲片段评估，不是新歌推荐收益。[成对基准](TEST_20261203_BLIND_PAIRWISE_LOSO.md) · [首选分析](TEST_20261203_BLIND_TOP_CHOICE.md) · [固定扩散回顾评分](TEST_20261203_BLIND_FIXED_DIFFUSION.md)

- **前瞻盲听冻结：** 已发布固定评分模型及隔离协议；尚无后续反馈评估结果。[前瞻盲听评分冻结](TEST_20261203_PROSPECTIVE_BLIND_CLIP_SCORING.md)

- **整曲新音频：** fixed3 冻结协议下，合格新音频为 **0**；未评分，跨期 MAE 未定义。[新音频资格审计](TEST_20261203_FIXED3_WEIGHT_ELIGIBILITY.md)

## 尚待的预定终点

歌单外冻结榜单的真实期末比较仍待 **2026-12-31 或之后首份可核验快照**；须沿用已冻结名单和原入单时间口径，不以本次中期结果替代或改榜。[原冻结与回放协议](TEST_20261130_PROSPECTIVE_FREEZE.md) · [KNN 补充比较](TEST_20261201_PROSPECTIVE_KNN.md) · [逐曲三窗补充比较](TEST_20261201_PROSPECTIVE_AUDIO_PHASE.md) · [重听期末协议](TEST_20261201_REPLAY_FORECAST_FREEZE.md)

### 期末评估命令

完整采集与私有输入导出步骤见[终点桥接](TEST_20261201_ENDPOINT_BRIDGE.md)。以下命令在本地 `F:\CloudMusic\genre_model` 执行；`$endpoint` 指桥接导出的私有目录，`$counts` 指核验后的期末计数快照。`$py` 指向 genre 环境。评估时间下界按预定期末窗口设置；如窗口起点调整，应同步使用实际起点。

```powershell
$names = Join-Path $endpoint 'filenames.txt'
$times = Join-Path $endpoint 'added_times.json'
$endMs = [long](Get-Content -Raw (Join-Path $endpoint 'snapshot_ms.txt'))
$orig = 'b1f854e5bd42c75c52f3e2bed84ea1f83d7659c5b0c45d19312168d884dc392d'
$knn = '581db3f1f74c2acab9574da57568442cb242045984f8a96283c730b4a5bc9875'
$phase = '4e56a65d5114cb347d90f6dc4fcc8335649a6fdf924bd8831294f1b73908ffa1'
$aliasHash = '13401ea619552d780dc906b4e8ec322c25691a729af1a8d03459f2627cf3dc1a'
& $py prospective_outside.py evaluate $names $orig --added-times $times --snapshot-ms $endMs
& $py prospective_knn.py evaluate $names $knn $times $endMs
& $py prospective_audio_phase.py evaluate $names $phase $times $endMs
& $py check_frozen_alias_bounds.py evaluate $aliasHash $names $times $endMs

$replayHash = '0824345d7a94b0aab7fa63f865fe64d74ff5ce2b1ee8c4db58c064d9c655bbf9'
$startHash = '2f1b6be09198e3edc8a6e8063136a7ab043b5e91f2423ea5f7a446c1f04ef1d2'
$since = '2026-12-31T00:00:00+08:00'
& $py prospective_replay_counts.py evaluate $counts $replayHash --observed-since $since
& $py prospective_replay_counts.py evaluate $counts $replayHash --observed-since $since --baseline ../ncm-playback-dl/tmp/replay_counts_20261201.json --baseline-sha256 $startHash
```
