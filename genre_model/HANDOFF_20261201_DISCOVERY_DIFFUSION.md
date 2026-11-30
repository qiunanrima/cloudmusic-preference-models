# 歌单外推荐与片段权重交接（12 月 1 日）

用户希望持续迭代个性化音乐推荐，重点是扩散、每首歌自己的片段权重，以及相对原算法能改善多少。每轮写中文测试文档，交给 OpenCode CLI 的 `xc1/gpt-6.1-sol` 做实现，主会话复核后推 GitHub。全局环境见根目录 AGENTS.md，近期研究索引见 [迭代交接](TEST_20261201_ITERATION_HANDOFF.md)。

## 当前实测与期末操作（北京时间）

十一月回顾性同曲回放的 1,846 首中，中央窗相对扩散与十月原版加权 KNN 的 AUC 分别为 0.59796、0.55219，配对差 +0.04577（95% 区间 −0.03957 至 +0.14841），前 50 新增收藏命中 1 比 0。15 首新增的音频都在十月缓存外，1,831 首未标记全在缓存内，27,465 个比较对全部跨来源。无法由这一批数据估计同来源的排序收益或实际推荐收益。[同曲对照](TEST_20261201_FROZEN_KNN_OUTSIDE.md) · [来源分层](TEST_20261201_KNN_SOURCE_STRATA.md)

| 预定分析 | 主要读数及时间口径 |
|---|---|
| 原歌单外主比较，1,831 首 | 单步 t15 减四步中央窗的前 50 新增收藏命中差。入单时间严格晚于 **11 月 30 日 19:48:03**。[原协议](TEST_20261130_PROSPECTIVE_FREEZE.md) |
| 同池补充比较 | 四步中央窗减十月 KNN、逐曲起点减固定三窗，各自统计前 50 命中差。两项均要求严格晚于 **12 月 2 日零点** 入单。两榜重合分别为 12、37 首。[KNN](TEST_20261201_PROSPECTIVE_KNN.md) · [三窗](TEST_20261201_PROSPECTIVE_AUDIO_PHASE.md) |
| 已收藏歌曲的重听，360 首 | 主要比较日均次数与累计次数预测增量的 Spearman；四种方法均在相同有效集合上计算。主回放用 11 月 29 日计数，逐行采集时间缺失；补充起点为 12 月 1 日逐行计数及时间，覆盖 360/360。[重听协议](TEST_20261201_REPLAY_FORECAST_FREEZE.md) · [起点覆盖](TEST_20261201_REPLAY_START_COVERAGE.md) |
| 三窗权重的次要数值指标 | 用第 3、8、13 窗近似十五窗均分，冻结权重约为 0.34265、0.31345、0.34390，1,845 个不同输入上的训练 MAE 降低 0.156%。12 月 2 日零点后，首次取得合格新音频时运行 record，之后 evaluate；当前合格新期样本 0，跨期 MAE 未定义。此处衡量分数近似，收藏终点另算。[真实权重、指纹和录入命令](TEST_20261201_FIXED3_WEIGHT_FREEZE.md) |

**收藏期末。** 取 12 月 31 日起首份可核验的同账号完整喜欢歌单。先核对实际采集时刻、稳定 ID 与具体文件名、逐曲入单时间；不得晚于快照时刻。对时间未知、截止前入单和池外新增分别计数，冻结前 50 不递补。历史同批下载日志只有 38/1,497 个关联，扩展核验后有 476 个稳定关联；终点覆盖需要重新核验。客户端采集命令为 `signals-all`，用新的本地输出路径，账号和歌单 ID 独立核对。完整导出步骤见[终点桥接](TEST_20261201_ENDPOINT_BRIDGE.md)。11 个已知基准别名的旁注独立于主指标。[别名影响范围](TEST_20261201_FROZEN_ALIAS_BOUNDS.md)

以下从本地 `genre_model` 运行，`$py` 指向 genre 环境。令 `$endpoint` 为桥接导出的私有目录，`$counts` 为核验后的期末计数快照路径。时间下界应取本次期末采集窗口的实际起点，示例为最早允许日期。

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

**验证记录。** 12 月 1 日重新读取并比对本地原收藏、两份补充收藏、别名注记、重听预测、补充计数和三窗权重七份文件 SHA-256，均与发布值一致。核对桥接和各回放 CLI 的参数、相对路径及所引报告。真实收藏终点、合格期末重听计数、权重新期音频和用户记录的片段重听仍待采集。重听末次时间未知、过期、计数缺失或下降的条目不进入有效分母。

## 早期片段实验

- [十二窗轮换噪声步](TEST_20261201_ROTATING_DIFFUSION_STEPS.md)比较了固定计算量下各采样配置。轮换降低完整分数近似误差，但四种配置精排后前 50 的新增收藏命中均为 0。
- [跨月线性校准](TEST_20261201_TIMESTEP_CALIBRATION_TRANSFER.md)用十月 322 首拟合，十一月 1,846 首歌单外候选评估。MAE 从 0.02346 降至 0.00260，同一正斜率变换保持完整排序，AUC 保持 0.58336。该报告已发布于提交 `0ca8570`。

## 本轮工作与接续点

本地输入 `genre_model/outputs/outside_timestep_selection_full_20261130.npz`。scores 为四个噪声步（5、15、30、50）× 1,846 首歌 × 15 个七秒片段。对照整曲均分、直接取四个高分片段，以及轮流用三个噪声步选出四个片段、用剩下的一个噪声步给它们打分。片段数固定，选窗时不用收藏标签。主会话独立复算的新增收藏 AUC 依次为 0.57666、0.61078、0.61223；前 50 命中依次为 0、1、1，前 100 均为 1。完整区间和复跑入口以本轮 `TEST_20261201_TIMESTEP_CROSS_SELECTION.md` 和 `check_timestep_cross_selection.py` 为准。

十一月仅 15 首新增收藏，其余 1,831 首为未标记，且这一候选池已经反复查看。几个噪声步共享模型。优先检查既有冻结预测、后续听歌快照的采集时间与候选覆盖；如果存在冻结以后独立观测，直接验证既有方法的新增收藏或重听。没有后续观测时，记录实际可评人数和缺失原因。未知播放次数保持缺失。片段重听仍由用户采集。

## 工作与发布

在本地 F:\CloudMusic\genre_model 使用 C:\Users\QiuNan\.conda\envs\genre\python.exe 和 UTF-8。训练串行。发布仓库是 F:\CloudMusic\github_release\cloudmusic-preference-models 的 main，每次只复制本轮可公开的脚本与汇总文档。原始音频、逐曲记录和私人缓存留在本地。需要更新下载时按用户要求走下载插件，保留加密文件原样。
