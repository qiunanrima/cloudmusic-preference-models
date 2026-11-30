# 360 首重听预测的公布后起点

原预测使用 11 月 29 日累计播放数，12 月 1 日公布指纹。为单独衡量公布之后的播放增量，从本机网易云 PlaybackDL 插件重新读取全部冻结 ID。先用插件核对登录账号与原信号快照一致，再扫描新文件。360 个 ID 分 12 批，实际批次返回时间为 2026-12-01 00:38:42 至 00:43:03（UTC+8）。全部计数有效、ID 集合与预测清单完全一致，无下降。相比 11 月 29 日，29 首累计增加 32 次播放；此差值仅描述两个起点之间已有的播放。

原主回放保留。新增补充比较仍使用完全相同的四套冻结分数，未来计数减去这次逐曲采集值。补充快照 SHA-256 为 `2f1b6be09198e3edc8a6e8063136a7ab043b5e91f2423ea5f7a446c1f04ef1d2`，文件位于本地 ncm-playback-dl/tmp/replay_counts_20261201.json。每曲起点存在数分钟的批次差。到原计划的后续核验日，再分别运行主回放和补充回放。两者的结果共享分数和终点。

复核冻结扩散峰值的来源为本地 outputs/archive_windows_20261130.npz 中 RelativeDiff 的逐曲最大值（独立噪声、四步、每步八次）。分数归档 SHA-256 为 `47af8582dd98d3af2d0e6c51c45a882d9dae642c8319590731c5d6a585468eeb`。按归档 files 顺序读取 cache/liked_windows_20261129 对应的 windows，转为小端 float32、C 顺序串联，360×15×1024 个值的 SHA-256 为 `eaf9de28d90e7f5fc3574d6d38505ef457798c79be42e6a71a895289c6380af8`。

在原 evaluate 命令后加 `--baseline <补充起点.json> --baseline-sha256 <补充快照SHA256>` 可切换增量起点。运行 `python -m unittest test_replay_baseline -v` 已通过。测试特意让两首的补充计数名次与原预测相反，验证只更换增量起点，原排名得以保留；错误指纹触发报错。本轮未读取十二月底结果。[原冻结清单与主回放](TEST_20261201_REPLAY_FORECAST_FREEZE.md) · [采集时间筛选](TEST_20261201_REPLAY_ROW_FRESHNESS.md)
