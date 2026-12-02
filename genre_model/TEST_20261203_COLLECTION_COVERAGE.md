# 2026-12-03 中期采集覆盖核对

**这是北京时间 12 月 3 日的中期记录，不是 12 月 31 日终点快照，也不代表终点评估。** 最新可信快照日期为 11 月 29 日，共 1,497 条。核对使用双客户端索引，并以下载日志中的文件大小和修改时间验证可确认的本地音频；存在冲突的关联予以排除。汇总为：

| 匿名聚合项 | 数量 | 口径 |
|---|---:|---|
| 快照总数 | 1,497 | 分母 |
| 确认本地音频 | 476 | 有索引与文件证据支持 |
| 未核验 | 1,021 | 与确认本地音频合计为快照总数；不等于缺失 |
| 可证实缺失 | 0 | 仅为现有证据下界，不从未核验数推断 |
| 可证实仅加密 | 0 | 仅为现有证据下界，不从未核验数推断 |

当前环境缺少 `mutagen`，本次没有扫描音频标签；不将未扫描标签当作缺失或加密证据。

## 前 74 轮反馈

共 74 轮，收到 73 份反馈，涉及 73 首不同歌曲。反馈记录中，60 份有方向、8 份为无序全选、5 份为空选；三类合计为 73。多选反馈保留原有多选语义，不拆成额外反馈记录。

## 采集状态与结论边界

先前 `signals_all` 请求返回 `Failed to fetch`。重装原有插件并正常重启客户端后，AgentBridge 的 playlist 操作成功：请求最多 1,000 行，实际返回 500 行，其中全部 ID 已出现在 11 月 29 日完整快照，可见区间新增 ID 为 0。代码复核确认返回的 total 是已加载 DOM 行数，不能当成服务端歌单总数，因而不能证明完整歌单没有新增。该响应没有逐曲入单时刻，只能定位为两个快照之间的可见区间观察，不能冒称 12 月 2 日后的观测。新的完整采集重试仍未完成，重听计数尚未取得，因此没有跨期效果结论。

主会话独立复核匿名数字，并用指定 Python 环境运行九项合成单元测试，全部通过。原始响应、逐曲清单和音频仅保存在本地，未纳入公开仓库。

## 匿名聚合审计

`audit_anonymous_reconciliation.py` 仅使用 Python 标准库，从标准输入读取匿名聚合数字 JSON；不会读取曲库、客户端数据或本机文件。审计要求确认本地音频数与未核验数恰好匹配快照分母；缺失和仅加密数量分别需要独立的显式证据计数，不能由未核验数或分母余数推算。反馈方向数不得超过反馈记录数，且有方向、无序全选、空选三类须合计匹配反馈记录分母。

```json
{
  "snapshot_total": 1497,
  "confirmed_local_audio": 476,
  "unverified": 1021,
  "confirmed_missing": 0,
  "missing_evidence_count": 0,
  "confirmed_encrypted_only": 0,
  "encrypted_evidence_count": 0,
  "collection_rounds": 74,
  "feedback_records": 73,
  "distinct_songs": 73,
  "directional_records": 60,
  "unordered_all_selected_records": 8,
  "empty_selection_records": 5
}
```

运行方式：`python audit_anonymous_reconciliation.py < anonymous_counts.json`。合成单元测试：`python -m unittest test_audit_anonymous_reconciliation.py`（在 `genre_model` 目录运行）。
