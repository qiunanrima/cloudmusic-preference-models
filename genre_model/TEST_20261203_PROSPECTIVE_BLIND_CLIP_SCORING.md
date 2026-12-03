# 前瞻盲听片段评分冻结（2026-12-03）

## 冻结模型

新增 `prospective_blind_clip_scoring.py`：只从既有匿名数值 NPZ 读取歌曲组、单位片段向量和严格有向偏好对，使用原固定成对 logistic 协议，在全部 60 个源歌曲组上重新拟合一次。覆盖要求为 60 个观测、60 组、132 个偏好对和 1024 维向量；少一项即拒绝冻结。

模型保持 `C=1`、L2、无截距、`lbfgs`、`max_iter=1000`。每个严格偏好差分加入其符号相反的样本；每个源歌曲的增强训练样本权重总和为 1。使用单线程，不调参。分数是三段 ABC 单位向量与冻结系数的内积，越高表示模型越偏好。

私有模型文件保存系数、训练覆盖、配置、软件版本、训练数据摘要、训练片段向量指纹和模型摘要；输出以独占创建写入，已存在的文件不会覆盖。训练摘要由有序歌曲组、向量、偏好端点及固定配置的规范化字节计算；不包含基线分数，也不导出这些数组。真实冻结和二次确定性核验均在指定本地 Python 环境中完成；摘要与系数留在本机私有模型文件，不写入此仓库。

## 评分与隔离

评分输入是仅含 `candidate_id`、唯一 `source_id` 和 `clip_unit_vectors` 的 NPZ，向量形状为 `(候选数, 3, 1024)` 且每行单位归一化。评分命令不接收或读取反馈字段，也不编码音频。每个候选得到 A、B、C 三个原始线性分数。

若候选的任一向量与训练片段向量精确相同，整首候选会从评分结果排除；同一评分批次内共享精确片段向量的所有候选也会排除。批次内 `source_id` 必须唯一。每次运行以 UTC 时间和预测摘要命名独立文件，正文含模型、训练、输入和预测摘要；独占创建可防止覆盖，后续反馈无法改写旧预测。

源身份限制：训练 NPZ 只保留匿名整数歌曲组，没有原源身份映射。因此能检查训练／候选间的精确向量重复和评分批次内重复源 ID，但不能发现“同一来源的不同片段”。摘要文件中明确记录了此限制。精确向量检查也不等同于近重复音频识别。

后续反馈使用 JSON 的 `tiers` 表达有序选择层，例如 `[["A"], ["B", "C"]]` 表示 A 严格优于并列的 B、C。反馈采集时间必须晚于冻结预测时间；同一层内不构造比较，分数精确相等的严格比较按半分计。先逐首平均，再让每首歌曲等权。覆盖必须与预测文件中的可评分候选完全相同；评分时排除的候选不参与反馈评价。

## 合成留出端到端验证

测试用独立合成训练组拟合模型，重复拟合得到相同训练摘要、模型摘要和系数；随后对两个未参与拟合的合成候选生成带摘要的冻结预测，并以含并列选择的反馈验证后续评价路径。合成演示覆盖 2 个预测候选、2 个严格偏好比较，另将反馈并列产生的 4 个片段对排除在严格比较之外。还验证训练片段重叠排除、批次内重复片段排除、重复来源拒绝、早于预测的反馈拒绝、摘要篡改检测和预测文件防覆盖。

真实冻结在本机覆盖 60 个观测、60 个源组、132 个严格偏好对和 264 条正反增强训练行；独立重拟合与私有模型摘要一致。本报告不包含真实系数、逐曲分数、源身份或私有数据摘要值。没有创建新的试听轮次，也没有发送或征求反馈。

## 本地命令

在仓库 `genre_model` 目录运行。输出目录位于仓库外，模型和逐候选预测不会进入 Git：

```powershell
$py='C:/Users/QiuNan/.conda/envs/genre/python.exe'
$private='F:/CloudMusic/genre_model/outputs/prospective_blind_clip_scoring'
& $py prospective_blind_clip_scoring.py freeze --numeric-input F:/CloudMusic/genre_model/outputs/blind_loso_numeric_private.npz --model-output "$private/model_20261203.json"
& $py prospective_blind_clip_scoring.py freeze --numeric-input F:/CloudMusic/genre_model/outputs/blind_loso_numeric_private.npz --verify-model "$private/model_20261203.json"
& $py prospective_blind_clip_scoring.py score --model "$private/model_20261203.json" --vectors <unlabeled_ABC_vectors.npz> --output-dir "$private/predictions"
& $py prospective_blind_clip_scoring.py evaluate --predictions <timestamped_predictions.json> --feedback <later_feedback.json> --output <private_aggregate_result.json>
& $py -m unittest test_prospective_blind_clip_scoring test_benchmark_blind_pairwise_loso -v
```

反馈文件格式：

```json
{
  "schema": "prospective-blind-abc-feedback-v1",
  "collected_at_utc": "2026-12-04T10:00:00Z",
  "songs": [
    {"candidate_id": "example-1", "tiers": [["A"], ["B", "C"]]}
  ]
}
```
