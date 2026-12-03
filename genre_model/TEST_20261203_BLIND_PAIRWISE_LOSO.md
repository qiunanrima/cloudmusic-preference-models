# 固定探索性盲听片段偏好基准

## 结果

基线覆盖 73 首反馈歌曲，其中 13 首无严格偏好；比较在同一批 **60 首**可评歌曲上完成，共 60 个观测、132 个严格有向偏好对。
无序并列内部不构造比较；没有严格偏好的歌曲不进入一致率。模型分数相等按半分计。

| 方法 | 按歌曲平权成对一致率 |
| --- | ---: |
| Pairwise L2 logistic LOSO | 53.8889% |
| 冻结 RelativeDiff 基线 | 50.5556% |

配对差值（新模型−基线）：**+3.3333%**；按歌曲配对 bootstrap 95% 区间 [-10.0000%, +17.2222%]。新模型逐歌胜／平／负：24／18／18。
该区间包含零；本次探索性样本不足以确认新模型优于基线。

## 固定协议

使用预先存在的 MS-CLAP 2023 音频塔对真实收到片段重新编码，并沿用盲听反馈的实际文件映射及覆盖项。每个片段向量作单位 L2 归一化；从严格偏好构造分差及其反向样本，训练无截距、L2 正则、C=1 的逻辑回归。每个训练源歌曲的所有增强样本权重和为 1；每折留出一首、以其余59首训练，不调参。
与既有固定 RelativeDiff 使用完全相同的歌曲、片段、严格偏好对和逐歌聚合。该扩散检查点固定，但分数是在反馈后回顾性复算，不是试听前冻结的预测。
差值区间以源歌曲为单位有放回抽样 10,000 次，seed=2026；不把成对比较当作独立样本。

## 音频重复检查与解释边界

未发现跨源歌曲、逐样本解码音频完全相同的片段。
跨组完全重复的解码音频指纹：0；涉及的源歌曲对：0。
指纹要求相同的 44.1 kHz 单声道 float32 解码样本，不比较文件名或容器元数据；本项只报告精确相同，不代表近重复检查。
这是同曲片段相对偏好的一次探索性测试，不代表新歌推荐收益或喜欢概率。若发现跨组重复，留一源歌曲并不能消除该音频重叠，结果需结合此标记解读。

匿名数值输入留存在本机 `F:/CloudMusic/genre_model/outputs/blind_loso_numeric_private.npz`；不纳入公开仓库。

## 复核与复跑

独立验证器仅读取上述匿名数值文件和本报告，重新拟合全部留一歌曲折并核对聚合结果；复算结果与表格一致。9项新合成测试及既有回顾评估的18项测试全部通过。

```powershell
python benchmark_blind_pairwise_loso.py --project-root <本地项目根目录> --private-root <私有试听目录> --baseline-report <私有回顾结果.json> --numeric-output F:\CloudMusic\genre_model\outputs\blind_loso_numeric_private.npz --report-output TEST_20261203_BLIND_PAIRWISE_LOSO.md
python verify_blind_pairwise_loso.py F:\CloudMusic\genre_model\outputs\blind_loso_numeric_private.npz TEST_20261203_BLIND_PAIRWISE_LOSO.md
python -m unittest test_benchmark_blind_pairwise_loso test_verify_blind_pairwise_loso test_retrospective_blind_fixed_diffusion -v
```
