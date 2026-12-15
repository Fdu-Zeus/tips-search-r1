# 结果与字段说明

## 三个进度点和同分题组

[三次固定题评测](milestones/)对照第 335、670、1,005 步的结果。第 335 和 670 步的得分与摘要放在各自的子目录，末步保留在本目录。[同分题组计数](credit_groups.json)提供不同终局类别和 Teacher 版本下的检索信用分布，按同题、同次实际检索统计，每个题组只计一次。分母、数值例子和提取规则见[信用分配实测](../docs/credit-evidence.md)。

## 第 1,005 步评测与逐题分析

| 文件 | 粒度 | 用途 |
|---|---|---|
| [paired_480.csv](paired_480.csv) | 480 个有序 ID | `tips`、`a1` 为二值 EM，`difference` 为前者减后者，后两列是实际检索次数 |
| [comparison.json](comparison.json) | 两次评测 | 运行标识、生成配置、检索统计、逐题一致性和原始文件指纹 |
| [eval_diagnostics.csv](eval_diagnostics.csv) | 同一 480 题 | 两侧 EM、模型交互轮数、答案串覆盖、查询相等与文档重合标记 |
| [provenance/](provenance/) | 训练与评测材料 | 版本、配置、恢复与预检记录、固定题号、模型和评分器摘要 |

诊断表中的 `turns` 是交互轮数，一轮生成未必执行检索。两边每题都恰好检索一次。`full` 在完整前三篇文档上检查可接受答案串，`visible` 在模型实际可见的观察中检查。字符串覆盖不能证明文档支持答案。`same_query` 比较原始查询字符串，`same_top3_ordered` 要求三篇文档的 ID、内容和顺序都一致。`shared_top3` 对 (ID, 内容) 取集合交集计数。

[提取脚本](../analysis/export_diagnostics.py) 接受两份原始评测目录，校验源文件摘要后生成同格式 CSV。原始文本保留在原实验环境。本地可用 [diagnostics.py](../analysis/diagnostics.py) 核对逐题顺序、得分和所有分组计数。

## 训练与性能

| 文件 | 粒度 | 用途 |
|---|---|---|
| [steps.csv](steps.csv) | 1,005 次更新 | 检索与输出行为、Teacher、信息增量、信用、优化器、梯度、耗时和告警 |
| [windows.csv](windows.csv) | 20 段 50 步及末 5 步 | 连续互斥窗口，与图中的移动平均区分 |
| [training.json](training.json) | 全程及分段汇总 | 包含训练资源采样峰值。峰值受采样间隔影响 |
| [history.csv](history.csv) | 两次训练同一步号 | 每侧每步 320 条。含正确、可见覆盖、查询和答案数，TIPS 提交文件 UTC 修改时间、同一步的共同题号数 |
| [performance.json](performance.json) | 恢复及抽检批次 | 恢复偏移、概率复算、串并行检索和两个时段的计时 |
| [rank_times.csv](rank_times.csv) | 第 601–1,005 步 | 985 轮生成 × 8 个 rank。行记录中的时间单位为秒 |
| [rank_summary.json](rank_summary.json) | 恢复后与末段 | 每个 rank 的平均时长、生成量与最晚完成次数 |

同一步号的训练题目顺序不对齐，`history.csv` 只能比较区间趋势。提交时间来自对应事务文件的修改时间。它包括运行切换的间隔，无法直接当成训练内核耗时。

- `queries` 为发往检索器的查询次数，`posts` 为批量请求次数。`answer_count` 统计输出答案动作的轨迹，不判断正确性。
- `raw_*` 为原始势能差，`delta_*` 为乘以 α 的增量，`bonus_*` 为策略 token 上按段分摊的中心化信用，包含零值。`affected_tokens` 统计浮点非零位置，可能计入极小舍入误差。
- 旧分支在步 608 触发保护。旧分支步 601–608 的尝试均不在最终曲线中。最终链的这部分来自恢复后重新执行的分支。第 601 步起跨卡汇总探针的统计范围发生改变。
- `steps.csv` 附带的局部时间可能重叠。相加无法得到准确的整步耗时。完整训练与恢复说明见[审计记录](../docs/method-and-audit.md)。

## 完整性核对

在仓库根目录运行 `python -B analysis/verify.py`。脚本检查 [SHA256SUMS](SHA256SUMS)、原始与发布版的摘要关系、训练谱系、两侧评测记录及统计重算结果。CSV 保留导出时的换行，编辑器另存可能改变摘要。校验覆盖仓库内文件，无法替代对服务器原始模型和文本的独立复查。
