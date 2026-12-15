# 实验记录与校验

[run.json](run.json) 汇总三段训练、23 个检查点、末次模型导出和评测摘要。最终曲线按 1–100、101–600、601–1,005 步拼接。[逐步数据](../steps.csv)只含这条训练链。`run.json` 内的 `series` 是历史 GRPO 的评测记录，原始发布包含 TIPS 第 1,005 步评测。第 335、670 步使用相同的固定题协议另行[补评](../milestones/)，各自有独立的权重和评测记录。

| 核对项 | 对应文件 |
| --- | --- |
| 正式批量、Teacher 切换与独立恢复 | [verification.json](verification.json) 包含三步梯度与掩码检查、资源峰值及两个运行阶段 |
| 训练配置与输入版本 | [config.json](config.json) 和 [resolved.json](resolved.json) 对应最后一段运行。[assets.lock.json](assets.lock.json) 给出模型、分词器、NQ、Wiki18 和索引等 21 个文件的相对名称、字节数及摘要 |
| 检索服务 | [dense_cpu_ready.json](dense_cpu_ready.json) 给出索引参数、线程数、镜像哈希和资源记录。[retrieval_validation.json](retrieval_validation.json) 对照 280 次历史查询的串并行结果 |
| 切换与恢复 | [prior_lineage.json](prior_lineage.json) 和 [lineage.json](lineage.json) 分别记录第 100、600 步的切换。[verified_import.json](verified_import.json) 保存第 600 步检查点及 Teacher 导出的文件摘要 |
| 旧分支停机 | [prior_status.json](prior_status.json) 的最后完成步为 607。[prior_stop_608.json](prior_stop_608.json) 记录第 608 步已执行优化器后触发保护。[probe_replay.json](probe_replay.json) 使用假定概率比为 1 的回放。旧分支 601–608 步未纳入最终曲线 |
| 最终检查点与模型 | [commit.json](commit.json) 记录第 1,005 步八个训练分片及驱动状态摘要。[weights_check.json](weights_check.json) 是另行核验的模型导出结果，包含 14 个权重分片在内共 23 个文件，合计 13,604,378,990 字节 |
| 固定题评测 | [eval480.json](eval480.json) 原样保留 480 个唯一题目 ID 和顺序，与 [manifest.json](manifest.json) 一致。[metrics.json](metrics.json) 和 [baseline.json](baseline.json) 对应 TIPS 和历史 GRPO。[scorers.json](scorers.json) 仅确认评分器副本哈希相同，历史运行时加载版本仍无法确认 |

## 摘要怎么核对

[source-digests.json](source-digests.json) 登记 18 份来源记录。其中 9 份原样保留，另 9 份按字段去除机器位置、服务标识、审批信息或本地文件元数据。清单不包含另行汇总的 `run.json` 和模型核验记录 `weights_check.json`。

- `published_sha256` 对应本目录同名文件的字节内容，`verbatim` 表示与原件完全一致。文件应保留 LF 换行。
- `source_sha256` 对应脱敏前的原件。跨文件引用使用原件摘要，例如 `commit.json` 中的 `config` 对应 `config.json` 的 `source_sha256`。[评测对照](../comparison.json) 的 `sample_hash` 可直接与 `eval480.json` 的文件摘要比较。
- `weights_check.json` 中的 `manifest_sha256` 对应 `run.json` 中的 `final.export` 按原字段顺序、两空格缩进、无结尾换行序列化后的 SHA-256。训练检查点与推理导出的清单各自独立。

本目录仅提供核验材料。未附训练或评测正文、检索文本、逐轨迹输出、模型权重和优化器状态。方法与判读限制见[训练审计](../../docs/method-and-audit.md)。
