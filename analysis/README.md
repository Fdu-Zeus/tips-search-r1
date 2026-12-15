# 离线复核

在仓库根目录使用 Python 3.11 或更高版本，无需安装依赖、连接网络或加载权重。第一条命令核验发布清单、训练谱系、原始记录引用、逐题统计、历史时间窗、同分题组、三个检查点和四张图。第二条命令运行正常及异常输入测试。

```bash
python -B analysis/verify.py
python -m unittest discover -s tests -v
```

若要重建 [配对统计与训练摘要](summary.json) 和 [六个 Teacher 区间](teacher_blocks.csv)，运行 `python analysis/reproduce.py`。脚本从 [results](../results/) 中读取下列文件，原始评测和训练记录保持不变。

| 数据 | 检查内容 |
| --- | --- |
| `paired_480.csv`、`comparison.json` | 题号唯一性、固定题序的 SHA-256、二值逐题得分、两侧检索次数、配对计数和已记录评测参数 |
| `steps.csv` | 连续 1,005 步，每步 64 题 × 5 条轨迹，Adam 步数、学习率、参数探针、检索分布、Teacher 版本、原始与缩放信息增量的一致性 |
| `windows.csv`、`training.json` | 从逐步记录重算全程、每 50 步及最后 5 步的窗口值 |
| `rank_times.csv`、`rank_summary.json`、`performance.json` | 从第 600 步恢复时的版本与偏移，后续 405 步每轮生成的 8 个 rank 记录与末位计数 |

## 答对 3 题的差距有多大

固定 480 题按题号配对，差值为 TIPS 得分减历史 A1 得分。两者都正确 197 题、都错误 244 题，仅 TIPS 正确 21 题，仅 A1 正确 18 题。净差 3 题，折合 **+0.625 个百分点**。

- **精确双侧 McNemar 检验。** 在差异方向对称、题目独立的原假设下，39 题中的单侧胜数服从二项分布 `Binomial(39, 0.5)`。将较小尾概率乘以二，截在 1 以内，得到 p = 0.749259。
- **配对 bootstrap 的 95% 百分位区间。** 每次等概率、有放回地抽取 480 个题号。每次抽取保留同一道题的两个得分，差值 −1、0、+1 的频数为 18、441、21。多项式 `(18 + 441x + 21x²)⁴⁸⁰` 中第 j 次项的系数为净差 j−480 的有序抽样数。用整数递推直接计算完整分布，取累计概率首次达到 2.5% 和 97.5% 的两个分位点。得到净差 −9 至 +15 题，即 **[−1.875, +3.125] 个百分点**。不需要随机种子或 Monte Carlo 模拟。

固定题集上这两份存档的差值是已知的。区间只刻画把题目视为独立同分布样本时的抽样不确定性，未覆盖训练随机种子、题间关联、历史运行环境和检索服务差异。区间包含零，不能据此确认 TIPS 提高了 EM，也不能据此断言两种方法等效。复核直接使用归档得分，未对模型原始回答重新评分。

## 聚合口径与日志边界

- `em` 和 `answers` 以轨迹数为分母。`queries` 按实际执行计数，等于一次检索轨迹数加上两倍的二次检索轨迹数。`valid` 以实际检索数为分母，过滤空白与指定占位词。该数值无法判断语义质量。
- `delta_mean`、`delta_abs_mean` 按实际检索次数加权。`signal_fraction` 以参与损失的模型 token 总数为分母，分子为记录的非零过程信用 token 数。`bonus_abs_mean` 也按模型 token 加权。`grad_mean` 在更新步之间等权。
- Teacher 在每 200 次提交后切换。第 200 步仍使用版本 0，第 201 步使用版本 200。末段版本 1000 只覆盖最后 5 步。第 1 步的实际学习率为零，Adam 计数前进，参数探针变化为零。
- 10 条 `no_segment_credit` 告警全部在第 600 步恢复之后。另以每步 `bonus_abs_max ≤ 10⁻¹²` 检视全程，有 24 步满足条件，其中 14 步早于此次恢复。此阈值仅用于离线诊断，保留所有原始告警和轨迹。浮点残差也会被计入非零 token，不能将非零比例直接解释为有效梯度贡献。


## 分析文件与重建顺序

在项目根目录运行以下命令会以现有导出记录为输入，重新生成分析文件。若只希望核验结果，使用各统计脚本的 `--check` 或 `python -B analysis/verify.py`。

```bash
python -B analysis/reproduce.py
python -B analysis/diagnostics.py
python -B analysis/milestones.py
python -B analysis/figures.py
python -B analysis/report.py
python -B analysis/explorer.py
```

- [diagnostics.json](diagnostics.json) 按查询、前三篇文档的顺序与可见答案串覆盖展开。两侧都检索一次，不能将生成轮数当作检索次数。每种划分各自覆盖 480 题，不同划分之间有重叠。
- [history.json](history.json) 汇总两个训练序列在相同窗口的各自 EM 和题目交集。绘图的滑动平均从第 50 步开始。题目不同，训练窗口不用于配对检验。
- [report.py](report.py) 是本次归档的定稿排版脚本，文字针对该次记录撰写。用 Chrome 打开 HTML 后按 A4、100% 比例、无边距、无页眉页脚、勾选背景图形打印即可生成 PDF。
- [explorer.py](explorer.py) 将数值和题号嵌入自包含 HTML，用于离线筛选。[export_diagnostics.py](export_diagnostics.py) 可在持有两次原始评测目录时以 `--tips` 和 `--a1` 指定输入，核对输入摘要并将诊断 CSV 写入标准输出。仓库仅提供导出的字段。


## 补评与检索信用

- [三个检查点](milestones.json)含三个进度点的逐题配对、同一模型跨步由错转对和由对转错的题数，以及三次答对模式。键名的三位数字依次对应 335、670 和 1,005 步，1 表示正确。每一对检查点都在同一批 480 题上计算，不把三个时点当成独立样本。多次检验未作多重比较校正。
- [同分题组分析](../docs/credit-evidence.md)按训练题组统计双向检索信用。[离线检查](validate_credits.py)直接核对已发布的匿名计数、实例、逐步汇总和预检结果。有权访问原始记录时可以用 `python analysis/credit_groups.py RUN_V1 RUN_C100 RUN_C600` 重新提取，按时间顺序传入三个各自含 `turns/` 的运行目录。
- [中间评测入口](evaluate_intermediate.py)和[任务调度](run_intermediate.py)对应原实验环境的两次只读推理。运行前需要原始 Actor、已提交的训练记录、对应的历史结果以及验证过的检索服务。见[补评说明](../results/milestones/README.md)。
