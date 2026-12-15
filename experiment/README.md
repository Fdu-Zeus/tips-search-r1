# Search-R1 + TIPS 实验源码

本目录对应一次 1,005 步训练的三个代码阶段。可离线检验核心计算、还原各阶段源码，并检查最终 NQ 评测的题目顺序。运行权重、优化器分片和原始轨迹仍在原实验环境，仓库没有可直接续训的授权文件。

## 先在 CPU 上检查

在本目录执行。第一条命令只需 Python 3.11 标准库，会核对最终 200 个源码与配置文件、两份历史补丁和清单，并编译检查 Python 源码。其余命令用于独立的 CPU 环境，已有 PyTorch 和 NumPy 时可跳过安装。

```bash
python -B snapshots.py
python -m pip install -r requirements-cpu.txt
python -B check_cpu.py
```

`check_cpu.py` 用合成张量运行实际 `tips.credit.assign`。为避免导入 Ray，它从归档 `core_algos.py` 的语法树中单独加载原 GRPO 函数。六项用例覆盖中心化信用和工具位置梯度、错误掩码拒绝、单条检索和零检索、冻结 Teacher 的别名概率、八个 rank 的模拟统计，以及训练配置和 480 个 ID。这个检查没有运行策略优化或 GPU 推理，也不会生成正式启动凭据。

## 查看各阶段

| 有效步数 | 代码提交前缀 | 变化 |
|---|---|---|
| 1–100 | `1ea82768ed17` | 从 Qwen2.5-3B Base 初始化，完整批量预检与独立恢复 |
| 101–600 | `b28f359f4367` | 从步 100 恢复，优化旧策略概率计算、CPU 检索、语料访问和 Teacher 加载 |
| 601–1,005 | `66b193031350` | 回到完整的步 600，修复跨卡统计和更新核查，最终评测 |

第二阶段还执行过步 601–608，旧分支在 608 触发停机，最后完整记录为 607。上表列最终链条，旧分支的这些尝试不叠加进 1,005 步。`tips/lineage.py` 校验停止记录、来源提交、Teacher、事务和父检查点。`operations/bridge.py`、`stage600.py` 和 `replay608.py` 保留迁移与诊断过程。

以下命令需要 Git，目标必须是不存在的新目录。每份补丁都直接从这里的最终版本还原。每次还原后会核对文件列表、文件哈希及 Python 语法。生成的目录是独立的源码副本，不含原服务器状态。

第 600 步版本的 `operations/cutover.py` 原来只供当时的指定主机与进程使用。公开版移除了主机名、进程编号、启动计数和运行尝试目录标识，并停用了发送终止信号的操作。该文件保留切换检查逻辑，供审阅历史流程。

```bash
python -B snapshots.py --extract 100 --to runtime/review100
python -B snapshots.py --extract 600 --to runtime/review600
```

[源码与许可说明](THIRD_PARTY.md) 记录了上游和改动。发布时将模板中的挂载路径改为相对路径，`env.sh` 使用当前 Python、系统编译器与 Git，`pin.py` 使用脱敏资产清单核验文件。评测根据当前源码目录定位文件，并固定 ID 文件哈希。`tips/` 下的算法文件按阶段原样保留。旧环境搭建脚本、临时补丁、原始日志、凭据和机器授权未入库。

## 从哪里读代码

| 文件 | 用途 |
|---|---|
| `configs/production.json`、`tips/launch.py` | 正式设置及其对 A1 模板的覆盖。`configs/formal.json` 是旧的未授权模板，只供历史测试使用 |
| `tips/events.py`、`tips/teacher.py` | 从实际 HTTP 检索动作构造状态，冻结同源模型，对各答案别名的 token 联合对数概率做 logsumexp |
| `tips/credit.py` | 终局 EM 做组内 GRPO。按问题和实际检索序号中心化 αΔΦ，将差值加到产生对应查询的动作段，工具输出不参与策略梯度。终端校正仅用于势能回报核对 |
| `tips/driver.py`、`tips/state.py`、`tips/limits.py` | 逐步更新、Teacher 版本、优化器计数、检查点事务和停机规则 |
| `support/dense_cpu_server.py`、`support/local_corpus.py` | E5 检索、Wiki18 偏移读取、缓存和历史查询重放检查 |
| `support/evaluate_route_a1.py`、`operations/results.py` | 最终导出验证、固定题目顺序、贪心评测与历史基线配对统计 |

正式配置为 64 个问题各 5 条轨迹，α 固定为 `0.015662371410197457`。每 200 次已提交更新刷新一次 Teacher，下一步开始使用。`configs/verification.json` 的两步切换仅供三步预检。训练计数配置中的 1,006 是循环边界，实际完成量按 Adam 更新和事务记录确定。

## 还原原实验所需环境

**训练软件。** 源归档记录 Linux、Python 3.11.9、PyTorch 2.4.0、Transformers 4.46.3、Ray 2.42.1、vLLM 0.6.3、FlashAttention 2.6.3、xFormers 0.0.27.post2、Triton 3.0.0、FAISS CPU 1.9.0.post1、tensordict 0.5.0。还需要匹配的 CUDA 工具链和驱动、OmegaConf、Hydra、NumPy、pandas、PyArrow、datasets、safetensors、requests、FastAPI、Pydantic、uvicorn、wandb 等。原环境继承了系统包，没有完整可移植的二进制依赖锁。`env.sh` 关闭联网下载和 W&B 上传。请在子 shell 中加载它，避免影响其他任务。

**资源门槛。** 原启动检查要求 8 张空闲 A100，每张可见 20,480 MiB，使用 cgroup v1、`nvidia-smi` 和 Linux 本地临时盘。延续运行检查工作盘可用空间大于 1,250 GiB，临时盘大于 24 GiB，检索服务加载时还需为索引和主机内存保留余量。这些数字是历史启动规则。

**资产准备。** 将从有权使用的原始归档取得的文件放在本目录的同级 `shared/` 下。完整 21 个文件的相对路径、字节数、SHA-256 和版本都在 [assets.reference.json](configs/assets.reference.json)。摘要用于校验本次输入，部分为本地计算。仅有同名公开数据集不足以还原相同的训练顺序和题目。

- `shared/models/{Qwen2.5-3B,e5-base-v2}/` 放官方 Base 权重、E5、对应分词器和配置。保留各目录的 `download_manifest.json`，其中包含 `revision`、`status` 和各文件的摘要。
- `shared/datasets/search_r1/nq_search/` 放预处理的 `train.parquet`、`test_500.parquet`、`eval_indices.json`。训练集审计记录 79,168 条唯一索引。评测从 500 条中按 `extra_info.source_id` 匹配 `configs/eval480.json` 的 480 条，逐一比对顺序。
- `shared/datasets/search_r1/corpus/` 放 Wiki18 JSONL 与配套 64 位偏移文件。`index/e5_hnsw64/` 放对应的 768 维内积索引。两目录保留下载清单，后者需要 `assembled_index.sha256`。不要混用语料和索引版本。

在具备这些条件的 Linux 环境中，以下分开的检查不会调用训练。第一项只解析正式配置，需要 PyTorch、NumPy 和 OmegaConf。后两项分别读取全部资产并建立本机时间戳锁、检查题目顺序。后者需要完整推理环境。

```bash
( source env.sh && CUDA_VISIBLE_DEVICES='' "$V" -B run.py plan preview )
( source env.sh && "$V" -B pin.py )
( source env.sh && CUDA_VISIBLE_DEVICES='' "$V" -B support/evaluate_route_a1.py --phase a1 --preflight --obs 512 )
```

## 训练和评测的恢复边界

1. `check.sh` 是原环境的完整 CPU 集成测试。除了数据和权重，还读取原 A1 的 ID 审计、历史 smoke 记录和父分支文件。公开版的六项检查不能替代它。最终版检索器会重放第一阶段第 80 步的动作与检索记录。
2. 首阶段的 `preflight.py` 执行真实批量的步 1、2，退出并由独立进程恢复到步 3。`operations/alignment.py` 与 `operations/verify_check.py` 检查动作坐标、掩码、梯度、Teacher 和恢复证据。首阶段 `operations/pipeline.py` 还依赖历史 A1 基线、预检日志和干净的独立 Git 工作树。
3. `formal.sh` 调用 `run.py formal`。最终阶段仅接受固定父分支、完整八卡分片、驱动状态、对应 Teacher 导出、历史验证与新运行目录。发布时替换过路径、Git 提交和本机时间戳，不能直接继承历史签章。完整续训需要原始源码、原运行目录及其可验证的旁证，不能只靠模型导出。独立新实验应在独立目录重新预检并建立新的运行记录。
4. `evaluate.sh` 只接受正式第 1,005 步导出，还要求对应配置、提交记录、完整权重、已运行的检索器与空闲评测卡。协议使用固定 480 题、种子 42、贪心、最多两次检索、每次 top 3、观察上限 512。历史比较读取独立 A1 归档，评分代码副本相同仍无法单独证明当时运行环境完全相同。
