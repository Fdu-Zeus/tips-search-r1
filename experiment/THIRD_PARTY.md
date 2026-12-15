# 上游代码与归档范围

- `vendor/` 来自实验运行所用的本地 Search-R1 Route A1 分支，含随附的 verl 0.1 代码。归档内的 [Apache License 2.0](vendor/LICENSE)、[Bytedance 声明](vendor/Notice.txt) 和源文件原有版权头一并保留。第三方代码按各自所附的许可和声明使用。此处没有对其他代码或数据重新授予许可。
- 归档记录的 [Search-R1 参考提交](https://github.com/PeterGriffinJin/Search-R1/tree/598e61bd1d36895726d28a8d06b3a15bed19f5d3) 用于定位源流。A1 当时的本地主项目 HEAD 为 `bc880170b359f79414648faa7a5757e9a7833e8b`。工作树经修改，这两个标识都不足以证明运行代码与上游逐字节相同。
- 研究方法参考 [TIPS](https://github.com/ucsd-wang-lab-lm/tips/tree/c8687e37cf899f7c20234ca666e616ef9f39be72)。本实验在 `tips/` 实现本地冻结模型、检索势能差与分段信用分配。没有打包另一份 TIPS 仓库。
- 本地 A1 与 TIPS 集成涉及多轮生成和事件跟踪、GRPO 奖励入口、Ray 调度、FSDP 主机缓存与同步、策略梯度及跨卡统计。发布时在 `generation.py`、`main_ppo.py`、`ray_trainer.py`、`fsdp_utils.py`、`fsdp_workers.py`、`dp_actor.py`、`fsdp_vllm.py` 增加了来源注释。
- 三个阶段的历史本地 A1 版本还保留了 [Ray 工作进程环境变量传递](vendor/verl/single_controller/ray/base.py)、[GPU DTensor 权重同步记录](vendor/verl/third_party/vllm/vllm_v_0_6_3/dtensor_weight_loaders.py) 和 [GPU 性能记录及 KV 缓存限制](vendor/verl/third_party/vllm/vllm_v_0_6_3/worker.py)。这三个文件各新增一行来源注释，原始版权头和代码均保留。改动说明仅依据归档中可见的行为，无法据此确认个人作者或列尽本地 A1 相对上游的所有变化。
- 只保留实验所用的 vLLM 0.6.3 适配器，模块入口显式限制该版本。适配器保留了原有 vLLM、NVIDIA 等声明。移除未用搜索服务、其他版本适配器与无关示例配置。模型、Wiki18、NQ 文件、第三方 Python 轮子及历史结果原文不随此目录分发。
- [源码记录](history/sources.json) 包含三份源归档的 SHA-256 和提交号。每个阶段 `modifications` 记录本次发布整理前的文件哈希，其他入选文件保持归档字节。对应 `*.sha256` 记录发布后的文件哈希。前两个阶段的补丁所含第三方内容遵循相同的随附许可。
