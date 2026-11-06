# 单独运行 Qwen3-14B Self-Consistency

本指南只覆盖个人 SC 实验。现有 `run_math500` 已支持 `--model-name Qwen/Qwen3-14B`，
不需要启动其他 baseline、反事实采集或 controller。本次仅检查现有入口并整理命令，未运行模型或测试。

## 1. 硬件选择

如果可以选择站外 GPU，单张 **A40 48GB、RTX A6000 48GB、L40S 48GB** 是值得优先试跑的候选，
不必为独立 SC 实验预约四卡服务器。这里是显存容量建议，不代表确认有即时库存或保证所有配置都可容纳。

[Qwen 官方模型卡](https://huggingface.co/Qwen/Qwen3-14B) 列出约 14.8B 参数。
按 BF16 每参数 2 字节估算，仅权重约 29.6GB，运行还需要 KV cache、临时张量和框架空间。
当前后端固定使用 BF16，所以单张 24GB 卡不足以完整加载未量化权重。
48GB 卡先从少量样本验证显存，不直接假定长上下文/大并发都能运行。

CloudLab 中若能较早拿到 A100 40GB，可先用单卡试跑当前 2×1024 配置；
V100 方案需要改为 FP16，并另外验证环境和显存，不能原样运行本指南的 BF16 方案。
换成量化模型属于另一种实验设置，应与组员约定后单独标注，不混称同一 BF16 结果。

## 2. 上机前

把项目和所需依赖迁移到服务器，在服务器上新建环境，不直接复制本地 `.venv`。
让当前后端使用 Transformers，先确认现有实现；vLLM 不是这个入口的命令行切换选项。

确认 GPU 型号和架构：

```bash
nvidia-smi
uname -m
```

环境安装好后确认 PyTorch 能使用 GPU：

```bash
.venv/bin/python -c 'import torch; print("CUDA:", torch.cuda.is_available()); print("GPU:", torch.cuda.get_device_name(0)); print("BF16:", torch.cuda.is_bf16_supported())'
```

当前依赖安装依据项目运行 manifest 中的版本记录和服务器驱动确定，不在未知服务器上直接套用本地 CUDA 安装命令。
如果是 GH200/ARM，需要使用对应架构的环境。若 GPU 不支持当前 BF16 配置，先调整后端精度再运行。

## 3. 先运行 3 道 debug 题

在项目根目录执行。`CUDA_VISIBLE_DEVICES=0` 只向当前进程开放一张卡，避免自动占用组员其他 GPU：

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m src.experiments.run_math500 \
  --model-name Qwen/Qwen3-14B \
  --thinking --start-index 0 --num-problems 3 \
  --num-samples 2 --max-new-tokens 1024 --seed 42 \
  --output-dir results/baselines/single_sc/qwen3_14b/debug_n2_t1024
```

这只运行 SC：每题采样两条，每条最多 1024 新 tokens，合计上限 2048，使用数学等价投票。
检查实际 GPU 占用、是否出现 CPU/disk offload、样本结束原因、答案覆盖、tokens 和耗时。
两条不同有效答案会并列弃权，N=2 的聚合能力有限；这个配置优先用于对齐既有 pilot。
如果大量样本仍截断，先在开发题上固定新的长度/预算方案，不根据正式 100 题得分挑配置。

## 4. 配置确认后运行 100 题

若继续沿用 2×1024：

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m src.experiments.run_math500 \
  --model-name Qwen/Qwen3-14B \
  --thinking --start-index 10 --num-problems 100 \
  --num-samples 2 --max-new-tokens 1024 --seed 42 \
  --output-dir results/baselines/single_sc/qwen3_14b/benchmark_n2_t1024
```

先完成 debug 再执行此步。正式题保持索引 10–109，模型、精度、prompt 和评分协议需与组内对齐。
日志会保存模型名和运行配置，14B 结果单独放置，不覆盖 0.6B 结果。
得到 CSV、summary、manifest、检查点后，报告 accuracy、截断/提取/弃权率、总 tokens 和 latency。
不要将 14B 的 SC 结果与 0.6B 的 Single 比较后归因为 SC 方法优势；同模型对照由组内共享或另行安排。

## 5. 参数含义及恢复

总上限为 `num_samples × max_new_tokens`；将样本数改为 4、单样本仍设 1024，会变成 4096-token 总上限。
若坚持总上限 2048，4 个样本就各为 512，这可能降低完整答案覆盖，应先开发集试跑。
SC 样本数与 counterfactual 的 K=2 是不同概念，本实验不采集 counterfactual 标签。

中断后沿用打印出的实际 CSV 路径，省略其他配置覆盖：

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m src.experiments.run_math500 \
  --resume results/baselines/single_sc/qwen3_14b/benchmark_n2_t1024/YOUR_RUN.csv
```

运行期间保持 src、模型 revision、依赖及数据版本不变。若出现显存不足，先停止排查，不将 CPU offload 的速度混作纯 GPU 推理速度。
正式 GPU 时间在 debug 后根据日志估计，不套用 RTX4060/0.6B 的耗时。
