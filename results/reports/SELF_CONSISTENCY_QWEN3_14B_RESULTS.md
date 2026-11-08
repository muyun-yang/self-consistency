# Qwen3-14B：Single 与 SC 结果（MATH-500 10–109）

2026-11-08 由 Bowen 在 RADIX 单卡 H200 上代跑。debug 和 SC 的命令与
[14B 运行指南](SELF_CONSISTENCY_QWEN3_14B_RUN_GUIDE.md)第 3、4 节相同；Single 同样的命令改为 1×2048。

## 设置

| 项目 | 内容 |
|---|---|
| 代码 | 本仓库 `1f4e87d`，运行时评分为 v4（`math500-v4-coordinate-spans`） |
| 模型 | `Qwen/Qwen3-14B`，BF16，thinking 开启。`run.json` 的 `model_revision` 为 null（0.6B 运行也是这样）；节点缓存里只有快照 `40c069824f4251a91eefaf281ebe4c544efd3e18` |
| 硬件与依赖 | 1× H200（141 GB），HF Transformers 5.20.2，torch 2.14.1，datasets 4.8.5，math-verify 0.9.0。完整环境见各目录的 `env_*.txt`；日志里没有 CPU/disk offload |
| 题目与种子 | MATH-500 第 10–109 题，seed 42（`per_problem_v1`）；debug 用第 0–2 题 |
| 预算 | Single 1×2048，SC 2×1024，每题总上限都是 2048 |

## 结果

v4 是运行时的评分；v5 是用 main（`508d856`）的 `rescore_math500` 离线重评。

| 运行 | v4 | v5 | 样本截断率 | 弃权率（v4 → v5） | 平均 tokens / 题 | 平均耗时 / 题 | 总用时 |
|---|---:|---:|---:|---:|---:|---:|---:|
| debug，第 0–2 题，2×1024 | 0/3 | 0/3 | 6/6 | 3/3 → 3/3 | 2,048 | 40.4 s | 2.0 min |
| Single 1×2048 | 36/100 | **44/100** | 52% | 64% → 55% | 1,599 | 41.9 s | 69.9 min |
| SC 2×1024 | 27/100 | **26/100** | 77.5% | 73% → 74% | 1,908 | 25.5 s | 42.5 min |

用 `1f4e87d` 的 v4 代码在本地重评三个 CSV，输出与节点上的 CSV 逐字节相同。
所以 v4 和 v5 的差别全部来自评分器。

同一组 100 题按题配对：

| | v4 | v5 |
|---|---:|---:|
| 两者都对 | 22 | 25 |
| 只有 Single 对 | 14 | 19 |
| 只有 SC 对 | 5 | 1 |
| 都不对 | 59 | 55 |

## v5 改变了哪些题

每题的新旧答案都记在 v5 summary 的 `rescoring_changes` 里。

- Single 多对 8 题：
  - v4 把 `**Final answer:** 4` 读成 `** 4`：第 42、77、107 题。
  - v4 把 `\text{Final answer: } 1.25` 读成 `} 1.25`：第 44、70、91、102、106 题。
- SC 少对 1 题（第 27 题）：
  - 两个样本的最后一行分别是 `**Final answer:** The math club's profit was \$78.` 和 `Final answer: \$78.`。
  - v4 把第一个读成 `** The math club's ...`，无法解析，不参与投票；只剩 `\$78.`，判对。
  - v5 去掉 `**` 后，整句参与投票。评分器认不出这句话等于 78，两票打平，按规则弃权。
- SC 第 102 题的投票结果从 `$(a + 5)(b + 2)$` 变成 `(a + 5)(b + 2)`，仍然判对。
- Single 的抽取率从 0.48 降到 0.45：答案写在标签下一行时，v4 把标签里的 `**` 当成答案，v5 返回空。

## v5 仍读不出的答案（这次没有修）

- 答案写在标签的下一行，例如 `**Final answer:**` 换行后写 `23`，或 `### Final answer:` 换行后写 `0.15`：
  - Single 3 个样本（第 39、47、53 题）；
  - SC 3 个样本（第 53、54、86 题）。
- 整句作答，例如 `The math club's profit was \$78.`：两次运行各 1 个样本（第 27 题）。
- 把这 8 个样本换成人工读出的答案，再用同一个投票函数：Single 44 → 48，SC 26 → 27。
  这只是估算，不是评分器的输出。
- 除此之外，抽到的答案全部和 gold 等价（Single 45 个样本、SC 42 个样本，例外只有第 27 题那句话）。

## 结论

- 在每题 2048 的总上限下，14B 的分数基本由截断决定：
  - Single 有 48 个样本自然结束，人工读答案全部正确；
  - SC 只有 27 题至少有一个样本写完，另外 73 题两个样本都被截断。
- 所以 SC 2×1024 低于 Single 1×2048，原因是每条 1024 不够 14B 写完，还看不出投票本身的效果。
  方向与 0.6B pilot 相同（57 比 40）。
- 交叉检查：Bowen 用 vLLM 在同样的题和预算下采的数据（`adaptive-restart`，每题 4 条），
  按同一口径（截断即弃权，v4）是 37.5%，与这里 Single 的 36% 一致。
  在同一份数据上，如果到预算时强制给出一行答案，是 81.5%。
- 指南已提醒：不要拿 14B 的 SC 和 0.6B 的 Single 比较。

## 文件

`results/baselines/single_sc/qwen3_14b/<运行>/`：

- `*.csv`、`*.run.json`、`*.summary.json`、`*.checkpoint.json`：节点上的原始输出（v4 评分），未修改。
  SHA-256 列在 `qwen3_14b/SHA256SUMS`，在节点上计算，拷回后逐个核对一致。
- `*_rescored_<id>.csv` 和对应的 `.summary.json`：v5 重评。
- `env_commit.txt`、`env_gpu.txt`（`nvidia-smi`）、`env_pip_freeze.txt`：运行环境。

重评命令（在仓库根目录运行；输出文件名带新的随机后缀，内容与存档一致）：

```bash
python -m src.experiments.rescore_math500 \
  results/baselines/single_sc/qwen3_14b/benchmark_n1_t2048/math500_thinking_start10_n1_t2048_seed42_20261108T025513Z_fc6df982.csv \
  results/baselines/single_sc/qwen3_14b/benchmark_n2_t1024/math500_thinking_start10_n2_t1024_seed42_20261108T040523Z_5646cd9e.csv
```
