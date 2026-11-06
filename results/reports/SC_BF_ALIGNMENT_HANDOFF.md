# Single / Self-Consistency 与 Budget Forcing 实验对齐说明

整理日期：2026-11-06。用于与 Yuetong 对齐 BF 和现有 Single / SC 实验。

## 1. 对齐到什么粒度

建议对齐到“逐题输入、评分和预算可核对”。各方法不需要产生相同推理过程；BF 插入 Wait 等操作是方法差异，应明确记录，而不是从所有方法中消除。

先用现有输出离线对齐评分，再检查 3–5 道题的输入，最后决定是否需要重新生成。只看总准确率相同，不足以证明逐题评分一致。

## 2. 已完成的本地参考实验

| 项目 | 现有设置 |
|---|---|
| 数据 | `HuggingFaceH4/MATH-500`，`test`，绝对索引 10–109（从 0 开始），100 题 |
| 数据 fingerprint | 历史 manifest：`960a7e2df80c3d26`；以 CSV 中的题目、unique_id、gold 共同核对 |
| 模型 | `Qwen/Qwen3-0.6B`，BF16，Transformers 后端 |
| 硬件 | 本地 RTX4060 |
| Thinking | 开启 |
| 采样 | `do_sample=True`，temperature=0.6，top_p=0.95，top_k=20 |
| Seed | 基础 42；每题调用 `set_seed((42 + absolute_index) % 2**32)` |
| Single | 每题 1 个样本，每样本最多 2048 新 tokens |
| SC | 每题 2 个样本，每样本最多 1024 新 tokens，同批采样 |
| 总预算 | 每题最多 2048 生成 tokens，允许提前结束；实际消耗另报 |
| 当前评分版本 | `math500-v4-coordinate-spans`，Math-Verify 0.9.0 |

| 结果 | Single | SC |
|---|---:|---:|
| 正确题数 / 总题数 | 57/100 | 40/100 |
| 样本截断率 | 39/100 = 39% | 127/200 = 63.5% |
| 最终弃权题数 | 39 | 58 |
| 平均实际生成 tokens / 题 | 1330.69 | 1743.52 |
| 平均生成耗时 / 题 | 109.59 秒 | 102.79 秒 |

历史生成运行的依赖记录：torch `2.6.0+cu124`、transformers `5.20.2`、datasets `5.1.0`、math-verify `0.9.0`。这些是已有运行记录，不是对所有新 GPU 环境的安装建议。

**复现限制：** 两个原始 `.run.json` 的 `model_revision` 都是 `null`，没有完整锁定模型与 tokenizer revision。不能据此声称历史运行支持精确的权重版本或逐 token 复现。未来实验应固定模型、tokenizer 和数据 revision，同时保存代码 commit、依赖版本及生成配置。

历史 manifest 标记生成时 evaluator 为 v2；本文件引用的 57/40 来自保存输出的 **v4 离线重评分**，没有为升级评分重新生成。

## 3. 输入 prompt：共享基础部分，保留方法操作

当前入口在 `src/backends/transformers_backend.py` 的 `_problem_inputs()`。只有一条 user 消息，没有显式 system 消息，正文为：

```text
Solve the following math problem step by step.

At the end of your response, write exactly one line beginning with
"Final answer:" followed by your final answer.

Problem:
{question}
```

正文经过 `.strip()`，题目使用 CSV 的 `question` 原文，不插入 gold。这里**没有要求输出 boxed**；evaluator 支持 boxed 不等于 prompt 要求 boxed。

```python
chat_prompt = tokenizer.apply_chat_template(
    [{"role": "user", "content": prompt.strip()}],
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=True,
)
inputs = tokenizer(
    chat_prompt,
    add_special_tokens=False,
    return_tensors="pt",
)
```

BF 应复用同一基础输入。抽查索引 10、11、12 等题时，比较 unique_id、完整 user 文本、渲染后的 chat prompt，最好比较 prompt token IDs。历史 CSV 记录 prompt token 数，但没有保存完整渲染文本和 prompt IDs；精确核对需用约定 tokenizer 重新渲染，不能假定历史 IDs 已有存档。

相同题目 seed 不保证不同 batch 布局或 BF 操作产生相同随机轨迹。

## 4. 共用评分入口

不要复制一套近似的评分逻辑。建议直接共享这些文件及其依赖：

- `src/evaluation/math500.py`：gold、数学答案提取、等价判断及投票。
- `src/evaluation/normalization.py`：格式归一化。
- `src/methods/self_consistency.py`：包含 thinking 未结束时不提取最终答案的处理。
- `src/experiments/rescore_math500.py`：从保存的响应离线重评分。
- `src/experiments/run_math500.py`：逐题记录与汇总，重评分脚本也依赖它。
- `requirements-eval.txt`：`math-verify[antlr4_13_2]==0.9.0`。

最省事的共享方式是发项目代码包或仓库快照，保留 `src` 包结构，不只发单个 `math500.py`。重评分入口还会导入实验依赖，不能仅凭安装 Math-Verify 就假定入口能运行。

评分口径：

1. Gold 直接保留数据集 `answer` 字符串并 strip，不用 numeric extractor。
2. 使用完整数学表达式提取和数学等价判断，含坐标、分式等格式处理。
3. Thinking 未结束的样本不拿思考中的答案参与投票。截断本身与无答案分开记录；截断但已结束 thinking 且有完整最终答案的样本，不应仅因截断标签自动判错。
4. SC 忽略缺失或不可解析答案，数学等价分组要求组内所有成员双向判等。选择唯一最高票组；最高票并列或无有效候选则弃权，不要求严格超过半数。
5. 错误和弃权都计入全部 100 题的分母。N=2 时，一条有效答案可以输出，两条不等价答案则弃权。

对 BF 的最终输出，应复用同一提取与判等流程，以及 thinking 结束判断。不要把 SC 的多样本投票强加给单条 BF 轨迹。

## 5. Token 与耗时口径

- 2048 是每题总上限，输入 prompt tokens 另记，不计入此生成预算。
- 生成计数包含第一个 EOS，排除 EOS 后的 batch padding；不能直接过滤全部 pad ID，因为 pad ID 可能等于 EOS。
- SC 无论答案正确、错误、缺失或弃权，所有样本的生成成本都计入。
- 建议 BF 将 Wait、强制插入的 `</think>` 等控制文本按实际 tokenizer token 数计入总预算，并分别记录“模型生成”和“控制文本”两项。二者相加报告 charged tokens，不把控制文本伪装成模型输出。
- 被丢弃但已实际生成的 tokens 仍计费；重试、分支或额外收尾如发生，也应进入该方法的总消耗。计数对象应明确，避免重复计算同一前缀。
- 同总预算上限不等于同实际 tokens 或 FLOPs。报告实际消耗；不同 GPU、不同精度的耗时不能直接当作方法加速比。
- 当前 Single/SC 延迟为生成调用耗时，不含模型加载。BF 的方法总耗时应包含全部生成调用，并注明是否另含控制逻辑开销。

## 6. 建议一起发送的原始结果

目录：`results/baselines/single_sc/benchmark/`。为方便定位，下面列出 basename，后缀按所列形式添加。

| 用途 | basename | 文件后缀 |
|---|---|---|
| Single v4 | `math500_thinking_start10_n1_t2048_seed42_20261026T124427Z_223dff49_rescored_62d8b7d9_rescored_7e9a009c` | `.csv`、`.summary.json` |
| SC v4 | `math500_thinking_start10_n2_t1024_seed42_20261026T154753Z_34c6613b_rescored_ae1ce27b_rescored_b76c079e` | `.csv`、`.summary.json` |
| Single 原始运行 | `math500_thinking_start10_n1_t2048_seed42_20261026T124427Z_223dff49` | `.run.json`、`.csv` |
| SC 原始运行 | `math500_thinking_start10_n2_t1024_seed42_20261026T154753Z_34c6613b` | `.run.json`、`.csv` |

CSV 已包含 `problem_id`（绝对索引）、`unique_id`、`question`、`gold_answer`、`responses`、`raw_responses`、样本答案、投票结果、正确性、逐题 seed、实际 token 数、结束原因和耗时。数组字段是 JSON 字符串，读取时使用 `json.loads()`，不要手工按逗号拆分。

## 7. 最小对齐验收步骤

1. 用共享代码及 Math-Verify 0.9.0 对以上两份 v4 CSV 离线重评，确认仍是 57/100 和 40/100。入口为 `python -m src.experiments.rescore_math500 <Single的CSV路径> <SC的CSV路径>`，不加载模型生成；会写出新的重评分文件。
2. 不只比总分：逐题比较样本提取答案、投票答案和正确性，检查是否存在“总分一样但错题不同”。
3. 抽 3–5 道题核对基础 prompt、题目 ID 和 tokenization；BF 的新增指令、Wait 插入与收尾操作单独展示。
4. 在独立开发题检查 BF token 账本，再冻结正式 100 题设置。不要按 10–109 的得分反复调整参数。
5. 汇总时按题目 ID 配对，报告准确率、答案覆盖、截断/弃权、实际 tokens 和明确口径的耗时。

## 8. 后续 14B 实验另建一组

57/40 是 **Qwen3-0.6B BF16** 的结果。当前计划申请 L4 来尝试 **Qwen3-14B 4-bit**，尚未完成云端运行或得到 14B 结果。

若组内选择 14B 量化方案，各方法还需统一量化 checkpoint 或配置（例如量化库版本、量化类型、计算 dtype、double quant 设置），并记录实际设备分配。不能把 BF16 与 4-bit 的结果差异归因于 BF / SC 方法，也不能混入同一组受控比较。

本文仅核对现有代码与保存产物，没有新增推理、测试或训练。个人交接内容是 Single / SC 及其共享基础设施；BF 设计与实现由对应负责同学推进。
