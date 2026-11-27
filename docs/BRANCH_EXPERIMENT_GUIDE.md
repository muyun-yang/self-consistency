> 当前完整 action 已改为“自然分叉 → 基模选支 → 共同策略”，见 [Chen 交付说明](CHEN_BRANCH_HANDOFF.md)。
> 本页及 run_branch_experiment 仅为历史投票单步诊断，调用 branch_step_action；不要据此集成新版 action。

# SC、Branch 单步实验与 controller 实验的区别

## 三种入口不能混淆

| 用途 | 入口 | 输入 | 结束在哪里 |
|---|---|---|---|
| SC baseline | `python -m src.experiments.run_math500` | 原始数学题 | 完整采样、投票、评分 |
| Branch 独立单步验证 | `python -m src.experiments.run_branch_experiment` | Chen 的精确 token state JSONL | 每个 state 执行一次 Branch 步骤，K=2 分开记录 |
| 多轮 controller / 完整 counterfactual rollout | Chen 的统一 wrapper | 同一批共享 state | 后续选动作或共同收尾，直到整题结束 |

本次新增的是第二行。它不训练模型或 controller，不生成/修改共享前缀，不自动收尾，
也不会把 done=false 的中间结果直接算作整题答错。旧的 run_pilot_branch 是另一种状态格式，
不要用于 Chen 新的 prompt_ids/prefix_ids 接口。

## 输入准备

需要 Chen/状态负责人提供真实 JSONL，每行一个 state，必需字段：

```text
state_id, problem_id, prompt_ids, prefix_ids, total_budget, spent_tokens
```

prompt_ids 和 prefix_ids 必须是约定 Qwen3-14B 模型/tokenizer 生成的精确非负整数 ID 列表。
不得用截图中的省略号，也不能拿 0.6B 的 token state 标成 14B。
脚本不自行生成这些状态。建议同时提供 question、model_name、model_revision、
tokenizer_fingerprint、generation_signature、enable_thinking，以便检查身份并按题目归一化答案。
最小 state 没有身份字段时，只能依靠团队保证模型、tokenizer、thinking 设置一致，不能自动证明。

可选 `--evaluate` 要求每行含 gold_answer（仅供离线评分）。脚本会移除 gold 和其他非 state 字段，
只将允许的 state 字段传给动作。原始输出不含 gold 或 correct；评分另存文件。

## 在 14B 上运行

先安装本项目依赖、激活环境，从 SC 仓库根目录执行。使用 BF16 HF 后端，模型加载一次。

先做 1 个共享 state 的 K=2 smoke run：

```bash
python -m src.experiments.run_branch_experiment \
  --states shared/chen_states.jsonl \
  --output results/branch_step/smoke/outcomes.jsonl \
  --model-name Qwen/Qwen3-14B \
  --max-states 1 --action-budget 512 --num-branches 2 \
  --rollout-seeds 43 44 --temperature 0.7 --top-p 0.9 --top-k 20
```

检查成功后，运行全部共享 state，并可选评分：

```bash
python -m src.experiments.run_branch_experiment \
  --states shared/chen_states.jsonl \
  --output results/branch_step/k2/outcomes.jsonl \
  --model-name Qwen/Qwen3-14B \
  --action-budget 512 --num-branches 2 --rollout-seeds 43 44 \
  --temperature 0.7 --top-p 0.9 --top-k 20 --evaluate
```

这里 512 是整个 Branch 动作的新增总预算，两条分支各最多 256；不是每条 512。
如果 state 的全程剩余预算小于 512，动作会按剩余额度缩小分配。
每个 state 的 seed43 和 seed44 都从原始 state 出发，互不接续；两次结果不再投票。
num-branches=2 才是单次动作内部投票的分支数量。
后端如果是 vLLM，需要另行适配，不能直接使用这份 HF 运行脚本。

## 输出与解释

- `outcomes.jsonl`：Chen 格式 outcome，另有 rollout_id、seed 和 evaluator 版本；每条生成立即落盘。
- `outcomes.graded.jsonl`：只有 --evaluate 时生成。status=ok 且 done=true 才判最终答案。
  done=false 或 infeasible 时 correct=null，不能当作整题失败。
- `outcomes.manifest.json`：输入 state 文件哈希、实际使用模型身份、依赖、参数和源码哈希。
- `outcomes.summary.json`：完整结束后才有 complete=true，汇总成本、答案数、已结束/未结束次数；
  **不报告整题 accuracy**。correct_terminal_outcomes 只是已结束 outcome 中答对的数量。

脚本不覆盖文件、不自动恢复；中断时原始已生成记录保留，但 summary 可能为空。
重跑请选择新路径，不要直接拼接多次输出；汇总时按输入文件哈希、state_id/action/rollout_id 和配置识别重复。
summary.complete=true 表示这次单步采集全部完成，不表示每道题 done=true。
成本是每次调用所有分支的新增合计，已付费前缀不重复计入 delta。

**单步输出不能直接与 Single/SC 的 100 题准确率比较。** 获得完整解题准确率需要统一 wrapper
选择后继轨迹、继续动作/收尾，再对完整 episode 评分。本脚本用于确认 Branch 接口、成本和真实模型行为。

## 检查

```bash
python -m unittest tests.test_controller_branch tests.test_branch_experiment -v
```

上述测试使用模拟后端，不加载实际模型。相关 CPU 测试已通过，并已完成一次真实 A100/Qwen3-14B 单步 smoke；证据见 results/branch_step/cloudlab_smoke_20261127/。

## 固定版本及独立标签

`--revision 40c069824f4251a91eefaf281ebe4c544efd3e18` 固定模型和 tokenizer。
评分可用 `--evaluate --labels labels.jsonl`，按 state_id 读取独立 gold_answer；gold 不进入动作。
代码交付不要求 Chen 运行本脚本，直接调用 branch_action 即可。详见 [Chen 交付说明](CHEN_BRANCH_HANDOFF.md)。
