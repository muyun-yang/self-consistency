# Branch：Chen 的单次动作接口

当前入口为 `src.methods.controller_branch.branch_action`。这是按 2026-11-10
提供的截图字段实现的适配；不训练 controller，不负责 K=2 调度，不调用共同收尾。
本次交接仅使用下面的函数入口，不需要旧 pilot 的 JSONL 调度脚本。

## 调用

```python
from src.methods.controller_branch import branch_action

outcome = branch_action(
    state, backend,
    action_budget=512,     # 例子：整个动作最多 512，不是每条分支 512
    num_branches=2,
    seed=43,
    temperature=0.6,
    top_p=0.95,
    top_k=20,
)
```

state 必需字段：`state_id`、`problem_id`、`prompt_ids`、`prefix_ids`、
`total_budget`、`spent_tokens`，与截图一致。
prompt_ids 必须包含原 chat template 的精确输入，prefix_ids 是选中轨迹的精确前缀。
不能将文本重新包装为 user 消息。spent_tokens 可以大于前缀长度，因为其中包括已丢弃分支等成本。

可选 question 用于与题目上下文相关的数学答案归一化，建议提供。
可选 enable_thinking、model_name、model_revision、tokenizer_fingerprint、generation_signature
会检查与 backend 是否匹配。只有最小字段时，模型/tokenizer 一致性由 Chen 的统一运行环境保证，
不能凭 token IDs 自动判断它们属于哪个模型。

backend 使用现有 TransformersBackend；需要 continue_from_state、tokenizer、模型身份等接口。
若总调度采用 vLLM，需要统一 backend adapter；不能把原始 vLLM 引擎直接传进此 HF 接口。

## 输出与成本

返回截图中的所有字段：

```python
{
    "state_id": "s001",
    "action": "branch",
    "status": "ok",
    "done": False,
    "final_answer": None,
    "finish_reason": "action_step_complete",
    "delta_generated_tokens": 400,
    "delta_inserted_tokens": 0,
    "delta_charged_tokens": 400,
    "total_charged_tokens": 912,
    "traces": [...],
    # 另附 problem_id、seed、latency_sec、selected_branch_index 等诊断信息
}
```

上例假设 state.spent_tokens=512、两个分支共生成 400。
预算实际分配取 min(action_budget, total_budget-spent_tokens)，再在分支间均分；
余数不用，某条提前 EOS 节省的额度不自动分给另一条。
EOS 计入、batch padding 排除，所有分支的消耗相加。当前动作不插入控制文本，inserted 始终为 0。

每条 trace 保存：

- branch_index：分支序号。
- generated_ids：该分支新增 token IDs。
- prefix_ids：原前缀 + 该分支新增 IDs，可用于下一步。
- raw_response、candidate_answer、finish_reason、has_thinking_end。
- 该分支 delta_generated_tokens、delta_inserted_tokens、delta_charged_tokens。

latency_sec 为本次生成耗时，不给并行分支伪造逐分支耗时。

## done 与统一收尾

- 唯一数学等价投票胜出、产生有效答案：done=True，finish_reason=answer_found。
- 全局预算耗尽而无答案：done=True，final_answer=None，finish_reason=budget_exhausted。
- 仅本次动作步骤结束而仍有预算：done=False。此时 Chen 的 wrapper 决定后续动作和轨迹，
  不是 Branch 自动调用 finisher；投票并列也不会在这里偷偷按 gold 选择。
- selected_branch_index 仅在有唯一投票输出时指向代表分支；无答案时为 None。
- 某条轨迹已 EOS 不等于整道题必须结束：wrapper 可以在剩余预算内决定 Restart 或 Stop。

wrapper 若选择 trace i，需要把下一轮 prefix_ids 设为 outcome.traces[i].prefix_ids，
**spent_tokens 必须设为 outcome.total_charged_tokens**，不能只加所选分支成本。
如果选中的 prefix 已包含 EOS，不能继续解码这条轨迹，应根据统一协议选择 Restart/Stop 等动作。

status=infeasible 的原因可能是前缀已有 EOS、总预算耗尽或不足以给每条分支分配一个 token。
总预算已耗尽时 done=True；其他不可执行情形 done=False，交 controller 选择其他动作。
这些状态不产生新的生成成本。finish_reason 值是本适配的约定，若 Chen 要求固定枚举可以再映射。

动作不读取 gold，不返回 correct；最终评分由统一流程执行。
K=2 由调用方用两个不同 seed 从同一个原 state 调用两次，不把两次结果投票。

## 检查状态

模拟后端测试在 tests/test_controller_branch.py；后端和独立入口测试也已执行。真实 Qwen3-14B 单 state/K=2 单步验证已通过，见 [交付说明](CHEN_BRANCH_HANDOFF.md)。
实验执行者可运行：

```bash
python -m unittest tests.test_controller_branch -v
```

本接口随独立 SC 仓库发布；CACTest 固定引用某个提交，更新后需同步其子模块指针。

## 独立单步运行

现在可以使用 `python -m src.experiments.run_branch_experiment` 从 Chen 的 state JSONL
独立运行 K=2 单步实验。它不自动收尾，不等同于 controller 完整解题。
详见 [实验入口区分与运行指南](BRANCH_EXPERIMENT_GUIDE.md)。

## 当前 controller 设置

2026-11-14 期中 PPT 描述的是一次 controller 选择动作、随后完成到最终答案；多轮选择是可选扩展。上面的下一轮说明只是 traces 的可复用方式，不要求 Chen 实现多轮 controller。

本模块不内置 finisher。若集成接口要求 action 自身返回最终完成的 outcome，则调用方仍需在本接口之后接共同收尾；仅本函数并不满足“每次调用必定返回最终答案”的合同。

HF 后端已支持 revision 参数；正式共享 states 应显式固定模型和 tokenizer 的完整 commit。generation_signature 包含软件/生成配置，因此变更环境时不能默默删掉 state 的身份字段绕过检查。
