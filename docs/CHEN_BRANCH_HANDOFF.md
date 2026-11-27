# Branch action：自然分叉、基模选择、共同策略收尾

这是更新后的完整 action 代码接口。流程为：原始精确 state → K 条自然 continuation → 同一基模用小预算选一支 → 把原 prompt、原推理前缀和选中 continuation 交给共同策略 → 返回共同策略最终 outcome。
不要求单独运行 GPU action 实验。共同策略的 prompt/作答规则由 Chen 注入，本仓库只负责实际调用与整条 action 的计费。

## Chen 的调用入口

```python
from src.methods.controller_branch import run_action

# backend 是已经加载的同一个 Qwen3-14B，不要为选择器/共同策略另建模型。
# shared_policy 可用闭包或 functools.partial 绑定 Chen 的共同 prompt/protocol。
final_outcome = run_action(
    backend,
    state,
    action="branch",
    protocol={
        "delta": 512,
        "num_branches": 2,
        "selector_budget": 256,
        "selector_max_new_tokens": 32,
        "min_shared_policy_tokens": 1,
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
    },
    shared_policy=shared_policy,
    seed=43,
)
```

也可直接调用 `branch_action(state, backend, shared_policy=..., action_budget=512, ...)`。
**新版 branch_action 必须传 shared_policy。** 不再静默返回旧版仅动作阶段结果。

`protocol.delta` / `action_budget` 是分支加选择器的生成/新增控制 token **总上限**，不是强制写满目标。
选择器子额度包含新增指令/chat 包装/候选标签控制 tokens 和选择输出；上面的 256/32 是可配置示例，不是固定实验结论。
先预留选择器控制+最大输出预算及至少1个共同策略 token，再将动作阶段的其余额度分给K支。
原 prompt/已生成历史及候选内容只是选择器复用 prefill，不再次计为生成/新增控制成本；这些输入仅在动作内部用于选择，不放入公开返回值。

## 自然 continuation，不强制写满或强制立即作答

分支仅传 max_new_tokens，使用模型原生 EOS 提前结束；不设置 min_new_tokens/min_length，不插入 Wait 或分支作答标记。
分支早停的节余全部留给后面的共同策略，不为了填额度强行继续，也不把分支答案直接当成整次action最终输出。
选择器是一次独立的非 thinking 选支请求，使用相同 backend/模型，要求输出0-based整数索引；不采用旧版数学投票来选路径。
选择器提示仅用于选择，不进入后续解题上下文；新增包装tokens在账本中单独计入。

若选择器输出不合法/越界：保留所有已发生的成本，回退到原始前缀调用共同策略，标记 action_stage_reason=invalid_selection_use_original_prefix，不默选第一支、不用gold。
若预算不足以分支及选择：跳过该阶段，原前缀及全部实际剩余额度仍交共同策略。只有全局剩余额度为0时无法调用共同策略，返回budget_exhausted。

## 共同策略接口：由 Chen 实现/绑定 prompt，本 action 负责调用

```python
def shared_policy(state, backend, *, max_new_tokens, seed):
    # state: gold-free 中间状态（同样的精确token字段）
    # backend: 与分支/选择器完全相同的基模实例
    # max_new_tokens: 整个共同收尾可花的全部剩余预算，含新增控制tokens
    # 在这里使用全组共同 prompt，自然推理和作答；这是上限，不强制写满。
    # 返回下面约定的最终 outcome。
    ...
```

无需 Chen 再在 action 外重复调用一次：`branch_action` 已调用该回调，最终返回值就是共同策略的最终结果，并合并整次费用。
回调参数：state 包含 state_id、source_state_id、problem_id、question、prompt_ids、prefix_ids、total_budget、spent_tokens、remaining_tokens、finish_reason、has_thinking_end、模型身份等；不含gold/correct。
中间state_id根据新内容生成；source_state_id保留最初state的ID，公开action返回state_id恢复最初ID，便于counterfactual关联。
选中上下文严格为原prompt_ids + 原prefix_ids + 选中分支原始generated_ids，不decode/re-encode，不包含其他候选或选择器对话。
选中支若已EOS/完成，回调可以接受现有答案、返回0新增成本；若要进一步生成，应由共同策略自行按统一规则构造合法上下文，不对含EOS的state盲调continue。

共同策略返回必需字段：

```python
{
    "status": "ok",
    "done": True,
    "final_answer": "...",  # 没有有效答案时可为None
    "finish_reason": "...",
    "delta_generated_tokens": generated,
    "delta_inserted_tokens": inserted,
    "delta_charged_tokens": generated + inserted,
    "total_charged_tokens": state["spent_tokens"] + generated + inserted,
    "traces": [...],
    # 可附内部诊断字段；公开action仅保留合同指定的最终字段和成本。
}
```

成功回调必须返回整个rollout完成的done=true；不能把另一个中间步骤伪装成最终结果。提前EOS可留下未使用额度。
回调的delta仅计算共同策略阶段，且总成本不得超过max_new_tokens。新插入共同prompt/控制tokens须计入inserted并从剩余额度扣除，不能把max_new_tokens全部给生成后再额外插入。
回调若异常或计费/完成合同不合法，调用直接报错，不能当成正常已完成样本。

## 公开action最终输出

公开返回只保留共同策略的status/done/final_answer/finish_reason，以及本动作生成的身份、成本、预算、阶段与latency_sec元数据；action="branch"、state_id为原始ID。
采用明确字段白名单，不透传共同策略的final_text、推理正文、原始输出或任意额外字段。final_answer应由共同策略提供已提取的最终答案。
公开delta合并全部分支、选择器和共同策略；total_charged_tokens=原spent_tokens+公开delta。
traces按phase=branch/selector/shared_policy只保留简要阶段记录：阶段、分支/选择编号、生成上限、结束标记和成本。共同策略的嵌套traces不透传，不返回推理文本、token IDs、prompt或中间state。额外提供selected_branch_index、action_stage_reason、action_stage_*成本、shared_policy_budget和阶段seeds。
完整推理前缀仅用于内部选支和共同策略调用，本动作不自动保存推理正文到磁盘，也没有公开返回详细推理的开关。

预算恒等式：

```text
C原历史 + 所有K支生成 + 选择器新增控制与生成 + 共同策略新增控制与生成 <= B
```

被丢弃的分支及选择器输出也计费；选中支的prefix长度不能代替spent_tokens。输入state及其嵌套列表不被修改。

## 代码位置与旧入口区别

- src/methods/controller_branch.py：新版 branch_action / run_action 对外接口。
- src/methods/branch_rollout.py：分支、选择器和共同策略调用及计费验证。
- src/backends/transformers_backend.py：原生EOS、精确token continuation，支持固定revision。
- tests/test_branch_rollout.py：纯CPU模拟全流程及错误/预算/早停检查。

历史投票单步显式改名为 branch_step_action；旧 run_branch_experiment CLI继续调用此诊断入口，不是新版完整流程。
SC baseline及其数学等价投票不变。历史A100 smoke只验证旧单步；不能拿来声称新版选择器/共同策略已在真实GPU验证。
本次完整仓库64项CPU测试通过，不运行GPU。共同策略真实prompt由Chen提供，集成时还需保证同一模型/tokenizer及环境。
