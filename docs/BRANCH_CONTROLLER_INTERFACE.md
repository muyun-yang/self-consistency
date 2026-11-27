# Branch 当前接口

当前入口 `src.methods.controller_branch.run_action` 或 `branch_action`，完整合同及示例见 [CHEN_BRANCH_HANDOFF.md](CHEN_BRANCH_HANDOFF.md)。

执行：K条自然continuation → 同一基模小预算选支 → 原prompt与精确选中前缀交共同策略 → 返回共同策略最终outcome。

state必需字段仍为state_id、problem_id、prompt_ids、prefix_ids、total_budget、spent_tokens；question与模型身份建议保留。
新增必需调用参数shared_policy，由Chen实现/绑定共同prompt；接入同一个backend。新branch_action不是旧投票单步。

run_action(backend, state, action="branch", protocol={"delta":512,...}, shared_policy=..., seed=43)。
直接函数为branch_action(state, backend, shared_policy=..., action_budget=512, ...)。

输出保留共同策略的status/done/final_answer/finish_reason，delta合并整个动作的分支、选择和共同策略成本，total另包含历史spent一次。
traces分phase=branch/selector/shared_policy，只保留阶段、编号、结束标记和成本摘要，不返回推理正文、token IDs、prompt、中间state或嵌套共同策略traces。final_text及任意额外回调字段不透传；公开state_id仍为原始state。
分支和共同策略均使用上限，不强制填满；选择器无效时回退原前缀，所有已发生成本仍保留。

旧版投票单步显式为branch_step_action，只有诊断CLI run_branch_experiment继续使用它。历史GPU smoke不是新流程的GPU验证。
