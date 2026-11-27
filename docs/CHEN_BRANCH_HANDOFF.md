# Branch action：给 Chen 的代码交付

本仓库提供可直接 import 的 Branch 动作，不要求接收方先跑独立 GPU 实验。
当前项目按期中 PPT：一次 controller 调用选择动作，随后由统一流程完成到最终答案；多轮 controller 不是本交付要求。

## 一次加载模型，按 state 调用

```python
from src.backends.transformers_backend import TransformersBackend
from src.methods.controller_branch import branch_action

# 整个采集/服务进程复用同一 backend，不要每个 state 重新加载模型。
backend = TransformersBackend(
    model_name="Qwen/Qwen3-14B",
    enable_thinking=True,
    revision="40c069824f4251a91eefaf281ebe4c544efd3e18",
)

outcome = branch_action(
    state, backend,
    action_budget=512,  # 所有分支新增 token 总额，而非每支额度
    num_branches=2,
    seed=43,
    temperature=0.6,
    top_p=0.95,
    top_k=20,
)
```

512 和 2 是示例协议参数，调用方可传其他合法值；K 次独立 rollout 由调用方调度。
公开函数原默认采样值仍为 0.7/0.9，正式集成请显式传团队约定值，避免默认设置混用。

## 已实现的行为

- 输入必需：state_id、problem_id、prompt_ids、prefix_ids、total_budget、spent_tokens。
- 直接延续原始 token IDs，不把推理前缀重新编码/重新包装 prompt；不修改输入 state。
- 等分 min(action_budget, 剩余全局预算)；预算余数不用，提前 EOS 节余不自动重新分配。
- 一次采样多条同前缀分支，结束 thinking 后才能提取答案；按数学等价分组投票，唯一最大组胜出，并列弃权。
- 所有分支都计费，包含丢弃分支和 EOS，不含 batch padding；历史成本只加一次。
- 返回 action/status/done/final_answer/finish_reason、各类 delta 和 total_charged_tokens，以及所有分支 traces。
- gold 不被 action 读取，correct 只在独立离线评分文件出现。
- HF backend 支持固定 revision；缺失 _commit_hash 时只对显式完整 commit 做回退，main/tag 不作回退。

question 建议保留，用于题目相关数学归一化。模型/revision/tokenizer_fingerprint/generation_signature 等可选身份字段如果存在会检查，不能删除字段来绕过不匹配。
此 backend 是 Transformers，不可直接换成原始 SGLang/vLLM 引擎；其他引擎须提供相同后端契约/adapter。

## 与共同收尾的边界（必须保留）

此函数返回 **动作阶段 outcome**，不内置共同 finisher。动作本身有有效答案或耗尽全局预算时 done=true；否则 done=false。
PPT 中“动作后完成作答”的完整 rollout，需要 Chen 的统一 wrapper 在动作后接收尾；若陈的接口要求 action 内部就保证最终 outcome，此模块还需被该 wrapper 封装，不能宣称本函数已经做了收尾。

对于多路径收尾，outcome.traces 包含每条分支的完整 prefix_ids、generated_ids、thinking/EOS 状态及候选答案；可以逐支接统一收尾再聚合，具体政策由全组协议确定，不能用 gold 选分支。
本动作返回 selected_branch_index 仅在当前投票已有唯一有效答案时有值；不能把 None 默认为“选第一支”。

剩余额度 = state.total_budget - outcome.total_charged_tokens。后续收尾的**所有分支**必须共享这份剩余额度，所有插入控制 tokens 也必须另行计费；历史前缀及动作成本不再次计入 delta。
若保留某条分支继续，prefix_ids 来自相应 trace；累计 spent_tokens 仍须包含所有分支成本，不是所选分支的长度。

## 接口例子及校验

- 完整字段说明：[BRANCH_CONTROLLER_INTERFACE.md](BRANCH_CONTROLLER_INTERFACE.md)。
- 原始精确 token state 例子：[examples/branch_smoke.states.jsonl](../examples/branch_smoke.states.jsonl)。该 state 没有 gold。
- 单步 CLI 及独立标签：[BRANCH_EXPERIMENT_GUIDE.md](BRANCH_EXPERIMENT_GUIDE.md)。无需运行它才能使用接口。
- 依赖范围：requirements.txt；真实 smoke 的核心固定依赖：requirements-branch-smoke.txt；完整 pip freeze 见证据目录。

本次交付时仓库全部 50 项 CPU 测试通过；不调用真实模型的相关测试入口：

```bash
python -m unittest tests.test_model_backend tests.test_controller_branch tests.test_branch_experiment -v
```

真实 smoke：Qwen3-14B BF16、1×A100 40GB、一个 Bowen 原始 state、rollout seeds43/44，每次两个分支各最多256。
两条 outcome 均 status=ok、done=false，每次新增512 tokens，总计1024；生成延迟约19.8秒。精确前缀及全部分支计费检查通过。
这是有限的单步接口/计费证据，不是全数据 action 准确率，也不表示共同收尾已实现。
原始结果、manifest、设备及环境：[results/branch_step/cloudlab_smoke_20261127](../results/branch_step/cloudlab_smoke_20261127/)。

## 本次交付的更新

固定 HF 模型/tokenizer revision；独立 labels.jsonl 离线评分；已有单步 Branch 主体及 traces 保持原契约。
此次交付不重跑/覆盖历史 Single/SC 结果，不包含云端账号、SSH 密钥、模型权重或大批轨迹采集数据。
CACTest 引用子模块固定 commit，必须同步 self_consistency 指针才能让总仓库读到本次代码。
