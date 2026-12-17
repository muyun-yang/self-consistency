# SC 最终实验补充

## 已完成：无需 GPU 的保存输出分析

运行脚本：`scripts/analyze_sc_diagnostics.py`。
输出目录：`results/sc_diagnostics_20261216/`。

1. 复核原始记录、题目顺序、评分代码 hash 与原始分数。
2. 统计 thinking 结束、答案提取、数学解析、无有效答案和平票。
3. 在同一份采样结果上比较 first stored sample、有效候选的字符串投票、
   数学等价投票和 gold oracle coverage。
4. 仅移除孤立答案末尾的 `<|im_end|>` / `<|endoftext|>`，做单独敏感性分析。
5. 输出原自动分数的 Wilson 区间、清理前后差值的配对 bootstrap 区间
   （2000次，seed42）、逐题复核表；不修改任何原始生成文件。

原始三预算分数仍是 0.5% / 3.0% / 33.5%。末尾控制标记清理后的
post-hoc diagnostic 是 0.5% / 11.5% / 45.5%。这不是新的 GPU 生成，
也不是人工审核后的正确率。要比较修复后的全组结果，必须给所有方法
按统一规则重评保存的输出，而不是只把 SC 的分数换高。

原始规则下没有题目因数学投票平票而弃权；主要是没有可解析候选。
first stored sample 只有 B/2 路径预算，不能冒充 full-budget Single。
oracle 利用 gold，只是诊断上界，不能部署。

复现时使用独立 CPU audit 环境，不改模型运行环境：

```bash
python3 -m venv .venv-audit
source .venv-audit/bin/activate
python -m pip install -r results/team_train200_sc/evidence/requirements-audit.txt
python scripts/analyze_sc_diagnostics.py
```

如果已经有匹配依赖，直接运行即可。脚本不会下载 tokenizer 或模型权重。
统计区间反映这份题单内的题目重采样，不包含多生成种子的不确定性、
模型预训练污染、评分器语义误判或 post-hoc 选择偏差。

## 最有价值的新增 GPU 对照：同题同预算 N=1

现有 runner 已支持 `--num-samples 1`，无需改生成器或原评分器。
先优先补 B=4096 的 full-budget Single；有时间再补 1024、2048。
继续固定 Qwen3-14B BF16、L40S、同模型/题单/prompt/评分器、seed42、
两题一批。样本并行数量随 N 改变是方法布局的组成部分；不能声称第一条
轨迹与 N=2 的第一条采样逐 token 相同。

下面默认只预览，不提交 GPU：

```bash
cd /path/to/CACTest/self_consistency
source .venv-modal/bin/activate
bash scripts/run_sc_single_followup.sh 4096 --plan-only
```

确认 Modal 有可用额度且选择 L40S 后，由你提交：

```bash
bash scripts/run_sc_single_followup.sh 4096 --submit
```

看到 `CLOUD SUBMITTED` 后可以断开本机，按终端打印的 run ID 下载。
`summary.json complete=true` 且完整200条记录才能加入论文。

依次补其他两个预算（每次命令分别提交一个完整任务）：

```bash
bash scripts/run_sc_single_followup.sh 1024 --submit
bash scripts/run_sc_single_followup.sh 2048 --submit
```

可只做4096，不要为凑表格在额度不够时并行提交三组。当前补充工作没有
提交任何这些 GPU 任务。也没有为 N=1 编造结果。

## 暂时不优先做

N=4 大扫参、扩大题数、更大模型或改 answer reserve。先解决已知评分
接口问题和同批题 Single 对照。强制作答/answer reserve 会改变方法协议，
必须是单独标注的 ablation，不能悄悄加到当前 SC 主结果里。
