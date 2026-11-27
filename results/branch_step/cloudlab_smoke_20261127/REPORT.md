# CloudLab Qwen3-14B Branch 单步验证结果

已完成：1 个原始 Bowen state × rollout seeds 43/44，每次 Branch 含 2 条分支。
设备：CloudLab 节点 d8545-10s10505.wisc.cloudlab.us，4×A100 SXM4 40GB；本次只用 GPU 0。
模型：Qwen3-14B BF16，revision 40c069824f4251a91eefaf281ebe4c544efd3e18。
采样参数：temperature=0.6、top_p=0.95、top_k=20。

- 每次动作新增总预算 512 tokens，两条分支各 256。
- 两次均 status=ok、done=false、无 final_answer；总新增计费 1024 tokens。
- 每次历史成本 512，加动作 512，累计 1024/4096；两次独立采样不互相累加历史成本。
- 实测生成延迟合计约 19.80 秒，不含首次环境安装、模型下载和权重加载。
- 已核对输出 token 前缀与原 state 完全一致，所有分支新增 token 均计费。

本次仅验证单步接口、后端和计费，不含共同 finisher，不报告完整解题 accuracy。
下一步需要确认团队当前完整 rollout 协议和正式/语义 states，再补收尾并扩大采集。

部署目录：/proj/eecs6894-fall25-PG0/Muyun/branch14b
启动脚本：run_smoke.sh / prepare_and_smoke.sh；有限 smoke 任务已退出，无自动后续实验。

后端修复：Transformers 某些版本缺少 config._commit_hash；仅当 from_pretrained 显式传入完整 40 位 commit 时使用它作 model_revision 回退，浮动 main/tag 不作可信回退。
本地后端/Branch 相关 11 项 CPU 模拟测试通过。
