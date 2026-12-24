# 简历项目经历草稿

## 职引招聘 Agent 工作台｜多智能体招聘核验系统

**技术栈** Python、FastAPI、Pydantic、LangGraph、MCP、SQLite、HTTPX、DeepSeek v4.1 Flash、Qwen3 Embedding、Docker Compose

- 面向 HR 简历初筛和面试准备场景，设计 Supervisor 编排流程，接入简历解析、硬性条件核验、证据核验、匹配评分、面试准备和结单摘要 Agent。LangGraph 校验阶段顺序并持久化运行 Trace。
- 实现 Python MCP Server/Client，提供岗位要求读取与简历证据检索。按冻结的岗位和简历版本运行 BM25、Embedding、RRF 检索，并在服务端校验引文 ID 和来源范围。
- 构建岗位与候选人版本、批次运行、SQLite Checkpoint、人工待办、恢复和结单凭据流程，支持工作台查看逐 Agent 进度、报告、分项评分和原文引用。
- 处理长简历模型输出截断，增加阶段化错误诊断、一次预算内格式重试和引用原文回退；补齐学历、资格证及每周到岗等硬条件表达识别。
- 使用匿名合成数据开展检索与流程评测。v3 的 12 条 Supervisor + Embedding 样例中，状态一致率 91.7%、必要引用集合匹配和溯源 100%；按原标签硬条件状态一致率 83.3%，争议标签另行复核。同样例 6 条三编排对照中，三者状态与引用均为 6/6 匹配，Supervisor 用量 24,710 Token，单 Agent 为 6,997 Token。v2 检索集 12 例中，Embedding/RRF Recall@5 为 100%，BM25 为 95%。38 项自动化回归通过。

v3 全量 Supervisor 评测共消耗 46,692 Token，P50 耗时约 44 秒。六例同样例对照没有显示 Supervisor 质量优势，且 Token 用量和耗时更高。标签复核由项目执行方完成，仍需外部标注者复核，问题针对性也需扩大样本评审。数据来自小规模合成集，不代表真实招聘总体准确率。
