# 职引招聘工作台

FastAPI、LangGraph 与 SQLite 实现的招聘核验工作台。岗位要求、候选人简历、核验运行、报告修订、人工待办和结单凭据均有服务端持久记录。公开演示使用合成简历，所有匹配结果由 HR 复核。

## Windows 本地运行

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 5188
```

打开 `http://127.0.0.1:5188/`。SQLite 文件默认位于 `data/recruitment.sqlite3`，项目 `.env` 不提交到代码仓库。

先在岗位看板新增或选择岗位，可以单份或批量导入 PDF、DOCX、UTF-8 TXT 简历。选择候选人后可用本地规则演示，或运行真实模型。核验策略可以选择单 Agent、固定多 Agent 和 Supervisor。默认使用 Embedding 检索，服务不可用时回退到 BM25。也可以选择 BM25、关键词或 RRF。

批次按候选人分别创建快照和运行。运行结果、结构化简历事实、匹配评分、疑点、追问、摘要和 Trace 会保存到 SQLite。HR 可编辑报告修订，确认结单并下载 Markdown 提纲及 JSON 凭据。服务重启后，运行记录和凭据仍可读取。失败任务在看板生成待办并支持单项重试。

Supervisor 将流程暂停等待人工补充时，岗位看板会提供「补充信息并恢复」，通过已保存的 LangGraph Checkpoint 在同一运行中继续。普通服务故障保留单项重试入口。新报告完成后，较早失败运行的提示不会遮住新报告。

## 模型与调用预算

根目录 `.env` 可配置 OpenAI-compatible Chat Completions 服务。模板见 `.env.example`。真实模型调用必须由用户在界面选择并确认。每次运行有最大调用次数、累计输出 Token 和总时限约束。默认最多 12 次模型调用、12,000 Token，单次模型输出上限默认 2,048 Token。

Embedding 配置使用独立的 SiliconFlow 地址、模型和 API Key。`.env.example` 默认填写 `https://api.siliconflow.cn/v1`、`Qwen/Qwen3-Embedding-0.6B`，`RECRUIT_EMBEDDING_API_KEY` 留空供用户填写。配置完成后工作台启用 Embedding 与 RRF，并通过 `/embeddings` 获取向量。向量按模型名和文本哈希写入 SQLite 缓存，重复文本会复用缓存。未配置或服务不可用时使用 BM25 回退。Embedding 服务可能单独计费。

正式工作流通过独立 stdio 子进程与自定义 MCP Server 通信。Server 只接收当前运行冻结的 JD 和简历快照，暴露岗位要求读取和简历证据检索工具。用户内容不会作为 MCP 指令执行。

## Docker Compose

```powershell
docker-compose up -d --build
docker-compose ps
Invoke-RestMethod http://127.0.0.1:5188/api/health
```

Compose 将 SQLite、LangGraph checkpoint 和向量缓存保存在挂载的 `data` 目录。通过 Docker Compose 启动前，先完成 `.env` 模型服务配置。备份时停止服务后复制 `data/recruitment.sqlite3` 及 SQLite WAL 文件，或使用 SQLite backup API。恢复前保留原目录副本。Docker Desktop 附带独立 `docker-compose.exe` 的环境可用上面的 `docker-compose` 命令。装有 Compose 插件的环境也可以使用 `docker compose`。

## 离线回归与评测

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m scripts.eval_recruitment --split all --suite all
.\.venv\Scripts\python.exe -m scripts.eval_recruitment --split blind --suite all
```

评测数据在 `data/evaluation/suite-v1.jsonl`，按岗位族隔离为 18 个开发样例和 12 个 held-out 合成样例。评测运行规则基线及三种编排，不调用真实模型。报告和逐题 JSONL 输出到 `data/evaluation/results/`。这组离线结果反映规则与编排契约，不能代表真实模型语义准确率。已有三组早期标注位于 `data/evaluation/gold-v1.json`。

API 文档位于 `http://127.0.0.1:5188/docs`。基础同步接口 `POST /api/review` 保持兼容。工作台使用 `/api/jobs`、`/api/candidates`、`/api/batches`、`/api/runs`、报告修订、确认和待办接口。
