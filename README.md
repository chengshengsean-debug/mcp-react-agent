# MCP ReAct Agent｜基于 MCP 多服务架构的 LangGraph 智能助手

**全栈工具调用型 AI 助手：通义千问 + LangGraph ReAct 智能体 + MCP 工具服务 + FastAPI + Vue 3。**
用户用自然语言提需求，智能体自动拆解步骤，调用合适的工具（天气查询、文件写入、地图导航），最后返回结果。

[![CI](https://github.com/chengshengsean-debug/mcp-react-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/chengshengsean-debug/mcp-react-agent/actions)

`Python` `LangGraph` `MCP` `LangChain` `通义千问 / DashScope` `FastAPI` `Vue 3` `Vite` `pytest`

![界面截图](docs/screenshot.png)
<sub>界面截图：一次请求触发两次工具调用（`get_weather_tips` → `write_file`），并显示工具标签和耗时。截图使用下文的离线测试模型，回复文字是脚本生成的，工具调用是真实的 MCP 调用。</sub>

---

## 项目简介

**做了什么**：用户用自然语言提需求，比如“查一下北京天气并保存成笔记”。智能体按 ReAct 循环（思考 → 调用工具 → 观察结果 → 再思考）自动拆解任务，依次调用天气查询、文件写入、高德地图等工具，最后给出答案。

**技术亮点**
- **MCP 多服务架构**：每个工具都是独立的 MCP Server，统一在 `servers_config.json` 里注册。新增工具只需加一行配置，主链路代码不用改；某个服务没配置或挂掉时自动跳过，不会拖垮整个智能体。
- **两个自研 MCP Server**：
  - 天气服务：对接 OpenWeather，用 httpx 异步请求，超时、404、5xx 都转成可读的错误信息返回给模型，工具调用不会直接崩溃。
  - 文件写入服务：带路径沙箱（防止 `../` 目录穿越）和大小限制。
- **推理链路稳定性**：通义千问开启流式输出时，多步工具调用会在 LangGraph 内部报索引错误，改为非流式调用后解决；同时设置递归步数上限防止死循环调用工具，并给请求加超时。
- **会话隔离**：每个浏览器生成独立的 `session_id`，作为 LangGraph checkpointer 的 `thread_id`，不同用户的上下文互不串扰；同一会话的请求加锁顺序执行，不同会话可以并发。
- **FastAPI 后端**：提供 `/chat`、`/health`、`/sessions` 接口，错误分级返回（422 / 502 / 503 / 504）。
- **Vue 3 前端**：Markdown 富文本渲染（禁用 HTML，防 XSS）；接口异常分“警告”和“错误”两级并提供重试；显示本轮调用的工具和耗时；支持新建对话。
- **测试**：19 个 pytest 用例离线运行，不需要 API Key。端到端测试真实启动 MCP 子进程、跑完整 ReAct 循环（只把大模型换成脚本化的假模型），验证多步工具链、会话隔离（含 50 个并发请求）、错误映射和死循环保护。

---

## 系统架构

```mermaid
flowchart LR
    U[Vue 3 聊天界面] -- "POST /chat {message, session_id}" --> API[FastAPI]
    API -- "thread_id = session_id" --> AG[LangGraph ReAct 智能体]
    AG <--> LLM[通义千问 DashScope]
    AG --> CK[(Checkpointer<br/>按会话记忆)]
    AG -- 工具 --> MC[MultiServerMCPClient]
    MC -- stdio --> W[天气 MCP 服务<br/>OpenWeather API]
    MC -- stdio --> F[文件写入 MCP 服务<br/>沙箱 output/]
    MC -- SSE --> M[高德地图 MCP 服务<br/>可选]
```

**ReAct 循环**：大模型选择工具 → `ToolNode` 通过 MCP 执行 → 结果回到对话中，循环直到大模型给出最终答案或达到步数上限。

## 关键工程决策

| 问题 | 解决方案 |
|---|---|
| 各工具协议不一致，难以统一维护 | 所有工具统一走 MCP，`servers_config.json` 是唯一的注册表（支持 stdio / SSE 和 `${ENV}` 变量替换），新增工具不改智能体和接口代码 |
| 一个工具服务挂掉或未配置，整个智能体不可用 | 逐个加载工具服务，失败只记录日志并在 `/health` 中报告，其余工具照常工作 |
| 流式输出导致多步工具调用报错 | 使用 `ChatTongyi(streaming=False)`；接口本身按整条回复返回，不损失功能 |
| 模型可能无限循环调用工具 | `recursion_limit` 加请求超时，分别映射为明确的 422 / 504 响应 |
| 不同用户看到彼此的上下文（初版共用一个 `thread_id`） | 前端生成 `session_id` → LangGraph `thread_id`，每个会话一把 `asyncio.Lock`，并提供 `DELETE /sessions/{id}` 重置会话 |
| AI 回复可读性差 | 用 markdown-it 渲染并设置 `html: false`（防 XSS），附工具调用标签和耗时 |
| 所有错误都显示同一句提示 | 按 HTTP 状态码分为“警告”（可重试）和“错误”（服务问题），前端单独识别网络失败和超时 |
| 文件工具可能被滥用（`../../`） | 文件名由服务端生成，输出目录沙箱化，并限制内容大小 |

## 本地运行

**1. 后端**（Python 3.11+）
```bash
cp .env.example .env            # 填入 DASHSCOPE_API_KEY 和 OPENWEATHER_API_KEY
cd backend
pip install -r requirements.txt
uvicorn app.api:app --port 8000 # 或：python -m app.cli（终端对话）
```
访问 `http://localhost:8000/health`，可以看到每个 MCP 服务及其工具。

**2. 前端**（Node 20+）
```bash
cd frontend && npm install && npm run dev   # http://localhost:5173
```

**3. 可选：地图工具**。在魔搭社区 MCP 广场获取高德地图 MCP 的 SSE 地址，填入 `.env` 的 `AMAP_MCP_URL`，地图工具会自动加载。

## 测试

```bash
cd backend && pytest -q      # 19 passed，完全离线，不需要 API Key
```

| 测试用例 | 验证内容 |
|---|---|
| `test_mcp_tools_discovered_over_stdio` | 两个 MCP 服务以子进程方式启动并暴露工具；未配置的高德服务会被跳过 |
| `test_multi_step_tool_chain_through_api` | 接口 → ReAct 循环 → `get_weather_tips` → `write_file` → 最终答案，且文件真实生成 |
| `test_sessions_are_isolated` | 两个用户互相看不到对方的消息，重置一个会话不影响另一个 |
| `test_concurrent_requests_do_not_leak` | 5 个会话共 50 个并发请求，每个会话恰好只看到自己的 10 轮对话 |
| `test_runaway_tool_loop_is_stopped` | 一直调用工具的模型会被终止并返回 422 |
| `test_mcp_servers.py` | 天气信息格式化；超时 / 404 / 5xx / 缺少 Key 转为可读提示；文件沙箱与大小限制 |

测试中的大模型由 `tests/fakes.py::ScriptedToolLLM` 替代，这是一个会发出真实工具调用的确定性模型，其余部分（LangGraph、MCP 子进程、FastAPI）都走生产代码路径。CI 在每次推送时运行这些测试并构建前端。

## 项目结构
```
backend/
  app/            config.py（MCP 注册表加载）· agent.py（ReAct 智能体）· api.py（FastAPI）· cli.py
  mcp_servers/    weather_server.py · write_server.py
  prompts/        system_prompt.md
  servers_config.json
  tests/
frontend/
  src/components/ChatBox.vue · src/api/chat.js
```
