# Multi-Agent A2A 示例：LangChain + A2A 协议

## 架构概览

```
用户请求
    │
    ▼
┌─────────────────────┐
│   Orchestrator      │  orchestrator.py
│   主协调 Agent      │
└────────┬────────────┘
         │
    ┌────┴────┐
    │         │
    ▼         ▼
┌───────┐  ┌─────────┐
│Research│  │Summary  │
│Agent  │  │Agent    │
│:8001  │  │:8002    │
│(SSE)  │  │(同步)   │
└───────┘  └─────────┘
```

### 数据流

1. **Orchestrator → Research Agent**：`message/stream` 请求，SSE 长连接
   - Research Agent 调用 LangChain 工具（搜索、统计数据）
   - 通过 SSE 实时推送进度：`working → artifact → completed`
   - 连接在任务完成（`final=True`）时关闭

2. **Orchestrator → Summary Agent**：`message/send` 普通请求
   - 将 Research Agent 的报告传入
   - 同步等待摘要结果

---

## 环境准备

```bash
# 1. 创建虚拟环境
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 2. 安装依赖
pip install a2a-sdk langchain langchain-openai langgraph uvicorn httpx

# 3. 设置 API Key
export OPENAI_API_KEY="your_openai_api_key"
```

---

## 启动顺序

开 3 个终端，依次运行：

```bash
# 终端 1：启动 Research Agent（子 Agent，支持 SSE Streaming）
python research_agent.py

# 终端 2：启动 Summary Agent（子 Agent，同步）
python summary_agent.py

# 终端 3：运行 Orchestrator（主协调 Agent）
python orchestrator.py
```

---

## 预期输出

```
============================================================
🎯 开始研究主题: 大型语言模型 (LLM) 在企业中的应用现状与未来趋势
============================================================

📡 [Step 1] 连接 Research Agent (streaming)...
  [working] 🔍 开始研究主题: ...
  [working] ⚙️ 工具执行完毕: [Web Search Result...]
  [working] ⚙️ 工具执行完毕: [Statistics for...]

📄 收到研究报告 (1248 字符)
✅ Research Agent 完成，状态: completed

📡 [Step 2] 调用 Summary Agent (同步)...
✅ Summary Agent 完成

============================================================
📊 最终分析报告
============================================================
## Executive Summary
...

## Key Findings
- ...

## Actionable Recommendations
- ...
============================================================
```

---

## 关键 A2A 概念对照

| 概念 | 代码位置 | 说明 |
|------|---------|------|
| `AgentCard` | `research_agent.py` / `summary_agent.py` | Agent 自我描述，声明能力和技能 |
| `AgentCapabilities(streaming=True)` | `research_agent.py` | 声明支持 SSE |
| `AgentExecutor.execute()` | 两个子 Agent | 任务执行逻辑的核心接口 |
| `EventQueue.enqueue_event()` | 两个子 Agent | 推送状态/Artifact 事件 |
| `TaskStatusUpdateEvent(final=True)` | 两个子 Agent | 标记任务结束，关闭 SSE 流 |
| `send_message_streaming()` | `orchestrator.py` | 建立 SSE 连接并消费事件流 |
| `send_message()` | `orchestrator.py` | 普通同步 HTTP 请求 |
| `/.well-known/agent.json` | 自动暴露 | Agent 发现端点，返回 AgentCard |

---

## 扩展思路

- **换用真实工具**：将 `search_web` 替换为 `TavilySearchResults` 或 `SerpAPIWrapper`
- **增加更多子 Agent**：如 `CodeAgent`（写代码）、`DataAgent`（分析 CSV）
- **Push Notification**：若 Research Agent 耗时超长（数小时），改用 Webhook 回调
- **Agent 发现**：Orchestrator 可先 `GET /.well-known/agent.json` 动态发现可用 Agent
- **生产部署**：将 `task_store=None` 替换为 Redis 存储，支持任务持久化和重连
